import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from PIL import Image

from simpletuner.simpletuner_sdk.server.services.agents import interact
from simpletuner.simpletuner_sdk.server.services.agents.templates import AgentConfig


class AgentCLIImageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = TemporaryDirectory(prefix="image transport ")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.image = self.root / "review sheet.jpg"
        Image.new("RGB", (8, 8), "red").save(self.image)
        config = patch.multiple(interact, install_info=lambda: {"workspace": directory.name}, TURN_TIMEOUT=5)
        config.start()
        self.addCleanup(config.stop)

    def executable(self, body):
        path = self.root / "agent"
        path.write_text(
            f"#!{sys.executable}\n"
            "import base64, json, os, sys\n"
            "from pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "option = lambda flag: args[args.index(flag) + 1]\n"
            f"original = Path({str(self.image)!r})\n"
            "reply = json.dumps({'reply': 'I see red.', 'action': None})\n"
            "emit = lambda event: print(json.dumps(event))\n" + body
        )
        path.chmod(0o700)
        return str(path)

    async def test_native_image_transport_with_and_without_live_progress(self):
        codex = (
            "assert Path(option('--image')) == original\n"
            "assert args[-2:] == ['--', '-']\n"
            "assert sys.stdin.read() == 'Review the samples'\n"
            "Path(option('--output-last-message')).write_text(reply)\n"
            "if '--json' in args:\n"
            "    emit({'type': 'turn.started'})\n"
            "    emit({'type': 'turn.completed'})\n"
        )
        fixtures = {
            "codex": codex,
            "ollama": "assert '--oss' in args and option('--local-provider') == 'ollama'\n" + codex,
            "claude": (
                "assert option('--input-format') == option('--output-format') == 'stream-json'\n"
                "assert '--verbose' in args and '--no-session-persistence' in args\n"
                "message = json.loads(sys.stdin.read())\n"
                "assert message['type'] == message['message']['role'] == 'user'\n"
                "text, image = message['message']['content']\n"
                "assert text == {'type': 'text', 'text': 'Review the samples'}\n"
                "assert image['type'] == 'image'\n"
                "source = image['source']\n"
                "assert (source['type'], source['media_type']) == ('base64', 'image/jpeg')\n"
                "assert base64.b64decode(source['data']) == original.read_bytes()\n"
                "emit({'type': 'system', 'subtype': 'init'})\n"
                "emit({'type': 'result', 'subtype': 'success', 'is_error': False, 'result': reply})\n"
            ),
            "gemini": (
                "image = Path(option('--include-directories')) / 'validation.jpg'\n"
                "assert list(image.parent.iterdir()) == [image]\n"
                "assert image.read_bytes() == original.read_bytes()\n"
                "assert option('--prompt') == f'Review the samples\\n\\nValidation contact sheet: @{image}'\n"
                "Path('staged-image.txt').write_text(str(image))\n"
                "if option('--output-format') == 'stream-json':\n"
                "    emit({'type': 'init'})\n"
                "    emit({'type': 'message', 'role': 'assistant', 'content': reply})\n"
                "    emit({'type': 'result', 'status': 'success'})\n"
                "else:\n"
                "    emit({'response': reply})\n"
            ),
            "opencode": (
                "assert Path(option('--file')) == original\n"
                "assert args[-2:] == ['--', 'Review the samples']\n"
                "emit({'type': 'step_start'})\n"
                "emit({'type': 'text', 'part': {'text': reply}})\n"
                "emit({'type': 'step_finish', 'part': {'reason': 'stop'}})\n"
            ),
        }
        for backend, body in fixtures.items():
            for live in (False, True):
                with self.subTest(backend=backend, live=live):
                    progress = AsyncMock() if live else None
                    answer = await interact.ask_cli(
                        AgentConfig(backend=backend, model="fixture"),
                        self.executable(body),
                        "Review the samples",
                        image_path=self.image,
                        on_progress=progress,
                    )
                    self.assertEqual(answer, ("I see red.", None))
                    if progress is not None:
                        self.assertIn(unittest.mock.call("working"), progress.await_args_list)
                    if backend == "gemini":
                        self.assertFalse(Path((self.root / "staged-image.txt").read_text()).exists())

    async def test_custom_path_is_explicit_without_rewriting_plain_turns(self):
        attached = (
            "location = json.dumps(str(original))\n"
            "assert f'contact sheet at {location}' in prompt\n"
            "assert 'do not infer visual details' in prompt\n"
            "assert original.is_file()\n"
        )
        plain = "assert prompt == 'Review the samples'\n"
        for image_path, assertion in ((None, plain), (self.image, attached)):
            with self.subTest(attached=image_path is not None):
                executable = self.executable("prompt = option('--prompt')\n" + assertion + "print(reply)\n")
                cfg = AgentConfig(backend="custom", binary=executable)
                reply, _ = await interact.ask_cli(cfg, executable, "Review the samples", image_path=image_path)
                self.assertEqual(reply, "I see red.")
