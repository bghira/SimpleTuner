import tempfile
import unittest
from pathlib import Path
from unittest import mock

from simpletuner.helpers.publishing.huggingface import LORA_SAFETENSORS_FILENAME
from simpletuner.simpletuner_sdk.server.services.huggingface_service import HuggingfaceService, UploadTask


class LoraSubfolderUploadTest(unittest.TestCase):
    def test_lora_subfolder_upload_uploads_weights(self):
        service = HuggingfaceService.__new__(HuggingfaceService)
        service._send_callback = mock.Mock()
        task = UploadTask(
            task_id="t",
            environment_id="env",
            checkpoint_name="checkpoint-10",
            repo_id="user/repo",
            subfolder="checkpoint-10",
        )
        with tempfile.TemporaryDirectory() as upload_path:
            (Path(upload_path) / LORA_SAFETENSORS_FILENAME).write_bytes(b"weights")
            with (
                mock.patch("huggingface_hub.HfApi"),
                mock.patch("huggingface_hub.upload_file") as upload_file,
            ):
                service._do_upload(task, {"--model_type": "lora"}, upload_path)

        upload_file.assert_called_once()
        self.assertEqual(
            upload_file.call_args.kwargs["path_in_repo"],
            f"checkpoint-10/{LORA_SAFETENSORS_FILENAME}",
        )


if __name__ == "__main__":
    unittest.main()
