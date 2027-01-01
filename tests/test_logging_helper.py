import logging
import os
import types
import unittest
from unittest.mock import MagicMock, patch

from simpletuner.helpers.logging import WebhookLogger, flush_webhook_queue, get_logger


class RankFormatterTests(unittest.TestCase):
    def test_formats_accelerate_and_plain_records_with_one_process_label(self):
        from accelerate.logging import MultiProcessAdapter

        from simpletuner.helpers import log_format

        adapter = MultiProcessAdapter(logging.getLogger("accelerate.checkpointing"), {})
        with patch("accelerate.logging.PartialState") as state, patch.object(log_format, "_get_rank", return_value=3):
            state.return_value.process_index = 3
            checkpoint, _ = adapter.process("Saved %s", {})
            for message, expected in (
                (checkpoint, "Saved state"),
                ("Saved %s", "Saved state"),
                ("[RANK 2] reported %s", "[RANK 2] reported state"),
            ):
                record = adapter.logger.makeRecord(adapter.logger.name, logging.INFO, "", 0, message, ("state",), None)
                for formatter in (log_format.console_handler.formatter, log_format.file_handler.formatter):
                    with self.subTest(message=message, formatter=type(formatter).__name__):
                        line = log_format.strip_ansi(formatter.format(record))
                        self.assertTrue(line.startswith("[RANK 3] "))
                        self.assertEqual(line.count("[RANK 3]"), 1)
                        self.assertTrue(line.endswith(expected))
                        self.assertEqual(record.msg, message)


class WebhookLoggerTests(unittest.TestCase):
    def setUp(self):
        self._level = os.environ.get("SIMPLETUNER_LOG_LEVEL")
        os.environ["SIMPLETUNER_LOG_LEVEL"] = "ERROR"
        self.addCleanup(logging.disable, logging.root.manager.disable)
        logging.disable(logging.NOTSET)
        # Ensure logging does not complain about missing handlers during tests.
        self._root_handler = logging.NullHandler()
        logging.getLogger().addHandler(self._root_handler)
        flush_webhook_queue(timeout=1.0)

    def tearDown(self):
        logging.getLogger().removeHandler(self._root_handler)
        flush_webhook_queue(timeout=1.0)
        if self._level is None:
            os.environ.pop("SIMPLETUNER_LOG_LEVEL", None)
        else:
            os.environ["SIMPLETUNER_LOG_LEVEL"] = self._level

    @patch("simpletuner.helpers.training.state_tracker.StateTracker.set_webhook_handler")
    @patch("simpletuner.helpers.training.state_tracker.StateTracker.get_args", return_value=None)
    @patch("simpletuner.helpers.training.state_tracker.StateTracker.get_webhook_handler")
    def test_existing_handler_receives_messages(
        self,
        mock_get_handler,
        _mock_get_args,
        _mock_set_handler,
    ):
        handler_mock = MagicMock()
        mock_get_handler.return_value = handler_mock

        logger = get_logger("tests.logging.existing")
        self.assertIsInstance(logger, WebhookLogger)

        logger.error("boom %s", "value")
        flush_webhook_queue(timeout=1.0)

        handler_mock.send.assert_not_called()

        handler_mock.send_raw.assert_called_once()
        raw_kwargs = handler_mock.send_raw.call_args.kwargs
        self.assertEqual(raw_kwargs["message_level"], "error")
        self.assertEqual(raw_kwargs["message_type"], "log.message")
        payload = raw_kwargs["structured_data"]
        self.assertEqual(payload["message"], "boom value")
        self.assertEqual(payload["logger"], "tests.logging.existing")
        self.assertEqual(payload["severity"], "error")

    @patch("simpletuner.helpers.training.state_tracker.StateTracker")
    @patch("simpletuner.helpers.webhooks.handler.WebhookHandler")
    def test_handler_created_when_missing(self, webhook_handler_cls, state_tracker_cls):
        handler_instance = MagicMock()
        webhook_handler_cls.return_value = handler_instance

        mock_state_tracker = state_tracker_cls
        mock_state_tracker.get_webhook_handler.return_value = None
        mock_state_tracker.get_args.return_value = types.SimpleNamespace(
            webhook_config={"webhook_url": "https://example.test", "webhook_type": "raw"},
            tracker_project_name="proj",
            tracker_run_name="run",
        )

        logger = get_logger("tests.logging.create")
        logger.error("auto")
        flush_webhook_queue(timeout=1.0)

        webhook_handler_cls.assert_called_once()
        mock_state_tracker.set_webhook_handler.assert_called_once_with(handler_instance)
        handler_instance.send.assert_not_called()
        handler_instance.send_raw.assert_called_once()

    @patch(
        "simpletuner.helpers.logging._load_env_webhook_config",
        return_value=[{"webhook_type": "raw", "webhook_url": "https://fallback.test"}],
    )
    @patch("simpletuner.helpers.logging._extract_webhook_config", return_value=None)
    @patch("simpletuner.helpers.webhooks.handler.WebhookHandler")
    def test_env_config_used_when_args_missing(
        self,
        webhook_handler_cls,
        extract_config_mock,
        load_env_mock,
    ):
        from simpletuner.helpers.training import state_tracker as tracker_module

        handler_instance = MagicMock()
        webhook_handler_cls.return_value = handler_instance

        with (
            patch.object(tracker_module.StateTracker, "get_webhook_handler", return_value=None) as get_handler,
            patch.object(tracker_module.StateTracker, "set_webhook_handler") as set_handler,
            patch.object(tracker_module.StateTracker, "get_args", return_value=None),
            patch.object(tracker_module.StateTracker, "get_accelerator", return_value=None),
            patch.object(tracker_module.StateTracker, "get_job_id", return_value="job-123"),
        ):
            logger = get_logger("tests.logging.fallback")
            logger.error("fallback message")
            flush_webhook_queue(timeout=1.0)

        self.assertTrue(get_handler.called, "Expected get_webhook_handler to be invoked")
        self.assertTrue(extract_config_mock.called, "Expected extract helper to be invoked")
        self.assertTrue(load_env_mock.called, "Expected env webhook configuration loader to be called")
        self.assertTrue(set_handler.called, "set_webhook_handler should be invoked")
        webhook_handler_cls.assert_called_once()
        kwargs = webhook_handler_cls.call_args.kwargs
        self.assertIn("webhook_config", kwargs)
        config = kwargs["webhook_config"]
        self.assertTrue(config, "Expected fallback webhook config to be provided")
        handler_instance.send.assert_not_called()
        handler_instance.send_raw.assert_called_once()

    def test_fallback_returns_none_without_env_config(self):
        from simpletuner.helpers import logging as logging_module

        with patch("simpletuner.helpers.logging._load_env_webhook_config", return_value=None):
            self.assertIsNone(logging_module._fallback_webhook_config())

    def test_third_party_loggers_suppress_hub_and_httpx_request_noise(self):
        from simpletuner.helpers import log_format

        logger_names = (
            "httpx",
            "httpx2",
            "httpcore",
            "huggingface_hub",
            "huggingface_hub.utils._http",
            "huggingface_hub.file_download",
        )
        for logger_name in logger_names:
            dependency_logger = logging.getLogger(logger_name)
            dependency_logger.setLevel(logging.DEBUG)
            dependency_logger.addHandler(logging.NullHandler())
            dependency_logger.propagate = False

        log_format.configure_third_party_loggers(include_library_utils=False)

        for logger_name in logger_names:
            dependency_logger = logging.getLogger(logger_name)
            self.assertGreaterEqual(dependency_logger.getEffectiveLevel(), logging.WARNING)
            self.assertEqual([], dependency_logger.handlers)
            self.assertTrue(dependency_logger.propagate)

    def test_webshart_discovery_info_is_only_enabled_on_main_rank(self):
        from simpletuner.helpers import log_format

        root_logger = logging.getLogger()
        self.addCleanup(root_logger.setLevel, root_logger.level)
        root_logger.setLevel(logging.INFO)
        discovery_logger = logging.getLogger("webshart.discovery")
        self.addCleanup(discovery_logger.setLevel, discovery_logger.level)
        with patch.object(log_format, "should_log", return_value=True):
            log_format.configure_third_party_loggers(include_library_utils=False)
            self.assertTrue(discovery_logger.isEnabledFor(logging.INFO))
        with patch.object(log_format, "should_log", return_value=False):
            log_format.configure_third_party_loggers(include_library_utils=False)
            self.assertFalse(discovery_logger.isEnabledFor(logging.INFO))
            self.assertTrue(discovery_logger.isEnabledFor(logging.WARNING))

    def test_console_omits_routine_io_but_keeps_failures_and_request_summaries(self):
        from simpletuner.helpers import log_format

        cases = [
            ("aiosqlite", logging.DEBUG, "executing %s", ("fetchall",), False),
            ("aiosqlite", logging.DEBUG, "operation %s completed", ("fetchall",), False),
            ("aiosqlite", logging.DEBUG, "returning exception %s", ("database is locked",), True),
            ("httpcore.connection", logging.DEBUG, "connect_tcp.started host='127.0.0.1'", (), False),
            ("httpcore2.http11", logging.DEBUG, "receive_response_headers.complete return_value=200", (), False),
            ("httpcore.connection", logging.DEBUG, "connect_tcp.failed exception=ConnectTimeout()", (), True),
            ("httpcore.http11", logging.WARNING, "response_closed.complete", (), True),
            ("httpx", logging.DEBUG, "HTTP Request: GET /ready", (), True),
        ]
        for name, level, message, args, expected in cases:
            with self.subTest(name=name, message=message):
                record = logging.LogRecord(name, level, __file__, 0, message, args, None)
                self.assertEqual(bool(log_format.console_handler.filter(record)), expected)
                self.assertTrue(log_format.file_handler.filter(record))

    def test_http_request_summary_uses_debug_severity(self):
        from simpletuner.helpers import log_format

        summary = 'HTTP Request: %s %s "%s %d %s"'
        args = ("HEAD", "https://example.test/shard", "HTTP/1.1", 302, "Found")
        self.addCleanup(log_format.configure_third_party_loggers, include_library_utils=False)
        with patch.object(log_format.console_handler, "level", logging.DEBUG):
            log_format.configure_third_party_loggers(include_library_utils=False)
            for name in ("httpx", "httpx2"):
                client = logging.getLogger(name)
                self.assertTrue(client.isEnabledFor(logging.DEBUG))
                with self.subTest(name=name), self.assertLogs(client, "DEBUG") as captured:
                    client.info(summary, *args)
                    client.warning("request failed")
                self.assertEqual([record.levelno for record in captured.records], [logging.DEBUG, logging.WARNING])
                self.assertEqual(captured.records[0].getMessage(), summary % args)

    def test_webhook_uses_filtered_request_severity(self):
        from simpletuner.helpers import log_format

        client = WebhookLogger("httpx2", logging.DEBUG)
        client.setLevel(logging.DEBUG)
        client.addFilter(log_format._http_request_level)
        client.propagate = False
        with patch.object(client, "_forward_to_webhook") as forward:
            client.info("HTTP Request: %s", "HEAD")
        forward.assert_called_once_with(logging.DEBUG, "HTTP Request: %s", ("HEAD",))

    def test_varlen_logs_only_backend_changes_per_operation(self):
        from simpletuner.helpers import log_format

        logger = logging.getLogger("torch.nn.attention.varlen")
        flash = "Using Flash Attention backend for varlen_attn"
        cudnn = "Using cuDNN backend for varlen_attn"
        with patch.object(logger, "filters", []), self.assertLogs(logger, level="INFO") as captured:
            log_format.configure_third_party_loggers(include_library_utils=False)
            logger.info(flash)
            log_format.configure_third_party_loggers(include_library_utils=False)
            for _ in range(100):
                logger.info(flash)
                logger.info(flash + "_out")
            logger.warning(flash)
            logger.info("Unrelated message")
            logger.info("Unrelated message")
            logger.info(cudnn)
            logger.info(cudnn)
            logger.info(flash)
        self.assertEqual(
            [(r.levelno, r.getMessage()) for r in captured.records],
            [
                (logging.INFO, flash),
                (logging.INFO, flash + "_out"),
                (logging.WARNING, flash),
                (logging.INFO, "Unrelated message"),
                (logging.INFO, "Unrelated message"),
                (logging.INFO, cudnn),
                (logging.INFO, flash),
            ],
        )

    def test_third_party_loggers_suppress_transformers_unsharded_layer_warning(self):
        from simpletuner.helpers import log_format

        log_format.configure_third_party_loggers(include_library_utils=False)

        records: list[str] = []

        class ListHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record.getMessage())

        handler = ListHandler()
        transformers_logger = logging.getLogger("transformers")
        previous_handlers = list(transformers_logger.handlers)
        previous_transformers_level = transformers_logger.level
        previous_transformers_propagate = transformers_logger.propagate
        for existing_handler in previous_handlers:
            transformers_logger.removeHandler(existing_handler)
        transformers_logger.setLevel(logging.DEBUG)
        transformers_logger.propagate = False
        transformers_logger.addHandler(handler)
        try:
            tp_logger = logging.getLogger("transformers.integrations.tensor_parallel")
            tp_logger.warning("The following layers were not sharded: vit.encoder.layer.*.attention.output.dense.weight")
            tp_logger.warning("The following TP rules were not applied on any of the layers: {'unused': 'colwise'}")
        finally:
            transformers_logger.removeHandler(handler)
            for previous_handler in previous_handlers:
                transformers_logger.addHandler(previous_handler)
            transformers_logger.setLevel(previous_transformers_level)
            transformers_logger.propagate = previous_transformers_propagate

        self.assertNotIn(
            "The following layers were not sharded: vit.encoder.layer.*.attention.output.dense.weight",
            records,
        )
        self.assertIn("The following TP rules were not applied on any of the layers: {'unused': 'colwise'}", records)


if __name__ == "__main__":
    unittest.main()
