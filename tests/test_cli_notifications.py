"""Tests for the notifications CLI arguments."""

import unittest
from unittest.mock import patch

from simpletuner.cli import create_parser
from simpletuner.cli.notifications import cmd_notifications


class TestNotificationsChannelUpdate(unittest.TestCase):
    """Test the channel-update command."""

    def _update(self, *argv):
        args = create_parser().parse_args(["notifications", "channel-update", "1", *argv])
        with patch("simpletuner.cli.notifications.cloud_api_request") as mock_api:
            cmd_notifications(args)
        return mock_api.call_args.kwargs["data"]

    def test_enable(self):
        self.assertEqual(self._update("--enabled"), {"is_enabled": True})

    def test_disable(self):
        self.assertEqual(self._update("--no-enabled"), {"is_enabled": False})

    def test_unset(self):
        self.assertEqual(self._update("--name", "Ops"), {"name": "Ops"})
