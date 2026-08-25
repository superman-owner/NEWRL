"""Security regression tests for the local dashboard command API."""

import os
import unittest
from unittest.mock import patch

from serve_dashboard import ApeironDashboardHandler


class TestDashboardSecurity(unittest.TestCase):
    def _handler_with_headers(self, headers):
        handler = object.__new__(ApeironDashboardHandler)
        handler.headers = headers
        return handler

    def test_command_auth_fails_closed_without_server_token(self):
        handler = self._handler_with_headers({"X-Apeiron-Token": "anything"})
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(handler._is_command_authorized())

    def test_command_auth_accepts_matching_bearer_token(self):
        handler = self._handler_with_headers({"Authorization": "Bearer strong-secret"})
        with patch.dict(os.environ, {"APEIRON_COMMAND_TOKEN": "strong-secret"}, clear=True):
            self.assertTrue(handler._is_command_authorized())


if __name__ == "__main__":
    unittest.main()
