import os
import unittest
from unittest import mock

from auth_example import authenticate


@mock.patch.dict(os.environ, {"MCP_TOKEN": "secret-token"})
class TestAuthenticate(unittest.TestCase):

    def test_right_token_is_accepted(self):
        self.assertTrue(authenticate("secret-token"))

    def test_wrong_or_missing_token_is_rejected(self):
        for token in ["wrong", "secret-toke", "", None, "sécret-token"]:
            with self.subTest(token=token), self.assertRaises(PermissionError):
                authenticate(token)

    def test_nobody_gets_in_when_no_token_is_configured(self):
        for configured in [{"MCP_TOKEN": ""}, {}]:
            for token in [None, "", "anything"]:
                with self.subTest(configured=configured, token=token):
                    with mock.patch.dict(os.environ, configured, clear=True):
                        with self.assertRaises(RuntimeError):
                            authenticate(token)


if __name__ == "__main__":
    unittest.main()
