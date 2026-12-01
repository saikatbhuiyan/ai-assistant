"""
A lesson example of token authentication. No server calls it yet, so it
protects nothing: a real server must check every request.
"""

import os
import secrets

from dotenv import load_dotenv

load_dotenv()


def authenticate(token):
    """
    Checks a client's token against MCP_TOKEN.

    Returns:
        bool: True if the token matches.

    Raises:
        RuntimeError: If MCP_TOKEN isn't set.
        PermissionError: If the token is missing or wrong.
    """
    expected = os.getenv("MCP_TOKEN")

    # Without this, an unset MCP_TOKEN (None) would match a client that
    # sends no token (None) and let it in
    if not expected:
        raise RuntimeError("MCP_TOKEN is not set")

    # compare_digest, not !=, so response times don't help guess the token
    if not token or not secrets.compare_digest(token.encode(), expected.encode()):
        raise PermissionError("Authentication failed")

    return True
