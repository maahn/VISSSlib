"""Shared-password login with a signed cookie."""

import hashlib
import hmac
import os
import secrets
import time

COOKIE = "visss_session"
MAX_AGE = 14 * 24 * 3600


def _file(stateDir, name):
    return os.path.join(stateDir, name)


def setPassword(stateDir, password):
    """Store a salted PBKDF2 hash of the shared password."""
    os.makedirs(stateDir, exist_ok=True)
    salt = secrets.token_hex(16)
    h = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 200000)
    path = _file(stateDir, "ui_password")
    with open(path, "w") as f:
        f.write(f"{salt}${h.hex()}\n")
    os.chmod(path, 0o600)


def checkPassword(stateDir, password):
    try:
        with open(_file(stateDir, "ui_password")) as f:
            salt, ref = f.read().strip().split("$")
    except (OSError, ValueError):
        return False
    h = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 200000)
    return hmac.compare_digest(h.hex(), ref)


def _secret(stateDir):
    path = _file(stateDir, "ui_secret")
    if not os.path.isfile(path):
        os.makedirs(stateDir, exist_ok=True)
        with open(path, "w") as f:
            f.write(secrets.token_hex(32))
        os.chmod(path, 0o600)
    with open(path) as f:
        return f.read().strip().encode()


def makeToken(stateDir):
    expires = str(int(time.time()) + MAX_AGE)
    sig = hmac.new(_secret(stateDir), expires.encode(), "sha256").hexdigest()
    return f"{expires}.{sig}"


def checkToken(stateDir, token):
    try:
        expires, sig = token.split(".")
        if int(expires) < time.time():
            return False
    except (AttributeError, ValueError):
        return False
    ref = hmac.new(_secret(stateDir), expires.encode(), "sha256").hexdigest()
    return hmac.compare_digest(sig, ref)
