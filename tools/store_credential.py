"""Store a credential in ECC's own credential backend, reading it from stdin.

Reads the secret from stdin rather than argv or an environment variable so it
never appears in a process listing, shell history, or this file.  Writes through
``CredentialService`` - the same path the Settings UI uses.
"""

from __future__ import annotations

import getpass
import sys

sys.path.insert(0, "src")

from ecc.core.security import CredentialService  # noqa: E402


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: store_credential.py <key> [prompt]", file=sys.stderr)
        return 2
    key = sys.argv[1]

    if sys.stdin.isatty():
        secret = getpass.getpass(f"Value for {key}: ")
    else:
        secret = sys.stdin.read().rstrip("\r\n")

    if not secret.strip():
        print("refusing to store an empty value", file=sys.stderr)
        return 1

    service = CredentialService()
    service.set(key, secret.strip())

    # Verify through the same read path the providers use.  Print only a
    # boolean and the length - never any part of the secret.
    stored = service.get(key)
    if not stored:
        print(f"FAILED to persist {key} to the {service.backend} backend")
        return 1
    print(f"stored {key} in the {service.backend} backend ({len(stored)} chars, verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())