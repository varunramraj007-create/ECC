"""Send one real request to Gemini and confirm the answer is not the echo stub.

Prints only a short excerpt of the reply.  The API key is never printed.
"""

import sys

sys.path.insert(0, "src")

from ecc.core.security import CredentialService  # noqa: E402
from ecc.modules.ai.providers import (  # noqa: E402
    ChatMessage,
    CompletionRequest,
    ProviderRegistry,
)

credentials = CredentialService()
registry = ProviderRegistry(credentials)
registry._usable_cache.clear()

chosen = registry.default_provider(credentials=credentials)
print(f"selected provider : {chosen.name} ({chosen.display_name})")
if chosen.name != "gemini":
    print("FAIL: not using Gemini")
    raise SystemExit(1)

request = CompletionRequest(
    messages=[ChatMessage(role="user", content="Reply with exactly: ECC online.")],
    model="gemini-3.8-flash",
    max_tokens=2048,
    stream=False,
)

try:
    result = chosen.complete(request)
except Exception as exc:
    print(f"REQUEST FAILED: {type(exc).__name__}: {exc}")
    raise SystemExit(1) from None

text = (getattr(result, "text", "") or "").strip()
print(f"ok={result.ok} finish={result.finish_reason} "
      f"tokens_in={result.tokens_in} tokens_out={result.tokens_out}")
print(f"reply             : {text[:160]!r}")

if not result.ok:
    print(f"FAIL: provider reported an error: {result.error}")
    raise SystemExit(1)
if not text:
    print("FAIL: empty reply")
    raise SystemExit(1)
if text.lower().startswith("echo:") or "no provider" in text.lower():
    print("FAIL: got the offline stub, not a live Gemini reply")
    raise SystemExit(1)

print("\nOK: live Gemini response received.")