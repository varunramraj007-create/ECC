"""List the Gemini models this API key is actually allowed to use.

Used to correct the hard-coded catalogue in
``ecc/modules/ai/providers.py``.  Prints model ids only - never the key.
"""

import sys

sys.path.insert(0, "src")

from ecc.core.security import CredentialService  # noqa: E402
from ecc.modules.ai.providers import GeminiProvider  # noqa: E402

credentials = CredentialService()
provider = GeminiProvider(credentials)
key = provider.api_key()
if not key:
    print("no credential")
    raise SystemExit(1)

url = f"{provider.base_url.rstrip('/')}/models?key={key}"
try:
    response = provider._http.get(url, provider=provider.name)
except Exception as exc:
    print(f"list failed: {type(exc).__name__}: {exc}")
    raise SystemExit(1) from None

print(f"status: {response.status_code}")
if response.status_code >= 400:
    print(response.text[:400])
    raise SystemExit(1) from None

import json  # noqa: E402

payload = json.loads(response.text)
names = []
for item in payload.get("models", []):
    name = item.get("name", "")
    methods = item.get("supportedGenerationMethods", [])
    if "generateContent" in methods:
        names.append(name.replace("models/", ""))

print(f"\n{len(names)} models support generateContent:\n")
for name in sorted(names):
    print(f"  {name}")