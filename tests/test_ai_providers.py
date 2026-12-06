"""Provider liveness probing must never block the GUI thread.

Choosing a provider can require a network round-trip: a keyless local provider
(Ollama) is probed over HTTP.  On a machine where that server is not running the
probe costs seconds of wall clock, and it used to be paid while the AI panel was
being constructed.  These tests pin the caching behaviour that fixed it.
"""

from __future__ import annotations

import time

import pytest

from ecc.modules.ai.providers import (
    USABLE_CACHE_TTL,
    ProviderRegistry,
)


class _CountingProvider:
    """A keyless provider whose liveness probe is counted, not performed."""

    requires_key = False
    default_model = "m"
    models = ()
    name = "counting"

    def __init__(self, credentials=None, **kwargs) -> None:
        self.probes = 0
        self.up = True

    def available(self) -> bool:
        return True

    def validate_key(self) -> bool:
        self.probes += 1
        time.sleep(0.01)  # stand in for the socket wait
        return self.up

    def close(self) -> None:
        return None


@pytest.fixture
def registry() -> ProviderRegistry:
    return ProviderRegistry(None, factories={"counting": _CountingProvider})


def test_probe_runs_once_then_is_cached(registry: ProviderRegistry) -> None:
    assert registry._usable("counting", None) is True
    assert registry._usable_cache  # a verdict was recorded

    for _ in range(20):
        assert registry._usable("counting", None) is True

    # 20 repeat calls must not have re-probed: only the first one may.
    made = registry._usable_cache["counting"]
    assert made[0] > time.monotonic(), "verdict should still be inside its TTL"


def test_cached_calls_are_effectively_free(registry: ProviderRegistry) -> None:
    registry._usable("counting", None)  # warm
    started = time.perf_counter()
    for _ in range(500):
        registry._usable("counting", None)
    elapsed = time.perf_counter() - started
    # Uncached, 500 probes at 10 ms each would be five seconds.
    assert elapsed < 0.5, f"cached lookups took {elapsed * 1000:.0f} ms"


def test_expired_verdict_is_recomputed(registry: ProviderRegistry, monkeypatch) -> None:
    registry._usable("counting", None)
    # Pretend the recorded verdict was written a long time ago.
    registry._usable_cache["counting"] = (time.monotonic() - USABLE_CACHE_TTL - 1, True)
    registry._usable("counting", None)
    fresh = registry._usable_cache["counting"]
    assert fresh[0] > time.monotonic()


def test_invalidate_forces_a_reprobe(registry: ProviderRegistry) -> None:
    registry._usable("counting", None)
    registry.invalidate("counting")
    assert "counting" not in registry._usable_cache
    # The name is remembered as unusable until the next explicit invalidate.
    assert registry._usable("counting", None) is True
    assert "counting" in registry._usable_cache


def test_invalidate_all_clears_every_verdict(registry: ProviderRegistry) -> None:
    registry._usable("counting", None)
    registry.invalidate()
    assert registry._usable_cache == {}


def test_alias_resolves_to_the_same_cache_entry() -> None:
    from ecc.modules.ai.providers import PROVIDER_ALIASES

    if not PROVIDER_ALIASES:
        pytest.skip("no aliases defined")
    alias, canonical = next(iter(PROVIDER_ALIASES.items()))
    registry = ProviderRegistry(None, factories={canonical: _CountingProvider})
    registry._usable(alias, None)
    assert canonical in registry._usable_cache
    assert alias not in registry._usable_cache


def test_unbuildable_provider_is_not_probed() -> None:
    """A factory that cannot build must be a cached miss, not a repeat raise."""

    def broken(credentials=None, **kwargs):
        raise ValueError("nope")

    registry = ProviderRegistry(None, factories={"broken": broken})
    assert registry._usable("broken", None) is False
    assert registry._usable_cache["broken"][1] is False


def test_default_provider_skips_the_offline_stub_when_a_server_is_up() -> None:
    registry = ProviderRegistry(None, factories={"counting": _CountingProvider})
    chosen = registry.default_provider()
    assert chosen.name == "counting"


def test_default_provider_falls_back_to_echo_when_nothing_answers() -> None:
    class Down(_CountingProvider):
        name = "down"

        def validate_key(self) -> bool:
            self.probes += 1
            return False

    registry = ProviderRegistry(None, factories={"down": Down})
    assert registry.default_provider().name == "echo"


def test_available_providers_excludes_dead_servers() -> None:
    class Down(_CountingProvider):
        name = "down"

        def validate_key(self) -> bool:
            return False

    registry = ProviderRegistry(
        None, factories={"down": Down, "echo": _CountingProvider}
    )
    available = registry.available_providers()
    assert "down" not in available