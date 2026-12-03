"""Shared test fixtures: a configurable in-process mock OpenAI-compatible server.

Tests never touch the network. We inject an ``httpx.MockTransport`` into the real
:class:`OpenAICompatibleClient`, so the client, SSE parsing, and detectors all run
against deterministic, scenario-driven responses. The :class:`MockServer` exposes
knobs to reproduce the divergences ekte hunts for: model downgrade, context
truncation, fake streaming, missing/inflated usage, tool calls, and JSON mode.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from ekte.clients import OpenAICompatibleClient
from ekte.config import AuditOptions
from ekte.context import AuditContext
from ekte.knowledge import load_knowledge_base
from ekte.models import TargetConfig
from tests._helpers import (  # noqa: F401
    BASE_URL,
    DEFAULT_MODEL,
    REASONING_MODEL,
    MockServer,
    install_virtual_clock,
    reasoning_control,
    reasoning_profile,
)

# per-step results of the a11y suite (EKTE_A11Y_RESULTS); registered here so
# the pytest-xdist controller loads it too
pytest_plugins = ["tests.a11y.results"]


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture
def mock_server() -> MockServer:
    """An honest mock relay; mutate its knobs in the test to inject a scenario."""
    return MockServer()


@pytest.fixture
def virtual_clock(monkeypatch) -> None:
    """MockServer thinking time moves the clients' clock instead of sleeping
    (see ``tests._helpers.install_virtual_clock``)."""
    install_virtual_clock(monkeypatch)


@pytest.fixture
def reasoning_protocol() -> str:
    """Wire protocol of ``reasoning_server`` / ``reasoning_audit_context``:
    "openai" (Chat Completions). Parametrize it for the others, e.g.
    ``@pytest.mark.parametrize("reasoning_protocol", ["anthropic", "responses"])``."""
    return "openai"


@pytest.fixture
def reasoning_server(virtual_clock, reasoning_protocol: str) -> MockServer:
    """An honest relay serving a reasoning model as ``reasoning_control()``
    describes it (low/medium/high, default medium, no visible text) on
    ``reasoning_protocol``, on the virtual clock; mutate its reasoning knobs in
    the test."""
    return MockServer.for_reasoning(reasoning_control(), protocol=reasoning_protocol)


@pytest.fixture
async def reasoning_audit_context(
    reasoning_server: MockServer, knowledge_base
) -> Iterator[AuditContext]:
    """An AuditContext against ``reasoning_server`` whose profile is
    ``reasoning_profile()``, with the client of ``reasoning_protocol`` fitted as
    the runner fits it. Replace ``ctx.profile`` (and the server's knobs) for
    another profile."""
    from ekte.clients import make_client
    from ekte.runner import _fit_client

    target = TargetConfig(
        name="target",
        kind="target",
        base_url=BASE_URL,
        api_key="sk-test-secret-key-do-not-leak",
        model=REASONING_MODEL,
        api="auto" if reasoning_server.protocol == "openai" else reasoning_server.protocol,
    )
    profile = reasoning_profile()
    async with make_client(target, transport=reasoning_server.transport) as c:
        _fit_client(c, profile)
        yield AuditContext(
            target=target,
            client=c,
            options=AuditOptions(suite="deep"),
            kb=knowledge_base,
            profile=profile,
        )


@pytest.fixture(autouse=True)
def _close_read_connections():
    """Close the reused read-only SQLite connections (ekte.datadir) after each
    test: tests switch data directories, and each would keep its files open."""
    yield
    from ekte import datadir

    datadir.close_read_connections()


@pytest.fixture(scope="session", autouse=True)
def _isolated_data_dir(tmp_path_factory):
    """Keep every test away from the developer's real ~/.ekte (history,
    watches and the user knowledge base in kb.db). Tests that need their own
    directory still monkeypatch EKTE_DATA_DIR per test."""
    import os

    saved = {k: os.environ.get(k) for k in ("EKTE_DATA_DIR", "EKTE_KB_DIR", "EKTE_NO_USER_KB",
                                            "EKTE_AUTO_RESCORE")}
    os.environ["EKTE_DATA_DIR"] = str(tmp_path_factory.mktemp("ekte-data"))
    # No automatic re-score of saved runs at server start (#168), except
    # where a test turns it on.
    os.environ["EKTE_AUTO_RESCORE"] = "0"
    os.environ.pop("EKTE_KB_DIR", None)
    os.environ.pop("EKTE_NO_USER_KB", None)
    yield
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture(scope="session")
def _bench_history(tmp_path_factory):
    """The 20k-run benchmark fixture, built once per session (tests/bench_report.py)."""
    from tests import bench_report

    return bench_report.build_fixture(tmp_path_factory.mktemp("bench"))


@pytest.fixture
def bench_data(request, monkeypatch):
    """EKTE_DATA_DIR on the shared 20k-run fixture, for the budget tests
    (@pytest.mark.slow). Skips unless EKTE_BENCH=1; the tests only read it."""
    from tests import bench_report

    if not bench_report.enabled():
        pytest.skip("set EKTE_BENCH=1 to run the 20k-run benchmark")
    path = request.getfixturevalue("_bench_history")
    monkeypatch.setenv("EKTE_DATA_DIR", str(path))
    return path


@pytest.fixture(scope="session")
def knowledge_base(_isolated_data_dir):
    """The packaged knowledge base (loaded once)."""
    return load_knowledge_base()


@pytest.fixture
def target_config() -> TargetConfig:
    return TargetConfig(
        name="target",
        kind="target",
        base_url=BASE_URL,
        api_key="sk-test-secret-key-do-not-leak",
        model=DEFAULT_MODEL,
    )


@pytest.fixture
async def client(
    mock_server: MockServer, target_config: TargetConfig
) -> Iterator[OpenAICompatibleClient]:
    """An opened client wired to the mock server's transport."""
    async with OpenAICompatibleClient(target_config, transport=mock_server.transport) as c:
        yield c


@pytest.fixture
async def audit_context(
    mock_server: MockServer,
    target_config: TargetConfig,
    knowledge_base,
) -> Iterator[AuditContext]:
    """A fully-formed AuditContext for exercising detectors against the mock."""
    async with OpenAICompatibleClient(target_config, transport=mock_server.transport) as c:
        ctx = AuditContext(
            target=target_config,
            client=c,
            options=AuditOptions(suite="full"),
            kb=knowledge_base,
            profile=knowledge_base.resolve(target_config.model),
        )
        yield ctx


@pytest.fixture(autouse=True)
def _master_key(monkeypatch):
    """Each test starts with a fresh master key held in memory (as after the
    user entered it), and EKTE_SECRET_KEY unset. Tests of the locked or
    first-run states call ``vault.reset_state()`` themselves."""
    monkeypatch.delenv("EKTE_SECRET_KEY", raising=False)
    try:
        from ekte import secretbox
        from ekte.web.masterkey import vault
    except ImportError:  # pragma: no cover - the web extra is not installed
        yield
        return
    import contextlib

    vault.reset_state()
    with contextlib.suppress(secretbox.SecretError):  # cryptography missing
        secretbox.unlock(secretbox.SecretBox([secretbox.generate_key()], "test"))
    yield
    vault.reset_state()
