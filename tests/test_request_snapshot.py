"""The request bodies of a standard audit against the honest mock relay are
pinned byte for byte (#341): client changes that must not alter the wire, such
as ``RequestSpec.reasoning_effort`` left at None, are checked against them.

``EKTE_UPDATE_REQUEST_SNAPSHOT=1`` rewrites the snapshot after an intended
change (a new probe, a changed prompt); review the diff before committing it.
"""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path

from ekte.config import AuditOptions
from ekte.models import TargetConfig
from tests._helpers import BASE_URL, DEFAULT_MODEL, MockServer

SNAPSHOT = Path(__file__).parent / "fixtures" / "standard_audit_requests.jsonl"
UPDATE = os.environ.get("EKTE_UPDATE_REQUEST_SNAPSHOT") == "1"


async def test_standard_audit_request_bodies_match_the_snapshot(monkeypatch):
    from ekte.clients import make_client as real
    from ekte.runner import run_audit

    server = MockServer()
    # Every per-run random value is fixed, so the bodies are reproducible.
    monkeypatch.setattr(secrets, "token_hex", lambda n=8: "ab" * n)
    monkeypatch.setattr(
        "ekte.runner.make_client", lambda config, **_: real(config, transport=server.transport)
    )
    await run_audit(
        TargetConfig(name="t", kind="target", base_url=BASE_URL, model=DEFAULT_MODEL),
        AuditOptions(suite="standard"),
        run_nonce="0123456789abcdef",
        use_user_kb=False,
    )
    # Detectors run concurrently, so the order of requests is not stable.
    bodies = sorted(json.dumps(b, sort_keys=True, ensure_ascii=False) for b in server.requests)
    text = "\n".join(bodies) + "\n"
    if UPDATE:
        SNAPSHOT.write_text(text, encoding="utf-8")
    assert bodies, "the audit sent no completion requests"
    assert text == SNAPSHOT.read_text(encoding="utf-8")
