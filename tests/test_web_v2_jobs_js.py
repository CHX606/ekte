"""The list helper of the Jobs page (ekte/web/static/v2/jobs.js) under node (#160, #327):
EkteJobs.progress() counts a run's progress from its event stream as the
server counts it for /api/jobs (ekte/web/jobs.py track_progress /
progress_pct), and init(list, {poll: false}) never polls: the page hands in
the jobs with set()."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from ekte.web import jobs
from tests._helpers import run_subprocess

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node to evaluate the UI's JS")

STATIC = Path(__file__).resolve().parent.parent / "ekte" / "web" / "static" / "v2"

_JS = r"""
const path = require("path");
const timers = [], fetched = [];
const handlers = {}, streams = [];
global.window = { addEventListener(name, fn) { (handlers[name] = handlers[name] || []).push(fn); } };
global.EventSource = function (url) { this.url = url; this.closed = false; streams.push(this); };
global.EventSource.prototype.close = function () { this.closed = true; };
global.document = { hidden: false, addEventListener() {}, activeElement: null };
global.setTimeout = (fn, ms) => { timers.push(ms); return timers.length; };
global.clearTimeout = () => {};
global.fetch = (url) => { fetched.push(url); return Promise.resolve({ ok: true, json: () => ({ jobs: [] }) }); };
require(path.join(process.argv[1], "fmt.js"));
require(path.join(process.argv[1], "jobs.js"));
const J = window.EkteJobs;
const body = new Function("J", "timers", "fetched", "handlers", "streams",
  "return (async () => {" + process.argv[2] + "})();");
body(J, timers, fetched, handlers, streams).then((out) => console.log(JSON.stringify(out === undefined ? null : out)),
  (err) => { console.error(err && err.stack || err); process.exit(1); });
"""


def run(body: str) -> Any:
    out = run_subprocess(["node", "-e", _JS, str(STATIC), body],
                         capture_output=True, text=True, encoding="utf-8", check=True).stdout
    return json.loads(out)


# one run's events as the stream sends them (request_done records batched into "requests")
EVENTS: list[dict[str, Any]] = [
    {"type": "queued", "waiting_for": ["relay.example"]},
    {"type": "running"},
    {"type": "start", "total": 4, "probe_requests": 8},
    {"type": "detector_start", "id": "identity"},
    {"type": "detector_done", "id": "identity", "index": 0},
    {"type": "detector_start", "id": "performance"},
    {"type": "requests", "records": [{"detector": "performance", "endpoint": "target"}] * 3
     + [{"detector": "performance", "endpoint": "baseline"}, {"detector": "identity", "endpoint": "target"}]},
    {"type": "requests", "records": [{"detector": "performance", "endpoint": "target"}] * 2},
    {"type": "detector_done", "id": "performance", "index": 1},
    {"type": "detector_start", "id": "capability"},
    {"type": "detector_done", "id": "capability", "index": 2},
    {"type": "done"},
]


def _server_pcts() -> list[int]:
    state: dict[str, Any] = {}
    out = []
    for ev in EVENTS:
        if ev["type"] == "requests":
            for rec in ev["records"]:
                jobs.track_progress(state, {"type": "request_done", "record": rec})
        else:
            jobs.track_progress(state, ev)
        out.append(jobs.progress_pct(state))
    return out


def test_progress_counts_as_the_server_does():
    got = run(f"""
      const p = J.progress(), out = [];
      for (const ev of {json.dumps(EVENTS)}) {{ p.add(ev); out.push([p.pct(), p.status(), p.known(), p.counts()]); }}
      p.add(null); p.add("x");
      return out;
    """)
    assert [g[0] for g in got] == _server_pcts()
    assert [g[1] for g in got][:3] == ["queued", "running", "running"] and got[-1][1] == "done"
    assert [g[2] for g in got][:3] == [False, False, True]
    assert max(g[0] for g in got) <= 99
    assert got[5][3] == {"done": 1, "total": 4, "current": "performance"} and got[-1][3]["done"] == 3


def test_poll_false_never_polls_and_shows_what_it_is_given():
    got = run("""
      const list = { innerHTML: "", contains: () => false, addEventListener() {}, querySelector: () => null };
      const seen = [];
      const j = J.init(list, { kind: "monitor", poll: false, onChange: (a, n) => seen.push([a, n]) });
      await Promise.resolve();
      j.set([{ id: "monitor-1", kind: "monitor", watch_id: 1, status: "running", progress: 40 },
             { id: "job-2", kind: "audit", status: "running" }]);
      j.set([]);
      return { timers, fetched, seen, rows: j.rows() };
    """)
    assert got["fetched"] == [] and got["timers"] == []
    assert got["seen"] == [[1, 1], [0, 0]]
    assert got["rows"] == []


def test_polling_stays_the_default():
    got = run("""
      const list = { innerHTML: "", contains: () => false, addEventListener() {}, querySelector: () => null };
      J.init(list, {});
      await new Promise((r) => setImmediate(r));
      return { timers, fetched };
    """)
    assert got["fetched"] == ["/api/jobs"] and got["timers"]


def test_live_mode_reads_jobs_on_the_change_signal_and_follows_streams():
    """The Audit page (#161): /api/jobs once at start and on every ekte:live,
    progress from each active run's event stream, nothing on a timer."""
    got = run("""
      let answer = [{ id: "job-1", kind: "audit", status: "running", progress: 0 }];
      global.fetch = (url) => { fetched.push(url); return Promise.resolve({ ok: true, json: () => ({ jobs: answer }) }); };
      const list = { innerHTML: "", contains: () => false, addEventListener() {}, querySelector: () => null };
      const j = J.init(list, { kind: "audit", live: true });
      await new Promise((r) => setImmediate(r));
      const first = { fetched: fetched.slice(), streams: streams.map((s) => s.url) };
      const es = streams[0];
      es.onmessage({ data: JSON.stringify({ type: "running" }) });
      es.onmessage({ data: JSON.stringify({ type: "start", total: 4 }) });
      es.onmessage({ data: JSON.stringify({ type: "detector_done", index: 1 }) });
      const row = j.rows()[0];
      answer = [];
      handlers["ekte:live"].forEach((fn) => fn());
      await new Promise((r) => setImmediate(r));
      return { first, timers, fetched, pct: row.progress, done: row.done, closed: es.closed, rows: j.rows() };
    """)
    assert got["first"] == {"fetched": ["/api/jobs"], "streams": ["/api/jobs/job-1/events"]}
    assert got["timers"] == []
    assert got["fetched"] == ["/api/jobs", "/api/jobs"]
    assert got["pct"] == 50 and got["done"] == 2
    assert got["closed"] is True and got["rows"] == []


def test_live_mode_streams_running_rows_only_and_rereads_after_done():
    """No stream for a queued run or one the page follows itself; a "done"
    reads /api/jobs at once, again after an answer that was in flight, and
    an answer from before the end does not reopen the stream."""
    got = run("""
      const queue = [];
      global.fetch = (url) => { fetched.push(url);
        return new Promise((resolve) => queue.push(resolve)); };
      const answer = (jobs) => queue.shift()({ ok: true, json: () => ({ jobs }) });
      const tick = () => new Promise((r) => setImmediate(r));
      const list = { innerHTML: "", contains: () => false, addEventListener() {}, querySelector: () => null };
      const run = (id, status) => ({ id, kind: "audit", status, progress: 0 });
      const j = J.init(list, { kind: "audit", live: true, skip: (id) => id === "job-3" });
      answer([run("job-1", "running"), run("job-2", "queued"), run("job-3", "running")]);
      await tick();
      const opened = streams.map((s) => s.url);
      // the change signal asks while the run ends: the stale answer comes back after "done"
      handlers["ekte:live"].forEach((fn) => fn());
      streams[0].onmessage({ data: JSON.stringify({ type: "done" }) });
      const inFlight = fetched.length;
      answer([run("job-1", "running"), run("job-2", "running")]);
      await tick();
      const afterStale = { streams: streams.map((s) => [s.url, s.closed]), fetched: fetched.length };
      answer([run("job-2", "running")]);
      await tick();
      return { opened, inFlight, afterStale, rows: j.rows().map((r) => r.id), timers,
               streams: streams.map((s) => [s.url, s.closed]) };
    """)
    assert got["opened"] == ["/api/jobs/job-1/events"]
    assert got["inFlight"] == 2  # the done joined the refresh in flight ...
    assert got["afterStale"]["fetched"] == 3  # ... which reads once more when it is back
    # job-1 ended: the stale answer did not reopen its stream; job-2 now runs
    assert got["afterStale"]["streams"] == [["/api/jobs/job-1/events", True], ["/api/jobs/job-2/events", False]]
    assert got["rows"] == ["job-2"] and got["timers"] == []


def test_the_jobs_page_follows_the_change_signal():
    """Issue 327: the Jobs page lists both kinds, failed runs apart, and
    reads /api/jobs on the change signal (no timer); the Audit page has no
    list of its own any more, its notice counts from the header's read."""
    page = (STATIC / "jobs.html").read_text(encoding="utf-8")
    assert '<script src="/static/live.js"></script>' in page
    assert 'kind: "all",' in page and "live: true," in page and 'failed: $("failed")' in page
    audit = (STATIC / "index.html").read_text(encoding="utf-8")
    assert "EkteJobs.init" not in audit and '"ekte:jobs"' in audit
    watches = (STATIC / "watches.html").read_text(encoding="utf-8")
    assert "EkteJobs.init" not in watches and 'role="tablist"' not in watches


def _job(id: str, status: str, **kw: Any) -> dict[str, Any]:
    return {"id": id, "kind": "audit", "status": status, "base_url": "https://r.example/v1",
            "model": "m-" + id, **kw}


_LISTS = """
  const el = () => ({ innerHTML: "", hidden: false, contains: () => false, addEventListener() {},
                      querySelector: () => null, querySelectorAll: () => [] });
  const list = el(), failed = el();
"""


def test_the_list_orders_running_before_queued_and_badges_each_kind():
    got = run(_LISTS + """
      const j = J.init(list, { kind: "all", poll: false, failed });
      j.set(@JOBS@);
      return { rows: j.rows().map((r) => r.id), html: list.innerHTML };
    """.replace("@JOBS@", json.dumps([
        _job("q-late", "queued", created=30),
        _job("r-late", "running", started=20, created=5),
        _job("q-early", "queued", created=10),
        {**_job("mon", "running", started=15, created=1), "kind": "monitor", "watch_id": 7, "name": "Nightly"},
        _job("done", "done"),
        _job("cancelled", "cancelled"),
    ])))
    assert got["rows"] == ["mon", "r-late", "q-early", "q-late"]
    rows = got["html"].split("</li>")
    assert 'id="job-mon"' in rows[0] and "Monitor" in rows[0] and 'href="/watches#w-7"' in rows[0]
    assert 'id="job-r-late"' in rows[1] and '<span class="badge grey jkind">' in rows[1] and "Audit" in rows[1]


def test_a_queued_run_links_to_the_run_it_waits_for():
    got = run(_LISTS + """
      const j = J.init(list, { kind: "all", poll: false, failed });
      j.set(@JOBS@);
      return list.innerHTML;
    """.replace("@JOBS@", json.dumps([
        {**_job("monitor-3", "running", started=1), "kind": "monitor", "watch_id": 3, "name": "Nightly"},
        _job("a1", "queued", created=2, waiting_for=["r.example"], blocked_by=["monitor-3"]),
        _job("a2", "queued", created=3, waiting_for=["r.example"], blocked_by=["gone"]),
    ])))
    rows = got.split("</li>")
    assert ("Queued: waiting for the monitor on r.example "
            '<a href="#job-monitor-3" data-jgoto="monitor-3">Nightly</a>') in rows[1]
    # a blocker that is not listed: the generic text
    assert "Queued: another audit is using r.example" in rows[2] and "data-jgoto" not in rows[2]


def test_failed_runs_are_listed_apart_and_can_be_dismissed():
    got = run(_LISTS + """
      const seen = [];
      let emptied = 0;
      global.window.localStorage = { store: {}, getItem(k) { return this.store[k] || null; },
                                     setItem(k, v) { this.store[k] = v; } };
      const handlers = [];
      failed.addEventListener = (t, fn) => handlers.push(fn);
      const j = J.init(list, { kind: "all", poll: false, failed,
        onChange: (a, r, f) => seen.push([a, r, f]), onEmptied: () => emptied++ });
      const all = @JOBS@;
      j.set(all);
      const before = { list: list.innerHTML, failed: failed.innerHTML };
      const btn = { getAttribute: (n) => n === "data-jdismiss" ? "f1" : null };
      handlers[0]({ target: { closest: (sel) => sel === "button[data-jdismiss]" ? btn : null } });
      const after = failed.innerHTML;
      j.set(all);  // a later answer still lists it: it stays dismissed
      return { before, after, again: failed.innerHTML, seen, emptied,
               stored: window.localStorage.store["ekte.jobs.dismissed"] };
    """.replace("@JOBS@", json.dumps([
        _job("r1", "running", started=1),
        _job("f1", "error", error="boom", finished=5),
    ])))
    assert 'id="job-r1"' in got["before"]["list"] and "f1" not in got["before"]["list"]
    assert 'data-jdismiss="f1"' in got["before"]["failed"] and "Audit failed: boom" in got["before"]["failed"]
    assert got["after"] == "" and got["again"] == "" and got["emptied"] == 1
    assert got["seen"][0] == [1, 1, 1] and got["seen"][-1] == [1, 1, 0]
    assert json.loads(got["stored"]) == ["f1"]


def test_a_refused_job_reads_as_a_notice_not_a_failure():
    """#306: a job that ended on a refusal (a re-score that would have no
    score) reads "Not re-scored: <reason>"; a failed one "Audit failed: …"."""
    got = run("""
      const list = { innerHTML: "", contains: () => false, addEventListener() {}, querySelector: () => null };
      const j = J.init(list, { kind: "audit", poll: false });
      await Promise.resolve();
      j.set([{ id: "job-1", kind: "audit", status: "error", refused: true, error: "no score" },
             { id: "job-2", kind: "audit", status: "error", refused: false, error: "Audit failed (KeyError)" },
             { id: "job-3", kind: "audit", status: "error", error: "an older server: no refused field" }]);
      return list.innerHTML;
    """)
    rows = got.split("</li>")
    assert 'class="job refused"' in rows[0] and "Not re-scored: no score" in rows[0]
    assert "Audit failed" not in rows[0]
    assert 'class="job err"' in rows[1] and "Audit failed: Audit failed (KeyError)" in rows[1]
    assert 'class="job err"' in rows[2] and "Audit failed: " in rows[2]
