"""Tests for the audit trail: what the kernel records, and the hash chain."""

import errno
import json
import logging
import os
import stat
import sys

import pytest

from titoos import (
    AccessDenied,
    AccessPolicy,
    AuditIntegrityError,
    AuditLog,
    FunctionAgent,
    Integration,
    JsonLinesAuditSink,
    Kernel,
    LoggingAuditSink,
    verify_audit_trail,
)
from titoos.audit import AuditSink

KEY = b"k" * 32
SECRET = "s3cret-user-data"


class Vault(Integration):
    name = "vault"
    operations = ("read", "explode")

    def read(self, key):
        return f"value of {key}"

    def explode(self, key):
        raise RuntimeError(f"cannot open {key}")


def test_kernel_records_calls_and_lifecycle_but_no_user_data():
    audit = AuditLog()
    kernel = Kernel(policy=AccessPolicy({"reader": ["vault"]}), audit=audit)
    kernel.install(Vault())

    def reader(ctx):
        ctx.call("vault", "read", SECRET)
        with pytest.raises(RuntimeError):
            ctx.call("vault", "explode", SECRET)
        with pytest.raises(AccessDenied):
            ctx.call("shell", "run", SECRET)
        ctx.exit()

    def crasher(ctx):
        raise ValueError(SECRET)

    kernel.spawn("reader", reader)
    kernel.spawn("crasher", crasher)
    kernel.run()

    events = audit.recent()
    assert [(e.action, e.actor, e.target, e.outcome) for e in events] == [
        ("agent.registered", "operator", "reader", "ok"),
        ("agent.registered", "operator", "crasher", "ok"),
        ("integration.call", "reader", "vault:read", "ok"),
        ("integration.call", "reader", "vault:explode", "error"),
        ("integration.call", "reader", "shell:run", "denied"),
        ("agent.done", "reader", None, "ok"),
        ("agent.failed", "crasher", None, "error"),
    ]
    assert [e.seq for e in events] == list(range(1, 8))
    assert events[3].details == {"tick": 1, "error": "RuntimeError"}
    assert events[4].details == {"tick": 1, "denied_by": "reader"}
    assert events[6].details == {
        "tick": 1, "error": "ValueError", "restarted": False, "restarts": 0
    }
    assert SECRET not in json.dumps([e.to_dict() for e in events])


def test_spawns_are_attributed_to_the_spawning_agent():
    audit = AuditLog()
    kernel = Kernel(audit=audit)

    def parent(ctx):
        ctx.spawn(FunctionAgent("child", lambda ctx: ctx.exit()))
        ctx.exit()

    kernel.spawn("parent", parent)
    kernel.run()

    (event,) = [e for e in audit.recent() if e.target == "child"]
    assert (event.action, event.actor) == ("agent.registered", "parent")
    assert event.details == {"kind": "FunctionAgent", "parent": "parent", "tick": 1}


@pytest.mark.parametrize("given", ["argument", "subclass"])
def test_restore_is_one_event_not_one_per_agent(given):
    kernel = Kernel()
    for name in ("a", "b"):
        kernel.spawn(name, lambda ctx: ctx.wait())
    kernel.run()
    audit = AuditLog()

    class AuditedKernel(Kernel):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, audit=audit, **kwargs)

    cls, kwargs = (Kernel, {"audit": audit}) if given == "argument" else (AuditedKernel, {})
    restored = cls.restore(
        kernel.snapshot(),
        {"FunctionAgent": lambda name: FunctionAgent(name, lambda ctx: ctx.wait())},
        **kwargs,
    )

    assert restored.audit is audit
    (event,) = audit.recent()
    assert (event.action, event.details) == ("kernel.restored", {"tick": 1, "agents": 2})


def write_trail(path, count=4, key=KEY):
    with AuditLog(JsonLinesAuditSink(path, key=key)) as audit:
        for number in range(count):
            audit.record("test.event", actor=f"agent-{number}", target="vault:read")


def edit(lines):
    record = json.loads(lines[1])
    record["actor"] = "someone-else"
    lines[1] = json.dumps(record, sort_keys=True, separators=(",", ":")).encode() + b"\n"


def delete(lines):
    del lines[1]


def reorder(lines):
    lines[1], lines[2] = lines[2], lines[1]


def insert(lines):
    lines.insert(1, lines[0])


def cut_short(lines):
    lines[-1] = lines[-1][:-10]


def not_a_number(lines):
    lines[1] = lines[1].replace(b'"seq":2', b'"seq":NaN')


# Unclosed, so it is invalid JSON whether or not the parser runs out of stack.
DEEP = b"[" * 100_000 + b"\n"


def nest(lines):
    lines[1] = DEEP


@pytest.mark.parametrize(
    "tamper, line, reason",
    [
        (edit, 2, "hash mismatch"),
        (delete, 2, "chain broken"),
        (reorder, 2, "chain broken"),
        (insert, 2, "chain broken"),
        (cut_short, 4, "cut short"),
        (not_a_number, 2, "not valid JSON"),
        (nest, 2, "not valid JSON"),
    ],
)
def test_verification_names_the_first_tampered_line(tmp_path, tamper, line, reason):
    path = tmp_path / "audit.jsonl"
    write_trail(path)
    assert verify_audit_trail(path, key=KEY).events == 4

    lines = path.read_bytes().splitlines(keepends=True)
    tamper(lines)
    path.write_bytes(b"".join(lines))

    with pytest.raises(AuditIntegrityError, match=reason) as caught:
        verify_audit_trail(path, key=KEY)
    assert caught.value.line == line


@pytest.mark.parametrize("key", [None, KEY], ids=["unkeyed", "keyed"])
@pytest.mark.parametrize("digest", ["é" * 64, "\ud800" * 64, "g" * 64, "a" * 63])
def test_verification_rejects_malformed_hashes(tmp_path, key, digest):
    path = tmp_path / "audit.jsonl"
    write_trail(path, key=key)
    lines = path.read_bytes().splitlines(keepends=True)
    record = json.loads(lines[1])
    record["hash"] = digest
    lines[1] = json.dumps(record, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    path.write_bytes(b"".join(lines))

    with pytest.raises(AuditIntegrityError, match="hash mismatch") as caught:
        verify_audit_trail(path, key=key)
    assert caught.value.line == 2


@pytest.mark.parametrize(
    "rewrite",
    [
        lambda line: b'{"actor":"mallory",' + line[1:],  # json keeps the last "actor"
        lambda line: line.replace(b'"agent-1"', b'"\\u0061gent-1"'),
        lambda line: line.replace(b'","', b'", "', 1),
    ],
    ids=["repeated-key", "escape", "whitespace"],
)
def test_a_line_rewritten_to_equal_data_is_still_caught(tmp_path, rewrite):
    path = tmp_path / "audit.jsonl"
    write_trail(path)
    lines = path.read_bytes().splitlines(keepends=True)
    lines[1] = rewrite(lines[1])
    path.write_bytes(b"".join(lines))

    with pytest.raises(AuditIntegrityError, match="not in canonical form") as caught:
        verify_audit_trail(path, key=KEY)
    assert caught.value.line == 2


def test_a_keyed_chain_cannot_be_rewritten_without_the_key(tmp_path):
    path = tmp_path / "audit.jsonl"
    write_trail(path)
    forged = tmp_path / "forged.jsonl"
    # Rebuild the whole chain, consistently, as someone without the key would.
    with AuditLog(JsonLinesAuditSink(forged)) as audit:
        for record in map(json.loads, path.read_bytes().splitlines()):
            audit.record(record["action"], actor="forger", target=record["target"])

    assert verify_audit_trail(forged).events == 4
    with pytest.raises(AuditIntegrityError, match="or the key is wrong") as caught:
        verify_audit_trail(forged, key=KEY)
    assert caught.value.line == 1


def test_a_reopened_trail_continues_the_chain(tmp_path):
    path = tmp_path / "audit.jsonl"
    write_trail(path, count=2)
    write_trail(path, count=3)

    assert verify_audit_trail(path, key=KEY).events == 5


@pytest.mark.parametrize(
    "content, reason",
    [
        (b'{"hash": "', "partial record"),
        (b"not an audit record\n", "not a chained audit record"),
        (DEEP, "not a chained audit record"),
    ],
)
def test_a_trail_that_does_not_end_in_a_record_is_not_extended(tmp_path, content, reason):
    path = tmp_path / "audit.jsonl"
    write_trail(path, count=1)
    with open(path, "ab") as stream:
        stream.write(content)
    before = path.read_bytes()

    with pytest.raises(AuditIntegrityError, match=reason):
        JsonLinesAuditSink(path, key=KEY)
    assert path.read_bytes() == before


def test_a_rotated_trail_is_verified_from_the_previous_file_s_last_hash(tmp_path):
    path = tmp_path / "audit.jsonl"
    rotated = tmp_path / "audit.jsonl.1"
    with AuditLog(JsonLinesAuditSink(path, key=KEY)) as audit:
        audit.record("before", actor="a")
        audit.record("before", actor="b")
        # copytruncate-style rotation while the sink keeps appending.
        rotated.write_bytes(path.read_bytes())
        os.truncate(path, 0)
        audit.record("after", actor="c")

    first = verify_audit_trail(rotated, key=KEY)
    assert first.events == 2
    assert verify_audit_trail(path, key=KEY, start=first.last_hash).events == 1
    with pytest.raises(AuditIntegrityError, match="chain broken"):
        verify_audit_trail(path, key=KEY)


def test_a_sink_opened_on_an_emptied_file_starts_a_new_chain(tmp_path):
    path = tmp_path / "audit.jsonl"
    write_trail(path, count=2)
    previous = verify_audit_trail(path, key=KEY)
    os.truncate(path, 0)  # rotated while no sink had the file open
    write_trail(path, count=1)

    with pytest.raises(AuditIntegrityError, match="starts a new chain") as caught:
        verify_audit_trail(path, key=KEY, start=previous.last_hash)
    assert caught.value.line == 1
    assert verify_audit_trail(path, key=KEY).events == 1


@pytest.mark.parametrize("written", [0, 10], ids=["nothing-written", "partly-written"])
def test_a_failed_write_after_rotation_is_rolled_back(tmp_path, monkeypatch, written):
    path = tmp_path / "audit.jsonl"
    with AuditLog(JsonLinesAuditSink(path, key=KEY)) as audit:
        audit.record("before", actor="a")
        rotated = verify_audit_trail(path, key=KEY)
        os.truncate(path, 0)  # copytruncate

        def disk_full(fd, data):
            os.write(fd, data[:written])
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr("titoos.audit._write_all", disk_full)
        audit.record("lost", actor="b")
        assert path.read_bytes() == b""
        assert not audit.healthy

        monkeypatch.undo()
        audit.record("after", actor="c")

    assert audit.healthy
    assert verify_audit_trail(path, key=KEY, start=rotated.last_hash).events == 1


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_trail_is_readable_by_its_owner_only(tmp_path):
    path = tmp_path / "audit.jsonl"
    write_trail(path, count=1)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


class FlakySink(AuditSink):
    def __init__(self):
        self.fail = True
        self.events = []

    def write(self, event):
        if self.fail:
            raise OSError("disk full")
        self.events.append(event.seq)


def test_a_failing_sink_never_reaches_the_kernel_and_is_reported(caplog):
    sink = FlakySink()
    audit = AuditLog(sink)
    kernel = Kernel(audit=audit)
    kernel.spawn("worker", lambda ctx: ctx.exit())

    with caplog.at_level(logging.ERROR, logger="titoos.audit"):
        kernel.run()

    assert kernel.get("worker").state.value == "done"
    assert not audit.healthy
    assert audit.sink_errors == 2
    assert audit.last_error == "FlakySink: OSError: disk full"
    assert len([r for r in caplog.records if r.name == "titoos.audit"]) == 1

    sink.fail = False
    audit.record("test.event", actor="operator")
    assert audit.healthy
    assert sink.events == [3]
    assert len(audit.recent()) == 3


def test_logging_sink_emits_one_json_record_per_event(caplog):
    audit = AuditLog(LoggingAuditSink())
    with caplog.at_level(logging.INFO, logger="titoos.audit.events"):
        event = audit.record("gui.step", actor="alice", tick=3)

    (record,) = caplog.records
    assert json.loads(record.getMessage()) == event.to_dict()
    assert record.audit_event["actor"] == "alice"


def test_details_are_reduced_to_json_safe_values():
    audit = AuditLog()
    event = audit.record(
        "test.event", actor="operator", ratio=float("nan"), tags=("a", "b"), obj=object()
    )
    assert event.details["ratio"] == "nan"
    assert event.details["tags"] == ["a", "b"]
    assert event.details["obj"].startswith("<object object at")
    json.dumps(event.to_dict(), allow_nan=False)


def test_audit_log_keeps_the_most_recent_events():
    audit = AuditLog(keep=2)
    for number in range(3):
        audit.record("test.event", actor=str(number))
    assert [e.actor for e in audit.recent()] == ["1", "2"]
    assert [e.actor for e in audit.recent(1)] == ["2"]


def test_short_keys_are_refused(tmp_path):
    with pytest.raises(ValueError, match="at least 16 bytes"):
        JsonLinesAuditSink(tmp_path / "audit.jsonl", key="short")
