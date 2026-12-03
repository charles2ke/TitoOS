import json
import os
import stat
import sys

import pytest

from titoos import (
    Agent,
    AgentState,
    Kernel,
    RestartPolicy,
    Snapshot,
    SnapshotIntegrityError,
    StopReason,
)


class Accumulator(Agent):
    """Sums the numbers it is sent, persisting the running total."""

    def __init__(self, name, total=0):
        super().__init__(name)
        self.total = total

    def step(self, ctx):
        for message in ctx.inbox:
            self.total += message.payload
        ctx.wait()

    def save_state(self):
        return {"total": self.total}

    def load_state(self, data):
        self.total = data["total"]


FACTORIES = {"Accumulator": Accumulator}


def test_snapshot_captures_tick_agents_and_state():
    kernel = Kernel()
    acc = kernel.register(Accumulator("acc"))
    kernel.spawn("feeder", lambda ctx: (ctx.send("acc", 5), ctx.exit()))

    kernel.run(max_ticks=5)
    snapshot = kernel.snapshot()

    assert snapshot.tick == kernel.tick
    assert acc.total == 5
    record = next(r for r in snapshot.agents if r.name == "acc")
    assert record.kind == "Accumulator"
    assert record.data == {"total": 5}
    assert record.state == AgentState.WAITING.value


def test_restore_round_trips_agent_state():
    kernel = Kernel()
    kernel.register(Accumulator("acc", total=7))
    kernel.run(max_ticks=2)

    restored = Kernel.restore(kernel.snapshot(), FACTORIES)

    assert restored.tick == kernel.tick
    assert restored.get("acc").total == 7
    assert restored.get("acc").state is AgentState.WAITING


def test_restored_kernel_continues_the_workflow():
    kernel = Kernel()
    kernel.register(Accumulator("acc"))
    kernel.spawn("feeder", lambda ctx: (ctx.send("acc", 10), ctx.exit()))
    kernel.run(max_ticks=5)
    assert kernel.get("acc").total == 10

    restored = Kernel.restore(kernel.snapshot(), FACTORIES)
    restored.spawn("feeder2", lambda ctx: (ctx.send("acc", 32), ctx.exit()))
    restored.run(max_ticks=5)

    assert restored.get("acc").total == 42


def test_pending_messages_survive_a_snapshot():
    kernel = Kernel()
    kernel.register(Accumulator("acc"))
    kernel.spawn("feeder", lambda ctx: (ctx.send("acc", 3), ctx.exit()))

    kernel.step()  # feeder sends; the message is still pending
    snapshot = kernel.snapshot()

    assert [m.payload for m in snapshot.mailboxes["acc"]] == [3]

    restored = Kernel.restore(snapshot, FACTORIES)
    restored.run(max_ticks=5)

    assert restored.get("acc").total == 3


def test_json_round_trip():
    kernel = Kernel()
    kernel.register(Accumulator("acc", total=11))
    kernel.spawn("feeder", lambda ctx: (ctx.send("acc", 4), ctx.exit()))
    kernel.step()

    text = kernel.snapshot().to_json()
    snapshot = Snapshot.from_json(text)
    restored = Kernel.restore(snapshot, FACTORIES)
    restored.run(max_ticks=5)

    assert restored.get("acc").total == 15


def test_snapshot_preserves_supervision_metadata():
    class Flaky(Accumulator):
        restart_policy = RestartPolicy.ON_FAILURE

        def step(self, ctx):
            if self.restarts == 0:
                raise RuntimeError("boom")
            ctx.wait()

    kernel = Kernel()

    def parent(ctx):
        ctx.spawn(Flaky("child"))
        ctx.exit()

    kernel.spawn("parent", parent)
    kernel.run(max_ticks=5)

    record = next(r for r in kernel.snapshot().agents if r.name == "child")
    assert record.parent == "parent"
    assert record.restarts == 1

    restored = Kernel.restore(kernel.snapshot(), {"Flaky": Flaky})
    assert restored.get("child").parent == "parent"
    assert restored.get("child").restarts == 1


def test_restore_rejects_unknown_agent_kind():
    kernel = Kernel()
    kernel.register(Accumulator("acc"))

    with pytest.raises(KeyError, match="Accumulator"):
        Kernel.restore(kernel.snapshot(), {})


def test_restore_rejects_a_factory_that_renames_the_agent():
    kernel = Kernel()
    kernel.register(Accumulator("acc"))

    with pytest.raises(ValueError, match="expected 'acc'"):
        Kernel.restore(kernel.snapshot(), {"Accumulator": lambda name: Accumulator("wrong")})


def test_snapshot_refuses_while_an_agent_is_running():
    kernel = Kernel()
    captured = []

    def sneaky(ctx):
        try:
            ctx.kernel.snapshot()
        except RuntimeError as exc:
            captured.append(str(exc))
        ctx.exit()

    kernel.spawn("sneaky", sneaky)
    kernel.run(max_ticks=2)

    assert captured and "cannot snapshot while agents are running" in captured[0]


def test_snapshot_version_is_checked():
    kernel = Kernel()
    kernel.register(Accumulator("acc"))
    data = kernel.snapshot().to_dict()
    data["version"] = 999

    with pytest.raises(ValueError, match="unsupported snapshot version"):
        Snapshot.from_dict(data)


def test_finished_agents_are_restored_without_a_mailbox():
    kernel = Kernel()
    kernel.spawn("transient", lambda ctx: ctx.exit())
    kernel.register(Accumulator("acc"))
    kernel.run(max_ticks=3)

    restored = Kernel.restore(kernel.snapshot(), FACTORIES)

    assert restored.get("transient").state is AgentState.DONE
    assert "transient" not in restored.bus.mailboxes()
    assert "acc" in restored.bus.mailboxes()


def test_default_agent_saves_no_state():
    class Bare(Agent):
        def step(self, ctx):
            ctx.exit()

    kernel = Kernel()
    kernel.register(Bare("bare"))

    record = next(r for r in kernel.snapshot().agents if r.name == "bare")
    assert record.data == {}


def test_restored_kernel_reports_quiescence():
    kernel = Kernel()
    kernel.register(Accumulator("acc"))
    kernel.run(max_ticks=3)

    restored = Kernel.restore(kernel.snapshot(), FACTORIES)
    restored.run(max_ticks=10)

    assert restored.stop_reason is StopReason.QUIESCENT
    assert restored.tick == kernel.tick  # nothing left to do, no ticks burned


KEY = b"k" * 32
OTHER_KEY = b"o" * 32


def saved_kernel():
    kernel = Kernel()
    kernel.register(Accumulator("acc", total=5))
    return kernel.snapshot()


def test_signed_snapshot_round_trips():
    text = saved_kernel().to_json(key=KEY)

    restored = Kernel.restore(Snapshot.from_json(text, key=KEY), FACTORIES)

    assert restored.get("acc").total == 5
    assert json.loads(text)["signature"]["alg"] == "HMAC-SHA256"


def raise_total(data):
    data["agents"][0]["data"]["total"] = 1_000_000


def add_agent(data):
    data["agents"].append(dict(data["agents"][0], name="intruder"))


def drop_signature_value(data):
    del data["signature"]["value"]


def swap_algorithm(data):
    data["signature"]["alg"] = "none"


@pytest.mark.parametrize("tamper", [raise_total, add_agent, drop_signature_value, swap_algorithm])
def test_a_modified_snapshot_is_refused(tamper):
    data = json.loads(saved_kernel().to_json(key=KEY))
    tamper(data)

    with pytest.raises(SnapshotIntegrityError):
        Snapshot.from_dict(data, key=KEY)


@pytest.mark.parametrize(
    "value", ["é" * 64, "\ud800" * 64, "g" * 64, "a" * 63, "a" * 65, ""],
    ids=["non-ascii", "surrogate", "non-hex", "short", "long", "empty"],
)
def test_a_malformed_signature_value_is_refused(value):
    data = saved_kernel().to_dict(key=KEY)
    data["signature"]["value"] = value

    with pytest.raises(SnapshotIntegrityError, match="malformed"):
        Snapshot.from_dict(data, key=KEY)
    with pytest.raises(SnapshotIntegrityError, match="malformed"):
        Snapshot.from_json(json.dumps(data), key=KEY)


def test_a_snapshot_is_refused_under_the_wrong_key_or_unsigned():
    with pytest.raises(SnapshotIntegrityError, match="does not match"):
        Snapshot.from_json(saved_kernel().to_json(key=KEY), key=OTHER_KEY)
    with pytest.raises(SnapshotIntegrityError, match="not signed"):
        Snapshot.from_json(saved_kernel().to_json(), key=KEY)


def test_signatures_are_ignored_when_no_key_is_given():
    snapshot = Snapshot.from_json(saved_kernel().to_json(key=KEY))
    assert snapshot.agents[0].data == {"total": 5}


def test_a_key_ring_verifies_by_key_id():
    ring = {"2026-01": KEY, "2026-07": OTHER_KEY}
    text = saved_kernel().to_json(key=OTHER_KEY, key_id="2026-07")

    assert Snapshot.from_json(text, key=ring).tick == 0
    with pytest.raises(SnapshotIntegrityError, match="unknown key '2026-07'"):
        Snapshot.from_json(text, key={"2026-01": KEY})
    with pytest.raises(SnapshotIntegrityError, match="names no key_id"):
        Snapshot.from_json(saved_kernel().to_json(key=KEY), key=ring)
    # The key id is signed too: relabelling a snapshot breaks it.
    relabelled = json.loads(text)
    relabelled["signature"]["key_id"] = "2026-01"
    with pytest.raises(SnapshotIntegrityError, match="does not match"):
        Snapshot.from_dict(relabelled, key={"2026-01": OTHER_KEY})


def test_save_and_load_a_signed_snapshot(tmp_path):
    path = tmp_path / "state.json"
    path.write_text("old")

    saved_kernel().save(path, key=KEY)

    assert Snapshot.load(path, key=KEY).agents[0].data == {"total": 5}
    assert os.listdir(tmp_path) == ["state.json"]
    if sys.platform != "win32":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_a_failed_save_leaves_the_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    path.write_text("old")

    def fail(source, target):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        saved_kernel().save(path)

    assert path.read_text() == "old"
    assert os.listdir(tmp_path) == ["state.json"]
