import threading
from unittest import mock

import pytest

from titoos import Agent, AgentState, Kernel


class Counter(Agent):
    """Steps a fixed number of times, then exits."""

    def __init__(self, name, limit):
        super().__init__(name)
        self.limit = limit
        self.count = 0

    def step(self, ctx):
        self.count += 1
        if self.count >= self.limit:
            ctx.exit()


def test_register_rejects_duplicate_names():
    kernel = Kernel()
    kernel.register(Counter("a", 1))

    with pytest.raises(ValueError):
        kernel.register(Counter("a", 1))


def test_run_stops_when_all_agents_are_done():
    kernel = Kernel()
    short = kernel.register(Counter("short", 2))
    long = kernel.register(Counter("long", 3))

    reports = kernel.run(max_ticks=10)

    assert len(reports) == 3
    assert kernel.tick == 3
    assert short.count == 2 and long.count == 3
    assert short.state is AgentState.DONE and long.state is AgentState.DONE
    assert reports[-1].ran == ("long",)


def test_done_agent_mailbox_is_unregistered():
    kernel = Kernel()
    kernel.register(Counter("done", 1))

    kernel.run(max_ticks=1)

    assert "done" not in kernel.bus.mailboxes()
    with pytest.raises(KeyError):
        kernel.bus.post("sender", "done", "late")


def test_get_unknown_agent_names_the_registered_ones():
    kernel = Kernel()
    kernel.register(Counter("alpha", 1))

    with pytest.raises(KeyError) as error:
        kernel.get("alfa")

    assert "alfa" in str(error.value)
    assert "registered: alpha" in str(error.value)


def test_run_respects_max_ticks():
    kernel = Kernel()
    forever = kernel.register(Counter("forever", 1_000))

    kernel.run(max_ticks=5)

    assert kernel.tick == 5
    assert forever.count == 5
    assert forever.state is AgentState.READY


def test_failing_agent_is_isolated():
    kernel = Kernel()

    def boom(ctx):
        raise RuntimeError("boom")

    kernel.spawn("boom", boom)
    survivor = kernel.register(Counter("survivor", 2))

    reports = kernel.run(max_ticks=10)

    assert kernel.get("boom").state is AgentState.FAILED
    assert survivor.count == 2
    assert [name for name, _ in kernel.errors] == ["boom"]
    assert reports[0].failed == ("boom",)
    assert reports[1].ran == ("survivor",)


def test_failed_agent_mailbox_is_unregistered():
    kernel = Kernel()

    def boom(ctx):
        raise RuntimeError("boom")

    kernel.spawn("boom", boom)
    kernel.run(max_ticks=1)

    assert "boom" not in kernel.bus.mailboxes()
    with pytest.raises(KeyError):
        kernel.bus.post("sender", "boom", "late")


def test_agents_exchange_messages_across_ticks():
    kernel = Kernel()
    received = []

    def pinger(ctx):
        if ctx.tick == 1:
            ctx.send("ponger", "ping")
            return
        if ctx.inbox:
            received.extend(m.payload for m in ctx.inbox)
            ctx.exit()

    def ponger(ctx):
        for message in ctx.inbox:
            ctx.send(message.sender, "pong")
            ctx.exit()

    kernel.spawn("pinger", pinger)
    kernel.spawn("ponger", ponger)

    kernel.run(max_ticks=10)

    assert received == ["pong"]


def test_agent_can_spawn_another_agent():
    kernel = Kernel()

    def parent(ctx):
        ctx.spawn(Counter("child", 1))
        ctx.exit()

    kernel.spawn("parent", parent)
    kernel.run(max_ticks=5)

    assert kernel.get("child").count == 1
    assert kernel.get("child").state is AgentState.DONE


def test_send_to_an_unknown_agent_fails_the_step_but_keeps_earlier_mail():
    kernel = Kernel()

    def sender(ctx):
        ctx.send("sink", "first")
        ctx.send("nobody", "lost")

    kernel.spawn("sender", sender)
    kernel.spawn("sink", lambda ctx: ctx.wait())

    (report,) = kernel.run(max_ticks=1)

    assert report.failed == ("sender",)
    (name, error), = kernel.errors
    assert name == "sender" and isinstance(error, KeyError)
    assert "unknown recipient: 'nobody'" in str(error)
    assert [m.payload for m in kernel.bus.receive("sink")] == ["first"]


def test_mail_for_an_agent_unregistered_mid_tick_is_dropped():
    kernel = Kernel()

    def sender(ctx):
        ctx.send("doomed", "hi")
        ctx.exit()

    def reaper(ctx):
        ctx.kernel.unregister("doomed")
        ctx.exit()

    kernel.spawn("sender", sender)
    kernel.spawn("reaper", reaper)
    kernel.spawn("doomed", lambda ctx: ctx.wait())

    kernel.run(max_ticks=3)

    assert kernel.errors == []
    assert "doomed" not in kernel.bus.mailboxes()


@pytest.mark.parametrize("max_workers", [1, 4])
def test_staged_mail_is_not_delivered_to_a_replacement(max_workers):
    kernel = Kernel(max_workers=max_workers)
    sent = threading.Event()

    def sender(ctx):
        ctx.send("worker", "old")
        ctx.broadcast("news")
        sent.set()
        ctx.exit()

    def replace(ctx):
        assert sent.wait(timeout=5)
        ctx.kernel.unregister("worker")
        ctx.kernel.spawn("worker", lambda ctx: ctx.wait())
        ctx.send("worker", "new")
        ctx.kernel.bus.register("worker")
        ctx.send("worker", "also new")
        ctx.exit()

    kernel.spawn("sender", sender)
    kernel.spawn("replacer", replace)
    kernel.spawn("worker", lambda ctx: ctx.wait())

    with kernel:
        kernel.run(max_ticks=1)

    assert kernel.errors == []
    assert [m.payload for m in kernel.bus.receive("worker")] == [
        "news", "new", "also new"
    ]


def test_staged_mail_is_not_delivered_after_mailboxes_are_loaded():
    kernel = Kernel()

    def sender(ctx):
        ctx.send("worker", "old")
        ctx.kernel.bus.load(ctx.kernel.bus.dump())
        ctx.send("worker", "new")
        ctx.exit()

    kernel.spawn("sender", sender)
    kernel.spawn("worker", lambda ctx: ctx.wait())
    kernel.run(max_ticks=1)

    assert kernel.errors == []
    assert [m.payload for m in kernel.bus.receive("worker")] == ["new"]


def test_a_context_kept_past_its_tick_still_sends():
    kernel = Kernel()
    kept = []

    def keeper(ctx):
        kept.append(ctx)
        ctx.exit()

    kernel.spawn("keeper", keeper)
    kernel.spawn("sink", lambda ctx: ctx.wait())
    kernel.run(max_ticks=1)

    kept[0].send("sink", "late")

    assert [m.payload for m in kernel.bus.receive("sink")] == ["late"]


def test_base_agent_step_is_abstract():
    kernel = Kernel()
    kernel.register(Agent("bare"))

    kernel.run(max_ticks=1)

    assert kernel.get("bare").state is AgentState.FAILED
    assert isinstance(kernel.errors[0][1], NotImplementedError)


def test_negative_max_ticks_rejected():
    with pytest.raises(ValueError):
        Kernel().run(max_ticks=-1)


def test_run_calls_an_overridden_step_once_per_tick():
    class CountingKernel(Kernel):
        steps = 0

        def step(self):
            self.steps += 1
            return super().step()

    kernel = CountingKernel()
    kernel.register(Counter("a", 3))

    reports = kernel.run(max_ticks=10)

    assert kernel.steps == len(reports) == 3


@pytest.mark.parametrize("on_class", [False, True], ids=["instance", "class"])
def test_run_calls_a_patched_step_once_per_tick(on_class):
    kernel = Kernel()
    kernel.register(Counter("a", 3))
    if on_class:
        patch = mock.patch.object(Kernel, "step", autospec=True, side_effect=Kernel.step)
    else:
        patch = mock.patch.object(kernel, "step", wraps=kernel.step)

    with patch as spy:
        reports = kernel.run(max_ticks=10)

    assert spy.call_count == len(reports) == 3
