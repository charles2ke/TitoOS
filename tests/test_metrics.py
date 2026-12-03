"""Tests for the Prometheus metrics registry and the series a kernel keeps."""

import logging

import pytest

import titoos
from titoos import (
    AccessDenied,
    AccessPolicy,
    Agent,
    AuditLog,
    Integration,
    IntegrationError,
    Kernel,
    Metrics,
    RestartPolicy,
)
from titoos.audit import AuditSink


def samples(metrics):
    """``{"name{labels}": value}`` for every sample line rendered."""
    result = {}
    for line in metrics.render().splitlines():
        if not line.startswith("#"):
            series, _, value = line.rpartition(" ")
            result[series] = float(value)
    return result


def test_render_follows_the_prometheus_text_format():
    metrics = Metrics()
    requests = metrics.counter("app_requests_total", 'Requests "served"\nby path.', ("path",))
    requests.labels('/a"b\\c\nd').inc()
    requests.labels("/").inc(2)
    latency = metrics.histogram("app_latency_seconds", "Latency.", buckets=(1, 0.125))
    for value in (0.0625, 0.125, 0.5, 3):
        latency.observe(value)
    metrics.gauge("app_queue", "Queued items.", lambda: {"low": 0.5, "high": 2}, ("priority",))
    metrics.gauge("app_unset", "Reports nothing.", lambda: None)

    assert metrics.render() == (
        '# HELP app_requests_total Requests "served"\\nby path.\n'
        "# TYPE app_requests_total counter\n"
        'app_requests_total{path="/"} 2\n'
        'app_requests_total{path="/a\\"b\\\\c\\nd"} 1\n'
        "# HELP app_latency_seconds Latency.\n"
        "# TYPE app_latency_seconds histogram\n"
        'app_latency_seconds_bucket{le="0.125"} 2\n'
        'app_latency_seconds_bucket{le="1.0"} 3\n'
        'app_latency_seconds_bucket{le="+Inf"} 4\n'
        "app_latency_seconds_sum 3.6875\n"
        "app_latency_seconds_count 4\n"
        "# HELP app_queue Queued items.\n"
        "# TYPE app_queue gauge\n"
        'app_queue{priority="high"} 2\n'
        'app_queue{priority="low"} 0.5\n'
        "# HELP app_unset Reports nothing.\n"
        "# TYPE app_unset gauge\n"
    )


class Vault(Integration):
    name = "vault"
    operations = ("read", "explode")

    def read(self):
        return 1

    def explode(self):
        raise RuntimeError("boom")


class Worker(Agent):
    def step(self, ctx):
        ctx.call("vault", "read")
        for integration, operation, error in (
            ("vault", "explode", RuntimeError),  # raises
            ("vault", "hidden", IntegrationError),  # not an operation
            ("other", "read", IntegrationError),  # not installed
            ("shell", "run", AccessDenied),  # refused by the policy
        ):
            with pytest.raises(error):
                ctx.call(integration, operation)
        ctx.send("sink", 1)
        ctx.send("sink", 2)
        ctx.exit()


class Flaky(Agent):
    restart_policy = RestartPolicy.ON_FAILURE

    def __init__(self, name):
        super().__init__(name)
        self.failed = False

    def step(self, ctx):
        if not self.failed:
            self.failed = True
            raise RuntimeError("once")
        ctx.exit()


def test_kernel_counts_ticks_steps_restarts_messages_and_calls():
    metrics = Metrics()
    kernel = Kernel(policy=AccessPolicy({"worker": ["vault", "other"]}), metrics=metrics)
    kernel.install(Vault())
    kernel.register(Worker("worker"))
    kernel.register(Flaky("flaky"))
    kernel.spawn("sink", lambda ctx: ctx.wait())

    reports = kernel.run()
    seen = samples(metrics)

    calls = 'titoos_integration_calls_total{integration="%s",operation="%s",outcome="%s"}'
    assert seen[calls % ("vault", "read", "ok")] == 1
    assert seen[calls % ("vault", "explode", "error")] == 1
    # Names agents pass in are only used as labels once installed, so a
    # misbehaving agent cannot create unbounded series.
    assert seen[calls % ("vault", "unknown", "error")] == 1
    assert seen[calls % ("unknown", "unknown", "error")] == 1
    assert seen[calls % ("unknown", "unknown", "denied")] == 1
    duration = 'titoos_integration_call_duration_seconds_count{integration="%s",operation="%s"}'
    assert seen[duration % ("vault", "read")] == 1
    assert seen[duration % ("unknown", "unknown")] == 1  # refused calls are not timed

    assert seen["titoos_ticks_total"] == kernel.tick == len(reports)
    assert seen["titoos_tick_duration_seconds_count"] == kernel.tick
    assert seen["titoos_tick"] == kernel.tick
    assert seen['titoos_agent_steps_total{outcome="ok"}'] == sum(len(r.ran) for r in reports)
    assert seen['titoos_agent_steps_total{outcome="failed"}'] == 1
    assert seen["titoos_agent_restarts_total"] == 1
    assert seen["titoos_messages_sent_total"] == 2
    assert seen['titoos_agents{state="done"}'] == 2
    assert seen['titoos_agents{state="waiting"}'] == 1
    assert seen['titoos_agents{state="failed"}'] == 0
    assert seen["titoos_mailbox_messages"] == 0
    assert seen['titoos_build_info{version="%s"}' % titoos.__version__] == 1
    assert "titoos_audit_healthy" not in seen


class BrokenSink(AuditSink):
    def write(self, event):
        raise OSError("disk full")


def test_audit_health_is_exported():
    metrics = Metrics()
    kernel = Kernel(audit=AuditLog(BrokenSink()), metrics=metrics)
    kernel.spawn("worker", lambda ctx: ctx.exit())
    kernel.run()

    seen = samples(metrics)
    assert seen["titoos_audit_healthy"] == 0
    assert seen["titoos_audit_sink_errors_total"] == 2


def test_a_registry_describes_one_kernel_and_each_name_once():
    metrics = Metrics()
    Kernel(metrics=metrics)
    with pytest.raises(ValueError, match="already describes a kernel"):
        Kernel(metrics=metrics)
    with pytest.raises(ValueError, match="already registered"):
        metrics.counter("titoos_ticks_total", "Again.")


@pytest.mark.parametrize("suffix", ["_bucket", "_sum", "_count"])
@pytest.mark.parametrize("kind", ["counter", "gauge", "histogram"])
@pytest.mark.parametrize("histogram_first", [True, False])
def test_histogram_sample_names_cannot_collide(suffix, kind, histogram_first):
    metrics = Metrics()

    def histogram():
        metrics.histogram("latency", "Latency.")

    def other():
        if kind == "gauge":
            metrics.gauge("latency" + suffix, "Other.", lambda: 1)
        else:
            getattr(metrics, kind)("latency" + suffix, "Other.")

    first, second = (histogram, other) if histogram_first else (other, histogram)
    first()
    before = metrics.render()
    with pytest.raises(ValueError, match="already registered"):
        second()
    assert metrics.render() == before


class Sleeper(Agent):
    def step(self, ctx):
        ctx.wait()


def test_a_failed_restore_leaves_the_registry_free_for_the_next_kernel():
    kernel = Kernel()
    kernel.register(Sleeper("sleeper"))
    kernel.run()
    snapshot = kernel.snapshot()
    metrics = Metrics()

    with pytest.raises(ValueError, match="expected 'sleeper'"):
        Kernel.restore(snapshot, {"Sleeper": lambda name: Sleeper("other")}, metrics=metrics)
    restored = Kernel.restore(snapshot, {"Sleeper": Sleeper}, metrics=metrics)

    assert restored.metrics is metrics
    assert samples(metrics)["titoos_tick"] == snapshot.tick


def test_a_failing_gauge_is_left_out_of_the_scrape(caplog):
    metrics = Metrics()
    metrics.gauge("app_broken", "Raises.", lambda: 1 / 0)
    metrics.counter("app_events_total", "Events.").inc()

    with caplog.at_level(logging.ERROR, logger="titoos.metrics"):
        text = metrics.render()

    assert "app_broken" not in text
    assert "app_events_total 1\n" in text
    assert "app_broken failed to collect" in caplog.text


@pytest.mark.parametrize(
    "build",
    [
        lambda m: m.counter("bad name", "x"),
        lambda m: m.counter("ok_total", "x", ("__reserved",)),
        lambda m: m.histogram("ok_seconds", "x", ("le",)),
        lambda m: m.histogram("ok_seconds", "x", buckets=()),
        lambda m: m.counter("ok_total", "x", ("a",)).labels("1", "2"),
        lambda m: m.counter("ok_total", "x").inc(-1),
    ],
)
def test_invalid_series_are_refused(build):
    with pytest.raises(ValueError):
        build(Metrics())
