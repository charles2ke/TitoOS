"""Prometheus metrics, rendered in the text exposition format with no dependencies.

Give a kernel a :class:`Metrics` registry and it keeps counters for ticks,
agent steps, restarts, messages and integration calls, plus gauges read at
scrape time::

    metrics = Metrics()
    kernel = Kernel(metrics=metrics)
    ...
    text = metrics.render()          # serve with CONTENT_TYPE, e.g. at /metrics

:class:`~titoos.gui.KernelGUI` serves it at ``/metrics``. Applications can add
their own series to the same registry with :meth:`Metrics.counter`,
:meth:`Metrics.histogram` and :meth:`Metrics.gauge`. One registry describes one
kernel: binding a second kernel to it fails, because the series would collide.
"""

from __future__ import annotations

import logging
import math
import re
import threading
from bisect import bisect_left
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Mapping, Sequence

from .agent import AgentState
from .integrations.base import IntegrationError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .integrations.base import IntegrationRegistry
    from .kernel import Kernel

_logger = logging.getLogger(__name__)

#: The ``Content-Type`` of :meth:`Metrics.render` output.
CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

#: Default histogram buckets, in seconds: those of the Prometheus clients.
DEFAULT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
#: Buckets for tick durations, which are often well under a millisecond.
TICK_BUCKETS = (0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 30.0)
#: Buckets for integration calls, from local drivers to slow model calls.
CALL_BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)

_NAME = re.compile(r"[a-zA-Z_:][a-zA-Z0-9_:]*\Z")
_LABEL = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*\Z")

#: A sample: name suffix, label pairs, value.
_Sample = tuple[str, tuple[tuple[str, str], ...], float]


class _Family:
    kind = ""

    def __init__(self, name: str, help: str, labels: Sequence[str]) -> None:  # noqa: A002
        if not _NAME.match(name):
            raise ValueError(f"invalid metric name {name!r}")
        labels = tuple(labels)
        for label in labels:
            if not _LABEL.match(label) or label.startswith("__"):
                raise ValueError(f"invalid label name {label!r} for {name}")
        if len(set(labels)) != len(labels):
            raise ValueError(f"duplicate label names for {name}")
        self.name = name
        self.help = help
        self.label_names = labels

    def _key(self, values: Sequence[object]) -> tuple[str, ...]:
        if len(values) != len(self.label_names):
            raise ValueError(
                f"{self.name} takes {len(self.label_names)} label value(s) "
                f"({', '.join(self.label_names) or 'none'}), got {len(values)}"
            )
        return tuple(str(v) for v in values)

    def samples(self) -> Iterable[_Sample]:
        raise NotImplementedError


class _CounterChild:
    __slots__ = ("_lock", "_value")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value = 0.0

    def inc(self, amount: float = 1.0) -> None:
        if amount < 0:
            raise ValueError("counters only go up")
        with self._lock:
            self._value += amount

    @property
    def value(self) -> float:
        with self._lock:
            return self._value


class Counter(_Family):
    """A value that only goes up. Thread-safe."""

    kind = "counter"

    def __init__(self, name: str, help: str, labels: Sequence[str] = ()) -> None:  # noqa: A002
        super().__init__(name, help, labels)
        self._children: dict[tuple[str, ...], _CounterChild] = {}
        self._lock = threading.Lock()
        if not self.label_names:
            self._children[()] = _CounterChild()

    def labels(self, *values: object) -> _CounterChild:
        """The series for one combination of label values."""
        key = self._key(values)
        child = self._children.get(key)
        if child is None:
            with self._lock:
                child = self._children.setdefault(key, _CounterChild())
        return child

    def inc(self, amount: float = 1.0) -> None:
        """Increment a counter that has no labels."""
        self.labels().inc(amount)

    def samples(self) -> Iterator[_Sample]:
        with self._lock:
            children = sorted(self._children.items())
        for key, child in children:
            yield "", tuple(zip(self.label_names, key)), child.value


class _HistogramChild:
    __slots__ = ("_bounds", "_counts", "_lock", "_sum")

    def __init__(self, bounds: tuple[float, ...]) -> None:
        self._bounds = bounds
        self._counts = [0] * (len(bounds) + 1)
        self._sum = 0.0
        self._lock = threading.Lock()

    def observe(self, value: float) -> None:
        index = bisect_left(self._bounds, value)
        with self._lock:
            self._counts[index] += 1
            self._sum += value

    def snapshot(self) -> tuple[list[int], float]:
        with self._lock:
            return list(self._counts), self._sum


class Histogram(_Family):
    """Counts observations into cumulative ``le`` buckets. Thread-safe."""

    kind = "histogram"

    def __init__(
        self,
        name: str,
        help: str,  # noqa: A002
        labels: Sequence[str] = (),
        buckets: Sequence[float] = DEFAULT_BUCKETS,
    ) -> None:
        super().__init__(name, help, labels)
        if "le" in self.label_names:
            raise ValueError("'le' is reserved for histogram buckets")
        bounds = tuple(sorted(float(b) for b in buckets if b != math.inf))
        if not bounds or len(set(bounds)) != len(bounds):
            raise ValueError("buckets must be distinct and include a finite bound")
        self._bounds = bounds
        self._children: dict[tuple[str, ...], _HistogramChild] = {}
        self._lock = threading.Lock()
        if not self.label_names:
            self._children[()] = _HistogramChild(bounds)

    def labels(self, *values: object) -> _HistogramChild:
        """The series for one combination of label values."""
        key = self._key(values)
        child = self._children.get(key)
        if child is None:
            with self._lock:
                child = self._children.setdefault(key, _HistogramChild(self._bounds))
        return child

    def observe(self, value: float) -> None:
        """Record ``value`` on a histogram that has no labels."""
        self.labels().observe(value)

    def samples(self) -> Iterator[_Sample]:
        with self._lock:
            children = sorted(self._children.items())
        for key, child in children:
            pairs = tuple(zip(self.label_names, key))
            counts, total = child.snapshot()
            cumulative = 0
            for bound, count in zip((*self._bounds, math.inf), counts):
                cumulative += count
                yield "_bucket", (*pairs, ("le", _bound(bound))), cumulative
            yield "_sum", pairs, total
            yield "_count", pairs, cumulative


class _Callback(_Family):
    """A family whose samples are read from ``fn`` at scrape time."""

    def __init__(
        self,
        name: str,
        help: str,  # noqa: A002
        fn: Callable[[], Any],
        labels: Sequence[str],
        kind: str,
    ) -> None:
        super().__init__(name, help, labels)
        self.fn = fn
        self.kind = kind

    def samples(self) -> Iterator[_Sample]:
        value = self.fn()
        if value is None:
            return
        if not self.label_names:
            yield "", (), float(value)
            return
        for key, sample in sorted(
            (self._key(k if isinstance(k, tuple) else (k,)), v) for k, v in value.items()
        ):
            yield "", tuple(zip(self.label_names, key)), float(sample)


class Metrics:
    """A registry of metric families, rendered for Prometheus by :meth:`render`."""

    def __init__(self) -> None:
        self._families: dict[str, _Family] = {}
        self._names: set[str] = set()
        self._lock = threading.Lock()
        self._kernel_bound = False

    def counter(self, name: str, help: str, labels: Sequence[str] = ()) -> Counter:  # noqa: A002
        """Register a counter; by convention its name ends in ``_total``."""
        return self._add(Counter(name, help, labels))

    def histogram(
        self,
        name: str,
        help: str,  # noqa: A002
        labels: Sequence[str] = (),
        buckets: Sequence[float] = DEFAULT_BUCKETS,
    ) -> Histogram:
        """Register a histogram."""
        return self._add(Histogram(name, help, labels, buckets))

    def gauge(
        self,
        name: str,
        help: str,  # noqa: A002
        fn: Callable[[], Any],
        labels: Sequence[str] = (),
    ) -> None:
        """Register a gauge read from ``fn()`` at every scrape.

        Without labels ``fn`` returns a number; with labels it returns a
        mapping from label values (a tuple, or a plain string for a single
        label) to numbers. ``None`` reports no sample. ``fn`` runs on the
        scraping thread, so it must be thread-safe and quick.
        """
        self._add(_Callback(name, help, fn, labels, "gauge"))

    def render(self) -> str:
        """Every family in the Prometheus text format, in registration order.

        A gauge whose callback raises is logged and left out, so one broken
        callback cannot fail the whole scrape.
        """
        with self._lock:
            families = tuple(self._families.values())
        lines: list[str] = []
        for family in families:
            try:
                samples = list(family.samples())
            except Exception:  # noqa: BLE001 - one broken series must not fail the scrape
                _logger.exception("metric %s failed to collect; leaving it out", family.name)
                continue
            lines.append(f"# HELP {family.name} {_escape_help(family.help)}")
            lines.append(f"# TYPE {family.name} {family.kind}")
            for suffix, pairs, value in samples:
                lines.append(f"{family.name}{suffix}{_labels(pairs)} {_number(value)}")
        return "\n".join(lines) + "\n" if lines else ""

    def _add(self, family: Any) -> Any:
        names = {family.name}
        if family.kind == "histogram":
            names.update(family.name + suffix for suffix in ("_bucket", "_sum", "_count"))
        with self._lock:
            if names & self._names:
                raise ValueError(f"metric already registered: {family.name}")
            self._families[family.name] = family
            self._names.update(names)
        return family

    def _callback_counter(
        self, name: str, help: str, fn: Callable[[], Any]  # noqa: A002
    ) -> None:
        self._add(_Callback(name, help, fn, (), "counter"))


class _KernelInstruments:
    """The series a kernel keeps in its :class:`Metrics` registry."""

    def __init__(self, metrics: Metrics, kernel: "Kernel") -> None:
        from . import __version__

        with metrics._lock:
            if metrics._kernel_bound:
                raise ValueError(
                    "this Metrics registry already describes a kernel; "
                    "give each kernel its own"
                )
            metrics._kernel_bound = True
        self.ticks = metrics.counter("titoos_ticks_total", "Scheduling ticks run.")
        self.tick_seconds = metrics.histogram(
            "titoos_tick_duration_seconds",
            "Wall-clock time of one scheduling tick.",
            buckets=TICK_BUCKETS,
        )
        steps = metrics.counter(
            "titoos_agent_steps_total", "Agent steps run, by outcome.", ("outcome",)
        )
        self.steps_ok = steps.labels("ok")
        self.steps_failed = steps.labels("failed")
        self.restarts = metrics.counter(
            "titoos_agent_restarts_total", "Agents restarted by their supervisor."
        )
        self.sent = metrics.counter(
            "titoos_messages_sent_total",
            "Messages agents sent during ticks; a broadcast counts once.",
        )
        self.calls = metrics.counter(
            "titoos_integration_calls_total",
            "Integration calls by integration, operation and outcome "
            "(ok, error, or denied by the access policy).",
            ("integration", "operation", "outcome"),
        )
        self.call_seconds = metrics.histogram(
            "titoos_integration_call_duration_seconds",
            "Wall-clock time of integration calls that reached the integration.",
            ("integration", "operation"),
            buckets=CALL_BUCKETS,
        )
        metrics.gauge("titoos_tick", "The kernel's current tick.", lambda: kernel.tick)
        metrics.gauge(
            "titoos_agents",
            "Registered agents by lifecycle state.",
            lambda: _agent_states(kernel),
            ("state",),
        )
        metrics.gauge(
            "titoos_mailbox_messages",
            "Messages pending across all mailboxes.",
            kernel.bus.pending_total,
        )
        metrics.gauge(
            "titoos_build_info",
            "The running TitoOS version.",
            lambda: {(__version__,): 1},
            ("version",),
        )
        metrics.gauge(
            "titoos_audit_healthy",
            "1 while every audit sink's last write succeeded, 0 otherwise.",
            lambda: None if kernel.audit is None else int(kernel.audit.healthy),
        )
        metrics._callback_counter(
            "titoos_audit_sink_errors_total",
            "Audit sink writes that failed; each is an event missing from that sink.",
            lambda: None if kernel.audit is None else kernel.audit.sink_errors,
        )

    def tick(self, seconds: float, ok: int, failed: int, restarted: int, sent: int) -> None:
        self.ticks.inc()
        self.tick_seconds.observe(seconds)
        if ok:
            self.steps_ok.inc(ok)
        if failed:
            self.steps_failed.inc(failed)
        if restarted:
            self.restarts.inc(restarted)
        if sent:
            self.sent.inc(sent)

    def call(
        self,
        registry: "IntegrationRegistry",
        name: str,
        operation: str,
        outcome: str,
        seconds: float | None,
    ) -> None:
        # Label only what is installed, so an agent passing arbitrary names
        # cannot create unbounded series.
        try:
            advertised = registry.get(name).operations
        except IntegrationError:
            name = operation = "unknown"
        else:
            if operation not in advertised:
                operation = "unknown"
        self.calls.labels(name, operation, outcome).inc()
        if seconds is not None:
            self.call_seconds.labels(name, operation).observe(seconds)


def _agent_states(kernel: "Kernel") -> Mapping[str, int]:
    counts = {state.value: 0 for state in AgentState}
    for agent in kernel.agents:
        counts[agent.state.value] += 1
    return counts


def _number(value: float) -> str:
    if math.isnan(value):
        return "NaN"
    if value == math.inf:
        return "+Inf"
    if value == -math.inf:
        return "-Inf"
    if float(value).is_integer() and abs(value) < 2**53:
        return str(int(value))
    return repr(float(value))


def _bound(value: float) -> str:
    return "+Inf" if value == math.inf else repr(float(value))


def _escape_help(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\n", "\\n")


def _labels(pairs: tuple[tuple[str, str], ...]) -> str:
    if not pairs:
        return ""
    return "{" + ",".join(f'{name}="{_escape_label(value)}"' for name, value in pairs) + "}"


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
