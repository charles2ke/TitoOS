"""Audit trail: who did what to the kernel, and when.

An :class:`AuditLog` records security-relevant events — agents registered,
failed, restarted or finished, every integration call with its outcome
(including calls refused by the :class:`~titoos.policy.AccessPolicy`), the
actions taken from the dashboard and failed sign-ins to it — and hands them to
its sinks::

    audit = AuditLog(JsonLinesAuditSink("/var/log/titoos/audit.jsonl", key=key))
    kernel = Kernel(audit=audit)

Events say who, what, when and the outcome. They never carry message
payloads, call arguments, results or exception messages, any of which may hold
user data; an error is recorded by its type.

:class:`JsonLinesAuditSink` chains every line to the one before it with
SHA-256, or HMAC-SHA256 when given a key, so :func:`verify_audit_trail` detects
a line that was edited, removed, inserted or reordered. A chain cannot reveal
lines cut off the end; ship events somewhere append-only too (for example
through :class:`LoggingAuditSink`) or keep the last hash elsewhere if that
matters.

Recording never raises into the kernel. A sink that fails is counted in
:attr:`AuditLog.sink_errors`, logged, and makes :attr:`AuditLog.healthy`
false until its next successful write, which a readiness probe can act on.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import os
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from types import TracebackType
from typing import Any, Callable, Mapping, NamedTuple

_logger = logging.getLogger(__name__)

#: ``prev`` of the first event of a fresh trail.
GENESIS = "0" * 64

_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_BINARY = getattr(os, "O_BINARY", 0)  # Windows would otherwise write \r\n
_MAX_REPR = 200


class AuditIntegrityError(ValueError):
    """An audit trail failed verification or cannot safely be appended to."""

    def __init__(self, message: str, *, line: int | None = None) -> None:
        super().__init__(message if line is None else f"line {line}: {message}")
        #: 1-based line number of the offending record, when there is one.
        self.line = line


@dataclass(frozen=True)
class AuditEvent:
    """One recorded event."""

    #: Position in this log, starting at 1. Restarts with the process.
    seq: int
    #: When it happened: ISO 8601, UTC, e.g. ``2026-01-31T12:00:00.000000Z``.
    time: str
    #: What happened, e.g. ``"integration.call"`` or ``"gui.step"``.
    action: str
    #: Who did it: an agent name, a dashboard token name, or ``"operator"``
    #: for the host application calling the kernel directly.
    actor: str
    #: What it was done to, e.g. ``"http:get"``, when that is not the actor.
    target: str | None = None
    #: ``"ok"``, ``"error"`` or ``"denied"``.
    outcome: str = "ok"
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "time": self.time,
            "action": self.action,
            "actor": self.actor,
            "target": self.target,
            "outcome": self.outcome,
            "details": dict(self.details),
        }


class AuditSink:
    """Where an :class:`AuditLog` sends events. Subclasses implement :meth:`write`.

    :meth:`write` is called with the log's lock held, one event at a time and
    in ``seq`` order, so a sink needs no locking of its own for that.
    """

    def write(self, event: AuditEvent) -> None:
        raise NotImplementedError

    def close(self) -> None:
        """Release resources. Called by :meth:`AuditLog.close`."""


class AuditLog:
    """Records :class:`AuditEvent` objects and fans them out to sinks.

    The most recent ``keep`` events stay in memory for :meth:`recent`, which
    is what the dashboard shows; with no sinks that is all there is. ``clock``
    returns the current time (naive values are taken as UTC) and exists for
    tests. Thread-safe; close it yourself, or use it as a context manager —
    the kernel does not own it.
    """

    def __init__(
        self,
        *sinks: AuditSink,
        keep: int = 1000,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if keep < 0:
            raise ValueError("keep must not be negative")
        for sink in sinks:
            if not callable(getattr(sink, "write", None)):
                raise TypeError(f"audit sink {sink!r} has no write() method")
        self._sinks = tuple(sinks)
        self._failing = [False] * len(self._sinks)
        self._recent: deque[AuditEvent] = deque(maxlen=keep)
        self._clock = clock
        self._lock = threading.Lock()
        self._seq = 0
        #: Sink writes that raised, in total.
        self.sink_errors = 0
        #: The most recent sink failure, as text, or ``None``.
        self.last_error: str | None = None

    @property
    def sinks(self) -> tuple[AuditSink, ...]:
        return self._sinks

    @property
    def healthy(self) -> bool:
        """False while any sink's most recent write failed."""
        with self._lock:
            return not any(self._failing)

    def record(
        self,
        action: str,
        *,
        actor: str,
        target: str | None = None,
        outcome: str = "ok",
        **details: Any,
    ) -> AuditEvent:
        """Record an event and return it. Never raises because a sink failed.

        ``details`` values are reduced to JSON-safe data; anything else is
        recorded by a shortened ``repr``. Keep them free of user data.
        """
        clean = {str(key): _plain(value) for key, value in details.items()}
        with self._lock:
            self._seq += 1
            event = AuditEvent(
                seq=self._seq,
                time=self._now(),
                action=action,
                actor=actor,
                target=target,
                outcome=outcome,
                details=clean,
            )
            self._recent.append(event)
            for index, sink in enumerate(self._sinks):
                try:
                    sink.write(event)
                except Exception as exc:  # noqa: BLE001 - auditing must not take the kernel down
                    self.sink_errors += 1
                    self.last_error = f"{type(sink).__name__}: {type(exc).__name__}: {exc}"
                    if not self._failing[index]:
                        _logger.exception("audit sink %r failed; events are being lost", sink)
                    self._failing[index] = True
                else:
                    if self._failing[index]:
                        _logger.warning("audit sink %r recovered", sink)
                    self._failing[index] = False
        return event

    def recent(self, limit: int | None = None) -> tuple[AuditEvent, ...]:
        """The events kept in memory, oldest first; the last ``limit`` if given."""
        with self._lock:
            events = tuple(self._recent)
        if limit is not None:
            events = events[-limit:] if limit > 0 else ()
        return events

    def close(self) -> None:
        """Close every sink, even if some raise; the first error is re-raised."""
        errors: list[Exception] = []
        with self._lock:
            for sink in self._sinks:
                close = getattr(sink, "close", None)
                if not callable(close):
                    continue
                try:
                    close()
                except Exception as exc:  # noqa: BLE001 - one bad sink must not block the rest
                    errors.append(exc)
        if errors:
            raise errors[0]

    def _now(self) -> str:
        moment = None
        if self._clock is not None:
            try:
                moment = self._clock()
            except Exception:  # noqa: BLE001 - a broken test clock must not stop auditing
                _logger.exception("audit clock failed; using the system clock")
        if moment is None:
            moment = datetime.now(timezone.utc)
        elif moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        moment = moment.astimezone(timezone.utc)
        return moment.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    def __enter__(self) -> "AuditLog":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"<AuditLog sinks={len(self._sinks)} seq={self._seq} healthy={self.healthy}>"


class JsonLinesAuditSink(AuditSink):
    """Append events to a file as hash-chained JSON Lines.

    Each line is one event plus ``prev``, the ``hash`` of the line before
    (:data:`GENESIS` for the first), and ``hash``, the SHA-256 of the line's
    canonical JSON without ``hash`` — or its HMAC-SHA256 under ``key``, which
    stops anyone without the key from rewriting the whole chain. Check a trail
    with :func:`verify_audit_trail`.

    An existing file is continued from its last line; one that does not end
    in a complete record is refused rather than extended. A new file is
    created readable by its owner only. A write that fails part-way is rolled
    back so the file stays a valid chain. ``fsync=True`` makes every event
    durable before :meth:`AuditLog.record` returns, at the cost of a disk
    flush per event. One writer per file: two processes, or two sinks,
    appending to the same file break the chain.

    To rotate, either copy and truncate the file in place (logrotate's
    ``copytruncate``): while this sink stays open, the chain carries on into
    the emptied file, which verifies with ``start=`` set to the copy's last
    hash. A sink opened on an empty file, say after a restart, cannot know
    that hash and starts a new chain. Or close the sink, move the file and
    open a new sink, which starts a new chain.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        key: bytes | str | None = None,
        fsync: bool = False,
    ) -> None:
        self.path = os.fspath(path)
        self._key = _key_bytes(key) if key is not None else None
        self._fsync = fsync
        self._lock = threading.Lock()
        fd = os.open(
            self.path,
            os.O_WRONLY | os.O_APPEND | os.O_CREAT | _O_CLOEXEC | _O_BINARY,
            0o600,
        )
        try:
            self._prev = _resume(self.path)
        except BaseException:
            os.close(fd)
            raise
        self._fd: int | None = fd
        self._broken = False

    def write(self, event: AuditEvent) -> None:
        record = event.to_dict()
        with self._lock:
            if self._fd is None:
                raise ValueError(f"audit sink for {self.path} is closed")
            if self._broken:
                raise AuditIntegrityError(
                    f"{self.path} could not be restored after a failed write; "
                    "refusing to extend it"
                )
            record["prev"] = self._prev
            digest = _digest(self._key, _canonical(record))
            record["hash"] = digest
            line = _canonical(record) + b"\n"
            # Measured rather than tracked: a copytruncate rotation may have
            # emptied the file since the last write.
            start = os.fstat(self._fd).st_size
            try:
                _write_all(self._fd, line)
            except BaseException:
                self._recover(start, len(line), digest)
                raise
            self._prev = digest
            if self._fsync:
                os.fsync(self._fd)

    def close(self) -> None:
        with self._lock:
            fd, self._fd = self._fd, None
        if fd is not None:
            os.close(fd)

    def _recover(self, start: int, length: int, digest: str) -> None:
        """Undo a partly written line so the file stays a valid chain."""
        assert self._fd is not None
        try:
            size = os.fstat(self._fd).st_size
            if size == start + length:
                # The whole line landed after all.
                self._prev = digest
            elif start < size < start + length:
                os.ftruncate(self._fd, start)
            elif size != start:
                self._broken = True
        except OSError:
            self._broken = True
            _logger.exception("could not roll back a partial audit record in %s", self.path)

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"<JsonLinesAuditSink {self.path}>"


class LoggingAuditSink(AuditSink):
    """Emit each event as one JSON log record, e.g. towards a SIEM.

    The message is the event as compact JSON; the event's dict is also
    attached to the record as ``audit_event`` for structured handlers.
    """

    def __init__(
        self,
        logger: str | logging.Logger = "titoos.audit.events",
        level: int = logging.INFO,
    ) -> None:
        self.logger = logging.getLogger(logger) if isinstance(logger, str) else logger
        self.level = level

    def write(self, event: AuditEvent) -> None:
        data = event.to_dict()
        self.logger.log(
            self.level,
            "%s",
            _canonical(data).decode("ascii"),
            extra={"audit_event": data},
        )


class TrailVerification(NamedTuple):
    """What :func:`verify_audit_trail` checked."""

    #: Number of events verified.
    events: int
    #: Hash of the last event; pass it as ``start`` to verify the next file
    #: of a rotated trail.
    last_hash: str


def verify_audit_trail(
    path: str | os.PathLike[str],
    *,
    key: bytes | str | None = None,
    start: str = GENESIS,
) -> TrailVerification:
    """Check every line of a :class:`JsonLinesAuditSink` file.

    Raises :class:`AuditIntegrityError` naming the first line that was
    edited (even into equivalent JSON), removed, inserted, reordered or cut
    short. ``key`` must be the key the sink was given. ``start`` is the
    ``prev`` the first line must carry; the default is right for a trail that
    began in this file.
    """
    secret = _key_bytes(key) if key is not None else None
    prev = start
    count = 0
    with open(path, "rb") as stream:
        for number, raw in enumerate(stream, 1):
            if not raw.endswith(b"\n"):
                raise AuditIntegrityError("record is cut short", line=number)
            try:
                record = _strict_json(raw)
            except ValueError:
                raise AuditIntegrityError("not valid JSON", line=number) from None
            if not isinstance(record, dict) or not isinstance(record.get("hash"), str):
                raise AuditIntegrityError("not an audit record", line=number)
            digest = record.pop("hash")
            if record.get("prev") != prev:
                if number == 1 and prev != GENESIS and record.get("prev") == GENESIS:
                    reason = (
                        "chain broken: the file starts a new chain instead of "
                        "continuing from start"
                    )
                else:
                    reason = (
                        "chain broken: an event before this one was removed, inserted "
                        "or reordered"
                    )
                raise AuditIntegrityError(reason, line=number)
            if (
                len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
                or not hmac.compare_digest(_digest(secret, _canonical(record)), digest)
            ):
                raise AuditIntegrityError(
                    "hash mismatch: the event was modified"
                    + (" or the key is wrong" if secret is not None else ""),
                    line=number,
                )
            # Equal data is not enough: a repeated key, an escape or a space
            # would make other tools read something the hash never covered.
            if raw != _canonical({**record, "hash": digest}) + b"\n":
                raise AuditIntegrityError(
                    "not in canonical form: the line was rewritten", line=number
                )
            prev = digest
            count += 1
    return TrailVerification(count, prev)


# -- helpers ---------------------------------------------------------------


def _canonical(data: Mapping[str, Any]) -> bytes:
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def _strict_json(raw: bytes) -> Any:
    """``raw`` parsed as JSON proper; :class:`ValueError` for anything else.

    Python's parser also takes ``NaN`` and ``Infinity``, which no record can
    hold, and gives up on deep nesting with :class:`RecursionError`.
    """
    try:
        return json.loads(raw, parse_constant=_not_json)
    except RecursionError:
        raise ValueError("nested too deeply") from None


def _not_json(constant: str) -> Any:
    raise ValueError(f"{constant} is not JSON")


def _digest(key: bytes | None, data: bytes) -> str:
    if key is None:
        return hashlib.sha256(data).hexdigest()
    return hmac.new(key, data, hashlib.sha256).hexdigest()


def _key_bytes(key: bytes | str) -> bytes:
    if isinstance(key, str):
        key = key.encode("utf-8")
    if not isinstance(key, (bytes, bytearray)):
        raise TypeError("key must be bytes or str")
    if len(key) < 16:
        raise ValueError("key must be at least 16 bytes; use secrets.token_bytes(32)")
    return bytes(key)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def _resume(path: str) -> str:
    """The hash the next event of an existing trail chains to."""
    with open(path, "rb") as stream:
        stream.seek(0, os.SEEK_END)
        size = stream.tell()
        if size == 0:
            return GENESIS
        stream.seek(size - 1)
        if stream.read(1) != b"\n":
            raise AuditIntegrityError(
                f"{path} ends in a partial record; verify it and move it aside "
                "before writing to it again"
            )
        end = size - 1
        pos = end
        tail = b""
        while pos > 0:
            step = min(8192, pos)
            pos -= step
            stream.seek(pos)
            tail = stream.read(step) + tail
            newline = tail.rfind(b"\n")
            if newline != -1:
                tail = tail[newline + 1 :]
                break
    try:
        last = _strict_json(tail)
    except ValueError:
        last = None
    digest = last.get("hash") if isinstance(last, dict) else None
    if not isinstance(digest, str) or len(digest) != 64:
        raise AuditIntegrityError(
            f"the last line of {path} is not a chained audit record; "
            "refusing to extend it"
        )
    return digest


def _plain(value: Any, depth: int = 0) -> Any:
    """``value`` reduced to JSON-safe data, for a details field."""
    if isinstance(value, Enum):
        value = value.value
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, str):
        return str.__str__(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if depth < 4:
        if isinstance(value, Mapping):
            return {str(k): _plain(v, depth + 1) for k, v in value.items()}
        if isinstance(value, (list, tuple, set, frozenset)):
            return [_plain(v, depth + 1) for v in value]
    text = repr(value)
    return text if len(text) <= _MAX_REPR else text[: _MAX_REPR - 3] + "..."
