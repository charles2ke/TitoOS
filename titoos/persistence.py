"""Persistence: capture and restore a kernel at a tick boundary.

A tick boundary is the only instant at which no agent is mid-execution and no
message is in flight, which makes it the natural consistent checkpoint. The
kernel refuses to snapshot at any other time.

Agents opt in by implementing :meth:`~titoos.agent.Agent.save_state` and
:meth:`~titoos.agent.Agent.load_state`. Anything they do not put in that dict
is not preserved.

A snapshot is code-adjacent data: restoring one decides which agents run and
what state they start from. Sign snapshots that are stored or moved anywhere
others can write, and verify them on load::

    snapshot.save("state.json", key=key)         # atomic, owner-only file
    snapshot = Snapshot.load("state.json", key=key)
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Union

from .agent import Agent, AgentState
from .audit import _key_bytes
from .message import Message

#: Builds a bare agent of a given kind for a given name. The kernel restores
#: its state afterwards, so the factory must not need the saved data.
AgentFactory = Callable[[str], Agent]

SNAPSHOT_VERSION = 1

#: The only signature algorithm snapshots use.
SIGNATURE_ALGORITHM = "HMAC-SHA256"

#: A signing key, or a key ring mapping key ids to keys for rotation.
SnapshotKey = Union[bytes, str, Mapping[str, Union[bytes, str]]]


class SnapshotIntegrityError(ValueError):
    """A snapshot's signature is missing, malformed or does not match."""


class FinishedAgent(Agent):
    """Inert stand-in for an agent that had already finished when saved.

    A DONE or FAILED agent will never be scheduled again, so its behaviour
    does not need to be reconstructible. Restoring it as a placeholder keeps
    the run's history — its name, outcome, parent link, restart count and
    saved data — without forcing callers to supply a factory for it.
    """

    def __init__(self, name: str, kind: str = "FinishedAgent") -> None:
        super().__init__(name)
        self.kind = kind
        self.saved_state: dict[str, Any] = {}

    def step(self, ctx: Any) -> None:  # pragma: no cover - never scheduled
        raise RuntimeError(f"finished agent {self.name!r} cannot run again")

    def save_state(self) -> dict[str, Any]:
        return dict(self.saved_state)

    def load_state(self, data: dict[str, Any]) -> None:
        self.saved_state = dict(data)


@dataclass(frozen=True)
class AgentRecord:
    """The persisted form of a single agent."""

    name: str
    kind: str
    state: str
    parent: str | None = None
    restarts: int = 0
    data: Mapping[str, Any] = field(default_factory=dict)
    #: The agents that spawned this one, nearest first; see
    #: :attr:`Agent.lineage <titoos.agent.Agent.lineage>`.
    lineage: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "state": self.state,
            "parent": self.parent,
            "restarts": self.restarts,
            "data": dict(self.data),
            "lineage": list(self.lineage),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AgentRecord":
        lineage = data.get("lineage") or ()
        if not isinstance(lineage, (list, tuple)) or not all(
            isinstance(name, str) for name in lineage
        ):
            raise ValueError(
                f"lineage of agent {data.get('name')!r} must be a list of agent names"
            )
        return cls(
            name=data["name"],
            kind=data["kind"],
            state=data["state"],
            parent=data.get("parent"),
            restarts=data.get("restarts", 0),
            data=data.get("data") or {},
            lineage=tuple(lineage),
        )


@dataclass(frozen=True)
class Snapshot:
    """A consistent, serializable picture of a kernel between two ticks."""

    tick: int
    agents: tuple[AgentRecord, ...]
    mailboxes: Mapping[str, tuple[Message, ...]] = field(default_factory=dict)
    version: int = SNAPSHOT_VERSION

    def to_dict(
        self, *, key: bytes | str | None = None, key_id: str | None = None
    ) -> dict[str, Any]:
        """The snapshot as plain data; signed with HMAC-SHA256 if ``key`` is given.

        The signature covers every other field and is stored under
        ``"signature"`` together with ``key_id``, which names the key for
        :meth:`from_dict` when keys are rotated. Signing needs agent state
        and payloads that are JSON-able.
        """
        data: dict[str, Any] = {
            "version": self.version,
            "tick": self.tick,
            "agents": [record.to_dict() for record in self.agents],
            "mailboxes": {
                name: [message.to_dict() for message in messages]
                for name, messages in self.mailboxes.items()
            },
        }
        if key is None:
            if key_id is not None:
                raise ValueError("key_id names a signing key, but no key was given")
            return data
        if key_id is not None and not isinstance(key_id, str):
            raise TypeError("key_id must be a string")
        signature: dict[str, Any] = {"alg": SIGNATURE_ALGORITHM}
        if key_id is not None:
            signature["key_id"] = key_id
        signature["value"] = _mac(_key_bytes(key), key_id, data)
        data["signature"] = signature
        return data

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], *, key: SnapshotKey | None = None
    ) -> "Snapshot":
        """Rebuild a snapshot from :meth:`to_dict` data.

        With ``key`` — a key, or a mapping from key id to key — the snapshot
        must carry a valid signature or :class:`SnapshotIntegrityError` is
        raised. Without one, any signature is ignored and not checked.
        """
        if key is not None:
            _verify(data, key)
        version = data.get("version", SNAPSHOT_VERSION)
        if version != SNAPSHOT_VERSION:
            raise ValueError(
                f"unsupported snapshot version {version!r}; "
                f"this build reads version {SNAPSHOT_VERSION}"
            )
        return cls(
            tick=data["tick"],
            agents=tuple(AgentRecord.from_dict(r) for r in data["agents"]),
            mailboxes={
                name: tuple(Message.from_dict(m) for m in messages)
                for name, messages in (data.get("mailboxes") or {}).items()
            },
            version=version,
        )

    def to_json(
        self, *, key: bytes | str | None = None, key_id: str | None = None, **kwargs: Any
    ) -> str:
        """Serialize to JSON. Agent state and payloads must be JSON-able.

        ``key`` and ``key_id`` sign it as for :meth:`to_dict`; other keyword
        arguments go to :func:`json.dumps`.
        """
        return json.dumps(self.to_dict(key=key, key_id=key_id), **kwargs)

    @classmethod
    def from_json(cls, text: str | bytes, *, key: SnapshotKey | None = None) -> "Snapshot":
        """Parse :meth:`to_json` output, verifying its signature against ``key``."""
        return cls.from_dict(json.loads(text), key=key)

    def save(
        self,
        path: str | os.PathLike[str],
        *,
        key: bytes | str | None = None,
        key_id: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Write the snapshot to ``path`` as JSON, atomically.

        The data goes to a temporary file in the same directory, is flushed
        to disk and then renamed over ``path``, so a crash leaves either the
        old file or the new one, never half of one. The file is created
        readable by its owner only. ``key`` and ``key_id`` sign it as for
        :meth:`to_dict`; other keyword arguments go to :func:`json.dumps`.
        """
        text = self.to_json(key=key, key_id=key_id, **kwargs)
        _write_atomically(os.fspath(path), text.encode("utf-8"))

    @classmethod
    def load(
        cls, path: str | os.PathLike[str], *, key: SnapshotKey | None = None
    ) -> "Snapshot":
        """Read a snapshot written by :meth:`save`, verifying it against ``key``."""
        with open(path, "rb") as stream:
            return cls.from_json(stream.read(), key=key)

    def agent_states(self) -> dict[str, AgentState]:
        return {record.name: AgentState(record.state) for record in self.agents}


def _canonical(data: Mapping[str, Any]) -> bytes:
    # Round-trip through JSON first so the bytes signed by to_dict() match
    # those verified after loading: tuples become lists, int keys strings.
    plain = json.loads(json.dumps(data))
    return json.dumps(
        plain, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")


def _mac(key: bytes, key_id: str | None, data: Mapping[str, Any]) -> str:
    # The header binds the algorithm and key id, and keeps a snapshot MAC
    # from ever equalling a MAC made with the same key for another purpose.
    header = json.dumps(
        {"alg": SIGNATURE_ALGORITHM, "key_id": key_id, "purpose": "titoos.snapshot"},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hmac.new(key, header + b"\n" + _canonical(data), hashlib.sha256).hexdigest()


def _verify(data: Mapping[str, Any], key: SnapshotKey) -> None:
    signature = data.get("signature")
    if signature is None:
        raise SnapshotIntegrityError("the snapshot is not signed, but a key was given")
    if (
        not isinstance(signature, Mapping)
        or signature.get("alg") != SIGNATURE_ALGORITHM
        or not isinstance(signature.get("value"), str)
        or len(signature["value"]) != 64
        or any(c not in "0123456789abcdefABCDEF" for c in signature["value"])
    ):
        raise SnapshotIntegrityError(
            f"the snapshot signature is malformed or not {SIGNATURE_ALGORITHM}"
        )
    key_id = signature.get("key_id")
    if key_id is not None and not isinstance(key_id, str):
        raise SnapshotIntegrityError("the snapshot signature's key_id is not a string")
    if isinstance(key, Mapping):
        if key_id is None:
            raise SnapshotIntegrityError(
                "the snapshot signature names no key_id, so no key of the ring applies"
            )
        if key_id not in key:
            raise SnapshotIntegrityError(f"the snapshot was signed with unknown key {key_id!r}")
        secret = _key_bytes(key[key_id])
    else:
        secret = _key_bytes(key)
    unsigned = {name: value for name, value in data.items() if name != "signature"}
    if not hmac.compare_digest(_mac(secret, key_id, unsigned), signature["value"]):
        raise SnapshotIntegrityError(
            "the snapshot signature does not match: it was modified, or the key is wrong"
        )


def _write_atomically(path: str, data: bytes) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    fd, temporary = tempfile.mkstemp(
        prefix=f".{os.path.basename(path)}.", suffix=".tmp", dir=directory
    )
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise
    # Make the rename itself durable. Best effort: not every platform or
    # filesystem lets a directory be opened and synced.
    if os.name == "posix":
        with contextlib.suppress(OSError):
            dir_fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
