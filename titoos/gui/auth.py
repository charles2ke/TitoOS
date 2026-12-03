"""Bearer-token sign-in for the dashboard.

Give :class:`~titoos.gui.KernelGUI` one or more :class:`ApiToken` objects and
every API route requires ``Authorization: Bearer <token>``. A token's
:class:`Role` decides what it may do: viewers read state, the audit trail and
metrics; operators may also step, run, send messages and export snapshots::

    gui = KernelGUI(
        kernel,
        host="0.0.0.0",
        tokens=[
            ApiToken("alice", os.environ["ALICE_TOKEN"], Role.OPERATOR),
            ApiToken("grafana", os.environ["GRAFANA_TOKEN"], Role.VIEWER),
        ],
        ssl_context=context,
    )

Tokens are compared by their SHA-256 digests in constant time and never
logged. :func:`generate_token` (or ``python -m titoos.gui --generate-token``)
makes a suitable one.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable

#: Shortest token accepted; :func:`generate_token` makes 43 characters.
MIN_TOKEN_LENGTH = 16


class Role(str, Enum):
    """What a dashboard token may do."""

    #: Read the state, the audit trail and the metrics.
    VIEWER = "viewer"
    #: Everything a viewer may, plus step, run, send messages and snapshot.
    OPERATOR = "operator"

    def permits(self, needed: "Role") -> bool:
        """Whether this role may use a route that needs ``needed``."""
        return self is Role.OPERATOR or needed is Role.VIEWER


@dataclass(frozen=True)
class ApiToken:
    """A named bearer token and the :class:`Role` it grants.

    ``name`` identifies the caller in the audit trail and on the dashboard;
    ``token`` is the secret and is left out of ``repr()``.
    """

    name: str
    token: str = field(repr=False)
    role: Role = Role.VIEWER

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("token name must be a non-empty string")
        if not isinstance(self.token, str) or len(self.token) < MIN_TOKEN_LENGTH:
            raise ValueError(
                f"token {self.name!r} must be a string of at least {MIN_TOKEN_LENGTH} "
                "characters; make one with generate_token()"
            )
        if not all("!" <= char <= "~" for char in self.token):
            raise ValueError(
                f"token {self.name!r} must be printable ASCII without spaces, "
                "so it fits in an Authorization header"
            )
        object.__setattr__(self, "role", Role(self.role))


def generate_token() -> str:
    """A new random token: 32 bytes from :mod:`secrets`, URL-safe base64."""
    return secrets.token_urlsafe(32)


class _TokenTable:
    """Looks up the token a request presents, in constant time per entry."""

    def __init__(self, tokens: Iterable[ApiToken]) -> None:
        entries: list[tuple[bytes, str, Role]] = []
        names: set[str] = set()
        digests: set[bytes] = set()
        for token in tokens:
            if not isinstance(token, ApiToken):
                raise TypeError(f"expected ApiToken objects, got {type(token).__name__}")
            digest = _digest(token.token)
            if token.name in names:
                raise ValueError(f"two tokens are named {token.name!r}")
            if digest in digests:
                raise ValueError(f"token {token.name!r} has the same secret as another token")
            names.add(token.name)
            digests.add(digest)
            entries.append((digest, token.name, token.role))
        self._entries = tuple(entries)

    def __bool__(self) -> bool:
        return bool(self._entries)

    def lookup(self, presented: str) -> tuple[str, Role] | None:
        """The name and role of the token ``presented``, if it is one."""
        digest = _digest(presented)
        found = None
        # Compare against every entry so timing does not reveal which matched.
        for candidate, name, role in self._entries:
            if hmac.compare_digest(candidate, digest):
                found = (name, role)
        return found


def _digest(token: str) -> bytes:
    return hashlib.sha256(token.encode("utf-8", "surrogateescape")).digest()
