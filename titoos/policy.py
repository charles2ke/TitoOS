"""Access policy: which agent may call which integration operation.

Installing an integration makes it reachable by every agent on the kernel. An
:class:`AccessPolicy` narrows that down per agent name, default-deny::

    kernel = Kernel(policy=AccessPolicy({
        "fetcher-*": ["http:get"],          # one operation
        "archivist": ["files"],             # every operation of "files"
        "*": ["clock:now", "clock:timestamp"],
    }))

Rules are additive: an agent holds the union of the permissions of every
pattern its name matches, and anything not granted is refused with
:class:`AccessDenied` before the integration is reached.

Agents created at runtime through :meth:`Context.spawn
<titoos.agent.Context.spawn>` are attenuated: they may only do what their own
name allows *and* every agent that spawned them, transitively, may do. Without
that, an agent could escape the policy by spawning a child under a name the
policy trusts.

The policy is a guardrail for well-behaved code — mistakes, prompt-injected
tool routing, a planner that reaches for the wrong driver — not a sandbox for
hostile Python. Agents run in the kernel's process and can reach
``ctx.kernel`` itself, so untrusted code belongs in another process.
"""

from __future__ import annotations

import fnmatch
import re
from typing import Iterable, Mapping

from .integrations.base import IntegrationError


class AccessDenied(IntegrationError):
    """Raised when the kernel's :class:`AccessPolicy` refuses a call.

    A subclass of :class:`~titoos.integrations.base.IntegrationError`, so code
    that already handles "the outside world said no" handles this too.
    """

    def __init__(self, message: str, *, agent: str, integration: str, operation: str) -> None:
        super().__init__(message, integration=integration, operation=operation)
        #: The agent whose call was refused.
        self.agent = agent


def _compile(pattern: str) -> re.Pattern[str]:
    # translate() rather than fnmatch(): no case folding on any platform.
    return re.compile(fnmatch.translate(pattern))


class AccessPolicy:
    """An allow-list of integration operations per agent name.

    ``rules`` maps an agent-name pattern to the permissions agents matching it
    hold. Patterns use shell-style wildcards (``*``, ``?``, ``[seq]``) and are
    case-sensitive, like agent names.

    A permission is ``"integration:operation"``, where either part may be a
    wildcard pattern. ``"integration"`` alone is short for
    ``"integration:*"`` and ``"*"`` grants everything. Operation names never
    contain ``:``, so the last ``:`` separates the two parts and an
    integration whose name contains ``:`` is written ``"a:b:*"``.
    """

    def __init__(self, rules: Mapping[str, Iterable[str]]) -> None:
        if not isinstance(rules, Mapping):
            raise TypeError("rules must map agent-name patterns to permissions")
        compiled: list[tuple[re.Pattern[str], re.Pattern[str], re.Pattern[str]]] = []
        described: dict[str, tuple[str, ...]] = {}
        for agent_pattern, permissions in rules.items():
            if not isinstance(agent_pattern, str) or not agent_pattern:
                raise ValueError("agent patterns must be non-empty strings")
            if isinstance(permissions, (str, bytes)):
                raise TypeError(
                    f"permissions for {agent_pattern!r} must be a list of strings, "
                    f"not a single string; write [{permissions!r}]"
                )
            agent_re = _compile(agent_pattern)
            normalized: list[str] = []
            for permission in permissions:
                integration, operation = _split(agent_pattern, permission)
                normalized.append(f"{integration}:{operation}")
                compiled.append((agent_re, _compile(integration), _compile(operation)))
            described[agent_pattern] = tuple(normalized)
        self._rules = tuple(compiled)
        self._described = described

    def allows(self, agent: str, integration: str, operation: str) -> bool:
        """Whether ``agent`` may call ``operation`` on ``integration``.

        Only the agent's own name is considered; the kernel applies the
        spawn-lineage attenuation on top.
        """
        if not (
            isinstance(agent, str) and isinstance(integration, str) and isinstance(operation, str)
        ):
            return False
        for agent_re, integration_re, operation_re in self._rules:
            if (
                agent_re.match(agent)
                and integration_re.match(integration)
                and operation_re.match(operation)
            ):
                return True
        return False

    def describe(self) -> dict[str, list[str]]:
        """The rules in normalized ``integration:operation`` form."""
        return {pattern: list(permissions) for pattern, permissions in self._described.items()}

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"AccessPolicy({self.describe()!r})"


def _split(agent_pattern: str, permission: object) -> tuple[str, str]:
    if not isinstance(permission, str) or not permission.strip():
        raise ValueError(
            f"permissions for {agent_pattern!r} must be non-empty strings, got {permission!r}"
        )
    permission = permission.strip()
    if permission == "*":
        return "*", "*"
    integration, sep, operation = permission.rpartition(":")
    if not sep:
        return permission, "*"
    if not integration or not operation:
        raise ValueError(
            f"permission {permission!r} for {agent_pattern!r} must look like "
            "'integration:operation', 'integration' or '*'"
        )
    return integration, operation
