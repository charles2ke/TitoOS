"""Agent primitives: the base :class:`Agent` and its execution context."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from functools import partial
from typing import TYPE_CHECKING, Any, Callable

from .integrations.base import IntegrationProxy
from .message import BROADCAST, Message, _make_message

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .bus import _Outbox
    from .kernel import Kernel


class RestartPolicy(str, Enum):
    """What the kernel does when an agent raises out of :meth:`Agent.step`."""

    #: Leave the agent FAILED. The default, and the historical behaviour.
    NEVER = "never"
    #: Reset the agent to READY and run it again, up to ``max_restarts``.
    ON_FAILURE = "on_failure"


class AgentState(str, Enum):
    """Lifecycle state of an agent inside the kernel."""

    READY = "ready"
    RUNNING = "running"
    WAITING = "waiting"
    DONE = "done"
    FAILED = "failed"


#: States in which an agent may still run. A tuple rather than a set: the
#: membership test then succeeds on identity without hashing the enum member.
_LIVE_STATES = (AgentState.READY, AgentState.RUNNING, AgentState.WAITING)


@dataclass
class Context:
    """Everything an agent needs during a single scheduling tick."""

    kernel: "Kernel"
    agent: "Agent"
    tick: int
    inbox: list[Message] = field(default_factory=list)
    #: Set by the kernel for the duration of a tick: where :meth:`send` and
    #: :meth:`broadcast` hold messages until the tick barrier.
    _outbox: "_Outbox | None" = field(default=None, init=False, repr=False, compare=False)

    def send(self, to: str, payload: Any = None, **metadata: Any) -> Message:
        """Send ``payload`` to the agent named ``to``; it arrives next tick.

        An unknown recipient raises :class:`KeyError` at once. Messages sent
        during a tick are delivered at the barrier, sender by sender in
        registration order and in the order each agent sent them, so the
        order of a mailbox is the same with any backend.
        """
        message = _make_message(self.agent.name, to, payload, metadata)
        bus = self.kernel.bus
        outbox = self._outbox
        if outbox is None:
            bus.send(message)
            return message
        recipient = bus._recipient_mailbox(to)
        if not outbox.stage(message, recipient):
            bus.send(message)
        return message

    def broadcast(self, payload: Any = None, **metadata: Any) -> Message:
        """Send ``payload`` to every other agent, arriving next tick.

        Recipients are fixed at the tick barrier, so the broadcast also
        reaches agents spawned during the same tick.
        """
        return self.send(BROADCAST, payload, **metadata)

    def spawn(self, agent: "Agent") -> "Agent":
        """Register ``agent`` as a child of the running agent.

        The child is supervised by its parent: if it fails and exhausts its
        restarts, the parent is notified (see :meth:`Kernel.register`). Under
        an :class:`~titoos.policy.AccessPolicy` the child may only make the
        integration calls that the running agent may make too.
        """
        return self.kernel._spawn(self.agent, agent)

    def children(self) -> tuple["Agent", ...]:
        """The agents spawned by the running agent that still exist."""
        return self.kernel.children_of(self.agent.name)

    def call(self, integration: str, operation: str, /, *args: Any, **kwargs: Any) -> Any:
        """Invoke ``operation`` on the installed integration ``integration``.

        This is how an agent touches the world outside the kernel: HTTP, the
        filesystem, a subprocess, the clock. The call happens inside the
        running step, so it stays inside the tick barrier like any other work.
        Unknown integrations and operations raise
        :class:`~titoos.integrations.base.IntegrationError`, and calls the
        kernel's access policy refuses raise its subclass
        :class:`~titoos.policy.AccessDenied`.
        """
        return self.kernel._call_integration(self.agent, integration, operation, args, kwargs)

    def integration(self, name: str) -> "IntegrationProxy":
        """A restricted handle on the installed integration named ``name``.

        The handle exposes only the operations the integration advertises, as
        methods, so ``ctx.integration("http").get(url)`` is another spelling of
        ``ctx.call("http", "get", url)`` and nothing more: an agent cannot
        reach an unadvertised method or close a resource other agents share.
        """
        return IntegrationProxy(self.kernel.integrations.get(name), partial(self.call, name))

    def wait(self) -> None:
        """Block the agent until a message arrives.

        The agent stays alive but is skipped on subsequent ticks until its
        mailbox is non-empty, so an idle agent costs neither a scheduler slot
        nor a worker thread. Calling :meth:`exit` afterwards still ends it.
        """
        self.agent.state = AgentState.WAITING

    def exit(self) -> None:
        """Mark the running agent as finished; it will not be scheduled again."""
        self.agent.state = AgentState.DONE


class Agent:
    """Base class for every unit of work scheduled by the kernel."""

    #: How the kernel reacts when this agent raises. Override per subclass or
    #: per instance.
    restart_policy: "RestartPolicy" = RestartPolicy.NEVER
    #: Maximum number of restarts before the failure becomes permanent.
    max_restarts: int = 3
    #: Names of the agents that spawned this one at runtime, nearest first;
    #: empty for agents the application registered itself. Set by
    #: :meth:`Context.spawn`.
    lineage: tuple[str, ...] = ()

    def __init__(self, name: str) -> None:
        if not name:
            raise ValueError("agent name must be a non-empty string")
        self.name = name
        self.state = AgentState.READY
        #: Name of the agent that spawned this one, if any.
        self.parent: str | None = None
        #: How often the kernel has restarted this agent so far.
        self.restarts = 0

    def on_restart(self) -> None:
        """Hook called just before a restarted agent becomes runnable again.

        Override to reset any internal state the failed step may have left
        inconsistent. The default does nothing.
        """

    @property
    def is_alive(self) -> bool:
        """True while the agent may still run; waiting agents are alive."""
        return self.state in _LIVE_STATES

    def step(self, ctx: Context) -> None:
        """Perform one unit of work. Subclasses must override this.

        May also be declared ``async def``; such agents require the asyncio
        execution backend.
        """
        raise NotImplementedError

    def save_state(self) -> dict[str, Any]:
        """Return this agent's durable state as a plain, serializable dict.

        The default saves nothing: an agent is restored with its lifecycle
        state and supervision counters, but no internal attributes. Override
        together with :meth:`load_state` to persist real work.
        """
        return {}

    def load_state(self, data: dict[str, Any]) -> None:
        """Restore the state previously returned by :meth:`save_state`."""

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"<{type(self).__name__} {self.name} {self.state.value}>"


class FunctionAgent(Agent):
    """Adapts a plain callable ``fn(ctx)`` into an :class:`Agent`.

    The callable may be ``async def``; the coroutine is returned so the
    asyncio backend can await it rather than dropping it on the floor.
    """

    def __init__(self, name: str, fn: Callable[[Context], Any]) -> None:
        super().__init__(name)
        self._fn = fn

    @property
    def wrapped(self) -> Callable[[Context], Any]:
        """The callable this agent adapts."""
        return self._fn

    def step(self, ctx: Context) -> Any:
        return self._fn(ctx)
