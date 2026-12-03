"""Tests for the per-agent access policy on integration calls."""

import pytest

from titoos import (
    AccessDenied,
    AccessPolicy,
    Agent,
    Integration,
    IntegrationError,
    Kernel,
    Message,
    Snapshot,
)


class Vault(Integration):
    name = "vault"
    operations = ("read", "write")

    def __init__(self):
        super().__init__()
        self.calls = []

    def read(self):
        self.calls.append("read")
        return "value"

    def write(self):
        self.calls.append("write")


class Probe(Agent):
    """Spawns its children once, then tries each ``"integration:operation"`` it is sent."""

    def __init__(self, name, spawn=()):
        super().__init__(name)
        self.to_spawn = list(spawn)
        self.outcomes = []

    def step(self, ctx):
        for child in self.to_spawn:
            ctx.spawn(child)
        self.to_spawn = []
        for message in ctx.inbox:
            integration, operation = message.payload.split(":")
            try:
                ctx.call(integration, operation)
            except AccessDenied as exc:
                self.outcomes.append((message.payload, str(exc)))
            else:
                self.outcomes.append((message.payload, "ok"))
        ctx.wait()


def attempt(kernel, agent, *calls):
    for call in calls:
        kernel.bus.send(Message(sender="test", to=agent, payload=call))
    kernel.run()
    probe = kernel.get(agent)
    outcomes, probe.outcomes = probe.outcomes, []
    return outcomes


def test_rules_grant_the_union_of_every_matching_pattern():
    policy = AccessPolicy(
        {
            "fetcher-*": ["http:get"],
            "archivist": ["files"],
            "*": ["clock:now"],
            "root": ["*"],
            "reader": ["vault:re[a]d"],
        }
    )
    assert policy.allows("fetcher-1", "http", "get")
    assert not policy.allows("fetcher-1", "http", "post")
    assert policy.allows("fetcher-1", "clock", "now")
    assert policy.allows("archivist", "files", "write")
    assert not policy.allows("Archivist", "files", "write")
    assert policy.allows("root", "shell", "run")
    assert policy.allows("reader", "vault", "read")
    assert not policy.allows("nobody", "http", "get")
    assert not policy.allows("root", None, "run")
    assert policy.describe()["archivist"] == ["files:*"]


@pytest.mark.parametrize(
    "rules, error",
    [
        ({"a": "http:get"}, TypeError),
        ({"": ["http"]}, ValueError),
        ({"a": ["http:"]}, ValueError),
        ({"a": [""]}, ValueError),
        ([("a", ["http"])], TypeError),
    ],
)
def test_malformed_rules_are_refused(rules, error):
    with pytest.raises(error):
        AccessPolicy(rules)


def test_calls_the_policy_does_not_grant_never_reach_the_integration():
    kernel = Kernel(policy=AccessPolicy({"reader": ["vault:read"]}))
    vault = kernel.install(Vault())
    kernel.register(Probe("reader"))

    outcomes = attempt(kernel, "reader", "vault:read", "vault:write", "missing:read")

    assert outcomes == [
        ("vault:read", "ok"),
        ("vault:write", "agent 'reader' is not allowed to call vault:write"),
        # Refused before the registry is consulted, so the agent cannot tell
        # whether "missing" is installed.
        ("missing:read", "agent 'reader' is not allowed to call missing:read"),
    ]
    assert vault.calls == ["read"]


def test_denial_is_an_integration_error_naming_the_call():
    kernel = Kernel(policy=AccessPolicy({}))
    kernel.install(Vault())
    caught = []

    def agent(ctx):
        try:
            ctx.call("vault", "read")
        except IntegrationError as exc:
            caught.append(exc)
        ctx.exit()

    kernel.spawn("worker", agent)
    kernel.run()

    (error,) = caught
    assert isinstance(error, AccessDenied)
    assert (error.agent, error.integration, error.operation) == ("worker", "vault", "read")


def test_integration_proxy_is_subject_to_the_policy():
    kernel = Kernel(policy=AccessPolicy({"worker": ["vault:read"]}))
    vault = kernel.install(Vault())
    seen = []

    def agent(ctx):
        proxy = ctx.integration("vault")
        seen.append(proxy.read())
        for refused in (proxy.write, lambda: proxy.call("write")):
            with pytest.raises(AccessDenied):
                refused()
        ctx.exit()

    kernel.spawn("worker", agent)
    kernel.run()

    assert not kernel.errors
    assert seen == ["value"]
    assert vault.calls == ["read"]


def spawn_tree(kernel):
    """planner -> root-admin -> deep-admin, each spawned at runtime."""
    deep = Probe("deep-admin")
    root = Probe("root-admin", spawn=[deep])
    kernel.register(Probe("planner", spawn=[root]))
    kernel.run()
    return root, deep


ATTENUATION_POLICY = {"planner": ["vault:read"], "*-admin": ["vault"]}


def test_spawned_agents_hold_no_more_than_the_agents_that_spawned_them():
    kernel = Kernel(policy=AccessPolicy(ATTENUATION_POLICY))
    vault = kernel.install(Vault())
    root, deep = spawn_tree(kernel)

    assert root.lineage == ("planner",)
    assert deep.lineage == ("root-admin", "planner")
    assert attempt(kernel, "root-admin", "vault:read", "vault:write") == [
        ("vault:read", "ok"),
        (
            "vault:write",
            "agent 'root-admin' is not allowed to call vault:write: "
            "it was spawned by 'planner', which is not",
        ),
    ]
    assert attempt(kernel, "deep-admin", "vault:write") == [
        (
            "vault:write",
            "agent 'deep-admin' is not allowed to call vault:write: "
            "it descends from 'planner', which is not",
        )
    ]
    assert vault.calls == ["read"]


def test_agents_the_application_registers_hold_their_own_permissions():
    kernel = Kernel(policy=AccessPolicy(ATTENUATION_POLICY))
    kernel.install(Vault())
    kernel.register(Probe("root-admin"))

    assert attempt(kernel, "root-admin", "vault:write") == [("vault:write", "ok")]


class RecordingKernel(Kernel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.registered = []

    def register(self, agent, parent=None):
        self.registered.append((agent.name, agent.lineage))
        return super().register(agent, parent)


def test_spawns_go_through_an_overridden_register_and_stay_attenuated():
    kernel = RecordingKernel(policy=AccessPolicy(ATTENUATION_POLICY))
    kernel.install(Vault())
    spawn_tree(kernel)

    assert kernel.registered == [
        ("planner", ()),
        ("root-admin", ("planner",)),
        ("deep-admin", ("root-admin", "planner")),
    ]
    assert attempt(kernel, "deep-admin", "vault:write")[0][1].endswith(
        "it descends from 'planner', which is not"
    )


def test_spawning_an_agent_that_is_already_registered_leaves_its_lineage_alone():
    kernel = Kernel(policy=AccessPolicy(ATTENUATION_POLICY))
    kernel.install(Vault())
    admin = kernel.register(Probe("root-admin"))
    kernel.register(Probe("planner", spawn=[admin]))
    kernel.run()

    assert [(name, type(exc)) for name, exc in kernel.errors] == [("planner", ValueError)]
    assert admin.lineage == ()
    assert attempt(kernel, "root-admin", "vault:write") == [("vault:write", "ok")]


class NotifyingKernel(Kernel):
    """Tells someone about each spawned agent, which fails, before or after registering it."""

    notify_first = False

    def register(self, agent, parent=None):
        if parent is not None and self.notify_first:
            raise RuntimeError("notification failed")
        super().register(agent, parent)
        if parent is not None:
            raise RuntimeError("notification failed")
        return agent


@pytest.mark.parametrize("notify_first", [False, True], ids=["after", "before"])
def test_a_failing_register_override_leaves_the_lineage_matching_the_outcome(notify_first):
    kernel = NotifyingKernel(policy=AccessPolicy(ATTENUATION_POLICY))
    kernel.notify_first = notify_first
    kernel.install(Vault())
    admin = Probe("root-admin")
    kernel.register(Probe("planner", spawn=[admin]))
    kernel.run()

    assert [(name, type(exc)) for name, exc in kernel.errors] == [("planner", RuntimeError)]
    if notify_first:  # never registered, so the agent is left as it was
        assert admin.lineage == ()
        assert [agent.name for agent in kernel.agents] == ["planner"]
    else:  # registered, so it runs and must stay attenuated
        assert admin.lineage == ("planner",)
        assert attempt(kernel, "root-admin", "vault:write")[0][1].endswith(
            "it was spawned by 'planner', which is not"
        )


def test_lineage_survives_a_snapshot():
    kernel = Kernel(policy=AccessPolicy(ATTENUATION_POLICY))
    kernel.install(Vault())
    spawn_tree(kernel)

    snapshot = Snapshot.from_json(kernel.snapshot().to_json())
    restored = Kernel.restore(
        snapshot, {"Probe": Probe}, policy=AccessPolicy(ATTENUATION_POLICY)
    )
    restored.install(Vault())

    assert restored.get("deep-admin").lineage == ("root-admin", "planner")
    assert attempt(restored, "deep-admin", "vault:write")[0][1].endswith(
        "it descends from 'planner', which is not"
    )


def test_snapshots_from_before_lineage_still_load():
    kernel = Kernel()
    kernel.register(Probe("planner"))
    data = kernel.snapshot().to_dict()
    for record in data["agents"]:
        del record["lineage"]

    restored = Kernel.restore(Snapshot.from_dict(data), {"Probe": Probe})

    assert restored.get("planner").lineage == ()
