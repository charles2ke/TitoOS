# Security Policy

## Supported versions

Security fixes go into the latest release line. Versions here are the
package version, `titoos.__version__`.

| Version | Supported |
| ------- | --------- |
| 0.3.x   | Yes       |
| < 0.3   | No        |

## Reporting a vulnerability

Please do not report security problems in public issues, pull requests or
discussions. Report them privately through GitHub's
[private vulnerability reporting](https://github.com/charles2ke/TitoOS/security/advisories/new)
for this repository, and include:

- the affected version or commit;
- what an attacker can do, and what they need first (network access to the
  dashboard, control over an agent's input, write access to a snapshot, ...);
- steps or a short script that reproduce it.

What to expect. These are aims, not contractual commitments:

- an acknowledgement within 5 working days;
- an assessment within 30 days, and for a confirmed problem a fix or a
  mitigation plan;
- coordinated disclosure through a GitHub security advisory and a release
  containing the fix, crediting you unless you would rather not be named.

## Threat model

TitoOS runs agents as Python code in one process. What it defends, and what it
leaves to you:

| TitoOS defends | Out of scope |
| --- | --- |
| The dashboard: bearer-token sign-in, roles, host-name and origin checks, TLS. | Hostile Python in an agent: agents share the kernel's process and can reach `ctx.kernel`. Run untrusted code in another process. |
| Integrations: default-deny allowlists, path confinement, no shell, redirect rules, size caps. | An agent that never returns from `step()`; Python code cannot be preempted. |
| `AccessPolicy` decisions for well-behaved agents, including spawn-lineage attenuation. | The MCP servers and A2A agents you connect to, and what they return. |
| Detecting edited, removed, inserted or reordered audit-trail lines, and altered or wrongly signed snapshots. | Audit lines cut off the end of a trail; an older snapshot with a valid signature being restored. |
| Keeping integration credentials and dashboard tokens out of logs, `describe()` output and redirects. | The host, the Python runtime, and where keys and tokens are stored. |

## Hardening checklist

[Running in production](README.md#running-in-production) in the README has the
details. In short:

1. Give the kernel an `AccessPolicy`, and install only the integrations agents
   need, with narrow allowlists.
2. Keep a keyed audit trail, ship a copy off the host, and verify it on a
   schedule.
3. Serve the dashboard with tokens and TLS 1.2 or later. Use `insecure=True`
   only behind a proxy that authenticates every request.
4. Sign snapshots. Use random keys of 32 bytes, kept outside source code.
5. Keep TitoOS and Python up to date.
