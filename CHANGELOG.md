# Changelog

Notable changes to TitoOS. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html): while the major
version is 0, a minor release may break compatibility, and says so here.

## 0.3.0 (unreleased)

### Added

- Real-GPU tests for `CudaBackend` carry a `gpu` pytest marker, cover every
  visible device with threaded ticks, and print the GPU, driver and library
  versions. Setting `TITOOS_REQUIRE_GPU=torch` (or `cupy`) turns their skip
  into a failure on machines that should have a GPU.
- CI also runs the test suite on Linux aarch64.
- README: which hardware `CudaBackend` is verified on (no real GPU run is
  recorded yet), a decision on AWS Trainium (not supported for now; plan for a
  `torch.accelerator` driver), and how to run GPU agents in an AWS AI Factory
  with in-factory model endpoints and a private CA.
- `AccessPolicy`: per-agent, default-deny permissions for integration
  operations. Spawned agents also need the permissions of every agent above
  them. A refused call raises `AccessDenied`, an `IntegrationError`.
- `AuditLog`: a record of agent lifecycle events, integration calls, dashboard
  actions and failed sign-ins, never including payloads, arguments or
  exception messages. `JsonLinesAuditSink` writes a SHA-256 or HMAC-SHA256
  hash chain that `verify_audit_trail` checks; `LoggingAuditSink` hands events
  to `logging`.
- `Metrics`: Prometheus series for ticks, agent steps, restarts, messages and
  integration calls, served by the dashboard at `/metrics`.
- Snapshot signing: `Snapshot.save()`, `Snapshot.load()` and the
  `to_*`/`from_*` methods take `key=` (and `key_id=`, or a key ring) for
  HMAC-SHA256 signatures, and raise `SnapshotIntegrityError` on a mismatch.
  `save()` writes atomically, to a file readable by its owner only.
- `Kernel(policy=..., audit=..., metrics=...)`, which `Kernel.restore()` takes
  too. Snapshots record each agent's spawn lineage; older snapshots still load.
- Dashboard sign-in: `ApiToken` bearer tokens with `viewer` and `operator`
  roles, HTTPS through `ssl_context`, `/healthz` and `/readyz` probes with
  custom `checks`, and `/api/whoami`. The page gains a sign-in form, a
  read-only view for viewers, the audit trail and the access policy.
- `python -m titoos.gui`: tokens from `TITOOS_GUI_OPERATOR_TOKEN` and
  `TITOOS_GUI_VIEWER_TOKEN`, `--generate-token`, `--certfile`/`--keyfile`
  (HTTPS with TLS 1.2 or later, whatever Python's own default),
  `--audit-log` (keyed by `TITOOS_AUDIT_KEY`), `--allowed-host`, `--insecure`,
  and a clean stop on `SIGTERM`.
- A `py.typed` marker, project URLs and classifiers, this changelog,
  `SECURITY.md`, and CI.

### Changed

- **Breaking:** `KernelGUI` refuses a `host` that is not a loopback address
  unless it has `tokens`, or `insecure=True` says a proxy in front of it
  authenticates requests. Before, `allowed_hosts=` alone served an
  unauthenticated dashboard to anyone who could reach it.
- The dashboard's `Server` header no longer includes the Python version.

### Fixed

- The dashboard answers a deeply nested JSON request body with 400 instead of
  dropping the connection and logging a traceback.

### Security

- The dashboard can no longer be exposed to a network without sign-in by
  accident (see **Changed**), and failed sign-ins are audited.

## 0.2.0 and earlier

Before this changelog, changes were described in their pull requests. The
repository tags `v1` and `v1.5` mark points in this history; the package
version at both was 0.2.0.

- [#15](https://github.com/charles2ke/TitoOS/pull/15): require Python 3.11+;
  deterministic mail order; A2A `list_tasks`; MCP list caching.
- [#14](https://github.com/charles2ke/TitoOS/pull/14): MCP and A2A clients.
- [#13](https://github.com/charles2ke/TitoOS/pull/13): `CudaBackend` for GPU
  agents; faster kernel hot paths.
- [#12](https://github.com/charles2ke/TitoOS/pull/12): the browser GUI,
  `titoos.gui`.
- [#10](https://github.com/charles2ke/TitoOS/pull/10),
  [#11](https://github.com/charles2ke/TitoOS/pull/11): README and developer
  experience.
- [#8](https://github.com/charles2ke/TitoOS/pull/8): platform adapters for
  agents written for other frameworks.
- [#7](https://github.com/charles2ke/TitoOS/pull/7): `ShellIntegration` runs
  only pre-resolved absolute executables.
- [#5](https://github.com/charles2ke/TitoOS/pull/5): the integration layer.
- [#4](https://github.com/charles2ke/TitoOS/pull/4): faster scheduling, bus
  locking and message allocation.
- [#2](https://github.com/charles2ke/TitoOS/pull/2): the kernel: cooperative
  scheduler and message bus.
