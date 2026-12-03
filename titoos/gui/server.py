"""A browser dashboard for a running :class:`~titoos.kernel.Kernel`.

:class:`KernelGUI` wraps a kernel in a small HTTP server built on the standard
library only. It serves a single-page dashboard plus a JSON API, so the same
operations are available to the page, to ``curl``, to probes and to tests:

======================  ========  ==================================================
Route                   Role      Purpose
======================  ========  ==================================================
``GET  /``                        The dashboard page.
``GET  /healthz``                 Liveness: ``200`` while the server answers.
``GET  /readyz``                  Readiness: ``503`` while the audit log or a check
                                  is failing.
``GET  /metrics``       viewer    Prometheus metrics, if the kernel keeps them.
``GET  /api/whoami``    viewer    The caller's name and role.
``GET  /api/state``     viewer    Tick, agents, mailboxes, errors, reports, audit
                                  trail and access policy.
``GET  /api/snapshot``  operator  :meth:`Kernel.snapshot` as JSON.
``POST /api/step``      operator  Run one tick.
``POST /api/run``       operator  Run up to ``{"max_ticks": N}`` ticks.
``POST /api/send``      operator  Post ``{"to": ..., "payload": ...}`` onto the bus.
======================  ========  ==================================================

The GUI drives the kernel itself: every tick it runs happens under one lock,
so state is only ever read at a tick boundary. Do not also call ``step()`` or
``run()`` from another thread while a GUI is attached.

Without ``tokens`` the server is for one person on one machine. It binds to
``127.0.0.1`` and refuses any other address unless ``insecure=True``; it
answers only to the host names it was bound under (which defeats DNS
rebinding), and accepts ``POST`` only with a JSON body and, when the browser
sends one, a same-origin ``Origin`` header — so a web page on another site
cannot drive the kernel. Everyone who can connect is an operator.

With ``tokens`` (see :mod:`titoos.gui.auth`) every route marked above needs
``Authorization: Bearer <token>`` of at least that role, and the server may
listen on any address. Pass ``ssl_context`` — or terminate TLS in front of
it — so tokens never cross a network in clear text. Sign-ins with a wrong
token, refused requests and every operator action are recorded in the
kernel's audit log, if it has one.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import ssl
import sys
import threading
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from types import TracebackType
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping

from ..message import Message
from ..metrics import CONTENT_TYPE as METRICS_CONTENT_TYPE
from .auth import ApiToken, Role, _TokenTable

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..kernel import Kernel, TickReport

_logger = logging.getLogger(__name__)

#: Largest request body the API accepts. Every request is a few fields.
MAX_BODY = 64 * 1024
#: Upper bound on ``POST /api/run``; a run holds the GUI lock until it ends.
MAX_RUN_TICKS = 10_000
#: Messages listed per mailbox in ``/api/state``; the count is always exact.
MAX_MESSAGES_SHOWN = 50
#: Audit events listed in ``/api/state``, newest first.
MAX_AUDIT_SHOWN = 50
#: Seconds a connection may stall, the TLS handshake included, before it is dropped.
CONNECTION_TIMEOUT = 30
#: Who a request is when the GUI has no tokens.
ANONYMOUS = "anonymous"

_LOOPBACK_NAMES = ("127.0.0.1", "localhost", "[::1]")
_JSON = "application/json; charset=utf-8"


def _jsonable(value: Any) -> Any:
    """``value`` if it survives JSON encoding, otherwise its ``repr``."""
    try:
        encoded = json.dumps(value, allow_nan=False)
    except (TypeError, ValueError):
        return repr(value)
    return json.loads(encoded)


def _message(message: Message) -> dict[str, Any]:
    return {
        "sender": message.sender,
        "to": message.to,
        "payload": _jsonable(message.payload),
        "metadata": {key: _jsonable(v) for key, v in message.metadata.items()},
    }


def _report(report: "TickReport") -> dict[str, Any]:
    return {
        "tick": report.tick,
        "ran": list(report.ran),
        "failed": list(report.failed),
        "waiting": list(report.waiting),
        "restarted": list(report.restarted),
    }


class GUIError(ValueError):
    """A request the GUI refuses; reported to the client as ``400``."""


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        error = sys.exc_info()[1]
        if isinstance(error, OSError):
            # Failed TLS handshakes, clients hanging up, idle timeouts.
            _logger.debug("connection from %s failed: %s", client_address[0], error)
        else:
            _logger.exception("error serving a request from %s", client_address[0])


class KernelGUI:
    """Serve a dashboard for ``kernel`` over HTTP.

    ``port=0`` picks a free port; read the result from :attr:`url`. Use
    :meth:`start` to serve from a background thread, or :meth:`serve_forever`
    to block. The object is also a context manager that stops the server::

        with KernelGUI(kernel).start() as gui:
            print(gui.url)

    ``sender`` is the name messages posted from the GUI carry. ``history``
    bounds how many tick reports are kept. ``allowed_hosts`` adds host names
    (without port) the server answers to, for a non-loopback ``host``.

    ``tokens`` turns on sign-in (see :mod:`titoos.gui.auth`); without them a
    ``host`` other than a loopback address is refused unless ``insecure=True``
    says something in front of the server authenticates requests.
    ``ssl_context`` serves HTTPS; build one with
    ``ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)``, set its
    ``minimum_version`` to ``ssl.TLSVersion.TLSv1_2`` and call
    ``load_cert_chain()``. ``checks`` maps names to callables that
    ``/readyz`` calls; one returning false or raising makes the server not
    ready. Keep them quick: they run on the probe's request thread.
    """

    def __init__(
        self,
        kernel: "Kernel",
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        sender: str = "gui",
        history: int = 50,
        allowed_hosts: Iterable[str] = (),
        tokens: Iterable[ApiToken] = (),
        ssl_context: ssl.SSLContext | None = None,
        insecure: bool = False,
        checks: Mapping[str, Callable[[], object]] | None = None,
    ) -> None:
        if not sender:
            raise ValueError("sender must be a non-empty string")
        if history < 1:
            raise ValueError("history must be at least 1")
        token_table = _TokenTable(tokens)
        loopback = _is_loopback(host)
        if not token_table and not loopback and not insecure:
            raise ValueError(
                f"refusing to serve the dashboard on {host!r} without sign-in: anyone "
                "who can reach it could drive the kernel. Pass tokens=[ApiToken(...)] "
                "(with an ssl_context), or insecure=True if a proxy in front of it "
                "authenticates every request"
            )
        checks = dict(checks or {})
        for name, check in checks.items():
            if name == "audit":
                raise ValueError("the readiness check name 'audit' is reserved")
            if not callable(check):
                raise TypeError(f"readiness check {name!r} is not callable")
        self._tokens = token_table
        self._checks = checks
        self._tls = ssl_context is not None
        self.kernel = kernel
        self.sender = sender
        self.reports: deque[TickReport] = deque(maxlen=history)
        self._lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._stop_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._serve_thread: threading.Thread | None = None
        self._serving = threading.Event()
        self._stopped = False
        self._server = _Server((host, port), _make_handler(self))
        if ssl_context is not None:
            try:
                # The handshake runs on each request's own thread (see the
                # handler's setup()), so a stalled client cannot block accept().
                self._server.socket = ssl_context.wrap_socket(
                    self._server.socket, server_side=True, do_handshake_on_connect=False
                )
            except BaseException:
                self._server.server_close()
                raise
        self.host = host
        self.port: int = self._server.server_address[1]
        names = {host, *allowed_hosts}
        if host in ("127.0.0.1", "localhost"):
            names.update(_LOOPBACK_NAMES)
        self._allowed_hosts = frozenset(
            f"{_bracket(name)}:{self.port}".lower() for name in names
        )
        if not loopback and not token_table:
            _logger.warning(
                "the dashboard on %s accepts every request (insecure=True); "
                "make sure a proxy in front of it authenticates them",
                host,
            )
        elif not loopback and not self._tls:
            _logger.warning(
                "dashboard tokens on %s travel in clear text; pass ssl_context or "
                "terminate TLS in front of the server",
                host,
            )

    # -- operations ---------------------------------------------------------

    def state(self) -> dict[str, Any]:
        """Everything the dashboard shows, as JSON-friendly data."""
        with self._lock:
            kernel = self.kernel
            mailboxes = kernel.bus.dump()
            audit = kernel.audit
            agents = [
                {
                    "name": agent.name,
                    "kind": type(agent).__name__,
                    "state": agent.state.value,
                    "alive": agent.is_alive,
                    "parent": agent.parent,
                    "restarts": agent.restarts,
                    "pending": len(mailboxes.get(agent.name, ())),
                }
                for agent in kernel.agents
            ]
            return {
                "tick": kernel.tick,
                "stop_reason": kernel.stop_reason.value if kernel.stop_reason else None,
                "quiescent": kernel.is_quiescent(),
                "backend": type(kernel.backend).__name__,
                "sender": self.sender,
                "agents": agents,
                "mailboxes": {
                    name: {
                        "count": len(messages),
                        "messages": [_message(m) for m in messages[:MAX_MESSAGES_SHOWN]],
                    }
                    for name, messages in mailboxes.items()
                },
                "errors": [
                    {"agent": name, "type": type(exc).__name__, "error": str(exc)}
                    for name, exc in kernel.errors
                ],
                "integrations": list(kernel.integrations.names()),
                "reports": [_report(r) for r in reversed(self.reports)],
                "audit": {
                    "enabled": audit is not None,
                    "healthy": None if audit is None else audit.healthy,
                    "events": []
                    if audit is None
                    else [event.to_dict() for event in reversed(audit.recent(MAX_AUDIT_SHOWN))],
                },
                "policy": None if kernel.policy is None else kernel.policy.describe(),
                "metrics": kernel.metrics is not None,
            }

    def step(self, *, actor: str = "operator") -> dict[str, Any]:
        """Run one tick and return its report.

        ``actor`` names who asked, for the audit trail; the HTTP API passes
        the token's name.
        """
        with self._lock:
            try:
                report = self.kernel.step()
            except BaseException as exc:
                self._audit("gui.step", actor, outcome="error", error=type(exc).__name__)
                raise
            self.reports.append(report)
            self._audit("gui.step", actor, tick=report.tick)
        return _report(report)

    def run(self, max_ticks: int = 100, *, actor: str = "operator") -> dict[str, Any]:
        """Run like :meth:`Kernel.run` and return the reports and stop reason."""
        if isinstance(max_ticks, bool) or not isinstance(max_ticks, int):
            raise GUIError("max_ticks must be an integer")
        if not 0 <= max_ticks <= MAX_RUN_TICKS:
            raise GUIError(f"max_ticks must be between 0 and {MAX_RUN_TICKS}")
        with self._lock:
            try:
                reports = self.kernel.run(max_ticks=max_ticks)
            except BaseException as exc:
                self._audit(
                    "gui.run", actor, outcome="error", error=type(exc).__name__,
                    max_ticks=max_ticks,
                )
                raise
            self.reports.extend(reports)
            reason = self.kernel.stop_reason
            self._audit(
                "gui.run", actor, max_ticks=max_ticks, ticks=len(reports), stop_reason=reason
            )
        return {
            "reports": [_report(r) for r in reports],
            "stop_reason": reason.value if reason else None,
        }

    def send(
        self,
        to: str,
        payload: Any = None,
        metadata: dict[str, Any] | None = None,
        *,
        actor: str = "operator",
    ) -> dict[str, Any]:
        """Post a message from :attr:`sender`; ``to="*"`` broadcasts it.

        The audit trail records who sent a message to whom, never its payload.
        """
        if not isinstance(to, str) or not to:
            raise GUIError("'to' must be a non-empty string")
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise GUIError("'metadata' must be an object")
        message = Message(sender=self.sender, to=to, payload=payload, metadata=metadata)
        with self._lock:
            try:
                self.kernel.bus.send(message)
            except BaseException as exc:
                self._audit(
                    "gui.send", actor, target=to, outcome="error", error=type(exc).__name__
                )
                if isinstance(exc, KeyError):
                    raise GUIError(exc.args[0]) from None
                raise
            self._audit("gui.send", actor, target=to)
            return _message(message)

    def snapshot(self, *, actor: str = "operator") -> str:
        """The kernel's snapshot as JSON text."""
        with self._lock:
            try:
                text = self.kernel.snapshot().to_json()
            except BaseException as exc:
                self._audit("gui.snapshot", actor, outcome="error", error=type(exc).__name__)
                raise
            self._audit("gui.snapshot", actor, tick=self.kernel.tick)
            return text

    def readiness(self) -> tuple[bool, dict[str, bool]]:
        """Whether the server is ready, and the result of each check.

        Not ready while a sink of the kernel's audit log is failing or a
        ``checks`` callable returns false or raises. Never waits for a tick to
        finish, so probes are answered during a long run too.
        """
        results: dict[str, bool] = {}
        audit = self.kernel.audit
        if audit is not None:
            results["audit"] = audit.healthy
        for name, check in self._checks.items():
            try:
                results[name] = bool(check())
            except Exception:  # noqa: BLE001 - a raising check means "not ready"
                _logger.warning("readiness check %r raised", name, exc_info=True)
                results[name] = False
        return all(results.values()), results

    def _audit(
        self,
        action: str,
        actor: str,
        *,
        target: str | None = None,
        outcome: str = "ok",
        **details: Any,
    ) -> None:
        audit = self.kernel.audit
        if audit is not None:
            audit.record(action, actor=actor, target=target, outcome=outcome, **details)

    # -- server lifecycle ---------------------------------------------------

    @property
    def url(self) -> str:
        scheme = "https" if self._tls else "http"
        return f"{scheme}://{_bracket(self.host)}:{self.port}/"

    def start(self) -> "KernelGUI":
        """Serve from a daemon thread and return ``self``."""
        with self._lifecycle_lock:
            if self._thread is not None or self._stopped:
                raise RuntimeError("GUI already started or stopped")
            self._thread = threading.Thread(
                target=self.serve_forever, name="titoos-gui", daemon=True
            )
            self._thread.start()
        return self

    def serve_forever(self) -> None:
        """Serve on the calling thread until :meth:`stop` is called elsewhere."""
        with self._lifecycle_lock:
            if self._stopped:
                return
            if self._serving.is_set():
                raise RuntimeError("GUI already serving")
            self._serve_thread = threading.current_thread()
            self._serving.set()
        try:
            self._server.serve_forever()
        finally:
            with self._lifecycle_lock:
                self._serving.clear()
                self._serve_thread = None

    def stop(self) -> None:
        """Stop serving and release the port. The kernel is left untouched."""
        with self._stop_lock:
            with self._lifecycle_lock:
                self._stopped = True
                serving = self._serving.is_set()
                serve_thread = self._serve_thread
                thread = self._thread
            if serving:
                self._server.shutdown()
            if serve_thread is not None and serve_thread is not threading.current_thread():
                serve_thread.join()
            elif thread is not None and thread is not threading.current_thread():
                thread.join()
            self._server.server_close()
            with self._lifecycle_lock:
                self._thread = None

    def __enter__(self) -> "KernelGUI":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    def _host_allowed(self, host: str | None) -> bool:
        return host is not None and host.lower() in self._allowed_hosts


def _is_loopback(host: str) -> bool:
    """Whether ``host`` only accepts connections from this machine."""
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def _bracket(host: str) -> str:
    """``host`` as it appears before ``:port`` — IPv6 literals in brackets."""
    if ":" in host and not host.startswith("["):
        return f"[{host}]"
    return host


def _page() -> bytes:
    return resources.files(__package__).joinpath("static/index.html").read_bytes()


def _make_handler(gui: KernelGUI) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "TitoOS-GUI"
        timeout = CONNECTION_TIMEOUT

        def version_string(self) -> str:
            # Leave the Python version out of the Server header.
            return self.server_version

        def setup(self) -> None:
            if gui._tls:
                self.request.settimeout(self.timeout)
                self.request.do_handshake()
            super().setup()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            _logger.debug("%s - " + format, self.address_string(), *args)

        # -- helpers --------------------------------------------------------

        def _send(
            self,
            status: HTTPStatus,
            body: bytes,
            content_type: str,
            headers: Mapping[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; "
                "style-src 'unsafe-inline'; connect-src 'self'; "
                "base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
            )
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(
            self, status: HTTPStatus, data: Any, headers: Mapping[str, str] | None = None
        ) -> None:
            body = json.dumps(data, default=repr).encode("utf-8")
            self._send(status, body, _JSON, headers)

        def _error(
            self, status: HTTPStatus, message: str, headers: Mapping[str, str] | None = None
        ) -> None:
            self._json(status, {"error": message}, headers)

        def _guard(self) -> bool:
            if not gui._host_allowed(self.headers.get("Host")):
                self._error(HTTPStatus.FORBIDDEN, "host not allowed")
                return False
            return True

        def _presented_token(self) -> str | None:
            """The bearer token sent, ``""`` for another scheme, ``None`` if none."""
            header = self.headers.get("Authorization")
            if header is None:
                return None
            scheme, _, credentials = header.strip().partition(" ")
            return credentials.strip() if scheme.lower() == "bearer" else ""

        def _authorize(self, path: str, needed: Role) -> tuple[str, Role] | None:
            """Who is calling, if they may use ``path``; otherwise answer and return None.

            Without tokens the Host check has already passed and everyone is
            an operator.
            """
            if not gui._tokens:
                return ANONYMOUS, Role.OPERATOR
            presented = self._presented_token()
            found = gui._tokens.lookup(presented) if presented else None
            if found is None:
                if presented is not None:
                    gui._audit(
                        "gui.auth_failed", ANONYMOUS, outcome="denied",
                        path=path, remote=self.client_address[0],
                    )
                self._error(
                    HTTPStatus.UNAUTHORIZED,
                    "a valid bearer token is required",
                    {"WWW-Authenticate": 'Bearer realm="titoos"'},
                )
                return None
            name, role = found
            if not role.permits(needed):
                gui._audit(
                    "gui.forbidden", name, outcome="denied",
                    path=path, remote=self.client_address[0],
                )
                self._error(
                    HTTPStatus.FORBIDDEN,
                    f"{name!r} has the {role.value} role; this needs {needed.value}",
                )
                return None
            return name, role

        def _body(self) -> dict[str, Any] | None:
            content_type = self.headers.get("Content-Type", "")
            if content_type.split(";")[0].strip().lower() != "application/json":
                self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "expected application/json")
                return None
            origin = self.headers.get("Origin")
            # Bearer tokens are never sent automatically by a browser, so the
            # same-origin check only matters when there are none.
            if origin is not None and not gui._tokens:
                scheme, _, rest = origin.partition("://")
                expected = "https" if gui._tls else "http"
                if scheme != expected or not gui._host_allowed(rest):
                    self._error(HTTPStatus.FORBIDDEN, "cross-origin request refused")
                    return None
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if not 0 <= length <= MAX_BODY:
                self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "invalid body length")
                return None
            raw = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(raw)
            except (ValueError, RecursionError):
                self._error(HTTPStatus.BAD_REQUEST, "body is not valid JSON")
                return None
            if not isinstance(data, dict):
                self._error(HTTPStatus.BAD_REQUEST, "body must be a JSON object")
                return None
            return data

        def _ready(self) -> None:
            ready, checks = gui.readiness()
            body: dict[str, Any] = {"status": "ready" if ready else "not ready"}
            if gui._tokens:
                presented = self._presented_token()
                detailed = bool(presented) and gui._tokens.lookup(presented) is not None
            else:
                detailed = gui._host_allowed(self.headers.get("Host"))
            if detailed:
                body["checks"] = checks
            self._json(HTTPStatus.OK if ready else HTTPStatus.SERVICE_UNAVAILABLE, body)

        # -- routes ---------------------------------------------------------

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            # Probes come from load balancers and orchestrators that address
            # the server by whatever IP they like, so they skip the Host check.
            if path == "/healthz":
                self._json(HTTPStatus.OK, {"status": "ok"})
                return
            if path == "/readyz":
                self._ready()
                return
            if not gui._tokens and not self._guard():
                return
            if path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, _page(), "text/html; charset=utf-8")
                return
            needed = {
                "/metrics": Role.VIEWER,
                "/api/whoami": Role.VIEWER,
                "/api/state": Role.VIEWER,
                "/api/snapshot": Role.OPERATOR,
            }.get(path)
            if needed is None:
                self._error(HTTPStatus.NOT_FOUND, "not found")
                return
            caller = self._authorize(path, needed)
            if caller is None:
                return
            name, role = caller
            if path == "/metrics":
                metrics = gui.kernel.metrics
                if metrics is None:
                    self._error(HTTPStatus.NOT_FOUND, "this kernel keeps no metrics")
                    return
                self._send(HTTPStatus.OK, metrics.render().encode("utf-8"), METRICS_CONTENT_TYPE)
            elif path == "/api/whoami":
                self._json(
                    HTTPStatus.OK,
                    {"name": name, "role": role.value, "auth": bool(gui._tokens)},
                )
            elif path == "/api/state":
                self._json(HTTPStatus.OK, gui.state())
            else:
                try:
                    text = gui.snapshot(actor=name)
                except (RuntimeError, TypeError, ValueError) as exc:
                    self._error(HTTPStatus.CONFLICT, f"cannot snapshot: {exc}")
                    return
                self._send(HTTPStatus.OK, text.encode("utf-8"), _JSON)

        def do_POST(self) -> None:  # noqa: N802
            if not gui._tokens and not self._guard():
                return
            path = self.path.split("?", 1)[0]
            if path not in ("/api/step", "/api/run", "/api/send"):
                self._error(HTTPStatus.NOT_FOUND, "not found")
                return
            caller = self._authorize(path, Role.OPERATOR)
            if caller is None:
                return
            name = caller[0]
            data = self._body()
            if data is None:
                return
            try:
                if path == "/api/step":
                    result = gui.step(actor=name)
                elif path == "/api/run":
                    result = gui.run(data.get("max_ticks", 100), actor=name)
                else:
                    result = gui.send(
                        data.get("to", ""), data.get("payload"), data.get("metadata"),
                        actor=name,
                    )
            except GUIError as exc:
                self._error(HTTPStatus.BAD_REQUEST, str(exc))
                return
            except Exception as exc:  # the kernel itself refused, e.g. TypeError
                _logger.exception("GUI request %s failed", path)
                self._error(
                    HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(exc).__name__}: {exc}"
                )
                return
            self._json(HTTPStatus.OK, result)

    return Handler
