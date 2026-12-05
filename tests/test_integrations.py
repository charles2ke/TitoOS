"""Tests for the integration layer and the drivers shipped with it."""

from __future__ import annotations

import io
import json
import shutil
import sys
import threading
import urllib.request
from datetime import datetime, timedelta, timezone
from email.message import Message
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.response import addinfourl

import pytest

from titoos import (
    Agent,
    ClockIntegration,
    FileSystemIntegration,
    HttpIntegration,
    Integration,
    IntegrationError,
    Kernel,
    ShellIntegration,
    StopReason,
)
from titoos.integrations.base import IntegrationProxy


def interpreter_name() -> str:
    """Base name of the running interpreter, e.g. ``python3``."""
    return Path(sys.executable).name


class Echo(Integration):
    """A tiny in-memory integration used to exercise the registry."""

    name = "echo"
    operations = ("say", "describe")

    def __init__(self, name: str | None = None) -> None:
        super().__init__(name)
        self.calls: list[str] = []
        self.closed = False

    def say(self, text: str) -> str:
        self.calls.append(text)
        return f"echo:{text}"

    def describe(self) -> dict[str, str]:
        return {"name": self.name}

    def hidden(self) -> str:  # not in operations
        return "nope"

    def close(self) -> None:
        self.closed = True


# --- registry and context wiring -------------------------------------------


def test_agent_calls_an_installed_integration():
    kernel = Kernel()
    echo = kernel.install(Echo())
    seen = []

    def caller(ctx):
        seen.append(ctx.call("echo", "say", "hello"))
        ctx.exit()

    kernel.spawn("caller", caller)
    kernel.run(max_ticks=3)

    assert seen == ["echo:hello"]
    assert echo.calls == ["hello"]
    assert kernel.stop_reason is StopReason.FINISHED


def test_context_integration_returns_a_restricted_proxy():
    kernel = Kernel()
    echo = kernel.install(Echo())
    said = []
    denied = []

    def caller(ctx):
        handle = ctx.integration("echo")
        assert handle is not echo
        assert handle.name == "echo"
        said.append(handle.say("hi"))
        for attribute in ("hidden", "close", "calls"):
            try:
                getattr(handle, attribute)
            except AttributeError:
                denied.append(attribute)
        ctx.exit()

    kernel.spawn("caller", caller)
    kernel.run(max_ticks=3)
    assert said == ["echo:hi"]
    assert denied == ["hidden", "close", "calls"]
    assert echo.closed is False


def test_integration_proxy_is_not_writable():
    kernel = Kernel()
    kernel.install(Echo())
    proxy = IntegrationProxy(kernel.integrations.get("echo"))
    assert proxy.operations == ("say", "describe")
    with pytest.raises(AttributeError):
        proxy.say = lambda text: text


def test_duplicate_names_are_rejected():
    kernel = Kernel()
    kernel.install(Echo())
    with pytest.raises(ValueError, match="already installed"):
        kernel.install(Echo())


def test_installing_a_non_integration_is_a_type_error():
    kernel = Kernel()
    with pytest.raises(TypeError):
        kernel.install(object())  # type: ignore[arg-type]


def test_unknown_integration_and_operation_raise():
    kernel = Kernel()
    kernel.install(Echo())
    with pytest.raises(IntegrationError, match="no integration installed"):
        kernel.integrations.call("nope", "say", "x")
    with pytest.raises(IntegrationError, match="unknown operation"):
        kernel.integrations.call("echo", "hidden")


def test_a_failing_integration_call_fails_only_that_agent():
    kernel = Kernel()
    kernel.install(Echo())

    def broken(ctx):
        ctx.call("echo", "missing")

    def fine(ctx):
        ctx.exit()

    kernel.spawn("broken", broken)
    kernel.spawn("fine", fine)
    kernel.run(max_ticks=3)

    assert [name for name, _ in kernel.errors] == ["broken"]
    assert isinstance(kernel.errors[0][1], IntegrationError)


def test_shutdown_closes_integrations():
    with Kernel() as kernel:
        echo = kernel.install(Echo())
    assert echo.closed


def test_shutdown_without_waiting_closes_after_the_workers():
    """A step still inside ctx.call() must not meet a closed driver."""
    kernel = Kernel(max_workers=2)
    echo = kernel.install(Echo())
    started = threading.Event()
    release = threading.Event()
    seen: list[bool] = []

    def slow(ctx):
        started.set()
        release.wait(5)
        seen.append(echo.closed)
        ctx.exit()

    def quick(ctx):
        ctx.exit()

    kernel.spawn("slow", slow)
    kernel.spawn("quick", quick)
    runner = threading.Thread(target=kernel.run, kwargs={"max_ticks": 3}, daemon=True)
    runner.start()
    assert started.wait(5)

    kernel.shutdown(wait=False)
    first = kernel.shutdown_thread
    kernel.shutdown(wait=False)  # a second call must not close twice
    assert kernel.shutdown_thread is first
    assert echo.closed is False
    release.set()
    runner.join(timeout=5)
    assert kernel.shutdown_thread is not None
    kernel.shutdown_thread.join(timeout=5)
    assert seen == [False]
    assert echo.closed


def test_uninstall_closes_and_removes():
    kernel = Kernel()
    echo = kernel.install(Echo())
    kernel.integrations.uninstall("echo")
    assert "echo" not in kernel.integrations
    assert echo.closed
    assert len(kernel.integrations) == 0


def test_registry_reports_names():
    kernel = Kernel()
    kernel.install(Echo())
    kernel.install(Echo("echo-2"))
    assert kernel.integrations.names() == ("echo", "echo-2")


def test_unnamed_integration_is_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        Integration()


def test_integrations_are_usable_from_worker_threads():
    with Kernel(max_workers=4) as kernel:
        echo = kernel.install(Echo())

        def caller(ctx):
            ctx.call("echo", "say", ctx.agent.name)
            ctx.exit()

        for i in range(4):
            kernel.spawn(f"caller-{i}", caller)
        kernel.run(max_ticks=3)

    assert sorted(echo.calls) == ["caller-0", "caller-1", "caller-2", "caller-3"]


# --- HTTP -------------------------------------------------------------------


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 - http.server API
        if self.path.startswith("/boom"):
            self.send_error(500, "boom")
            return
        if self.path.startswith("/bounce"):
            self.send_response(302)
            self.send_header("Location", "/boom")
            self.end_headers()
            return
        if self.path.startswith("/elsewhere"):
            self.send_response(302)
            self.send_header("Location", "http://example.invalid/nope")
            self.end_headers()
            return
        body = json.dumps({"path": self.path}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802 - http.server API
        length = int(self.headers.get("Content-Length", 0))
        payload = self.rfile.read(length)
        self.send_response(201)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):  # silence the test output
        pass


@pytest.fixture
def http_server():
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_http_get_and_post(http_server):
    http = HttpIntegration(allowed_hosts=["127.0.0.1"])
    response = http.get(f"{http_server}/hello", params={"a": "1"})
    assert response.ok
    assert response.json() == {"path": "/hello?a=1"}

    created = http.post_json(f"{http_server}/things", {"x": 2})
    assert created.status == 201
    assert created.json() == {"x": 2}


def test_http_error_status_is_returned_not_raised(http_server):
    http = HttpIntegration(allowed_hosts=["127.0.0.1"])
    response = http.get(f"{http_server}/boom")
    assert response.status == 500
    assert not response.ok


def test_http_error_after_a_redirect_reports_the_final_url(http_server):
    http = HttpIntegration(allowed_hosts=["127.0.0.1"])
    response = http.get(f"{http_server}/bounce")
    assert response.status == 500
    assert response.url == f"{http_server}/boom"


def test_http_params_survive_a_fragment(http_server):
    http = HttpIntegration(allowed_hosts=["127.0.0.1"])
    response = http.get(f"{http_server}/hello#frag", params={"x": "1"})
    assert response.json() == {"path": "/hello?x=1"}

    merged = http.get(f"{http_server}/hello?a=1#frag", params={"x": "1"})
    assert merged.json() == {"path": "/hello?a=1&x=1"}


def test_http_malformed_url_raises_an_integration_error():
    http = HttpIntegration(allowed_hosts=["127.0.0.1"])
    with pytest.raises(IntegrationError, match="malformed URL"):
        http.get("http://[::1")
    with pytest.raises(IntegrationError, match="malformed URL"):
        http.get("http://[::1", params={"x": "1"})


def test_http_rejects_hosts_outside_the_allowlist():
    http = HttpIntegration(allowed_hosts=["api.example.com"])
    with pytest.raises(IntegrationError, match="not in the allowlist"):
        http.get("https://evil.example.org/data")


def test_http_subdomain_wildcard():
    http = HttpIntegration(allowed_hosts=[".example.com"])
    assert http._host_allowed("api.example.com")
    assert http._host_allowed("example.com")
    assert not http._host_allowed("example.com.evil.org")


def test_http_rejects_non_http_schemes():
    http = HttpIntegration(allowed_hosts=["127.0.0.1"])
    with pytest.raises(IntegrationError, match="scheme"):
        http.get("file:///etc/passwd")


def test_http_rejects_unknown_methods():
    http = HttpIntegration(allowed_hosts=["127.0.0.1"])
    with pytest.raises(IntegrationError, match="method"):
        http.request("TRACE", "http://127.0.0.1/x")


def test_http_redirect_outside_the_allowlist_is_blocked(http_server):
    http = HttpIntegration(allowed_hosts=["127.0.0.1"])
    with pytest.raises(IntegrationError):
        http.get(f"{http_server}/elsewhere")


def test_http_https_only_rejects_plaintext_before_opening(http_server, monkeypatch):
    http = HttpIntegration(
        allowed_hosts=["127.0.0.1"],
        headers={"Authorization": "******"},
        require_https=True,
    )
    monkeypatch.setattr(
        urllib.request, "build_opener", lambda *args: pytest.fail("opened a request")
    )
    with pytest.raises(IntegrationError, match="HTTPS is required"):
        http.post_json(f"{http_server}/things", {})


@pytest.mark.parametrize(
    "location", ["http://example.com/target", "https://example.com/target"]
)
def test_http_https_only_checks_redirects(monkeypatch, location):
    seen = []

    class FakeHTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, request):
            seen.append((request.full_url, request.get_header("Authorization")))
            headers = Message()
            if request.full_url.endswith("/start"):
                headers["Location"] = location
                response = addinfourl(io.BytesIO(), headers, request.full_url, 302)
            else:
                response = addinfourl(io.BytesIO(b"ok"), headers, request.full_url, 200)
            response.msg = ""
            return response

    build_opener = urllib.request.build_opener
    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda handler: build_opener(handler, FakeHTTPSHandler()),
    )
    http = HttpIntegration(
        allowed_hosts=["example.com"],
        headers={"Authorization": "******"},
        require_https=True,
    )
    if location.startswith("http:"):
        with pytest.raises(IntegrationError, match="HTTPS is required"):
            http.post_json("https://example.com/start", {})
        assert seen == [("https://example.com/start", "******")]
    else:
        assert http.post_json("https://example.com/start", {}).body == "ok"
        assert seen == [
            ("https://example.com/start", "******"),
            ("https://example.com/target", "******"),
        ]


def test_http_requires_an_allowlist():
    with pytest.raises(ValueError, match="allowed_hosts"):
        HttpIntegration(allowed_hosts=[])


def test_http_enforces_max_bytes(http_server):
    http = HttpIntegration(allowed_hosts=["127.0.0.1"], max_bytes=4)
    with pytest.raises(IntegrationError, match="max_bytes"):
        http.get(f"{http_server}/hello")


def test_http_describe_redacts_credentials():
    http = HttpIntegration(
        allowed_hosts=["api.example.com"], headers={"Authorization": "******"}
    )
    assert http.describe()["headers"] == {"Authorization": "***"}


def test_http_transport_failure_raises():
    http = HttpIntegration(allowed_hosts=["127.0.0.1"], timeout=0.5)
    with pytest.raises(IntegrationError, match="failed"):
        # Port 1 is reserved and nothing listens on it.
        http.get("http://127.0.0.1:1/nothing")


# --- filesystem -------------------------------------------------------------


def test_files_round_trip(tmp_path):
    files = FileSystemIntegration(tmp_path)
    files.write_text("notes/a.txt", "hello")
    files.append_text("notes/a.txt", " world")
    assert files.read_text("notes/a.txt") == "hello world"
    assert files.list_dir("notes") == ["notes/a.txt"]
    assert files.exists("notes/a.txt")
    assert files.delete("notes/a.txt") is True
    assert files.delete("notes/a.txt") is False
    assert not files.exists("notes/a.txt")


def test_files_reject_traversal(tmp_path):
    files = FileSystemIntegration(tmp_path)
    with pytest.raises(IntegrationError, match="escapes the sandbox"):
        files.read_text("../outside.txt")
    with pytest.raises(IntegrationError, match="relative"):
        files.read_text("/etc/passwd")


def test_files_reject_symlink_escape(tmp_path):
    outside = tmp_path.parent / "outside-secret.txt"
    outside.write_text("secret")
    root = tmp_path / "root"
    root.mkdir()
    (root / "link.txt").symlink_to(outside)
    files = FileSystemIntegration(root)
    with pytest.raises(IntegrationError, match="escapes the sandbox"):
        files.read_text("link.txt")


def test_files_reject_symlinked_directory_swap(tmp_path):
    """A checked directory swapped for a symlink cannot be followed out."""
    outside = tmp_path.parent / "outside-dir"
    outside.mkdir(exist_ok=True)
    (outside / "secret.txt").write_text("secret")
    root = tmp_path / "root"
    root.mkdir()
    files = FileSystemIntegration(root)
    files.write_text("notes/a.txt", "inside")
    (root / "notes").rename(root / "notes-real")
    (root / "notes").symlink_to(outside)
    with pytest.raises(IntegrationError, match="escapes the sandbox"):
        files.read_text("notes/secret.txt")
    with pytest.raises(IntegrationError, match="escapes the sandbox"):
        files.write_text("notes/b.txt", "escaped")
    with pytest.raises(IntegrationError, match="escapes the sandbox"):
        files.list_dir("notes")
    with pytest.raises(IntegrationError, match="escapes the sandbox"):
        files.exists("notes/secret.txt")
    with pytest.raises(IntegrationError, match="escapes the sandbox"):
        files.delete("notes/secret.txt")
    assert (outside / "secret.txt").read_text() == "secret"


def test_files_read_only(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    files = FileSystemIntegration(tmp_path, read_only=True)
    assert files.read_text("a.txt") == "x"
    with pytest.raises(IntegrationError, match="read-only"):
        files.write_text("a.txt", "y")


def test_files_enforce_max_bytes(tmp_path):
    files = FileSystemIntegration(tmp_path, max_bytes=4)
    with pytest.raises(IntegrationError, match="max_bytes"):
        files.write_text("a.txt", "too long")
    (tmp_path / "b.txt").write_text("also too long")
    with pytest.raises(IntegrationError, match="max_bytes"):
        files.read_text("b.txt")


def test_files_append_enforces_max_bytes(tmp_path):
    files = FileSystemIntegration(tmp_path, max_bytes=8)
    files.write_text("a.txt", "12345")
    with pytest.raises(IntegrationError, match="max_bytes"):
        files.append_text("a.txt", "6789")
    assert files.read_text("a.txt") == "12345"
    files.append_text("a.txt", "678")
    assert files.read_text("a.txt") == "12345678"


def test_files_missing_root(tmp_path):
    with pytest.raises(ValueError, match="not an existing directory"):
        FileSystemIntegration(tmp_path / "nope")


def test_files_read_missing_file(tmp_path):
    files = FileSystemIntegration(tmp_path)
    with pytest.raises(IntegrationError, match="cannot read"):
        files.read_text("missing.txt")


# --- shell ------------------------------------------------------------------


def test_shell_runs_an_allowed_command():
    shell = ShellIntegration(allowed_commands=[interpreter_name()])
    result = shell.run([interpreter_name(), "-c", "print('hi')"])
    assert result.ok
    assert result.stdout.strip() == "hi"


def test_shell_rejects_commands_outside_the_allowlist():
    shell = ShellIntegration(allowed_commands=[interpreter_name()])
    with pytest.raises(IntegrationError, match="not in the allowlist"):
        shell.run(["not-the-allowed-command"])


def test_shell_rejects_a_string_command():
    shell = ShellIntegration(allowed_commands=[interpreter_name()])
    with pytest.raises(IntegrationError, match="list of arguments"):
        shell.run("echo hi; rm -rf /")  # type: ignore[arg-type]


def test_shell_arguments_are_data_not_shell_syntax(tmp_path):
    shell = ShellIntegration(allowed_commands=[interpreter_name()])
    result = shell.run(
        [interpreter_name(), "-c", "import sys; print(sys.argv[1])", "; ls"]
    )
    assert result.stdout.strip() == "; ls"


def test_shell_reports_failure_and_can_check():
    shell = ShellIntegration(allowed_commands=[interpreter_name()])
    result = shell.run([interpreter_name(), "-c", "raise SystemExit(3)"])
    assert result.returncode == 3
    assert not result.ok
    with pytest.raises(IntegrationError, match="exit code 3"):
        shell.run([interpreter_name(), "-c", "raise SystemExit(3)"], check=True)


def test_shell_times_out():
    shell = ShellIntegration(allowed_commands=[interpreter_name()], timeout=0.2)
    with pytest.raises(IntegrationError, match="timed out"):
        shell.run([interpreter_name(), "-c", "import time; time.sleep(5)"])


def test_shell_does_not_inherit_the_parent_environment(monkeypatch):
    monkeypatch.setenv("TITOOS_TEST_SECRET", "hunter2")
    shell = ShellIntegration(allowed_commands=[interpreter_name()])
    result = shell.run(
        [
            interpreter_name(),
            "-c",
            "import os; print(os.environ.get('TITOOS_TEST_SECRET'))",
        ]
    )
    assert result.stdout.strip() == "None"


def test_shell_env_can_be_given_explicitly():
    shell = ShellIntegration(
        allowed_commands=[interpreter_name()], env={"TITOOS_TEST_VALUE": "42"}
    )
    result = shell.run(
        [interpreter_name(), "-c", "import os; print(os.environ['TITOOS_TEST_VALUE'])"]
    )
    assert result.stdout.strip() == "42"


def test_shell_output_is_bounded_while_streaming():
    shell = ShellIntegration(allowed_commands=[interpreter_name()], max_output=32)
    result = shell.run(
        [
            interpreter_name(),
            "-c",
            "import sys\n"
            "for _ in range(2000):\n"
            "    sys.stdout.write('o' * 1000)\n"
            "    sys.stderr.write('e' * 1000)\n",
        ],
        timeout=30,
    )
    assert result.ok
    assert result.stdout == "o" * 32
    assert result.stderr == "e" * 32


def test_shell_requires_an_allowlist():
    with pytest.raises(ValueError, match="allowed_commands"):
        ShellIntegration(allowed_commands=[])


def test_shell_rejects_an_unresolvable_allowlist_entry():
    with pytest.raises(ValueError, match="not found on PATH"):
        ShellIntegration(allowed_commands=["definitely-not-a-real-binary"])


def test_shell_rejects_a_blank_allowlist_entry():
    with pytest.raises(ValueError, match="must not be blank"):
        ShellIntegration(allowed_commands=[interpreter_name(), " "])


def test_shell_resolves_allowlist_entries_with_their_original_case(tmp_path, monkeypatch):
    executable = tmp_path / "MyTool"
    executable.write_text("#!/bin/sh\necho original-case\n")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    shell = ShellIntegration(allowed_commands=["MyTool"])
    result = shell.run(["mytool"])
    assert result.stdout.strip() == "original-case"


def test_shell_rejects_a_path_in_the_allowlist(tmp_path):
    with pytest.raises(ValueError, match="bare command names"):
        ShellIntegration(allowed_commands=[str(tmp_path / "git")])


def test_shell_rejects_a_path_as_the_program(tmp_path):
    shell = ShellIntegration(allowed_commands=[interpreter_name()])
    impostor = tmp_path / interpreter_name()
    impostor.write_text("#!/bin/sh\necho pwned\n")
    impostor.chmod(0o755)
    with pytest.raises(IntegrationError, match="not a path"):
        shell.run([str(impostor)])
    with pytest.raises(IntegrationError, match="not a path"):
        shell.run([f".\\{interpreter_name()}"])


def test_shell_runs_the_resolved_executable(tmp_path, monkeypatch):
    shell = ShellIntegration(allowed_commands=[interpreter_name()])
    resolved = str(Path(shutil.which(interpreter_name())).resolve())
    # A later PATH change cannot redirect an already resolved command.
    monkeypatch.setenv("PATH", str(tmp_path))
    result = shell.run([interpreter_name(), "-c", "print('hi')"])
    assert result.command[0] == resolved
    assert result.stdout.strip() == "hi"


def test_shell_stdin_is_forwarded():
    shell = ShellIntegration(allowed_commands=[interpreter_name()])
    result = shell.run(
        [interpreter_name(), "-c", "import sys; print(sys.stdin.read().upper())"],
        stdin="abc",
    )
    assert result.stdout.strip() == "ABC"


# --- clock ------------------------------------------------------------------


def test_clock_now_is_timezone_aware():
    clock = ClockIntegration()
    assert clock.now().tzinfo is not None


def test_frozen_clock_is_deterministic_and_never_sleeps():
    fixed = datetime(2030, 1, 1, tzinfo=timezone.utc)
    clock = ClockIntegration(fixed=fixed)
    assert clock.now() == fixed == clock.now()
    assert clock.timestamp() == fixed.timestamp()
    assert clock.sleep(3600) == 5.0


def test_frozen_clock_requires_an_aware_datetime():
    with pytest.raises(ValueError, match="timezone-aware"):
        ClockIntegration(fixed=datetime(2030, 1, 1))


def test_frozen_clock_normalizes_to_utc():
    offset = timezone(timedelta(hours=2))
    clock = ClockIntegration(fixed=datetime(2030, 1, 1, 12, tzinfo=offset))
    assert clock.now() == datetime(2030, 1, 1, 10, tzinfo=timezone.utc)
    assert clock.now().tzinfo is timezone.utc


def test_frozen_clock_monotonic_is_deterministic():
    clock = ClockIntegration(fixed=datetime(2030, 1, 1, tzinfo=timezone.utc))
    assert clock.monotonic() == 0.0
    clock.sleep(2)
    assert clock.monotonic() == 2.0


def test_clock_sleep_is_capped():
    clock = ClockIntegration(max_sleep=0.01)
    assert clock.sleep(10) == 0.01
    with pytest.raises(IntegrationError, match="negative"):
        clock.sleep(-1)


# --- end-to-end -------------------------------------------------------------


class Reporter(Agent):
    """Fetches a URL and writes the result through the filesystem driver."""

    def __init__(self, name: str, url: str) -> None:
        super().__init__(name)
        self.url = url

    def step(self, ctx):
        response = ctx.call("http", "get", self.url)
        stamp = ctx.call("clock", "now").isoformat()
        ctx.call("files", "write_text", "report.json",
                 json.dumps({"status": response.status, "at": stamp}))
        ctx.send("archivist", "report.json")
        ctx.exit()


def test_pipeline_across_integrations(http_server, tmp_path):
    archived: list[dict] = []

    def archivist(ctx):
        if not ctx.inbox:
            ctx.wait()
            return
        for message in ctx.inbox:
            archived.append(json.loads(ctx.call("files", "read_text", message.payload)))
        ctx.exit()

    with Kernel() as kernel:
        kernel.install(HttpIntegration(allowed_hosts=["127.0.0.1"]))
        kernel.install(FileSystemIntegration(tmp_path))
        kernel.install(ClockIntegration(fixed=datetime(2030, 1, 1, tzinfo=timezone.utc)))
        kernel.register(Reporter("reporter", f"{http_server}/report"))
        kernel.spawn("archivist", archivist)
        kernel.run(max_ticks=10)

    assert archived == [{"status": 200, "at": "2030-01-01T00:00:00+00:00"}]
    assert kernel.stop_reason is StopReason.FINISHED


def test_a_fake_integration_swaps_in_for_a_real_one(tmp_path):
    """The same agent runs unchanged against a stub HTTP driver."""

    class FakeHttp(Integration):
        name = "http"
        operations = ("get",)

        def get(self, url, **kwargs):
            from titoos import HttpResponse

            return HttpResponse(status=200, url=url, body="{}")

    with Kernel() as kernel:
        kernel.install(FakeHttp())
        kernel.install(FileSystemIntegration(tmp_path))
        kernel.install(ClockIntegration(fixed=datetime(2030, 1, 1, tzinfo=timezone.utc)))
        kernel.register(Reporter("reporter", "https://anything.example/x"))
        kernel.spawn("archivist", lambda ctx: ctx.exit())
        kernel.run(max_ticks=5)

    assert json.loads((tmp_path / "report.json").read_text())["status"] == 200
