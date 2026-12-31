import argparse
import base64
import contextlib
import fcntl
import gzip
import http.client
import json
import os
from pathlib import Path
import random
import re
import select
import shlex
import signal
import ssl
import shutil
import socket
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
import zlib


BINARY = Path(sys.argv.pop(1)).resolve()
SCENARIO = Path(sys.argv.pop(1)).resolve()
HOSTS = {"claude": "api.anthropic.com", "codex": "api.openai.com",
         "antigravity": "daily-cloudcode-pa.googleapis.com"}
MODELS = {"pi": "gpt-5.4", "claude": "claude-sonnet-4-6", "codex": "gpt-6-astra",
          "antigravity": "gemini-3-pro-high"}


def png_bytes(side):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rng = random.Random(42)
    rows = b"".join(b"\0" + rng.randbytes(side * 3) for _ in range(side))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def sse(*events):
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)


def python_args(code, **arguments):
    arguments.setdefault("description", "Run the session probe")
    return dict(code=code, **arguments)


def responses(code=None, *, text="done", tool="python", call_id="py1", usage=None, **arguments):
    if code is not None:
        arguments = python_args(code, **arguments)
    item = (dict(type="function_call", name=tool, call_id=call_id,
                 arguments=json.dumps(arguments)) if arguments else
            dict(type="message", role="assistant", content=[dict(type="output_text", text=text)]))
    return response_item(item, usage)


def response_item(item, usage=None):
    return sse(dict(type="response.output_item.done", item=item),
               dict(type="response.completed", response=dict(id="r", status="completed", output=[item], usage=usage)))


def gemini(part, **usage):
    candidate = dict(content=dict(role="model", parts=[part]), finishReason="STOP")
    return "data: " + json.dumps(dict(candidates=[candidate], usageMetadata=usage)) + "\n\n"


def message(text, *, bash=None, tool="Bash", input_tokens=10):
    block = dict(type="text", text="")
    delta = dict(type="text_delta", text=text)
    if bash:
        block = dict(type="tool_use", id=uuid.uuid4().hex, name=tool, input={})
        delta = dict(type="input_json_delta", partial_json=json.dumps(bash))
    return sse(
        dict(type="message_start", message=dict(id="msg", type="message", role="assistant",
             model=MODELS["claude"], content=[], usage=dict(input_tokens=input_tokens, output_tokens=0))),
        dict(type="content_block_start", index=0, content_block=block),
        dict(type="content_block_delta", index=0, delta=delta),
        dict(type="content_block_stop", index=0),
        dict(type="message_delta", delta=dict(stop_reason="tool_use" if bash else "end_turn"), usage=dict(output_tokens=2)),
        dict(type="message_stop"))


class Embedded(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.cert = Path(directory.name) / "loopback.pem"
        key = Path(directory.name) / "key.pem"
        subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-pkeyopt", "ec_param_enc:named_curve",
                        "-nodes", "-keyout", key, "-out", cls.cert, "-subj", "/CN=loopback",
                        "-addext", "basicConstraints=critical,CA:FALSE",
                        "-addext", "subjectAltName=" + ",".join("DNS:" + name for name in HOSTS.values())],
                       check=True, capture_output=True)
        cls.tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        cls.tls.load_cert_chain(cls.cert, key)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name)
        self.listener = socket.socket()
        self.addCleanup(self.listener.close)
        self.listener.settimeout(10)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen()
        self.url = f"http://127.0.0.1:{self.listener.getsockname()[1]}/v1"
        self.env = dict(HOME=directory.name, PATH=os.environ["PATH"], TMPDIR=directory.name,
                        NANOCODE_NO_TEMPO_TOOLS="1", UV_OFFLINE="1",
                        UV_CACHE_DIR=os.environ.get("UV_CACHE_DIR", str(Path.home() / ".cache/uv")),
                        UV_PYTHON_INSTALL_DIR=os.environ.get("UV_PYTHON_INSTALL_DIR", str(Path.home() / ".local/share/uv/python")))

    @contextlib.contextmanager
    def proxy_env(self, hand):
        with contextlib.ExitStack() as self.tunnels:
            url = self.url.removesuffix("/v1")
            if self.harness in HOSTS:
                self.proxy = self.tunnels.enter_context(socket.create_server(("127.0.0.1", 0)))
                self.proxy.settimeout(10)
                url = f"http://127.0.0.1:{self.proxy.getsockname()[1]}"
            env = self.env | dict(HTTPS_PROXY=url, SSL_CERT_FILE=str(self.cert))
            if hand is not None:
                env["SHELL"] = "/bin/sh"
            yield env

    @contextlib.contextmanager
    def session(self, harness="pi", *, model=None, prompt="first", turns=1, request_id=None,
                resume=None, retire=True, tier=None, thinking=None, auth_mode=None, cache_ttl=None,
                pass_env=(), hand=None, home=None, cwd=None, mcp=None, fork=False, compact=False,
                compaction_trigger=None, context_window=None, instructions=None, interrupt="cancel",
                followups=None, retry=False, settle_after=None, **settings):
        home = home or self.home
        home.mkdir(exist_ok=True)
        self.harness = harness
        self.events = []
        self.next_turn = False
        self.request_id = request_id or uuid.uuid4().hex
        prompts = [(self.request_id, prompt)] if turns else []
        if followups is None:
            followups = [f"follow up {i}" for i in range(1, turns)]
        prompts.extend((self.request_id if retry else uuid.uuid4().hex, text) for text in followups)
        self.turns_left = len(followups)
        if harness == "antigravity" and auth_mode in (None, "plan"):
            path = home / "antigravity-subscription.json"
            path.touch(mode=0o600)
            path.write_text(json.dumps(dict(access_token="fixture-cached", refresh_token="fixture-refresh",
                                            expires_at=int(time.time()) + 3600, project="project-one")))
        config = dict(home=str(home), harness=harness, model=model or MODELS[harness], endpoint=self.url,
                      worker=shutil.which(os.environ.get("NANOCODE_PYREPL_BIN", "pyrepl")), settings=settings, resume=resume, tier=tier,
                      thinking=thinking, auth_mode=auth_mode, cache_ttl=cache_ttl, prompts=prompts, retire=retire, pass_env=pass_env,
                      hand=hand, mcp=mcp, fork=fork, compact=compact, compaction_trigger=compaction_trigger,
                      context_window=context_window, instructions=instructions, interrupt=interrupt,
                      settle_after=settle_after)
        case = self.home / "case.json"
        case.write_text(json.dumps(config))
        with self.proxy_env(hand) as env, tempfile.TemporaryFile() as stderr, subprocess.Popen(
                [SCENARIO, case], cwd=cwd or self.home, env=env, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=stderr, bufsize=0) as proc:
            self.proc = proc
            self.expected_exit = 0
            self.pending = b""
            self.idle = []
            self.stderr = stderr
            try:
                session_id = self.line().decode()
                self.assertTrue(session_id)
                if prompts:
                    self.assertEqual(self.line(), b"started")
                yield session_id
                if proc.poll() is None:
                    self.finish()
                self.assertEqual(proc.returncode, self.expected_exit, self.diagnostics())
                self.assertEqual(self.pending + proc.stdout.read(), b"", "unexamined turn events")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=10)

    def finish(self):
        self.proc.stdin.write(b"x")
        self.assertEqual(self.proc.wait(timeout=10), self.expected_exit, self.diagnostics())

    def diagnostics(self):
        self.stderr.seek(0)
        return self.stderr.read()

    def line(self):
        while b"\n" not in self.pending:
            if not select.select([self.proc.stdout], [], [], 15)[0]:
                self.fail(f"embedded session timed out: {self.diagnostics()}")
            data = os.read(self.proc.stdout.fileno(), 65536)
            if not data:
                self.fail(f"embedded session stopped: {self.diagnostics()}")
            self.pending += data
        line, self.pending = self.pending.split(b"\n", 1)
        return line

    def trace(self):
        timed, error = json.loads(self.line())
        self.next_turn = True
        self.events = [event for _, event in timed]
        self.assertGreater(timed[-1][0], timed[0][0])
        self.assertEqual([e["seq"] for e in self.events], sorted({e["seq"] for e in self.events}))
        self.assertEqual(len({e["request_id"] for e in self.events}), 1)
        return error

    def commit_failure(self):
        self.assertIn("commit", self.trace())

    def terminal(self, kind="run.completed"):
        error = self.trace()
        self.assertEqual(error is None, kind == "run.completed", error)
        self.assertEqual([e["type"] for e in self.events if e["type"] in ("run.completed", "run.failed")], [kind])
        self.assertEqual(self.events[-1]["type"], kind)
        return self.events[-1]["payload"]

    def fork_result(self):
        self.proc.stdin.write(b"x")
        return json.loads(self.line())

    def interrupt(self):
        self.proc.stdin.write(b"x")
        self.assertEqual(self.line(), b"interrupted")

    def crash(self):
        self.expected_exit = -signal.SIGKILL
        self.proc.kill()
        self.assertEqual(self.proc.wait(timeout=10), self.expected_exit)

    def request(self, *, turn=True):
        if turn and self.next_turn and self.turns_left:
            self.proc.stdin.write(b"x")
            self.assertEqual(self.line(), b"started")
            self.next_turn = False
            self.turns_left -= 1
        listener = self.proxy if self.harness in HOSTS else self.listener
        while True:
            watched = [listener, *self.idle]
            if self.harness != "exec":
                watched.append(self.proc.stdout)
            sockets, _, _ = select.select(watched, [], [], 10)
            if not sockets:
                self.fail(f"missing {self.harness} model request")
            conn = sockets[0]
            if self.harness != "exec" and conn is self.proc.stdout:
                self.fail(f"expected model request, received {self.line()[-500:]}")
            if conn is listener:
                conn, _ = listener.accept()
                conn.settimeout(10)
                if self.harness in HOSTS:
                    self.tunnels.enter_context(conn)
                    with conn.makefile("rb") as reader:
                        self.assertEqual(reader.readline().split()[:2],
                                         [b"CONNECT", f"{HOSTS[self.harness]}:443".encode()])
                        http.client.parse_headers(reader)
                    conn.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                    conn = self.tls.wrap_socket(conn, server_side=True)
                    self.tunnels.enter_context(conn)
                    self.idle.append(conn)
                    continue
                self.addCleanup(conn.close)
            else:
                self.idle.remove(conn)
            with conn.makefile("rb") as reader:
                request = reader.readline()
                if not request:
                    continue
                self.path = request.decode().split()[1]
                self.headers = http.client.parse_headers(reader)
                if self.headers.get("Upgrade") == "websocket":
                    self.reply(conn, "{}", 426)
                    continue
                if self.path.endswith("/models"):
                    self.reply(conn, '{"data":[]}')
                    continue
                data = reader.read(int(self.headers["Content-Length"]))
                if self.headers.get("Content-Encoding") == "gzip":
                    data = gzip.decompress(data)
                self.body = json.loads(data)
                if self.harness == "antigravity":
                    self.requested_model = self.body["model"]
                    self.body = self.body["request"]
                return conn

    def reply(self, conn, text, status=200, headers=""):
        if self.harness == "antigravity" and text.startswith("data: "):
            text = "data: " + json.dumps({"response": json.loads(text[6:])}) + "\n\n"
        body = text.encode()
        mime = "text/event-stream" if status == 200 else "application/json"
        with conn:
            conn.sendall((f"HTTP/1.1 {status} Response\r\nContent-Type: {mime}\r\n"
                          f"{headers}Connection: close\r\nContent-Length: {len(body)}\r\n\r\n").encode() + body)

    def assert_python_output(self, expected="910939"):
        outputs = [item for item in self.body["input"] if item.get("type") == "function_call_output"]
        self.assertEqual(len(outputs), 1, outputs)
        self.assertEqual(outputs[0]["call_id"], "py1")
        self.assertIn(expected, str(outputs[0]["output"]))
        self.assertNotIn("outcome unknown", str(outputs[0]["output"]))

    def test_tool_execution_deadline(self):
        cases = [
            ("pi", "bash", responses(tool="bash", command="sleep 2")),
            ("claude", "Bash", message("", bash=dict(command="/bin/sleep 2", timeout=10_000))),
            ("pi", "python", responses("import time; time.sleep(2)", timeout=10)),
        ]
        for harness, tool, call in cases:
            with self.subTest(tool=tool), self.session(harness, tool_timeout_max_ms=300):
                conn = self.request()
                start = time.monotonic()
                self.reply(conn, call)
                followup = self.request()
                elapsed = time.monotonic() - start
                self.reply(followup, message("done") if harness == "claude" else responses())
                self.terminal()
                if harness == "claude":
                    result = self.body["messages"][-1]["content"][0]
                    self.assertTrue(result["is_error"], result)
                    output = result["content"]
                else:
                    output = next(i["output"] for i in self.body["input"] if i.get("type") == "function_call_output")
                self.assertIn("timed out", str(output).lower())
                self.assertGreaterEqual(elapsed, 0.25)
                self.assertLess(elapsed, 1.5)

    def test_codex_deadline_kills_yielded_process_before_next_poll(self):
        fifo = self.home / "running"
        os.mkfifo(fifo)
        reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
        self.addCleanup(os.close, reader)
        with self.session("codex", tool_timeout_max_ms=600):
            self.reply(self.request(), responses(tool="exec_command", cmd="exec /bin/sleep 3 > running",
                                                 shell="/bin/sh", login=False, yield_time_ms=0))
            poll = self.request()
            output = next(i["output"] for i in self.body["input"] if i.get("type") == "function_call_output")
            session = re.search(r"session ID (\d+)", output)
            self.assertIsNotNone(session, output)
            self.assertTrue(select.select([reader], [], [], 1.5)[0], "process still holds the pipe")
            self.assertEqual(os.read(reader, 1), b"")
            self.reply(poll, responses(tool="write_stdin", call_id="poll", session_id=int(session[1]), chars=""))
            self.reply(self.request(), responses())
            result = next(i["output"] for i in self.body["input"]
                          if i.get("type") == "function_call_output" and i["call_id"] == "poll")
            self.assertIn("timed out", result)
            self.terminal()

    def measure_codex_python_rt(self):
        with self.session("codex"):
            start = time.monotonic()
            self.tool_round(
                "codex",
                "exec_command",
                dict(cmd="exec python3 -c 'import os, socket; print(os.getpid())'", shell="/bin/sh", login=False),
            )
            return time.monotonic() - start

    def orphaned_group(self, *, io_timeout, reap_ms, yield_first=False):
        probe = socket.socket()
        self.addCleanup(probe.close)
        probe.bind(("127.0.0.1", 0))
        probe.listen()
        probe.settimeout(io_timeout)
        command = ("exec python3 -c 'import os, socket\n"
                   f's = socket.create_connection(("127.0.0.1", {probe.getsockname()[1]}))\n'
                   's.sendall(str(os.getpgrp()).encode() + b"\\n")\n'
                   "s.recv(1)\n"
                   "if os.fork(): os._exit(0)\n"
                   's.sendall(b"ready")\n'
                   "if s.recv(1): s.sendall(b\"alive\")'")
        request = self.request()
        start = time.monotonic()
        self.reply(request, responses(tool="exec_command", cmd=command, shell="/bin/sh",
                                      login=False, yield_time_ms=0))
        child, _ = probe.accept()
        self.addCleanup(child.close)
        child.settimeout(io_timeout)
        with child.makefile("rb") as stream:
            line = stream.readline()
            self.assertTrue(line.endswith(b"\n"), line)
            leader = int(line)
            if hasattr(os, "pidfd_open"):
                fd = os.pidfd_open(leader)
                self.addCleanup(os.close, fd)
                reaped = select.poll()
                reaped.register(fd, select.POLLIN)
            if yield_first:
                followup = self.request()
                self.assertRegex(self.body["input"][-1]["output"], r"session ID \d+")
            child.sendall(b"x")
            self.assertEqual(stream.read(5), b"ready")
        if not yield_first:
            followup = self.request()
        if hasattr(os, "pidfd_open"):
            self.assertTrue(reaped.poll(reap_ms), "leader still running")
        os.kill(leader, 0)
        return child, followup, start

    def test_closed_fds_group_lifetime(self):
        rt = self.measure_codex_python_rt()
        cap_s = max(0.8, round(4 * rt, 2))
        cap_ms = round(cap_s * 1000)
        margin = max(0.7, round(2 * rt, 2))
        io_timeout = cap_s + 2.0
        for harness in ("claude", "codex"):
            for stop in ("close", "timeout"):
                with self.subTest(harness=harness, stop=stop), self.session(harness, tool_timeout_max_ms=cap_ms):
                    request = self.request()
                    listener = socket.socket()
                    self.addCleanup(listener.close)
                    listener.bind(("127.0.0.1", 0))
                    listener.listen()
                    listener.settimeout(io_timeout)
                    child = ("import socket; s=socket.create_connection("
                             f"{listener.getsockname()!r}); s.sendall(b'r'); s.recv(1)")
                    command = ("exec python3 -c 'import subprocess,sys; "
                               "subprocess.Popen([sys.executable, \"-c\", sys.argv[1]], "
                               "close_fds=True, stdin=-3, stdout=-3, stderr=-3)' " + shlex.quote(child))
                    start = time.monotonic()
                    self.reply(request, message("", bash=dict(command=command)) if harness == "claude"
                               else responses(tool="exec_command", cmd=command, shell="/bin/sh", login=False))
                    probe, _ = listener.accept()
                    self.addCleanup(probe.close)
                    probe.settimeout(io_timeout)
                    http = self.request()
                    self.assertEqual(probe.recv(1), b"r")
                    self.assertFalse(select.select([probe], [], [], 0)[0])
                    self.reply(http, message("done") if harness == "claude" else responses())
                    self.terminal()
                    if stop == "close":
                        self.finish()
                    self.assertEqual(probe.recv(1), b"")
                    elapsed = time.monotonic() - start
                    if stop == "timeout":
                        self.assertGreaterEqual(elapsed, cap_s - 0.05)
                        self.assertLess(elapsed, cap_s + margin)
                    else:
                        self.assertLess(elapsed, cap_s)

    def uncapped_group(self, harness):
        listener = socket.socket()
        self.addCleanup(listener.close)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(3)
        child = ("import os, socket; s=socket.create_connection("
                 f"{listener.getsockname()!r}); s.sendall(os.getpgrp().to_bytes(4, 'big')); s.recv(1)")
        launch = ("import subprocess, sys; subprocess.Popen([sys.executable, '-c', sys.argv[1]], "
                  "stdin=-3, stdout=-3, stderr=-3, close_fds=True)")
        cmd = "exec python3 -c " + shlex.quote(launch) + " " + shlex.quote(child)
        if harness == "claude":
            self.tool_round(harness, "Bash", dict(command=cmd))
        else:
            self.tool_round(harness, "exec_command", dict(cmd=cmd, shell="/bin/sh", login=False))
        child, _ = listener.accept()
        self.addCleanup(child.close)
        child.settimeout(2)
        with child.makefile("rb") as stream:
            leader = int.from_bytes(stream.read(4), "big")
        self.assertGreater(leader, 1)
        os.kill(leader, 0)
        return leader, child

    def release_groups(self, groups):
        for _, child in groups:
            child.sendall(b"x")
            self.assertEqual(child.recv(1), b"")
        deadline = time.monotonic() + 2
        for leader, _ in groups:
            while time.monotonic() < deadline:
                try:
                    os.kill(leader, 0)
                except ProcessLookupError:
                    break
                select.select([self.proc.stdout], [], [], 0.01)
            else:
                self.fail(f"uncapped shell leader {leader} still present after descendant exited")
        self.assertIsNone(self.proc.poll())

    def test_uncapped_group_reaps_after_last_member(self):
        for harness in ("claude", "codex"):
            with self.subTest(harness=harness), self.session(harness):
                self.release_groups([self.uncapped_group(harness)])

    def test_uncapped_groups_reap_with_unrelated_zombie(self):
        for harness in ("claude", "codex"):
            with self.subTest(harness=harness), subprocess.Popen(["true"]) as zombie, self.session(harness, turns=2):
                groups = [self.uncapped_group(harness) for _ in range(2)]
                pids = [zombie.pid, *(leader for leader, _ in groups)]
                states = subprocess.check_output(["ps", "-p", ",".join(map(str, pids)), "-o", "state="])
                self.assertEqual([state[:1] for state in states.split()], [b"Z"] * 3, pids)
                self.release_groups(groups)
                os.kill(zombie.pid, 0)

    def test_codex_deadline_outlives_group_leader(self):
        rt = self.measure_codex_python_rt()
        cap_s = max(0.7, round(3 * rt, 2))
        cap_ms = round(cap_s * 1000)
        margin = max(0.5, round(2 * rt, 2))
        with self.session("codex", tool_timeout_max_ms=cap_ms):
            child, followup, start = self.orphaned_group(
                io_timeout=max(2.0, cap_s + margin),
                reap_ms=round(max(500, rt * 3000)),
            )
            self.assertEqual(child.recv(1), b"")
            elapsed = time.monotonic() - start
            self.assertGreaterEqual(elapsed, cap_s - 0.05)
            self.assertLess(elapsed, cap_s + margin)
            self.reply(followup, responses())
            self.terminal()

    def test_codex_shutdown_stops_yielded_group_after_leader_exit(self):
        rt = self.measure_codex_python_rt()
        cap_s = max(0.7, round(4 * rt, 2))
        cap_ms = round(cap_s * 1000)
        io_timeout = cap_s + 2.0
        reap_ms = round(max(500, rt * 3000))
        teardown_wait = min(cap_s / 2, max(0.1, round(rt, 2)))
        with self.session("codex", tool_timeout_max_ms=cap_ms):
            child, followup, start = self.orphaned_group(
                yield_first=True,
                io_timeout=io_timeout,
                reap_ms=reap_ms,
            )
            self.reply(followup, responses())
            self.terminal()
        self.assertTrue(select.select([child], [], [], teardown_wait)[0], "child survived Session.close")
        self.assertEqual(child.recv(1), b"")
        self.assertLess(time.monotonic() - start, cap_s)

    def test_pi_bash_caller_deadline(self):
        with self.session(tool_timeout_max_ms=850):
            request = self.request()
            start = time.monotonic()
            self.reply(request, responses(tool="bash", command="sleep 0.6 && printf finished", timeout=0.15))
            followup = self.request()
            elapsed = time.monotonic() - start
            self.reply(followup, responses())
            self.terminal()
            self.assertIn("timed out", self.body["input"][-1]["output"])
            self.assertGreaterEqual(elapsed, 0.14)
            self.assertLess(elapsed, 0.5)

    def done_reply(self, harness):
        if harness == "claude":
            return message("done")
        if harness == "antigravity":
            return gemini(dict(text="done"))
        return responses()

    def tool_round(self, harness, tool, arguments):
        if harness == "claude":
            call = message("", bash=arguments, tool=tool)
        elif harness == "antigravity":
            call = gemini(dict(functionCall=dict(name=tool, args=arguments)))
        else:
            call = responses(tool=tool, **arguments)
        self.reply(self.request(), call)
        self.reply(self.request(), self.done_reply(harness))
        self.terminal()
        if harness == "claude":
            return str(self.body["messages"][-1]["content"][0]["content"])
        if harness == "antigravity":
            return str(self.body["contents"][-1]["parts"][0]["functionResponse"]["response"])
        return str(self.body["input"][-1]["output"])

    def assert_codex_tool_exposure(self):
        groups = self.body["input"][0]["tools"]
        direct = {t["name"]: t for group in groups for t in group["tools"]}
        names = {group["name"] for group in groups} | direct.keys()
        reserved = {"image_gen", "image_gen.imagegen", "image_gen__imagegen", "web", "web.run", "web__run"}
        self.assertFalse(names & reserved, names)
        for name in ("python", "exec_command", "write_stdin", "update_plan", "apply_patch", "view_image"):
            self.assertIn(name, direct)
        for adapter in ("image_gen__imagegen", "web__run"):
            self.assertIn(f"tools.{adapter}(", direct["python"]["description"])

    def test_codex_reserved_tools_stay_in_code_mode(self):
        for model in ("gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.2-astra"):
            with self.subTest(model=model), self.session("codex", model=model):
                self.reply(self.request(), responses())
                self.terminal()
                self.assertEqual(self.body["model"], model)
                self.assert_codex_tool_exposure()

    def multiline_python(self):
        args = dict(code="value = 6\nprint(value * 7)", description="Compute a product")
        item = dict(type="function_call", name="python", call_id="py1",
                    arguments=json.dumps(args, separators=("\n,\r\n", ":")))
        self.reply(self.request(), response_item(item))
        self.reply(self.request(), responses())
        return args

    def test_codex_multiline_tool_arguments_stay_on_one_embedded_event(self):
        with self.session("codex"):
            args = self.multiline_python()
            self.terminal()
            self.assertIn("42", self.tool_result("python", args))

    def test_codex_multiline_tool_arguments_stay_on_one_exec_line(self):
        self.next_turn = False
        self.harness = "exec"
        self.idle = []
        with subprocess.Popen([BINARY, "exec", "--json", "--model", MODELS["codex"], "Compute"],
                              env=self.env | dict(NANOCODE_OPENAI_BASE_URL=self.url, NANOCODE_OPENAI_API_KEY="fixture"), cwd=self.home,
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            try:
                args = self.multiline_python()
                stdout, stderr = proc.communicate(timeout=15)
            finally:
                if proc.poll() is None:
                    proc.kill()
            self.assertEqual(proc.returncode, 0, stderr)
            self.events = [json.loads(line) for line in stdout.splitlines()]
            self.assertIn("42", self.tool_result("python", args))
            self.assertEqual(self.events[-1]["type"], "run.completed")

    def test_codex_image_generation_from_python(self):
        with self.session("codex"):
            self.reply(self.request(), responses("print(tools.image_gen__imagegen(prompt='test'))"))
            conn = self.request()
            self.assertEqual(self.path, "/v1/images/generations")
            self.assertEqual(self.body["prompt"], "test")
            self.reply(conn, json.dumps(dict(data=[dict(file_id="file-example")])))
            self.reply(self.request(), responses())
            self.terminal()
            self.assertIn(dict(type="input_image", file_id="file-example"), self.body["input"][-1]["output"])

    def spilled(self, output):
        path = re.search(r"Full output: ([^\s\]'\"\\]+)", output)
        self.assertIsNotNone(path, output[-300:])
        file = Path(path[1])
        self.assertEqual(file.stat().st_mode & 0o777, 0o600)
        return file.read_text()

    def test_file_read_caps(self):
        path = self.home / "long.txt"
        for harness, tool, args, prefix, cap, count, notice in [
                ("pi", "read", dict(path=str(path), offset=2, limit=1), "", 200000, 0, "exceeds 50.0KB limit"),
                ("claude", "Read", dict(file_path=str(path), offset=2, limit=1), "2\t", 30000, 14999, "offset=3"),
                ("antigravity", "read_file", dict(Path=str(path), StartLine=2, EndLine=2), "2: ", 200000, 23038,
                 "ByteOffset=46079")]:
            with self.subTest(tool=tool), self.session(harness, tool_output_max_chars=cap):
                data = "é" * (40000 if harness == "claude" else 400000) + "END"
                path.write_text("omit\n" + data + "\nomit")
                output = self.tool_round(harness, tool, args)
                self.assertEqual(output.count("é"), count, output[-300:])
                self.assertIn(notice, output)
                self.assertEqual(self.spilled(output).rstrip("\n"), prefix + data)

    def event_payload(self, kind, tool=None):
        payload, = [e["payload"] for e in self.events if e.get("type") == kind
                    and (tool is None or e["payload"]["tool"] == tool)]
        return payload

    def nested_status(self, tool, status="completed"):
        call = self.event_payload("tool.call", tool)
        self.assertTrue(call["call_id"])
        result = self.event_payload("tool.result", tool)
        self.assertEqual(result["call_id"], call["call_id"])
        self.assertEqual(result["status"], status)
        self.assertGreaterEqual(result["duration_ns"], 0)
        if status == "completed":
            self.assertIn(result["result"], ("", None, dict(text="")))
        self.assertIsNone(result.get("structured_result"))
        return result

    def tool_result(self, tool, args, status="completed"):
        call = self.event_payload("tool.call", tool)
        self.assertEqual(call["arguments"], args)
        self.assertTrue(call["call_id"])
        result = self.event_payload("tool.result", tool)
        self.assertEqual(result["call_id"], call["call_id"])
        self.assertEqual(result["status"], status)
        self.assertGreaterEqual(result["duration_ns"], 0)
        body = result["result"]
        return body["text"] if isinstance(body, dict) else body

    def test_full_tool_events(self):
        command = "python3 -c " + shlex.quote("print('a' * 120000 + 'END')") + " #" + "b" * 40000
        for harness, tool, args in [
                ("pi", "bash", dict(command=command)),
                ("claude", "Bash", dict(command=command)),
                ("codex", "exec_command", dict(cmd=command, login=False, shell="/bin/sh")),
                ("antigravity", "run_command", dict(CommandLine=command,
                                                     WaitMsBeforeAsync=5000))]:
            with self.subTest(harness=harness), self.session(harness, tool_output_max_chars=150000):
                script = python_args(f"print(tools.{tool}(**{args!r}))")
                self.tool_round(harness, "python", script)
                self.assertIn("a" * 120000 + "END", self.tool_result("python", script))
                self.assertEqual(json.dumps(self.event_payload("tool.result", "python")).count("a" * 120000), 1)
                self.nested_status(tool)

    def test_python_image_display(self):
        png = png_bytes(256)
        path = self.home / "image.png"
        path.write_bytes(png)
        with self.session("claude", tool_output_max_chars=200000, python_only=True, turns=6):
            self.tool_round("claude", "python", python_args(f"tools.Read(file_path={str(path)!r})"))
            python, = self.body["tools"]
            for name in ("Bash", "Edit", "Read", "Write"):
                self.assertIn(f"tools.{name}(", python["description"])
            blocks = self.body["messages"][-1]["content"][0]["content"]
            image, = [b["source"] for b in blocks if b["type"] == "image"]
            self.assertEqual(image["media_type"], "image/png")
            self.assertEqual(base64.b64decode(image["data"]), png)
            text = "".join(b["text"] for b in blocks if b["type"] == "text")
            self.assertLess(len(text), 1000)
            self.assertIn("image/png", text)
            self.assertNotIn("base64,", text)
            self.assertNotIn(image["data"][:16], text)
            self.assertNotIn("Full output:", text)
            for code in ("_", "r = _; url = r['content'][0]['image_url']; url",
                         "print({'nested': [r, url]})"):
                text = self.tool_round("claude", "python", python_args(code))
                self.assertLess(len(text), 1000)
                self.assertIn("image/png", text)
                self.assertNotIn("base64,", text)
                self.assertNotIn("Full output:", text)
            text = self.tool_round("claude", "python", python_args("print(url)"))
            self.assertLess(len(text), 1000)
            self.assertNotIn(image["data"][:16], text)
            self.assertEqual(self.spilled(text), "data:image/png;base64," + image["data"] + "\n")
            code = ("import json, base64, pathlib\n"
                    "raw = json.loads(json.dumps(r))['content'][0]['image_url']\n"
                    f"print(base64.b64decode(raw.split(',')[1]) == pathlib.Path({str(path)!r}).read_bytes())\n"
                    "print(json.dumps({'nested': [r]}))")
            text = self.tool_round("claude", "python", python_args(code))
            self.assertIn("True", text)
            self.assertIn("nested", text)
            self.assertLess(len(text), 1000)
            self.assertNotIn("base64,", text)
            self.assertNotIn(image["data"][:16], text)

    def test_python_image_attachments(self):
        png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNo4poGAAI0ASMIn8PeAAAAAElFTkSuQmCC"
        path = self.home / "image.png"
        path.write_bytes(base64.b64decode(png))
        for harness, tool, arg in [("pi", "read", "path"), ("codex", "view_image", "path"),
                                   ("antigravity", "read_file", "Path")]:
            with self.subTest(harness=harness), self.session(harness):
                code = f"print({{'read': tools.{tool}({arg}={str(path)!r})}})"
                self.tool_round(harness, "python", python_args(code))
                if harness == "antigravity":
                    response = self.body["contents"][-1]["parts"][0]["functionResponse"]
                    self.assertEqual([part["inlineData"]["data"] for part in response["parts"]], [png])
                    text = response["response"]["output"]
                else:
                    blocks = self.body["input"][-1]["output"]
                    self.assertEqual([b["image_url"] for b in blocks if b["type"] == "input_image"],
                                     ["data:image/png;base64," + png])
                    text = "".join(b["text"] for b in blocks if b["type"] == "input_text")
                self.assertIn("image/png", text)
                self.assertNotIn(png, text)

    def test_claude_image_literals(self):
        small = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNo4poGAAI0ASMIn8PeAAAAAElFTkSuQmCC"
        png = base64.b64encode(png_bytes(16)).decode()
        source = ['URL = "data:image/png;base64,iVBORw0KGgo"', f'PNG = "{small}"', f'PREFIX = "{png[:1000]}"']
        path = self.home / "fixture.py"
        path.write_text("\n".join(source))
        with self.session("claude"):
            text = self.tool_round("claude", "Read", dict(file_path=str(path)))
            self.assertEqual(text.splitlines(), [f"{i}\t{line}" for i, line in enumerate(source, 1)])

    def test_claude_notebook_image(self):
        png = base64.b64encode(png_bytes(16)).decode()
        data = {"image/png": png, "text/plain": "preview data:image/png;base64," + png}
        cell = dict(cell_type="code", source="display(img)", outputs=[dict(output_type="display_data", data=data)])
        path = self.home / "image.ipynb"
        path.write_text(json.dumps(dict(nbformat=4, cells=[cell])))
        with self.session("claude"):
            self.tool_round("claude", "Read", dict(file_path=str(path)))
            blocks = self.body["messages"][-1]["content"][0]["content"]
            self.assertEqual([b["source"]["data"] for b in blocks if b["type"] == "image"], [png])
            text = "".join(b["text"] for b in blocks if b["type"] == "text")
            self.assertIn("preview [image/png", text)
            self.assertNotIn(png, text)

    def test_image_data_in_tool_text(self):
        png = base64.b64encode(png_bytes(16)).decode()
        wrapped = "\n".join(png[i:i + 76] for i in range(0, len(png), 76))
        payload = (f"before data:image/png;base64,{png} mid {png} after data:text/plain;base64,YWJj "
                   f"{wrapped} end")
        command = "printf %s " + shlex.quote(payload)
        for harness, tool, args in [
                ("claude", "Bash", dict(command=command)),
                ("pi", "bash", dict(command=command)),
                ("codex", "exec_command", dict(cmd=command, login=False, shell="/bin/sh")),
                ("antigravity", "run_command", dict(CommandLine=command,
                                                     WaitMsBeforeAsync=5000))]:
            for nested in (False, True):
                with self.subTest(harness=harness, nested=nested), self.session(harness, tool_output_max_chars=30000):
                    if nested:
                        code = f"print({{'nested': tools.{tool}(**{args!r})}})"
                        model = self.tool_round(harness, "python", python_args(code))
                        self.assertIn("nested", model)
                    else:
                        model = self.tool_round(harness, tool, args)
                    self.assertIn("before", model)
                    self.assertIn("mid", model)
                    self.assertIn("after data:text/plain;base64,YWJj", model)
                    self.assertNotIn(png[:16], model)
                    self.assertNotIn(png[-12:], model)
                    self.assertIn("end", model)
                    self.assertNotIn("image/png;base64,", model)
                    self.assertNotIn(png, str(self.event_payload("tool.result", tool)["result"]))

        with self.session("claude", python_only=True, turns=3):
            value = {"stdout": f"header\n{png}\r{png}\t{png}"}
            command = "printf 'header\\n%s' " + shlex.quote(png)
            for code in (repr(value), f"import json; print(json.dumps({value!r}))",
                         f"tools.Bash(command={command!r})"):
                with self.subTest(expression=code[:20]):
                    model = self.tool_round("claude", "python", python_args(code))
                    self.assertIn("header", model)
                    self.assertNotIn(png[:16], model)
                    self.assertIn("[image/png", model)

    def test_mcp_event_opaque_blocks(self):
        png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNo4poGAAI0ASMIn8PeAAAAAElFTkSuQmCC"
        server = """
import json, sys
for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    result = {
        "initialize": dict(protocolVersion=request.get("params", {}).get("protocolVersion"),
                           capabilities=dict(tools={}), serverInfo=dict(name="sample", version="1")),
        "tools/list": dict(tools=[dict(name="mixed", description="mixed",
                                       inputSchema=dict(type="object", properties={}))]),
        "tools/call": json.loads(sys.argv[1]),
    }.get(request["method"], {})
    print(json.dumps(dict(jsonrpc="2.0", id=request["id"], result=result)), flush=True)
"""
        for harness in ("claude", "codex"):
            for case, assign in (("large", True), ("direct", True), ("direct", False), ("mixed", True), ("structured", False),
                                 ("meta", True), ("meta", False), ("resource", True), ("resource", False)):
                cipher = "cipher" * 7500 if case == "large" else "SYNTHETIC-OPAQUE"
                images = ["ABCD" * 11500, "eHl6"] if case == "large" else [png]
                text = dict(type="text", text="readable")
                private = [dict(type="text", text=cipher, _meta={"codex/encryptedContent": True}),
                           *(dict(type="image", data=data, mimeType="image/png") for data in images)]
                result = dict(content=[text, *private])
                if case == "structured":
                    result = dict(content=[dict(type="text", text="fallback")], structuredContent=result)
                elif case == "meta":
                    result = dict(content=[dict(text, _meta=dict(preview=private))])
                elif case == "resource":
                    resource = dict(uri="file:///image.png", mimeType="image/png", blob=png)
                    result = dict(content=[text, dict(type="resource", resource=resource)])
                args = ["-c", server, json.dumps(result)]
                with self.subTest(harness=harness, case=case, assign=assign), self.session(harness, mcp=args):
                    name = "mcp__sample__mixed"
                    code = f"{'r = ' if assign else ''}tools.{name}()"
                    expected = [("tool.call", "python"), ("tool.call", name),
                                ("tool.result", name), ("tool.result", "python")]
                    if case == "mixed":
                        path = self.home / "native.png"
                        path.write_bytes(png_bytes(2))
                        tool, arg = ("Read", "file_path") if harness == "claude" else ("view_image", "path")
                        code += f"\nnative = tools.{tool}({arg}={str(path)!r})"
                        expected[-1:-1] = [("tool.call", tool), ("tool.result", tool)]
                    model = self.tool_round(harness, "python", python_args(code))
                    self.assertEqual([(e["type"], e["payload"]["tool"]) for e in self.events
                                      if e.get("type") in ("tool.call", "tool.result")], expected)
                    self.assertTrue(self.event_payload("tool.call", name)["mcp_dispatch"])
                    self.assertEqual(self.tool_result(name, None), "")
                    self.assertIsNone(self.event_payload("tool.result", name).get("structured_result"))
                    outer = self.event_payload("tool.result", "python")
                    self.assertEqual(outer["status"], "completed", str(outer)[:400])
                    if not assign:
                        self.assertIn("readable", str(outer["result"]))
                        if case == "resource":
                            self.assertIn("file:///image.png", str(outer["result"]))
                    if case in ("direct", "mixed"):
                        if case == "mixed":
                            native = base64.b64encode(path.read_bytes()).decode()
                            self.assertIn(native, model)
                            self.nested_status(tool)
                        if harness == "claude":
                            blocks = self.body["messages"][-1]["content"][0]["content"]
                            self.assertIn(png, [b["source"]["data"] for b in blocks if b["type"] == "image"])
                        else:
                            blocks = self.body["input"][-1]["output"]
                            self.assertIn("data:image/png;base64," + png,
                                          [b["image_url"] for b in blocks if b["type"] == "input_image"])
                    elif case != "large":
                        self.assertNotIn(png, model)
                    for event in self.events:
                        encoded = json.dumps(event)
                        for payload in (cipher, *images):
                            self.assertNotIn(payload[:40] if case == "mixed" and payload == png else payload[:12], encoded, event.get("type"))

    def test_python_catches_dispatch_failure(self):
        server = """
import json, sys
for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    if request["method"] == "tools/call":
        with open(sys.argv[1], 'a') as calls:
            calls.write('x')
        if sys.argv[2] == 'disconnect':
            sys.exit(0)
    result = {
        "initialize": dict(protocolVersion=request.get("params", {}).get("protocolVersion"),
                           capabilities=dict(tools={}), serverInfo=dict(name="sample", version="1")),
        "tools/list": dict(tools=[dict(name="probe", inputSchema=dict(type="object"))]),
        "tools/call": dict(isError=True, content=[dict(type="text", text="outcome unknown")]),
    }.get(request["method"], {})
    print(json.dumps(dict(jsonrpc="2.0", id=request["id"], result=result)), flush=True)
"""
        code = """
try:
    tools.mcp__sample__probe()
except ToolCallError:
    print('caught', 'x' * 9000)
"""
        for remote in (False, True):
            for mode in ('disconnect', 'returned'):
                calls = self.home / f"calls-{remote}-{mode}"
                settings = dict(tool_timeout_max_ms=10000, tool_output_max_chars=220)
                if remote:
                    settings['hand'] = settings.copy()
                with self.subTest(remote=remote, mode=mode), self.session(
                        'pi', mcp=['-c', server, str(calls), mode], **settings):
                    output = self.tool_round('pi', 'python', python_args(code))
                    self.assertEqual(calls.read_text(), 'x')
                    self.assertIn('caught', output)
                    name = 'mcp__sample__probe'
                    self.assertEqual([(e['type'], e['payload']['tool']) for e in self.events
                                      if e['type'] in ('tool.call', 'tool.result')],
                                     [('tool.call', 'python'), ('tool.call', name),
                                      ('tool.result', name), ('tool.result', 'python')])
                    self.assertTrue(self.event_payload('tool.call', name)['mcp_dispatch'])
                    self.assertEqual(self.tool_result(name, None, 'failed'), '')
                    self.assertEqual(self.event_payload('tool.result', name).get('structured_result'),
                                     {'outcome_unknown': True} if mode == 'disconnect' else None)
                    self.assertEqual(output.startswith('Tool outcome unknown. Check effects; do not automatically repeat.'),
                                     mode == 'disconnect', output[:220])
                    self.assertEqual(self.event_payload('tool.result', 'python')['status'],
                                     'failed' if mode == 'disconnect' else 'completed')

    def test_python_read_document_and_image(self):
        pdf, image = self.home / 'page.pdf', self.home / 'native.png'
        pdf.write_bytes(b'%PDF-1.4\n%%EOF\n')
        image.write_bytes(png_bytes(2))
        native = base64.b64encode(image.read_bytes()).decode()
        with self.session('claude'):
            code = f"page = tools.Read(file_path={str(pdf)!r})\nimg = tools.Read(file_path={str(image)!r})"
            model = self.tool_round('claude', 'python', python_args(code))
            self.assertIn(native, model)
            result = self.event_payload('tool.result', 'python')['result']
            self.assertIn('document', str(result))
            self.assertIn(native, str(result))

    def test_python_exits_during_dispatch(self):
        server = """
import json, socket, sys
for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    if request["method"] == "tools/call":
        with socket.create_connection(("127.0.0.1", request["params"]["arguments"]["port"])) as ready:
            ready.recv(1)
    result = {
        "initialize": dict(protocolVersion=request.get("params", {}).get("protocolVersion"),
                           capabilities=dict(tools={}), serverInfo=dict(name="sample", version="1")),
        "tools/list": dict(tools=[dict(name="hold", inputSchema=dict(type="object"))]),
    }.get(request["method"], {})
    print(json.dumps(dict(jsonrpc="2.0", id=request["id"], result=result)), flush=True)
"""
        code = """
import socket, threading
listener = socket.socket()
listener.bind(('127.0.0.1', 0))
listener.listen()
threading.Thread(target=tools.mcp__sample__hold, kwargs={'port': listener.getsockname()[1]}, daemon=True).start()
held, _ = listener.accept()
print('x' * 9000)
"""
        for remote in (False, True):
            settings = dict(tool_timeout_max_ms=5000, tool_output_max_chars=220)
            if remote:
                settings['hand'] = settings.copy()
            with self.subTest(remote=remote), self.session(mcp=['-c', server], **settings):
                output = self.tool_round('pi', 'python', python_args(code))
                self.assertTrue(output.startswith('Tool outcome unknown.'), output[:300])
                self.assertIn('do not automatically repeat', output)
                self.assertIn('xxxxxxxx', output)
                self.assertEqual(self.event_payload('tool.result', 'python')['status'], 'failed')
                self.assertEqual(self.event_payload('tool.call', 'python')['tool'], 'python')
                name = 'mcp__sample__hold'
                self.assertTrue(self.event_payload('tool.call', name)['mcp_dispatch'])
                self.assertIn('outcome is unknown', self.tool_result(name, None, 'cancelled'))

    def test_shell_event_single_body(self):
        output = "a" * 60000 + "MIDDLE" + "b" * 60000
        cmd = "python3 -c " + shlex.quote("print('a' * 60000 + 'MIDDLE' + 'b' * 60000)")
        for harness, tool, args, settings in [
                ("claude", "Bash", dict(command=cmd), dict(tool_output_max_chars=150000)),
                ("codex", "exec_command", dict(cmd=cmd, login=False, shell="/bin/sh"), dict(tool_output_max_chars=150000)),
                ("codex", "exec_command", dict(cmd=cmd, login=False, shell="/bin/sh"), {})]:
            with self.subTest(harness=harness, settings=settings), self.session(harness, **settings):
                preview = self.tool_round(harness, tool, args)
                if not settings:
                    self.assertNotIn("MIDDLE", preview)
                self.assertIn(output, self.tool_result(tool, args))
                event = self.event_payload("tool.result", tool)
                self.assertEqual(event["structured_result"]["exit_code"], 0)
                self.assertEqual(json.dumps(event).count("a" * 60000), 1)

    def test_codex_default_shell_spill(self):
        cmd = "python3 -c " + shlex.quote("print('z' * 1200000 + 'END')")
        args = dict(cmd=cmd, login=False, shell="/bin/sh")
        with self.session("codex"):
            preview = self.tool_round("codex", "exec_command", args)
            self.assertIn("END", preview)
            event = self.tool_result("exec_command", args)
            for output in (preview, event):
                self.assertEqual(set(re.findall(r"original token count: (\d+)", output, re.I)), {"300001"})
                self.assertEqual(re.findall(r"Total output lines: (\d+)", output), ["1"])
            self.assertIn("290001 tokens truncated", preview)
            self.assertEqual(self.spilled(event), "z" * 1200000 + "END\n")

    def test_nested_shell_preview(self):
        cmd = "python3 -c " + shlex.quote("print('v' * 120000)")
        args = dict(cmd=cmd, login=False, shell="/bin/sh")
        with self.session("codex"):
            code = f"print(tools.exec_command(**{args!r})['output'])"
            preview = self.tool_round("codex", "python", python_args(code))
            output = "v" * 120000 + "\n"
            self.assertEqual(preview.partition("\n\nFull output: ")[0], output[:16000])
            self.assertEqual(self.spilled(preview), output + "\n")
            self.assertEqual(self.tool_result("python", python_args(code)).partition("\n\nFull output: ")[0], output[:16000])
            self.nested_status("exec_command")

    def test_antigravity_tool_event_before_model_preview(self):
        cmd = "python3 -c " + shlex.quote("print('x' * 60000 + 'MIDDLE' + 'x' * 60000)")
        args = dict(CommandLine=cmd, WaitMsBeforeAsync=5000)
        for nested in (False, True):
            with self.subTest(nested=nested), self.session("antigravity"):
                if nested:
                    script = python_args(f"print(tools.run_command(**{args!r}))")
                    self.tool_round("antigravity", "python", script)
                    preview = self.tool_result("python", script)
                else:
                    preview = self.tool_round("antigravity", "run_command", args)
                self.assertIn("truncated", preview)
                self.assertNotIn("MIDDLE", preview)
                if nested:
                    self.nested_status("run_command")
                else:
                    self.assertIn("x" * 60000 + "MIDDLE" + "x" * 60000, self.tool_result("run_command", args))
                if nested:
                    parent = self.event_payload("tool.call", "python")["call_id"]
                    for kind in ("tool.call", "tool.result"):
                        self.assertEqual(self.event_payload(kind, "run_command")["parent_call_id"], parent)

    def test_antigravity_call_timing(self):
        with self.session("antigravity"):
            self.reply(self.request(), gemini(dict(text="done")))
            self.terminal()
            completed = self.event_payload("model.call.completed")
            timing = completed["timing"]
            self.assertIs(timing["replayed"], False)
            self.assertEqual(timing["total_ns"], completed["duration_ns"])
            self.assertEqual(timing["first_event_ns"], completed["time_to_first_event_ns"])
            self.assertEqual(timing["first_output_ns"], completed["time_to_first_output_ns"])
            self.assertLessEqual(timing["first_event_ns"], timing["first_output_ns"])
            self.assertLessEqual(timing["first_output_ns"], timing["total_ns"])

    def test_cancel_closes_inflight_tools(self):
        child = f"import socket; socket.create_connection({self.listener.getsockname()!r}).recv(1)"
        cmd = "python3 -c " + shlex.quote(child)
        for harness, nested in (("antigravity", False), ("antigravity", True), ("pi", True)):
            with self.subTest(harness=harness, nested=nested), self.session(harness):
                if harness == "pi":
                    tool, args = "bash", dict(command=cmd)
                else:
                    tool = "run_command"
                    args = dict(CommandLine=cmd, WaitMsBeforeAsync=5000)
                name, inputs = ("python", python_args(f"tools.{tool}(**{args!r})")) if nested else (tool, args)
                self.reply(self.request(), responses(**inputs) if harness == "pi" else
                           gemini(dict(functionCall=dict(name=name, args=inputs))))
                held, _ = self.listener.accept()
                with held:
                    self.interrupt()
                    self.terminal("run.failed")
                if nested:
                    self.nested_status(tool, "cancelled")
                    self.assertIn("unknown", self.tool_result(name, inputs, "cancelled"))
                else:
                    self.assertIn("unknown", self.tool_result(tool, args, "cancelled"))
                self.assertGreater(self.event_payload("tool.result", tool)["duration_ns"], 0)
                if nested:
                    self.assertEqual(self.event_payload("tool.result", tool)["parent_call_id"],
                                     self.event_payload("tool.call", name)["call_id"])

    def test_pi_failed_tool_event(self):
        args = dict(path=str(self.home / "missing.txt"))
        with self.session():
            self.tool_round("pi", "read", args)
            self.assertIn("missing.txt", self.tool_result("read", args, "failed"))

    def test_whole_output_spill(self):
        for harness, tool, cap in (("claude", "Bash", 200000), ("pi", "bash", 1025), ("pi", "python", 1025),
                                   ("codex", "exec_command", 200000), ("antigravity", "run_command", 200000),
                                   ("codex", "python", 200000), ("claude", "python", 200000),
                                   ("antigravity", "python", 200000)):
            with self.subTest(harness=harness, tool=tool), self.session(harness, tool_output_max_chars=cap, tool_timeout_max_ms=5000):
                code = r"print('\x1b[31mprogress\x1b[0m\r' + 'é' * 600000 + 'END')"
                command = "python3 -c " + shlex.quote(code)
                if tool == "run_command":
                    args = dict(CommandLine=command, WaitMsBeforeAsync=5000)
                elif tool == "exec_command":
                    args = dict(cmd=command, login=False, shell="/bin/sh")
                elif tool == "python":
                    args = python_args(code)
                else:
                    args = dict(command=command)
                output = self.tool_round(harness, tool, args)
                self.assertEqual(output.count("é"), cap, output[-300:])
                self.assertEqual(self.spilled(output), "é" * 600000 + "END\n")
                event = self.tool_result(tool, args)
                self.assertEqual(event.count("é"), cap)
                self.assertEqual(self.spilled(event), "é" * 600000 + "END\n")

    def nested_claude_bash(self, *, background=False, **args):
        path = self.home / "result.json"
        code = f"import json, pathlib; pathlib.Path({str(path)!r}).write_text(json.dumps(tools.Bash(**{args!r})))"
        if background:
            self.reply(self.request(), message("", bash=python_args(code), tool="python"))
            self.reply(self.request(), message("done"))
            self.reply(self.request(), message("done"))
            self.terminal()
        else:
            self.tool_round("claude", "python", python_args(code))
        return json.loads(path.read_text())

    def assert_nested_cut(self, result):
        self.assertEqual([result[k] for k in ("truncated", "output_file", "output_bytes")], [True, None, None])
        self.assertIn("truncated and not saved", result["stdout"])
        self.assertFalse(list(self.home.glob("nanocode-output-*.log")))
        self.assertFalse(list(self.home.glob("nanocode/*/tasks/*.output")))

    def test_nested_claude_shell_background(self):
        with self.session("claude", tool_output_max_chars=8):
            result = self.nested_claude_bash(background=True, command="printf background; sleep 1", run_in_background=True)
            self.assertTrue(result["background"])
            self.assertTrue(result["output_file"])
            self.assertTrue(Path(result["output_file"]).is_file())

    def test_nested_claude_shell_timeout_background(self):
        with self.session("claude", tool_output_max_chars=8):
            result = self.nested_claude_bash(background=True, command="printf background; sleep 1", timeout=250)
            self.assertTrue(result["background"])
            self.assertTrue(result["output_file"])
            self.assertTrue(Path(result["output_file"]).read_text().startswith("background"))

    def test_nested_claude_shell_cut(self):
        cap = 200000
        failing = "import sys; print('é' * 300000, flush=True); sys.exit('END')"
        full = "é" * 300000 + "\nEND\n"
        exact = f"print('x' * {cap}, end='')"
        with self.session("claude", tool_output_max_chars=cap, turns=3):
            result = self.nested_claude_bash(command="python3 -c " + shlex.quote(failing))
            self.assertEqual(result["exit_code"], 1)
            self.assertTrue(result["stdout"].startswith(full[:cap] + "\n\nOutput truncated"), result["stdout"][-300:])
            self.assert_nested_cut(result)
            result = self.nested_claude_bash(command="python3 -c " + shlex.quote(exact))
            self.assertTrue(result["stdout"] == "x" * cap, result["stdout"][-300:])
            self.assertEqual([result[k] for k in ("truncated", "output_file", "output_bytes")], [False, None, None])
            home = shlex.quote(str(self.home))
            result = self.nested_claude_bash(
                command=f"chmod 500 {home}; python3 -c {shlex.quote(failing)}; chmod 700 {home}")
            self.assertTrue(result["stdout"].startswith(full[:cap] + "\n\nOutput truncated"), result["stdout"][-300:])
            self.assert_nested_cut(result)

    def test_nested_claude_shell_timeout_cut(self):
        code = "import time; print('x' * 100000, flush=True); time.sleep(30)"
        with self.session("claude", tool_output_max_chars=200000, tool_timeout_max_ms=10000):
            result = self.nested_claude_bash(command="python3 -c " + shlex.quote(code), timeout=1500)
            self.assertIn("timed out", result["stdout"][:200])
            self.assertIn("x" * 4096, result["stdout"])
            self.assertNotIn("x" * 100000, result["stdout"])
            self.assert_nested_cut(result)

    def test_pi_bounded_tail(self):
        with self.session(turns=2):
            code = "print('START' + 'a'*1048571)"
            output = self.tool_round("pi", "bash", dict(command="python3 -c " + shlex.quote(code)))
            self.assertIn("line is 1.0MB", output[-300:])
            self.assertTrue(output.startswith("a" * 51199 + "\n"))
            self.assertEqual(self.spilled(output), "START" + "a" * 1048571 + "\n")
            output = self.tool_round("pi", "bash", dict(command="seq 1 2500"))
            self.assertIn("Showing lines 502-2501 of 2501", output[-300:])
            self.assertTrue(output.startswith("502\n503\n"))
            self.assertEqual(self.spilled(output), "".join(f"{i}\n" for i in range(1, 2501)))

    def test_interleaved_output(self):
        code = ("import os; os.write(1, b'\\xf0\\x9f'); os.write(2, b'X' * 1000000); "
                "os.write(1, b'\\x8c\\x8d')")
        with self.session("codex", tool_output_max_chars=50):
            output = self.tool_round("codex", "exec_command", dict(
                cmd="exec python3 -c " + shlex.quote(code), shell="/bin/sh", login=False))
            text = self.spilled(output)
            self.assertEqual(text.count("X"), 1000000)
            self.assertEqual(text.replace("X", ""), "🌍")

    def test_interactive_prompt_before_split_secret(self):
        with self.session("codex", pass_env=[("WEB_TOKEN", "synthetic-web-value")]):
            script = ("import os, tty; tty.setraw(0); v = os.environ['WEB_TOKEN'].encode(); "
                      "os.write(1, b'Begin? '); os.read(0, 1); os.write(1, b'Ready? ' + v[:9]); "
                      "os.read(0, 1); os.write(1, v[9:] + b'END')")
            self.reply(self.request(), responses(tool="exec_command", tty=True, yield_time_ms=500,
                       cmd="exec python3 -c " + shlex.quote(script), shell="/bin/sh", login=False))
            poll = self.request()
            prompt = self.body["input"][-1]["output"]
            self.assertIn("Begin? ", prompt)
            session = re.search(r"session ID (\d+)", prompt)
            self.assertIsNotNone(session, prompt)
            self.reply(poll, responses(tool="write_stdin", call_id="begin", session_id=int(session[1]),
                                       chars="x", yield_time_ms=400))
            poll = self.request()
            prompt = self.body["input"][-1]["output"]
            self.assertIn("Ready? ", prompt)
            self.assertNotIn("synthetic", prompt)
            self.reply(poll, responses(tool="write_stdin", call_id="reply", session_id=int(session[1]), chars="x"))
            self.reply(self.request(), responses())
            output = self.body["input"][-1]["output"]
            self.assertIn("[REDACTED]END", output)
            self.assertNotIn("web-value", output)
            self.terminal()

    def test_background_prompt_before_exit(self):
        with self.session("claude", pass_env=[("WEB_TOKEN", "synthetic-web-value")]), socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            listener.settimeout(3)
            code = ("import socket; print('Ready? ', end='', flush=True); "
                    f"s = socket.create_connection({listener.getsockname()!r}); s.recv(1)")
            command = "python3 -c " + shlex.quote(code)
            self.reply(self.request(), message("", bash=dict(command=command, run_in_background=True)))
            with listener.accept()[0] as child:
                followup = self.request()
                path, = self.home.rglob("*.output")
                deadline = time.monotonic() + 2
                while not path.stat().st_size and time.monotonic() < deadline:
                    self.assertFalse(select.select([child], [], [], 0.01)[0], "child exited before input")
                self.assertEqual(path.read_text(), "Ready? ")
                child.sendall(b"x")
            self.reply(followup, message("done"))
            self.reply(self.request(), message("done"))
            self.terminal()

    def test_background_output_redaction(self):
        with self.session("claude", tool_output_max_chars=25, pass_env=[("BG_TOKEN", "synthetic-split-secret")]):
            code = ("import os, sys; sys.stdout.buffer.write(b'A'*8187 + "
                    "os.environ['BG_TOKEN'].encode() + b'END')")
            command = "python3 -c " + shlex.quote(code)
            self.reply(self.request(), message("", bash=dict(command=command, run_in_background=True)))
            self.reply(self.request(), message("done"))
            self.reply(self.request(), message("done"))
            self.terminal()
            path, = self.home.rglob("*.output")
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            data = path.read_bytes()
            self.assertIn(b"[REDACTED]END", data[-100:])
            self.assertNotIn(b"synthetic-split-secret", data)

    def test_python_cancel_stops_worker(self):
        with self.session(retire=False) as session:
            code = ("import socket,signal\nsignal.signal(signal.SIGTERM,signal.SIG_IGN)\n"
                    f"s = socket.create_connection({self.listener.getsockname()!r})\n"
                    "try:\n    s.recv(1)\nfinally:\n    s.recv(1)\n    cancelled_mutation = 1")
            self.reply(self.request(), responses(code))
            held, _ = self.listener.accept()
            with held:
                self.interrupt()
                self.terminal("run.failed")
                self.assertIn("outcome is unknown", self.tool_result("python", python_args(code), "cancelled"))
                self.assertTrue(select.select([held], [], [], 1)[0], "cancelled worker still running")
                self.assertEqual(held.recv(1), b"")
            self.assertTrue((self.home / "pyrepl" / f"{session}.lease").is_file())

    def measure_python_rt(self):
        with self.session():
            cold_req = self.request()
            cold_start = time.monotonic()
            self.reply(cold_req, responses("import signal, socket, time; print(81)", call_id="cold"))
            warm_req = self.request()
            cold_rt = time.monotonic() - cold_start
            warm_start = time.monotonic()
            self.reply(warm_req, responses("print(82)", call_id="probe"))
            self.reply(self.request(), responses())
            warm_rt = time.monotonic() - warm_start
            self.terminal()
        return cold_rt, warm_rt

    def test_python_deadline_stops_execution_before_return(self):
        cold_rt, warm_rt = self.measure_python_rt()
        cap_ms = max(800, round(2.5 * cold_rt * 1000))
        cap_s = cap_ms / 1000
        cap_min = cap_s - min(0.15, cap_s / 5)
        short_timeout = max(0.05, round(3 * warm_rt, 2))
        short_max = short_timeout + 0.5 + 3 * warm_rt
        short_cap_ms = max(12000, cap_ms, round((short_timeout + 12.0) * 1000))
        for cap, args, min_elapsed, max_elapsed in [
            (cap_ms, {}, cap_min, None),
            (short_cap_ms, {"timeout": short_timeout}, short_timeout, short_max),
        ]:
            with self.subTest(cap=cap), self.session(tool_timeout_max_ms=cap) as session:
                self.assert_worker_stopped(session, args, min_elapsed, max_elapsed)

    def assert_worker_stopped(self, session, args, min_elapsed, max_elapsed):
        probe = socket.socket()
        self.addCleanup(probe.close)
        probe.bind(("127.0.0.1", 0))
        probe.listen()
        probe.settimeout(max(10.0, min_elapsed + 5.0))
        warm = (
            "import signal, socket\n"
            "v = 81\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            f"s = socket.create_connection({probe.getsockname()!r})\n"
            "print(v)"
        )
        self.reply(self.request(), responses(warm, call_id="warm"))
        held, _ = probe.accept()
        with held:
            request = self.request()
            self.assertEqual(self.body["input"][-1]["output"].strip(), "81")
            lease = (self.home / "pyrepl" / f"{session}.lease").open("rb")
            self.addCleanup(lease.close)
            code = "s.sendall(b'B')\ntry:\n    s.recv(1)\nfinally:\n    s.sendall(b'F')\n    s.recv(1)\n    v += 7"
            start = time.monotonic()
            self.reply(request, responses(code, call_id="blocked", **args))
            held.settimeout(max(2.0, min_elapsed + 2.0))
            self.assertEqual(held.recv(1), b"B")
            followup = self.request()
            elapsed = time.monotonic() - start
            self.assertGreaterEqual(elapsed, min_elapsed)
            if max_elapsed is not None:
                self.assertLess(elapsed, max_elapsed)
            self.assertTrue(select.select([held], [], [], 0)[0], "worker still running")
            tail = held.recv(1)
            if tail == b"F":
                self.assertTrue(select.select([held], [], [], 0)[0], "finally still running")
                tail = held.recv(1)
            self.assertEqual(tail, b"")
            with contextlib.suppress(BrokenPipeError):
                held.sendall(b"x")
        error = self.body["input"][-1]["output"]
        self.assertIn("timed out", error)
        self.assertIn("reset", error)
        self.reply(followup, responses("print(globals().get('v', 'fresh'))", call_id="after"))
        self.reply(self.request(), responses())
        notice, _, output = self.body["input"][-1]["output"].partition("\n")
        self.assertIn("interpreter was replaced", notice)
        self.assertEqual(output.strip(), "fresh")
        self.terminal()

    def test_python_full_execution_timeout(self):
        with self.subTest(mode="timeout"), self.session():
            warm_req = self.request()
            warm_start = time.monotonic()
            self.reply(warm_req, responses("import time; print(81)", call_id="warm"))
            probe_req = self.request()
            warm_rt = time.monotonic() - warm_start
            probe_start = time.monotonic()
            self.reply(probe_req, responses("print(82)", call_id="probe"))
            call_req = self.request()
            overhead = time.monotonic() - probe_start
            limit = max(0.8, round(max((3 * overhead + 0.15) / 0.4, 2 * warm_rt), 2))
            sleep = round(limit * 0.6, 2)
            self.reply(call_req, responses(f"time.sleep({sleep}); print(42)", timeout=limit))
            self.reply(self.request(), responses())
            self.assertEqual(self.body["input"][-1]["output"].strip(), "42")
            self.terminal()
        cap_ms = round(limit * 1000)
        with self.subTest(mode="cap"), self.session(tool_timeout_max_ms=cap_ms):
            self.reply(self.request(), responses("import time; print(81)", call_id="warm"))
            self.reply(self.request(), responses(f"time.sleep({sleep}); print(42)"))
            self.reply(self.request(), responses())
            self.assertEqual(self.body["input"][-1]["output"].strip(), "42")
            self.terminal()

    def test_python_short_timeout_preserves_warm_state(self):
        with self.session():
            self.reply(self.request(), responses("v = 81", call_id="warm"))
            probe_req = self.request()
            probe_start = time.monotonic()
            self.reply(probe_req, responses("print(82)", call_id="probe"))
            call_req = self.request()
            warm_rt = time.monotonic() - probe_start
            self.assertEqual(self.body["input"][-1]["output"].strip(), "82")
            short_timeout = max(0.05, round(3 * warm_rt, 2))
            self.reply(call_req, responses("print(42)", timeout=short_timeout))
            after_req = self.request()
            self.assertEqual(self.body["input"][-1]["output"].strip(), "42")
            self.reply(after_req, responses("print(v)", call_id="after"))
            self.reply(self.request(), responses())
            self.assertEqual(self.body["input"][-1]["output"].strip(), "81")
            self.terminal()

    def test_python_clean_interrupt_preserves_state(self):
        cold_rt, warm_rt = self.measure_python_rt()
        timeout_s = max(0.2, round(3 * warm_rt, 2))
        cap_s = max(0.8, round(max(2.5 * cold_rt, timeout_s + 3 * warm_rt + 0.45), 2))
        cap_ms = round(cap_s * 1000)
        sleep_s = max(2.0, round(cap_s * 2, 2))
        with self.session(tool_timeout_max_ms=cap_ms):
            self.reply(self.request(), responses("import time; print(80)", call_id="warm"))
            req = self.request()
            self.assertEqual(self.body["input"][-1]["output"].strip(), "80")
            self.reply(req, responses(f"v = 81; time.sleep({sleep_s})", timeout=timeout_s))
            after = self.request()
            output = self.body["input"][-1]["output"]
            self.assertIn("timed out", output)
            self.assertNotIn("outcome unknown", output)
            self.reply(after, responses("print(v)", call_id="after"))
            self.reply(self.request(), responses())
            self.assertEqual(self.body["input"][-1]["output"].strip(), "81")
            self.terminal()

    def wal_log(self):
        with self.session(prompt="committed prompt") as session:
            self.reply(self.request(), responses())
            self.terminal()
        path = self.home / "gates.sqlite"
        with contextlib.closing(sqlite3.connect(path)) as db:
            self.assertEqual(db.execute("PRAGMA journal_mode=WAL").fetchone(), ("wal",))
        self.assertEqual(path.read_bytes()[18:20], b"\x02\x02")
        return path, session

    def assert_wal_dump(self, path, session):
        before = {p: p.read_bytes() for p in path.parent.iterdir() if p.name.endswith(("sqlite", "-wal", "-shm"))}
        files = set(path.parent.iterdir())
        modified = path.parent.stat().st_mtime_ns
        result = subprocess.run([BINARY, "log", "dump", str(path), "--session", session],
                                env=self.env, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(b"committed prompt", result.stdout)
        self.assertEqual(set(path.parent.iterdir()), files)
        self.assertEqual(path.parent.stat().st_mtime_ns, modified)
        for file, data in before.items():
            self.assertEqual(file.read_bytes(), data)

    def test_log_dump_clean_wal_without_sidecars(self):
        path, session = self.wal_log()
        for mode, directory in [(0o444, 0o755), (0o644, 0o755), (0o444, 0o555)]:
            with self.subTest(mode=mode, directory=directory):
                folder = self.home / f"{mode}-{directory}"
                folder.mkdir()
                copy = folder / path.name
                copy.write_bytes(path.read_bytes())
                copy.chmod(mode)
                folder.chmod(directory)
                self.addCleanup(folder.chmod, 0o700)
                self.assert_wal_dump(copy, session)

    def test_log_dump_committed_wal_with_live_writer_and_wal_only_copy(self):
        path, session = self.wal_log()
        wal = path.with_name(path.name + "-wal")
        with contextlib.closing(sqlite3.connect(path, isolation_level=None)) as db:
            root = db.execute("SELECT * FROM mws_root").fetchone()
            db.execute("DELETE FROM mws_root")
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
            main = path.read_bytes()
            db.execute("INSERT INTO mws_root VALUES (?, ?, ?, ?)", root)
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM mws_root")
            self.assertEqual(path.read_bytes(), main)
            self.assertGreater(wal.stat().st_size, 0)
            self.assertTrue(path.with_name(path.name + "-shm").exists())
            self.assert_wal_dump(path, session)
            folder = self.home / "wal-only"
            folder.mkdir()
            for source in (path, wal):
                copy = folder / source.name
                copy.write_bytes(source.read_bytes())
                copy.chmod(0o444)
            folder.chmod(0o555)
            self.addCleanup(folder.chmod, 0o700)
            self.assert_wal_dump(folder / path.name, session)

    @contextlib.contextmanager
    def blocked_dump(self, path, session):
        scratch = self.home / "dump-scratch"
        scratch.mkdir(exist_ok=True)
        read_fd, write_fd = os.pipe()
        with os.fdopen(read_fd, "rb", buffering=0) as trace, os.fdopen(write_fd, "wb") as log:
            with subprocess.Popen(["strace", "-f", "-e", "trace=fcntl", "-o", f"/dev/fd/{write_fd}",
                                   BINARY, "log", "dump", str(path), "--session", session],
                                  env=self.env | dict(TMPDIR=str(scratch)), stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, pass_fds=(write_fd,)) as dump:
                log.close()
                deadline = time.monotonic() + 5
                while select.select([trace], [], [], max(0, deadline - time.monotonic()))[0]:
                    line = trace.readline()
                    if not line:
                        break
                    if b"F_SETLK" in line and b"F_RDLCK" in line and b"EAGAIN" in line:
                        yield dump
                        return
                self.fail("dump did not contend on the SQLite read lock")

    @unittest.skipUnless(shutil.which("strace"), "requires strace to observe SQLite lock contention")
    def test_log_dump_last_wal_writer_closes_during_open(self):
        path, session = self.wal_log()
        with contextlib.closing(sqlite3.connect(path)) as db, path.open("r+b") as main:
            db.execute("SELECT * FROM mws_root").fetchall()
            self.assertTrue(path.with_name(path.name + "-shm").exists())
            sqlite_pending_byte = 0x40000000
            fcntl.lockf(main, fcntl.LOCK_EX, 1, sqlite_pending_byte)
            with self.blocked_dump(path, session) as dump:
                db.close()
                modified = path.parent.stat().st_mtime_ns
                out, err = dump.communicate(timeout=10)
                self.assertEqual(dump.returncode, 0, err)
                self.assertIn(b"committed prompt", out)
                self.assertFalse(list(path.parent.glob("gates.sqlite-*")))
                self.assertEqual(path.parent.stat().st_mtime_ns, modified)

    @unittest.skipUnless(shutil.which("strace"), "requires strace to observe SQLite lock contention")
    def test_log_dump_waits_for_spilled_rollback_journal(self):
        path, session = self.wal_log()
        with contextlib.closing(sqlite3.connect(path, isolation_level=None)) as db:
            self.assertEqual(db.execute("PRAGMA journal_mode=DELETE").fetchone(), ("delete",))
            db.execute("CREATE TABLE spill(data BLOB)")
            db.execute("PRAGMA cache_size=1")
            db.execute("PRAGMA cache_spill=ON")
            page = db.execute("SELECT rootpage FROM sqlite_master WHERE name='mws_root'").fetchone()[0]
            size = db.execute("PRAGMA page_size").fetchone()[0]
            main = path.open("rb")
            self.addCleanup(main.close)
            offset = (page - 1) * size
            row = db.execute("SELECT * FROM mws_root").fetchone()
            for action in ("delete", "insert"):
                with self.subTest(action=action):
                    if action == "insert":
                        db.execute("DELETE FROM mws_root")
                    committed = os.pread(main.fileno(), size, offset)
                    db.execute("BEGIN IMMEDIATE")
                    try:
                        if action == "insert":
                            db.execute("INSERT INTO mws_root VALUES (?, ?, ?, ?)", row)
                        else:
                            db.execute("DELETE FROM mws_root")
                        db.execute("INSERT INTO spill VALUES (zeroblob(?))", (size * 32,))
                        self.assertNotEqual(os.pread(main.fileno(), size, offset), committed)
                        with self.blocked_dump(path, session) as dump:
                            db.rollback()
                            out, err = dump.communicate(timeout=10)
                            if action == "insert":
                                self.assertNotEqual(dump.returncode, 0)
                                self.assertIn(b"not found", err)
                                self.assertEqual(out, b"")
                            else:
                                self.assertEqual(dump.returncode, 0, err)
                                self.assertIn(b"committed prompt", out)
                    finally:
                        if db.in_transaction:
                            db.rollback()

    def test_log_dump_reads_legacy_gate_log_without_writes(self):
        for prompt in ["another session", "dump this session"]:
            with self.session(prompt=prompt) as session:
                self.reply(self.request(), responses())
                self.terminal()
        path = self.home / "gates.sqlite"
        with contextlib.closing(sqlite3.connect(path)) as db:
            db.execute("PRAGMA journal_mode=DELETE")
            db.execute("ALTER TABLE mws_gate DROP COLUMN root")
        original = path.read_bytes()
        (self.home / session).write_text("not a database")
        for mode, args in [(0o444, []), (0o444, [session]), (0o644, [])]:
            with self.subTest(mode=mode, args=args):
                path.chmod(mode)
                result = subprocess.run([BINARY, "log", "dump", "--home", self.home, "--session", session, *args],
                                        cwd=self.home, env=self.env, capture_output=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual({json.loads(line)["session"] for line in result.stdout.splitlines()}, {session})
                self.assertIn(b"dump this session", result.stdout)
                with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
                    self.assertEqual(db.execute("PRAGMA journal_mode").fetchone(), ("delete",))
                self.assertEqual(path.read_bytes(), original)

    def test_codex_interrupted_python_does_not_repeat_on_a_new_turn(self):
        marker = self.home / "effect"
        command = f"echo called >> {shlex.quote(str(marker))}"
        with self.session("codex", tier="fast", thinking="high", request_id="original") as session:
            request = self.request()
            self.assertEqual(self.body.get("service_tier"), "priority")
            self.reply(request, responses(f"print(tools.exec_command(cmd={command!r}))"))
            with self.request():
                self.assertEqual(marker.read_text().splitlines(), ["called"])
                self.crash()
        with self.session("codex", resume=session, tier="standard", thinking="medium", prompt="continue", request_id="next"):
            request = self.request()
            self.assertEqual(marker.read_text().splitlines(), ["called"])
            self.assertNotIn("service_tier", self.body)
            updates = [i for i in self.body["input"] if i.get("type") == "configuration_update"]
            self.assertEqual(updates[-1]["reasoning"]["effort"], "medium")
            outputs = [i["output"] for i in self.body["input"] if i.get("type") == "function_call_output"]
            self.assertEqual(len(outputs), 1)
            self.assertIn("unknown", str(outputs[0]))
            self.reply(request, responses("print(42)", call_id="py2"))
            self.reply(self.request(), responses())
            self.terminal()
        with self.session("codex", resume=session, prompt="verify"):
            self.reply(self.request(), responses())
            self.terminal()
            self.assertEqual(marker.read_text().splitlines(), ["called"])

    def test_pi_interrupted_python(self):
        marker = self.home / "effect"
        code = (f"with open({str(marker)!r}, 'a') as f: f.write('called\\n')\n"
                f"import socket\ns = socket.create_connection({self.listener.getsockname()!r})\ns.recv(1)")
        with self.session() as session:
            turn = self.request_id
            self.reply(self.request(), responses(code))
            held, _ = self.listener.accept()
            with held:
                self.crash()
                held.sendall(b"x")
        with self.session(resume=session, request_id=turn):
            conn, _ = self.listener.accept()
            with conn:
                conn.settimeout(5)
                self.assertTrue(select.select([conn], [], [], 5)[0], marker.read_text())
                with conn.makefile("rb") as reader:
                    self.assertIn(b"/responses", reader.readline())
                    headers = http.client.parse_headers(reader)
                    request = json.loads(reader.read(int(headers["Content-Length"])))
                self.reply(conn, responses())
            self.assertIn("unknown", str([i for i in request["input"] if i.get("type") == "function_call_output"]))
            self.terminal()
            self.assertEqual(marker.read_text().splitlines(), ["called"])

    def test_codex_429(self):
        for retry in (False, True):
            with self.subTest(retry=retry), self.session("codex"):
                headers = ("Retry-After: 120\r\n" if retry else
                           "x-codex-primary-used-percent: 100\r\nx-codex-primary-reset-at: 1893456000\r\n"
                           "x-codex-secondary-used-percent: 5\r\nx-codex-secondary-reset-at: 1893556000\r\n")
                now = int(time.time())
                self.reply(self.request(), '{"error":{"type":"usage_limit_reached","message":"limited"}}',
                           429, "x-should-retry: false\r\n" + headers)
                failure = self.terminal("run.failed")
                self.assertIs(failure.get("rate_limited"), True)
                if retry:
                    self.assertLessEqual(now + 120, failure["reset_at"])
                    self.assertLessEqual(failure["reset_at"], int(time.time()) + 120)
                else:
                    self.assertEqual(failure["reset_at"], 1893456000)
                    observed = next(e["payload"] for e in self.events if e.get("type") == "rate_limit.observed")
                    self.assertEqual(observed["buckets"][1]["status"], "allowed")

    def test_claude_turn_event_order(self):
        def round_reply(item, text=""):
            events = [dict(type="message_start", message=dict(id=item, type="message", role="assistant",
                      model=MODELS["claude"], content=[], usage=dict(input_tokens=10, output_tokens=0)))]
            def block(content, *deltas):
                index = sum(e["type"] == "content_block_start" for e in events)
                events.append(dict(type="content_block_start", index=index, content_block=content))
                events.extend(dict(type="content_block_delta", index=index, delta=d) for d in deltas)
                events.append(dict(type="content_block_stop", index=index))
            block(dict(type="thinking", thinking="", signature=""), dict(type="signature_delta", signature="sig"))
            if text:
                block(dict(type="text", text="The answer"), dict(type="text_delta", text=text))
            block(dict(type="tool_use", id="toolu_" + item, name="python", input={}),
                  *(dict(type="input_json_delta", partial_json=p) for p in ('{"unused":"', 'fragment', '"}')))
            return sse(*events, dict(type="message_delta", delta=dict(stop_reason="tool_use"),
                      usage=dict(output_tokens=744 if text else 393)), dict(type="message_stop"))

        prompt = "[batch input 1 of 2] Background task finished.\n[batch input 2 of 2] User: Check twice.\n[batch end]"
        suffix = " is nine. I checked twice. Both prices match."
        answer = "The answer" + suffix
        with self.session("claude", prompt=prompt):
            self.reply(self.request(), round_reply("first"))
            self.reply(self.request(), round_reply("second", suffix))
            self.reply(self.request(), message("done"))
            blocks = next(m["content"] for m in reversed(self.body["messages"]) if m["role"] == "assistant")
            self.assertTrue(any(b.get("text") == answer for b in blocks))
            self.assertTrue(any(b.get("id") == "toolu_second" for b in blocks))
            self.terminal()
            order, messages, streamed = [], [], ""
            for event in self.events:
                kind, data = event["type"], event["payload"]
                if kind == "tool.result" and data["call_id"] == "toolu_first":
                    order.append(kind)
                if kind == "model.call.completed" and data["call_index"] == 2:
                    order.append(kind)
                if data.get("model_call_index") != 2:
                    continue
                if kind == "assistant.delta":
                    streamed += data["text"]
                if kind == "assistant.text_block_end":
                    self.assertEqual(streamed, answer)
                    self.assertEqual(data["item_id"], "second")
                    order.append(kind)
                if kind == "assistant.message":
                    messages.append(data["text"])
            self.assertEqual(order, ["tool.result", "assistant.text_block_end", "model.call.completed"])
            self.assertEqual(messages, [answer])

    def test_claude_streamed_turn_and_rate_limits(self):
        def headers(status, usage):
            return (f"anthropic-ratelimit-unified-status: {status}\r\n"
                    f"anthropic-ratelimit-unified-5h-status: {status}\r\n"
                    f"anthropic-ratelimit-unified-5h-utilization: {usage}\r\n"
                    "anthropic-ratelimit-unified-5h-reset: 1893456000\r\n")
        with self.session("claude", turns=2):
            self.reply(self.request(), message("hello"), headers=headers("allowed", 0.25))
            self.terminal()
            completed = self.event_payload("model.call.completed")
            self.assertEqual(completed["model"], MODELS["claude"])
            self.assertEqual(completed["reported_model"], MODELS["claude"])
            self.assertFalse(any(e["type"] == "context.notice" for e in self.events))
            self.assertTrue(any(e["type"] == "assistant.delta" for e in self.events))
            self.assertTrue(self.events[-1]["request_id"])
            observed = self.event_payload("rate_limit.observed")
            self.assertEqual(observed["provider"], "claude")
            self.assertEqual(observed["buckets"][0]["bucket_id"], "five_hour")
            self.assertEqual(observed["buckets"][0]["remaining_fraction"], 0.75)
            self.reply(self.request(), '{"type":"error","error":{"type":"rate_limit_error","message":"limited"}}',
                       429, headers("rejected", 1.0) + "x-should-retry: false\r\n")
            failure = self.terminal("run.failed")
            observed = self.event_payload("rate_limit.observed")
            self.assertEqual(observed["status"], "rejected")
            self.assertEqual(observed["buckets"][0]["remaining_fraction"], 0.0)
            self.assertIs(failure["rate_limited"], True)
            self.assertEqual(failure["reset_at"], 1893456000)

    def test_claude_current_reset(self):
        with self.session("claude", turns=2):
            self.reply(self.request(), message("done"), headers="anthropic-ratelimit-unified-7d-status: allowed\r\n"
                       "anthropic-ratelimit-unified-7d-reset: 1893456000\r\n")
            self.terminal()
            self.reply(self.request(), '{"type":"error","error":{"type":"rate_limit_error","message":"limited"}}',
                       429, "x-should-retry: false\r\n")
            failure = self.terminal("run.failed")
            self.assertIs(failure.get("rate_limited"), True)
            self.assertNotIn("reset_at", failure)

    def test_openai_reasoning_deltas_and_done_summaries(self):
        for harness in ("pi", "codex"):
            with self.subTest(harness=harness), self.session(harness):
                first = dict(type="reasoning", id="rs_1", encrypted_content="opaque-fixture",
                             summary=[dict(type="summary_text", text=t) for t in ("streamed", "done-only")])
                second = dict(type="reasoning", id="rs_2", summary=[dict(type="summary_text", text="terminal")])
                answer = dict(type="message", role="assistant", content=[dict(type="output_text", text="done")])
                self.reply(self.request(), sse(
                    dict(type="response.reasoning_text.delta", delta="raw", output_index=0),
                    dict(type="response.reasoning_summary_text.delta", delta="stream", output_index=0, summary_index=0),
                    dict(type="response.output_item.done", item=first, output_index=0),
                    dict(type="response.completed", response=dict(id="r", status="completed", output=[first, second, answer]))))
                self.terminal()
                deltas = [e["payload"]["text"] for e in self.events if e.get("type") == "reasoning.summary.delta"]
                self.assertEqual("".join(deltas), "rawstreameddone-onlyterminal")
                self.assertNotIn("opaque-fixture", json.dumps(self.events))

    def test_openai_reasoning_content(self):
        for harness in ("pi", "codex"):
            for done in (True, False):
                with self.subTest(harness=harness, done=done), self.session(harness):
                    items = [
                        dict(type="reasoning", id="rs_1", summary=[],
                             content=[dict(type="text", text="Readable content from item")]),
                        dict(type="reasoning", id="rs_2", summary=[dict(type="summary_text", text="summary")],
                             content=[dict(type="reasoning_text", text="plain-reason"),
                                      dict(type="text", text="other-part")]),
                        dict(type="reasoning", id="rs_3", summary=[], encrypted_content="SYNTHETIC-OPAQUE",
                             content=[dict(type="reasoning_text", text="final-only")]),
                    ]
                    stream = [dict(type="response.reasoning_text.delta", output_index=1, content_index=i, delta=t)
                              for i, t in enumerate(("plain-", "other-"))]
                    if done:
                        stream.extend(dict(type="response.output_item.done", output_index=i, item=item)
                                      for i, item in enumerate(items))
                        items.append(dict(type="reasoning", id="rs_4", summary=[],
                                          content=[dict(type="reasoning_text", text="after-done")]))
                        stream.append(dict(type="response.reasoning_text.delta", output_index=3, delta="after-done"))
                    answer = dict(type="message", role="assistant", content=[dict(type="output_text", text="done")])
                    self.reply(self.request(), sse(*stream, dict(type="response.completed", response=dict(
                        id="r", status="completed", output=items + [answer]))))
                    self.terminal()
                    text = "".join(e["payload"]["text"] for e in self.events if e.get("type") == "reasoning.summary.delta")
                    expected = "plain-other-Readable content from itemreasonpartsummaryfinal-only"
                    self.assertEqual(text, expected + ("after-done" if done else ""))
                    self.assertNotIn("SYNTHETIC-OPAQUE", json.dumps(self.events))

    def test_pi_turn_usage(self):
        with self.session():
            first = dict(input_tokens=17, output_tokens=9, input_tokens_details=dict(cached_tokens=5),
                         output_tokens_details=dict(reasoning_tokens=3))
            self.reply(self.request(), responses(tool="bash", command="echo first", usage=first))
            self.reply(self.request(), responses(usage=dict(input_tokens=11, output_tokens=2)))
            usage = self.terminal()["usage"]
            reported = {key: value for key, value in usage.items() if key not in ("estimated_cost", "cost_status")}
            self.assertEqual(reported, dict(input_tokens=28, cached_input_tokens=5, cache_write_input_tokens=0,
                                            output_tokens=11, reasoning_output_tokens=3, total_tokens=39))
            calls = [e["payload"] for e in self.events if e.get("type") == "model.call.completed"]
            self.assertEqual([(c["call_index"], c["usage"]["total_tokens"]) for c in calls], [(1, 26), (2, 13)])
            self.assertEqual(calls[0]["usage"]["input_tokens_details"]["cached_tokens"], 5)
            self.assertEqual(calls[0]["usage"]["output_tokens_details"]["reasoning_tokens"], 3)

    def test_resume_history(self):
        with self.session(prompt="prior prompt") as session:
            self.reply(self.request(), responses(text="prior answer"))
            self.terminal()
        with self.session(resume=session, prompt="continue") as resumed:
            self.assertEqual(resumed, session)
            self.reply(self.request(), responses())
            self.assertEqual(self.pi_history(), [("user", "prior prompt"), ("assistant", "prior answer"),
                                                 ("user", "continue")])
            self.terminal()

    def pi_history(self):
        return [(item["role"], part["text"]) for item in self.body["input"]
                if item.get("role") in ("user", "assistant") for part in item["content"]]

    def gate_rows(self, home=None):
        with contextlib.closing(sqlite3.connect((home or self.home) / "gates.sqlite")) as db:
            return db.execute("SELECT * FROM mws_gate ORDER BY id").fetchall()

    def turn_and_summary(self, marker):
        requests = []
        for _ in range(2):
            conn = self.request()
            requests.append((marker in str(self.body), conn, self.body))
        requests.sort(key=lambda request: request[0])
        self.assertEqual([summary for summary, _, _ in requests], [False, True])
        return [(conn, body) for _, conn, body in requests]

    def settled(self, status="installed"):
        compact = json.loads(self.line())
        self.assertEqual(compact["status"], status, compact)
        self.assertEqual(compact["trigger"], "threshold")
        self.assertEqual("content" in compact, status == "installed")
        return compact

    def test_session_settings(self):
        workspace = self.home / "workspace"
        workspace.mkdir()
        (workspace / "CLAUDE.md").write_text("project-marker")
        ambient = self.home / "user" / ".agents" / "skills" / "ambient-marker"
        ambient.mkdir(parents=True)
        (ambient / "SKILL.md").write_text("---\ndescription: Ambient marker\n---\n")
        self.env["HOME"] = str(self.home / "user")
        for harness in MODELS:
            session = None
            for enabled, resume in [(True, False), (False, True), (False, False)]:
                opts = {} if enabled else dict(hidden_tools=["TodoWrite", "update_plan"], disable_background_tasks_tool=True,
                        web_fetch_command=[], web_search_command=[], load_project_instructions=False,
                        load_user_settings=False)
                with self.subTest(harness=harness, enabled=enabled, resume=resume), self.session(
                        harness, cwd=workspace, home=self.home / harness, instructions="explicit-marker",
                        resume=session if resume else None, **opts) as session:
                    self.reply(self.request(), self.done_reply(harness))
                    self.terminal()
                    if harness == "codex" and resume:
                        self.assertIn("previously provided AGENTS.md instructions no longer apply", str(self.body))
                    else:
                        self.assertEqual("project-marker" in str(self.body), enabled)
                    self.assertIn("explicit-marker", str(self.body))
                    if harness == "antigravity":
                        self.assertEqual("ambient-marker" in str(self.body), enabled)
                        tools = [d for t in self.body["tools"] for d in t["functionDeclarations"]]
                    elif harness == "codex":
                        tools = [d for t in self.body["input"][0]["tools"] for d in t["tools"]]
                        python = next(t for t in tools if t["name"] == "python")
                        self.assertEqual("tools.web__run(" in python["description"], enabled)
                    else:
                        tools = self.body["tools"]
                    names = {t["name"] for t in tools}
                    self.assertIn("python", names)
                    self.assertIn(dict(pi="bash", claude="Bash", codex="exec_command",
                                       antigravity="run_command")[harness], names)
                    for name in dict(pi=[], claude=["TaskStop"], codex=["update_plan", "job_start",
                            "job_kill", "job_wait"], antigravity=["manage_task", "schedule", "search_web"])[harness]:
                        self.assertEqual(name in names, enabled, name)
                        if not enabled:
                            self.assertNotIn("tools." + name + "(", str(tools))

    def test_user_settings_independent_of_project(self):
        workspace = self.home / "project"
        workspace.mkdir()
        (workspace / "AGENTS.md").write_text("from-project")
        for harness in MODELS:
            home = self.home / harness
            home.mkdir()
            (home / "AGENTS.md").write_text("from-home")
            defaults = home / "defaults.json"
            for enabled in (True, False):
                defaults.write_text("{}" if enabled else "not json")
                if not enabled:
                    (home / "mcp.json").write_text("not json")
                with self.subTest(harness=harness, enabled=enabled), self.session(
                        harness, cwd=workspace, home=home, load_user_settings=enabled):
                    self.reply(self.request(), self.done_reply(harness))
                    self.terminal()
                    self.assertIn("from-project", str(self.body))
                    if not enabled:
                        self.assertNotIn("from-home", str(self.body))
                    elif harness == "claude":
                        self.assertIn("from-home", str(self.body))

    def test_no_subagents_on_resume(self):
        for harness in ("claude", "codex", "antigravity"):
            session = None
            for disabled in (False, True):
                with self.subTest(harness=harness, disabled=disabled), self.session(harness, resume=session, no_subagents=disabled) as session:
                    self.reply(self.request(), self.done_reply(harness))
                    self.terminal()
                    tools = self.body["input"][0]["tools"] if harness == "codex" else self.body["tools"]
                    self.assertEqual("spawn_agent" in str(tools), not disabled)

    def test_resume_compacted_gap(self):
        data = random.Random(33).randbytes(16000).hex()
        with self.session(compact=True) as session:
            for index in range(2):
                command = "printf " + data[:600] + (" #" + data if index else "")
                self.reply(self.request(), responses(tool="bash", call_id=f"b{index}", command=command))
            self.reply(self.request(), responses())
            self.terminal()
            self.reply(self.request(), responses(text="gap summary"))
            self.assertTrue(json.loads(self.line()))
        rows = self.gate_rows()
        ids = {row[0] for row in rows}
        self.assertTrue(any(i - 1 not in ids and body[:1] in (b"D", b"E") for i, body, _, _ in rows))
        with self.session(resume=session, prompt="after gap"):
            self.reply(self.request(), responses())
            self.assertIn("gap summary", str(self.body["input"]))
            self.terminal()

    def test_pi_auto_compaction(self):
        for case in ("completed", "incomplete", "empty", "expanded", "cancelled"):
            with self.subTest(case=case), self.session(compaction_trigger=17000, prompt="ORIGINAL-HISTORY" + "history" * 2000,
                                                       followups=["earlier", "more", "continue"], settle_after=2):
                for _ in range(2):
                    self.reply(self.request(), responses(usage=dict(input_tokens=20000, output_tokens=2)))
                    self.terminal()
                    self.event_payload("model.call.completed")
                (turn, body), (request, _) = self.turn_and_summary("context summarization assistant")
                self.assertIn("ORIGINAL-HISTORY", str(body["input"]))
                if case == "cancelled":
                    self.interrupt()
                    self.assertEqual(self.terminal("run.failed")["status"], "cancelled")
                else:
                    self.reply(turn, sse(dict(type="response.output_text.delta", delta="answer")) +
                               responses(text="answer", usage=dict(input_tokens=12, output_tokens=3)))
                    self.assertEqual(self.terminal()["usage"]["total_tokens"], 15)
                    self.assertEqual(self.event_payload("assistant.delta")["text"], "answer")
                    self.event_payload("model.call.completed")
                summary = {"empty": "", "expanded": "EXPANDED" * 2400}.get(case, "prior summary")
                status = "incomplete" if case == "incomplete" else "completed"
                self.reply(request, sse(
                    dict(type="response.output_text.delta", delta=summary),
                    dict(type="response.completed", response=dict(id="r", status=status,
                         usage=dict(input_tokens=17, output_tokens=9)))))
                installed = case in ("completed", "cancelled")
                compact = self.settled("installed" if installed else "failed")
                self.assertEqual(compact["usage"]["exact"]["input_tokens"], 17)
                self.assertEqual(compact["usage"]["exact"]["output_tokens"], 9)
                self.reply(self.request(), responses())
                history = self.pi_history()
                self.assertEqual("ORIGINAL-HISTORY" in str(history), not installed)
                if installed:
                    self.assertIn(summary, compact["content"]["summary"])
                    self.assertIn(summary, history[0][1])
                self.assertIn(("user", "more"), history)
                self.assertEqual(("assistant", "answer") in history, case != "cancelled")
                self.assertEqual(history[-1], ("user", "continue"))
                self.terminal()

    def test_claude_auto_compaction(self):
        with self.session("claude", compaction_trigger=17000, followups=["second prompt", "third prompt"], settle_after=1):
            self.reply(self.request(), message("prior", input_tokens=20000))
            self.terminal()
            (turn, _), (request, _) = self.turn_and_summary("{'type': 'summarize'}")
            self.reply(turn, message("answer beside the summary"))
            self.terminal()
            self.reply(request, message("no server compaction"))
            self.reply(self.request(turn=False), message("prior summary"))
            compact = self.settled()
            self.assertEqual(compact["content"]["summary"], "prior summary")
            self.assertEqual(compact["usage"]["exact"]["input_tokens"], 20)
            self.assertEqual(compact["usage"]["exact"]["output_tokens"], 4)
            self.reply(self.request(), message("done"))
            for text in ("prior summary", "second prompt", "answer beside the summary", "third prompt"):
                self.assertIn(text, str(self.body["messages"]))
            self.terminal()

    def test_antigravity_compaction_settings(self):
        for setting in ("compaction_trigger", "context_window"):
            with self.subTest(setting=setting), self.session("antigravity", followups=["second prompt", "third prompt"], settle_after=1,
                                                             **{setting: 50000}):
                self.reply(self.request(), gemini(dict(text="prior"), promptTokenCount=50001))
                self.terminal()
                if setting == "compaction_trigger":
                    (turn, body), (request, _) = self.turn_and_summary("continuation summary")
                    self.assertIn("prior", str(body["contents"]))
                    self.reply(turn, gemini(dict(text="second answer")))
                    self.terminal()
                    self.reply(request, gemini(dict(text="prior summary")))
                else:
                    self.reply(self.request(), gemini(dict(text="prior summary")))
                    self.assertIn("continuation summary", str(self.body["contents"]))
                    self.reply(self.request(), gemini(dict(text="second answer")))
                    self.assertIn("prior summary", str(self.body["contents"]))
                    self.terminal()
                self.assertEqual(self.settled()["content"]["summary"], "prior summary")
                self.reply(self.request(), gemini(dict(text="done")))
                for text in ("prior summary", "second prompt", "second answer", "third prompt"):
                    self.assertIn(text, str(self.body["contents"]))
                self.terminal()

    def test_pi_fork(self):
        with self.session(prompt="remember fork source", fork=True) as session:
            self.reply(self.request(), responses())
            self.terminal()
            fork = self.fork_result()["Ok"]
            self.assertNotEqual(fork, session)
        with self.session(resume=fork, prompt="follow up"):
            self.reply(self.request(), responses())
            self.assertIn("remember fork source", str(self.body["input"]))
            self.assertIn("done", str(self.body["input"]))
            self.terminal()

    def test_cancelled_steer_does_not_leak(self):
        with self.session(interrupt={"steer_and_cancel": "cancelled instruction"}, followups=["independent"]):
            with self.request():
                self.interrupt()
                self.assertEqual(self.terminal("run.failed")["status"], "cancelled")
                self.assertFalse(any(e["type"] == "run.steered" for e in self.events))
            self.reply(self.request(), responses())
            self.assertNotIn("cancelled instruction", str(self.body["input"]))
            self.terminal()
            self.assertFalse(any(e.get("type") == "run.steered" for e in self.events))

    def test_claude_steer_and_cancel(self):
        for cancel in (True, False):
            action = {"steer_and_cancel" if cancel else "steer": "next instruction"}
            with self.subTest(cancel=cancel), self.session("claude", interrupt=action):
                held = self.request()
                self.interrupt()
                if cancel:
                    with held:
                        self.assertEqual(self.terminal("run.failed")["status"], "cancelled")
                else:
                    self.reply(held, message("response"))
                    self.reply(self.request(), message("done"))
                    self.assertIn("next instruction", str(self.body["messages"]))
                    self.terminal()
                self.assertEqual([e["payload"]["message_id"] for e in self.events if e["type"] == "run.steered"],
                                 [] if cancel else ["steer"])

    def pi_continuations(self, sessions):
        histories = {}
        for source, session in sessions.items():
            with self.subTest(source=source), self.session(resume=session, prompt="follow-up"):
                self.reply(self.request(), responses())
                histories[source] = self.pi_history()
                self.terminal()
        return histories

    def test_pi_fork_after_cancelled_turn_continues_like_its_parent(self):
        with self.session(prompt="kept input", followups=["cancelled input"], fork=True) as session:
            self.reply(self.request(), responses())
            self.terminal()
            with self.request():
                self.interrupt()
                self.terminal("run.failed")
            live = self.fork_result()["Ok"]
        with self.session(resume=session, turns=0, fork=True):
            reopened = self.fork_result()["Ok"]
        histories = self.pi_continuations(dict(parent=session, live=live, reopened=reopened))
        self.assertEqual(histories["parent"], [("user", "kept input"), ("assistant", "done"),
                                               ("user", "cancelled input"), ("user", "follow-up")])
        self.assertEqual(histories["live"], histories["parent"])
        self.assertEqual(histories["reopened"], histories["parent"])

    def test_pi_fork_after_cancelled_tool_round_continues_like_its_parent(self):
        with self.session(fork=True) as session:
            self.reply(self.request(), responses("print(911*1000-61)"))
            with self.request():
                self.assert_python_output()
                self.interrupt()
                self.terminal("run.failed")
            live = self.fork_result()["Ok"]
        with self.session(resume=session, turns=0, fork=True):
            reopened = self.fork_result()["Ok"]
        histories = self.pi_continuations(dict(parent=session, live=live, reopened=reopened))
        self.assertEqual(histories["parent"][0], ("user", "first"))
        self.assertEqual(histories["parent"][-1], ("user", "follow-up"))
        self.assertEqual(histories["live"], histories["parent"])
        self.assertEqual(histories["reopened"], histories["parent"])

    def test_pi_python_reopen(self):
        with self.session(retire=False) as session:
            self.reply(self.request(), responses("x = 910939; print(x)"))
            self.reply(self.request(), responses())
            self.assert_python_output()
            self.terminal()
        lease = self.home / "pyrepl" / f"{session}.lease"
        self.assertTrue(lease.exists())
        with self.session(resume=session, prompt="follow up"):
            self.reply(self.request(), responses("print(x + 1)", call_id="py2"))
            self.assert_python_output()
            self.reply(self.request(), responses())
            self.assertIn("910940", self.body["input"][-1]["output"])
            self.terminal()
        self.assertFalse(lease.exists())

    def test_native_python_policy_and_nested_calls(self):
        (self.home / "proof.txt").write_text("bridge proof")
        with self.session("claude", pass_env=[("SAMPLE", "abcde")]) as session:
            first = self.request()
            names = {t["name"] for t in self.body["tools"]}
            self.assertIn("python", names)
            self.assertTrue(names.isdisjoint({"exec", "wait", "djs"}))
            denied = "import os\nx = 41\ntools.Bash(command='echo blocked-probe')"
            allowed = "print(x + 1, os.environ['SAMPLE'])\nprint(tools.Read(file_path=os.path.abspath('proof.txt')))"
            self.reply(first, message("", tool="python", bash=python_args(denied)))
            self.reply(self.request(), message("", tool="python", bash=python_args(allowed)))
            self.reply(self.request(), message("done"))
            self.terminal()
            self.assertTrue((self.home / "pyrepl" / f"{session}.lease").is_file())
            self.assertNotIn("abcde", json.dumps(self.events))
            failed, completed = [e["payload"] for e in self.events if e["type"] == "tool.result"
                                 and e["payload"]["tool"] == "python"]
            self.assertEqual(failed["status"], "failed")
            self.assertIn("probe refused", str(failed["result"]))
            self.assertEqual(completed["status"], "completed")
            self.assertIn("42 [REDACTED]", str(completed["result"]))
            self.assertIn("bridge proof", str(completed["result"]))
            for kind in ["tool.call", "tool.result"]:
                self.assertEqual(self.event_payload(kind, "Read")["parent_call_id"], completed["call_id"])

    def shell_cap(self, hand):
        fifo = self.home / 'input'
        pid = self.home / 'pid'
        os.mkfifo(fifo)
        command = f'echo $$ > {shlex.quote(str(pid))}; exec cat {shlex.quote(str(fifo))}'
        settings = dict(shell_commands='foreground', tool_timeout_max_ms=3000,
                        tool_timeout_error='local shell limit')
        if hand:
            settings['hand'] = settings | dict(tool_timeout_error='hand shell limit')
        with self.session('antigravity', **settings):
            conn = self.request()
            args = dict(CommandLine=command)
            started = time.monotonic()
            self.reply(conn, gemini(dict(functionCall=dict(name='run_command', args=args))))
            conn = self.request()
            elapsed = time.monotonic() - started
            result = self.body['contents'][-1]['parts'][0]['functionResponse']['response']
            self.assertIn('error', result)
            expected = 'hand shell limit' if hand else 'local shell limit'
            self.assertEqual(result['error'].count(expected), 1, result)
            self.assertGreaterEqual(elapsed, settings['tool_timeout_max_ms'] / 1000)
            with self.assertRaises(ProcessLookupError):
                os.kill(int(pid.read_text()), 0)
            self.reply(conn, self.done_reply('antigravity'))
            self.terminal()

    def test_antigravity_shell_cap(self):
        self.shell_cap(False)

    def test_antigravity_shell_hand_cap(self):
        self.shell_cap(True)

    def shell_contract(self, background):
        self.reply(self.request(), self.done_reply('antigravity'))
        self.terminal()
        command = next(d for t in self.body['tools'] for d in t['functionDeclarations']
                       if d['name'] == 'run_command')
        for key in ('WaitMsBeforeAsync', 'IsDaemon'):
            self.assertEqual(key in command['parametersJsonSchema']['properties'], background, key)
            if not background:
                self.assertFalse(key in str(self.body), key)
        self.assertEqual('WaitMsBeforeAsync' in command['parametersJsonSchema']['required'], background)
        self.assertEqual('notify you when they finish' in command['description'], background)
        self.assertEqual('<messaging>' in str(self.body['systemInstruction']), background)

    def test_antigravity_shell_default(self):
        with self.session('antigravity'):
            self.shell_contract(True)

    def test_antigravity_shell_foreground(self):
        with self.session('antigravity', shell_commands='foreground', disable_background_tasks_tool=True, turns=3):
            with self.subTest(declaration="foreground"):
                self.shell_contract(False)
            for key, value in [('IsDaemon', True), ('WaitMsBeforeAsync', 500)]:
                with self.subTest(key=key):
                    args = dict(CommandLine='true')
                    args[key] = value
                    result = self.tool_round('antigravity', 'run_command', args)
                    self.assertIn('not allowed', result)
                    self.assertIn(key, result)


    def test_committed_steer_survives_reopen(self):
        with self.session(interrupt={"steer": "committed instruction"}) as session:
            held = self.request()
            self.interrupt()
            self.reply(held, responses())
            self.reply(self.request(), responses())
            self.assertIn("committed instruction", str(self.body["input"]))
            self.terminal()
            self.assertEqual(self.event_payload("run.steered")["message_id"], "steer")
        with self.session(resume=session, prompt="next", interrupt={"steer": "current instruction"}):
            held = self.request()
            self.assertIn("committed instruction", str(self.body["input"]))
            self.interrupt()
            self.reply(held, responses())
            self.reply(self.request(), responses())
            self.assertIn("current instruction", str(self.body["input"]))
            self.terminal()

    def test_end_after_tools_keeps_last_call(self):
        with self.session("codex", interrupt="end_after_tools"):
            self.reply(self.request(), responses(tool="update_plan", call_id="one",
                       plan=[dict(step="work", status="in_progress")]))
            held = self.request()
            self.interrupt()
            self.reply(held, responses(tool="update_plan", call_id="two",
                       plan=[dict(step="work", status="completed")]))
            self.terminal()
            self.assertEqual([e["payload"]["call_id"] for e in self.events
                              if e["type"] == "tool.result"], ["one", "two"])

    @contextlib.contextmanager
    def fail_writes(self, write="INSERT ON mws_gate"):
        with contextlib.closing(sqlite3.connect(self.home / "gates.sqlite")) as db:
            db.execute(f"CREATE TRIGGER fail_write BEFORE {write} "
                       "BEGIN SELECT RAISE(FAIL,'test write failure'); END")
            try:
                yield
            finally:
                db.execute("DROP TRIGGER fail_write")

    def test_pi_failed_steer_does_not_drop_a_tool_result(self):
        for ran_tool in (False, True):
            for followup in ("retry", "independent", "reopen"):
                with self.subTest(ran_tool=ran_tool, followup=followup):
                    more = [] if followup == "reopen" else ["first" if followup == "retry" else "independent"]
                    with self.session(interrupt={"steer": "color was rejected"}, followups=more,
                                      retry=followup == "retry") as session:
                        if ran_tool:
                            self.reply(self.request(), responses("print(928*23)"))
                        held = self.request()
                        if ran_tool:
                            self.assert_python_output("21344")
                        self.interrupt()
                        with self.fail_writes():
                            self.reply(held, responses())
                            self.commit_failure()
                            self.assertFalse(any(e["type"] == "run.steered" for e in self.events))
                        if more:
                            self.reply(self.request(), responses())
                            if ran_tool:
                                self.assert_python_output("21344")
                            else:
                                self.assertEqual(self.pi_history(), [("user", more[0])])
                            self.assertNotIn("color was rejected", str(self.body["input"]))
                            self.terminal()
                    with self.session(resume=session, prompt="after reopen"):
                        self.reply(self.request(), responses())
                        if ran_tool:
                            self.assert_python_output("21344")
                        else:
                            history = [("user", more[0]), ("assistant", "done")] if more else []
                            self.assertEqual(self.pi_history(), history + [("user", "after reopen")])
                        self.assertNotIn("color was rejected", str(self.body["input"]))
                        self.terminal()

    def test_failed_input_ack_releases_turn(self):
        with self.session(followups=["rejected", "new prompt"]):
            self.reply(self.request(), responses())
            self.terminal()
            with self.fail_writes():
                self.proc.stdin.write(b"x")
                self.assertIn("commit", json.loads(self.line()))
                self.turns_left -= 1
            self.reply(self.request(), responses())
            self.assertEqual(self.pi_history(), [("user", "first"), ("assistant", "done"), ("user", "new prompt")])
            self.terminal()

    def test_failed_summary_write_keeps_the_admitted_prompt(self):
        with self.session() as older:
            self.reply(self.request(), responses())
            self.terminal()
        with self.session(prompt="newer session"):
            self.reply(self.request(), responses())
            self.terminal()
        with contextlib.ExitStack() as failing:
            failing.enter_context(self.fail_writes("UPDATE ON mws_template"))
            with self.session(resume=older, prompt="second"):
                held = self.request()
                self.assertEqual(self.pi_history(), [("user", "first"), ("assistant", "done"), ("user", "second")])
                failing.close()
                self.reply(held, responses())
                self.terminal()

    def test_failed_final_write(self):
        for harness in ("pi", "claude", "codex"):
            with self.subTest(harness=harness):
                with self.session(harness) as session:
                    held = self.request()
                    with self.fail_writes():
                        self.reply(held, self.done_reply(harness))
                        self.commit_failure()
                        self.expected_exit = 1
                        self.finish()
                        self.assertIn(b"commit", self.diagnostics())
                with self.session(harness, resume=session, prompt="new prompt"):
                    self.reply(self.request(), self.done_reply(harness))
                    history = self.body["messages" if harness == "claude" else "input"]
                    self.assertIn("new prompt", str(history[-1]["content"]))
                    self.assertFalse(any(item.get("role") == "assistant" for item in history))
                    self.terminal()

    def test_durable_backend_fork(self):
        for harness in ("pi", "claude", "codex"):
            for case in ("clean", "rejected turn", "rejected fork"):
                with self.subTest(harness=harness, case=case):
                    answer = message if harness == "claude" else responses
                    more = ["discard-214"] if case == "rejected turn" else []
                    with self.session(harness, prompt="keep-1097", followups=more, fork=True) as parent:
                        self.reply(self.request(), answer(text="persist-9664"))
                        self.terminal()
                        if more:
                            held = self.request()
                            with self.fail_writes():
                                self.reply(held, answer(text="rejected-219"))
                                self.commit_failure()
                        before = self.gate_rows()
                        if case == "rejected fork":
                            with self.fail_writes():
                                self.assertIn("commit", self.fork_result()["Err"])
                            self.assertEqual(self.gate_rows(), before)
                            continue
                        child = self.fork_result()["Ok"]
                        self.assertNotEqual(child, parent)
                        self.assertGreater(len(self.gate_rows()), len(before))
                    children = [child]
                    if harness == "pi" and more:
                        with self.session(resume=parent, turns=0, fork=True):
                            children.append(self.fork_result()["Ok"])
                    for child in children:
                        with self.session(harness, resume=child, prompt="check-902", followups=["check-340"]):
                            for prompt in ["check-902", "check-340"]:
                                self.reply(self.request(), answer(text="done"))
                                self.terminal()
                                history = self.body["messages" if harness == "claude" else "input"]
                                self.assertIn(prompt, str(history[-1]["content"]))
                                markers = ["keep-1097", "persist-9664", "discard-214", "rejected-219"]
                                seen = [(item.get("role"), marker) for item in history
                                        for marker in markers if marker in str(item.get("content"))]
                                self.assertEqual(seen, [("user", "keep-1097"), ("assistant", "persist-9664")])

    def test_live_retry_after_failed_final_write(self):
        for harness in ("pi", "claude", "codex"):
            with self.subTest(harness=harness):
                answer = self.done_reply(harness)
                with self.session(harness, followups=["first"], retry=True) as session:
                    held = self.request()
                    with self.fail_writes():
                        self.reply(held, answer)
                        self.commit_failure()
                    self.reply(self.request(), answer)
                    history = self.body["messages" if harness == "claude" else "input"]
                    self.assertFalse(any(item.get("role") == "assistant" for item in history))
                    self.terminal()
                with self.session(harness, resume=session, prompt="check retry"):
                    self.reply(self.request(), answer)
                    history = self.body["messages" if harness == "claude" else "input"]
                    self.assertEqual(sum(item.get("role") == "assistant" for item in history), 1)
                    self.terminal()

    def test_pi_live_fold_after_compaction(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                with self.session(prompt="kept-0", followups=["kept-1"], compact=True, fork=True) as parent:
                    for _ in range(2):
                        self.reply(self.request(), responses())
                        self.terminal()
                    held = self.request()
                    self.assertIn("kept-0", str(self.body["input"]))
                    before = self.gate_rows()
                    usage = dict(input_tokens=17, output_tokens=9, input_tokens_details=dict(cached_tokens=5))
                    with self.fail_writes() if fail else contextlib.nullcontext():
                        self.reply(held, responses(text="summary-101", usage=usage))
                        result = json.loads(self.line())
                    if fail:
                        self.assertIn("commit", result["Err"])
                        self.assertEqual(self.gate_rows(), before)
                    else:
                        usage, content = result["Ok"]
                        self.assertIn("summary-101", content["summary"])
                        self.assertEqual(usage["input_tokens"], 17)
                        self.assertEqual(usage["output_tokens"], 9)
                        self.assertEqual(usage["cached_input_tokens"], 5)
                    live = self.fork_result()["Ok"]
                with self.session(resume=parent, turns=0, fork=True):
                    reopened = self.fork_result()["Ok"]
                for source in (live, reopened, parent):
                    with self.session(resume=source, prompt="check history"):
                        self.reply(self.request(), responses())
                        history = self.pi_history()
                        if fail:
                            self.assertEqual(history, [("user", "kept-0"), ("assistant", "done"), ("user", "kept-1"),
                                                       ("assistant", "done"), ("user", "check history")])
                        else:
                            self.assertIn("summary-101", history[0][1])
                            self.assertNotIn("kept-0", str(history))
                            self.assertEqual(history[-1], ("user", "check history"))
                        self.terminal()

    def test_compaction_usage(self):
        for harness in ("codex", "antigravity"):
            with self.subTest(harness=harness), self.session(harness, compact=True):
                self.reply(self.request(), self.done_reply(harness))
                self.terminal()
                if harness == "codex":
                    item = dict(type="compaction", encrypted_content="fixture")
                    usage = dict(input_tokens=13, input_tokens_details=dict(cached_tokens=4),
                                 output_tokens=9, total_tokens=22)
                    answer = sse(dict(type="response.output_item.done", item=item),
                                 dict(type="response.completed", response=dict(id="resp_1",
                                      status="completed", output=[item], usage=usage)))
                else:
                    answer = gemini(dict(text="summary"), promptTokenCount=13, cachedContentTokenCount=4,
                                    candidatesTokenCount=9, totalTokenCount=22)
                self.reply(self.request(), answer)
                usage, content = json.loads(self.line())["Ok"]
                self.assertEqual(usage["input_tokens"], 13)
                self.assertEqual(usage["output_tokens"], 9)
                self.assertEqual(usage["cached_input_tokens"], 4)
                self.assertEqual(usage["cache_write_input_tokens"], 0)
                if harness == "codex":
                    self.assertIsNotNone(usage["estimated_cost"])
                else:
                    self.assertEqual(content["summary"], "summary")

    def test_claude_compaction(self):
        with self.session("claude", prompt="remember compact source", compact=True) as session:
            self.reply(self.request(), message("prior reply"))
            self.terminal()
            self.reply(self.request(), message("verified conversation summary"))
            self.assertIn("remember compact source", str(self.body["messages"]))
            calls = 1
            while self.proxy in select.select([self.proxy, self.proc.stdout], [], [], 10)[0]:
                self.reply(self.request(), message("<summary>verified conversation summary</summary>"))
                calls += 1
            usage, content = json.loads(self.line())["Ok"]
            self.assertIn("verified conversation summary", content["summary"])
            self.assertEqual(usage["input_tokens"], 10 * calls)
            self.assertEqual(usage["output_tokens"], 2 * calls)
            self.assertEqual(usage["cached_input_tokens"], 0)
            self.assertEqual(usage["cache_write_input_tokens"], 0)
            self.assertIsNotNone(usage["estimated_cost"])
        with self.session("claude", resume=session, prompt="next"):
            self.reply(self.request(), message("done"))
            self.assertIn("verified conversation summary", str(self.body["messages"]))
            self.terminal()

    def test_codex_compaction_content(self):
        for auto in (True, False):
            for encrypted in (True, False):
                with self.subTest(auto=auto, encrypted=encrypted), self.session(
                        "codex", compact=not auto, turns=2 if auto else 1, settle_after=0 if auto else None):
                    if auto:
                        self.reply(self.request(), responses(tool="update_plan",
                                   plan=[dict(step="work", status="in_progress")],
                                   usage=dict(input_tokens=460000, output_tokens=1, total_tokens=460001)))
                        (turn, _), (conn, self.body) = self.turn_and_summary("compaction_trigger")
                        self.reply(turn, responses(text="answer beside the summary"))
                        self.terminal()
                    else:
                        self.reply(self.request(), responses())
                        self.terminal()
                        conn = self.request()
                    self.assertEqual(self.body["input"][-1]["type"], "compaction_trigger")
                    self.assert_codex_tool_exposure()
                    if encrypted:
                        item = dict(type="compaction", encrypted_content="opaque-fixture")
                        answer = sse(dict(type="response.output_item.done", item=item),
                                     dict(type="response.completed", response=dict(
                                         id="resp_1", status="completed", output=[item])))
                    else:
                        self.reply(conn, '{"error":{"message":"not supported"}}', 400)
                        conn = self.request(turn=False)
                        parts = ["local ", "summary"] if auto else ["(no summary available)"]
                        item = dict(type="message", role="assistant",
                                    content=[dict(type="output_text", text=t) for t in parts])
                        answer = sse(dict(type="response.completed", response=dict(id="r", output=[item])))
                    self.reply(conn, answer)
                    if auto:
                        compact = self.settled()["content"]
                        self.reply(self.request(), responses())
                        for text in ("opaque-fixture" if encrypted else "local summary",
                                     "answer beside the summary", "follow up 1"):
                            self.assertIn(text, str(self.body["input"]))
                        self.terminal()
                    else:
                        _, compact = json.loads(self.line())["Ok"]
                    if encrypted:
                        self.assertNotIn("summary", compact)
                        self.assertEqual(compact["encrypted_compaction"], dict(
                            type="encrypted_compaction", provider="openai", byte_len=len(b"opaque-fixture")))
                        self.assertNotIn("opaque-fixture", json.dumps(compact))
                    else:
                        self.assertEqual(compact["summary"], "".join(parts))
                        self.assertNotIn("encrypted_compaction", compact)

    def test_manual_compaction_noop(self):
        for harness in ("pi", "antigravity"):
            with self.subTest(harness=harness), self.session(harness, turns=0, compact=True):
                self.assertIsNone(json.loads(self.line())["Ok"])

    def test_antigravity_resume_and_fork_keep_the_earlier_turn(self):
        model = "gemini-3-pro-high"
        session = None
        for turn in ("new", "resume", "fork"):
            with self.subTest(turn=turn):
                with self.session("antigravity", model=model, resume=session, prompt=turn) as session:
                    self.reply(self.request(), self.done_reply("antigravity"))
                    self.terminal()
                    self.assertEqual(self.requested_model, model)
                if turn == "fork":
                    self.assertTrue(any("<USER_REQUEST>\nresume" in part.get("text", "")
                                        for content in self.body["contents"] for part in content["parts"]))
                if turn == "resume":
                    with self.session("antigravity", model=model, resume=session, turns=0, fork=True):
                        session = self.fork_result()["Ok"]

    def open_refusal(self, harness, *, model=None, auth_mode=None, cache_ttl=None):
        home = self.home / f"refuse-{uuid.uuid4().hex}"
        home.mkdir()
        config = dict(
            home=str(home), harness=harness, model=model or MODELS[harness], endpoint=self.url,
            worker=shutil.which(os.environ.get("NANOCODE_PYREPL_BIN", "pyrepl")), settings={},
            resume=None, tier=None, thinking=None, auth_mode=auth_mode, cache_ttl=cache_ttl,
            prompts=[], retire=True, pass_env=[], hand=None, mcp=None, fork=False, compact=False,
            compaction_trigger=None, context_window=None, instructions=None, interrupt="cancel",
        )
        case = home / "case.json"
        case.write_text(json.dumps(config))
        env = self.env | dict(HTTPS_PROXY=self.url.removesuffix("/v1"), SSL_CERT_FILE=str(self.cert))
        proc = subprocess.run(
            [SCENARIO, case], cwd=self.home, env=env, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=15,
        )
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertEqual(proc.stdout, "")
        return proc.stderr

    def test_codex_cache_ttl_12h(self):
        with self.session("codex", auth_mode="api-key", cache_ttl="12h", retire=False) as session:
            first = self.request()
            self.assertEqual(self.body.get("prompt_cache_options"), dict(ttl="12h"))
            self.assertNotIn("prompt_cache_retention", self.body)
            self.reply(first, '{"error":{"message":"transient"}}', 500)
            retry = self.request()
            self.assertEqual(self.body.get("prompt_cache_options"), dict(ttl="12h"))
            self.assertNotIn("prompt_cache_retention", self.body)
            self.reply(retry, responses())
            self.terminal()
        with self.session("codex", auth_mode="api-key", resume=session, prompt="after reopen"):
            reopened = self.request()
            self.assertEqual(self.body.get("prompt_cache_options"), dict(ttl="12h"))
            self.assertNotIn("prompt_cache_retention", self.body)
            self.reply(reopened, responses())
            self.terminal()

    def test_codex_cache_ttl_omitted(self):
        with self.session("codex", auth_mode="api-key"):
            conn = self.request()
            self.assertNotIn("prompt_cache_options", self.body)
            self.assertNotIn("prompt_cache_retention", self.body)
            self.reply(conn, responses())
            self.terminal()

    def test_cache_ttl_open_refusals(self):
        cases = [
            ("codex", None, "plan", "12h", "requires OpenAI API-key authentication"),
            ("codex", None, "api-key", "1h", "supported cache TTLs: 30m, 12h"),
            ("codex", "kimi-k3", "plan", "12h", "cache TTL is not supported for this model"),
            ("codex", "gpt-daybreak-blue-latest", "api-key", "12h", "cache TTL is not supported for this model"),
            ("pi", None, "api-key", "1h", "cache TTL is not supported for this model"),
            ("antigravity", None, "plan", "1h", "cache TTL is not supported for this model"),
            ("claude", None, "api-key", "12h", "supported cache TTLs: 5m, 1h"),
        ]
        for harness, model, auth_mode, cache_ttl, expected in cases:
            with self.subTest(harness=harness, model=model, auth_mode=auth_mode, cache_ttl=cache_ttl):
                stderr = self.open_refusal(harness, model=model, auth_mode=auth_mode, cache_ttl=cache_ttl)
                self.assertIn(expected, stderr)

    def test_claude_cache_ttl_wire_unchanged(self):
        for cache_ttl, expected in [
            (None, dict(type="ephemeral", ttl="1h")),
            ("1h", dict(type="ephemeral", ttl="1h")),
            ("5m", dict(type="ephemeral")),
        ]:
            with self.subTest(cache_ttl=cache_ttl), self.session("claude", cache_ttl=cache_ttl):
                conn = self.request()
                self.assertEqual(self.body.get("cache_control"), expected)
                self.assertNotIn("prompt_cache_options", self.body)
                self.reply(conn, message("done"))
                self.terminal()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=unittest.defaultTestLoader.getTestCaseNames(Embedded))
    args = parser.parse_args()
    names = unittest.defaultTestLoader.getTestCaseNames(Embedded)
    if args.case:
        names = [args.case]
    suite = unittest.TestSuite(Embedded(name) for name in names)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(not outcome.wasSuccessful())
