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


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "nanocode-sim"))
from agy_shell import ShellCommands

BINARY = Path(sys.argv.pop(1)).resolve()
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


def responses(code=None, *, text="done", tool="python", call_id="py1", usage=None, **arguments):
    if code is not None:
        arguments["code"] = code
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


class RpcCase(unittest.TestCase):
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
    def rpc(self, *args, home=None, **env):
        with tempfile.TemporaryFile() as stderr, subprocess.Popen(
                [BINARY, *args, "rpc", "--home", home or self.home], env=self.env | env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, bufsize=0) as rpc:
            self.proc = rpc
            self.expected_exits = [0]
            self.events = []
            self.pending = b""
            try:
                yield
                rpc.stdin.close()
                self.assertIn(rpc.wait(timeout=10), self.expected_exits)
            finally:
                if rpc.poll() is None:
                    rpc.kill()
                    rpc.wait(timeout=10)
                stderr.seek(0)
                self.stderr = stderr.read()

    def read_until(self, predicate):
        while True:
            while b"\n" not in self.pending:
                self.assertTrue(select.select([self.proc.stdout], [], [], 15)[0], self.events[-2:])
                data = self.proc.stdout.read(65536)
                self.assertTrue(data, self.events[-2:])
                self.pending += data
            line, self.pending = self.pending.split(b"\n", 1)
            event = json.loads(line)
            self.events.append(event)
            if predicate(event):
                return event

    def send(self, method, **params):
        self.request_id = params.pop("rpc_id", None) or uuid.uuid4().hex
        self.proc.stdin.write((json.dumps(dict(id=self.request_id, method=method, params=params)) + "\n").encode())

    def call(self, method, ok=True, **params):
        self.send(method, **params)
        event = self.read_until(lambda e: e.get("id") == self.request_id)
        self.assertEqual(event["ok"], ok, event)
        return event.get("result") if ok else event["error"]

    def open(self, harness="pi", **params):
        if harness == "pi":
            params.setdefault("provider", "openai")
            params.setdefault("base_url", self.url)
        return self.call("session.open", cwd=str(self.home), harness=harness,
                         model=MODELS[harness], **params)["session_id"]

    def start(self, prompt="first", **params):
        result = self.call("turn.start", prompt=prompt, **params)
        self.assertTrue(result["accepted"])
        return result["turn_id"]

    def terminal(self, kind="run.completed"):
        event = self.read_until(lambda e: e.get("type") in ("run.failed", "run.completed"))
        self.assertEqual(event["type"], kind, event)
        return event["payload"]

    def request(self):
        conn, _ = self.listener.accept()
        self.addCleanup(conn.close)
        conn.settimeout(10)
        with conn.makefile("rb") as reader:
            request_line = reader.readline()
            if not request_line:
                return self.request()
            self.path = request_line.decode().split()[1]
            self.headers = http.client.parse_headers(reader)
            if self.path.endswith("/models"):
                self.reply(conn, '{"data":[]}')
                return self.request()
            data = reader.read(int(self.headers["Content-Length"]))
            if self.headers.get("Content-Encoding") == "gzip":
                data = gzip.decompress(data)
            self.body = json.loads(data)
        return conn

    def reply(self, conn, text, status=200, headers=""):
        body = text.encode()
        mime = "text/event-stream" if status == 200 else "application/json"
        with conn:
            conn.sendall((f"HTTP/1.1 {status} Response\r\nContent-Type: {mime}\r\n"
                          f"{headers}Connection: close\r\nContent-Length: {len(body)}\r\n\r\n").encode() + body)


class Session(ShellCommands, RpcCase):
    gemini = staticmethod(gemini)

    def configured_hand(self, env, settings):
        token = dict(NANOCODE_RUNNER_TOKEN="loopback-binding")
        env.update(token)
        hand = subprocess.Popen([BINARY, "hand", "--listen", "127.0.0.1:0", "--name", "fixture",
                                 "--session-settings-stdin"], cwd=self.home, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, text=True,
                                env=self.env | token)
        self.addCleanup(hand.stdout.close)
        self.addCleanup(hand.wait, timeout=10)
        self.addCleanup(hand.kill)
        with hand.stdin:
            json.dump(settings, hand.stdin)
        self.assertTrue(select.select([hand.stdout], [], [], 10)[0])
        endpoint = json.loads(hand.stdout.readline())["endpoint"]
        return dict(runner_connect=endpoint, runner_name="fixture", runner_mode="replace",
                    runner_call_timeout_ms=settings["tool_timeout_max_ms"] + 60000)

    def test_root_auth(self):
        for mode in ["api-key", "plan"]:
            for args, env in [(("--auth-mode", mode), {}), ((), {"NANOCODE_AUTH_MODE": mode})]:
                with self.subTest(mode=mode, env=env), self.rpc(*args, **env):
                    params = dict(cwd=str(self.home), harness="claude", model=MODELS["claude"])
                    self.assertIn(mode, self.call("session.open", False, **params))
                    self.assertIn("conflict", self.call("session.open", False, **params, auth_mode="auto"))

    def test_root_redacts_error_before_open(self):
        with self.rpc("--pass-env", "VALUE", VALUE="four"):
            error = self.call("session.open", False, cwd=str(self.home), harness="four", model="fixture")
            self.assertNotIn("four", error)
            self.assertIn("[REDACTED]", error)

    def test_root_account_and_hook(self):
        with self.rpc("--account", "work", "--pre-tool-hook", "/hook"):
            params = dict(cwd=str(self.home), harness="claude", model=MODELS["claude"])
            for override in [dict(account="default"), dict(pre_tool_hook="/other")]:
                self.assertIn("conflict", self.call("session.open", False, **params, **override))
            self.assertIn("work", self.call("session.open", False, **params))

    def test_cell_settings(self):
        for name in ("NANOCODE_CELL_MEMORY", "NANOCODE_CELL_INTERRUPT_CHECKS"):
            with self.subTest(name=name):
                p = subprocess.run([BINARY, "rpc"], input=b"", capture_output=True,
                                   env=self.env | {name: "100"}, timeout=10)
                self.assertNotEqual(p.returncode, 0)
                self.assertIn(name.encode(), p.stderr)

    def test_resume_and_archive(self):
        with self.rpc(OPENAI_API_KEY="fixture"):
            missing = self.call("session.open", False, harness="pi", model=MODELS["pi"],
                                cwd=str(self.home), resume_session_id="unknown")
            self.assertEqual(missing, {"code": "session_not_found", "message": "session not found: unknown"})
            other = self.open()
            self.start("unrelated")
            self.reply(self.request(), responses())
            self.terminal()
        with self.rpc(OPENAI_API_KEY="fixture"):
            session = self.open()
            self.start("prior prompt")
            self.reply(self.request(), responses(text="prior answer"))
            self.terminal()
        bundle = self.home / "session.bundle"

        def database():
            return {p: p.read_bytes() for p in self.home.glob("gates.sqlite*")}

        before = database()
        subprocess.run([BINARY, "log", "export", "--home", self.home, "--session", session,
                        "--out", bundle], env=self.env, check=True)
        self.assertEqual(database(), before)
        self.home = self.home / "restored"
        restore = [BINARY, "log", "import", "--home", self.home, bundle]
        for _ in range(2):
            subprocess.run(restore, env=self.env, check=True)
        with self.rpc(OPENAI_API_KEY="fixture"):
            self.call("session.open", False, harness="pi", model=MODELS["pi"],
                      cwd=str(self.home), resume_session_id=other)
            self.assertEqual(self.open(resume_session_id=session), session)
            self.start("continue")
            self.reply(self.request(), responses())
            self.assertEqual(self.pi_history()[:3], [("user", "prior prompt"), ("assistant", "prior answer"),
                                                 ("user", "continue")])
            self.terminal()
        rows = self.gate_rows()
        self.assertNotEqual(subprocess.run(restore, env=self.env, capture_output=True).returncode, 0)
        self.assertEqual(self.gate_rows(), rows)

    def test_missing_resume_is_read_only(self):
        def refuse(home, session):
            with self.rpc(home=home, OPENAI_API_KEY="fixture"):
                error = self.call("session.open", False, harness="pi", model=MODELS["pi"],
                                  cwd=str(self.home), resume_session_id=session)
                self.assertEqual(error["code"], "session_not_found")

        cold = self.home / "cold"
        refuse(cold, "missing")
        self.assertFalse(cold.exists())
        path, session = self.wal_log()
        with contextlib.closing(sqlite3.connect(path, isolation_level=None)) as db:
            self.assertEqual(db.execute("PRAGMA journal_mode=DELETE").fetchone(), ("delete",))
            db.execute("UPDATE mws_root SET id='different' WHERE id=?", (session,))
        for legacy in (False, True):
            if legacy:
                with contextlib.closing(sqlite3.connect(path)) as db:
                    db.execute("ALTER TABLE mws_gate DROP COLUMN root")
            before = path.read_bytes()
            refuse(self.home, session)
            self.assertEqual(path.read_bytes(), before)
            self.assertFalse(list(self.home.glob("gates.sqlite-*")))
            with contextlib.closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("PRAGMA journal_mode").fetchone(), ("delete",))

    def test_archive_rejects_source_aliases(self):
        path, session = self.wal_log()
        original = path.read_bytes()
        alias = self.home / "alias"
        alias.mkdir()
        (alias / path.name).symlink_to(path)
        cases = [(self.home, "GATES.SQLITE" + suffix) for suffix in ("", "-WAL", "-SHM", "-JOURNAL")]
        for home, name in cases + [(alias, "gates.sqlite-journal")]:
            with self.subTest(home=home, name=name):
                out = self.home / name
                result = subprocess.run([BINARY, "log", "export", "--home", home, "--session", session,
                                         "--out", out], env=self.env, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(path.read_bytes(), original)
                self.assertFalse(list(self.home.glob("gates.sqlite-*")))

    def test_archive_compacted_gap(self):
        data = random.Random(33).randbytes(16000).hex()
        with self.rpc(OPENAI_API_KEY="fixture"):
            session = self.open()
            self.start()
            for index in range(2):
                command = "printf " + data[:600] + (" #" + data if index else "")
                self.reply(self.request(), responses(tool="bash", call_id=f"b{index}", command=command))
            self.reply(self.request(), responses())
            self.terminal()
            self.send("session.compact")
            self.reply(self.request(), responses(text="gap summary"))
            self.assertTrue(self.read_until(lambda e: e.get("id") == self.request_id)["ok"])
        rows = self.gate_rows()
        ids = {row[0] for row in rows}
        self.assertTrue(any(i - 1 not in ids and body[:1] in (b"D", b"E") for i, body, _, _ in rows))
        archive = self.home / "archive"
        subprocess.run([BINARY, "log", "export", "--home", self.home, "--session", session,
                        "--out", archive], env=self.env, check=True)
        self.home = self.home / "restore"
        subprocess.run([BINARY, "log", "import", "--home", self.home, archive], env=self.env, check=True)
        self.assertEqual(self.gate_rows(), rows)
        with self.rpc(OPENAI_API_KEY="fixture"):
            self.open(resume_session_id=session)
            self.start("after gap")
            self.reply(self.request(), responses())
            self.assertIn("gap summary", str(self.body["input"]))
            self.terminal()

    def test_strict_routes(self):
        with self.rpc(OPENAI_API_KEY="fixture", ANTHROPIC_API_KEY="fixture"):
            for harness in MODELS:
                params = dict(harness=harness, model=MODELS[harness], cwd=str(self.home))
                if harness == "antigravity":
                    self.assertIn("api-key", self.call("session.open", False, **params, auth_mode="api-key"))
                elif harness == "pi":
                    self.assertIn("plan", self.call("session.open", False, **params, auth_mode="plan"))
                else:
                    self.assertIn("base_url", self.call("session.open", False, **params,
                                                      auth_mode="api-key", base_url=self.url))

    def test_pi_endpoints(self):
        for provider, explicit in [("openrouter", True), ("sparks", True), ("google", True),
                                   ("openrouter", False), ("google", False)]:
            with self.subTest(provider=provider, explicit=explicit), self.rpc(OPENROUTER_API_KEY="router-fixture",
                    OPENROUTER_BASE_URL=self.url + "/openrouter", GEMINI_BASE_URL=self.url + "/google",
                    SPARKS_API_KEY="sparks-fixture", GEMINI_API_KEY="google-fixture"):
                self.open(provider=provider, base_url=self.url + "/" + provider if explicit else None, auth_mode="api-key")
                self.start()
                conn = self.request()
                if provider == "google":
                    self.assertIn("/v1/google/models/gpt-5.4:streamGenerateContent", self.path)
                    self.assertIn("contents", self.body)
                    self.assertEqual(self.headers.get("x-goog-api-key"), "google-fixture")
                    self.reply(conn, 'data: {"candidates":[{"content":{"parts":[{"text":"done"}]},"finishReason":"STOP"}]}\n\n')
                else:
                    self.assertEqual(self.path, f"/v1/{provider}/responses")
                    self.assertEqual(self.body["model"], MODELS["pi"])
                    self.assertEqual(self.headers["Authorization"], "Bearer " + ("router" if provider == "openrouter" else provider) + "-fixture")
                    self.reply(conn, responses())
                self.terminal()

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
            with self.subTest(tool=tool), self.rpc(NANOCODE_TOOL_TIMEOUT_MAX_MS="300", **dict(self.providers())[harness]):
                self.open(harness)
                self.start()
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
        with self.rpc(NANOCODE_TOOL_TIMEOUT_MAX_MS="600", **dict(self.providers())["codex"]):
            self.open("codex")
            self.start()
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

    def test_antigravity_spawn_agent_on_resume_and_fork(self):
        for model, required in [("gemini-3-pro-high", ["kind"]), ("claude-sonnet-4-6", ["kind", "items"])]:
            session = None
            for turn in ("new", "resume", "fork"):
                with self.subTest(model=model, turn=turn), self.rpc(AGY_LLM_GATEWAY_URL=self.url):
                    session = self.call("session.open", harness="antigravity", cwd=str(self.home),
                                        model=model, resume_session_id=session)["session_id"]
                    self.start(turn)
                    self.reply(self.request(), 'data: {"candidates":[{"content":{"role":"model",'
                               '"parts":[{"text":"done"}]},"finishReason":"STOP"}]}\n\n')
                    self.terminal()
                    if turn == "fork":
                        self.assertTrue(any("<USER_REQUEST>\nresume" in part.get("text", "")
                                            for content in self.body["contents"] for part in content["parts"]))
                    self.assertIn(f"/models/{model}:streamGenerateContent", self.path)
                    spawn = next(d for t in self.body["tools"] for d in t["functionDeclarations"]
                                 if d["name"] == "spawn_agent")
                    array = spawn["parametersJsonSchema"]["$defs"]["array"]
                    self.assertEqual(array["required"], required)
                    self.assertEqual(array["properties"]["items"]["$ref"], "#/$defs/node")
                    if turn == "resume":
                        session = self.call("session.fork")["session_id"]

    def measure_codex_python_rt(self):
        with self.rpc(**dict(self.providers())["codex"]):
            self.open("codex")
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
        self.open("codex")
        self.start()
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
        for harness in ("claude", "codex"):
            for stop in ("stdin", "session.close", "timeout"):
                with self.subTest(harness=harness, stop=stop), self.rpc(**dict(self.providers())[harness]):
                    self.open(harness, tool_timeout_max_ms=800)
                    self.start()
                    request = self.request()
                    listener = socket.socket()
                    self.addCleanup(listener.close)
                    listener.bind(("127.0.0.1", 0))
                    listener.listen()
                    listener.settimeout(2)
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
                    probe.settimeout(2)
                    http = self.request()
                    self.assertEqual(probe.recv(1), b"r")
                    self.assertFalse(select.select([probe], [], [], 0)[0])
                    self.reply(http, message("done") if harness == "claude" else responses())
                    self.terminal()
                    if stop == "session.close":
                        self.call(stop)
                    elif stop == "stdin":
                        self.proc.stdin.close()
                        self.proc.wait(timeout=2)
                    self.assertEqual(probe.recv(1), b"")
                    elapsed = time.monotonic() - start
                    if stop == "timeout":
                        self.assertGreaterEqual(elapsed, 0.75)
                        self.assertLess(elapsed, 1.5)
                    else:
                        self.assertLess(elapsed, 0.8)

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
            with self.subTest(harness=harness), self.rpc(**self.all_providers()[harness]):
                self.open(harness)
                self.release_groups([self.uncapped_group(harness)])

    def test_uncapped_groups_reap_with_unrelated_zombie(self):
        for harness in ("claude", "codex"):
            with self.subTest(harness=harness), subprocess.Popen(["true"]) as zombie, self.rpc(
                    **self.all_providers()[harness]):
                self.open(harness)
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
        with self.rpc(NANOCODE_TOOL_TIMEOUT_MAX_MS=str(cap_ms), **dict(self.providers())["codex"]):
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
        for close in ("stdin", "session.close"):
            with self.subTest(close=close):
                with self.rpc(NANOCODE_TOOL_TIMEOUT_MAX_MS=str(cap_ms), **dict(self.providers())["codex"]):
                    child, followup, start = self.orphaned_group(
                        yield_first=True,
                        io_timeout=io_timeout,
                        reap_ms=reap_ms,
                    )
                    self.reply(followup, responses())
                    self.terminal()
                    if close == "session.close":
                        self.call(close)
                        self.assertTrue(
                            select.select([child], [], [], teardown_wait)[0],
                            "child survived session.close",
                        )
                self.assertTrue(
                    select.select([child], [], [], teardown_wait)[0],
                    "child survived RPC shutdown",
                )
                self.assertEqual(child.recv(1), b"")
                self.assertLess(time.monotonic() - start, cap_s)

    def test_pi_bash_caller_deadline(self):
        with self.rpc(OPENAI_API_KEY="fixture", NANOCODE_TOOL_TIMEOUT_MAX_MS="850"):
            self.open()
            self.start()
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

    def test_python_ignores_fractional_timeout_cap(self):
        with self.rpc(OPENAI_API_KEY="fixture", NANOCODE_TOOL_TIMEOUT_MAX_MS="200.5"):
            self.open()
            self.start()
            self.reply(self.request(), responses("import time; time.sleep(0.23); print(911 * 1000 - 61)"))
            self.reply(self.request(), responses())
            self.terminal()
            self.assert_python_output()
            self.call("session.close", retire_pyrepl=True)

    def all_providers(self):
        providers = dict(self.providers(), antigravity=dict(AGY_LLM_GATEWAY_URL=self.url))
        return {h: dict(env, home=self.home / h) for h, env in providers.items()}

    def done_reply(self, harness):
        if harness == "claude":
            return message("done")
        if harness == "antigravity":
            return gemini(dict(text="done"))
        return responses()

    def tool_round(self, harness, tool, arguments):
        self.start()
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

    def test_session_settings(self):
        workspace = self.home / "workspace"
        workspace.mkdir()
        (workspace / "CLAUDE.md").write_text("project-marker")
        ambient = self.home / "user" / ".agents" / "skills" / "ambient-marker"
        ambient.mkdir(parents=True)
        (ambient / "SKILL.md").write_text("---\ndescription: Ambient marker\n---\n")
        for harness, env in self.all_providers().items():
            session = None
            for enabled, resume in [(True, False), (False, True), (False, False)]:
                with self.subTest(harness=harness, enabled=enabled, resume=resume), self.rpc(
                        HOME=str(self.home / "user"), **env):
                    opts = {} if enabled else dict(disable_todo_tool=True, disable_background_tasks_tool=True,
                            web_fetch_command=[], web_search_command=[], load_project_instructions=False,
                            load_user_settings=False)
                    if harness == "pi":
                        opts.update(provider="openai", base_url=self.url)
                    session = self.call("session.open", harness=harness, model=MODELS[harness], cwd=str(workspace),
                                        instructions="explicit-marker", resume_session_id=session if resume else None,
                                        **opts)["session_id"]
                    self.start()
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
        for harness, env in self.all_providers().items():
            home = env["home"]
            home.mkdir()
            (home / "AGENTS.md").write_text("from-home")
            defaults = home / "defaults.json"
            for enabled in (True, False):
                defaults.write_text("{}" if enabled else "not json")
                if not enabled:
                    (home / "mcp.json").write_text("not json")
                with self.subTest(harness=harness, enabled=enabled), self.rpc(**env):
                    opts = dict(provider="openai", base_url=self.url) if harness == "pi" else {}
                    self.call("session.open", harness=harness, model=MODELS[harness], cwd=str(workspace),
                              load_user_settings=enabled, **opts)
                    self.start()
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
                with self.subTest(harness=harness, disabled=disabled), self.rpc(**self.all_providers()[harness]):
                    session = self.open(harness, resume_session_id=session, no_subagents=disabled)
                    self.start()
                    self.reply(self.request(), self.done_reply(harness))
                    self.terminal()
                    tools = self.body["input"][0]["tools"] if harness == "codex" else self.body["tools"]
                    self.assertEqual("spawn_agent" in str(tools), not disabled)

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
        commands = dict(web_search_command=["fixture-search"], web_fetch_command=["fixture-fetch"])
        for model in ("gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.2-astra"):
            for options in ({}, commands):
                with self.subTest(model=model, commands=bool(options)), self.rpc(**self.all_providers()["codex"]):
                    self.call("session.open", harness="codex", model=model, cwd=str(self.home), **options)
                    self.start()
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

    def test_codex_multiline_tool_arguments_stay_on_one_rpc_line(self):
        with self.rpc(**self.all_providers()["codex"]):
            self.open("codex")
            self.start()
            args = self.multiline_python()
            self.terminal()
            self.assertIn("42", self.tool_result("python", args))
            self.call("session.close", retire_pyrepl=True)

    def test_codex_multiline_tool_arguments_stay_on_one_exec_line(self):
        with subprocess.Popen([BINARY, "exec", "--json", "--model", MODELS["codex"], "Compute"],
                              env=self.env | dict(self.providers())["codex"], cwd=self.home,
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
        with self.rpc(**self.all_providers()["codex"]):
            self.open("codex")
            self.start()
            self.reply(self.request(), responses("print(tools.image_gen__imagegen(prompt='test'))"))
            conn = self.request()
            self.assertEqual(self.path, "/v1/images/generations")
            self.assertEqual(self.body["prompt"], "test")
            self.reply(conn, json.dumps(dict(data=[dict(file_id="file-example")])))
            self.reply(self.request(), responses())
            self.terminal()
            self.assertIn(dict(type="input_image", file_id="file-example"), self.body["input"][-1]["output"])

    def test_web_pass_env(self):
        with self.rpc("--pass-env", "WEB_TOKEN", WEB_TOKEN="synthetic-web-value", **self.all_providers()["claude"]):
            echo = [sys.executable, "-c", "import os; print('seen', os.environ['WEB_TOKEN'])"]
            self.open("claude", web_search_command=echo)
            output = self.tool_round("claude", "WebSearch", dict(query="hello"))
            self.assertIn("seen [REDACTED]", output)
            self.assertNotIn("synthetic-web-value", output)

    def test_web_commands(self):
        echo = [sys.executable, "-c", "import sys; print('|'.join(sys.argv[1:]))", "prefix arg"]
        query = "literal $HOME; $(echo hello)"
        for harness, tool, args in [
                ("claude", "WebSearch", dict(query=query)),
                ("claude", "WebFetch", dict(url="https://example.com/", prompt=query)),
                ("antigravity", "search_web", dict(query=query)),
                ("codex", "python", dict(code=f"print(tools.web__run(search_query=[dict(q={query!r})]))"))]:
            with self.subTest(tool=tool), self.rpc(**self.all_providers()[harness]):
                self.open(harness, web_search_command=echo, web_fetch_command=echo)
                output = self.tool_round(harness, tool, args)
                prefix = "prefix arg|" + ("https://example.com/|" if tool == "WebFetch" else "")
                self.assertIn(prefix + query, output)
        with self.rpc(**self.all_providers()["claude"]):
            self.open("claude", web_search_command=echo, web_fetch_command=[sys.executable, "-c",
                      "import time; time.sleep(10)"], tool_timeout_max_ms=250, tool_output_max_chars=10)
            output = self.tool_round("claude", "WebSearch", dict(query=query))
            self.assertEqual(self.spilled(output), "prefix arg|" + query + "\n")
            output = self.tool_round("claude", "WebFetch", dict(url="https://example.com/", prompt=query))
            self.assertIn("timed out", output)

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
            with self.subTest(tool=tool), self.rpc(**self.all_providers()[harness]):
                data = "é" * (40000 if harness == "claude" else 400000) + "END"
                path.write_text("omit\n" + data + "\nomit")
                self.open(harness, tool_output_max_chars=cap)
                output = self.tool_round(harness, tool, args)
                self.assertEqual(output.count("é"), count, output[-300:])
                self.assertIn(notice, output)
                self.assertEqual(self.spilled(output).rstrip("\n"), prefix + data)

    def event_payload(self, kind, tool=None):
        payload, = [e["payload"] for e in self.events if e.get("type") == kind
                    and (tool is None or e["payload"]["tool"] == tool)]
        return payload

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
                ("antigravity", "run_command", dict(CommandLine=command, toolSummary="Print text",
                                                     WaitMsBeforeAsync=5000))]:
            with self.subTest(harness=harness), self.rpc(**self.all_providers()[harness]):
                self.open(harness, tool_output_max_chars=150000)
                script = dict(code=f"print(tools.{tool}(**{args!r}))")
                self.tool_round(harness, "python", script)
                for name, inputs in (("python", script), (tool, args)):
                    self.assertIn("a" * 120000 + "END", self.tool_result(name, inputs))
                    self.assertEqual(json.dumps(self.event_payload("tool.result", name)).count("a" * 120000), 1)

    def test_python_image_display(self):
        png = png_bytes(256)
        path = self.home / "image.png"
        path.write_bytes(png)
        with self.rpc(**self.all_providers()["claude"]):
            self.open("claude", tool_output_max_chars=200000, python_only=True)
            self.tool_round("claude", "python", dict(code=f"tools.Read(file_path={str(path)!r})"))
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
                text = self.tool_round("claude", "python", dict(code=code))
                self.assertLess(len(text), 1000)
                self.assertIn("image/png", text)
                self.assertNotIn("base64,", text)
                self.assertNotIn("Full output:", text)
            text = self.tool_round("claude", "python", dict(code="print(url)"))
            self.assertLess(len(text), 1000)
            self.assertNotIn(image["data"][:16], text)
            self.assertEqual(self.spilled(text), "data:image/png;base64," + image["data"] + "\n")
            code = ("import json, base64, pathlib\n"
                    "raw = json.loads(json.dumps(r))['content'][0]['image_url']\n"
                    f"print(base64.b64decode(raw.split(',')[1]) == pathlib.Path({str(path)!r}).read_bytes())\n"
                    "print(json.dumps({'nested': [r]}))")
            text = self.tool_round("claude", "python", dict(code=code))
            self.assertIn("True", text)
            self.assertIn("nested", text)
            self.assertLess(len(text), 1000)
            self.assertNotIn("base64,", text)
            self.assertNotIn(image["data"][:16], text)
            self.call("session.close", retire_pyrepl=True)

    def test_python_image_attachments(self):
        png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNo4poGAAI0ASMIn8PeAAAAAElFTkSuQmCC"
        path = self.home / "image.png"
        path.write_bytes(base64.b64decode(png))
        for harness, tool, arg in [("pi", "read", "path"), ("codex", "view_image", "path"),
                                   ("antigravity", "read_file", "Path")]:
            with self.subTest(harness=harness), self.rpc(**self.all_providers()[harness]):
                self.open(harness)
                code = f"print({{'read': tools.{tool}({arg}={str(path)!r})}})"
                self.tool_round(harness, "python", dict(code=code))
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
                self.call("session.close", retire_pyrepl=True)

    def test_claude_image_literals(self):
        small = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNo4poGAAI0ASMIn8PeAAAAAElFTkSuQmCC"
        png = base64.b64encode(png_bytes(16)).decode()
        source = ['URL = "data:image/png;base64,iVBORw0KGgo"', f'PNG = "{small}"', f'PREFIX = "{png[:1000]}"']
        path = self.home / "fixture.py"
        path.write_text("\n".join(source))
        with self.rpc(**self.all_providers()["claude"]):
            self.open("claude")
            text = self.tool_round("claude", "Read", dict(file_path=str(path)))
            self.assertEqual(text.splitlines(), [f"{i}\t{line}" for i, line in enumerate(source, 1)])

    def test_claude_notebook_image(self):
        png = base64.b64encode(png_bytes(16)).decode()
        data = {"image/png": png, "text/plain": "preview data:image/png;base64," + png}
        cell = dict(cell_type="code", source="display(img)", outputs=[dict(output_type="display_data", data=data)])
        path = self.home / "image.ipynb"
        path.write_text(json.dumps(dict(nbformat=4, cells=[cell])))
        with self.rpc(**self.all_providers()["claude"]):
            self.open("claude")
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
                ("antigravity", "run_command", dict(CommandLine=command, toolSummary="Print text",
                                                     WaitMsBeforeAsync=5000))]:
            for nested in (False, True):
                with self.subTest(harness=harness, nested=nested), self.rpc(**self.all_providers()[harness]):
                    self.open(harness, tool_output_max_chars=30000)
                    if nested:
                        code = f"print({{'nested': tools.{tool}(**{args!r})}})"
                        model = self.tool_round(harness, "python", dict(code=code))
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
                    self.call("session.close", retire_pyrepl=True)

        with self.rpc(**self.all_providers()["claude"]):
            self.open("claude", python_only=True)
            value = {"stdout": f"header\n{png}\r{png}\t{png}"}
            command = "printf 'header\\n%s' " + shlex.quote(png)
            for code in (repr(value), f"import json; print(json.dumps({value!r}))",
                         f"tools.Bash(command={command!r})"):
                with self.subTest(expression=code[:20]):
                    model = self.tool_round("claude", "python", dict(code=code))
                    self.assertIn("header", model)
                    self.assertNotIn(png[:16], model)
                    self.assertIn("[image/png", model)
            self.call("session.close", retire_pyrepl=True)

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
            env = self.all_providers()[harness]
            env["home"].mkdir()
            for case, assign in (("large", True), ("direct", True), ("direct", False), ("structured", False),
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
                config = dict(mcpServers=dict(sample=dict(command="python3", args=args)))
                (env["home"] / "mcp.json").write_text(json.dumps(config))
                with self.subTest(harness=harness, case=case, assign=assign), self.rpc(**env):
                    self.open(harness)
                    name = "mcp__sample__mixed"
                    code = f"tools.tool_search(query='mixed'); {'r = ' if assign else ''}tools.{name}()"
                    model = self.tool_round(harness, "python", dict(code=code))
                    body = self.tool_result(name, {})
                    structured = self.event_payload("tool.result", name)["structured_result"]
                    if case == "structured":
                        body = json.loads(body)["content"]
                        structured = structured["structuredContent"]
                    elif case in ("meta", "resource"):
                        body = json.loads(body)
                    for blocks in (body, structured["content"]):
                        self.assertEqual(blocks[0]["text"], "readable")
                        if case == "resource":
                            self.assertEqual(blocks[1], dict(type="resource", uri="file:///image.png",
                                                             mimeType="image/png", byte_len=len(png)))
                        else:
                            marked, *media = blocks[0]["_meta"]["preview"] if case == "meta" else blocks[1:]
                            self.assertEqual(marked, dict(type="encrypted_content", byte_len=len(cipher)))
                            self.assertEqual([b["encoded_bytes"] for b in media], list(map(len, images)))
                    outer = self.event_payload("tool.result", "python")
                    self.assertEqual(outer["status"], "completed")
                    if not assign:
                        self.assertIn("readable", str(outer["result"]))
                        if case == "resource":
                            self.assertIn("file:///image.png", str(outer["result"]))
                    if case == "direct":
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
                            self.assertNotIn(payload[:12], encoded, event.get("type"))

    def test_shell_event_single_body(self):
        output = "a" * 60000 + "MIDDLE" + "b" * 60000
        cmd = "python3 -c " + shlex.quote("print('a' * 60000 + 'MIDDLE' + 'b' * 60000)")
        for harness, tool, args, settings in [
                ("claude", "Bash", dict(command=cmd), dict(tool_output_max_chars=150000)),
                ("codex", "exec_command", dict(cmd=cmd, login=False, shell="/bin/sh"), dict(tool_output_max_chars=150000)),
                ("codex", "exec_command", dict(cmd=cmd, login=False, shell="/bin/sh"), {})]:
            with self.subTest(harness=harness, settings=settings), self.rpc(**self.all_providers()[harness]):
                self.open(harness, **settings)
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
        with self.rpc(**self.all_providers()["codex"]):
            self.open("codex")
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
        with self.rpc(**self.all_providers()["codex"]):
            self.open("codex")
            code = f"print(tools.exec_command(**{args!r})['output'])"
            preview = self.tool_round("codex", "python", dict(code=code))
            output = "v" * 120000 + "\n"
            self.assertEqual(preview.partition("\n\nFull output: ")[0], output[:16000])
            self.assertEqual(self.spilled(preview), output + "\n")
            self.assertIn(output, self.tool_result("exec_command", args))
            structured = self.event_payload("tool.result", "exec_command")["structured_result"]
            self.assertEqual(structured["exit_code"], 0)
            self.assertNotIn("output", structured)

    def test_antigravity_tool_event_before_model_preview(self):
        cmd = "python3 -c " + shlex.quote("print('x' * 60000 + 'MIDDLE' + 'x' * 60000)")
        args = dict(CommandLine=cmd, toolSummary="Print text", WaitMsBeforeAsync=5000)
        for nested in (False, True):
            with self.subTest(nested=nested), self.rpc(**self.all_providers()["antigravity"]):
                self.open("antigravity")
                if nested:
                    script = dict(code=f"print(tools.run_command(**{args!r}))")
                    self.tool_round("antigravity", "python", script)
                    preview = self.tool_result("python", script)
                else:
                    preview = self.tool_round("antigravity", "run_command", args)
                self.assertIn("truncated", preview)
                self.assertNotIn("MIDDLE", preview)
                self.assertIn("x" * 60000 + "MIDDLE" + "x" * 60000, self.tool_result("run_command", args))

    def test_cancel_closes_inflight_tools(self):
        child = f"import socket; socket.create_connection({self.listener.getsockname()!r}).recv(1)"
        cmd = "python3 -c " + shlex.quote(child)
        for harness, nested in (("antigravity", False), ("antigravity", True), ("pi", True)):
            with self.subTest(harness=harness, nested=nested), self.rpc(**self.all_providers()[harness]):
                self.open(harness)
                self.start()
                if harness == "pi":
                    tool, args = "bash", dict(command=cmd)
                else:
                    tool = "run_command"
                    args = dict(CommandLine=cmd, toolSummary="Wait", WaitMsBeforeAsync=5000)
                name, inputs = ("python", dict(code=f"tools.{tool}(**{args!r})")) if nested else (tool, args)
                self.reply(self.request(), responses(**inputs) if harness == "pi" else
                           gemini(dict(functionCall=dict(name=name, args=inputs))))
                held, _ = self.listener.accept()
                with held:
                    self.call("turn.cancel", mode="immediate")
                    self.terminal("run.failed")
                self.assertIn("unknown", self.tool_result(tool, args, "cancelled"))
                self.assertGreater(self.event_payload("tool.result", tool)["duration_ns"], 0)
                if nested:
                    self.assertIn("unknown", self.tool_result(name, inputs, "cancelled"))
                    self.assertEqual(self.event_payload("tool.result", tool)["parent_call_id"],
                                     self.event_payload("tool.call", name)["call_id"])

    def test_pi_failed_tool_event(self):
        args = dict(path=str(self.home / "missing.txt"))
        with self.rpc(OPENAI_API_KEY="fixture"):
            self.open()
            self.tool_round("pi", "read", args)
            self.assertIn("missing.txt", self.tool_result("read", args, "failed"))

    def test_whole_output_spill(self):
        for harness, tool, cap in (("claude", "Bash", 200000), ("pi", "bash", 1025), ("pi", "python", 1025),
                                   ("codex", "exec_command", 200000), ("antigravity", "run_command", 200000),
                                   ("codex", "python", 200000), ("claude", "python", 200000),
                                   ("antigravity", "python", 200000)):
            with self.subTest(harness=harness, tool=tool), self.rpc(**self.all_providers()[harness]):
                self.open(harness, tool_output_max_chars=cap, tool_timeout_max_ms=5000)
                code = r"print('\x1b[31mprogress\x1b[0m\r' + 'é' * 600000 + 'END')"
                command = "python3 -c " + shlex.quote(code)
                if tool == "run_command":
                    args = dict(CommandLine=command, toolSummary="Print text", WaitMsBeforeAsync=5000)
                elif tool == "exec_command":
                    args = dict(cmd=command, login=False, shell="/bin/sh")
                elif tool == "python":
                    args = dict(code=code)
                else:
                    args = dict(command=command)
                output = self.tool_round(harness, tool, args)
                self.assertEqual(output.count("é"), cap, output[-300:])
                self.assertEqual(self.spilled(output), "é" * 600000 + "END\n")
                event = self.tool_result(tool, args)
                self.assertEqual(event.count("é"), cap)
                self.assertEqual(self.spilled(event), "é" * 600000 + "END\n")

    def test_pi_bounded_tail(self):
        with self.rpc(OPENAI_API_KEY="fixture"):
            self.open()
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
        with self.rpc(**self.all_providers()["codex"]):
            self.open("codex", tool_output_max_chars=50)
            output = self.tool_round("codex", "exec_command", dict(
                cmd="exec python3 -c " + shlex.quote(code), shell="/bin/sh", login=False))
            text = self.spilled(output)
            self.assertEqual(text.count("X"), 1000000)
            self.assertEqual(text.replace("X", ""), "🌍")

    def test_interactive_prompt_before_split_secret(self):
        with self.rpc("--pass-env", "WEB_TOKEN", WEB_TOKEN="synthetic-web-value",
                      **self.all_providers()["codex"]):
            self.open("codex")
            self.start()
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
        with self.rpc("--pass-env", "WEB_TOKEN", WEB_TOKEN="synthetic-web-value",
                      **self.all_providers()["claude"]), socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            listener.settimeout(3)
            self.open("claude")
            self.start()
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
        with self.rpc("--pass-env", "BG_TOKEN", BG_TOKEN="synthetic-split-secret",
                      **self.all_providers()["claude"]):
            self.open("claude", tool_output_max_chars=25)
            self.start()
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
        with self.rpc(OPENAI_API_KEY="fixture"):
            session = self.open()
            self.start()
            code = ("import socket,signal\nsignal.signal(signal.SIGTERM,signal.SIG_IGN)\n"
                    f"s = socket.create_connection({self.listener.getsockname()!r})\n"
                    "try:\n    s.recv(1)\nfinally:\n    s.recv(1)\n    cancelled_mutation = 1")
            self.reply(self.request(), responses(code))
            held, _ = self.listener.accept()
            with held:
                self.call("turn.cancel", mode="immediate")
                self.terminal("run.failed")
                self.assertIn("outcome is unknown", self.tool_result("python", dict(code=code), "cancelled"))
                self.assertTrue(select.select([held], [], [], 1)[0], "cancelled worker still running")
                self.assertEqual(held.recv(1), b"")
            self.assertTrue((self.home / "pyrepl" / f"{session}.lease").is_file())

    def measure_python_rt(self):
        with self.rpc(OPENAI_API_KEY="fixture"):
            self.open()
            self.start()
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
            self.call("session.close", retire_pyrepl=True)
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
            with self.subTest(cap=cap), self.rpc(OPENAI_API_KEY="fixture", NANOCODE_TOOL_TIMEOUT_MAX_MS=str(cap)):
                self.assert_worker_stopped(args, min_elapsed, max_elapsed)

    def assert_worker_stopped(self, args, min_elapsed, max_elapsed):
        probe = socket.socket()
        self.addCleanup(probe.close)
        probe.bind(("127.0.0.1", 0))
        probe.listen()
        probe.settimeout(max(10.0, min_elapsed + 5.0))
        session = self.open()
        self.start()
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
        self.assertEqual(self.body["input"][-1]["output"].strip(), "fresh")
        self.terminal()
        self.call("session.close", retire_pyrepl=True)

    def test_python_full_execution_timeout(self):
        with self.subTest(mode="timeout"), self.rpc(OPENAI_API_KEY="fixture"):
            self.open()
            self.start()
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
            self.call("session.close", retire_pyrepl=True)
        cap_ms = round(limit * 1000)
        with self.subTest(mode="cap"), self.rpc(OPENAI_API_KEY="fixture", NANOCODE_TOOL_TIMEOUT_MAX_MS=str(cap_ms)):
            self.open()
            self.start()
            self.reply(self.request(), responses("import time; print(81)", call_id="warm"))
            self.reply(self.request(), responses(f"time.sleep({sleep}); print(42)"))
            self.reply(self.request(), responses())
            self.assertEqual(self.body["input"][-1]["output"].strip(), "42")
            self.terminal()
            self.call("session.close", retire_pyrepl=True)

    def test_python_short_timeout_preserves_warm_state(self):
        with self.rpc(OPENAI_API_KEY="fixture"):
            self.open()
            self.start()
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
            self.call("session.close", retire_pyrepl=True)

    def test_python_clean_interrupt_preserves_state(self):
        cold_rt, warm_rt = self.measure_python_rt()
        timeout_s = max(0.2, round(3 * warm_rt, 2))
        cap_s = max(0.8, round(max(2.5 * cold_rt, timeout_s + 3 * warm_rt + 0.45), 2))
        cap_ms = round(cap_s * 1000)
        sleep_s = max(2.0, round(cap_s * 2, 2))
        with self.rpc(OPENAI_API_KEY="fixture", NANOCODE_TOOL_TIMEOUT_MAX_MS=str(cap_ms)):
            self.open()
            self.start()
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
            self.call("session.close", retire_pyrepl=True)

    def wal_log(self):
        with self.rpc(OPENAI_API_KEY="fixture"):
            session = self.open()
            self.start("committed prompt")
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
            with self.rpc(OPENAI_API_KEY="fixture"):
                session = self.open()
                self.start(prompt)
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

    def test_pi_python_reopen(self):
        with self.rpc(OPENAI_API_KEY="fixture"):
            session = self.open()
            self.start()
            self.reply(self.request(), responses("print(911*1000-61)"))
            self.reply(self.request(), responses())
            self.assert_python_output()
            self.terminal()
        for stop in ["signal", "close"]:
            with self.rpc(OPENAI_API_KEY="fixture"):
                self.open(resume_session_id=session)
                self.start("follow up")
                self.reply(self.request(), responses())
                self.assert_python_output()
                self.terminal()
                if stop == "signal":
                    self.proc.terminate()
                    self.assertEqual(self.proc.wait(timeout=10), 0)
                else:
                    self.call("session.close", retire_pyrepl=True)
                    self.assertFalse((self.home / "pyrepl" / f"{session}.lease").exists())

    def test_lease_retirement(self):
        with self.rpc():
            session = self.open()
            lease = self.home / "pyrepl" / f"{session}.lease"
            lease.parent.mkdir(exist_ok=True)
            lease.touch()
            self.call("session.close")
            self.assertTrue(lease.exists())
        with self.rpc():
            self.open(resume_session_id=session)
            self.call("session.close", retire_pyrepl=True)
            self.assertFalse(lease.exists())

    def test_codex_interrupted_python_does_not_repeat_on_a_new_turn(self):
        env = self.all_providers()["codex"]
        marker = self.home / "effect"
        command = f"echo called >> {shlex.quote(str(marker))}"
        with self.rpc(**env):
            session = self.open("codex", tier="fast", thinking="high")
            self.start(input_id="original")
            request = self.request()
            self.assertEqual(self.body.get("service_tier"), "priority")
            self.reply(request, responses(f"print(tools.exec_command(cmd={command!r}))"))
            with self.request():
                self.assertEqual(marker.read_text().splitlines(), ["called"])
                self.expected_exits = [-9]
                self.proc.kill()
                self.proc.wait(timeout=10)
        with self.rpc(**env):
            self.open("codex", resume_session_id=session, tier="standard", thinking="medium")
            self.start("continue", input_id="next")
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
        with self.rpc(**env):
            self.open("codex", resume_session_id=session)
            self.start("verify")
            self.reply(self.request(), responses())
            self.terminal()
            self.assertEqual(marker.read_text().splitlines(), ["called"])

    def test_pi_interrupted_python(self):
        marker = self.home / "effect"
        code = (f"with open({str(marker)!r}, 'a') as f: f.write('called\\n')\n"
                f"import socket\ns = socket.create_connection({self.listener.getsockname()!r})\ns.recv(1)")
        with self.rpc(OPENAI_API_KEY="fixture"):
            session = self.open()
            self.start()
            turn = self.request_id
            self.reply(self.request(), responses(code))
            held, _ = self.listener.accept()
            with held:
                self.expected_exits = [-9]
                self.proc.kill()
                self.proc.wait(timeout=10)
                held.sendall(b"x")
        with self.rpc(OPENAI_API_KEY="fixture"):
            self.open(resume_session_id=session)
            self.call("turn.start", prompt="first", rpc_id=turn)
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
            self.call("session.close", retire_pyrepl=True)

    def test_pi_fork(self):
        with self.rpc(OPENAI_API_KEY="fixture"):
            session = self.open()
            self.start("remember fork source")
            self.reply(self.request(), responses())
            self.terminal()
            fork = self.call("session.fork")["session_id"]
            self.assertNotEqual(fork, session)
        with self.rpc(OPENAI_API_KEY="fixture"):
            self.open(resume_session_id=fork)
            self.start("follow up")
            self.reply(self.request(), responses())
            self.assertIn("remember fork source", str(self.body["input"]))
            self.assertIn("done", str(self.body["input"]))
            self.terminal()

    def test_pi_committed_steer(self):
        with self.rpc(OPENAI_API_KEY="fixture"):
            session = self.open()
            self.start()
            held = self.request()
            self.call("turn.steer", steer_id="accepted", text="committed instruction")
            self.reply(held, responses())
            self.reply(self.request(), responses())
            self.assertIn("committed instruction", str(self.body["input"]))
            self.terminal()
            self.assertEqual([e["payload"] for e in self.events if e.get("type") == "steer.consumed"],
                             [dict(steer_id="accepted", recorded=True)])
        with self.rpc(OPENAI_API_KEY="fixture"):
            self.open(resume_session_id=session)
            self.start("next")
            self.reply(self.request(), responses())
            self.assertIn("committed instruction", str(self.body["input"]))
            self.terminal()

    def pi_history(self):
        return [(item["role"], part["text"]) for item in self.body["input"]
                if item.get("role") in ("user", "assistant") for part in item["content"]]

    @contextlib.contextmanager
    def fail_writes(self):
        with contextlib.closing(sqlite3.connect(self.home / "gates.sqlite")) as db:
            db.execute("CREATE TRIGGER fail_write BEFORE INSERT ON mws_gate "
                       "BEGIN SELECT RAISE(FAIL,'test write failure'); END")
            try:
                yield
            finally:
                db.execute("DROP TRIGGER fail_write")

    def providers(self):
        return [
            ("pi", dict(OPENAI_API_KEY="fixture")),
            ("claude", dict(NANOCODE_ANTHROPIC_BASE_URL=self.url, NANOCODE_ANTHROPIC_API_KEY="fixture")),
            ("codex", dict(NANOCODE_OPENAI_BASE_URL=self.url, NANOCODE_OPENAI_API_KEY="fixture")),
        ]

    def gate_rows(self):
        with contextlib.closing(sqlite3.connect(self.home / "gates.sqlite")) as db:
            return db.execute("SELECT * FROM mws_gate ORDER BY id").fetchall()

    def pi_compaction_request(self, first, second):
        session = self.open()
        for prompt in [first, second]:
            self.start(prompt)
            self.reply(self.request(), responses())
            self.terminal()
        self.send("session.compact")
        held = self.request()
        self.assertIn(first, str(self.body["input"]))
        return session, held

    def test_pi_live_fold_after_compaction(self):
        for action in ["fork", "compact"]:
            with self.subTest(action=action):
                with self.rpc(OPENAI_API_KEY="fixture"):
                    session, held = self.pi_compaction_request("user 1", "user 2")
                    usage = dict(input_tokens=17, output_tokens=9, input_tokens_details=dict(cached_tokens=5))
                    self.reply(held, responses(text="summary-101", usage=usage))
                    result = self.read_until(lambda e: e.get("id") == self.request_id)
                    compact = result["result"]
                    self.assertTrue(compact["compacted"], result)
                    self.assertEqual(compact["model"], MODELS["pi"])
                    self.assertEqual(compact["session_id"], session)
                    self.assertIn("summary-101", compact["summary"])
                    self.assertEqual(compact["usage"], dict(input_tokens=17, output_tokens=9,
                                     cache_read_input_tokens=5, cache_creation_input_tokens=0))
                    self.assertIsNone(compact["cost_usd"])
                    if action == "compact":
                        self.send("session.compact")
                        if self.listener in select.select([self.listener, self.proc.stdout], [], [], 10)[0]:
                            self.reply(self.request(), responses(text="summary-103"))
                            self.assertIn("summary-101", str(self.body["input"]))
                        result = self.read_until(lambda e: e.get("id") == self.request_id)
                        self.assertTrue(result["ok"], result)
                        self.assertTrue(result["result"]["compacted"], result)
                        continue
                    child = self.call("session.fork")["session_id"]
                    self.assertNotEqual(child, session)
                with self.rpc(OPENAI_API_KEY="fixture"):
                    self.open(resume_session_id=child)
                    self.start("fork check")
                    self.reply(self.request(), responses())
                    history = self.pi_history()
                    self.assertIn("summary-101", history[0][1])
                    self.assertNotIn("user 1", str(history))
                    self.assertEqual(history[-1], ("user", "fork check"))
                    self.terminal()

    def test_pi_failed_compaction(self):
        with self.rpc(OPENAI_API_KEY="fixture"):
            parent, held = self.pi_compaction_request("kept-0", "kept-1")
            before = self.gate_rows()
            self.assertEqual(len(before), 4)
            with self.fail_writes():
                self.reply(held, responses(text="summary-102"))
                result = self.read_until(lambda e: e.get("id") == self.request_id)
                self.assertEqual(self.gate_rows(), before)
                with self.subTest(check="rpc"):
                    self.assertFalse(result["ok"], result)
                    self.assertIn("commit", result["error"])
            live = self.call("session.fork")["session_id"]
            self.call("session.close")
        with self.rpc(OPENAI_API_KEY="fixture"):
            self.open(resume_session_id=parent)
            reopened = self.call("session.fork")["session_id"]
        for source, session in [("live fork", live), ("reopened fork", reopened), ("parent", parent)]:
            with self.subTest(source=source), self.rpc(OPENAI_API_KEY="fixture"):
                self.open(resume_session_id=session)
                self.start("check history")
                self.reply(self.request(), responses())
                self.assertEqual(self.pi_history(), [
                    ("user", "kept-0"), ("assistant", "done"), ("user", "kept-1"),
                    ("assistant", "done"), ("user", "check history")])
                self.terminal()

    def test_durable_backend_fork(self):
        for harness, env in self.providers():
            if harness == "pi":
                continue
            answer = message if harness == "claude" else responses
            for case in ["clean", "rejected turn", "rejected fork"]:
                with self.subTest(harness=harness, case=case):
                    with self.rpc(**env):
                        parent = self.open(harness)
                        self.start("keep-1097")
                        self.reply(self.request(), answer(text="persist-9664"))
                        self.terminal()
                        if case == "rejected turn":
                            self.start("discard-214")
                            held = self.request()
                            with self.fail_writes():
                                self.reply(held, answer(text="rejected-219"))
                                self.terminal("run.failed")
                        before = self.gate_rows()
                        if case == "rejected fork":
                            with self.fail_writes():
                                self.assertIn("commit", self.call("session.fork", False))
                            self.assertEqual(self.gate_rows(), before)
                            continue
                        child = self.call("session.fork")["session_id"]
                        self.assertNotEqual(child, parent)
                        with self.subTest(check="gate rows"):
                            self.assertGreater(len(self.gate_rows()), len(before))
                        self.call("session.close")
                    with self.rpc(**env):
                        self.open(harness, resume_session_id=child)
                        for prompt in ["check-902", "check-340"]:
                            self.start(prompt)
                            self.reply(self.request(), answer(text="done"))
                            self.terminal()
                            history = self.body["messages" if harness == "claude" else "input"]
                            with self.subTest(prompt=prompt):
                                self.assertIn(prompt, str(history[-1]["content"]))
                                markers = ["keep-1097", "persist-9664", "discard-214", "rejected-219"]
                                seen = [(item.get("role"), marker) for item in history
                                        for marker in markers if marker in str(item.get("content"))]
                                self.assertEqual(seen, [("user", "keep-1097"), ("assistant", "persist-9664")])

    def test_failed_input_ack_releases_turn(self):
        with self.rpc(OPENAI_API_KEY="fixture"):
            self.open()
            with self.fail_writes():
                self.assertIn("commit", self.call("turn.start", False, prompt="rejected"))
            self.start("new prompt")
            self.reply(self.request(), responses())
            self.assertEqual(self.pi_history(), [("user", "new prompt")])
            self.terminal()

    def test_failed_final_write(self):
        for harness, env in self.providers():
            with self.subTest(harness=harness):
                answer = message("done") if harness == "claude" else responses()
                with self.rpc(**env):
                    session = self.open(harness)
                    self.start()
                    held = self.request()
                    with self.fail_writes():
                        self.reply(held, answer)
                        failure = self.terminal("run.failed")
                        self.assertIn("commit", failure["error"])
                        self.expected_exits = [1]
                        self.assertIn("commit", self.call("session.close", False))
                        self.assertFalse(any(e.get("type") == "run.completed" for e in self.events))
                with self.rpc(**env):
                    self.open(harness, resume_session_id=session)
                    self.start("new prompt")
                    self.reply(self.request(), answer)
                    history = self.body["messages" if harness == "claude" else "input"]
                    self.assertIn("new prompt", str(history[-1]["content"]))
                    self.assertFalse(any(item.get("role") == "assistant" for item in history))
                    self.terminal()

    def test_live_retry_after_failed_final_write(self):
        for harness, env in self.providers():
            with self.subTest(harness=harness):
                answer = message("done") if harness == "claude" else responses()
                with self.rpc(**env):
                    session = self.open(harness)
                    original = self.start()
                    turn = self.request_id
                    held = self.request()
                    with self.fail_writes():
                        self.reply(held, answer)
                        self.terminal("run.failed")
                    self.assertNotEqual(self.start(rpc_id=turn), original)
                    self.reply(self.request(), answer)
                    history = self.body["messages" if harness == "claude" else "input"]
                    self.assertFalse(any(item.get("role") == "assistant" for item in history))
                    self.terminal()
                with self.rpc(**env):
                    self.open(harness, resume_session_id=session)
                    self.start("check retry")
                    self.reply(self.request(), answer)
                    history = self.body["messages" if harness == "claude" else "input"]
                    self.assertEqual(sum(item.get("role") == "assistant" for item in history), 1)
                    self.terminal()

    def test_pi_fork_after_failed_final_write(self):
        with self.rpc(OPENAI_API_KEY="fixture"):
            session = self.open()
            self.start("keep")
            self.reply(self.request(), responses())
            self.terminal()
            self.start("uncommitted")
            held = self.request()
            with self.fail_writes():
                self.reply(held, responses())
                self.terminal("run.failed")
            live = self.call("session.fork")["session_id"]
            self.call("session.close")
        with self.rpc(OPENAI_API_KEY="fixture"):
            self.open(resume_session_id=session)
            reopened = self.call("session.fork")["session_id"]
        for fork in [live, reopened]:
            with self.rpc(OPENAI_API_KEY="fixture"):
                self.open(resume_session_id=fork)
                self.start("fork check")
                self.reply(self.request(), responses())
                self.assertEqual(self.pi_history(), [
                    ("user", "keep"), ("assistant", "done"), ("user", "fork check")])
                self.terminal()

    def reject_steer(self, held):
        self.call("turn.steer", steer_id="uncommitted", text="color was rejected")
        with self.fail_writes():
            self.reply(held, responses())
            self.terminal("run.failed")
            self.assertEqual([e["payload"] for e in self.events if e.get("type") == "steer.consumed"],
                             [dict(steer_id="uncommitted", recorded=False)])
            self.assertFalse(any(e.get("type") == "run.steered" for e in self.events))

    def test_pi_tool_result_survives_failed_steer(self):
        for follow_up in ["retry", "independent", "eof"]:
            with self.subTest(follow_up=follow_up):
                with self.rpc(OPENAI_API_KEY="fixture"):
                    session = self.open()
                    self.start()
                    turn = self.request_id
                    self.reply(self.request(), responses("print(928*23)"))
                    held = self.request()
                    self.assert_python_output("21344")
                    self.reject_steer(held)
                    if follow_up != "eof":
                        if follow_up == "retry":
                            self.call("turn.start", prompt="first", rpc_id=turn)
                        else:
                            self.start("independent")
                        self.reply(self.request(), responses())
                        self.assert_python_output("21344")
                        self.assertNotIn("color was rejected", str(self.body["input"]))
                        self.terminal()
                with self.rpc(OPENAI_API_KEY="fixture"):
                    self.open(resume_session_id=session)
                    self.start("after reopen")
                    self.reply(self.request(), responses())
                    self.assert_python_output("21344")
                    self.assertNotIn("color was rejected", str(self.body["input"]))
                    self.terminal()
                    self.call("session.close", retire_pyrepl=True)

    def test_pi_failed_steer_write(self):
        for follow_up in ["independent", "retry", "eof"]:
            with self.subTest(follow_up=follow_up):
                with self.rpc(OPENAI_API_KEY="fixture"):
                    session = self.open()
                    self.start()
                    turn = self.request_id
                    self.reject_steer(self.request())
                    history = []
                    if follow_up != "eof":
                        if follow_up == "retry":
                            self.call("turn.start", prompt="first", rpc_id=turn)
                        else:
                            self.start("independent")
                        self.reply(self.request(), responses())
                        history.append(("user", "first" if follow_up == "retry" else "independent"))
                        self.assertEqual(self.pi_history(), history)
                        self.terminal()
                        history.append(("assistant", "done"))
                        self.assertFalse(any(e.get("type") == "run.steered" for e in self.events))
                with self.rpc(OPENAI_API_KEY="fixture"):
                    self.open(resume_session_id=session)
                    self.start("third")
                    self.reply(self.request(), responses())
                    self.assertEqual(self.pi_history(), history + [("user", "third")])
                    self.terminal()

    def pi_continuations(self, sessions):
        histories = {}
        for source, session in sessions.items():
            with self.subTest(source=source), self.rpc(OPENAI_API_KEY="fixture"):
                self.open(resume_session_id=session)
                self.start("follow-up")
                self.reply(self.request(), responses())
                histories[source] = self.pi_history()
                self.terminal()
        return histories

    def test_pi_fork_after_cancelled_turn_continues_like_its_parent(self):
        with self.rpc(OPENAI_API_KEY="fixture"):
            session = self.open()
            self.start("kept input")
            self.reply(self.request(), responses())
            self.terminal()
            turn = self.start("cancelled input")
            held = self.request()
            self.call("turn.cancel", mode="immediate", turn_id=turn)
            self.terminal("run.failed")
            held.close()
            live = self.call("session.fork")["session_id"]
        with self.rpc(OPENAI_API_KEY="fixture"):
            self.open(resume_session_id=session)
            reopened = self.call("session.fork")["session_id"]
        histories = self.pi_continuations(dict(parent=session, live=live, reopened=reopened))
        self.assertEqual(histories["parent"], [("user", "kept input"), ("assistant", "done"),
                                               ("user", "cancelled input"), ("user", "follow-up")])
        self.assertEqual(histories["live"], histories["parent"])
        self.assertEqual(histories["reopened"], histories["parent"])

    def test_pi_fork_after_cancelled_tool_round_continues_like_its_parent(self):
        with self.rpc(OPENAI_API_KEY="fixture"):
            session = self.open()
            self.start()
            self.reply(self.request(), responses("print(911*1000-61)"))
            held = self.request()
            self.assert_python_output()
            self.call("turn.cancel", mode="immediate")
            self.terminal("run.failed")
            held.close()
            live = self.call("session.fork")["session_id"]
        with self.rpc(OPENAI_API_KEY="fixture"):
            self.open(resume_session_id=session)
            reopened = self.call("session.fork")["session_id"]
            self.call("session.close", retire_pyrepl=True)
        histories = self.pi_continuations(dict(parent=session, live=live, reopened=reopened))
        self.assertEqual(histories["parent"][0], ("user", "first"))
        self.assertEqual(histories["parent"][-1], ("user", "follow-up"))
        self.assertEqual(histories["live"], histories["parent"])
        self.assertEqual(histories["reopened"], histories["parent"])

    def test_no_subagents_process_ban(self):
        for override in [{}, {"no_subagents": False}]:
            with self.subTest(override=override), self.rpc("--no-subagents",
                    NANOCODE_ANTHROPIC_BASE_URL=self.url, NANOCODE_ANTHROPIC_API_KEY="fixture"):
                self.open("claude", **override)
                self.start()
                self.reply(self.request(), message("done"))
                names = {tool["name"] for tool in self.body["tools"]}
                self.assertIn("python", names)
                self.assertFalse(names & {"spawn_agent", "send_agent_message", "wait_agent",
                                          "interrupt_agent", "list_agents", "close_agent", "submit_result"}, names)
                self.terminal()

    def test_http_diagnostics_redact_pass_env(self):
        color = "violet-indigo"
        for harness, env in self.providers():
            with self.subTest(harness=harness), self.rpc(
                    "--pass-env", "COLOR", "--pass-env", "IDENT", COLOR=color, IDENT="turquoise", **env):
                self.open(harness)
                self.call("turn.start", prompt="first", rpc_id="turn-turquoise")
                self.reply(self.request(), json.dumps({"error": {"message": color, "type": "bad_request"}}),
                           400, "x-should-retry: false\r\n")
                self.terminal("run.failed")
                events = [e for e in self.events if "payload" in e and e["type"] != "session.started"]
                self.assertTrue(all(e["request_id"] == "turn-turquoise" for e in events))
                errors = [e["payload"] for e in events if e["type"] == "run.error" or e["type"].endswith(".failed")]
                self.assertNotIn(color, str(self.events))
                self.assertIn("[REDACTED]", str(errors))

    def test_python_hook_diagnostics(self):
        for output, reason in [
            ("", "invalid pre-tool hook response"),
            ("malformed diagnostic", "invalid pre-tool hook response"),
            (json.dumps({"hookSpecificOutput": {"permissionDecision": "deny",
                         "permissionDecisionReason": "blocked violet-indigo"}}), "blocked [REDACTED]"),
        ]:
            with self.subTest(output=output), self.rpc("--pre-tool-hook", f"printf '%s' '{output}'",
                    "--pass-env", "COLOR", COLOR="violet-indigo", OPENAI_API_KEY="fixture"):
                self.open()
                self.start()
                self.reply(self.request(), responses("import subprocess; subprocess.run(['echo', 'x'])"))
                self.reply(self.request(), responses())
                result = next(item["output"] for item in self.body["input"] if item.get("type") == "function_call_output")
                self.assertNotIn("malformed diagnostic", str(result))
                self.assertNotIn("violet-indigo", str(result))
                self.assertIn(reason, str(result))
                self.terminal()
                self.call("session.close", retire_pyrepl=True)

    def test_turn_controls_target_one_start(self):
        with self.rpc(**dict(self.providers())["codex"]):
            self.open("codex")
            previous = self.start(rpc_id="same", input_id="a")
            self.reply(self.request(), responses())
            self.terminal()
            current = self.start("second", rpc_id="same", input_id="b")
            held = self.request()
            for target in (dict(turn_id=previous), {}, dict(turn_id=""), dict(turn_id=None)):
                with self.subTest(target=target):
                    for mode in ("immediate", "after_tools"):
                        self.assertIn("turn_id", self.call("turn.cancel", False, mode=mode, **target))
                    self.assertIn("turn_id", self.call("turn.steer", False, steer_id="late",
                                                       text="stale instruction", **target))
            self.reply(held, responses(tool="update_plan", call_id="one",
                                       plan=[dict(step="work", status="in_progress")]))
            followup = self.request()
            self.assertNotIn("stale instruction", str(self.body["input"]))
            self.assertTrue(self.call("turn.cancel", mode="after_tools", turn_id=current)["cancelled"])
            self.reply(followup, responses(tool="update_plan", call_id="two",
                                           plan=[dict(step="work", status="completed")]))
            self.terminal()
            self.assertEqual([e["payload"]["call_id"] for e in self.events
                              if e.get("type") == "tool.result"], ["one", "two"])
            self.assertFalse(any(e.get("type") == "steer.consumed" for e in self.events))
            self.assertEqual(self.events[-1]["request_id"], "same")

    def test_turn_control_after_resume(self):
        with self.rpc(OPENAI_API_KEY="fixture"):
            session = self.open()
            previous = self.start()
            self.reply(self.request(), responses())
            self.terminal()
            self.call("session.close")
        with self.rpc(OPENAI_API_KEY="fixture"):
            self.open(resume_session_id=session)
            current = self.start("second")
            held = self.request()
            self.assertIn("turn_id", self.call("turn.cancel", False, mode="immediate", turn_id=previous))
            self.call("turn.steer", turn_id=current, steer_id="new", text="current instruction")
            self.reply(held, responses())
            self.reply(self.request(), responses())
            self.assertIn("current instruction", str(self.body["input"]))
            self.terminal()

    def test_pi_cancelled_steer(self):
        with self.rpc(OPENAI_API_KEY="fixture"):
            self.open()
            self.start()
            held = self.request()
            self.call("turn.steer", steer_id="a", text="cancelled instruction")
            self.call("turn.cancel", mode="immediate")
            self.assertEqual(self.terminal("run.failed")["status"], "cancelled")
            self.assertEqual([e["payload"] for e in self.events if e.get("type") == "steer.consumed"],
                             [dict(steer_id="a", recorded=False)])
            self.start("independent")
            held.close()
            self.reply(self.request(), responses())
            self.assertNotIn("cancelled instruction", str(self.body["input"]))
            self.terminal()
            self.assertFalse(any(e.get("type") == "run.steered" for e in self.events))

    def test_codex_429(self):
        for retry in (False, True):
            with self.subTest(retry=retry), self.rpc(NANOCODE_OPENAI_BASE_URL=self.url, NANOCODE_OPENAI_API_KEY="fixture"):
                self.open("codex")
                self.start()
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

    def test_claude_current_reset(self):
        with self.rpc(NANOCODE_ANTHROPIC_BASE_URL=self.url, NANOCODE_ANTHROPIC_API_KEY="fixture"):
            self.open("claude")
            self.start()
            self.reply(self.request(), message("done"), headers="anthropic-ratelimit-unified-7d-status: allowed\r\n"
                       "anthropic-ratelimit-unified-7d-reset: 1893456000\r\n")
            self.terminal()
            self.start("second")
            self.reply(self.request(), '{"type":"error","error":{"type":"rate_limit_error","message":"limited"}}',
                       429, "x-should-retry: false\r\n")
            failure = self.terminal("run.failed")
            self.assertIs(failure.get("rate_limited"), True)
            self.assertNotIn("reset_at", failure)

    def auto_compaction(self):
        self.event_payload("model.compaction.started")
        return self.event_payload("model.compaction.completed")

    def test_openai_reasoning_deltas_and_done_summaries(self):
        for harness in ("pi", "codex"):
            with self.subTest(harness=harness), self.rpc(**self.all_providers()[harness]):
                self.open(harness)
                self.start()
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
                with self.subTest(harness=harness, done=done), self.rpc(**self.all_providers()[harness]):
                    self.open(harness)
                    self.start()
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

    def test_manual_compaction_noop(self):
        for harness in ("pi", "antigravity"):
            with self.subTest(harness=harness), self.rpc(**self.all_providers()[harness]):
                session = self.open(harness)
                result = self.call("session.compact")
                self.assertEqual(result["session_id"], session)
                self.assertIs(result["compacted"], False)
                for key in ("summary", "usage", "cost_usd", "encrypted_compaction"):
                    self.assertNotIn(key, result)

    def test_pi_turn_usage(self):
        with self.rpc(OPENAI_API_KEY="fixture"):
            self.open()
            self.start()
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

    def test_pi_auto_compaction(self):
        for case in ("completed", "incomplete", "empty", "expanded", "cancelled"):
            with self.subTest(case=case), self.rpc(OPENAI_API_KEY="fixture"):
                self.open(auto_compact_token_limit=17000)
                for prompt in ("ORIGINAL-HISTORY" + "history" * 2000, "more"):
                    self.start(prompt)
                    self.reply(self.request(), responses(usage=dict(input_tokens=20000, output_tokens=2)))
                    self.terminal()
                turn = self.start("continue")
                request = self.request()
                if case == "cancelled":
                    self.call("turn.cancel", mode="immediate", turn_id=turn)
                    self.terminal("run.failed")
                    self.assertEqual(self.auto_compaction()["status"], "failed")
                    continue
                summary = {"empty": "", "expanded": "EXPANDED" * 2400}.get(case, "prior summary")
                status = "incomplete" if case == "incomplete" else "completed"
                self.reply(request, sse(
                    dict(type="response.output_text.delta", delta=summary),
                    dict(type="response.completed", response=dict(id="r", status=status,
                         usage=dict(input_tokens=17, output_tokens=9)))))
                self.reply(self.request(), sse(dict(type="response.output_text.delta", delta="answer")) +
                           responses(text="answer", usage=dict(input_tokens=12, output_tokens=3)))
                usage = self.terminal()["usage"]
                compact = self.auto_compaction()
                self.assertEqual("ORIGINAL-HISTORY" in str(self.body["input"]), case != "completed")
                self.assertEqual(compact["status"], "completed" if case == "completed" else "failed")
                if case in ("completed", "expanded"):
                    self.assertIn(summary, compact["summary"])
                else:
                    self.assertNotIn("summary", compact)
                self.assertEqual(compact["usage"]["input_tokens"], 17)
                self.assertEqual(compact["usage"]["output_tokens"], 9)
                self.assertEqual(usage["total_tokens"], 41)
                self.assertEqual(self.event_payload("assistant.delta")["text"], "answer")
                self.assertEqual(sum(e.get("type") == "model.call.completed" for e in self.events), 3)

    def test_claude_auto_compaction(self):
        with self.rpc(**self.all_providers()["claude"]):
            self.open("claude", auto_compact_token_limit=17000)
            self.start()
            self.reply(self.request(), message("prior", input_tokens=20000))
            self.terminal()
            self.start("continue")
            self.reply(self.request(), message("no server compaction"))
            self.reply(self.request(), message("prior summary"))
            self.reply(self.request(), message("done"))
            self.terminal()
            compact = self.auto_compaction()
            self.assertEqual(compact["summary"], "prior summary")
            self.assertEqual(compact["usage"]["input_tokens"], 20)
            self.assertEqual(compact["usage"]["output_tokens"], 4)

    def test_antigravity_compaction_settings(self):
        for setting in ("auto_compact_token_limit", "context_window"):
            with self.subTest(setting=setting), self.rpc(AGY_LLM_GATEWAY_URL=self.url):
                self.open("antigravity", **{setting: 50000})
                self.start()
                self.reply(self.request(), gemini(dict(text="prior"), promptTokenCount=50001))
                self.terminal()
                self.start("continue")
                self.reply(self.request(), gemini(dict(text="prior summary")))
                self.assertIn("continuation summary", str(self.body["contents"]))
                self.reply(self.request(), gemini(dict(text="done")))
                self.assertIn("prior summary", str(self.body["contents"]))
                self.terminal()
                self.assertEqual(self.auto_compaction()["summary"], "prior summary")

    def test_codex_compaction_content(self):
        for auto in (True, False):
            for encrypted in (True, False):
                with self.subTest(auto=auto, encrypted=encrypted), self.rpc(**self.all_providers()["codex"]):
                    session = self.open("codex")
                    self.start()
                    if auto:
                        self.reply(self.request(), responses(tool="update_plan",
                                   plan=[dict(step="work", status="in_progress")],
                                   usage=dict(input_tokens=500000, output_tokens=1, total_tokens=500001)))
                    else:
                        self.reply(self.request(), responses())
                        self.terminal()
                        self.send("session.compact")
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
                        conn = self.request()
                        parts = ["local ", "summary"] if auto else ["(no summary available)"]
                        item = dict(type="message", role="assistant",
                                    content=[dict(type="output_text", text=t) for t in parts])
                        answer = sse(dict(type="response.completed", response=dict(id="r", output=[item])))
                    self.reply(conn, answer)
                    if auto:
                        self.reply(self.request(), responses())
                        self.terminal()
                        compact = self.auto_compaction()
                    else:
                        compact = self.read_until(lambda e: e.get("id") == self.request_id)["result"]
                        self.assertEqual(compact["session_id"], session)
                    if encrypted:
                        self.assertNotIn("summary", compact)
                        self.assertEqual(compact["encrypted_compaction"], dict(
                            type="encrypted_compaction", provider="openai", byte_len=len(b"opaque-fixture")))
                        self.assertNotIn("opaque-fixture", json.dumps(compact))
                    else:
                        self.assertEqual(compact["summary"], "".join(parts))
                        self.assertNotIn("encrypted_compaction", compact)

    def test_compaction_usage(self):
        for harness in ("codex", "antigravity"):
            with self.subTest(harness=harness), self.rpc(**self.all_providers()[harness]):
                self.open(harness)
                self.start()
                self.reply(self.request(), self.done_reply(harness))
                self.terminal()
                self.send("session.compact")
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
                compact = self.read_until(lambda e: e.get("id") == self.request_id)["result"]
                self.assertTrue(compact["compacted"])
                self.assertEqual(compact["model"], MODELS[harness])
                self.assertEqual(compact["usage"], dict(input_tokens=13, output_tokens=9,
                                 cache_read_input_tokens=4, cache_creation_input_tokens=0))
                if harness == "codex":
                    self.assertGreater(compact["cost_usd"], 0)
                else:
                    self.assertEqual(compact["summary"], "summary")

    def test_claude_compaction(self):
        with self.rpc(NANOCODE_ANTHROPIC_BASE_URL=self.url, NANOCODE_ANTHROPIC_API_KEY="fixture"):
            session = self.open("claude")
            self.start("remember compact source")
            self.reply(self.request(), message("prior reply"))
            self.terminal()
            self.send("session.compact")
            self.reply(self.request(), message("verified conversation summary"))
            self.assertIn("remember compact source", str(self.body["messages"]))
            calls = 1
            while self.listener in select.select([self.listener, self.proc.stdout], [], [], 10)[0]:
                self.reply(self.request(), message("<summary>verified conversation summary</summary>"))
                calls += 1
            result = self.read_until(lambda e: e.get("id") == self.request_id)
            compact = result["result"]
            self.assertTrue(compact["compacted"])
            self.assertEqual(compact["model"], MODELS["claude"])
            self.assertIn("verified conversation summary", compact["summary"])
            self.assertEqual(compact["usage"], dict(input_tokens=10 * calls, output_tokens=2 * calls,
                             cache_read_input_tokens=0, cache_creation_input_tokens=0))
            self.assertGreater(compact["cost_usd"], 0)
        with self.rpc(NANOCODE_ANTHROPIC_BASE_URL=self.url, NANOCODE_ANTHROPIC_API_KEY="fixture"):
            self.open("claude", resume_session_id=session)
            self.start("next")
            self.reply(self.request(), message("done"))
            self.assertIn("verified conversation summary", str(self.body["messages"]))
            self.terminal()


    def test_startup_diagnostic_redacts_pass_env(self):
        home = self.home / "short"
        home.mkdir()
        (home / "log").touch()
        request = dict(id="open", method="session.open", params=dict(
            harness="pi", model=MODELS["pi"], cwd=str(self.home)))
        result = subprocess.run([BINARY, "--pass-env", "VALUE", "rpc", "--home", home],
                                env=self.env | {"VALUE": "short"}, input=json.dumps(request).encode(),
                                capture_output=True, timeout=10, check=True)
        self.assertIn(b"[REDACTED]", result.stderr)
        self.assertNotIn(b"short", result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
