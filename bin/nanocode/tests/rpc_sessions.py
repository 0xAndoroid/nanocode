import contextlib
import fcntl
import gzip
import http.client
import json
import os
from pathlib import Path
import re
import select
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
import uuid


BINARY = Path(sys.argv.pop(1)).resolve()
MODELS = {"pi": "gpt-5.4", "claude": "claude-sonnet-4-6", "codex": "gpt-6-astra"}


def sse(*events):
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)


def responses(code=None, *, text="done", tool="python", call_id="py1", **arguments):
    if code is not None:
        arguments["code"] = code
    item = (dict(type="function_call", name=tool, call_id=call_id,
                 arguments=json.dumps(arguments)) if arguments else
            dict(type="message", role="assistant", content=[dict(type="output_text", text=text)]))
    return sse(dict(type="response.output_item.done", item=item),
               dict(type="response.completed", response=dict(id="r", status="completed", output=[item])))


def message(text, *, bash=None):
    block = dict(type="text", text="")
    delta = dict(type="text_delta", text=text)
    if bash:
        block = dict(type="tool_use", id="sh1", name="Bash", input={})
        delta = dict(type="input_json_delta", partial_json=json.dumps(bash))
    return sse(
        dict(type="message_start", message=dict(id="msg", type="message", role="assistant",
             model=MODELS["claude"], content=[], usage=dict(input_tokens=10, output_tokens=0))),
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
        self.env = dict(HOME=directory.name, PATH=os.environ["PATH"], PIKA_SESSION="1",
                        NANOCODE_NO_TEMPO_TOOLS="1", UV_OFFLINE="1",
                        UV_CACHE_DIR=os.environ.get("UV_CACHE_DIR", str(Path.home() / ".cache/uv")),
                        UV_PYTHON_INSTALL_DIR=os.environ.get("UV_PYTHON_INSTALL_DIR", str(Path.home() / ".local/share/uv/python")))

    @contextlib.contextmanager
    def rpc(self, *args, **env):
        with tempfile.TemporaryFile() as stderr, subprocess.Popen(
                [BINARY, *args, "rpc", "--home", self.home], env=self.env | env,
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

    def start(self, prompt="first"):
        self.assertTrue(self.call("turn.start", prompt=prompt)["accepted"])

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


class Session(RpcCase):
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

    def test_pi_endpoints(self):
        for provider in ["openrouter", "sparks", "google"]:
            with self.subTest(provider=provider), self.rpc(OPENROUTER_API_KEY="router-fixture",
                    SPARKS_API_KEY="sparks-fixture", GEMINI_API_KEY="google-fixture"):
                self.open(provider=provider, base_url=self.url + "/" + provider)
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

    def test_pika_execution_deadline(self):
        cases = [
            ("pi", "bash", responses(tool="bash", command="sleep 2")),
            ("claude", "Bash", message("", bash=dict(command="/bin/sleep 2", timeout=10_000))),
            ("pi", "python", responses("import time; time.sleep(2)", timeout=10)),
        ]
        for harness, tool, call in cases:
            with self.subTest(tool=tool), self.rpc(PIKA_BASH_TIMEOUT_MS="300", **dict(self.providers())[harness]):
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
        with self.rpc(PIKA_BASH_TIMEOUT_MS="600", **dict(self.providers())["codex"]):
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
                    self.assertIn(f"/models/{model}:streamGenerateContent", self.path)
                    spawn = next(d for t in self.body["tools"] for d in t["functionDeclarations"]
                                 if d["name"] == "spawn_agent")
                    array = spawn["parametersJsonSchema"]["$defs"]["array"]
                    self.assertEqual(array["required"], required)
                    self.assertEqual(array["properties"]["items"]["$ref"], "#/$defs/node")
                    if turn == "resume":
                        session = self.call("session.fork")["session_id"]

    def orphaned_group(self, *, yield_first=False):
        probe = socket.socket()
        self.addCleanup(probe.close)
        probe.bind(("127.0.0.1", 0))
        probe.listen()
        probe.settimeout(2)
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
        child.settimeout(1.5)
        with child.makefile("rb") as stream:
            line = stream.readline()
            self.assertTrue(line.endswith(b"\n"), line)
            leader = int(line)
            if hasattr(os, "pidfd_open"):
                fd = os.pidfd_open(leader)
                self.addCleanup(os.close, fd)
                reaped = select.poll()
                reaped.register(fd, select.POLLHUP)
            if yield_first:
                followup = self.request()
                self.assertRegex(self.body["input"][-1]["output"], r"session ID \d+")
            child.sendall(b"x")
            self.assertEqual(stream.read(5), b"ready")
        if not yield_first:
            followup = self.request()
        if hasattr(os, "pidfd_open"):
            self.assertTrue(reaped.poll(500), "leader not reaped")
        with self.assertRaises(ProcessLookupError):
            os.kill(leader, 0)
        return child, followup, start

    def test_codex_deadline_outlives_group_leader(self):
        with self.rpc(PIKA_BASH_TIMEOUT_MS="700", **dict(self.providers())["codex"]):
            child, followup, start = self.orphaned_group()
            self.assertEqual(child.recv(1), b"")
            elapsed = time.monotonic() - start
            self.assertGreaterEqual(elapsed, 0.65)
            self.assertLess(elapsed, 1.2)
            self.reply(followup, responses())
            self.terminal()

    def test_codex_shutdown_stops_yielded_group_after_leader_exit(self):
        for close in ("stdin", "session.close"):
            with self.subTest(close=close):
                with self.rpc(PIKA_BASH_TIMEOUT_MS="700", **dict(self.providers())["codex"]):
                    child, followup, start = self.orphaned_group(yield_first=True)
                    self.reply(followup, responses())
                    self.terminal()
                    if close == "session.close":
                        self.call(close)
                        self.assertTrue(select.select([child], [], [], 0)[0], "child survived session.close")
                self.assertLess(time.monotonic() - start, 0.7)
                self.assertTrue(select.select([child], [], [], 0)[0], "child survived RPC shutdown")
                self.assertEqual(child.recv(1), b"")

    def test_pi_bash_caller_deadline(self):
        with self.rpc(OPENAI_API_KEY="fixture", PIKA_BASH_TIMEOUT_MS="850"):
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

    def test_python_ignores_fractional_pika_cap(self):
        with self.rpc(OPENAI_API_KEY="fixture", PIKA_BASH_TIMEOUT_MS="200.5"):
            self.open()
            self.start()
            self.reply(self.request(), responses("import time; time.sleep(0.23); print(911 * 1000 - 61)"))
            self.reply(self.request(), responses())
            self.terminal()
            self.assert_python_output()
            self.call("session.close", retire_pyrepl=True)

    def test_python_deadline_stops_execution_before_return(self):
        with self.rpc(OPENAI_API_KEY="fixture", PIKA_BASH_TIMEOUT_MS="800"):
            session = self.open()
            self.start()
            self.reply(self.request(), responses("import socket; v = 81; print(v)", call_id="warm"))
            request = self.request()
            self.assertEqual(self.body["input"][-1]["output"].strip(), "81")
            lease = (self.home / "pyrepl" / f"{session}.lease").open("rb")
            self.addCleanup(lease.close)
            code = ("import signal\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                    f"s = socket.create_connection({self.listener.getsockname()!r})\n"
                    "try:\n    s.recv(1)\nfinally:\n    s.sendall(b'F')\n    s.recv(1)\n    v += 7")
            start = time.monotonic()
            self.reply(request, responses(code, call_id="blocked"))
            held, _ = self.listener.accept()
            with held:
                held.settimeout(2)
                self.assertEqual(held.recv(1), b"F")
                followup = self.request()
                self.assertLess(time.monotonic() - start, 0.8)
                self.assertTrue(select.select([held], [], [], 0)[0], "finally still running")
                self.assertEqual(held.recv(1), b"")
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
        for env, args in [({}, {"timeout": 0.8}), ({"PIKA_BASH_TIMEOUT_MS": "800"}, {})]:
            with self.subTest(env=env), self.rpc(OPENAI_API_KEY="fixture", **env):
                self.open()
                self.start()
                self.reply(self.request(), responses("import time; print(81)", call_id="warm"))
                self.reply(self.request(), responses("time.sleep(0.52); print(42)", **args))
                self.reply(self.request(), responses())
                self.assertEqual(self.body["input"][-1]["output"].strip(), "42")
                self.terminal()
                self.call("session.close", retire_pyrepl=True)

    def test_python_short_timeout_preserves_warm_state(self):
        with self.rpc(OPENAI_API_KEY="fixture"):
            self.open()
            self.start()
            self.reply(self.request(), responses("v = 81", call_id="warm"))
            self.reply(self.request(), responses("print(42)", timeout=0.05))
            self.reply(self.request(), responses("print(v)", call_id="after"))
            self.assertEqual(self.body["input"][-1]["output"].strip(), "42")
            self.reply(self.request(), responses())
            self.assertEqual(self.body["input"][-1]["output"].strip(), "81")
            self.terminal()
            self.call("session.close", retire_pyrepl=True)

    def test_python_clean_interrupt_preserves_state(self):
        with self.rpc(OPENAI_API_KEY="fixture", PIKA_BASH_TIMEOUT_MS="800"):
            self.open()
            self.start()
            self.reply(self.request(), responses("import time; v = 81; time.sleep(2)", timeout=0.2))
            self.reply(self.request(), responses("print(v)", call_id="after"))
            self.assert_python_output("timed out")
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

    def test_log_dump_last_wal_writer_closes_during_open(self):
        path, session = self.wal_log()
        with contextlib.closing(sqlite3.connect(path)) as db, path.open("r+b") as main:
            db.execute("SELECT * FROM mws_root").fetchall()
            self.assertTrue(path.with_name(path.name + "-shm").exists())
            sqlite_pending_byte = 0x40000000
            fcntl.lockf(main, fcntl.LOCK_EX, 1, sqlite_pending_byte)
            with subprocess.Popen([BINARY, "log", "dump", str(path), "--session", session],
                                  env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as dump:
                with self.assertRaises(subprocess.TimeoutExpired):
                    dump.communicate(timeout=0.15)
                db.close()
                modified = path.parent.stat().st_mtime_ns
                out, err = dump.communicate(timeout=10)
                self.assertEqual(dump.returncode, 0, err)
                self.assertIn(b"committed prompt", out)
                self.assertFalse(list(path.parent.glob("gates.sqlite-*")))
                self.assertEqual(path.parent.stat().st_mtime_ns, modified)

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
                    if action == "insert":
                        db.execute("INSERT INTO mws_root VALUES (?, ?, ?, ?)", row)
                    else:
                        db.execute("DELETE FROM mws_root")
                    db.execute("INSERT INTO spill VALUES (zeroblob(?))", (size * 32,))
                    self.assertNotEqual(os.pread(main.fileno(), size, offset), committed)
                    with subprocess.Popen([BINARY, "log", "dump", str(path), "--session", session],
                                          env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as dump:
                        try:
                            with self.assertRaises(subprocess.TimeoutExpired):
                                dump.communicate(timeout=0.15)
                        finally:
                            db.rollback()
                        out, err = dump.communicate(timeout=10)
                        if action == "insert":
                            self.assertNotEqual(dump.returncode, 0)
                            self.assertIn(b"not found", err)
                            self.assertEqual(out, b"")
                        else:
                            self.assertEqual(dump.returncode, 0, err)
                            self.assertIn(b"committed prompt", out)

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
                    self.reply(held, responses(text="summary-101"))
                    result = self.read_until(lambda e: e.get("id") == self.request_id)
                    self.assertTrue(result["result"]["compacted"], result)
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
                    self.start()
                    turn = self.request_id
                    held = self.request()
                    with self.fail_writes():
                        self.reply(held, answer)
                        self.terminal("run.failed")
                    self.call("turn.start", prompt="first", rpc_id=turn)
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

    def test_pi_fork_excludes_cancelled_tail(self):
        with self.rpc(OPENAI_API_KEY="fixture"):
            session = self.open()
            self.start("kept input")
            self.reply(self.request(), responses())
            self.terminal()
            self.start("cancelled input")
            held = self.request()
            self.call("turn.cancel", mode="immediate")
            self.terminal("run.failed")
            held.close()
            first = self.call("session.fork")["session_id"]
        with self.rpc(OPENAI_API_KEY="fixture"):
            self.open(resume_session_id=session)
            second = self.call("session.fork")["session_id"]
        for fork in [first, second]:
            with self.rpc(OPENAI_API_KEY="fixture"):
                self.open(resume_session_id=fork)
                self.start("fork follow-up")
                self.reply(self.request(), responses())
                self.assertEqual(self.pi_history(), [
                    ("user", "kept input"), ("assistant", "done"), ("user", "fork follow-up")])
                self.terminal()

    def test_pi_cancelled_tool_round_is_not_a_fork_point(self):
        with self.rpc(OPENAI_API_KEY="fixture"):
            session = self.open()
            self.start()
            self.reply(self.request(), responses("print(911*1000-61)"))
            held = self.request()
            self.assert_python_output()
            self.call("turn.cancel", mode="immediate")
            self.terminal("run.failed")
            held.close()
            self.assertIn("boundary", self.call("session.fork", False))
        with self.rpc(OPENAI_API_KEY="fixture"):
            self.open(resume_session_id=session)
            self.assertIn("boundary", self.call("session.fork", False))
            self.call("session.close", retire_pyrepl=True)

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
            ("malformed diagnostic", "invalid pre-tool hook response"),
            (json.dumps({"hookSpecificOutput": {"permissionDecision": "deny",
                         "permissionDecisionReason": "blocked violet-indigo"}}), "blocked [REDACTED]"),
        ]:
            with self.subTest(output=output), self.rpc("--pre-tool-hook", f"echo '{output}'",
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

    def test_claude_compaction(self):
        with self.rpc(NANOCODE_ANTHROPIC_BASE_URL=self.url, NANOCODE_ANTHROPIC_API_KEY="fixture"):
            session = self.open("claude")
            self.start("remember compact source")
            self.reply(self.request(), message("prior reply"))
            self.terminal()
            self.send("session.compact")
            self.reply(self.request(), message("verified conversation summary"))
            self.assertIn("remember compact source", str(self.body["messages"]))
            while self.listener in select.select([self.listener, self.proc.stdout], [], [], 10)[0]:
                self.reply(self.request(), message("<summary>verified conversation summary</summary>"))
            result = self.read_until(lambda e: e.get("id") == self.request_id)
            self.assertTrue(result["result"]["compacted"], result)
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
        result = subprocess.run([BINARY, "--pass-env", "VALUE", "rpc", "--home", home],
                                env=self.env | {"VALUE": "short"}, input=b"",
                                capture_output=True, timeout=10, check=True)
        self.assertIn(b"[REDACTED]", result.stderr)
        self.assertNotIn(b"short", result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
