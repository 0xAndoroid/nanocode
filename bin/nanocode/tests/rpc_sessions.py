import contextlib
import gzip
import http.client
import json
import os
from pathlib import Path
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


def responses(code=None):
    item = (dict(type="function_call", name="python", call_id="py1",
                 arguments=json.dumps({"code": code})) if code else
            dict(type="message", role="assistant", content=[dict(type="output_text", text="done")]))
    return sse(dict(type="response.output_item.done", item=item),
               dict(type="response.completed", response=dict(id="r", status="completed", output=[item])))


def message(text):
    return sse(
        dict(type="message_start", message=dict(id="msg", type="message", role="assistant",
             model=MODELS["claude"], content=[], usage=dict(input_tokens=10, output_tokens=0))),
        dict(type="content_block_start", index=0, content_block=dict(type="text", text="")),
        dict(type="content_block_delta", index=0, delta=dict(type="text_delta", text=text)),
        dict(type="content_block_stop", index=0),
        dict(type="message_delta", delta=dict(stop_reason="end_turn"), usage=dict(output_tokens=2)),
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
            self.path = reader.readline().decode().split()[1]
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

    def assert_python_output(self):
        outputs = [item for item in self.body["input"] if item.get("type") == "function_call_output"]
        self.assertEqual(len(outputs), 1, outputs)
        self.assertEqual(outputs[0]["call_id"], "py1")
        self.assertIn("910939", str(outputs[0]["output"]))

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

    def test_pi_failed_steer_write(self):
        with self.rpc(OPENAI_API_KEY="fixture"):
            self.open()
            self.start()
            held = self.request()
            self.call("turn.steer", steer_id="uncommitted", text="fail the write")
            with contextlib.closing(sqlite3.connect(self.home / "gates.sqlite")) as db:
                db.execute("CREATE TRIGGER fail_write BEFORE INSERT ON mws_gate "
                           "BEGIN SELECT RAISE(FAIL, 'test write failure'); END")
            self.reply(held, responses())
            self.terminal("run.failed")
            self.assertEqual([e["payload"] for e in self.events if e.get("type") == "steer.consumed"],
                             [dict(steer_id="uncommitted", recorded=False)])
            self.assertFalse(any(e.get("type") == "run.steered" for e in self.events))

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
