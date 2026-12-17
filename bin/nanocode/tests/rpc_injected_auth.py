import base64
import contextlib
import gzip
import hashlib
import http.client
import json
from pathlib import Path
import select
import ssl
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.parse import parse_qs, urlsplit

from rpc_sessions import BINARY, MODELS, RpcCase, message, responses, sse


CLAUDE_BINDING = "VRaMPVzLo8ZuzmpeFENCOPBz_-s6XHPye6-AwLFu2rw"
PROVIDERS = ("claude", "codex", "antigravity")
HOSTS = ("platform.claude.com", "api.anthropic.com", "auth.openai.com", "chatgpt.com",
         "oauth2.googleapis.com", "daily-cloudcode-pa.googleapis.com")
TOKEN_ENDPOINT = dict(claude=("platform.claude.com", "/v1/oauth/token"),
                      codex=("auth.openai.com", "/oauth/token"),
                      antigravity=("oauth2.googleapis.com", "/token"))
ANTIGRAVITY_STREAM = ("daily-cloudcode-pa.googleapis.com", "/v1internal:streamGenerateContent?alt=sse")
METADATA = dict(claude={}, codex=dict(account_id="account-one"),
                antigravity=dict(project_id="project-one"))
MODELS["antigravity"] = "gemini-3-pro-high"


def encode(data):
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def jwt(expiry):
    return "e30." + encode(json.dumps({"exp": expiry}).encode()) + ".fixture"


def login(home, provider, expiry, account):
    access = jwt(expiry) if provider == "codex" else "fixture-cached"
    if provider == "claude":
        path = home / "claude.json.1"
        key = "claude" if account == "default" else "claude/" + account
        state = dict(kind="Ready", token=dict(access=access, refresh="fixture-refresh",
                     expires_at=expiry * 1000, scopes=["user:profile", "user:inference"]),
                     identity=dict(account="acct", organization="org"))
        payload = dict(version=1, binding=CLAUDE_BINDING, state=state)
        contents = {key: dict(revision=1, payload=json.dumps(payload))}
    elif provider == "codex":
        path = home / ("auth.json" if account == "default" else f"chatgpt-accounts/{account}.json")
        contents = dict(tokens=dict(id_token="e30.e30.fixture-id", access_token=access,
                        refresh_token="fixture-refresh", **METADATA[provider]))
    else:
        path = home / ("antigravity-subscription.json" if account == "default" else
                       f"antigravity-accounts/{account}.json")
        contents = dict(access_token=access, refresh_token="fixture-refresh",
                        expires_at=expiry, project="project-one")
    path.parent.mkdir(exist_ok=True)
    path.touch(mode=0o600)
    path.write_text(json.dumps(contents))
    return access


class PlanCase(RpcCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.cert = Path(directory.name) / "loopback.pem"
        key = Path(directory.name) / "key.pem"
        subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256",
                        "-nodes", "-keyout", key, "-out", cls.cert, "-subj", "/CN=loopback",
                        "-addext", "basicConstraints=critical,CA:FALSE",
                        "-addext", "subjectAltName=" + ",".join("DNS:" + name for name in HOSTS)],
                       check=True, capture_output=True)
        cls.tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        cls.tls.load_cert_chain(cls.cert, key)

    def setUp(self):
        super().setUp()
        self.env.update(HTTPS_PROXY=self.url.removesuffix("/v1"), SSL_CERT_FILE=str(self.cert))
        self.idle = []

    def connect(self, host):
        conn, _ = self.listener.accept()
        self.addCleanup(conn.close)
        conn.settimeout(10)
        with conn.makefile("rb") as reader:
            self.assertEqual(reader.readline().split()[:2], [b"CONNECT", f"{host}:443".encode()])
            http.client.parse_headers(reader)
        conn.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        conn = self.tls.wrap_socket(conn, server_side=True)
        self.addCleanup(conn.close)
        self.idle.append(conn)

    def https(self, host, path):
        while True:
            ready, _, _ = select.select([*self.idle, self.listener], [], [], 10)
            self.assertTrue(ready, f"no request for {host}{path}")
            conn = ready[0]
            if conn is self.listener:
                self.connect(host)
                continue
            self.idle.remove(conn)
            with conn.makefile("rb") as reader:
                line = reader.readline()
                if not line:
                    continue
                self.method, target, _ = line.decode().split()
                self.assertEqual(target, path)
                self.headers = http.client.parse_headers(reader)
                self.assertEqual(self.headers["Host"].split(":")[0], host)
                data = reader.read(int(self.headers.get("Content-Length", 0)))
                if self.headers.get("Content-Encoding") == "gzip":
                    data = gzip.decompress(data)
                self.data = data
            return conn


class PlanTokens(PlanCase):
    @contextlib.contextmanager
    def token(self, provider, account="work", ttl=None):
        args = [BINARY, "token", "--harness", provider, "--home", self.home, "--json"]
        if account is not None:
            args.extend(["--account", account])
        if ttl is not None:
            args.extend(["--min-ttl-secs", str(ttl)])
        with subprocess.Popen(args, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            try:
                yield proc
            finally:
                if proc.poll() is None:
                    proc.kill()

    def result(self, proc, ok=True):
        stdout, stderr = proc.communicate(timeout=10)
        self.assertEqual(proc.returncode == 0, ok, stderr)
        for sentinel in [b"fixture-refresh", b"fixture-rotated", b"fixture-id", b"private-body"]:
            self.assertNotIn(sentinel, stdout + stderr)
        if not ok:
            self.assertEqual(stdout, b"")
            self.assertTrue(stderr)
            return
        self.assertEqual(len(stdout.splitlines()), 1)
        data = json.loads(stdout)
        self.assertNotIn(data["access_token"].encode(), stderr)
        return data

    def cached_result(self, proc):
        ready, _, _ = select.select([proc.stdout, self.listener], [], [], 10)
        if self.listener in ready:
            conn, _ = self.listener.accept()
            conn.close()
            self.fail("unexpected refresh request")
        self.assertIn(proc.stdout, ready)
        return self.result(proc)

    def refresh(self, provider, error=None, *, conn=None, lifetime=3600, expected="fixture-refresh"):
        if conn is None:
            conn = self.https(*TOKEN_ENDPOINT[provider])
        self.assertEqual(self.method, "POST")
        if provider == "antigravity":
            self.assertEqual(parse_qs(self.data.decode())["refresh_token"], [expected])
        else:
            self.assertEqual(json.loads(self.data)["refresh_token"], expected)
        if error:
            self.reply(conn, json.dumps(dict(error=error, error_description="private-body")), 400)
            return
        access = jwt(int(time.time()) + lifetime) if provider == "codex" else "fixture-fresh"
        self.reply(conn, json.dumps(dict(access_token=access, expires_in=lifetime,
                   scope="user:profile user:inference", refresh_token="fixture-rotated")))
        if provider == "claude":
            self.profile(access)
        return access

    def profile(self, access, status=200):
        conn = self.https("api.anthropic.com", "/api/oauth/profile")
        self.assertEqual(self.headers["Authorization"], "Bearer " + access)
        body = '{"account":{"uuid":"acct"},"organization":{"uuid":"org"}}' if status == 200 else '{}'
        self.reply(conn, body, status)

    def test_default_account(self):
        expiry = int(time.time()) + 3600
        for provider in PROVIDERS:
            access = login(self.home, provider, expiry, "default")
            for account in (None, "default"):
                with self.subTest(provider=provider, account=account), self.token(provider, account) as proc:
                    self.assertEqual(self.result(proc), dict(harness=provider, account="default",
                                     access_token=access, expires_at=expiry, **METADATA[provider]))

    def test_refresh_and_reuse(self):
        for provider in PROVIDERS:
            start = int(time.time())
            old = login(self.home, provider, start + 480, "work")
            with self.subTest(provider=provider), self.token(provider, " work ", ttl=120) as proc:
                self.assertEqual(self.result(proc)["access_token"], old)
            with self.token(provider) as proc:
                access = self.refresh(provider)
                result = self.result(proc)
            self.assertLessEqual(start + 3600, result["expires_at"])
            self.assertLessEqual(result["expires_at"], int(time.time()) + 3600)
            self.assertEqual(result, dict(harness=provider, account="work", access_token=access,
                             expires_at=result["expires_at"], **METADATA[provider]))
            with self.token(provider) as proc:
                self.assertEqual(self.result(proc), result)
            files = dict(claude="claude.json.*", codex="chatgpt-accounts/work.json",
                         antigravity="antigravity-accounts/work.json")
            self.assertTrue(any(b"fixture-rotated" in p.read_bytes()
                                for p in self.home.glob(files[provider])))

    def test_opaque_codex_expiry_survives_a_reload(self):
        login(self.home, "codex", int(time.time()) - 1, "work")
        start = int(time.time())
        with self.token("codex") as proc:
            conn = self.https(*TOKEN_ENDPOINT["codex"])
            self.reply(conn, '{"access_token":"fixture-opaque","expires_in":3600,'
                       '"refresh_token":"fixture-rotated"}')
            result = self.result(proc)
        self.assertEqual(result["access_token"], "fixture-opaque")
        self.assertLessEqual(start + 3600, result["expires_at"])
        self.assertLessEqual(result["expires_at"], int(time.time()) + 3600)
        with self.token("codex") as proc:
            self.assertEqual(self.result(proc), result)

    def test_opaque_codex_expiry_on_login(self):
        args = [BINARY, "login", "codex", "--no-browser", "--home", self.home, "--account", "work"]
        with subprocess.Popen(args, env=self.env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) as proc:
            try:
                self.assertTrue(select.select([proc.stdout], [], [], 10)[0])
                query = parse_qs(urlsplit(proc.stdout.readline()).query)
                proc.stdin.write(f"{query['redirect_uri'][0]}?code=fixture&state={query['state'][0]}\n")
                proc.stdin.flush()
                conn = self.https(*TOKEN_ENDPOINT["codex"])
                claims = {"https://api.openai.com/auth": {"chatgpt_account_id": "account-one"}}
                start = int(time.time())
                self.reply(conn, json.dumps(dict(id_token="e30." + encode(json.dumps(claims).encode()) + ".fixture",
                           access_token="fixture-opaque", refresh_token="fixture-refresh", expires_in=3600)))
                self.assertEqual(proc.wait(timeout=10), 0)
            finally:
                if proc.poll() is None:
                    proc.kill()
        with self.token("codex") as proc:
            result = self.cached_result(proc)
        self.assertEqual(result["access_token"], "fixture-opaque")
        self.assertLessEqual(start + 3600, result["expires_at"])
        self.assertLessEqual(result["expires_at"], int(time.time()) + 3600)

    def test_missing_and_revoked(self):
        for provider in PROVIDERS:
            with self.subTest(provider=provider), self.token(provider) as proc:
                self.result(proc, False)
            login(self.home, provider, int(time.time()) - 1, "work")
            with self.token(provider) as proc:
                self.refresh(provider, "refresh_token_reused" if provider == "codex" else "invalid_grant")
                self.result(proc, False)

    def test_exact_threshold_reuses_cache(self):
        now = int(time.time()) - 1
        clock = self.home / "clock.so"
        subprocess.run(["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", clock, "-ldl"],
                       input=f"""
#include <dlfcn.h>
#include <time.h>
int clock_gettime(clockid_t id, struct timespec *ts) {{
    if (id == CLOCK_REALTIME) {{
        *ts = (struct timespec){{.tv_sec = {now}}};
        return 0;
    }}
    int (*next)(clockid_t, struct timespec *) = dlsym(RTLD_NEXT, "clock_gettime");
    return next(id, ts);
}}
""", text=True, check=True)
        if sys.platform == "darwin":
            self.env.update(DYLD_INSERT_LIBRARIES=str(clock), DYLD_FORCE_FLAT_NAMESPACE="1")
        else:
            self.env["LD_PRELOAD"] = str(clock)
        for provider in PROVIDERS:
            cached = login(self.home, provider, now + 600, "work")
            with self.subTest(provider=provider), self.token(provider) as proc:
                self.assertEqual(self.cached_result(proc)["access_token"], cached)

    def test_zero_threshold_refreshes_expired_tokens(self):
        for provider in PROVIDERS:
            login(self.home, provider, int(time.time()) - 1, "work")
            with self.subTest(provider=provider), self.token(provider, ttl=0) as proc:
                access = self.refresh(provider)
                self.assertEqual(self.result(proc)["access_token"], access)

    def wait_for_refresh_lock(self, first, second):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            self.assertIsNone(second.poll(), "second exporter exited during refresh")
            if sys.platform == "linux":
                locks = [line.split() for line in Path("/proc/locks").read_text().splitlines()]
                held = {row[0] for row in locks if row[1:5] == ["FLOCK", "ADVISORY", "WRITE", str(first.pid)]}
                if any(row[0] in held and row[1:6] == ["->", "FLOCK", "ADVISORY", "WRITE", str(second.pid)]
                       for row in locks):
                    return
            else:
                opened = subprocess.check_output(["lsof", "-nP", "-p", f"{first.pid},{second.pid}",
                                                  "-Fn"], text=True)
                locks = [line for line in opened.splitlines() if line.endswith(".refresh.lock")]
                if len(locks) == 2 and locks[0] == locks[1]:
                    return
        self.fail("second exporter did not enter the account lock")

    def test_simultaneous_exports_share_one_refresh(self):
        for provider, seed, ttl in (("claude", 480, None), ("codex", 900, 1200), ("antigravity", 900, 1200)):
            login(self.home, provider, int(time.time()) + seed, "work")
            with self.subTest(provider=provider), self.token(provider, ttl=ttl) as first:
                conn = self.https(*TOKEN_ENDPOINT[provider])
                with self.token(provider) as second:
                    self.wait_for_refresh_lock(first, second)
                    access = self.refresh(provider, conn=conn, lifetime=599)
                    result = self.result(first)
                    self.assertEqual(result["access_token"], access)
                    self.assertEqual(self.cached_result(second), result)
                    self.assertFalse(select.select([self.listener], [], [], 0)[0])

    def test_simultaneous_exports_share_failure_then_retry(self):
        for provider in PROVIDERS:
            with self.subTest(provider=provider):
                login(self.home, provider, int(time.time()) + 480, "work")
                with self.token(provider) as first:
                    conn = self.https(*TOKEN_ENDPOINT[provider])
                    self.assertEqual(self.method, "POST")
                    with self.token(provider) as second:
                        self.wait_for_refresh_lock(first, second)
                        failure = '{"error":"temporarily_unavailable","error_description":"private-body"}'
                        self.reply(conn, failure, 503)
                        self.result(first, False)
                        repeated = self.listener in select.select([self.listener, second.stdout], [], [], 10)[0]
                        if repeated:
                            self.reply(self.https(*TOKEN_ENDPOINT[provider]), failure, 503)
                        self.result(second, False)
                        self.assertFalse(repeated, "waiter repeated the failed refresh")
                with self.token(provider) as retry:
                    access = self.refresh(provider)
                    self.assertEqual(self.result(retry)["access_token"], access)

    def test_claude_rechecks_ttl_after_profile_recovery(self):
        login(self.home, "claude", int(time.time()) + 480, "work")
        with self.token("claude") as first:
            conn = self.https(*TOKEN_ENDPOINT["claude"])
            self.reply(conn, '{"access_token":"fixture-short","expires_in":480,'
                       '"scope":"user:profile user:inference","refresh_token":"fixture-rotated"}')
            self.profile("fixture-short", 503)
            self.result(first, False)
        with self.token("claude") as retry:
            self.profile("fixture-short")
            self.assertIn(self.listener, select.select([self.listener, retry.stdout], [], [], 10)[0])
            access = self.refresh("claude", expected="fixture-rotated")
            self.assertEqual(self.result(retry)["access_token"], access)


def injected(index, **metadata):
    return dict(access_token=f"fixture-bearer-{index}", expires_at=int(time.time()) + 3600, **metadata)


def python_request(code):
    return sse(
        dict(type="message_start", message=dict(id="msg", type="message", role="assistant",
             model=MODELS["claude"], content=[], usage=dict(input_tokens=10, output_tokens=0))),
        dict(type="content_block_start", index=0,
             content_block=dict(type="tool_use", id="py1", name="python", input={})),
        dict(type="content_block_delta", index=0,
             delta=dict(type="input_json_delta", partial_json=json.dumps({"code": code}))),
        dict(type="content_block_stop", index=0),
        dict(type="message_delta", delta=dict(stop_reason="tool_use"), usage=dict(output_tokens=2)),
        dict(type="message_stop"))


def ws_send(conn, event):
    payload = json.dumps(event).encode()
    size = len(payload)
    header = bytes([0x81, size]) if size < 126 else b"\x81\x7e" + size.to_bytes(2, "big")
    conn.sendall(header + payload)


def ws_request(reader):
    opcode, length = reader.read(2)
    assert opcode == 0x81 and length & 0x80
    size = length & 0x7f
    if size >= 126:
        size = int.from_bytes(reader.read(2 if size == 126 else 8), "big")
    mask = reader.read(4)
    return json.loads(bytes(b ^ mask[i % 4] for i, b in enumerate(reader.read(size))))


class Injected(PlanCase):
    def update(self, **metadata):
        result = self.call("session.update_auth_token", **injected(2, **metadata))
        self.assertEqual(result, {"updated": True})

    def check_private(self):
        for token in ("fixture-bearer-1", "fixture-bearer-2"):
            self.assertNotIn(token.encode(), self.stderr)
            self.assertNotIn(token, json.dumps(self.events))
            for path in self.home.rglob("*"):
                if path.is_file():
                    self.assertNotIn(token.encode(), path.read_bytes(), path)
        for pattern in ("claude.json*", "chatgpt-accounts", "auth.json*", "antigravity-accounts",
                        "antigravity-subscription.json*"):
            self.assertFalse(list(self.home.glob(pattern)))

    def test_policy(self):
        with self.rpc(ANTHROPIC_API_KEY="fixture"):
            for provider, mode, auth in [
                ("pi", "plan", injected(1)), ("claude", "api-key", injected(1)),
                ("claude", "auto", injected(1)), ("codex", "plan", injected(1)),
                ("claude", "plan", injected(1) | dict(access_token="")),
                ("claude", "plan", injected(1) | dict(expires_at=0)),
                ("claude", "plan", injected(1) | dict(refresh_token="private-body")),
                ("claude", "plan", None),
            ]:
                error = self.call("session.open", False, harness=provider, model=MODELS[provider],
                                  auth_mode=mode, cwd=str(self.home), injected_auth=auth)
                self.assertNotIn("private-body", error)
            self.call("session.open", False, harness="codex", model=MODELS["claude"],
                      auth_mode="plan", cwd=str(self.home), injected_auth=injected(1, account_id="acct"))
            self.call("session.open", False, harness="claude", model=MODELS["claude"], base_url=self.url,
                      auth_mode="plan", cwd=str(self.home), injected_auth=injected(1))
            self.open("claude", auth_mode="api-key")
            self.call("session.update_auth_token", False, **injected(1))
        self.check_private()
        with self.rpc("--auth-mode", "api-key", ANTHROPIC_API_KEY="fixture"):
            self.call("session.open", False, harness="claude", model=MODELS["claude"],
                      cwd=str(self.home), injected_auth=injected(1), auth_mode="plan")
        self.check_private()

    def claude(self, index):
        conn = self.https("api.anthropic.com", "/v1/messages?beta=true")
        self.assertEqual(self.headers["Authorization"], f"Bearer fixture-bearer-{index}")
        self.assertIn("oauth-2025-04-20", self.headers["anthropic-beta"])
        self.assertNotIn("x-api-key", self.headers)
        return conn

    def test_claude_tool_turn(self):
        code = """import os
for i in (1, 2):
    secret = 'fixture-' + 'bearer-' + str(i)
    assert not any(secret in v for v in os.environ.values())
    print('python-output:', secret)
print(tools.Bash(command="env > shell.env; printf 'shell-output: fixture-%s-%s' bearer 2"))"""
        with self.rpc("--auth-mode", "plan", "--pre-tool-hook",
                      'cat >/dev/null; env > "$HOME/hook.env"; printf \'{"hookSpecificOutput":{"permissionDecision":"allow"}}\'',
                      ANTHROPIC_API_KEY="unused"):
            self.open("claude", injected_auth=injected(1), account="work")
            self.start()
            conn = self.claude(1)
            self.update()
            self.call("session.update_auth_token", False, access_token="", expires_at=2000000000)
            self.reply(conn, python_request(code))
            conn = self.claude(2)
            output = json.loads(self.data)["messages"][-1]["content"]
            self.assertEqual(str(output).count("python-output: [REDACTED]"), 2, output)
            self.assertIn("shell-output: [REDACTED]", str(output))
            self.reply(conn, message("done"))
            self.terminal()
            self.call("session.close", retire_pyrepl=True)
        for name in ("shell.env", "hook.env"):
            env = (self.home / name).read_bytes()
            self.assertIn(b"PATH=", env)
            self.assertNotIn(b"fixture-bearer-", env)
        self.check_private()

    def test_claude_unauthorized(self):
        with self.rpc():
            self.open("claude", auth_mode="plan", injected_auth=injected(1))
            self.start()
            self.reply(self.claude(1), '{"error":{"message":"private-body"}}', 401)
            self.terminal("run.failed")
            failure = next(e["payload"] for e in self.events if e.get("type") == "run.error")
            self.assertIn("401", failure["message"])
            self.assertIn("session.update_auth_token", failure["message"])
            self.assertNotIn("private-body", json.dumps(self.events))
            self.assertFalse(select.select([self.listener], [], [], 0)[0])
        self.check_private()

    def test_antigravity_tool_turn(self):
        with self.rpc():
            self.open("antigravity", auth_mode="plan", injected_auth=injected(1, project_id="project-one"))
            self.start()
            conn = self.https(*ANTIGRAVITY_STREAM)
            self.assertEqual(self.headers["Authorization"], "Bearer fixture-bearer-1")
            self.assertEqual(json.loads(self.data)["project"], "project-one")
            self.update(project_id="project-two")
            self.reply(conn, 'data: {"response":{"candidates":[{"content":{"role":"model","parts":'
                       '[{"functionCall":{"name":"python","args":{"code":"print(152*2)"}}}]},'
                       '"finishReason":"STOP"}]}}\n\n')
            conn = self.https(*ANTIGRAVITY_STREAM)
            self.assertEqual(self.headers["Authorization"], "Bearer fixture-bearer-2")
            body = json.loads(self.data)
            self.assertEqual(body["project"], "project-two")
            self.assertIn("304", str(body["request"]["contents"][-1]))
            self.reply(conn, 'data: {"response":{"candidates":[{"content":{"role":"model",'
                       '"parts":[{"text":"done"}]},"finishReason":"STOP"}]}}\n\n')
            self.terminal()
            self.call("session.close", retire_pyrepl=True)
        self.check_private()

    def test_antigravity_retry_rotates_auth_without_changing_the_request(self):
        with self.rpc():
            self.open("antigravity", auth_mode="plan", injected_auth=injected(1, project_id="project-one"))
            self.start()
            conn = self.https(*ANTIGRAVITY_STREAM)
            before = json.loads(self.data)
            self.assertEqual(before.pop("project"), "project-one")
            self.update()
            self.reply(conn, "{}", 503)
            conn = self.https(*ANTIGRAVITY_STREAM)
            self.assertEqual(self.headers["Authorization"], "Bearer fixture-bearer-2")
            self.assertEqual(json.loads(self.data), before)
            self.reply(conn, 'data: {"response":{"candidates":[{"content":{"role":"model",'
                       '"parts":[{"text":"done"}]},"finishReason":"STOP"}]}}\n\n')
            self.terminal()
        self.check_private()

    def handshake(self, i):
        conn = self.https("chatgpt.com", "/backend-api/codex/responses")
        self.assertEqual(self.headers["Authorization"], f"Bearer fixture-bearer-{i}")
        self.assertEqual(self.headers["ChatGPT-Account-Id"], f"account-{i}")
        key = self.headers["Sec-WebSocket-Key"] + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
        accept = base64.b64encode(hashlib.sha1(key.encode()).digest()).decode()
        conn.sendall(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                      f"Connection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n").encode())
        return conn

    def websocket(self, i):
        conn = self.handshake(i)
        with conn.makefile("rb") as reader:
            request = ws_request(reader)
            if request.get("generate") is False:
                ws_send(conn, dict(type="response.completed", response=dict(id="warmup")))
                request = ws_request(reader)
        self.assertEqual(request["type"], "response.create")
        return conn, request

    def test_codex_live_socket(self):
        with self.rpc():
            self.open("codex", auth_mode="plan", injected_auth=injected(1, account_id="account-1"))
            self.start()
            first, _ = self.websocket(1)
            self.handshake(1)
            self.update(account_id="account-2")
            item = dict(type="function_call", name="python", call_id="py1",
                        arguments=json.dumps(dict(code="print(689 * 7)")))
            ws_send(first, dict(type="response.output_item.done", item=item))
            ws_send(first, dict(type="response.completed", response=dict(id="first", output=[item])))
            second, request = self.websocket(2)
            self.assertIn("4823", str(request["input"]))
            item = dict(type="message", role="assistant", content=[dict(type="output_text", text="done")])
            ws_send(second, dict(type="response.output_item.done", item=item))
            ws_send(second, dict(type="response.completed", response=dict(id="last", output=[item])))
            self.terminal()
            self.call("session.close", retire_pyrepl=True)
        self.check_private()

    def test_codex_https_fallback(self):
        with self.rpc():
            self.open("codex", auth_mode="plan", injected_auth=injected(1, account_id="account-1"))
            endpoint = ("chatgpt.com", "/backend-api/codex/responses")
            self.start()
            self.reply(self.https(*endpoint), "{}", 426)
            for i in (1, 2):
                if i == 2:
                    self.update(account_id="account-2")
                    self.start("next")
                conn = self.https(*endpoint)
                self.assertNotIn("Upgrade", self.headers)
                self.assertEqual(self.headers["Authorization"], f"Bearer fixture-bearer-{i}")
                self.assertEqual(self.headers["ChatGPT-Account-Id"], f"account-{i}")
                self.reply(conn, responses())
                self.terminal()
        self.check_private()


if __name__ == "__main__":
    unittest.main(verbosity=2)
