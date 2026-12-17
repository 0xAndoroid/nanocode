import base64
import contextlib
import gzip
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

import os
import socket

BINARY = Path(sys.argv.pop(1)).resolve()
RENEWAL = Path(sys.argv.pop(1)).resolve()


CLAUDE_BINDING = "VRaMPVzLo8ZuzmpeFENCOPBz_-s6XHPye6-AwLFu2rw"
PROVIDERS = ("claude", "codex", "antigravity")
HOSTS = ("platform.claude.com", "api.anthropic.com", "auth.openai.com", "chatgpt.com",
         "oauth2.googleapis.com", "daily-cloudcode-pa.googleapis.com")
TOKEN_ENDPOINT = dict(claude=("platform.claude.com", "/v1/oauth/token"),
                      codex=("auth.openai.com", "/oauth/token"),
                      antigravity=("oauth2.googleapis.com", "/token"))
METADATA = dict(claude={}, codex=dict(account_id="account-one"),
                antigravity=dict(project_id="project-one"))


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


class PlanCase(unittest.TestCase):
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


    def reply(self, conn, text, status=200, headers=""):
        body = text.encode()
        mime = "text/event-stream" if status == 200 else "application/json"
        with conn:
            conn.sendall((f"HTTP/1.1 {status} Response\r\nContent-Type: {mime}\r\n"
                          f"{headers}Connection: close\r\nContent-Length: {len(body)}\r\n\r\n").encode() + body)


class Renewal(PlanCase):
    @contextlib.contextmanager
    def reader(self, provider, account="work", ttl=None):
        args = [RENEWAL, provider, (account or "default").strip(), str(600 if ttl is None else ttl)]
        with subprocess.Popen(args, cwd=self.home, env=self.env, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            try:
                yield proc
            finally:
                if proc.poll() is None:
                    proc.kill()

    def result(self, proc, expected):
        stdout, stderr = proc.communicate(input=expected.encode() if expected else b"", timeout=10)
        for sentinel in [b"fixture-refresh", b"fixture-rotated", b"fixture-id", b"private-body"]:
            self.assertNotIn(sentinel, stdout + stderr)
        if expected is None:
            self.assertNotEqual(proc.returncode, 0)
            self.assertEqual(stdout, b"")
            self.assertTrue(stderr)
            return
        self.assertEqual(proc.returncode, 0, stderr)
        self.assertNotIn(expected.encode(), stdout + stderr)
        return int(stdout)

    def cached_result(self, proc, expected):
        ready, _, _ = select.select([proc.stdout, self.listener], [], [], 10)
        if self.listener in ready:
            conn, _ = self.listener.accept()
            conn.close()
            self.fail("unexpected refresh request")
        self.assertIn(proc.stdout, ready)
        return self.result(proc, expected)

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
                with self.subTest(provider=provider, account=account), self.reader(provider, account) as proc:
                    self.assertEqual(self.result(proc, access), expiry)

    def test_refresh_and_reuse(self):
        for provider in PROVIDERS:
            start = int(time.time())
            old = login(self.home, provider, start + 480, "work")
            with self.subTest(provider=provider), self.reader(provider, " work ", ttl=120) as proc:
                self.assertEqual(self.result(proc, old), start + 480)
            with self.reader(provider) as proc:
                access = self.refresh(provider)
                result = self.result(proc, access)
            self.assertLessEqual(start + 3600, result)
            self.assertLessEqual(result, int(time.time()) + 3600)
            with self.reader(provider) as proc:
                self.assertEqual(self.result(proc, access), result)
            files = dict(claude="claude.json.*", codex="chatgpt-accounts/work.json",
                         antigravity="antigravity-accounts/work.json")
            self.assertTrue(any(b"fixture-rotated" in p.read_bytes()
                                for p in self.home.glob(files[provider])))

    def test_opaque_codex_expiry_survives_a_reload(self):
        login(self.home, "codex", int(time.time()) - 1, "work")
        start = int(time.time())
        with self.reader("codex") as proc:
            conn = self.https(*TOKEN_ENDPOINT["codex"])
            self.reply(conn, '{"access_token":"fixture-opaque","expires_in":3600,'
                       '"refresh_token":"fixture-rotated"}')
            result = self.result(proc, "fixture-opaque")
        self.assertLessEqual(start + 3600, result)
        self.assertLessEqual(result, int(time.time()) + 3600)
        with self.reader("codex") as proc:
            self.assertEqual(self.result(proc, "fixture-opaque"), result)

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
        with self.reader("codex") as proc:
            result = self.cached_result(proc, "fixture-opaque")
        self.assertLessEqual(start + 3600, result)
        self.assertLessEqual(result, int(time.time()) + 3600)

    def test_missing_and_revoked(self):
        for provider in PROVIDERS:
            with self.subTest(provider=provider), self.reader(provider) as proc:
                self.result(proc, None)
            login(self.home, provider, int(time.time()) - 1, "work")
            with self.reader(provider) as proc:
                self.refresh(provider, "refresh_token_reused" if provider == "codex" else "invalid_grant")
                self.result(proc, None)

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
            with self.subTest(provider=provider), self.reader(provider) as proc:
                self.assertEqual(self.cached_result(proc, cached), now + 600)

    def test_zero_threshold_refreshes_expired_tokens(self):
        for provider in PROVIDERS:
            login(self.home, provider, int(time.time()) - 1, "work")
            with self.subTest(provider=provider), self.reader(provider, ttl=0) as proc:
                access = self.refresh(provider)
                self.result(proc, access)

    def wait_for_refresh_lock(self, first, second):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            self.assertIsNone(second.poll(), "second reader exited during refresh")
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
        self.fail("second reader did not enter the account lock")

    def test_concurrent_readers_share_one_refresh(self):
        for provider, seed, ttl in (("claude", 480, None), ("codex", 900, 1200), ("antigravity", 900, 1200)):
            login(self.home, provider, int(time.time()) + seed, "work")
            with self.subTest(provider=provider), self.reader(provider, ttl=ttl) as first:
                conn = self.https(*TOKEN_ENDPOINT[provider])
                with self.reader(provider) as second:
                    self.wait_for_refresh_lock(first, second)
                    access = self.refresh(provider, conn=conn, lifetime=599)
                    result = self.result(first, access)
                    self.assertEqual(self.cached_result(second, access), result)
                    self.assertFalse(select.select([self.listener], [], [], 0)[0])

    def test_concurrent_readers_share_failure_then_retry(self):
        for provider in PROVIDERS:
            with self.subTest(provider=provider):
                login(self.home, provider, int(time.time()) + 480, "work")
                with self.reader(provider) as first:
                    conn = self.https(*TOKEN_ENDPOINT[provider])
                    self.assertEqual(self.method, "POST")
                    with self.reader(provider) as second:
                        self.wait_for_refresh_lock(first, second)
                        failure = '{"error":"temporarily_unavailable","error_description":"private-body"}'
                        self.reply(conn, failure, 503)
                        self.result(first, None)
                        repeated = self.listener in select.select([self.listener, second.stdout], [], [], 10)[0]
                        if repeated:
                            self.reply(self.https(*TOKEN_ENDPOINT[provider]), failure, 503)
                        self.result(second, None)
                        self.assertFalse(repeated, "waiter repeated the failed refresh")
                with self.reader(provider) as retry:
                    access = self.refresh(provider)
                    self.result(retry, access)

    def test_claude_rechecks_ttl_after_profile_recovery(self):
        login(self.home, "claude", int(time.time()) + 480, "work")
        with self.reader("claude") as first:
            conn = self.https(*TOKEN_ENDPOINT["claude"])
            self.reply(conn, '{"access_token":"fixture-short","expires_in":480,'
                       '"scope":"user:profile user:inference","refresh_token":"fixture-rotated"}')
            self.profile("fixture-short", 503)
            self.result(first, None)
        with self.reader("claude") as retry:
            self.profile("fixture-short")
            self.assertIn(self.listener, select.select([self.listener, retry.stdout], [], [], 10)[0])
            access = self.refresh("claude", expected="fixture-rotated")
            self.result(retry, access)


if __name__ == "__main__":
    unittest.main(verbosity=2)
