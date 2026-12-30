import base64
import contextlib
import gzip
import http.client
import json
import os
from pathlib import Path
import select
import socket
import ssl
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.parse import parse_qs, urlsplit

BINARY = Path(sys.argv.pop(1)).resolve()
RENEWAL = Path(sys.argv.pop(1)).resolve()


CLAUDE_BINDING = "VRaMPVzLo8ZuzmpeFENCOPBz_-s6XHPye6-AwLFu2rw"
PROVIDERS = ("claude", "codex", "antigravity")
HOSTS = ("platform.claude.com", "api.anthropic.com", "auth.openai.com", "oauth2.googleapis.com")
TOKEN_ENDPOINT = dict(claude=("platform.claude.com", "/v1/oauth/token"),
                      codex=("auth.openai.com", "/oauth/token"),
                      antigravity=("oauth2.googleapis.com", "/token"))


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
                        refresh_token="fixture-refresh", account_id="account-one"))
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
        subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-pkeyopt", "ec_param_enc:named_curve",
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
        self.env = dict(HOME=directory.name, PATH=os.environ["PATH"], TMPDIR=directory.name,
                        HTTPS_PROXY=f"http://127.0.0.1:{self.listener.getsockname()[1]}", SSL_CERT_FILE=str(self.cert))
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

    def reply(self, conn, text, status=200):
        body = text.encode()
        with conn:
            conn.sendall((f"HTTP/1.1 {status} Response\r\nContent-Type: application/json\r\n"
                          f"Connection: close\r\nContent-Length: {len(body)}\r\n\r\n").encode() + body)


class Renewal(PlanCase):
    @contextlib.contextmanager
    def reader(self, provider, account="work"):
        args = [RENEWAL, provider, account]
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
        self.assertEqual(stdout, b"")
        if expected is None:
            self.assertEqual(proc.returncode, 1)
            self.assertTrue(stderr)
            self.assertNotIn(b"fixture", stderr)
        else:
            self.assertEqual(proc.returncode, 0, stderr)
            self.assertNotIn(expected.encode(), stderr)

    def refresh(self, provider, error=None, *, conn=None, expected="fixture-refresh"):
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
        access = jwt(int(time.time()) + 3600) if provider == "codex" else "fixture-fresh"
        self.reply(conn, json.dumps(dict(access_token=access, expires_in=3600,
                   scope="user:profile user:inference", refresh_token="fixture-rotated")))
        if provider == "claude":
            self.profile(access)
        return access

    def profile(self, access, status=200):
        conn = self.https("api.anthropic.com", "/api/oauth/profile")
        self.assertEqual(self.headers["Authorization"], "Bearer " + access)
        body = '{"account":{"uuid":"acct"},"organization":{"uuid":"org"}}' if status == 200 else '{}'
        self.reply(conn, body, status)

    def test_refresh_and_reuse(self):
        files = dict(claude="claude.json.*", codex="auth.json", antigravity="antigravity-subscription.json")
        for provider in PROVIDERS:
            with self.subTest(provider=provider):
                login(self.home, provider, int(time.time()) - 1, "default")
                with self.reader(provider, "default") as proc:
                    access = self.refresh(provider)
                    self.result(proc, access)
                with self.reader(provider, "default") as proc:
                    self.result(proc, access)
                self.assertTrue(any(b"fixture-rotated" in p.read_bytes()
                                    for p in self.home.glob(files[provider])))

    def check_codex_expiry(self, start, lifetime):
        record = json.loads((self.home / "chatgpt-accounts/work.json").read_text())
        expiry = record["tokens"]["expires_at"]
        self.assertLessEqual(start + lifetime, expiry)
        self.assertLessEqual(expiry, int(time.time()) + lifetime)

    def test_opaque_codex_expiry_survives_a_reload(self):
        login(self.home, "codex", int(time.time()) - 1, "work")
        start = int(time.time())
        with self.reader("codex") as proc:
            conn = self.https(*TOKEN_ENDPOINT["codex"])
            self.reply(conn, '{"access_token":"fixture-opaque","expires_in":60,'
                       '"refresh_token":"fixture-rotated"}')
            self.result(proc, "fixture-opaque")
        self.check_codex_expiry(start, 60)
        with self.reader("codex") as proc:
            access = self.refresh("codex", expected="fixture-rotated")
            self.result(proc, access)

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
            self.result(proc, "fixture-opaque")
        self.check_codex_expiry(start, 3600)

    def test_missing_and_revoked(self):
        for provider in PROVIDERS:
            with self.subTest(provider=provider), self.reader(provider) as proc:
                self.result(proc, None)
            login(self.home, provider, int(time.time()) - 1, "work")
            with self.reader(provider) as proc:
                self.refresh(provider, "refresh_token_reused" if provider == "codex" else "invalid_grant")
                self.result(proc, None)

    def fixed_clock(self, now):
        clock = self.home / "clock.so"
        subprocess.run(["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", clock, "-ldl"],
                       input=f"""
#include <dlfcn.h>
#include <time.h>
#include <unistd.h>
#if defined(__APPLE__)
static int fixed_clock_gettime(clockid_t id, struct timespec *ts) {{
    if (id == CLOCK_REALTIME) {{
        *ts = (struct timespec){{.tv_sec = {now} + (access("tick", F_OK) == 0)}};
        return 0;
    }}
    return clock_gettime(id, ts);
}}
__attribute__((used)) static struct {{
    const void *replacement;
    const void *replacee;
}} interpose[] __attribute__((section("__DATA,__interpose"))) = {{
    {{(const void *)fixed_clock_gettime, (const void *)clock_gettime}},
}};
#else
int clock_gettime(clockid_t id, struct timespec *ts) {{
    if (id == CLOCK_REALTIME) {{
        *ts = (struct timespec){{.tv_sec = {now} + (access("tick", F_OK) == 0)}};
        return 0;
    }}
    int (*next)(clockid_t, struct timespec *) = dlsym(RTLD_NEXT, "clock_gettime");
    return next(id, ts);
}}
#endif
""", text=True, check=True)
        if sys.platform == "darwin":
            self.env["DYLD_INSERT_LIBRARIES"] = str(clock)
        else:
            self.env["LD_PRELOAD"] = str(clock)

    def test_invalid_claude_account_leaves_tls_unset(self):
        subprocess.run([RENEWAL, "invalid-claude", "bad/name"], cwd=self.home, env=self.env,
                       check=True, timeout=10)

    def test_opaque_codex_lifetime_starts_after_the_credential_reread(self):
        now = int(time.time())
        self.fixed_clock(now)
        login(self.home, "codex", now - 1, "work")
        slot = self.home / "chatgpt-accounts/work.json"
        with self.reader("codex") as proc:
            conn = self.https(*TOKEN_ENDPOINT["codex"])
            slot.rename(self.home / "saved")
            os.mkfifo(slot, 0o600)
            self.reply(conn, '{"access_token":"fixture-opaque","expires_in":301}')
            subprocess.run(["sh", "-ec", 'exec 3>"$1"; mv saved "$1"; touch tick; cat "$1" >&3',
                            "reread", slot], cwd=self.home, timeout=10, check=True)
            self.result(proc, "fixture-opaque")
        self.assertEqual(json.loads(slot.read_text())["tokens"]["expires_at"], now + 302)
        with self.reader("codex") as proc:
            self.result(proc, "fixture-opaque")

    def test_refresh_at_client_margin(self):
        now = int(time.time())
        self.fixed_clock(now)
        for provider, margin in (("claude", 300), ("codex", 300), ("antigravity", 60)):
            with self.subTest(provider=provider):
                cached = login(self.home, provider, now + margin + 1, "work")
                with self.reader(provider) as proc:
                    self.result(proc, cached)
                login(self.home, provider, now + margin, "work")
                with self.reader(provider) as proc:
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
        for provider in ("codex", "antigravity"):
            login(self.home, provider, int(time.time()) - 1, "work")
            with self.subTest(provider=provider), self.reader(provider) as first:
                conn = self.https(*TOKEN_ENDPOINT[provider])
                with self.reader(provider) as second:
                    self.wait_for_refresh_lock(first, second)
                    access = self.refresh(provider, conn=conn)
                    self.result(first, access)
                    self.result(second, access)
                    self.assertFalse(select.select([self.listener], [], [], 0)[0])

    def test_transient_failure_then_retry(self):
        for provider in PROVIDERS:
            with self.subTest(provider=provider):
                cached = login(self.home, provider, int(time.time()) + 60, "work")
                with self.reader(provider) as first:
                    conn = self.https(*TOKEN_ENDPOINT[provider])
                    self.assertEqual(self.method, "POST")
                    self.reply(conn, '{"error":"temporarily_unavailable","error_description":"private-body"}', 503)
                    self.result(first, cached if provider == "codex" else None)
                with self.reader(provider) as retry:
                    access = self.refresh(provider)
                    self.result(retry, access)

    def test_claude_resumes_profile_validation(self):
        login(self.home, "claude", int(time.time()) - 1, "work")
        with self.reader("claude") as first:
            conn = self.https(*TOKEN_ENDPOINT["claude"])
            self.reply(conn, '{"access_token":"fixture-short","expires_in":480,'
                       '"scope":"user:profile user:inference","refresh_token":"fixture-rotated"}')
            self.profile("fixture-short", 503)
            self.result(first, None)
        with self.reader("claude") as retry:
            self.profile("fixture-short")
            self.result(retry, "fixture-short")


if __name__ == "__main__":
    unittest.main(verbosity=2)
