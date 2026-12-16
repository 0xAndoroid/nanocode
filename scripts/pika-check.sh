#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export SHIPPY_REMOTE_BUILD=0 CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-8}

python3 - "$@" <<'PY'
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tomllib

parser = argparse.ArgumentParser(description="Check Pika changes against the fork point.")
parser.add_argument("--base", help="reference to compare against (default: origin/master, upstream/master, HEAD~1)")
parser.add_argument("--release", action=argparse.BooleanOptionalAction, default=True)
args = parser.parse_args()
jobs = os.environ["CARGO_BUILD_JOBS"]


def git(*args):
    return subprocess.check_output(["git", *args], text=True)


base = args.base or next(
    (ref for ref in ("origin/master", "upstream/master")
     if subprocess.run(["git", "rev-parse", "--verify", "--quiet", ref], stdout=subprocess.DEVNULL).returncode == 0),
    "HEAD~1",
)
fork = git("merge-base", base, "HEAD").strip()
print(f"Checking against {base} at {fork}", flush=True)
changed = git("diff", "--no-ext-diff", "--name-only", "-z", "--no-renames", fork, "--").split("\0")
packages = set()
lines = {}
failed = False
for name in filter(None, changed):
    path = Path(name)
    for directory in path.parents:
        manifest = directory / "Cargo.toml"
        if manifest.is_file():
            package = tomllib.loads(manifest.read_text()).get("package")
            if package:
                packages.add(package["name"])
            break
    if path.suffix != ".rs" or not path.is_file():
        continue
    patch = git("diff", "--no-ext-diff", "--no-color", "-U0", "--no-renames", fork, "--", name)
    added = set()
    for start, count in re.findall(r"^@@ -[0-9,]+ \+(\d+)(?:,(\d+))? @@", patch, re.M):
        added.update(range(int(start), int(start) + int(count or 1)))
    lines[name] = added
    source = path.read_text()
    for match in re.finditer(r"#\s*!?\s*\[\s*(?:cfg_attr\s*\([^\]]*?,\s*)?allow\s*\([^\]]*\]", source):
        first = source.count("\n", 0, match.start()) + 1
        if added.intersection(range(first, first + match.group().count("\n") + 1)):
            print(f"{name}:{first}: new allow attribute")
            failed = True

if lines:
    subprocess.run(["rustfmt", "--edition", "2024", "--check", "--config", "skip_children=true",
                    *lines], check=True)
print(f"rustfmt: {len(lines)} changed Rust files passed", flush=True)

if packages:
    print(f"Clippy: {', '.join(sorted(packages))}", flush=True)
    command = ["cargo", "clippy", "-q", "--locked", "--message-format=json", "-j", jobs,
               "--all-targets", "--no-deps"]
    for package in sorted(packages):
        command.extend(["-p", package])
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as cargo:
        for line in cargo.stdout:
            event = json.loads(line)
            if event["reason"] != "compiler-message":
                continue
            message = event["message"]
            if message["level"] == "error" or (
                message["level"] == "warning" and any(
                    span["is_primary"] and lines.get(os.path.relpath(span["file_name"]), set()).intersection(
                        range(span["line_start"], span["line_end"] + 1)
                    ) for span in message["spans"]
                )
            ):
                print(message["rendered"])
                failed = True
        if cargo.wait():
            raise SystemExit(cargo.returncode)
if failed:
    raise SystemExit("Pika lint checks failed")
print("No changed-line warnings or new allow attributes", flush=True)

for name in (
    "home", "process", "code-mode", "tool-host", "agent", "gates",
    "backend-claude-client", "backend-claude",
    "backend-codex-client",
    "backend-codex", "backend-antigravity-client", "backend-antigravity", "backend-pi", "cli",
):
    command = ["cargo", "nextest", "run", "--cargo-quiet", "--locked", "--build-jobs", jobs,
               "-p", f"nanocode-{name}"]
    if name == "tool-host":
        command.append("--test-threads=1")
    subprocess.run(command, check=True)
print("Checking Code Mode and tool host for wasm32-unknown-unknown", flush=True)
subprocess.run(["cargo", "check", "--message-format=short", "--locked", "-j", jobs,
                "--lib", "--target", "wasm32-unknown-unknown",
                "-p", "nanocode-code-mode", "-p", "nanocode-tool-host"], check=True)
if args.release:
    print("Building nanocode-cli --release", flush=True)
    subprocess.run(["cargo", "build", "-q", "--message-format=short", "--locked", "-j", jobs,
                    "--release", "-p", "nanocode-cli"], check=True)
    target = Path(os.environ.get("CARGO_TARGET_DIR", "target"))
    for suite in ("rpc_sessions", "rpc_injected_auth"):
        subprocess.run(["python3", "-B", f"bin/nanocode/tests/{suite}.py",
                        str(target / "release" / "nanocode")], check=True)
print("Pika checks passed")
PY
