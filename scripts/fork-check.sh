#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export SHIPPY_REMOTE_BUILD=0 CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-8}

python3 - "$@" <<'PY'
import argparse
import difflib
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib

parser = argparse.ArgumentParser(description="Check changes against the fork point or staged index.")
parser.add_argument("--base", help="reference to compare against (default: origin/master, upstream/master, HEAD~1)")
parser.add_argument("--staged", action="store_true", help="check staged index changes instead of fork diff")
parser.add_argument("--tests", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--release", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--sim", action=argparse.BooleanOptionalAction, default=True)
args = parser.parse_args()
jobs = os.environ["CARGO_BUILD_JOBS"]

RUST_INPUT_NAMES = {
    "Cargo.toml", "Cargo.lock", "rust-toolchain", "rust-toolchain.toml",
    "rustfmt.toml", ".rustfmt.toml", "clippy.toml", ".clippy.toml",
    ".cargo/config", ".cargo/config.toml",
}
WORKSPACE_CLIPPY_NAMES = {
    "Cargo.lock", "rust-toolchain", "rust-toolchain.toml",
    "clippy.toml", ".clippy.toml",
    ".cargo/config", ".cargo/config.toml",
}


def is_cargo_config(path):
    posix = path.as_posix()
    return posix in (".cargo/config", ".cargo/config.toml") or posix.endswith(
        ("/.cargo/config", "/.cargo/config.toml")
    )


def is_rust_input(path):
    return path.suffix == ".rs" or path.name in RUST_INPUT_NAMES or is_cargo_config(path)


def is_workspace_clippy_input(path):
    return path.name in WORKSPACE_CLIPPY_NAMES or is_cargo_config(path)


def git(*git_args):
    return subprocess.check_output(["git", *git_args], text=True)


def git_bytes(*git_args):
    return subprocess.check_output(["git", *git_args])


def read_text(rel_path):
    if args.staged:
        proc = subprocess.run(["git", "show", f":{rel_path}"], capture_output=True, text=True)
        if proc.returncode == 0:
            return proc.stdout
    path = Path(rel_path)
    return path.read_text(encoding="utf-8") if path.is_file() else None


@lru_cache(None)
def read_toml(rel_path):
    text = read_text(rel_path)
    if text is None:
        return {}
    try:
        return tomllib.loads(text)
    except Exception:
        return {}


def edition_for(rel_path):
    cur = Path(rel_path).parent
    pkg_edition = None
    while True:
        manifest = (cur / "Cargo.toml").as_posix() if cur != Path(".") else "Cargo.toml"
        data = read_toml(manifest)
        if data:
            pkg = data.get("package")
            if pkg_edition is None and isinstance(pkg, dict):
                ed = pkg.get("edition")
                if isinstance(ed, str):
                    return ed
                if isinstance(ed, dict) and ed.get("workspace"):
                    pkg_edition = "workspace"
                else:
                    return "2015"
            ws_ed = data.get("workspace", {}).get("package", {}).get("edition")
            if isinstance(ws_ed, str) and pkg_edition == "workspace":
                return ws_ed
        if cur == Path(".") or cur.parent == cur:
            break
        cur = cur.parent
    return "2015"


def added_lines_from_patch(patch):
    added = set()
    for start, count in re.findall(r"^@@ -[0-9,]+ \+(\d+)(?:,(\d+))? @@", patch, re.M):
        n = int(count) if count else 1
        s = int(start)
        if n == 0:
            added.add(max(1, s))
            added.add(s + 1)
        else:
            added.update(range(s, s + n))
    return added


def check_rustfmt_changed(sources, added_files, changed_lines):
    if not shutil.which("rustfmt"):
        raise SystemExit("rustfmt is not installed")
    fmt_failed = False
    for name in sorted(sources):
        original = sources[name]
        edition = edition_for(name)
        proc = subprocess.run(
            ["rustfmt", "--edition", edition, "--config", "skip_children=true",
             "--emit", "stdout", "--quiet"],
            input=original,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            if proc.stderr:
                sys.stderr.write(proc.stderr)
            else:
                sys.stderr.write(f"rustfmt failed on {name} (exit {proc.returncode})\n")
            fmt_failed = True
            continue
        formatted = proc.stdout
        if original == formatted:
            continue
        orig_lines = original.splitlines(keepends=True)
        fmt_lines = formatted.splitlines(keepends=True)
        touched = None if name in added_files else changed_lines[name]
        matcher = difflib.SequenceMatcher(None, orig_lines, fmt_lines, autojunk=False)
        bad_ops = []
        for op in matcher.get_opcodes():
            tag, i1, i2, _j1, _j2 = op
            if tag == "equal":
                continue
            if touched is None:
                bad_ops.append(op)
            elif tag == "insert":
                if touched.intersection({max(1, i1), min(max(1, len(orig_lines)), i1 + 1)}):
                    bad_ops.append(op)
            elif touched.intersection(range(i1 + 1, i2 + 1)):
                bad_ops.append(op)
        if bad_ops:
            fmt_failed = True
            sys.stderr.write(f"Diff in {name}:\n")
            for tag, i1, i2, j1, j2 in bad_ops:
                ctx_pre = max(0, i1 - 2)
                ctx_post = min(len(orig_lines), i2 + 2)
                sys.stderr.write(f"@@ -{i1 + 1},{i2 - i1} +{j1 + 1},{j2 - j1} @@\n")
                for line in orig_lines[ctx_pre:i1]:
                    sys.stderr.write(" " + line + ("" if line.endswith("\n") else "\n"))
                if tag in ("replace", "delete"):
                    for line in orig_lines[i1:i2]:
                        sys.stderr.write("-" + line + ("" if line.endswith("\n") else "\n"))
                if tag in ("replace", "insert"):
                    for line in fmt_lines[j1:j2]:
                        sys.stderr.write("+" + line + ("" if line.endswith("\n") else "\n"))
                for line in orig_lines[i2:ctx_post]:
                    sys.stderr.write(" " + line + ("" if line.endswith("\n") else "\n"))
    if fmt_failed:
        raise SystemExit("rustfmt check failed on changed lines")


REPO_ROOT = os.path.realpath(".")


def diagnostic_relpath(file_name, workspace_root):
    resolved = os.path.realpath(os.path.join(workspace_root, file_name))
    return Path(os.path.relpath(resolved, REPO_ROOT)).as_posix()


def nearest_manifest(path):
    for directory in path.parents:
        candidate = (directory / "Cargo.toml") if directory != Path(".") else Path("Cargo.toml")
        if candidate.is_file():
            return candidate
    return Path("Cargo.toml")


ROOT_MANIFEST_REAL = os.path.realpath("Cargo.toml")


def load_root_graph_packages():
    proc = subprocess.run(
        ["cargo", "metadata", "--locked", "--format-version", "1"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        if proc.stderr:
            sys.stderr.write(proc.stderr)
        raise SystemExit(proc.returncode)
    meta = json.loads(proc.stdout)
    ws_members = set(meta["workspace_members"])
    name_counts = {}
    for pkg in meta["packages"]:
        name_counts[pkg["name"]] = name_counts.get(pkg["name"], 0) + 1
    by_manifest = {}
    for pkg in meta["packages"]:
        spec = pkg["name"] if name_counts[pkg["name"]] == 1 else pkg["id"]
        by_manifest[os.path.realpath(pkg["manifest_path"])] = (spec, pkg["id"] in ws_members)
    return by_manifest


def resolve_clippy_targets(rust_inputs):
    manifest_cache = {}
    root_graph = None
    targets = {}
    for path in rust_inputs:
        manifest = nearest_manifest(path)
        manifest_real = os.path.realpath(manifest)
        cached = manifest_cache.get(manifest_real)
        if cached is None:
            proc = subprocess.run(
                ["cargo", "metadata", "--no-deps", "--format-version", "1", "--manifest-path", manifest.as_posix()],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                if proc.stderr:
                    sys.stderr.write(proc.stderr)
                raise SystemExit(proc.returncode)
            meta = json.loads(proc.stdout)
            ws_root_real = os.path.realpath(meta["workspace_root"])
            ws_manifest_real = os.path.realpath(os.path.join(ws_root_real, "Cargo.toml"))
            pkg_by_manifest = {os.path.realpath(pkg["manifest_path"]): pkg["name"] for pkg in meta["packages"]}
            cached = (ws_root_real, ws_manifest_real, pkg_by_manifest)
            manifest_cache[manifest_real] = cached
            manifest_cache[ws_manifest_real] = cached
            for pkg_manifest_real in pkg_by_manifest:
                manifest_cache[pkg_manifest_real] = cached
        ws_root_real, ws_manifest_real, pkg_by_manifest = cached
        has_own_lock = os.path.isfile(os.path.join(ws_root_real, "Cargo.lock"))
        if ws_manifest_real != ROOT_MANIFEST_REAL and not has_own_lock:
            if root_graph is None:
                root_graph = load_root_graph_packages()
            root_match = root_graph.get(manifest_real)
            root_specs = []
            if root_match is not None and not root_match[1]:
                root_specs = [root_match[0]]
            elif manifest_real == ws_manifest_real or manifest_real not in pkg_by_manifest:
                root_specs = [
                    root_graph[pm][0]
                    for pm in pkg_by_manifest
                    if pm in root_graph and not root_graph[pm][1]
                ]
            if root_specs:
                entry = targets.setdefault(
                    "Cargo.toml",
                    {"workspace_root": REPO_ROOT, "all": False, "packages": set(), "extra_packages": set()},
                )
                entry["extra_packages"].update(root_specs)
                continue
        ws_manifest_rel = Path(os.path.relpath(ws_manifest_real, REPO_ROOT)).as_posix()
        entry = targets.setdefault(
            ws_manifest_rel,
            {"workspace_root": ws_root_real, "all": False, "packages": set(), "extra_packages": set()},
        )
        pkg_name = pkg_by_manifest.get(manifest_real)
        if (
            is_workspace_clippy_input(path)
            or (path.name == "Cargo.toml" and manifest_real == ws_manifest_real)
            or pkg_name is None
        ):
            entry["all"] = True
        else:
            entry["packages"].add(pkg_name)
    return targets


def run_clippy(manifest_path, workspace_root, scope_args, changed_lines):
    command = [
        "cargo", "clippy", "-q", "--locked", "--message-format=json", "-j", jobs,
        "--all-targets", "--no-deps",
    ]
    if manifest_path != "Cargo.toml":
        command.extend(["--manifest-path", manifest_path])
    command.extend(scope_args)
    found_issue = False
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as cargo:
        for line in cargo.stdout:
            event = json.loads(line)
            if event.get("reason") != "compiler-message":
                continue
            message = event["message"]
            if message["level"] == "error" or (
                message["level"] == "warning" and any(
                    span["is_primary"] and changed_lines.get(
                        diagnostic_relpath(span["file_name"], workspace_root), set()
                    ).intersection(
                        range(span["line_start"], span["line_end"] + 1)
                    ) for span in message["spans"]
                )
            ):
                sys.stderr.write(message["rendered"])
                found_issue = True
        if cargo.wait():
            raise SystemExit(cargo.returncode)
    return found_issue


if args.staged:
    raw = git_bytes("diff", "--cached", "--no-ext-diff", "--raw", "-z", "--no-abbrev", "--find-renames")
else:
    base = args.base or next(
        (ref for ref in ("origin/master", "upstream/master")
         if subprocess.run(["git", "rev-parse", "--verify", "--quiet", ref], stdout=subprocess.DEVNULL).returncode == 0),
        "HEAD~1",
    )
    fork = git("merge-base", base, "HEAD").strip()
    print(f"Checking against {base} at {fork}", flush=True)
    raw = git_bytes("diff", "--no-ext-diff", "--raw", "-z", "--no-abbrev", "--find-renames", fork, "--")

rust_inputs = []
sources = {}
lines = {}
added_files = set()
staged_rust_paths = []
deleted_rust_paths = []
has_rust_input = False
failed = False

records = iter(raw.split(b"\0"))
for header in records:
    if not header:
        break
    old_mode, new_mode, old_sha, new_sha, status_b = header.split()
    status = status_b.decode("ascii")
    old_path = os.fsdecode(next(records))
    name = os.fsdecode(next(records)) if status[0] in ("R", "C") else old_path
    path = Path(name)
    if is_rust_input(path):
        has_rust_input = True
        rust_inputs.append(path)
        if args.staged:
            if status[0] == "D":
                deleted_rust_paths.append(name)
            else:
                staged_rust_paths.append(name)
    if status[0] == "D" or not new_mode.startswith(b"100") or path.suffix != ".rs":
        continue
    source = read_text(name)
    if source is None:
        continue
    sources[name] = source
    if status[0] == "A":
        added_files.add(name)
        added = set(range(1, len(source.splitlines()) + 1))
    elif args.staged:
        patch = git("diff", "--no-ext-diff", "--no-textconv", "--no-color", "--text",
                    "-U0", "--inter-hunk-context=0", old_sha.decode("ascii"), new_sha.decode("ascii"))
        added = added_lines_from_patch(patch)
    else:
        paths = [old_path, name] if status[0] in ("R", "C") else [name]
        patch = git("diff", "--no-ext-diff", "--no-textconv", "--no-color", "--text",
                    "-U0", "--inter-hunk-context=0", "--find-renames", fork, "--", *paths)
        added = added_lines_from_patch(patch)
    lines[name] = added
    for match in re.finditer(r"#\s*!?\s*\[\s*(?:cfg_attr\s*\([^\]]*?,\s*)?allow\s*\([^\]]*\]", source):
        first = source.count("\n", 0, match.start()) + 1
        if status[0] == "A" or added.intersection(range(first, first + match.group().count("\n") + 1)):
            print(f"{name}:{first}: new allow attribute", file=sys.stderr)
            failed = True

if sources:
    check_rustfmt_changed(sources, added_files, lines)
    print(f"rustfmt: {len(sources)} changed Rust files passed", flush=True)

if args.staged and has_rust_input:
    dirty = []
    if staged_rust_paths:
        wt_diff = git_bytes("diff", "--no-ext-diff", "--name-only", "-z", "--", *staged_rust_paths)
        dirty.extend(os.fsdecode(p) for p in wt_diff.split(b"\0") if p)
    for p in deleted_rust_paths:
        if Path(p).exists():
            dirty.append(p)
    if dirty:
        raise SystemExit(
            "Staged Rust paths have unstaged working-tree edits or deletions "
            "(stage or stash them): " + ", ".join(sorted(set(dirty)))
        )

if has_rust_input:
    if subprocess.run(["cargo", "clippy", "--version"], capture_output=True).returncode != 0:
        raise SystemExit(
            "cargo clippy is not available on the active toolchain; "
            "install the clippy component or set RUSTUP_TOOLCHAIN to a toolchain with clippy."
        )
    targets = resolve_clippy_targets(rust_inputs)
    for ws_manifest_rel in sorted(targets, key=lambda m: (m != "Cargo.toml", m)):
        entry = targets[ws_manifest_rel]
        prefix = "" if ws_manifest_rel == "Cargo.toml" else f"{ws_manifest_rel}: "
        if entry["all"]:
            print(f"Clippy: {prefix}--workspace", flush=True)
            if run_clippy(ws_manifest_rel, entry["workspace_root"], ["--workspace"], lines):
                failed = True
        elif entry["packages"]:
            pkgs = sorted(entry["packages"])
            print(f"Clippy: {prefix}{', '.join(pkgs)}", flush=True)
            scope_args = []
            for package in pkgs:
                scope_args.extend(["-p", package])
            if run_clippy(ws_manifest_rel, entry["workspace_root"], scope_args, lines):
                failed = True
        extra = sorted(entry["extra_packages"])
        if extra:
            print(f"Clippy: {prefix}{', '.join(extra)}", flush=True)
            extra_args = []
            for package in extra:
                extra_args.extend(["-p", package])
            if run_clippy(ws_manifest_rel, entry["workspace_root"], extra_args, lines):
                failed = True
if failed:
    raise SystemExit("Fork lint checks failed")
if has_rust_input:
    print("No changed-line warnings or new allow attributes", flush=True)

if not args.tests:
    raise SystemExit(0)

for name in (
    "home", "process", "code-mode", "tool-host", "agent", "gates",
    "backend-claude-client", "backend-claude",
    "backend-codex-client",
    "backend-codex", "backend-antigravity-client", "backend-antigravity", "backend-pi", "cli",
):
    command = ["cargo", "nextest", "run", "--cargo-quiet", "--locked", "--build-jobs", jobs,
               "-p", f"nanocode-{name}"]
    subprocess.run(command, check=True)
print("Checking Code Mode and tool host for wasm32-unknown-unknown", flush=True)
subprocess.run(["cargo", "check", "--message-format=short", "--locked", "-j", jobs,
                "--lib", "--target", "wasm32-unknown-unknown",
                "-p", "nanocode-code-mode", "-p", "nanocode-tool-host"], check=True)
if args.sim:
    print("Checking nanocode-sim --tidy and wire_parity", flush=True)
    subprocess.run(["cargo", "build", "-q", "--message-format=short", "--locked", "-j", jobs,
                    "--profile", "fast", "-p", "nanocode-sim"], check=True)
    target = Path(os.environ.get("CARGO_TARGET_DIR", "target"))
    sim = str(target / "fast" / "nanocode-sim")
    subprocess.run([sim, "--tidy"], check=True)
    subprocess.run([sim, "--scenario", "wire_parity", "--seeds", "0..8", "--jobs", jobs], check=True)
if args.release:
    print("Building nanocode-cli --release", flush=True)
    subprocess.run(["cargo", "build", "-q", "--message-format=short", "--locked", "-j", jobs,
                    "--release", "-p", "nanocode-cli", "--bins", "--example", "embedded-scenario",
                    "--example", "renewal-scenario"], check=True)
    target = Path(os.environ.get("CARGO_TARGET_DIR", "target"))
    subprocess.run(["python3", "-B", "bin/nanocode-sim/embedded/sessions.py",
                    str(target / "release" / "nanocode"),
                    str(target / "release" / "examples" / "embedded-scenario")], check=True)
    subprocess.run(["python3", "-B", "bin/nanocode-sim/embedded/renewal.py",
                    str(target / "release" / "nanocode"),
                    str(target / "release" / "examples" / "renewal-scenario")], check=True)
print("Fork checks passed")
PY
