#!/usr/bin/env python3
"""Repository-local verification planning and execution (stdlib, Python 3.11+)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path

BINDING = ".ai-first/verification.toml"
SCHEMA = 1
IGNORED = {".git", ".jj", "node_modules", "target", ".venv", "venv", "__pycache__", ".pytest_cache", "dist", "build"}
LIMITS = [
    "Command success covers only the declared checks; product acceptance requires scenario evidence.",
    "Native runners that return zero after internal skips must expose those skips themselves.",
    "Source identity excludes ignored build/dependency files and submodule contents; it does not attest remote or live state.",
]


class VerificationError(ValueError):
    pass


def inside(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or relative in {"", "."}:
        raise VerificationError("binding path must be repository-relative")
    result = root / path
    if not result.resolve().is_relative_to(root.resolve()):
        raise VerificationError("binding path escapes repository")
    return result


def check_definition(value: object) -> dict:
    if not isinstance(value, dict):
        raise VerificationError("each check must be a table")
    allowed = {"id", "argv", "coverage", "timeout_seconds", "skip_exit_codes"}
    if set(value) - allowed:
        raise VerificationError("unknown check field")
    name = value.get("id")
    argv = value.get("argv")
    coverage = value.get("coverage")
    timeout = value.get("timeout_seconds", 300)
    skip = value.get("skip_exit_codes", [])
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name):
        raise VerificationError("check id must be lowercase kebab-case")
    if not isinstance(argv, list) or not argv or not all(isinstance(x, str) and x and "\0" not in x for x in argv):
        raise VerificationError("argv must be a non-empty string array")
    if not isinstance(coverage, list) or not coverage or not all(isinstance(x, str) and x.strip() for x in coverage):
        raise VerificationError("coverage must be a non-empty string array")
    if type(timeout) is not int or not 1 <= timeout <= 86400:
        raise VerificationError("timeout_seconds must be an integer from 1 to 86400")
    if not isinstance(skip, list) or not all(type(x) is int and 1 <= x <= 255 for x in skip):
        raise VerificationError("skip_exit_codes must contain nonzero exit codes")
    return dict(id=name, argv=argv, coverage=coverage, timeout_seconds=timeout, skip_exit_codes=skip)


def candidate(name: str, argv: list[str], coverage: str) -> dict:
    return check_definition(dict(id=name, argv=argv, coverage=[coverage]))


def discover(root: Path) -> list[dict]:
    native = []
    if (root / "scripts/check.sh").is_file():
        native.append(candidate("native-check", ["bash", "scripts/check.sh"], "Repository native check entrypoint; inspect modes and side effects before binding."))
    if (root / "package.json").is_file():
        try:
            package = json.loads((root / "package.json").read_text())
            scripts = package.get("scripts", {})
            manager = package.get("packageManager", "").split("@", 1)[0]
            if manager not in {"npm", "pnpm", "yarn", "bun"}:
                manager = next((tool for lock, tool in (("pnpm-lock.yaml", "pnpm"), ("yarn.lock", "yarn"), ("bun.lock", "bun")) if (root / lock).exists()), "npm")
            for name in ("check", "test"):
                if scripts.get(name):
                    native.append(candidate(f"package-{name}", [manager, "run", name], f"package.json scripts.{name}; inspect the script and its scope before binding."))
        except (ValueError, AttributeError, TypeError) as error:
            raise VerificationError("invalid package.json discovery metadata") from error
    # Native entrypoints own their command lists. Toolchain defaults are fallback candidates.
    if native:
        return native
    defaults = []
    if (root / "Cargo.toml").is_file():
        defaults.append(candidate("cargo-test", ["cargo", "test", "--workspace"], "Cargo workspace tests; runtime or release behavior is not established."))
    if (root / "go.mod").is_file():
        defaults.append(candidate("go-test", ["go", "test", "./..."], "Go package tests; live service behavior is not established."))
    if (root / "tests").is_dir() and any((root / "tests").rglob("test_*.py")):
        defaults.append(candidate("python-unittest", ["python3", "-m", "unittest", "discover", "-s", "tests"], "Python unittest discovery; confirm expected test count and framework compatibility."))
    return defaults


def scoped_checks(root: Path, data: dict, checks: list[dict]) -> dict[str, set[str]]:
    # 암묵적인 디렉터리 매칭을 피하고 겹치는 규칙은 합집합으로 처리한다.
    rules = data.get("scopes", [])
    if not isinstance(rules, list):
        raise VerificationError("scopes must be an array")
    known = {check["id"] for check in checks}
    mapping: dict[str, set[str]] = {}
    for rule in rules:
        if not isinstance(rule, dict) or set(rule) != {"paths", "checks"}:
            raise VerificationError("scope requires paths and checks")
        for values in rule.values():
            if not isinstance(values, list) or not values or not all(isinstance(v, str) and v for v in values):
                raise VerificationError("scope requires non-empty string arrays")
        if not set(rule["checks"]) <= known:
            raise VerificationError("unknown scope check")
        for name in rule["paths"]:
            if (Path(name).as_posix() != name or any(c in name for c in "*?[]\\\0\n\r")
                    or name == BINDING or name.startswith(".github/workflows/")):
                raise VerificationError("scope requires exact paths outside binding and CI")
            inside(root, name)
            mapping.setdefault(name, set()).update(rule["checks"])
    return mapping


def changed_paths(root: Path, base: str) -> set[str] | None:
    # 이름을 셸이나 revset 식으로 해석하지 않는다. 기준은 전체 커밋 ID만 받는다.
    if not re.fullmatch(r"[a-f0-9]{40}", base):
        return None
    def read(*args: str) -> bytes | None:
        return read_command(root, list(args))

    if (root / ".jj").exists():
        expr = f"({base} & ancestors(@))"
        if read("jj", "log", "--no-graph", "-r", expr, "-T", "commit_id") != base.encode():
            return None
        if read("jj", "log", "--no-graph", "-r", "@ & conflicts()", "-T", "commit_id") != b"":
            return None
        raw = read("jj", "diff", "--from", base, "--to", "@", "-T",
                   r'source.path().display() ++ "\0" ++ target.path().display() ++ "\0"')
    else:
        top = read("git", "rev-parse", "--show-toplevel")
        if not top or Path(os.fsdecode(top).rstrip("\n")).resolve() != root.resolve():
            return None
        if read("git", "merge-base", "--is-ancestor", base, "HEAD") is None:
            return None
        if read("git", "ls-files", "-u", "-z") != b"":
            return None
        diff = read("git", "diff", "--no-ext-diff", "--no-renames", "--ignore-submodules=none",
                    "--name-only", "-z", base, "--")
        extra = read("git", "ls-files", "--others", "--exclude-standard", "-z")
        if diff is None or extra is None:
            return None
        raw = diff + extra
    if not raw or not raw.endswith(b"\0"):
        return None
    return {os.fsdecode(p) for p in raw.split(b"\0") if p}


def scope_plan(root: Path, base: str, checks: list[dict], mapping: dict[str, set[str]]) -> dict:
    ids = [check["id"] for check in checks]
    paths = changed_paths(root, base) if mapping else None
    required = set(ids)
    if not mapping:
        reason = "경로 규칙 없음"
    elif not paths:
        reason = "변경 없음 또는 기준 확인 불가"
    elif not paths <= mapping.keys() or any((root / p).is_symlink() for p in paths):
        reason = "미분류 변경 포함"
    else:
        required = set().union(*(mapping[p] for p in paths))
        reason = "경로별 필수 검사 합집합"
    return {"base": base, "mode": "full" if required == set(ids) else "scoped",
            "reason": reason, "required": [name for name in ids if name in required],
            "excluded": [name for name in ids if name not in required]}


def verdict(results: list[dict], stale: bool, scope: dict | None) -> str:
    if stale:
        return "stale"
    if scope and scope["mode"] == "scoped":
        if all(c["status"] == ("passed" if c["id"] in scope["required"] else "not_run") for c in results):
            return "scoped_passed"
        return "incomplete"
    return "passed" if all(c["status"] == "passed" for c in results) else "incomplete"


def load_checks(root: Path) -> list[dict] | None:
    return load_binding(root)[0]


def load_binding(root: Path) -> tuple[list[dict] | None, dict[str, set[str]]]:
    path = inside(root, BINDING)
    if not path.exists():
        return None, {}
    try:
        data = tomllib.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise VerificationError("invalid verification binding") from error
    if set(data) - {"scopes"} != {"schema_version", "checks"} or data.get("schema_version") != SCHEMA:
        raise VerificationError("binding requires schema_version=1 and checks with optional scopes")
    if not isinstance(data["checks"], list) or not data["checks"]:
        raise VerificationError("binding requires at least one check")
    checks = [check_definition(value) for value in data["checks"]]
    if len({c["id"] for c in checks}) != len(checks):
        raise VerificationError("duplicate check id")
    return checks, scoped_checks(root, data, checks)


def bind(root: Path, selected: list[str]) -> dict:
    choices = {c["id"]: c for c in discover(root)}
    if not selected or len(set(selected)) != len(selected) or set(selected) - choices.keys():
        raise VerificationError("select distinct discovery candidate ids")
    # JSON arrays and strings used here are valid TOML for these fixed generated values.
    lines = ["schema_version = 1", ""]
    for name in selected:
        lines.append("[[checks]]")
        lines.extend(f"{key} = {json.dumps(value, ensure_ascii=False)}" for key, value in choices[name].items())
        lines.append("")
    path = inside(root, BINDING)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write("\n".join(lines))
    except FileExistsError as error:
        raise VerificationError("binding already exists; edit the repository-owned binding explicitly") from error
    return {"status": "bound", "binding": BINDING, "checks": selected, "next": "Review coverage and run render to lock the binding before verification."}


def read_command(root: Path, argv: list[str]) -> bytes | None:
    try:
        done = subprocess.run(argv, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15, check=False)
        return done.stdout if done.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def snapshot(root: Path) -> dict:
    root = root.resolve()
    vcs = "filesystem"
    revision = None
    names = None
    # jj workspaces may have no .git. Snapshot through jj before obtaining their revision.
    if (root / ".jj").exists():
        listed = read_command(root, ["jj", "file", "list", "-T", 'path ++ "\\0"'])
        if listed is not None:
            names = [os.fsdecode(p) for p in listed.split(b"\0") if p]
            vcs = "jj"
            rev = read_command(root, ["jj", "log", "--no-graph", "-r", "@", "-T", "commit_id"])
            revision = rev.decode().strip() if rev else None
    if names is None:
        top = read_command(root, ["git", "rev-parse", "--show-toplevel"])
        if top and Path(os.fsdecode(top).strip()).resolve() == root:
            listed = read_command(root, ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"])
            if listed is not None:
                names = [os.fsdecode(p) for p in listed.split(b"\0") if p]
                vcs = "git"
                rev = read_command(root, ["git", "rev-parse", "HEAD"])
                revision = rev.decode().strip() if rev else None
    if names is None:
        names = []
        for directory, directories, files in os.walk(root):
            directories[:] = sorted(d for d in directories if d not in IGNORED)
            names.extend((Path(directory) / d).relative_to(root).as_posix() for d in directories if (Path(directory) / d).is_symlink())
            names.extend((Path(directory) / f).relative_to(root).as_posix() for f in files)
    digest = hashlib.sha256()
    for name in sorted(set(names)):
        path = root / name
        # Refuse VCS names outside the repository; hash links without following them.
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise VerificationError("unsafe source identity path")
        if not path.parent.resolve().is_relative_to(root):
            raise VerificationError("source identity path traverses an external symlink")
        digest.update(os.fsencode(name) + b"\0")
        try:
            if path.is_symlink():
                data = b"link:" + os.fsencode(os.readlink(path))
            elif path.is_file():
                data = b"file:" + path.read_bytes()
            else:
                data = b"missing"
            digest.update(hashlib.sha256(data).digest())
            digest.update(str(path.lstat().st_mode & 0o100).encode() if path.exists() else b"missing")
        except OSError as error:
            raise VerificationError("cannot fingerprint source content") from error
    return {"vcs": vcs, "revision": revision, "content_sha256": digest.hexdigest(), "file_count": len(set(names))}


def plan(root: Path, base: str | None = None) -> dict:
    checks, mapping = load_binding(root)
    result = {"schema_version": SCHEMA, "status": "ready" if checks else "unbound", "checks": checks or [], "candidates": [] if checks else discover(root), "limitations": LIMITS}


    if base is not None and checks:
        result["scope"] = scope_plan(root, base, checks, mapping)
    return result


def execute(check: dict, root: Path) -> dict:
    start = time.monotonic()
    code = None
    status = "unavailable"
    # A temporary file avoids unbounded in-memory output; replay to stderr, never into the report.
    with tempfile.TemporaryFile() as log:
        try:
            process = subprocess.Popen(check["argv"], cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
            try:
                code = process.wait(timeout=check["timeout_seconds"])
                status = "passed" if code == 0 else "skipped" if code in check["skip_exit_codes"] else "failed"
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
                try:
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGKILL)
                    else:
                        process.kill()
                except ProcessLookupError:
                    pass
                process.wait()
                status = "timeout" if isinstance(error, subprocess.TimeoutExpired) else "interrupted"
        except OSError:
            pass
        log.seek(0)
        while chunk := log.read(65536):
            sys.stderr.write(chunk.decode("utf-8", errors="replace"))
    return {"id": check["id"], "coverage": check["coverage"], "status": status, "exit_code": code, "elapsed_seconds": round(time.monotonic() - start, 3)}


def run(root: Path, selected: list[str] | None = None, base: str | None = None) -> dict:
    if selected and base is not None:
        raise VerificationError("--select and --base are mutually exclusive")
    before = snapshot(root)
    checks, mapping = load_binding(root)
    if not checks:
        raise VerificationError("no binding; inspect --plan and choose --bind before --run")
    ids = {c["id"] for c in checks}
    if selected and (set(selected) - ids or len(set(selected)) != len(selected)):
        raise VerificationError("unknown or duplicate selected check")
    started_at = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    scope = scope_plan(root, base, checks, mapping) if base is not None else None
    if scope:
        selected = scope["required"]
    results = []
    interrupted = False
    for check in checks:
        if interrupted or (selected and check["id"] not in selected):
            results.append({"id": check["id"], "coverage": check["coverage"], "status": "not_run", "exit_code": None, "elapsed_seconds": 0})
        else:
            result = execute(check, root)
            results.append(result)
            interrupted = result["status"] == "interrupted"
    after = snapshot(root)
    stale = before != after
    status = verdict(results, stale, scope)
    return {**({"scope": scope} if scope else {}), "schema_version": SCHEMA, "kind": "ai-first-verification", "status": status, "started_at": started_at, "elapsed_seconds": round(time.monotonic() - start, 3), "started_source": before, "finished_source": after, "environment": {"os": platform.system(), "python": platform.python_version()}, "checks": results, "limitations": LIMITS}


def inspect_report(root: Path, path: Path) -> dict:
    try:
        report = json.loads(path.read_text())
        if report["schema_version"] != SCHEMA or report["kind"] != "ai-first-verification":
            raise ValueError
        checks = report["checks"]
        if not isinstance(checks, list) or not checks or not all(isinstance(c, dict) and c.get("status") in {"passed", "failed", "skipped", "unavailable", "timeout", "interrupted", "not_run"} for c in checks):
            raise ValueError
        expected, mapping = load_binding(root)
        if not expected or [(c["id"], c["coverage"]) for c in checks] != [(c["id"], c["coverage"]) for c in expected]:
            raise ValueError
        for check, definition in zip(checks, expected):
            status, code = check["status"], check.get("exit_code")
            if status == "passed" and (type(code) is not int or code != 0):
                raise ValueError
            if status == "skipped" and code not in definition["skip_exit_codes"]:
                raise ValueError
            if status == "failed" and (type(code) is not int or code == 0):
                raise ValueError
        stale = report["started_source"] != report["finished_source"] or snapshot(root) != report["finished_source"]
        scope = report.get("scope")
        if scope is not None and not stale:
            if not isinstance(scope, dict) or scope != scope_plan(root, scope["base"], expected, mapping):
                raise ValueError
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise VerificationError("invalid report or report does not match current binding") from error
    report["status"] = verdict(checks, stale, scope)
    return report


def summary(result: dict) -> str:
    labels = {
        "ready": "검사 계획", "unbound": "연결된 검사 없음 · 아래는 후보", "bound": "검사 연결 완료",
        "scoped_passed": "변경 범위 통과", "passed": "통과", "incomplete": "검증 미완료", "stale": "소스 변경으로 결과 무효 · 다시 검증하세요",
        "failed": "실패", "skipped": "건너뜀", "unavailable": "실행 불가",
        "timeout": "시간 초과", "interrupted": "중단", "not_run": "미실행",
    }
    status = result["status"]
    if status == "bound":
        return f"{labels[status]} · {', '.join(result['checks'])}\n설정을 확인한 뒤 render를 실행하세요."
    checks = result["checks"] or result.get("candidates", [])
    title = labels[status]
    if status in {"passed", "incomplete", "stale"}:
        passed = sum(c["status"] == "passed" for c in checks)
        title += f" · 개별 검사 {passed}/{len(checks)} 통과"
    lines = [title]
    scope = result.get("scope")
    if scope:
        lines.append(("전체" if scope["mode"] == "full" else "변경 범위") + " · " + scope["reason"])
    for check in checks:
        if scope and check["id"] in scope["excluded"]:
            lines.append(f"- {check['id']} · 범위 제외 · {' / '.join(check['coverage'])}")
            continue
        detail = labels[check["status"]] if "status" in check else " ".join(check["argv"])
        if check.get("exit_code"):
            detail += f" (종료 코드 {check['exit_code']})"
        lines.append(f"- {check['id']} · {detail} · {' / '.join(check['coverage'])}")
    lines.append("표시된 범위만 판정합니다. 검사 내부의 생략 항목은 실행 로그에서 확인하세요.")
    return "\n".join(lines)


def configure_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--summary", action="store_true", help="show check scope and results in plain text; --output stays JSON")
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--plan", action="store_true")
    actions.add_argument("--bind", nargs="+", metavar="CANDIDATE")
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--report", type=Path, metavar="FILE")
    parser.add_argument("--base", help="compare with a full ancestor commit ID, otherwise run all checks")
    parser.add_argument("--select", nargs="+", metavar="CHECK")
    parser.add_argument("--output", type=Path, help="new report file outside the repository")


def dispatch(arguments: argparse.Namespace) -> int:
    root = arguments.repo.resolve()
    try:
        if not root.is_dir():
            raise VerificationError("repository root does not exist")
        if arguments.base is not None and not (arguments.plan or arguments.run):
            raise VerificationError("--base requires --plan or --run")
        if arguments.select and not arguments.run:
            raise VerificationError("--select requires --run")
        if arguments.output and not arguments.run:
            raise VerificationError("--output requires --run")
        if arguments.output:
            output = arguments.output.resolve()
            if output.is_relative_to(root) or output.exists():
                raise VerificationError("output must be a new file outside the repository")
            if not output.parent.is_dir():
                raise VerificationError("output parent directory must exist")
        if arguments.plan:
            result = plan(root, arguments.base)
        elif arguments.bind:
            result = bind(root, arguments.bind)
        elif arguments.report:
            result = inspect_report(root, arguments.report)
        else:
            result = run(root, arguments.select, arguments.base)
        encoded = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        if arguments.output:
            with arguments.output.open("x", encoding="utf-8") as handle:
                handle.write(encoded)
        if arguments.summary:
            print(summary(result))
        else:
            print(encoded, end="")
        return 0 if result["status"] in {"ready", "unbound", "bound", "passed", "scoped_passed"} else 1
    except (VerificationError, OSError) as error:
        print(f"검증 오류 · {error}" if arguments.summary else json.dumps({"status": "error", "error": str(error)}))
        return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    configure_parser(parser)
    return dispatch(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
