"""Pinned Node 24 + pnpm 10.33.0 setup and flocked candidate OpenClaw build."""

from __future__ import annotations

import asyncio
import fcntl
import os
import signal
import tempfile
from pathlib import Path

import nodejs_wheel

NODE_ROOT = Path(nodejs_wheel.__file__).parent
NODE = NODE_ROOT / "bin/node"
NPM = NODE_ROOT / "lib/node_modules/npm/bin/npm-cli.js"
PNPM_VERSION = "10.33.0"


def log_tail(path: Path, max_bytes: int = 4000) -> str:
    if not path.is_file():
        return ""
    data = path.read_bytes()
    if len(data) > max_bytes:
        data = data[-max_bytes:]
    return data.decode("utf-8", errors="replace").strip()


async def stop_process(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        await asyncio.wait_for(process.wait(), timeout=5.0)
    except TimeoutError:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(process.wait(), timeout=5.0)
        except TimeoutError:
            pass


async def _run_cmd(
    command: list[str], *, cwd: Path, env: dict[str, str], log_path: Path, timeout_seconds: int = 900
) -> None:
    with log_path.open("wb") as out:
        proc = await asyncio.create_subprocess_exec(
            *command,
            cwd=cwd,
            env=env,
            stdout=out,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            await asyncio.wait_for(proc.wait(), timeout=timeout_seconds)
        except TimeoutError as exc:
            await stop_process(proc)
            raise RuntimeError(
                f"OpenClaw setup command exceeded {timeout_seconds}s ({log_path.name}): {log_tail(log_path)}"
            ) from exc
        except BaseException:
            await stop_process(proc)
            raise
    if proc.returncode != 0:
        raise RuntimeError(
            f"OpenClaw setup command failed ({log_path.name}, exit {proc.returncode}): {log_tail(log_path)}"
        )


async def ensure_pnpm(*, env: dict[str, str], run_dir: Path) -> Path:
    """Install pinned pnpm@10.33.0 once into a shared host cache using bundled npm."""
    cache_dir = Path(tempfile.gettempdir()) / f"beaker-pnpm-{PNPM_VERSION}"
    pnpm_bin = cache_dir / "node_modules/.bin/pnpm"
    if pnpm_bin.is_file():
        return pnpm_bin

    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = cache_dir.parent / f".beaker-pnpm-{PNPM_VERSION}.lock"
    with lock_path.open("a+b") as lock:
        while True:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(0.1)
        if not pnpm_bin.is_file():
            cache_dir.mkdir(parents=True, exist_ok=True)
            await _run_cmd(
                [str(NODE), str(NPM), "install", "--prefix", str(cache_dir), f"pnpm@{PNPM_VERSION}", "--no-audit", "--no-fund"],
                cwd=cache_dir,
                env=env,
                log_path=run_dir / "pnpm-bootstrap.log",
                timeout_seconds=300,
            )
    return pnpm_bin


async def prepare_openclaw_checkout(root: Path, *, run_dir: Path, env: dict[str, str]) -> Path:
    """Install dependencies and compile candidate OpenClaw dist/index.js once per candidate tree."""
    setup_env = {
        k: v
        for k, v in env.items()
        if k not in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENROUTER_API_KEY")
    }
    setup_env["PATH"] = os.pathsep.join((str(NODE.parent), setup_env.get("PATH", os.defpath)))
    setup_env["NODE_OPTIONS"] = "--max-old-space-size=4096"
    setup_env["CI"] = "true"

    pnpm_bin = await ensure_pnpm(env=setup_env, run_dir=run_dir)
    setup_env["PATH"] = os.pathsep.join((str(pnpm_bin.parent), setup_env["PATH"]))

    lock_path = root / "pnpm-lock.yaml"
    marker = root / "dist/.beaker-openclaw-built"
    with lock_path.open("rb") as lock:
        while True:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(0.1)

        if not (root / "node_modules/.modules.yaml").is_file():
            await _run_cmd(
                [str(pnpm_bin), "install", "--frozen-lockfile", "--ignore-scripts"],
                cwd=root,
                env=setup_env,
                log_path=run_dir / "pnpm-install.log",
                timeout_seconds=600,
            )

        if not marker.is_file() or not (root / "dist/index.js").is_file():
            await _run_cmd(
                [str(NODE), "scripts/tsdown-build.mjs"],
                cwd=root,
                env=setup_env,
                log_path=run_dir / "openclaw-tsdown.log",
                timeout_seconds=600,
            )
            await _run_cmd(
                [str(NODE), "scripts/runtime-postbuild.mjs"],
                cwd=root,
                env=setup_env,
                log_path=run_dir / "openclaw-postbuild.log",
                timeout_seconds=180,
            )
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("ok\n", encoding="utf-8")

    return root / "dist/index.js"
