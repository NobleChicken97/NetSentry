"""Supervised runner for long CPU jobs (team post-mortem `next_2.md` §3.1).

Problem this solves: two multi-hour jobs died silently (Python MemoryError ->
clean process exit with no Windows Error Reporting event; plus the agent-harness
job-object reaper). End-only artifact writes meant nothing was on disk to
diagnose. This wrapper makes every run observable:

  * child runs with PYTHONUNBUFFERED=1
  * every stdout/stderr line is written immediately, wall-clock timestamped,
    and flushed to logs/<job>_<timestamp>.log
  * RSS is sampled every --poll-interval seconds (process tree) and the peak
    is recorded
  * a logs/<job>_status.json tombstone is written even on non-zero exit, with
    exit_code / elapsed_sec / peak_rss_mb / termination_reason

Usage:
    ... scripts/run_supervised.py --name tgn -- scripts/train_tgn.py --epochs 5
    ... scripts/run_supervised.py --name e2  -- .venv311/Scripts/python.exe -m ...
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import contextlib
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import psutil
except ImportError:  # pragma: no cover - declared in requirements.txt
    sys.stderr.write("psutil is required: pip install 'psutil>=5.9'\n")
    raise SystemExit(2) from None

REPO_ROOT = Path(__file__).resolve().parents[1]


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _stream(stream, log_file) -> None:
    """Forward every child line to the log with a wall-clock timestamp."""
    for line in iter(stream.readline, ""):
        log_file.write(f"[{_now()}] {line.rstrip()}\n")
        log_file.flush()
    stream.close()


def _tree_rss_bytes(pid: int) -> int:
    """Peak-relevant RSS for a process plus its live children."""
    try:
        proc = psutil.Process(pid)
        total = proc.memory_info().rss
        for child in proc.children(recursive=True):
            with contextlib.suppress(psutil.Error):
                total += child.memory_info().rss
        return total
    except psutil.Error:
        return 0


def _termination_reason(exit_code: int, interrupted: bool) -> str:
    if interrupted:
        return "interrupted_by_user"
    if exit_code == 0:
        return "completed"
    if exit_code < 0:
        return "killed_by_signal"
    return "error_exit"


def run(name: str, command: list[str], *, logs_dir: Path, poll_interval: float) -> int:
    logs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = logs_dir / f"{name}_{stamp}.log"
    status_path = logs_dir / f"{name}_status.json"

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"

    started_at = datetime.now(timezone.utc)
    started_monotonic = time.monotonic()
    interrupted = False
    peak_rss = 0

    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write(f"[{_now()}] === {name} ===\n")
        log_file.write(f"[{_now()}] cmd: {' '.join(command)}\n")
        log_file.flush()
        proc = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        reader = threading.Thread(target=_stream, args=(proc.stdout, log_file), daemon=True)
        reader.start()

        try:
            while proc.poll() is None:
                peak_rss = max(peak_rss, _tree_rss_bytes(proc.pid))
                time.sleep(poll_interval)
        except KeyboardInterrupt:
            interrupted = True
            log_file.write(f"[{_now()}] KeyboardInterrupt - terminating child\n")
            log_file.flush()
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
        reader.join(timeout=5)

    exit_code = proc.returncode if proc.returncode is not None else -1
    elapsed = time.monotonic() - started_monotonic
    reason = _termination_reason(exit_code, interrupted)

    status = {
        "job": name,
        "command": command,
        "pid": proc.pid,
        "exit_code": exit_code,
        "termination_reason": reason,
        "elapsed_sec": round(elapsed, 3),
        "peak_rss_mb": round(peak_rss / (1024 * 1024), 2),
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "log_path": str(log_path.relative_to(REPO_ROOT)) if log_path.is_relative_to(REPO_ROOT) else str(log_path),
    }
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")

    print(f"[supervisor] {name}: exit={exit_code} reason={reason} "
          f"elapsed={elapsed:.1f}s peak_rss={status['peak_rss_mb']}MB")
    print(f"[supervisor] log: {log_path}")
    print(f"[supervisor] status: {status_path}")
    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, add_help=True)
    parser.add_argument("--name", required=True, help="job label used in log/status filenames")
    parser.add_argument("--logs-dir", default=str(REPO_ROOT / "logs"))
    parser.add_argument("--poll-interval", type=float, default=15.0, help="RSS sample interval (seconds)")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="command to run (after --)")
    args = parser.parse_args()

    command = [arg for arg in args.command if arg != "--"]
    if not command:
        parser.error("no command given (use: ... -- <command...>)")
    # Convenience: `-- script.py` -> run with the current interpreter.
    if command[0].endswith(".py"):
        command = [sys.executable, *command]

    return run(args.name, command, logs_dir=Path(args.logs_dir), poll_interval=args.poll_interval)


if __name__ == "__main__":
    raise SystemExit(main())
