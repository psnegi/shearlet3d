# SPDX-License-Identifier: MIT OR Apache-2.0
"""Deadline-bound logged process groups for private experiment controllers."""
from __future__ import annotations

import math
import os
from pathlib import Path
import signal
import subprocess
import time
from typing import Any


def positive_seconds(value: str | float) -> float:
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("timeout must be finite and positive")
    return seconds


def stderr_tail(path: Path, limit: int = 8192) -> str:
    if not path.is_file():
        return ""
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - limit))
        return stream.read().decode("utf-8", errors="replace")


class ProcessFailure(RuntimeError):
    def __init__(self, details: dict[str, Any]):
        self.details = details
        super().__init__(f"{details['stage']}: {details['status']} "
                         f"(exit={details.get('exit_code')}, timeout={details['timeout_seconds']}s); "
                         f"stderr: {details['stderr_log']}\n{details['stderr_tail']}")


def run_logged(command: list[str], *, stdout_path: Path, stderr_path: Path,
               timeout: float, stage: str, cwd: str | Path | None = None,
               env: dict[str, str] | None = None) -> dict[str, Any]:
    timeout = positive_seconds(timeout)
    started = time.perf_counter()
    details: dict[str, Any] = {"stage": stage, "command": command,
        "stdout_log": str(stdout_path), "stderr_log": str(stderr_path),
        "timeout_seconds": timeout}
    # Exclusive logs prevent accidental destruction of a previous failed attempt.
    with stdout_path.open("x") as stdout, stderr_path.open("x") as stderr:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=stdout,
                                   stderr=stderr, start_new_session=os.name == "posix")
        try:
            process.wait(timeout=timeout)
        except BaseException as exc:
            # Kill the entire session, including GNU time's Octave/native descendants.
            if os.name == "posix":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
            process.wait()
            if not isinstance(exc, subprocess.TimeoutExpired):
                raise
            details["status"] = "timed-out"
        else:
            details["status"] = "completed" if process.returncode == 0 else "failed"
        details["exit_code"] = process.returncode
    details["elapsed_seconds"] = time.perf_counter() - started
    details["stderr_tail"] = stderr_tail(stderr_path)
    if details["status"] != "completed":
        raise ProcessFailure(details)
    return details
