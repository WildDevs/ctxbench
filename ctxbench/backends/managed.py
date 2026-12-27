"""Managed server process lifecycle: start, wait until ready, stop cleanly."""

from __future__ import annotations

import logging
import os
import shlex
import signal
import subprocess
import time
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

from ..errors import BackendUnavailable

log = logging.getLogger("ctxbench.managed")


def substitute_command(
    template: list[str],
    *,
    model: str | None,
    context: int | None,
    base_url: str | None,
    engine_url: str | None,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Fill ``{model}``, ``{context}``, ``{port}``, ``{host}`` placeholders in argv."""
    parsed = urlparse(base_url) if base_url else None
    host = parsed.hostname if parsed and parsed.hostname else "127.0.0.1"
    port = parsed.port if parsed and parsed.port else None
    values = {
        "{model}": model or "",
        "{context}": str(context) if context is not None else "",
        "{port}": str(port) if port is not None else "",
        "{host}": host,
        "{base_url}": base_url or "",
        "{engine_url}": engine_url or "",
    }
    argv: list[str] = []
    for token in template:
        for key, value in values.items():
            token = token.replace(key, value)
        argv.append(token)
    argv.extend(str(a) for a in (extra_args or []))
    if any("{context}" in t for t in template) and context is None:
        raise BackendUnavailable("Managed command requires a context length but none was resolved")
    return argv


class ManagedProcess:
    """A subprocess server started and stopped by the benchmark."""

    def __init__(
        self,
        command: list[str],
        *,
        ready: Callable[[], bool],
        ready_timeout_s: float,
        log_path: Path,
        env: dict[str, str] | None = None,
    ) -> None:
        self.command = list(command)
        self.ready = ready
        self.ready_timeout_s = float(ready_timeout_s)
        self.log_path = Path(log_path)
        self.env = env
        self.proc: subprocess.Popen | None = None
        self._log_handle = None

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc is not None and self.proc.poll() is None else None

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_handle = open(self.log_path, "ab", buffering=0)
        self._log_handle.write(
            f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} starting: {shlex.join(self.command)} =====\n".encode()
        )
        env = os.environ.copy()
        if self.env:
            env.update(self.env)
        log.info("Starting managed server: %s", shlex.join(self.command))
        try:
            self.proc = subprocess.Popen(
                self.command,
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                env=env,
            )
        except OSError as exc:
            self.stop()
            raise BackendUnavailable(f"Could not start server command: {exc}") from exc

        deadline = time.monotonic() + self.ready_timeout_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                tail = self._log_tail()
                self.stop()
                raise BackendUnavailable(
                    f"Server process exited with code {self.proc.returncode} before becoming ready."
                    f" Last log lines: {tail}"
                )
            try:
                if self.ready():
                    log.info("Managed server is ready (pid %s)", self.proc.pid)
                    return
            except Exception:  # noqa: BLE001 - readiness probe errors are retried
                pass
            time.sleep(0.5)
        tail = self._log_tail()
        self.stop()
        raise BackendUnavailable(
            f"Server did not become ready within {self.ready_timeout_s:.0f}s. Last log lines: {tail}"
        )

    def _log_tail(self, lines: int = 8) -> str:
        try:
            content = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return ""
        return " | ".join(line.strip() for line in content[-lines:] if line.strip())[:800]

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            log.info("Stopping managed server (pid %s)", self.proc.pid)
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    self.proc.terminate()
                except OSError:
                    pass
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    self.proc.kill()
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:  # pragma: no cover - very unusual
                    pass
        self.proc = None
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except OSError:
                pass
            self._log_handle = None
