"""리본 외부 파라미터의 원자적 저장과 롤백."""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

from ..config import load_json_config


class PoseStore:
    """동일 디렉터리 내 교체 및 다른 보정 작업자와의 충돌 방지."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.backup = path.with_suffix(".online.bak")
        self.cooldown = path.with_suffix(".online.rollback")
        self.lock_path = path.with_suffix(".online.lock")

    @contextmanager
    def writer(self) -> Iterator[None]:
        with self.lock_path.open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield

    def read_stable(self) -> bytes:
        """검증 대기 중인 보정이 다른 프로세스의 안전 검사에 전달되지 않게 한다."""
        try:
            lock = self.lock_path.open("rb")
        except FileNotFoundError:
            return self.path.read_bytes()
        with lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return self.path.read_bytes()

    @staticmethod
    def atomic_write(path: Path, data: bytes) -> None:
        fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)

    def commit(self, previous: bytes, payload: Mapping) -> bytes | None:
        if self.path.read_bytes() != previous:
            return None
        data = (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
        self.atomic_write(self.backup, previous)
        self.atomic_write(self.path, data)
        load_json_config.cache_clear()
        return data

    def rollback(self, committed: bytes) -> bytes | None:
        if self.path.read_bytes() != committed:
            return None
        previous = self.backup.read_bytes()
        self.atomic_write(self.path, previous)
        load_json_config.cache_clear()
        self.atomic_write(self.cooldown, f"{time.time():.9f}\n".encode())
        return previous

    def in_cooldown(self, seconds: float) -> bool:
        try:
            return time.time() - float(self.cooldown.read_text()) < seconds
        except FileNotFoundError:
            return False
