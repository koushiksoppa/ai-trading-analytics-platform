"""Response cache for DalalOS: successful envelopes only, with a time-to-live.

Every DalalOS request costs API credits, so successful responses are cached in memory and,
optionally, as JSON files (default ``data/app/dalalos_cache``, which is gitignored).
Failures are never cached. The cache key is a hash of the endpoint path and its query
parameters; it never includes the API key, and cached files contain only the response body.
"""

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable


def cache_key(path: str, params: dict | None) -> str:
    canonical = json.dumps({"path": path, "params": sorted((params or {}).items())}, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


class ResponseCache:
    """TTL cache of ``{"body": <envelope dict>, "headers": {...}}`` entries.

    ``ttl_seconds=0`` disables caching. ``directory=None`` keeps entries in memory only.
    ``clock`` is injectable for tests.
    """

    def __init__(self, ttl_seconds: float, directory: Path | str | None = None,
                 clock: Callable[[], float] = time.time):
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self.directory = Path(directory) if directory else None
        self.clock = clock
        self._memory: dict[str, tuple[float, dict]] = {}

    @property
    def enabled(self) -> bool:
        return self.ttl_seconds > 0

    def _file(self, key: str) -> Path | None:
        return self.directory / f"{key}.json" if self.directory else None

    def _fresh(self, stored_at: float) -> bool:
        return self.clock() - stored_at < self.ttl_seconds

    def get(self, key: str) -> dict | None:
        """The cached entry, or None if absent or expired (expired entries are removed)."""
        if not self.enabled:
            return None
        hit = self._memory.get(key)
        if hit is None and (path := self._file(key)) and path.exists():
            try:
                stored = json.loads(path.read_text(encoding="utf-8"))
                hit = (float(stored["stored_at"]), stored["entry"])
            except (OSError, ValueError, KeyError, TypeError):
                hit = None  # a corrupt cache file is ignored and replaced on the next fetch
        if hit is None:
            return None
        stored_at, entry = hit
        if not self._fresh(stored_at):
            self.delete(key)
            return None
        self._memory[key] = hit
        return entry

    def set(self, key: str, entry: dict[str, Any]) -> None:
        if not self.enabled:
            return
        stored_at = self.clock()
        self._memory[key] = (stored_at, entry)
        if path := self._file(key):
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps({"stored_at": stored_at, "entry": entry}), encoding="utf-8")
                tmp.replace(path)
            except OSError:
                pass  # disk cache is an optimisation; the in-memory entry still works

    def delete(self, key: str) -> None:
        self._memory.pop(key, None)
        if (path := self._file(key)) and path.exists():
            try:
                path.unlink()
            except OSError:
                pass

    def clear(self) -> None:
        self._memory.clear()
        if self.directory and self.directory.exists():
            for path in self.directory.glob("*.json"):
                try:
                    path.unlink()
                except OSError:
                    pass
