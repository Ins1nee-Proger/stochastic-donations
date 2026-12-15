from __future__ import annotations

import datetime as dt
import json
import os
import re
from pathlib import Path

NAME_RE = re.compile(r"^[\w \-]{1,80}$")       # \w у Python 3 охоплює й кирилицю

class InvalidName(ValueError):
    pass

class ScenarioStore:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> "ScenarioStore":
        default = Path(__file__).resolve().parents[1] / "configs"
        return cls(Path(os.environ.get("DONATION_SCENARIOS_DIR", default)))

    def _path(self, name: str) -> Path:
        if not NAME_RE.fullmatch(name) or name.strip() != name:
            raise InvalidName("назва може містити лише літери, цифри, пробіл, «_» і «-» (до 80 символів)")
        return self.folder / f"{name}.json"

    def list(self) -> list[dict]:
        out = []
        for p in sorted(self.folder.glob("*.json")):
            try:
                cfg = json.loads(p.read_text(encoding="utf-8"))
                out.append({"name": p.stem,
                            "modified": dt.datetime.fromtimestamp(p.stat().st_mtime),
                            "n_groups": len(cfg.get("groups", [])),
                            "n_actors": int(cfg.get("n_actors", 0))})
            except (ValueError, OSError):
                continue                      # пошкоджений файл просто не показуємо
        return out

    def get(self, name: str) -> dict | None:
        p = self._path(name)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def put(self, name: str, cfg: dict) -> bool:
        p = self._path(name)
        created = not p.exists()
        p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        return created

    def delete(self, name: str) -> bool:
        p = self._path(name)
        if not p.exists():
            return False
        p.unlink()
        return True
