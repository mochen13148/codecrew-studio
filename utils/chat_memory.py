"""File-backed chat memory for Streamlit sessions."""

import json
import os
import re
import uuid
from pathlib import Path
from typing import Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MEMORY_DIR = PROJECT_ROOT / "chat_history"


def _safe_session_id(session_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]", "_", session_id or "")
    return cleaned or uuid.uuid4().hex


class FileChatMemory:
    def __init__(self, session_id: str, storage_path: Path | None = None):
        self.session_id = _safe_session_id(session_id)
        self.storage_path = storage_path or MEMORY_DIR
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.file_path = self.storage_path / f"{self.session_id}.json"

    def load(self) -> Dict:
        if not self.file_path.exists():
            return self._empty_session()
        try:
            with self.file_path.open("r", encoding="utf-8") as file:
                data = json.load(file)
            if not isinstance(data, dict):
                return self._empty_session()
            data.setdefault("id", self.session_id)
            data.setdefault("title", "新的会话")
            data.setdefault("messages", [])
            data.setdefault("created_at", 0.0)
            data.setdefault("updated_at", data.get("created_at", 0.0))
            return data
        except (json.JSONDecodeError, OSError):
            return self._empty_session()

    def save(self, session_data: Dict) -> None:
        data = dict(session_data)
        data["id"] = self.session_id
        data.setdefault("messages", [])
        with self.file_path.open("w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)

    def clear(self) -> None:
        self.save(self._empty_session())

    def _empty_session(self) -> Dict:
        return {
            "id": self.session_id,
            "title": "新的会话",
            "messages": [],
            "created_at": 0.0,
            "updated_at": 0.0,
        }


def list_sessions() -> List[Dict]:
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    sessions = []
    for path in MEMORY_DIR.glob("*.json"):
        memory = FileChatMemory(path.stem)
        data = memory.load()
        if data.get("messages") or data.get("title") != "新的会话":
            sessions.append(data)
    sessions.sort(key=lambda item: item.get("updated_at", 0.0), reverse=True)
    return sessions


def save_session(session_data: Dict) -> None:
    FileChatMemory(session_data["id"]).save(session_data)


def delete_session(session_id: str) -> None:
    path = MEMORY_DIR / f"{_safe_session_id(session_id)}.json"
    if path.exists():
        path.unlink()
