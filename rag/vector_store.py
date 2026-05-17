import hashlib
import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List

import yaml
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from model.factory import get_embedding_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_chroma_config() -> Dict:
    config_path = PROJECT_ROOT / "config" / "chroma.yaml"
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


class VectorStoreService:
    """维护历史游戏代码的 Chroma 向量库。"""

    def __init__(self):
        self.config = _load_chroma_config()
        self.collection_name = self.config.get("collection_name", "crewai_game_code")
        self.data_path = PROJECT_ROOT / self.config.get("data_path", "data")
        self.history_path = PROJECT_ROOT / self.config.get("history_path", "historyCode")
        self.persist_directory = PROJECT_ROOT / self.config.get("persist_directory", "storage/chroma_db")
        self.manifest_store = PROJECT_ROOT / self.config.get("manifest_store", "storage/knowledge_manifest.json")
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.manifest_store.parent.mkdir(parents=True, exist_ok=True)
        self.data_path.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
        self.vector_store = self._create_vector_store()
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=int(self.config.get("chunk_size", 1000)),
            chunk_overlap=int(self.config.get("chunk_overlap", 120)),
            separators=self.config.get("separators", ["\n\nclass ", "\n\ndef ", "\n    def ", "\n\n", "\n", " ", ""]),
            length_function=len,
        )

    def _create_vector_store(self) -> Chroma:
        return Chroma(
            collection_name=self.collection_name,
            embedding_function=get_embedding_model(),
            persist_directory=str(self.persist_directory),
            client_settings=Settings(anonymized_telemetry=False),
        )

    def get_retriever(self):
        return self.vector_store.as_retriever(search_kwargs={"k": int(self.config.get("k", 4))})

    def get_collection_count(self) -> int:
        return self.vector_store._collection.count()

    def reset_store(self):
        try:
            self.vector_store.delete_collection()
        except Exception:
            pass
        if self.persist_directory.exists():
            shutil.rmtree(self.persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        if self.manifest_store.exists():
            self.manifest_store.unlink()
        self.vector_store = self._create_vector_store()

    def sync_history_code_to_data(self) -> None:
        """将 historyCode/*.py 同步到 data/，作为初始知识库。"""

        if not self.history_path.exists():
            return
        for source in self.history_path.glob("*.py"):
            target = self.data_path / source.name
            source_text = source.read_text(encoding="utf-8")
            if not target.exists() or target.read_text(encoding="utf-8") != source_text:
                target.write_text(source_text, encoding="utf-8")

    def load_document(self, force_reload: bool = False) -> int:
        self.sync_history_code_to_data()
        manifest = self._load_manifest()
        documents_added = 0

        for path in self._iter_allowed_files():
            file_hash = self._file_md5(path)
            relative_source = path.relative_to(self.data_path).as_posix()
            if not force_reload and manifest.get(relative_source, {}).get("md5") == file_hash:
                continue

            documents = self._load_python_file(path, relative_source)
            chunks = self.splitter.split_documents(documents)
            if not chunks:
                continue

            self._delete_documents_by_source(relative_source)
            ids = []
            for index, document in enumerate(chunks):
                document.metadata["chunk_index"] = index
                ids.append(self._build_chunk_id(relative_source, index, document.page_content))

            batch_size = int(self.config.get("batch_size", 10))
            for start in range(0, len(chunks), batch_size):
                self.vector_store.add_documents(chunks[start:start + batch_size], ids=ids[start:start + batch_size])
            manifest[relative_source] = {
                "md5": file_hash,
                "chunk_count": len(chunks),
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            }
            documents_added += len(chunks)

        existing_sources = {path.relative_to(self.data_path).as_posix() for path in self._iter_allowed_files()}
        self._cleanup_stale_sources(existing_sources, manifest)
        self._save_manifest(manifest)
        return documents_added

    def _iter_allowed_files(self) -> Iterable[Path]:
        suffixes = tuple(self.config.get("allow_knowledge_file_type", [".py"]))
        normalized_suffixes = tuple(suffix if suffix.startswith(".") else f".{suffix}" for suffix in suffixes)
        return sorted(path for path in self.data_path.rglob("*") if path.is_file() and path.suffix in normalized_suffixes)

    @staticmethod
    def _load_python_file(path: Path, relative_source: str) -> List[Document]:
        content = path.read_text(encoding="utf-8")
        return [
            Document(
                page_content=content,
                metadata={
                    "source": relative_source,
                    "source_type": path.suffix.lstrip("."),
                    "absolute_path": str(path),
                },
            )
        ]

    def _cleanup_stale_sources(self, existing_sources: set[str], manifest: Dict) -> None:
        for source in list(manifest.keys()):
            if source not in existing_sources:
                self._delete_documents_by_source(source)
                manifest.pop(source, None)

    def _delete_documents_by_source(self, source: str) -> None:
        try:
            self.vector_store.delete(where={"source": source})
        except Exception:
            pass

    def _load_manifest(self) -> Dict:
        if not self.manifest_store.exists():
            return {}
        try:
            with self.manifest_store.open("r", encoding="utf-8") as file:
                data = json.load(file)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_manifest(self, manifest: Dict) -> None:
        with self.manifest_store.open("w", encoding="utf-8") as file:
            json.dump(manifest, file, ensure_ascii=False, indent=2, sort_keys=True)

    @staticmethod
    def _file_md5(path: Path) -> str:
        return hashlib.md5(path.read_bytes()).hexdigest()

    @staticmethod
    def _build_chunk_id(source: str, chunk_index: int, content: str) -> str:
        digest = hashlib.md5(content.encode("utf-8")).hexdigest()[:12]
        return f"{source}:{chunk_index}:{digest}"


if __name__ == "__main__":
    service = VectorStoreService()
    added = service.load_document(force_reload=False)
    print(f"added={added}, total={service.get_collection_count()}")
