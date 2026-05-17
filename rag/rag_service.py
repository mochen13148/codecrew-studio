from __future__ import annotations

import re
import threading
from typing import List

import yaml
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from model.factory import get_chat_model
from rag.vector_store import PROJECT_ROOT, VectorStoreService


def _load_rag_config() -> dict:
    config_path = PROJECT_ROOT / "config" / "rag.yaml"
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


class RagSummarizeService:
    """检索历史游戏代码，并总结可复用的实现线索。"""

    def __init__(self):
        self.config = _load_rag_config()
        self.vector_store = VectorStoreService()
        self._collection_ready_checked = False
        self._repair_lock = threading.Lock()
        self.top_k = int(self.vector_store.config.get("k", 4))
        self.candidate_k = int(self.vector_store.config.get("candidate_k", max(self.top_k * 2, self.top_k)))
        self.min_relevance_score = float(self.vector_store.config.get("min_relevance_score", 0.0))
        self.prompt_template = PromptTemplate.from_template(self.config.get("summary_prompt", "用户需求：{input}\n参考资料：{context}"))
        self.chain = self.prompt_template | get_chat_model() | StrOutputParser()

    def rag_search(self, query: str) -> str:
        docs = self.retriever_docs(query)
        if not docs:
            return "未检索到相关历史游戏代码。"

        context = self._format_context(docs)
        try:
            answer = self.chain.invoke({"input": query, "context": context}).strip()
        except Exception as exc:
            answer = f"已检索到历史代码，但总结模型暂时不可用：{exc}\n\n{context}"
        return answer + self._format_references(docs)

    def retriever_docs(self, query: str) -> List[Document]:
        self._ensure_collection_ready()
        try:
            candidates = self.vector_store.vector_store.similarity_search_with_relevance_scores(
                self._expand_query(query),
                k=self.candidate_k,
            )
        except Exception:
            self._repair_vector_store()
            candidates = self.vector_store.vector_store.similarity_search_with_relevance_scores(
                self._expand_query(query),
                k=self.candidate_k,
            )

        query_terms = self._query_terms(query)
        scored_docs = []
        for doc, relevance_score in candidates:
            if relevance_score < self.min_relevance_score:
                continue
            rerank_score = self._rerank_score(query_terms, doc.page_content, float(relevance_score))
            doc.metadata["relevance_score"] = round(float(relevance_score), 4)
            doc.metadata["rerank_score"] = round(float(rerank_score), 4)
            scored_docs.append((doc, rerank_score))

        scored_docs.sort(key=lambda item: item[1], reverse=True)
        return [doc for doc, _ in scored_docs[: self.top_k]]

    def _ensure_collection_ready(self) -> None:
        if self._collection_ready_checked:
            return
        self._collection_ready_checked = True
        if self.vector_store.get_collection_count() == 0:
            self.vector_store.load_document(force_reload=False)

    def _repair_vector_store(self) -> None:
        with self._repair_lock:
            self.vector_store.reset_store()
            self.vector_store.load_document(force_reload=True)
            self._collection_ready_checked = True

    @staticmethod
    def _expand_query(query: str) -> str:
        normalized = query.lower().strip()
        expansions = {
            "贪吃蛇": "snake pygame food collision score",
            "俄罗斯方块": "tetris pygame block rotate clear lines",
            "2048": "grid merge tile score",
            "飞机": "shooting bullet enemy pygame",
        }
        for key, value in expansions.items():
            if key in normalized:
                normalized = f"{normalized} {value}"
        return normalized

    @staticmethod
    def _query_terms(query: str) -> set[str]:
        return set(re.findall(r"[\u4e00-\u9fff]{2,}|[a-z0-9_]+", query.lower()))

    @staticmethod
    def _document_terms(content: str) -> set[str]:
        return set(re.findall(r"[\u4e00-\u9fff]{2,}|[a-z0-9_]+", content.lower()))

    def _rerank_score(self, query_terms: set[str], content: str, relevance_score: float) -> float:
        doc_terms = self._document_terms(content)
        coverage = len(query_terms & doc_terms) / max(len(query_terms), 1)
        return relevance_score * 0.7 + coverage * 0.3

    @staticmethod
    def _format_context(docs: List[Document]) -> str:
        parts = []
        for index, doc in enumerate(docs, start=1):
            source = doc.metadata.get("source", "unknown")
            chunk_index = doc.metadata.get("chunk_index", 0)
            parts.append(f"[片段{index}] source={source} chunk={chunk_index}\n{doc.page_content.strip()}")
        return "\n\n".join(parts)

    @staticmethod
    def _format_references(docs: List[Document]) -> str:
        references = []
        seen = set()
        for doc in docs:
            source = doc.metadata.get("source", "未知来源")
            chunk_index = doc.metadata.get("chunk_index", 0)
            key = (source, chunk_index)
            if key in seen:
                continue
            seen.add(key)
            references.append(f"{source}#chunk-{chunk_index}")
        return "\n\n参考来源：\n- " + "\n- ".join(references) if references else ""


_rag_service: RagSummarizeService | None = None


def get_rag_service() -> RagSummarizeService:
    global _rag_service
    if _rag_service is None:
        _rag_service = RagSummarizeService()
    return _rag_service
