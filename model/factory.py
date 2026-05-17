import os
from abc import ABC, abstractmethod
from functools import lru_cache
from typing import Optional, Union

from crewai import LLM
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_openai import ChatOpenAI
import yaml


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_rag_config() -> dict:
    config_path = os.path.join(PROJECT_ROOT, "config", "rag.yaml")
    if not os.path.exists(config_path):
        return {}
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


class BaseModelFactory(ABC):
    """模型工厂抽象基类。"""

    @abstractmethod
    def generate(self) -> Optional[Union[Embeddings, BaseChatModel, LLM]]:
        pass


class ChatModelFactory(BaseModelFactory):
    """DeepSeek聊天模型工厂，供 LangChain RAG 总结链使用。"""

    def generate(self) -> BaseChatModel:
        rag_conf = _load_rag_config()
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise EnvironmentError("缺少环境变量 DEEPSEEK_API_KEY，无法初始化 DeepSeek Chat 模型。")
        return ChatOpenAI(
            base_url=os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com/v1"),
            api_key=api_key,
            model=os.getenv("DEEPSEEK_CHAT_MODEL", rag_conf.get("chat_model_name", "deepseek-chat")),
            temperature=float(os.getenv("DEEPSEEK_TEMPERATURE", "0.3")),
        )


class CrewAILLMFactory(BaseModelFactory):
    """DeepSeek聊天模型工厂，供 CrewAI Agent 使用。"""

    def generate(self) -> LLM:
        rag_conf = _load_rag_config()
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise EnvironmentError("缺少环境变量 DEEPSEEK_API_KEY，无法初始化 CrewAI DeepSeek LLM。")
        return LLM(
            model=os.getenv("DEEPSEEK_CREW_MODEL", f"deepseek/{rag_conf.get('chat_model_name', 'deepseek-chat')}"),
            api_key=api_key,
            base_url=os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com/v1"),
            temperature=float(os.getenv("DEEPSEEK_TEMPERATURE", "0.7")),
        )


class EmbeddingsFactory(BaseModelFactory):
    """DashScope text-embedding-v4 向量模型工厂。"""

    def generate(self) -> Embeddings:
        rag_conf = _load_rag_config()
        if not os.getenv("DASHSCOPE_API_KEY"):
            raise EnvironmentError("缺少环境变量 DASHSCOPE_API_KEY，无法初始化 text-embedding-v4 向量模型。")
        return DashScopeEmbeddings(model=rag_conf.get("embedding_model_name", "text-embedding-v4"))


@lru_cache(maxsize=1)
def get_chat_model() -> BaseChatModel:
    """惰性获取 DeepSeek 聊天模型，用于 RAG 总结。"""

    return ChatModelFactory().generate()


@lru_cache(maxsize=1)
def get_crewai_llm() -> LLM:
    """惰性获取 CrewAI 可识别的 DeepSeek LLM。"""

    return CrewAILLMFactory().generate()


@lru_cache(maxsize=1)
def get_embedding_model() -> Embeddings:
    """惰性获取 text-embedding-v4 向量模型。"""

    return EmbeddingsFactory().generate()
