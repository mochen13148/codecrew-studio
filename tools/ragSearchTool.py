from crewai.tools import BaseTool

from rag.rag_service import get_rag_service


class RagSearchTool(BaseTool):
    name: str = "rag_search"
    description: str = "搜索历史游戏代码和编程知识，返回可复用思路、代码线索和引用来源。"

    def _run(self, query: str) -> str:
        return get_rag_service().rag_search(query)


ragSearchTool = RagSearchTool()
