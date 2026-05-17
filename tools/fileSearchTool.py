import re
from pathlib import Path

from crewai.tools import BaseTool


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HISTORY_DIR = PROJECT_ROOT / "historyCode"


class FileSearchTool(BaseTool):
    name: str = "file_search"
    description: str = "按文件名或关键词搜索historyCode目录下的历史Python游戏代码，并返回匹配片段。"

    def _run(self, query: str) -> str:
        keywords = [word for word in re.findall(r"[\w\u4e00-\u9fff]+", query.lower()) if word]
        if not HISTORY_DIR.exists():
            return "historyCode目录不存在。"
        if not keywords:
            return "请提供要搜索的文件名或关键词。"

        results = []
        for path in sorted(HISTORY_DIR.glob("*.py")):
            content = path.read_text(encoding="utf-8", errors="ignore")
            lines = content.splitlines()
            file_match = any(keyword in path.name.lower() for keyword in keywords)
            for line_number, line in enumerate(lines, start=1):
                lower_line = line.lower()
                if file_match or any(keyword in lower_line for keyword in keywords):
                    start = max(line_number - 2, 1)
                    end = min(line_number + 2, len(lines))
                    snippet = "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(start, end + 1))
                    results.append(f"{path.name}:{line_number}\n{snippet}")
                    break

        if not results:
            return "未在历史代码中找到匹配内容。"
        return "\n\n---\n\n".join(results[:5])


fileSearchTool = FileSearchTool()
