import os
import subprocess
import sys
import tempfile

from crewai.tools import BaseTool


class CodeInterpreterTool(BaseTool):
    name: str = "code_interpreter"
    description: str = "执行Python代码并返回exit_code、stdout和stderr，适合检查游戏代码语法和运行错误。"

    def _run(self, code: str) -> str:
        if not code.strip():
            return "没有收到可执行的Python代码。"

        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as file:
            file.write(code)
            temp_path = file.name

        try:
            result = subprocess.run(
                [sys.executable, temp_path],
                capture_output=True,
                text=True,
                timeout=10,
                encoding="utf-8",
                errors="replace",
            )
            return (
                f"exit_code: {result.returncode}\n"
                f"stdout:\n{result.stdout or '<empty>'}\n"
                f"stderr:\n{result.stderr or '<empty>'}"
            )
        except subprocess.TimeoutExpired:
            return "代码执行超时（超过10秒）。"
        finally:
            try:
                os.remove(temp_path)
            except OSError:
                pass


codeInterpreterTool = CodeInterpreterTool()
