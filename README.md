# CodeCrew Studio

CodeCrew Studio 是一个基于 CrewAI 的多 Agent 代码生成与审查系统。项目通过 Streamlit 提供聊天式交互界面，当用户提出代码或工程需求时，系统会自动启动多 Agent 协作流程，完成需求分析、代码生成、质量审查和最终交付。

## Features

- 多 Agent 顺序协作：基于 CrewAI Sequential 流程构建 Senior Engineer、QA Engineer、Chief QA Engineer 三个角色。
- RAG 历史代码检索：基于 ChromaDB 和 DashScope Embeddings 构建本地向量知识库，支持历史代码相似检索。
- 代码审查工具链：封装 RAG Search、Code Interpreter、File Search 等工具，辅助代码生成、验证和修正。
- 聊天式前端：基于 Streamlit 实现普通聊天、代码任务识别、历史会话管理、代码展示与下载。
- 真实进度可视化：通过 CrewAI `task_callback` 驱动前端 Agent 工作框逐步显示，避免假进度。
- API 服务兼容：保留 FastAPI 接口，可按 OpenAI Chat Completions 风格调用本地服务。

## Tech Stack

- Python
- CrewAI
- LangChain
- Streamlit
- FastAPI
- ChromaDB
- DashScope Embeddings
- DeepSeek API

## Project Structure

```text
CodeCrew-Studio/
├── config/              # Agent、Task、RAG 配置
├── data/                # 示例/待入库代码数据
├── historyCode/         # 历史代码示例
├── model/               # LLM 和 Embedding 工厂
├── rag/                 # 向量库与检索逻辑
├── tools/               # CrewAI 自定义工具
├── utils/               # 会话存储等工具函数
├── crew.py              # CrewAI Agent、Task、Crew 编排
├── streamlit_app.py     # Streamlit 前端应用
├── main.py              # FastAPI 服务入口
├── apiTest.py           # API 调用测试脚本
└── requirements.txt
```

## Setup

建议使用 Python 3.10+。

```bash
pip install -r requirements.txt
```

复制环境变量模板：

```bash
cp .env.example .env
```

在 `.env` 中配置：

```env
DEEPSEEK_API_KEY=your_deepseek_api_key
DASHSCOPE_API_KEY=your_dashscope_api_key
```

项目默认使用 DeepSeek 作为聊天和 CrewAI Agent 模型；OpenAI 相关配置已留空，仅作为兼容选项保留。

## Run Streamlit App

```bash
streamlit run streamlit_app.py
```

打开浏览器中的 Streamlit 地址后，可以直接输入普通聊天内容，也可以输入代码任务，例如：

```text
帮我写一个批量重命名文件的 Python 脚本
```

当系统识别为代码任务时，会启动三阶段多 Agent 协作：

1. Senior Engineer：需求分析、RAG 检索、初版代码实现
2. QA Engineer：代码审查、工具验证、问题修正
3. Chief QA Engineer：最终质量检查与交付整理

## Run FastAPI Service

```bash
uvicorn main:app --host 0.0.0.0 --port 8012
```

接口风格兼容 Chat Completions：

```http
POST /v1/chat/completions
```

请求示例：

```json
{
  "messages": [
    {
      "role": "user",
      "content": "用 Python 写一个简洁的贪吃蛇游戏"
    }
  ],
  "stream": false
}
```

## Resume Summary

- 基于 CrewAI 构建 3 个角色 Agent 和 3 个顺序 Task，覆盖需求分析、代码审查、最终验收 3 个阶段。
- 基于 ChromaDB 搭建本地向量知识库，支持历史代码解析、分块入库与 Top-k 相似检索。
- 封装 RAG Search、Code Interpreter、File Search 共 3 类工具，形成检索增强、代码验证和历史文件搜索闭环。
- 基于 Streamlit 实现聊天式前端、JSON 会话持久化、代码展示下载和真实任务进度可视化。

## Notes

- 不要将 `.env`、`chat_history/`、`storage/`、`.venv/` 上传到 GitHub。
- 如果需要重新构建向量库，请先配置 `DASHSCOPE_API_KEY`。
- `main.py` 中 OpenAI 配置默认为空，本项目当前推荐通过 `DEEPSEEK_API_KEY` 运行。
