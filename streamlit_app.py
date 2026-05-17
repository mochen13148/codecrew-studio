import os
import queue
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, List, Optional

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from crew import CrewtestprojectCrew
from model.factory import get_chat_model, get_crewai_llm
from utils.chat_memory import delete_session as delete_memory_session
from utils.chat_memory import list_sessions, save_session


@dataclass
class ChatSession:
    id: str
    title: str
    messages: List[Dict[str, str]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


CODE_INTENT_KEYWORDS = {
    "代码", "编程", "程序", "脚本", "函数", "类", "接口", "api", "fastapi", "streamlit",
    "flask", "django", "爬虫", "自动化", "数据处理", "数据库", "sql", "前端", "后端",
    "项目", "工程", "模块", "重构", "修复", "bug", "报错", "实现", "开发", "生成",
    "写一个", "做一个", "帮我写", "帮我实现", "优化", "测试", "单元测试", "游戏",
    "pygame", "贪吃蛇", "俄罗斯方块", "2048", "猜数字", "扫雷", "五子棋",
    "题目", "算法", "leetcode", "力扣", "给定", "输入", "输出", "示例", "复杂度",
    "动态规划", "双指针", "回溯", "递归", "二分", "栈", "队列", "链表", "二叉树",
}

CHAT_ONLY_PATTERNS = {
    "你好", "您好", "hello", "hi", "hey", "在吗", "谢谢", "thanks", "你是谁", "介绍一下",
}

SYSTEM_CHAT_PROMPT = """你是一个通用代码编写助手，也可以和用户正常聊天。
当用户只是问候、闲聊、询问能力或讨论思路时，请自然回答，不要生成代码。
当用户明确要求写代码、改代码、修 bug、设计工程方案时，可以先简要确认需求，并建议用户给出更具体的信息。
回答要简洁、友好、中文优先。"""

SUMMARY_PROMPT = """请为下面这次代码生成结果写一个简短中文说明。
要求：
1. 用 3-5 条 bullet 总结这段代码实现了什么。
2. 提醒如何运行或集成。
3. 不要重复粘贴完整代码。

用户需求：
{prompt}

代码结果：
{code}
"""

AGENT_FLOW = [
    {
        "role": "Senior Engineer",
        "title": "任务1：需求分析与初版实现",
        "desc": "理解用户要做的代码/工程任务，检索历史知识库，给出第一版可运行实现。",
        "tools": "RAG Search",
    },
    {
        "role": "QA Engineer",
        "title": "任务2：质量检查与工具验证",
        "desc": "检查语法、依赖、边界和运行风险；必要时执行代码或搜索历史文件修正问题。",
        "tools": "Code Interpreter / File Search",
    },
    {
        "role": "Chief QA Engineer",
        "title": "任务3：最终审查与交付整理",
        "desc": "确认最终代码满足需求，清理多余内容，输出可交付版本。",
        "tools": "Final Review",
    },
]

AGENT_STAGE_CAPTIONS = {
    "senior": "Senior Engineer 正在处理：理解需求、检索 RAG、编写初版。",
    "qa": "QA Engineer 正在处理：审查代码、调用工具验证并修正问题。",
    "chief": "Chief QA Engineer 正在处理：最终质量把关和交付整理。",
    "done": "多 Agent 协作已完成。",
}


def render_agent_flow(stage: str = "done"):
    status_map = {
        "planned": [],
        "senior": ["进行中"],
        "qa": ["已完成", "进行中"],
        "chief": ["已完成", "已完成", "进行中"],
        "done": ["已完成", "已完成", "已完成"],
    }
    statuses = status_map.get(stage, status_map["done"])
    cards = []
    for item, status in zip(AGENT_FLOW[:len(statuses)], statuses):
        card_class = "agent-step done" if status == "已完成" else "agent-step running" if status == "进行中" else "agent-step"
        cards.append(
            f"<div class='{card_class}'>"
            f"<div><div class='agent-role'>{item['role']}</div><div class='agent-status'>{status}</div></div>"
            f"<div class='agent-desc'><strong>{item['title']}</strong><br>{item['desc']}</div>"
            f"<div class='agent-tools'>{item['tools']}</div>"
            f"</div>"
        )
    st.markdown("<div class='agent-flow'>" + "".join(cards) + "</div>", unsafe_allow_html=True)


def render_live_agent_flow(stage: str):
    render_agent_flow(stage)
    caption = AGENT_STAGE_CAPTIONS.get(stage)
    if caption:
        st.caption(caption)

st.set_page_config(
    page_title="CrewAI 通用代码助手",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={},
)

st.markdown(
    """
    <style>
    :root {
        --bg: #0b0f17;
        --panel: #101722;
        --panel-2: #151e2c;
        --line: #263346;
        --text: #edf4ff;
        --muted: #a8b4c7;
        --accent: #55d6a6;
        --accent-2: #7aa7ff;
    }
    html, body, [class*="css"] { color: var(--text); }
    .stApp {
        background:
            radial-gradient(900px 380px at 18% -8%, rgba(85, 214, 166, 0.13), transparent 62%),
            radial-gradient(760px 320px at 92% 0%, rgba(122, 167, 255, 0.12), transparent 58%),
            linear-gradient(180deg, #0b0f17 0%, #0d131d 45%, #0a0d14 100%);
    }
    header[data-testid="stHeader"] { background: #080c12; border-bottom: 1px solid #1d2634; }
    .main .block-container { max-width: 1040px; padding-top: 1.25rem; padding-bottom: 6.4rem; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0e1520 0%, #101826 100%);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] * { color: var(--text) !important; }
    [data-testid="stSidebar"] .stButton button {
        background: #1a2333; color: var(--text) !important; border: 1px solid #2a374b;
        border-radius: 8px; min-height: 2.55rem; font-weight: 700; box-shadow: none;
    }
    [data-testid="stSidebar"] .stButton button:hover { border-color: var(--accent); background: #203146; }
    .topbar {
        display: flex; align-items: flex-end; justify-content: space-between; gap: 1rem;
        padding: 0.25rem 0 1rem; border-bottom: 1px solid var(--line); margin-bottom: 1rem;
    }
    .app-title { margin: 0; color: var(--text); font-size: 1.72rem; line-height: 1.15; font-weight: 800; letter-spacing: 0; }
    .app-sub { margin: 0.35rem 0 0; color: var(--muted); font-size: 0.96rem; line-height: 1.6; }
    .tag-row { display: flex; gap: 0.45rem; flex-wrap: wrap; justify-content: flex-end; min-width: 240px; }
    .tag {
        display: inline-flex; align-items: center; min-height: 1.9rem; padding: 0 0.65rem;
        border: 1px solid #304058; border-radius: 999px; background: #121b29;
        color: #dce8f8; font-size: 0.82rem; font-weight: 700; white-space: nowrap;
    }
    .empty-state {
        border: 1px dashed #324159; background: rgba(16, 23, 34, 0.72); border-radius: 8px;
        padding: 0.9rem 1rem; color: var(--muted); margin-bottom: 1rem;
    }
    div[data-testid="stChatMessage"] {
        border-radius: 8px; border: 1px solid var(--line); background: rgba(16, 23, 34, 0.94); box-shadow: none;
    }
    div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
    div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li { color: var(--text); line-height: 1.72; }
    div[data-testid="stChatInput"] {
        background: #111827; border: 1px solid #2a3548; border-radius: 8px; box-shadow: 0 12px 34px rgba(0,0,0,0.28);
    }
    div[data-testid="stChatInput"] textarea { color: var(--text); font-size: 1rem; }
    .stButton button { border-radius: 8px; border: 1px solid #324159; background: #182234; color: var(--text); font-weight: 700; }
    .stDownloadButton button { border-radius: 8px; background: var(--accent); color: #07110d; border: 0; font-weight: 800; }
    div[data-testid="stAlert"] { background: #132235; color: #cfe4ff; border: 1px solid #2a4260; border-radius: 8px; }
    pre { border-radius: 8px !important; border: 1px solid #263346 !important; }
    .agent-flow {
        display: grid;
        gap: 0.65rem;
        margin: 0.85rem 0 1rem;
    }
    .agent-step {
        display: grid;
        grid-template-columns: 12rem 1fr auto;
        gap: 0.85rem;
        align-items: start;
        border: 1px solid #304058;
        background: linear-gradient(180deg, rgba(20, 31, 46, 0.98), rgba(14, 22, 34, 0.98));
        border-radius: 8px;
        padding: 0.85rem 0.95rem;
    }
    .agent-step.done { border-color: rgba(85, 214, 166, 0.72); }
    .agent-step.running { border-color: rgba(122, 167, 255, 0.9); box-shadow: 0 0 0 1px rgba(122, 167, 255, 0.18); }
    .agent-role { color: var(--text); font-size: 0.95rem; font-weight: 800; margin-bottom: 0.2rem; }
    .agent-status { color: var(--accent); font-size: 0.82rem; font-weight: 800; }
    .agent-desc { color: var(--muted); font-size: 0.88rem; line-height: 1.6; }
    .agent-tools {
        color: #d7e6ff;
        font-size: 0.78rem;
        white-space: nowrap;
        border: 1px solid #314158;
        background: #121b29;
        border-radius: 999px;
        padding: 0.25rem 0.55rem;
    }
    .artifact-note {
        border-left: 3px solid var(--accent);
        background: rgba(85, 214, 166, 0.08);
        padding: 0.65rem 0.8rem;
        border-radius: 6px;
        margin: 0.65rem 0 0.85rem;
        color: #dff7ec;
    }
    @media (max-width: 760px) {
        .topbar { align-items: flex-start; flex-direction: column; }
        .tag-row { justify-content: flex-start; min-width: 0; }
        .app-title { font-size: 1.45rem; }
        .agent-step { grid-template-columns: 1fr; }
        .agent-tools { white-space: normal; width: fit-content; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def session_to_dict(session: ChatSession) -> Dict:
    return asdict(session)


def session_from_dict(data: Dict) -> ChatSession:
    return ChatSession(
        id=data.get("id") or uuid.uuid4().hex,
        title=data.get("title") or "新的会话",
        messages=data.get("messages") or [],
        created_at=float(data.get("created_at") or time.time()),
        updated_at=float(data.get("updated_at") or time.time()),
    )


def persist_current_session() -> None:
    save_session(session_to_dict(get_current_session()))


def init_state():
    if "sessions" not in st.session_state:
        stored_sessions = list_sessions()
        if stored_sessions:
            sessions = {item["id"]: session_from_dict(item) for item in stored_sessions}
            st.session_state.sessions = sessions
            st.session_state.current_session_id = stored_sessions[0]["id"]
        else:
            session = ChatSession(id=uuid.uuid4().hex, title="新的会话")
            st.session_state.sessions = {session.id: session}
            st.session_state.current_session_id = session.id
            save_session(session_to_dict(session))
    if "crew_model" not in st.session_state:
        st.session_state.crew_model = None
    if "chat_model" not in st.session_state:
        st.session_state.chat_model = None


def get_current_session() -> ChatSession:
    return st.session_state.sessions[st.session_state.current_session_id]


def create_session(title: str = "新的会话"):
    current = get_current_session()
    if not current.messages and current.title == "新的会话":
        return
    session = ChatSession(id=uuid.uuid4().hex, title=title)
    st.session_state.sessions[session.id] = session
    st.session_state.current_session_id = session.id
    save_session(session_to_dict(session))


def delete_session_by_id(session_id: str):
    delete_memory_session(session_id)
    if len(st.session_state.sessions) == 1:
        session = ChatSession(id=uuid.uuid4().hex, title="新的会话")
        st.session_state.sessions = {session.id: session}
        st.session_state.current_session_id = session.id
        save_session(session_to_dict(session))
        return
    st.session_state.sessions.pop(session_id, None)
    if st.session_state.current_session_id == session_id:
        latest = sorted(st.session_state.sessions.values(), key=lambda item: item.updated_at, reverse=True)
        st.session_state.current_session_id = latest[0].id


@st.dialog("确认删除会话")
def confirm_delete_session(session_id: str):
    session = st.session_state.sessions.get(session_id)
    title = session.title if session else "这个会话"
    st.write(f"确定要删除「{title}」吗？删除后无法恢复。")
    left, right = st.columns(2)
    with left:
        if st.button("确定删除", type="primary", use_container_width=True):
            delete_session_by_id(session_id)
            st.rerun()
    with right:
        if st.button("取消", use_container_width=True):
            st.rerun()


def classify_prompt(prompt: str) -> str:
    normalized = re.sub(r"\s+", "", prompt.strip().lower())
    if not normalized:
        return "chat"
    if normalized in CHAT_ONLY_PATTERNS or (len(normalized) <= 8 and any(item in normalized for item in CHAT_ONLY_PATTERNS)):
        return "chat"
    if any(keyword.lower() in normalized for keyword in CODE_INTENT_KEYWORDS):
        return "code"
    return "chat"


def extract_python_code(text: str) -> str:
    fenced = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced[-1].strip()
    return text.strip()


def build_memory_messages(session: ChatSession, current_prompt: str):
    messages = [SystemMessage(content=SYSTEM_CHAT_PROMPT)]
    recent = session.messages[-10:]
    for item in recent:
        content = item.get("summary") or item.get("content") or ""
        if not content:
            continue
        if item.get("role") == "user":
            messages.append(HumanMessage(content=content))
        elif item.get("role") == "assistant":
            messages.append(AIMessage(content=content))
    messages.append(HumanMessage(content=current_prompt))
    return messages


def run_chat(prompt: str, session: ChatSession) -> str:
    if st.session_state.chat_model is None:
        st.session_state.chat_model = get_chat_model()
    response = st.session_state.chat_model.invoke(build_memory_messages(session, prompt))
    return response.content.strip()


def run_crew(code_request: str, progress_callback: Optional[Callable[[str], None]] = None) -> str:
    if st.session_state.crew_model is None:
        st.session_state.crew_model = get_crewai_llm()
    crew = CrewtestprojectCrew(st.session_state.crew_model, progress_callback=progress_callback).crew()
    result = crew.kickoff(inputs={"game": code_request})
    return str(result)


def run_crew_with_live_progress(code_request: str, flow_placeholder) -> str:
    progress_events = queue.Queue()
    crew_model = st.session_state.crew_model

    if crew_model is None:
        crew_model = get_crewai_llm()
        st.session_state.crew_model = crew_model

    def report_progress(stage: str):
        progress_events.put(("stage", stage))

    def worker():
        try:
            crew = CrewtestprojectCrew(crew_model, progress_callback=report_progress).crew()
            result = crew.kickoff(inputs={"game": code_request})
            progress_events.put(("result", str(result)))
        except Exception as exc:
            progress_events.put(("error", exc))

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    current_stage = "senior"
    with flow_placeholder.container():
        render_live_agent_flow(current_stage)

    result_text = None
    error = None
    while thread.is_alive() or not progress_events.empty():
        try:
            event_type, payload = progress_events.get(timeout=0.2)
        except queue.Empty:
            continue

        if event_type == "stage":
            current_stage = payload
            with flow_placeholder.container():
                render_live_agent_flow(current_stage)
        elif event_type == "result":
            result_text = payload
        elif event_type == "error":
            error = payload

    thread.join(timeout=0)

    if error:
        raise error
    if result_text is None:
        raise RuntimeError("CrewAI 未返回结果")
    return result_text


def summarize_code_result(prompt: str, code_result: str) -> str:
    try:
        if st.session_state.chat_model is None:
            st.session_state.chat_model = get_chat_model()
        response = st.session_state.chat_model.invoke(SUMMARY_PROMPT.format(prompt=prompt, code=code_result[:12000]))
        return response.content.strip()
    except Exception:
        return "已完成代码生成。下面是最终代码，可直接复制或下载后运行。"


def render_assistant_message(message: Dict):
    if message.get("type") == "code":
        render_agent_flow(message.get("agent_stage", "done"))
        st.markdown('<div class="artifact-note">多 Agent 协作已完成：下面先是结果说明，然后是最终代码。</div>', unsafe_allow_html=True)
        if message.get("summary"):
            st.markdown(message["summary"])
        code = extract_python_code(message.get("content", ""))
        st.code(code, language="python")
        st.download_button(
            "下载代码",
            data=code.encode("utf-8"),
            file_name="generated_code.py",
            mime="text/x-python",
            key=f"download-{hash(message.get('content', ''))}",
        )
    else:
        st.markdown(message.get("content", ""))


init_state()

with st.sidebar:
    st.header("会话")
    if st.button("新建会话", use_container_width=True):
        create_session()
        st.rerun()

    sessions = sorted(st.session_state.sessions.values(), key=lambda item: item.updated_at, reverse=True)
    for item in sessions:
        label = item.title[:18] or "未命名会话"
        row, remove = st.columns([0.84, 0.16], gap="small")
        with row:
            if st.button(label, key=f"session-{item.id}", use_container_width=True):
                st.session_state.current_session_id = item.id
                st.rerun()
        with remove:
            if st.button("×", key=f"delete-{item.id}", help=f"删除「{label}」", use_container_width=True):
                confirm_delete_session(item.id)

    st.divider()
    st.caption("快捷任务")
    examples = [
        "你好，介绍一下你能帮我做什么",
        "帮我写一个批量重命名文件的 Python 脚本",
        "帮我实现一个 FastAPI 用户登录接口示例",
        "写一个 pygame 贪吃蛇游戏，包含计分和重新开始",
    ]
    selected_example = None
    for example in examples:
        if st.button(example, key=f"example-{example}", use_container_width=True):
            selected_example = example

session = get_current_session()
st.markdown(
    """
    <div class="topbar">
        <div>
            <h1 class="app-title">CrewAI 通用代码助手</h1>
            <p class="app-sub">可正常聊天；当你明确提出代码或工程需求时，才启动多 Agent 编码、审查和验证流程。</p>
        </div>
        <div class="tag-row">
            <span class="tag">通用编码</span>
            <span class="tag">会话记忆</span>
            <span class="tag">DeepSeek</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not session.messages:
    st.markdown(
        '<div class="empty-state">可以先打个招呼，也可以直接提出代码任务，例如：帮我写一个批量处理 CSV 的 Python 脚本。</div>',
        unsafe_allow_html=True,
    )

for message in session.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            render_assistant_message(message)
        else:
            st.markdown(message["content"])

prompt = selected_example or st.chat_input("可以聊天，也可以描述代码/工程需求")

if prompt:
    if session.title == "新的会话":
        session.title = prompt[:20]
    session.messages.append({"role": "user", "content": prompt, "type": "text"})
    session.updated_at = time.time()
    persist_current_session()

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            if classify_prompt(prompt) == "code":
                flow_placeholder = st.empty()
                code_answer = run_crew_with_live_progress(prompt, flow_placeholder)
                summary = summarize_code_result(prompt, code_answer)
                with flow_placeholder.container():
                    render_live_agent_flow("done")
                assistant_message = {
                    "role": "assistant",
                    "content": code_answer,
                    "summary": summary,
                    "type": "code",
                    "agent_stage": "done",
                }
                st.markdown('<div class="artifact-note">多 Agent 协作已完成：下面先是结果说明，然后是最终代码。</div>', unsafe_allow_html=True)
                if summary:
                    st.markdown(summary)
                code = extract_python_code(code_answer)
                st.code(code, language="python")
                st.download_button(
                    "下载代码",
                    data=code.encode("utf-8"),
                    file_name="generated_code.py",
                    mime="text/x-python",
                    key=f"download-new-{time.time()}",
                )
            else:
                with st.spinner("思考中..."):
                    answer = run_chat(prompt, session)
                assistant_message = {"role": "assistant", "content": answer, "type": "text"}
                st.caption("普通聊天模式：未启动多 Agent 编码流程。")
                st.markdown(answer)

            session.messages.append(assistant_message)
            session.updated_at = time.time()
            persist_current_session()
        except Exception as exc:
            error_text = f"运行失败：{exc}"
            st.error(error_text)
            session.messages.append({"role": "assistant", "content": error_text, "type": "text"})
            session.updated_at = time.time()
            persist_current_session()


