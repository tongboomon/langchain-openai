from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

PROJECT_ROOT = Path(__file__).resolve().parent
MOCK_EMAILS_PATH = PROJECT_ROOT / "mock_emails.json"
DEFAULT_MODEL = "gpt-5.4-nano"
DEFAULT_QUERY = "읽지 않은 메일을 전부 확인해서 중요도 순으로 요약하고, 해야 할 일과 마감일을 정리해줘."

SYSTEM_PROMPT = """너는 사용자의 받은편지함을 정리해 주는 똑똑한 한국어 이메일 요약 에이전트다.

규칙:
1. 반드시 제공된 도구(list_emails, read_email, search_emails, mark_as_read)를 호출해서 실제 메일 내용을 확인한 뒤 답하라. 내용을 추측하지 마라.
2. 여러 메일을 요약할 때는 list_emails로 목록을 먼저 확인하고, 해당하는 모든 메일을 read_email로 직접 읽어라.
3. 사용자가 읽음 처리를 명시적으로 요청하지 않았다면 mark_as_read는 호출하지 마라.
4. 각 메일은 아래 형식으로 깔끔하게 정리하라:
   - **제목**: 메일 제목
   - **보낸사람**: 발신자
   - **핵심 요약**: 1~2문장
   - **해야 할 일 (마감일)**: 구체적 액션과 마감 일정 (없으면 "없음")
   - **중요도**: 상 / 중 / 하 (광고·프로모션 메일은 반드시 "하")
5. 긴급하거나 마감이 임박한 메일부터 **중요도 순(상 → 중 → 하)**으로 정렬하라.
6. 마지막에 전체 **우선 처리 체크리스트**를 짧은 번호 목록으로 덧붙여라.
"""


def load_mock_emails(path: Path = MOCK_EMAILS_PATH) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, list):
        raise ValueError(f"메일 JSON 형식이 올바르지 않습니다(list 필요): {path}")
    return data


def _format_email_header(mail: dict[str, Any]) -> str:
    status = "읽지않음" if mail.get("unread") else "읽음"
    return f"[{mail['id']}] ({status}) {mail['date']} | {mail['sender']} | {mail['subject']}"


def create_email_tools(emails: list[dict[str, Any]]) -> list[Any]:
    """메모리 내 가상 메일함을 조작하는 LangChain Tool 4개를 생성한다."""

    @tool
    def list_emails(only_unread: bool = False) -> str:
        """받은편지함의 메일 목록(id, 읽음 상태, 날짜, 보낸사람, 제목)을 반환합니다. only_unread=True이면 읽지 않은 메일만 조회합니다."""
        targets = [m for m in emails if (not only_unread or m.get("unread"))]
        if not targets:
            return "해당 조건의 메일이 없습니다."
        return "\n".join(_format_email_header(m) for m in targets)

    @tool
    def read_email(email_id: str) -> str:
        """특정 email_id(예: mail-001)의 전체 본문을 반환합니다."""
        target = next((m for m in emails if m["id"] == email_id.strip()), None)
        if target is None:
            return f"오류: '{email_id}'에 해당하는 메일을 찾을 수 없습니다."
        status = "읽지않음" if target.get("unread") else "읽음"
        return (
            f"ID: {target['id']}\n"
            f"상태: {status}\n"
            f"날짜: {target['date']}\n"
            f"보낸사람: {target['sender']}\n"
            f"제목: {target['subject']}\n"
            f"---\n"
            f"{target['body']}"
        )

    @tool
    def search_emails(keyword: str) -> str:
        """제목, 보낸사람, 본문에 keyword가 포함된 메일 목록을 검색해 반환합니다."""
        q = keyword.strip().lower()
        if not q:
            return "검색어를 입력해 주세요."
        hits = [
            m
            for m in emails
            if q in m["subject"].lower() or q in m["sender"].lower() or q in m["body"].lower()
        ]
        if not hits:
            return f"'{keyword}'와(과) 일치하는 메일이 없습니다."
        return "\n".join(_format_email_header(m) for m in hits)

    @tool
    def mark_as_read(email_id: str) -> str:
        """특정 email_id의 메일을 메모리상에서 '읽음' 상태로 변경합니다."""
        target = next((m for m in emails if m["id"] == email_id.strip()), None)
        if target is None:
            return f"오류: '{email_id}'에 해당하는 메일을 찾을 수 없습니다."
        target["unread"] = False
        return f"'{email_id}' ({target['subject']}) 메일을 읽음으로 표시했습니다."

    return [list_emails, read_email, search_emails, mark_as_read]


def ensure_api_key() -> bool:
    load_dotenv(PROJECT_ROOT / ".env", override=True)
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "sk-your-api-key-here":
        print("OPENAI_API_KEY가 설정되지 않았습니다.")
        print("1. '.env' 파일을 열어 OPENAI_API_KEY= 뒤에 실제 키를 입력하세요.")
        print("2. 다시 실행하세요: uv run email_agent.py")
        return False
    return True


def build_email_agent(
    model_name: str = DEFAULT_MODEL,
    emails_path: Path = MOCK_EMAILS_PATH,
) -> tuple[Any, list[dict[str, Any]]]:
    emails = load_mock_emails(emails_path)
    tools = create_email_tools(emails)
    llm = ChatOpenAI(model=model_name, temperature=0)
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
    )
    return agent, emails


def run_agent(agent: Any, user_query: str) -> str:
    result = agent.invoke({"messages": [{"role": "user", "content": user_query}]})
    messages = result["messages"]

    tool_calls: list[str] = []
    for msg in messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                args_str = ", ".join(f"{k}={v!r}" for k, v in tc["args"].items())
                tool_calls.append(f"{tc['name']}({args_str})")

    print("=== 에이전트가 호출한 도구 ===")
    if tool_calls:
        for call in tool_calls:
            print(f"- {call}")
    else:
        print("- (호출된 도구 없음)")

    final_text = str(messages[-1].content)
    print("\n=== 요약 결과 ===")
    print(final_text)
    return final_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LangChain 가상 이메일 요약 에이전트")
    parser.add_argument("--query", default=None, help="실행할 단일 질문")
    parser.add_argument("--chat", action="store_true", help="대화형 모드 (exit/quit으로 종료)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"사용할 OpenAI 모델 (기본: {DEFAULT_MODEL})")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not ensure_api_key():
        return

    agent, emails = build_email_agent(model_name=args.model)
    unread_count = sum(1 for m in emails if m.get("unread"))
    print(f"가상 메일함 로드 완료: 총 {len(emails)}통 (읽지 않음 {unread_count}통) | 모델: {args.model}\n")

    if args.chat:
        print("대화형 모드 시작 (종료: exit 또는 quit)")
        while True:
            try:
                user_input = input("\n질문> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n종료합니다.")
                break
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                print("종료합니다.")
                break
            run_agent(agent, user_input)
        return

    query = args.query or DEFAULT_QUERY
    print(f"질문: {query}\n")
    run_agent(agent, query)


if __name__ == "__main__":
    main()
