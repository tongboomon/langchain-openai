from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


def main() -> None:
    load_dotenv(override=True)

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "sk-your-api-key-here":
        print("OPENAI_API_KEY가 설정되지 않았습니다.")
        print("1. '.env' 파일을 여세요.")
        print("2. 아래 줄의 '=' 뒤에 본인의 OpenAI API 키를 붙여넣고 저장하세요:")
        print("   OPENAI_API_KEY=sk-실제키")
        print("3. 다시 실행하세요: uv run main.py")
        return

    llm = ChatOpenAI(model="gpt-5.4-nano")
    response = llm.invoke("안녕하세요! LangChain과 OpenAI 연결 테스트입니다. 한 문장으로 답해주세요.")
    print("응답:", response.content)


if __name__ == "__main__":
    main()
