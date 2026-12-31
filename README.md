# LangChain + OpenAI (`uv` 작업공간)

`uv` + Python 3.10 기반 LangChain / OpenAI 실습 및 **가상 이메일 요약 에이전트** 작업공간입니다.

## 1. OpenAI API 키 설정

1. `.env.example` 파일을 `.env`로 복사합니다.
   ```powershell
   Copy-Item .env.example .env
   ```
2. `.env` 파일을 열어 `OPENAI_API_KEY=` 뒤에 본인의 키를 붙여넣고 저장합니다. *(따옴표·띄어쓰기 없이)*
   ```env
   OPENAI_API_KEY=sk-실제키
   ```
   *(주의: `.env`는 `.gitignore`에 포함되어 있어 GitHub에 올라가지 않습니다.)*

## 2. 기본 실습 실행

```powershell
# 설치 및 기본 연결 테스트
uv sync
uv run main.py
```
- Jupyter 노트북: `langchain_study.ipynb` (`.env` 로드, 기본 호출, LCEL 체인, 스트리밍)

## 3. 가상 이메일 요약 에이전트 (`email_agent.py` / `email_agent.ipynb`)

`mock_emails.json`(가상 메일 5통)을 LangChain Tool 4개(`list_emails`, `read_email`, `search_emails`, `mark_as_read`)로 연결해 에이전트가 스스로 메일을 조회·읽기·요약합니다.

```powershell
# 기본: 읽지 않은 메일 전체 중요도 순 요약 + 마감일/할 일 체크리스트
uv run email_agent.py

# 특정 질문 실행
uv run email_agent.py --query "인턴이나 장학금 관련 메일만 찾아서 핵심 일정만 정리해줘."

# 대화형 모드 (exit 또는 quit으로 종료)
uv run email_agent.py --chat
```
- Jupyter 노트북: `email_agent.ipynb` (VS Code 커널 `.venv (Python 3.10.11)` 선택 후 실행)

## 4. 패키지 추가하기

```powershell
uv add langchain-community pypdf faiss-cpu
```
