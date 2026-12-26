"""GAIA agent for the Hugging Face Agents Course, Unit 4 (smolagents CodeAgent + Gemini)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # anaconda ships a second OpenMP runtime

from dotenv import load_dotenv

import gaia_api
from answers import sanitize_answer
from attachments import extract_text, is_image

HF_USERNAME = "xxlhcvv"
AGENT_CODE_URL = "https://huggingface.co/spaces/xxlhcvv/gaia-final-agent/tree/main"
DEFAULT_MODEL = "gemini/gemini-flash-lite-latest"
DEFAULT_OUTPUT = "answers.json"
FILES_DIR = "files"

SYSTEM_PROMPT = """You are an expert research agent solving GAIA benchmark questions.
Work carefully: search the web, open the pages you need, and use Python for any calculation,
table handling or data manipulation. Verify facts with more than one source when possible.

Efficiency rules:
- Use short, specific search queries (2-5 words). If a search fails or returns nothing, rephrase once,
  then go directly to a known URL with visit_webpage instead of repeating the same query.
- Never print whole web pages; print only the lines or excerpts that matter.
- If Wikipedia returns 403/429, do NOT retry it or its mirrors; use the search snippets and other
  sources (Britannica, Discogs, AllMusic, official sites, news) instead.
- As soon as you have the evidence you need, call final_answer with the value and stop searching.

Code format (critical):
- Emit at most ONE code block per step: a line with only <code>, the Python code, then a line with only </code>.
- Write nothing after the closing </code>. Never write "Observation:", never invent tool output,
  never start a second <code> block in the same message.

Output rules for the final answer (strict):
- Report ONLY the answer value itself, with no explanation, no reasoning and no "FINAL ANSWER" text.
- Numbers must be plain digits: no thousands separators and no units (write 1420, not "1,420 km").
- Lists must be a single line of comma-separated items in the order asked, with no bullets.
- Answer in the language and form the question requests."""


def use_browser_user_agent() -> None:
    """Many sites (e.g. Wikipedia) answer 403 to the blank requests user agent.

    VisitWebpageTool builds a plain requests session, so we give every new session a browser UA.
    """
    import requests

    original_init = requests.Session.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                )
            }
        )

    requests.Session.__init__ = patched_init


def build_prompt(question: str, attachment_text: str, has_image: bool) -> str:
    parts = [f"Question:\n{question}"]
    if attachment_text:
        parts.append(
            "The question refers to the attached file. Its extracted content is:\n"
            f"<<<FILE\n{attachment_text}\nFILE>>>"
        )
    elif has_image:
        parts.append(
            "The question refers to an attached image, provided to you directly above as image input."
        )
    parts.append("Provide the final answer following the output rules exactly.")
    return "\n\n".join(parts)


class StepLogger:
    """Print one concise line per agent step (number, duration, output tokens)."""

    def __init__(self) -> None:
        self.count = 0

    def __call__(self, memory_step, agent=None) -> None:
        self.count += 1
        duration = getattr(getattr(memory_step, "timing", None), "duration", None)
        out_tokens = getattr(getattr(memory_step, "token_usage", None), "output_tokens", None)
        print(
            f"  . step {self.count}: {type(memory_step).__name__} "
            f"duration={duration if duration is not None else '?'}s out_tokens={out_tokens}",
            flush=True,
        )


def build_agent(model_id: str, api_key: str):
    from smolagents import (
        CodeAgent,
        DuckDuckGoSearchTool,
        LiteLLMModel,
        PythonInterpreterTool,
        VisitWebpageTool,
    )

    import litellm

    litellm.drop_params = True  # newer Gemini models reject temperature, drop it instead of failing
    model = LiteLLMModel(
        model_id=model_id,
        api_key=api_key,
        temperature=0.1,
        max_tokens=3000,
    )
    return CodeAgent(
        tools=[DuckDuckGoSearchTool(), VisitWebpageTool(), PythonInterpreterTool()],
        model=model,
        instructions=SYSTEM_PROMPT,
        max_steps=8,
        step_callbacks=[StepLogger()],
        verbosity_level=1,
        additional_authorized_imports=[
            "json",
            "re",
            "math",
            "statistics",
            "datetime",
            "collections",
            "itertools",
            "csv",
            "openpyxl",
            "pypdf",
            "docx",
        ],
    )


def ask_agent(agent, prompt: str, image_path: str | None) -> str:
    if not image_path:
        return agent.run(prompt)
    from smolagents import ChatMessage, MessageRole

    message = ChatMessage(
        role=MessageRole.USER,
        content=[
            {"type": "text", "text": prompt},
            {"type": "image", "image": image_path},
        ],
    )
    try:
        return agent.run(message)
    except Exception:  # noqa: BLE001 - fall back to text-only if vision input is unsupported
        return agent.run(prompt)


def prepare_task(question: dict[str, Any], files_dir: str) -> tuple[str, str | None]:
    task_id = question["task_id"]
    attachment_text = ""
    image_path: str | None = None
    if question.get("file_name"):
        try:
            local_path = gaia_api.download_file(task_id, files_dir, question["file_name"])
        except Exception as exc:  # noqa: BLE001 - a missing attachment must not stop the run
            print(f"  ! download failed: {exc}")
            local_path = None
        if local_path:
            print(f"  attachment -> {local_path}")
            if is_image(local_path):
                image_path = local_path
            else:
                attachment_text = extract_text(local_path)
    return build_prompt(question["question"], attachment_text, image_path is not None), image_path


def save_answers(answers: list[dict[str, Any]], output: str) -> None:
    Path(output).write_text(
        json.dumps(answers, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def extract_answer(model_id: str, api_key: str, question: str, raw: str) -> str:
    """Fallback when the agent hits max_steps without a clean final answer:
    ask the model once more to output only the answer value."""
    import litellm

    response = litellm.completion(
        model=model_id,
        api_key=api_key,
        messages=[
            {
                "role": "user",
                "content": (
                    "Below is a question and an agent's working output. "
                    "Reply with ONLY the final answer value itself: no explanation, "
                    "no units, no thousands separators, lists comma-separated.\n\n"
                    f"Question:\n{question}\n\nAgent output:\n{raw}"
                ),
            }
        ],
        temperature=0,
        max_tokens=200,
    )
    return sanitize_answer(response.choices[0].message.content)


def run(limit: int | None, output: str, only_ids: set[str] | None = None) -> list[dict[str, Any]]:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("GEMINI_API_KEY is not set (export it or put it in .env).")
    model_id = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)

    use_browser_user_agent()
    questions = gaia_api.fetch_questions(limit=limit)
    if only_ids:
        questions = [q for q in questions if q['task_id'] in only_ids]
    print(f"Loaded {len(questions)} question(s); model={model_id}")

    agent = build_agent(model_id, api_key)
    answers: list[dict[str, Any]] = []
    for index, question in enumerate(questions, start=1):
        print(f"\n[{index}/{len(questions)}] {question['task_id']}  (level {question.get('Level')})")
        print(f"  Q: {question['question'][:160].replace(chr(10), ' ')}")
        prompt, image_path = prepare_task(question, FILES_DIR)
        started = time.time()
        raw = ''
        for attempt in range(3):
            try:
                raw = ask_agent(agent, prompt, image_path)
            except Exception:
                traceback.print_exc()
                raw = ''
            if str(raw).strip():
                break
            print(f'  ! empty output, retry {attempt + 1}/3')
        answer = sanitize_answer(raw)
        if len(answer) > 80:
            try:
                answer = extract_answer(model_id, api_key, question['question'], str(raw))
                print('  (fallback extraction applied)')
            except Exception:
                traceback.print_exc()
        print(f"  A: {answer}  ({round(time.time() - started, 1)}s)")
        answers.append({"task_id": question["task_id"], "submitted_answer": answer})
        save_answers(answers, output)

    print(f"\nSaved {len(answers)} answer(s) to {Path(output).resolve()}")
    return answers


def retry_empty(output: str) -> None:
    path = Path(output)
    existing = json.loads(path.read_text(encoding='utf-8'))
    empty_ids = {a['task_id'] for a in existing if not str(a['submitted_answer']).strip()}
    if not empty_ids:
        print('No empty answers.')
        return
    print(f'Re-running {len(empty_ids)} empty answer(s)')
    fresh = run(None, 'answers_retry.json', only_ids=empty_ids)
    by_id = {a['task_id']: a['submitted_answer'] for a in fresh}
    for item in existing:
        if item['task_id'] in by_id and by_id[item['task_id']].strip():
            item['submitted_answer'] = by_id[item['task_id']]
    save_answers(existing, output)
    print(f"Merged into {output}: {sum(1 for a in existing if a['submitted_answer'].strip())}/{len(existing)} non-empty")


def submit(output: str) -> None:
    path = Path(output)
    if not path.exists():
        sys.exit(f"{path} not found; run the agent first.")
    answers = json.loads(path.read_text(encoding="utf-8"))
    result = gaia_api.submit_answers(HF_USERNAME, AGENT_CODE_URL, answers)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="GAIA agent for HF Agents Course Unit 4")
    parser.add_argument("--limit", type=int, default=None, help="only run the first N questions")
    parser.add_argument('--retry-empty', action='store_true', help='re-run only empty answers and merge')
    parser.add_argument("--submit", action="store_true", help="submit the saved answers.json")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help=f"answers file (default: {DEFAULT_OUTPUT})")
    args = parser.parse_args()

    if args.retry_empty:
        retry_empty(args.output)
    elif args.submit:
        submit(args.output)
    else:
        run(args.limit, args.output)


if __name__ == "__main__":
    main()
