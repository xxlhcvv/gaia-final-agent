"""Client for the Hugging Face Agents Course Unit 4 GAIA scoring API."""

from __future__ import annotations

import os
from typing import Any

import requests

BASE_URL = os.environ.get("GAIA_API_URL", "https://agents-course-unit4-scoring.hf.space").rstrip("/")

DEFAULT_TIMEOUT = 120


def fetch_questions(limit: int | None = None) -> list[dict[str, Any]]:
    """Download the question list from /questions and return the first `limit` items."""
    resp = requests.get(f"{BASE_URL}/questions", timeout=DEFAULT_TIMEOUT)
    resp.raise_for_status()
    questions = resp.json()
    if not isinstance(questions, list):
        raise RuntimeError(f"Unexpected /questions payload: {type(questions)}")
    return questions[:limit] if limit else questions


def download_file(task_id: str, dest_dir: str, file_name: str = "") -> str | None:
    """Download the attachment of a task to dest_dir. Returns the local path or None."""
    resp = requests.get(f"{BASE_URL}/files/{task_id}", timeout=DEFAULT_TIMEOUT, stream=True)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()

    suffix = os.path.splitext(file_name or "")[1]
    if not suffix:
        suffix = os.path.splitext(resp.url)[1].split("?")[0]
    if not suffix:
        disposition = resp.headers.get("content-disposition", "")
        if "filename=" in disposition:
            suffix = os.path.splitext(disposition.split("filename=")[-1].strip('"; '))[1]

    os.makedirs(dest_dir, exist_ok=True)
    local_path = os.path.join(dest_dir, f"{task_id}{suffix}")
    with open(local_path, "wb") as fh:
        for chunk in resp.iter_content(chunk_size=8192):
            fh.write(chunk)
    return local_path


def submit_answers(username: str, agent_code: str, answers: list[dict[str, Any]]) -> dict[str, Any]:
    """POST answers to /submit and return the score payload."""
    payload = {"username": username, "agent_code": agent_code, "answers": answers}
    resp = requests.post(f"{BASE_URL}/submit", json=payload, timeout=DEFAULT_TIMEOUT)
    if resp.status_code != 200:
        raise RuntimeError(f"Submit failed ({resp.status_code}): {resp.text}")
    return resp.json()
