# GAIA Final Agent — Hugging Face Agents Course Unit 4

A [smolagents](https://github.com/huggingface/smolagents) `CodeAgent` powered by Gemini (via
`LiteLLMModel`) that answers the 20 GAIA validation questions served by the Hugging Face
Agents Course Unit 4 scoring space, and submits them for grading.

**Result: 12 / 20 correct (60%)** on 2026-12-26 — double the ~30% pass bar — earning the
course's Certificate of Excellence. The same code is published in the public Hugging Face
Space [xxlhcvv/gaia-final-agent](https://huggingface.co/spaces/xxlhcvv/gaia-final-agent)
(a static Space, because a free HF account cannot duplicate the official Gradio template;
the agent itself runs locally).

## How it works

```
scoring API ──GET /questions──▶ main.py ──▶ CodeAgent (Gemini via LiteLLM)
     ▲                              │            ├─ DuckDuckGoSearchTool
     │                              │            ├─ VisitWebpageTool
     │                              │            └─ PythonInterpreterTool
     │                              ▼
     └──POST /submit── answers.json (written incrementally, one entry per question)
```

- **Questions**: pulled from `https://agents-course-unit4-scoring.hf.space/questions`
  (first 20, GAIA validation Level 1 subset). Exact-match grading, so answers must be the
  bare value — no explanations, no `FINAL ANSWER:` prefix, no thousands separators or units.
- **Attachments**: files referenced by a question are downloaded from `/files/{task_id}` and
  parsed locally — xlsx / pdf / docx / csv / txt extracted to text (`attachments.py`),
  images passed to the model as vision input.
- **Answer cleaning** (`answers.py`): extracts the value after the last `Final Answer:`
  marker, strips trailing periods on single-word answers, and normalises lists to
  comma-separated form.
- **Fallback extraction**: if a cleaned answer is still longer than 80 characters, the model
  is asked once more to output only the answer value. This fixed the dirtiest outputs in
  testing.
- **Empty-answer retry**: model calls that fail with `MALFORMED_FUNCTION_CALL` produce empty
  answers; each question retries up to 3 times, and `--retry-empty` re-runs only the empty
  ones and merges them back into `answers.json`. In the final run, 4 of 20 answers came back
  empty and all 4 were recovered this way.
- **Per-step logging**: a step logger prints every agent step, so a stuck question is visible
  immediately instead of after a long silent run. `max_steps=8` caps runaway loops.

## Model choice (learned the hard way)

- `gemini-3-flash-preview` free tier allows only **20 requests/day** — debugging burned the
  whole quota before the real run. Not viable for 20 multi-step questions.
- `gemini-2.5-flash` returns 404 "no longer available to new users" for newly created keys.
- Final model: **`gemini/gemini-flash-lite-latest`** via LiteLLM. Weaker reasoning (the same
  question answered 3 and 4 on two runs), but the quota survives a full run.
- Passing `reasoning_effort="low"` to `LiteLLMModel` triggers `MALFORMED_FUNCTION_CALL`;
  removing it fixed the failures.
- Wikipedia returned HTTP 429 to our IP (all language editions and the REST API), so the
  agent relies on search snippets and other sources. DuckDuckGo occasionally returns
  "No results" and succeeds on retry.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the project root with your own Gemini API key
(from [Google AI Studio](https://aistudio.google.com/apikey)):

```
GEMINI_API_KEY=your-key-here
```

The key is read from the environment only — never hard-coded, and `.env` is git-ignored.

## Usage

```powershell
python main.py --limit 1        # smoke-test one question
python main.py --limit 3        # small batch, check answer formatting
python main.py                  # all 20 questions -> answers.json
python main.py --retry-empty    # re-run only empty answers and merge
python main.py --submit         # POST answers.json to the scoring API
```

A full 20-question run took about 15.5 minutes. `answers.json` is written incrementally
after each question, so an interrupted run loses nothing.

## Files

| File | Purpose |
|---|---|
| `main.py` | CLI entry point, agent construction, run/retry/submit logic |
| `gaia_api.py` | Scoring API client (`/questions`, `/files/{task_id}`, `/submit`) |
| `attachments.py` | Attachment download and text extraction (pdf/docx/xlsx/csv/txt, images) |
| `answers.py` | Answer cleaning and normalisation for exact-match grading |
| `requirements.txt` | smolagents, litellm, pypdf, ddgs, openpyxl, python-docx |

## Known limitations

- Video questions and questions whose attachment code was never actually executed are
  unreliable — the agent sometimes reasons about code instead of running it.
- Flash-Lite reasoning is inconsistent; a stronger model would score higher but needs a
  paid quota.
- Search quality depends on DuckDuckGo snippets when source sites block the IP.

## Authorship

Built on 2026-12-26 by directing multiple AI tools: the initial project was generated by
TRAE CN from a written spec, then reviewed and hardened (fallback extraction, empty-answer
retry, answer cleaning, model/quota fixes) with Muse. Submitted by the author under the
Hugging Face account `xxlhcvv`.

## License

MIT
