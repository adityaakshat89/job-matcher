# Conversational AI Job Matcher

A Streamlit app that turns a multi-turn conversation into structured search constraints, hard-filters a job catalogue, ranks what remains against your resume, and explains each match.

**Live demo:** https://job-matcherr.streamlit.app

![App screenshot](image-3.png)

## How it works

1. **Extraction**: `openrouter/free` proposes an updated `CandidateConstraints`.
2. **Guardrails** (`guardrails.py`): rules based on the literal message decide what may change, so earlier roles and dealbreakers survive follow-ups.
3. **Hard filter**: work mode, monthly stipend floor and dealbreakers.
4. **Ranking**: `all-MiniLM-L6-v2` cosine similarity over ~150-word resume chunks and target roles.
5. **Explanation**: up to three parallel calls. Matched and missing skills are computed from literal resume text (plus a small alias list); the model writes only the rationale that is displayed with them.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit UI |
| `agent.py` | LLM calls, filtering, ranking, explanations |
| `guardrails.py` | Deterministic multi-turn rules |
| `schemas.py` | Pydantic models |
| `evals.py` | 8-case evaluation suite |
| `jobs_data.json` | Sample roles (fictional companies) |
| `.streamlit/config.toml` | Theme and upload limit |

## Run locally

Python 3.10 or newer (3.12 recommended).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
export OPENROUTER_API_KEY="..."    # PowerShell: $env:OPENROUTER_API_KEY="..."
python -m streamlit run app.py
```

The key can also be typed into the sidebar field `API Key`. Without any key the app still works using local rules, without AI explanations. The first search downloads the embedding model, so it takes longer.

## Evals

One live run through `openrouter/free` passed 8/8 cases. Results can vary because the routed model changes.

![Live eval results](image-2.png)

```bash
python evals.py             # live if OPENROUTER_API_KEY is set
python evals.py --offline   # rules only, no key or network
```

Offline mode tests the deterministic rules and filtering, not the model. Live mode routes to a different free model from call to call, so results can vary.

## Deploy to Streamlit Community Cloud

1. Push the project to a GitHub repository, including `.streamlit/config.toml`. Never commit `.streamlit/secrets.toml`.
2. Sign in at https://share.streamlit.io and choose **Create app**.
3. Select the repository and branch, and set the main file to `app.py`.
4. Under **Advanced settings**, choose Python 3.12.
5. Optional: add a secret `OPENROUTER_API_KEY = "..."`. Root-level secrets are exposed as environment variables.
6. Deploy.

If you set that secret on a public app, visitors spend your quota. The app allows 5 AI searches per session on it, but refreshing the page starts a new session, so this is not a security limit. Use a key with a zero or very low spending limit, or leave the secret unset.

`sentence-transformers` pulls in PyTorch, so the first build is slow and memory use is significant. If the app exceeds resource limits, install a CPU-only PyTorch build.

## Limits

- Free models are limited to 20 requests per minute and 50 per day (1,000 per day after buying at least 10 credits). See https://openrouter.ai/docs/api-reference/limits. One message with a resume normally uses 4 requests, more with retries or format fallback.
- Each request has a 25 s timeout with 2 retries, so a fully stalled call can take about 75 s before failing. If extraction fails, the app falls back to local rules and says so.
- Guardrails cover common English phrasing. Check the constraint panel after unusual wording.
- Skill matching is literal: it does not judge depth, and "no experience with Docker" would still count as a mention.
- With a key, resume text is sent to OpenRouter and whichever free model it routes to. A name heading, emails, phone numbers and links are removed on a best-effort basis.
- A "Weak match" label marks low similarity or no listed skills found. The cut-off is a heuristic.
- When internships are requested, other employment types are ranked after them rather than removed.
- The catalogue is sample data. Edit `jobs_data.json` and restart to use real roles.
