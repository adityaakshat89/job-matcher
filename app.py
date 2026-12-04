"""Streamlit interface for the Conversational AI Job Matcher."""

from __future__ import annotations

import html
import io
import os

import streamlit as st

from agent import (
    MODEL,
    LLMError,
    create_client,
    explain_ranked,
    extract_constraints,
    extract_constraints_offline,
    get_job_embeddings,
    hard_filter,
    load_jobs,
    semantic_rank,
    wants_internship,
)
from schemas import CandidateConstraints, JobMatch

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
WEAK_SIMILARITY = 0.35  # display heuristic, not a calibrated threshold
SHARED_KEY_LIMIT = 5  # AI-assisted searches per session on the host's key

SAMPLE_RESUME = """Final-year B.Tech student in Data Science.
Skills: Python, SQL, Pandas, Scikit-learn, PyTorch, FastAPI, Git.
Projects: built a customer churn classifier with Scikit-learn; trained an image
classifier in PyTorch; served model predictions through REST APIs using FastAPI.
Coursework: Machine Learning, Statistics, Databases, Algorithms."""

EXAMPLES = (
    "ML internships, remote only, min 50k, no web3",
    "Backend internships, minimum 40k per month",
    "Data analyst roles, hybrid, no sales",
)

STYLE = """
<style>
.block-container { max-width: 1000px; padding-top: 3rem; }
h1 { font-size: 1.6rem !important; letter-spacing: -0.02em; }
.meta, .label { font-size: 0.8rem; opacity: 0.68; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
.job-head { display: flex; justify-content: space-between; gap: 1rem; align-items: baseline; }
.job-title { font-weight: 600; }
.score { white-space: nowrap; font-size: 0.85rem; }
.tag { display: inline-block; border: 1px solid rgba(128,128,128,0.4); border-radius: 3px;
       padding: 0 0.4rem; margin: 0 0.3rem 0.3rem 0; font-size: 0.76rem; }
.tag.miss { border-style: dashed; opacity: 0.65; }
.state { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 0.6rem;
         border: 1px solid rgba(128,128,128,0.3); border-radius: 4px; padding: 0.7rem 0.9rem; margin-bottom: 0.8rem; }
.query { border-left: 3px solid #3b5b7a; padding: 0.2rem 0 0.2rem 0.8rem; margin: 1.4rem 0 0.7rem; }
.summary { margin-bottom: 0.6rem; }
.desc { font-size: 0.86rem; margin: 0.35rem 0 0.7rem; }
.why { font-size: 0.9rem; margin-bottom: 0.5rem; }
.state div { font-size: 0.86rem; overflow-wrap: anywhere; }
</style>
"""


def esc(value: object) -> str:
    # "$" is escaped too, so Streamlit markdown never treats it as LaTeX.
    return html.escape(str(value)).replace("$", "&#36;")


def init_state() -> None:
    st.session_state.setdefault("constraints", CandidateConstraints())
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("upload_version", 0)
    st.session_state.setdefault("shared_uses", 0)


def reset_session() -> None:
    version = st.session_state.get("upload_version", 0)
    st.session_state.pop(f"paste_{version}", None)
    st.session_state["constraints"] = CandidateConstraints()
    st.session_state["history"] = []
    st.session_state["upload_version"] = version + 1


@st.cache_data(show_spinner=False)
def parse_resume(name: str, data: bytes) -> str:
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    return data.decode("utf-8", errors="replace").strip()


def constraint_fields(constraints: CandidateConstraints) -> list[tuple[str, str]]:
    salary = constraints.min_monthly_inr
    return [
        ("Target roles", ", ".join(constraints.target_roles) or "Not set"),
        ("Work mode", constraints.work_mode or "Not set"),
        ("Minimum per month", f"INR {salary:,}" if salary else "Not set"),
        ("Dealbreakers", ", ".join(constraints.dealbreakers) or "None"),
    ]


def render_sidebar() -> tuple[str, str]:
    with st.sidebar:
        st.subheader("Configuration")
        entered = st.text_input("API Key", type="password", placeholder="sk-or-v1-...", help="OpenRouter API key")
        shared = os.getenv("OPENROUTER_API_KEY", "").strip()
        api_key = entered.strip() or shared
        if entered.strip():
            st.caption(f"Using your key. Model: {MODEL}")
        elif shared:
            st.caption(f"Demo key active. Model: {MODEL}")
        else:
            st.caption("No key: searches use local rules, without AI explanations.")

        st.divider()
        st.subheader("Resume")
        version = st.session_state["upload_version"]
        source = st.radio("Source", ["Upload", "Paste", "Sample"], label_visibility="collapsed")
        resume = ""
        if source == "Upload":
            upload = st.file_uploader("PDF or TXT", type=["pdf", "txt"], key=f"upload_{version}")
            if upload is not None:
                data = upload.getvalue()
                if len(data) > MAX_UPLOAD_BYTES:
                    st.error("File is larger than 5 MB.")
                else:
                    try:
                        resume = parse_resume(upload.name, data)
                    except Exception:  # pypdf raises many unrelated types
                        st.error("Could not read this file. Try pasting the text instead.")
                    else:
                        if not resume:
                            st.warning("No text found. Scanned PDFs are not supported.")
        elif source == "Paste":
            resume = st.text_area("Resume text", height=180, key=f"paste_{version}").strip()
        else:
            resume = SAMPLE_RESUME
            st.caption("A fictional student resume for trying the app.")
        if resume:
            st.caption(f"{len(resume.split()):,} words loaded")
        st.caption("With a key, resume text is sent to OpenRouter. Emails, phone numbers and links are removed first.")

        st.divider()
        st.subheader("Active constraints")
        for label, value in constraint_fields(st.session_state["constraints"]):
            st.markdown(
                f'<div class="label">{esc(label)}</div><div>{esc(value)}</div>', unsafe_allow_html=True
            )

        st.divider()
        st.button("Reset session", on_click=reset_session)
    return api_key, resume


def render_state(constraints: CandidateConstraints) -> None:
    cells = "".join(
        f'<div><span class="label">{esc(label)}</span><br>{esc(value)}</div>'
        for label, value in constraint_fields(constraints)
    )
    st.markdown(f'<div class="state">{cells}</div>', unsafe_allow_html=True)


def tags(skills: list[str], css: str = "") -> str:
    if not skills:
        return '<span class="meta">None</span>'
    return "".join(f'<span class="tag {css}">{esc(skill)}</span>' for skill in skills)


def render_match(match: JobMatch, rank: int, has_score: bool, has_resume: bool) -> None:
    job, explanation = match.job, match.explanation
    score = f"similarity {max(match.score, 0):.2f}" if has_score else "unranked"
    total = len(explanation.matched_skills) + len(explanation.missing_skills)
    if has_resume and total:
        score = f"{len(explanation.matched_skills)}/{total} skills · {score}"
    weak = (has_score and match.score < WEAK_SIMILARITY) or (has_resume and total and not explanation.matched_skills)
    meta = " · ".join(
        [
            job["company"],
            job["location"],
            job["work_mode"].capitalize(),
            f"INR {job['monthly_inr']:,}/month",
            job["employment_type"],
        ]
    )
    with st.container(border=True):
        st.markdown(
            f'<div class="job-head"><span class="job-title">{rank}. {esc(job["title"])}</span>'
            f'<span class="score mono">{esc(score)}</span></div>'
            f'<div class="meta">{"<span class=tag>Weak match</span>" if weak else ""}{esc(meta)}</div>'
            f'<div class="desc">{esc(job["description"])}</div>',
            unsafe_allow_html=True,
        )
        if has_resume:
            left, right = st.columns(2)
            left.markdown(
                f'<div class="label">Matched skills</div>{tags(explanation.matched_skills)}', unsafe_allow_html=True
            )
            right.markdown(
                f'<div class="label">Not found in resume</div>{tags(explanation.missing_skills, "miss")}',
                unsafe_allow_html=True,
            )
            st.markdown(f'<div class="why">{esc(explanation.fit_rationale)}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="label">Required skills</div>{tags(job["skills"])}', unsafe_allow_html=True)
        if match.error:
            st.caption(f"AI explanation unavailable: {match.error}")


def render_query(prompt: str) -> None:
    st.markdown(f'<div class="query"><div class="label">Your request</div>{esc(prompt)}</div>', unsafe_allow_html=True)


def render_turn(turn: dict) -> None:
    render_query(turn["prompt"])
    for warning in turn["warnings"]:
        st.warning(warning)
    st.markdown(f'<div class="summary">{esc(turn["summary"])}</div>', unsafe_allow_html=True)
    render_state(turn["constraints"])
    if turn["matches"] and turn["has_score"]:
        st.caption("Similarity compares text meaning (higher is closer). It is not a hiring probability.")
    for rank, match in enumerate(turn["matches"], 1):
        render_match(match, rank, turn["has_score"], turn["has_resume"])


def no_result_hint(constraints: CandidateConstraints) -> str:
    """Say which single relaxation would bring results back."""
    jobs = load_jobs()
    relaxations = [
        ("work mode", {"work_mode": None}),
        ("the stipend floor", {"min_monthly_inr": None}),
        ("dealbreakers", {"dealbreakers": []}),
    ]
    options = []
    for label, update in relaxations:
        count = len(hard_filter(constraints.model_copy(update=update), jobs))
        if count:
            options.append(f"relaxing {label} gives {count}")
    detail = "; ".join(options) if options else "try relaxing more than one filter"
    return f"No roles satisfy every constraint ({detail})."


def process_message(prompt: str, api_key: str, resume: str) -> dict | None:
    prior = st.session_state["constraints"]
    warnings: list[str] = []
    with st.status("Processing request", expanded=True) as status:
        try:
            shared = os.getenv("OPENROUTER_API_KEY", "").strip()
            using_shared = bool(api_key) and api_key == shared
            if using_shared and st.session_state["shared_uses"] >= SHARED_KEY_LIMIT:
                warnings.append("Demo limit reached for this session. Enter your own key for AI explanations.")
                api_key = ""
            client = create_client(api_key) if api_key else None
            st.write("Extracting constraints")
            if client is None:
                constraints = extract_constraints_offline(prompt, prior)
            else:
                if using_shared:
                    st.session_state["shared_uses"] += 1
                try:
                    constraints = extract_constraints(client, prompt, prior)
                except LLMError as exc:
                    warnings.append(f"{exc} This search used local rules instead.")
                    constraints = extract_constraints_offline(prompt, prior)
                    client = None  # avoid stacking further timeouts on a failing upstream

            st.write("Applying hard filters")
            jobs = load_jobs()
            eligible = hard_filter(constraints, jobs)

            matches: list[JobMatch] = []
            has_score = bool(resume or constraints.target_roles)
            if eligible:
                if has_score:
                    st.write("Loading embedding model and job vectors (slow on first run)")
                    get_job_embeddings()
                st.write(f"Ranking {len(eligible)} eligible roles")
                ranked = semantic_rank(resume, constraints.target_roles, eligible, top_k=3)
                st.write("Writing fit explanations")
                matches = explain_ranked(client, resume, ranked)
                summary = f"{len(eligible)} of {len(jobs)} roles pass the filters. Showing the top {len(matches)}."
                if wants_internship(constraints.target_roles):
                    summary += " Internships are ranked first."
            else:
                summary = no_result_hint(constraints)
        except LLMError as exc:
            status.update(label="Request failed", state="error")
            st.error(str(exc))
            return None
        except (ImportError, OSError) as exc:
            status.update(label="Request failed", state="error")
            st.error(f"Could not load the embedding model or data: {exc}")
            return None
        status.update(label="Done", state="complete", expanded=False)

    if not resume:
        warnings.append("Add a resume, or choose Sample in the sidebar, to see skill matching.")
    st.session_state["constraints"] = constraints
    return {
        "prompt": prompt,
        "warnings": warnings,
        "summary": summary,
        "constraints": constraints,
        "matches": matches,
        "has_score": has_score,
        "has_resume": bool(resume),
    }


def main() -> None:
    st.set_page_config(page_title="Job Matcher", layout="centered")
    st.markdown(STYLE, unsafe_allow_html=True)
    init_state()
    api_key, resume = render_sidebar()

    st.title("Conversational AI Job Matcher")
    st.caption(
        "Describe the role you want, then refine it. Hard filters first, semantic ranking second. "
        f"Demo catalogue of {len(load_jobs())} fictional roles."
    )

    example = None
    if not st.session_state["history"]:
        st.markdown('<div class="label">Try an example</div>', unsafe_allow_html=True)
        for column, text in zip(st.columns(len(EXAMPLES)), EXAMPLES):
            if column.button(text):
                example = text

    for turn in st.session_state["history"]:
        render_turn(turn)

    prompt = (st.chat_input("Describe or refine your search") or example or "").strip()
    if prompt:
        render_query(prompt)
        turn = process_message(prompt, api_key, resume)
        if turn:
            st.session_state["history"].append(turn)
            st.rerun()  # redraw so the sidebar reflects the new state


if __name__ == "__main__":
    main()
