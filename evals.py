"""Eight-case evaluation suite for constraint extraction and hard filtering.

    python evals.py             live if OPENROUTER_API_KEY is set, otherwise offline
    python evals.py --offline   deterministic rules only (no network, no key)
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Any

from agent import create_client, extract_constraints, extract_constraints_offline, hard_filter, load_jobs
from schemas import CandidateConstraints


@dataclass
class Case:
    name: str
    turns: list[str]
    work_mode: str | None
    min_monthly_inr: int | None
    dealbreakers: set[str]
    role_keywords: tuple[str, ...]


CASES = [
    Case("single: role only", ["Looking for ML internships"], None, None, set(), ("machine learning", "ml")),
    Case(
        "single: mode and stipend",
        ["Remote backend internships, minimum 40k per month"],
        "remote", 40_000, set(), ("backend",),
    ),
    Case(
        "single: synonym dealbreakers",
        ["Data science roles, no crypto or blockchain"],
        None, None, {"web3"}, ("data",),
    ),
    Case(
        "multi: refinement keeps roles",
        ["Looking for ML internships", "Make it remote only, min 50k, no web3"],
        "remote", 50_000, {"web3"}, ("machine learning", "ml"),
    ),
    Case(
        "multi: lowering the stipend floor",
        ["ML internships, min 60k, no web3", "Actually 30k per month is fine"],
        None, 30_000, {"web3"}, ("machine learning", "ml"),
    ),
    Case(
        "multi: switching work mode",
        ["Remote full stack internships, min 25k", "Switch to onsite instead"],
        "onsite", 25_000, set(), ("full stack", "full-stack"),
    ),
    Case(
        "multi: any mode keeps dealbreakers",
        ["Hybrid data analyst roles, no sales", "Any mode is fine"],
        "any", None, {"sales"}, ("data",),
    ),
    Case(
        "multi: raise floor, then lift dealbreaker",
        ["AI internships, no web3", "Raise the minimum to 55k", "Web3 is fine now"],
        None, 55_000, set(), ("ai",),
    ),
]


def check(case: Case, state: CandidateConstraints, jobs: list[dict[str, Any]]) -> list[str]:
    problems = []
    for field in ("work_mode", "min_monthly_inr"):
        actual, expected = getattr(state, field), getattr(case, field)
        if actual != expected:
            problems.append(f"{field}: expected {expected!r}, got {actual!r}")
    if set(state.dealbreakers) != case.dealbreakers:
        problems.append(f"dealbreakers: expected {sorted(case.dealbreakers)}, got {state.dealbreakers}")
    roles = " ".join(state.target_roles).lower()
    if not any(keyword in roles for keyword in case.role_keywords):
        problems.append(f"target_roles: got {state.target_roles}")

    results = hard_filter(state, jobs)
    if not results:
        problems.append("hard_filter returned no jobs")
    for job in results:
        if case.work_mode not in (None, "any") and job["work_mode"] != case.work_mode:
            problems.append(f"{job['id']} violates work mode")
        if case.min_monthly_inr and job["monthly_inr"] < case.min_monthly_inr:
            problems.append(f"{job['id']} is below the stipend floor")
        if "web3" in case.dealbreakers and job["domain"] == "Web3":
            problems.append(f"{job['id']} is a web3 role")
        if "sales" in case.dealbreakers and job["domain"] == "Sales":
            problems.append(f"{job['id']} is a sales role")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="test deterministic rules without the LLM")
    args = parser.parse_args()

    live = not args.offline and bool(os.getenv("OPENROUTER_API_KEY"))
    client = create_client() if live else None
    print(f"Mode: {'live (openrouter/free)' if live else 'offline (deterministic rules only)'}\n")

    jobs = load_jobs()
    passed = 0
    for number, case in enumerate(CASES, 1):
        state = CandidateConstraints()
        try:
            for turn in case.turns:
                state = extract_constraints(client, turn, state) if live else extract_constraints_offline(turn, state)
            problems = check(case, state, jobs)
        except Exception as exc:  # report and continue with the remaining cases
            problems = [f"{type(exc).__name__}: {exc}"]
        passed += not problems
        print(f"[{'PASS' if not problems else 'FAIL'}] {number}. {case.name}")
        for problem in problems:
            print(f"       {problem}")

    print(f"\n{passed}/{len(CASES)} passed")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
