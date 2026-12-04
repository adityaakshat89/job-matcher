"""Pydantic models for structured LLM output and ranked results."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

WorkMode = Literal["remote", "hybrid", "onsite", "any"]

_MODE_ALIASES = {
    "remote": "remote",
    "wfh": "remote",
    "work from home": "remote",
    "hybrid": "hybrid",
    "onsite": "onsite",
    "on site": "onsite",
    "in office": "onsite",
    "office": "onsite",
    "any": "any",
}

_DEALBREAKER_ALIASES = {
    "crypto": "web3",
    "cryptocurrency": "web3",
    "cryptocurrencies": "web3",
    "blockchain": "web3",
    "web 3": "web3",
    "web3.0": "web3",
    "defi": "web3",
    "nft": "web3",
    "nfts": "web3",
    "on site": "onsite",
    "in office": "onsite",
    "wfh": "remote",
    "work from home": "remote",
}

_FILLER_SUFFIX = re.compile(
    r"\s+(?:roles?|jobs?|compan(?:y|ies)|industry|domain|sector|projects?|stuff|related|positions?)$"
)


def normalize_dealbreaker(term: str) -> str:
    """Lowercase a dealbreaker and map synonyms onto one canonical value."""
    text = " ".join(str(term).lower().replace("-", " ").replace("_", " ").split())
    text = text.strip(" .,;:!?\"'")
    text = re.sub(r"^(?:no|not|avoid|exclude|without)\s+", "", text)
    previous = None
    while previous != text:
        previous = text
        text = _FILLER_SUFFIX.sub("", text).strip()
    return _DEALBREAKER_ALIASES.get(text, text)


def dedupe(items: list[str]) -> list[str]:
    """Remove blanks and case-insensitive duplicates while keeping order."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = " ".join(str(item).split())
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            result.append(cleaned)
    return result


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [part for part in value.split(",") if part.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(part) for part in value if part is not None]
    return []


class CandidateConstraints(BaseModel):
    """Search state carried across conversation turns."""

    model_config = ConfigDict(extra="ignore")

    target_roles: list[str] = Field(default_factory=list)
    work_mode: WorkMode | None = None
    min_monthly_inr: int | None = None
    dealbreakers: list[str] = Field(default_factory=list)
    reasoning: str = ""

    @field_validator("target_roles", mode="before")
    @classmethod
    def _clean_roles(cls, value: Any) -> list[str]:
        return dedupe(_as_list(value))

    @field_validator("dealbreakers", mode="before")
    @classmethod
    def _clean_dealbreakers(cls, value: Any) -> list[str]:
        return dedupe([normalize_dealbreaker(item) for item in _as_list(value)])

    @field_validator("work_mode", mode="before")
    @classmethod
    def _clean_mode(cls, value: Any) -> str | None:
        if value is None:
            return None
        key = " ".join(str(value).lower().replace("-", " ").split())
        return _MODE_ALIASES.get(key)

    @field_validator("min_monthly_inr", mode="before")
    @classmethod
    def _clean_salary(cls, value: Any) -> int | None:
        if value is None or isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            amount = float(value)
        else:
            match = re.search(r"(\d+(?:\.\d+)?)\s*(k|lakhs?|lacs?)?", str(value).lower().replace(",", ""))
            if not match:
                return None
            unit = match.group(2) or ""
            multiplier = 1_000 if unit == "k" else 100_000 if unit else 1
            amount = float(match.group(1)) * multiplier
        if not 0 < amount < 100_000_000:
            return None
        return int(round(amount))

    @field_validator("reasoning", mode="before")
    @classmethod
    def _clean_reasoning(cls, value: Any) -> str:
        return "" if value is None else str(value)


class JobMatchExplanation(BaseModel):
    """Resume-grounded explanation for one ranked role."""

    model_config = ConfigDict(extra="ignore")

    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    fit_rationale: str = Field(min_length=1)

    @field_validator("matched_skills", "missing_skills", mode="before")
    @classmethod
    def _clean_skills(cls, value: Any) -> list[str]:
        return dedupe(_as_list(value))


class JobMatch(BaseModel):
    """A ranked job together with its score and explanation."""

    job: dict[str, Any]
    score: float
    explanation: JobMatchExplanation
    llm_generated: bool = True
    error: str | None = None
