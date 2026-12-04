"""Deterministic post-processing applied after LLM constraint extraction.

The LLM proposes a new state; these rules decide what is actually allowed to
change, based on the literal text of the latest user message.
"""

from __future__ import annotations

import re

from schemas import CandidateConstraints, dedupe, normalize_dealbreaker

MODES = ("remote", "hybrid", "onsite")

_MODE_PATTERN = re.compile(r"\b(remote|wfh|work from home|hybrid|on[- ]?site|in[- ]office)\b")

_TERM_SYNONYMS: dict[str, tuple[str, ...]] = {
    "web3": ("web3", "web 3", "crypto", "cryptocurrency", "blockchain", "defi", "nft", "nfts"),
    "sales": ("sales",),
    "marketing": ("marketing",),
    "fintech": ("fintech",),
    "healthtech": ("healthtech", "health tech"),
    "edtech": ("edtech",),
    "gaming": ("gaming",),
    "gambling": ("gambling", "betting"),
    "adtech": ("adtech",),
    "support": ("support",),
    "unpaid": ("unpaid",),
    "night shift": ("night shift", "night shifts"),
    "onsite": ("onsite", "on-site", "on site", "in office", "in-office"),
    "hybrid": ("hybrid",),
    "remote": ("remote", "wfh", "work from home"),
}

_NEGATION_CUE = re.compile(
    r"\b(no|not|avoid|exclude|excluding|without|nothing|never|skip|hate|dislike|don'?t|do not)\b"
)


def _normalize_message(message: str) -> str:
    return " ".join(message.lower().replace("’", "'").split())


def _synonyms(term: str) -> tuple[str, ...]:
    return _TERM_SYNONYMS.get(term, (term,))


def _alternation(term: str) -> str:
    words = sorted(_synonyms(term), key=len, reverse=True)
    return "(?:" + "|".join(re.escape(word) for word in words) + ")"


def _mentions(term: str, text: str) -> bool:
    return re.search(rf"\b{_alternation(term)}\b", text) is not None


# --- Salary -----------------------------------------------------------------

_AMOUNT = re.compile(
    r"(?<![\w.])(?P<currency>₹\s*|rs\.?\s*|inr\s*)?"
    r"(?P<number>\d{1,3}(?:,\d{2,3})+|\d+(?:\.\d+)?)"
    r"\s*(?P<unit>k\b|thousand\b|lakhs?\b|lacs?\b|lpa\b)?"
)
_SALARY_CONTEXT = re.compile(
    r"₹|\b(?:min|minimum|at ?least|above|over|floor|stipend|salary|pay|paying|month|monthly|pm|inr|rs|"
    r"fine|ok|okay|works|lower|raise|drop|increase|reduce|bump|budget|expect\w*|more than|lpa)\b|\d\s*\+"
)
_NOT_MONEY = re.compile(r"^\s*(?:\+\s*)?(?:users?|lines?|stars?|downloads?|requests?|records?|rows?|followers?|employees?)\b")
_CLEAR_SALARY = re.compile(
    r"\b(?:any (?:salary|stipend|pay)|no (?:minimum|min|salary|stipend|pay)(?: (?:salary|stipend|floor|requirement|filter|limit))?|"
    r"(?:remove|clear|drop|lift|forget|ignore) (?:the |my )?(?:minimum|min|salary|stipend|pay)(?: (?:salary|stipend|floor|requirement|filter|limit))?(?! to)|"
    r"(?:salary|stipend|pay) (?:doesn'?t|does not) matter)\b(?!\s*(?:of |is )?(?:₹\s*)?\d)"
)


def parse_salary(message: str) -> int | None:
    """Return the monthly INR floor stated in the message, if there is one."""
    text = _normalize_message(message)
    found: list[tuple[int, int, int, str]] = []  # (value, start, end, unit)
    for match in _AMOUNT.finditer(text):
        unit = match.group("unit") or ""
        number = float(match.group("number").replace(",", ""))
        after = text[match.end() : match.end() + 24]
        if _NOT_MONEY.match(after):
            continue
        if unit in ("k", "thousand"):
            value = number * 1_000
        elif unit == "lpa":
            value = number * 100_000 / 12
        elif unit:
            value = number * 100_000
            if re.match(r"\s*(?:per annum|a year|per year|annual|p\.?a\b)", after):
                value /= 12
        else:
            value = number
        window = text[max(0, match.start() - 32) : match.end() + 24]
        short_reply = len(text.split()) <= 4
        has_context = bool(match.group("currency")) or bool(_SALARY_CONTEXT.search(window))
        if unit == "lpa":
            has_context = True
        if not unit and (value < 1_000 or 1990 <= value <= 2100 and not match.group("currency")):
            continue
        if not (has_context or (unit and short_reply)):
            continue
        found.append((int(round(value)), match.start(), match.end(), unit))

    if not found:
        return None

    # Ranges such as "30-40k" or "between 30k and 40k" set the lower bound.
    range_match = re.search(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(k)?\s*(?:-|–|to)\s*(\d+(?:\.\d+)?)\s*k\b", text)
    if range_match and not re.search(r"\b(?:from|lower|raise|drop|increase|reduce|bump|change)\b", text):
        low, high = float(range_match.group(1)), float(range_match.group(3))
        if low < high and low < 1_000:
            return int(round(low * 1_000))
    between = re.search(r"\bbetween\b", text)
    if between and len(found) >= 2:
        return min(value for value, *_ in found)

    # Skip amounts the user is moving away from ("from 60k", "instead of 60k").
    kept = [
        item
        for item in found
        if not re.search(r"\b(?:from|instead of|rather than|not)\s*(?:₹\s*)?$", text[: item[1]])
    ]
    return (kept or found)[-1][0]


# --- Work mode --------------------------------------------------------------

_ANY_MODE = re.compile(
    r"\b(?:any (?:work[- ]?)?mode|any work(?:ing)? (?:style|arrangement|setup)|(?:work[- ]?)?mode (?:doesn'?t|does not) matter|"
    r"(?:remove|clear|drop|lift) (?:the |my )?(?:work[- ]?)?mode(?: filter| restriction| preference)?|"
    r"no (?:work[- ]?)?mode preference|open to any (?:work )?(?:mode|arrangement))\b"
)


def _canonical_mode(raw: str) -> str:
    if raw.startswith(("remote", "wfh", "work from")):
        return "remote"
    if raw.startswith("hybrid"):
        return "hybrid"
    return "onsite"


def parse_work_mode(message: str) -> tuple[str | None, list[str], list[str]]:
    """Return (new mode or None, modes requested positively, modes rejected)."""
    text = _normalize_message(message)
    if _ANY_MODE.search(text):
        return "any", list(MODES), []

    wanted: list[str] = []
    rejected: list[str] = []
    widen = False
    for match in _MODE_PATTERN.finditer(text):
        mode = _canonical_mode(match.group(1))
        before = text[: match.start()]
        after = text[match.end() :]
        if re.search(r"\b(?:instead of|rather than|from)\s+(?:an? )?(?:fully )?$", before):
            continue
        if re.search(r"\b(?:no|not|avoid|exclude|excluding|without|nothing|never|don'?t want)\s+(?:an? |any |more |fully )?$", before) or re.match(
            r"\s+(?:is|are)\s+(?:not (?:ok|okay|fine|an option)|out)\b", after
        ):
            rejected.append(mode)
            continue
        if re.match(r"(?:\s+\w+)?\s+(?:is |are )?(?:also (?:fine|ok|okay)|(?:fine|ok|okay) (?:too|as well))\b", after):
            widen = True
        wanted.append(mode)

    wanted = dedupe(wanted)
    rejected = [mode for mode in dedupe(rejected) if mode not in wanted]
    if widen or len(wanted) > 1:
        return "any", wanted, rejected
    if wanted:
        return wanted[0], wanted, rejected
    return None, wanted, rejected


# --- Dealbreakers -----------------------------------------------------------

_CLEAR_ALL_DEALBREAKERS = re.compile(
    r"\b(?:(?:clear|remove|lift|drop|reset|forget|delete) (?:all |the |my )*(?:dealbreakers|deal[- ]breakers|exclusions)|no dealbreakers)\b"
)


def find_lifted(message: str, candidates: list[str]) -> set[str]:
    """Return the dealbreakers that the message explicitly lifts."""
    text = _normalize_message(message)
    if _CLEAR_ALL_DEALBREAKERS.search(text):
        return set(candidates)
    lifted: set[str] = set()
    for term in candidates:
        alt = _alternation(term)
        patterns = (
            rf"(?<!not )(?<!n't )\b(?:allow|include|permit|unblock|open to|okay with|ok with|fine with)\s+(?:the |some )?{alt}\b",
            rf"(?<!\bno )(?<!\bnot )\b{alt}(?:\s+(?:roles?|jobs?|compan(?:y|ies)))?(?:\s+(?:is|are)|'s)\s+"
            rf"(?:now |also |actually )?(?:fine|ok|okay|allowed|acceptable)\b",
            rf"\b(?:remove|lift|drop|clear|delete|forget)\s+(?:the |my )?(?:no[- ])?{alt}\s+"
            rf"(?:dealbreaker|deal[- ]breaker|restriction|filter|exclusion|block|rule|from)",
        )
        if any(re.search(pattern, text) for pattern in patterns):
            lifted.add(term)
    return lifted


def find_new_dealbreakers(message: str) -> list[str]:
    """Detect well-known exclusions such as 'no web3, sales or gaming'."""
    text = _normalize_message(message)
    found: list[str] = []
    cue = re.compile(r"\b(?:no|avoid|exclude|excluding|without|nothing|skip|not interested in|don'?t want)\s+")
    for match in cue.finditer(text):
        segment = re.split(r"[.;!?]|\bbut\b", text[match.end() :])[0]
        for item in re.split(r",|/|&|\band\b|\bor\b|\bnor\b", segment):
            item = re.sub(r"^\s*(?:(?:no|any|more)\s+)+", "", item).strip()
            if not item:
                continue
            term = next(
                (name for name in _TERM_SYNONYMS if re.match(rf"{_alternation(name)}\b", item)),
                None,
            )
            if term is None:
                break
            found.append(term)
    return dedupe(found)


# --- Target roles -----------------------------------------------------------

_ROLE_KEYWORDS: tuple[tuple[str, str], ...] = (
    (r"\b(?:ml|machine learning)\b", "Machine Learning"),
    (r"\bdeep learning\b", "Deep Learning"),
    (r"\b(?:ai|artificial intelligence|gen ?ai|llm)\b", "AI"),
    (r"\bnlp\b", "NLP"),
    (r"\bcomputer vision\b", "Computer Vision"),
    (r"\bdata scien(?:ce|tist)\b", "Data Science"),
    (r"\bdata analy(?:st|tics|sis)\b", "Data Analyst"),
    (r"\bdata engineer(?:ing)?\b", "Data Engineering"),
    (r"\bback[- ]?end\b", "Backend"),
    (r"\bfront[- ]?end\b", "Frontend"),
    (r"\bfull[- ]?stack\b", "Full Stack"),
    (r"\bdevops\b", "DevOps"),
    (r"\b(?:sde|swe|software (?:engineer(?:ing)?|developer|development))\b", "Software Engineering"),
)
_CLEAR_ROLES = re.compile(
    r"\b(?:any role|all roles|(?:clear|remove|forget|reset|drop) (?:all |the |my )*(?:target )?roles?(?: filter)?)\b"
)
_ADDITIVE = re.compile(r"\b(?:also|add|as well|too|plus|along with|in addition)\b")
_GENERIC_ROLE_WORDS = {
    "intern", "interns", "internship", "internships", "engineer", "engineering", "developer", "development",
    "role", "roles", "job", "jobs", "position", "entry", "level", "junior", "associate", "trainee", "fresher",
    "remote", "hybrid", "onsite",
}


def _tokens(text: str) -> set[str]:
    text = text.lower()
    for pattern, label in _ROLE_KEYWORDS:
        text = re.sub(pattern, lambda _m, value=label: f" {value.lower()} ", text)
    return set(re.findall(r"[a-z0-9+#]+", text))


def parse_roles(message: str) -> list[str]:
    """Keyword fallback for the most common role families."""
    text = _normalize_message(message)
    suffix = "Intern" if re.search(r"\bintern(?:s|ship|ships)?\b", text) else "Role"
    roles = []
    for pattern, label in _ROLE_KEYWORDS:
        for match in re.finditer(pattern, text):
            if not re.search(r"\b(?:no|not|avoid|exclude|without|instead of|from)\s+$", text[: match.start()]):
                roles.append(f"{label} {suffix}")
                break
    return roles


def _is_grounded(role: str, message_tokens: set[str]) -> bool:
    significant = _tokens(role) - _GENERIC_ROLE_WORDS
    return bool(significant & message_tokens)


def _resolve_roles(proposed: list[str], prior: list[str], message: str) -> list[str]:
    text = _normalize_message(message)
    if _CLEAR_ROLES.search(text):
        return []
    message_tokens = _tokens(text)
    grounded = [role for role in proposed if _is_grounded(role, message_tokens)]
    keyword_roles = parse_roles(message)
    if not prior:
        return dedupe(proposed or keyword_roles)

    prior_keys = {role.lower() for role in prior}
    new_roles = [role for role in grounded if role.lower() not in prior_keys]
    if not new_roles:
        prior_tokens = set().union(*(_tokens(role) for role in prior))
        new_roles = [role for role in keyword_roles if not (_tokens(role) - _GENERIC_ROLE_WORDS) <= prior_tokens]
    if not new_roles:
        return prior
    if _ADDITIVE.search(text):
        return dedupe(prior + new_roles)
    kept_prior = [role for role in grounded if role.lower() in prior_keys]
    return dedupe(kept_prior + new_roles)


# --- Entry point ------------------------------------------------------------


def apply_guardrails(
    extracted: CandidateConstraints,
    prior: CandidateConstraints | None,
    message: str,
) -> CandidateConstraints:
    """Merge the LLM proposal with prior state using explicit message evidence."""
    prior = prior or CandidateConstraints()
    text = _normalize_message(message)

    # Salary: a literal amount always wins; otherwise the old floor survives.
    stated = parse_salary(message)
    if stated is not None:
        salary = stated
    elif _CLEAR_SALARY.search(text):
        salary = None
    elif re.search(r"\b(?:thousand|lakhs?|salary|stipend|pay)\b", text) and extracted.min_monthly_inr:
        salary = extracted.min_monthly_inr  # e.g. amounts written out in words
    else:
        salary = prior.min_monthly_inr

    # Work mode.
    mode, wanted, rejected = parse_work_mode(message)
    if mode is None:
        mode = prior.work_mode
        if mode in rejected:
            mode = "any"

    # Dealbreakers: prior ones persist unless the user lifts them.
    known = dedupe(prior.dealbreakers + extracted.dealbreakers + list(_TERM_SYNONYMS))
    lifted = find_lifted(message, known) | set(wanted)
    has_negation = bool(_NEGATION_CUE.search(text))
    proposed = [
        term
        for term in extracted.dealbreakers
        if term in prior.dealbreakers or has_negation or _mentions(term, text)
    ]
    detected = [normalize_dealbreaker(term) for term in find_new_dealbreakers(message)]
    both_modes = wanted if len(wanted) == 2 else []
    excluded_by_choice = [m for m in MODES if both_modes and m not in both_modes]
    dealbreakers = [
        term
        for term in dedupe(prior.dealbreakers + proposed + detected + rejected + excluded_by_choice)
        if term not in lifted
    ]

    return CandidateConstraints(
        target_roles=_resolve_roles(extracted.target_roles, prior.target_roles, message),
        work_mode=mode,
        min_monthly_inr=salary,
        dealbreakers=dealbreakers,
        reasoning=extracted.reasoning,
    )
