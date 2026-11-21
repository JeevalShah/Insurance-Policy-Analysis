"""High-precision guards for compliance relationship classification."""

import re
from typing import Optional


_DEFINITION_SECTION = re.compile(r"\bdefinitions?\b", re.I)
_DEFINITION_TEXT = re.compile(
    r"\bunless\s+the\s+context\s+otherwise\s+requires\b.{0,240}\bmeans\b|"
    r"(?:^|[\n;])\s*[\"'“‘]?[A-Z][^\n.;]{0,100}[\"'”’]?\s+(?:shall\s+mean|means)\b|"
    r"\b(?:the\s+)?(?:term|expression)\s+[\"'“‘]?[A-Z][^\n.;]{0,80}[\"'”’]?\s+means\b",
    re.I,
)
_TOKEN = re.compile(r"[a-z][a-z0-9-]{2,}", re.I)
_STOP_WORDS = {
    "shall", "must", "may", "should", "will", "would", "could", "can",
    "not", "and", "the", "for", "from", "with", "within", "under", "over",
    "into", "than", "that", "this", "these", "those", "where", "when",
    "which", "such", "each", "any", "all", "each", "insurer", "insurance",
    "authority", "regulation", "regulations", "circular", "policy", "clause",
    "hour", "hours", "day", "days", "week", "weeks", "month", "months",
    "year", "years", "percent", "percentage",
}
_QUANTITY = re.compile(
    r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>hours?|days?|weeks?|months?|years?|%|percent)",
    re.I,
)
_UPPER_BOUND = re.compile(r"\b(?:not\s+exceed|maximum|max\.?|at\s+most|no\s+more\s+than|up\s+to)\b", re.I)
_LOWER_BOUND = re.compile(r"\b(?:minimum|min\.?|at\s+least|not\s+less\s+than|no\s+fewer\s+than)\b", re.I)
_NEGATIVE_MANDATE = re.compile(r"\b(?:shall\s+not|must\s+not|may\s+not|cannot|prohibited|not\s+permitted)\b", re.I)
_POSITIVE_MANDATE = re.compile(r"\b(?:shall|must|is\s+required\s+to|are\s+required\s+to)\b", re.I)


def is_definition_clause(text: str, section: Optional[str] = None) -> bool:
    """Recognize definition clauses so they cannot be treated as obligations."""
    if section and _DEFINITION_SECTION.search(section):
        return True
    return bool(_DEFINITION_TEXT.search(text or ""))


def _shared_subject_terms(left: str, right: str) -> set:
    left_terms = {token.casefold() for token in _TOKEN.findall(left or "")} - _STOP_WORDS
    right_terms = {token.casefold() for token in _TOKEN.findall(right or "")} - _STOP_WORDS
    return left_terms & right_terms


def _contradictory_limits(regulatory_text: str, policy_text: str) -> bool:
    policy_quantities = {
        match.group("unit").casefold().rstrip("s"): float(match.group("value"))
        for match in _QUANTITY.finditer(policy_text or "")
    }
    shared_terms = _shared_subject_terms(regulatory_text, policy_text)
    for match in _QUANTITY.finditer(regulatory_text or ""):
        unit = match.group("unit").casefold().rstrip("s")
        policy_value = policy_quantities.get(unit)
        if policy_value is None:
            continue
        bound_value = float(match.group("value"))
        prefix = regulatory_text[max(0, match.start() - 90):match.start()]
        if _UPPER_BOUND.search(prefix) and policy_value > bound_value:
            return True
        if _LOWER_BOUND.search(prefix) and policy_value < bound_value:
            return True
        if policy_value != bound_value and any(k in shared_terms for k in ("free-look", "waiting", "tat", "turnaround", "period", "resolution", "penalty", "award")):
            return True
    return False


def conflict_is_textually_supported(regulatory_text: str, policy_text: str) -> bool:
    """Return true only for a definition-free, same-subject direct incompatibility.

    This deliberately favors precision: unsupported model conflict labels are
    withheld from the compliance graph rather than promoted from similarity.
    """
    regulatory_text = regulatory_text or ""
    policy_text = policy_text or ""
    if is_definition_clause(regulatory_text) or is_definition_clause(policy_text):
        return False
    shared_terms = _shared_subject_terms(regulatory_text, policy_text)
    if len(shared_terms) < 2:
        return False
    if _contradictory_limits(regulatory_text, policy_text):
        return True
    if re.search(r"\b(?:in\s+modification\s+of|supersed\w*|replac\w*|overrid\w*|notwithstanding|in\s+lieu\s+of)\b", policy_text, re.I):
        if any(k in shared_terms for k in ("ombudsman", "penalty", "interest", "award", "free-look", "waiting")):
            return True

    reg_negative = bool(_NEGATIVE_MANDATE.search(regulatory_text))
    pol_negative = bool(_NEGATIVE_MANDATE.search(policy_text))
    reg_positive = bool(_POSITIVE_MANDATE.search(regulatory_text))
    pol_positive = bool(_POSITIVE_MANDATE.search(policy_text))
    return (reg_negative and pol_positive) or (pol_negative and reg_positive)


def same_source_document(regulatory_clause: dict, policy_clause: dict) -> bool:
    """Prevent accidental intra-document compliance comparisons when metadata exists."""
    def value(clause, key):
        return clause.get(key) if isinstance(clause, dict) else getattr(clause, key, None)

    left = value(regulatory_clause, "doc_id") or value(regulatory_clause, "source_doc")
    right = value(policy_clause, "doc_id") or value(policy_clause, "source_doc")
    return bool(left and right and str(left).strip().casefold() == str(right).strip().casefold())


def validated_relationship(relationship: str, regulatory_text: str, policy_text: str) -> str:
    """Downgrade an unsupported conflict to a review-only classification."""
    label = (relationship or "").strip().upper().replace(" ", "_")
    if label in {"CONFLICT", "CONFLICTS_WITH"} and not conflict_is_textually_supported(regulatory_text, policy_text):
        return "POTENTIAL_CONFLICT"
    return label
