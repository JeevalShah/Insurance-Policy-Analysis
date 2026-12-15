"""High-precision guards for compliance relationship classification."""

import re
from typing import Optional, Any


_DEFINITION_SECTION = re.compile(
    r"\b(?:definitions?|preamble|short\s+title|preliminary|interpretation|commencement)\b",
    re.I
)
_DEFINITION_TEXT = re.compile(
    r"\bunless\s+the\s+context\s+otherwise\s+requires\b.{0,240}\b(?:means|shall\s+mean)\b|"
    r"(?:^|[\n;])\s*[\"'“‘]?[A-Z][^\n.;]{0,100}[\"'”’]?\s+(?:shall\s+mean|means|has\s+the\s+meaning|is\s+defined\s+as)\b|"
    r"\b(?:the\s+)?(?:term|expression)\s+[\"'“‘]?[A-Z][^\n.;]{0,80}[\"'”’]?\s+(?:means|shall\s+mean)\b|"
    r"^\s*===.*===\s*$|"
    r"^\s*(?:preamble|short\s+title\b)",
    re.I,
)
_TOKEN = re.compile(r"[a-z][a-z0-9-]{2,}", re.I)
_STOP_WORDS = {
    "shall", "must", "may", "should", "will", "would", "could", "can",
    "not", "and", "the", "for", "from", "with", "within", "under", "over",
    "into", "than", "that", "this", "these", "those", "where", "when",
    "which", "such", "each", "any", "all", "insurer", "insurers", "insurance",
    "authority", "regulation", "regulations", "circular", "circulars",
    "policy", "policies", "clause", "clauses", "document", "documents",
    "schedule", "guidelines", "requirement", "requirements", "provision", "provisions",
    "rule", "rules", "date", "existing", "new", "other", "their", "have", "has",
    "been", "being", "per", "regarding", "respect", "order", "orders", "submit", "across",
    "portal", "portals", "online", "electronic", "system", "systems", "platform", "platforms",
    "template", "templates", "annexure", "annexures", "step", "steps", "procedure", "procedures",
}
_QUANTITY = re.compile(
    r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>hours?|days?|weeks?|months?|years?|%|percent)",
    re.I,
)
_UPPER_BOUND = re.compile(
    r"\b(?:not\s+exceed|maximum|max\.?|at\s+most|no\s+more\s+than|up\s+to|"
    r"within|no\s+later\s+than|not\s+later\s+than|at\s+the\s+latest)\b",
    re.I,
)
_LOWER_BOUND = re.compile(
    r"\b(?:minimum|min\.?|at\s+least|not\s+less\s+than|no\s+fewer\s+than)\b",
    re.I,
)
_NEGATIVE_MANDATE = re.compile(
    r"\b(?:shall\s+not\s+(?!exceed|be\s+less)|must\s+not\s+(?!exceed|be\s+less)|may\s+not|cannot|prohibited|not\s+permitted|strictly\s+excluded|excluded\s+from\s+coverage)\b",
    re.I
)
_POSITIVE_MANDATE = re.compile(
    r"\b(?:shall\s+provide|shall\s+cover|mandatory\s+coverage|shall\s+include|mandatory)\b",
    re.I
)


def is_definition_clause(text: str, section: Optional[str] = None) -> bool:
    """Recognize definition and header clauses so they do not create false conflicts."""
    text_clean = (text or "").strip()
    if not text_clean:
        return True
    if text_clean.startswith("===") or text_clean.lower().startswith("preamble"):
        return True
    if section and _DEFINITION_SECTION.search(section):
        return True
    return bool(_DEFINITION_TEXT.search(text_clean))


def _stem(w: str) -> str:
    w = w.casefold()
    if w.endswith("ing") and len(w) > 5: return w[:-3]
    if w.endswith("ed") and len(w) > 4: return w[:-2]
    if w.endswith("es") and len(w) > 4: return w[:-2]
    if w.endswith("s") and len(w) > 3 and not w.endswith("ss"): return w[:-1]
    return w


def _shared_subject_terms(left: str, right: str) -> set:
    stop_stemmed = {_stem(s) for s in _STOP_WORDS}
    left_terms = {_stem(token) for token in _TOKEN.findall(left or "")} - stop_stemmed
    right_terms = {_stem(token) for token in _TOKEN.findall(right or "")} - stop_stemmed
    return left_terms & right_terms


def _contradictory_limits(regulatory_text: str, policy_text: str) -> bool:
    regulatory_text = regulatory_text or ""
    policy_text = policy_text or ""
    if len(_shared_subject_terms(regulatory_text, policy_text)) < 2:
        return False

    def bound_type(text: str, match) -> Optional[str]:
        prefix = text[max(0, match.start() - 110):match.start()]
        if _LOWER_BOUND.search(prefix):
            return "minimum"
        if _UPPER_BOUND.search(prefix):
            return "maximum"
        return None

    policy_quantities = list(_QUANTITY.finditer(policy_text))
    for reg_match in _QUANTITY.finditer(regulatory_text):
        unit = reg_match.group("unit").casefold().rstrip("s")
        reg_value = float(reg_match.group("value"))
        reg_bound = bound_type(regulatory_text, reg_match)
        reg_context = regulatory_text[max(0, reg_match.start() - 100):min(len(regulatory_text), reg_match.end() + 70)]

        for policy_match in policy_quantities:
            if policy_match.group("unit").casefold().rstrip("s") != unit:
                continue
            pol_context = policy_text[max(0, policy_match.start() - 100):min(len(policy_text), policy_match.end() + 70)]
            if not _shared_subject_terms(reg_context, pol_context):
                continue

            pol_value = float(policy_match.group("value"))
            pol_bound = bound_type(policy_text, policy_match)
            if reg_value == pol_value:
                continue

            # Compare the actual allowed intervals. A stricter limit is
            # compatible; only an empty intersection is a direct conflict.
            reg_min = reg_value if reg_bound == "minimum" else None
            reg_max = reg_value if reg_bound == "maximum" else None
            pol_min = pol_value if pol_bound == "minimum" else None
            pol_max = pol_value if pol_bound == "maximum" else None

            # An unqualified quantity in a clause that already has a bound is
            # treated as the stated exact threshold for that same subject.
            if reg_bound and not pol_bound:
                pol_min = pol_max = pol_value
            elif pol_bound and not reg_bound:
                reg_min = reg_max = reg_value

            if reg_min is not None and pol_max is not None and reg_min > pol_max:
                return True
            if pol_min is not None and reg_max is not None and pol_min > reg_max:
                return True
    return False


def conflict_is_textually_supported(regulatory_text: str, policy_text: str) -> bool:
    """Return true only for a definition-free, same-subject direct incompatibility."""
    regulatory_text = regulatory_text or ""
    policy_text = policy_text or ""
    if is_definition_clause(regulatory_text) or is_definition_clause(policy_text):
        return False
    shared_terms = _shared_subject_terms(regulatory_text, policy_text)
    if len(shared_terms) < 2 and "ayush" not in shared_terms:
        return False

    # 1. Contradictory limits / numerical / timeline (e.g. 15 days vs 30 days, 24 months vs 48 months)
    if _contradictory_limits(regulatory_text, policy_text):
        return True

    # 2. Positive vs negative mandate on shared substantive subject (e.g. AYUSH mandatory vs excluded)
    reg_negative = bool(_NEGATIVE_MANDATE.search(regulatory_text))
    pol_negative = bool(_NEGATIVE_MANDATE.search(policy_text))
    reg_positive = bool(_POSITIVE_MANDATE.search(regulatory_text))
    pol_positive = bool(_POSITIVE_MANDATE.search(policy_text))
    if (reg_negative and pol_positive) or (pol_negative and reg_positive):
        return True

    # 3. Explicit override phrase with shared domain subject
    if len(shared_terms) >= 2 and re.search(r"\b(?:in\s+modification\s+of|supersed\w*|replac\w*|overrid\w*|notwithstanding|in\s+lieu\s+of)\b", policy_text, re.I):
        return True

    return False


def same_source_document(regulatory_clause: Any, policy_clause: Any) -> bool:
    """Prevent accidental intra-document compliance comparisons when metadata exists."""
    def extract_id(c):
        if isinstance(c, dict):
            for k in ("doc_id", "source_doc", "filename", "document_id"):
                v = c.get(k)
                if v:
                    return re.sub(r"\.(docx|pdf|txt)$", "", str(v).strip().casefold())
        else:
            for k in ("doc_id", "source_doc", "filename", "document_id"):
                v = getattr(c, k, None)
                if v:
                    return re.sub(r"\.(docx|pdf|txt)$", "", str(v).strip().casefold())
        return None

    left = extract_id(regulatory_clause)
    right = extract_id(policy_clause)
    return bool(left and right and left == right)


def validated_relationship(relationship: str, regulatory_text: str, policy_text: str) -> str:
    """Validate relationship, normalize aliases, and prevent definition conflicts."""
    label = (relationship or "").strip().upper().replace(" ", "_")
    if label == "AMENDS":
        label = "CONFLICTS_WITH"
    elif label in {"OPERATIONALIZES", "OPERATIONALIZE", "SUPPORTING"}:
        label = "SUPPORTS"
    elif label in {"COMPLIANT", "COMPLIES"}:
        label = "COMPLIES_WITH"

    # Definition clauses must never create a conflict
    if is_definition_clause(regulatory_text) or is_definition_clause(policy_text):
        if label in {"CONFLICT", "CONFLICTS_WITH"}:
            return "NOT_RELATED"

    if label in {"CONFLICT", "CONFLICTS_WITH"}:
        if not conflict_is_textually_supported(regulatory_text, policy_text):
            # Similar wording or shared vocabulary does not establish a
            # contradiction. Keep unsupported model claims for review.
            return "POTENTIAL_CONFLICT"
        return "CONFLICTS_WITH"

    return label
