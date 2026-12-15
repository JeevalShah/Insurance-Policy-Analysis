"""Modular RAG query classification, context expansion, comparison, answerability, and validation."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from services.hybrid_retrieval import (
        HybridCandidateRanker,
        _NUMBER_WORDS,
        _QUANTITY_RE,
        _REFERENCE_RE,
        _normalize_token,
        _normalized_id,
        _quantity_unit,
        _tokens,
    )
except ImportError:
    from backend.services.hybrid_retrieval import (
        HybridCandidateRanker,
        _NUMBER_WORDS,
        _QUANTITY_RE,
        _REFERENCE_RE,
        _normalize_token,
        _normalized_id,
        _quantity_unit,
        _tokens,
    )

try:
    from reasoning.relationship_guard import (
        _LOWER_BOUND,
        _NEGATIVE_MANDATE,
        _POSITIVE_MANDATE,
        _UPPER_BOUND,
        _contradictory_limits,
        _shared_subject_terms,
        is_definition_clause,
    )
except ImportError:
    from backend.reasoning.relationship_guard import (
        _LOWER_BOUND,
        _NEGATIVE_MANDATE,
        _POSITIVE_MANDATE,
        _UPPER_BOUND,
        _contradictory_limits,
        _shared_subject_terms,
        is_definition_clause,
    )


ABSTENTION_MESSAGE = (
    "I couldn't find sufficient supporting information in the selected document(s) "
    "to answer this question."
)

# Explicit inter-document comparison outcomes (distinguishing retrieval failure from verified absence)
OUTCOME_MATCHED = "MATCHED"
OUTCOME_PARTIAL_MATCH = "PARTIAL_MATCH"
OUTCOME_NO_MATCH_FOUND = "NO_MATCH_FOUND"
OUTCOME_NOT_PRESENT_VERIFIED = "NOT_PRESENT_VERIFIED"
OUTCOME_NOT_APPLICABLE = "NOT_APPLICABLE"
OUTCOME_INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"

_PRODUCT_DOMAINS = ("motor", "health", "travel", "personal_accident")

_DOMAIN_KEYWORDS: Dict[str, Dict[str, float]] = {
    "motor": {
        "motor insurance": 4.0,
        "motor policy": 4.0,
        "insured vehicle": 3.5,
        "vehicle particulars": 3.5,
        "vehicle keys": 3.5,
        "insured declared value": 3.5,
        "registration number": 2.5,
        "roadside assistance": 3.5,
        "cashless repair": 3.0,
        "constructive total loss": 3.5,
        "total loss": 2.5,
        "salvage": 3.0,
        "licensed surveyor": 3.0,
        "surveyor": 2.5,
        "loss assessor": 2.5,
        "accidental physical loss": 3.0,
        "theft of the insured vehicle": 3.5,
        "commercial carriage": 3.0,
        "motor": 2.0,
        "vehicle": 2.0,
    },
    "health": {
        "health insurance": 4.0,
        "health policy": 4.0,
        "starcare": 4.0,
        "rival shield": 3.5,
        "hospitalisation": 3.5,
        "hospitalization": 3.5,
        "inpatient": 3.0,
        "pre-authorisation": 3.5,
        "preauthorisation": 3.5,
        "pre-authorization": 3.5,
        "emergency admission": 3.5,
        "network hospital": 3.5,
        "network hospitals": 3.5,
        "discharge summary": 3.0,
        "medical necessity": 3.0,
        "pre-existing": 3.0,
        "day-care": 3.0,
        "co-payment": 3.0,
        "room eligibility": 3.0,
        "ayush": 3.0,
        "continuity benefit": 2.5,
        "continuity benefits": 2.5,
        "reimbursement claims": 2.0,
        "health": 1.5,
    },
    "travel": {
        "travel insurance": 4.0,
        "travel policy": 4.0,
        "travel insurer": 4.0,
        "territorial and journey": 3.5,
        "trip duration": 3.5,
        "trip cancellation": 3.5,
        "trip interruption": 3.5,
        "checked-baggage": 3.5,
        "baggage loss": 3.5,
        "baggage": 3.0,
        "property irregularity report": 3.5,
        "travel-document": 3.5,
        "travel document": 3.5,
        "lost passports": 3.5,
        "passport": 3.0,
        "missed connection": 3.5,
        "missed-connection": 3.5,
        "incurred abroad": 3.5,
        "expenses abroad": 3.5,
        "abroad": 2.5,
        "airline": 2.5,
        "carrier": 2.0,
        "journey": 2.5,
        "travel": 2.0,
    },
    "personal_accident": {
        "personal accident": 4.5,
        "accidental death": 4.0,
        "permanent total disability": 4.5,
        "permanent partial disability": 4.5,
        "temporary total disability": 4.5,
        "disability claim": 3.5,
        "disability assessment": 3.5,
        "inability to work": 3.5,
        "nominee and beneficiary": 3.0,
        "legal-heir": 2.5,
        "occupational": 2.5,
        "specified activities": 2.5,
        "disability": 2.5,
    },
}

_STRUCTURAL_META_HEADINGS_RE = re.compile(
    r"^\s*(?:clause\s+|section\s+|regulation\s+)?(?:\d+(?:\.\d+)*[.:)\-\s]+)?"
    r"(?:short\s+title(?:\s+and\s+commencement)?|application|definitions|"
    r"transitional\s+treatment|severability|version\s+and\s+amendment\s+record|"
    r"schedule\s+[ivx]+|domain\s+coverage\s+index|testing\s+notes)\b",
    re.IGNORECASE,
)

_BOILERPLATE_SUBJECT_STOPWORDS = {
    "insurer", "insurers", "policyholder", "policyholders", "claimant", "claimants",
    "policy", "policies", "clause", "clauses", "section", "regulation", "regulations",
    "provision", "provisions", "shall", "must", "may", "should", "will", "would",
    "can", "provide", "provides", "provided", "subject", "applicable", "apply",
    "applies", "term", "terms", "condition", "conditions", "stated", "specified",
    "means", "under", "within", "before", "after", "unless", "except", "including",
    "include", "person", "persons", "insured", "relevant", "material", "reasonable",
    "reasonably", "required", "require", "requires", "following", "accordance",
    "synthetic", "fictional", "testing", "purposes", "test", "document", "contract",
}

_COMPARISON_QUERY_RE = re.compile(
    r"\b(?:difference|differences|diff|differ\w*|compare|comparison|changed|changes|"
    r"between|versus|vs\.?|split|merge|renumber\w*|same\s+coverage|broader|narrower|"
    r"contradict\w*|conflict\w*|inconsisten\w*|missing|omitted|additional|stricter|"
    r"relaxed|equivalent|similar|both\s+documents?|align\w*|discrepan\w*)\b",
    re.IGNORECASE,
)

_BROAD_OVERVIEW_RE = re.compile(
    r"^(?:please\s+)?(?:"
    r"(?:summari[sz]e|give\s+(?:me\s+)?(?:a\s+)?summary\s+of|provide\s+(?:an?\s+)?overview\s+of)\s+"
    r"(?:the\s+|this\s+|selected\s+)?(?:policy|document|file|circular|regulation|contract)"
    r"|what\s+(?:is|does)\s+(?:the\s+|this\s+|selected\s+)?(?:policy|document|file|circular|regulation)\s+"
    r"(?:about|cover|contain|say|describe|discuss)"
    r"|(?:overview|summary|key\s+points|main\s+points)\s*(?:of\s+(?:the\s+|this\s+)?(?:document|policy|file))?"
    r")\s*[?.!]*$",
    re.IGNORECASE,
)

_NUMERIC_QUESTION_RE = re.compile(
    r"\b(?:how\s+many|how\s+much|how\s+long|maximum|minimum|limit|cap|ceiling|"
    r"amount|sum\s+insured|deductible|waiting\s+period|grace\s+period|deadline|"
    r"turnaround|percentage|percent|%|days?|hours?|months?|years?|weeks?|fee|cost)\b",
    re.IGNORECASE,
)

_REGULATORY_INTENT_RE = re.compile(
    r"\b(?:regulat\w*|baseline|irdai|statutory|complian\w*|violat\w*|conflict\w*|"
    r"master\s+circular|supervis\w*|circular|gazette|depend\w*|impact)\b",
    re.IGNORECASE,
)

_CONDITION_MARKER_RE = re.compile(
    r"\b(?:subject\s+to|provided\s+that|unless|except|excluding|excluded|only\s+if|"
    r"mandatory|must|shall\s+not|must\s+not|may\s+not|prohibited|deductible|waiting\s+period|"
    r"pre-existing|co-?payment|sub-?limit|within\s+\d+)\b",
    re.IGNORECASE,
)

_AMBIGUOUS_QUERY_RE = re.compile(
    r"^(?:compare|diff|changes|what\s+changed|explain|check|tell\s+me|analyze|analyse|it|this|that)\s*[?.!]*$",
    re.IGNORECASE,
)

_EXPLICIT_CLAUSE_LOOKUP_RE = re.compile(
    r"\b(?:clause|section|regulation|rule|article|para(?:graph)?)\s+"
    r"([a-z]?\d+(?:\.\d+)*(?:(?:\([a-z0-9]+\))+|[a-z])?)\b|"
    r"\b((?:POL|REG|RULE|AMEND)[_-][A-Za-z0-9_.]+)\b",
    re.IGNORECASE,
)

_GENERIC_INSURANCE_TERMS = {
    "coverage", "cover", "covered", "limit", "limits", "maximum", "minimum",
    "amount", "sum", "insured", "value", "period", "time", "duration", "deadline",
    "requirement", "requirements", "provision", "provisions", "condition", "conditions",
    "eligibility", "eligible", "exclusion", "exclusions", "exclude", "excluded",
    "claim", "claims", "settlement", "settle", "pay", "payment", "policy", "document",
    "detail", "details", "rule", "rules", "term", "terms", "benefit", "benefits",
    "obligation", "obligations", "right", "rights", "duty", "duties", "mention",
    "mentioned", "say", "says", "state", "states", "allow", "allowed", "require",
    "required", "applicable", "apply", "applies", "broader", "narrower", "same",
    "similar", "different", "difference", "change", "changed", "changes", "strict",
    "stricter", "relaxed", "modify", "modified", "add", "added", "delete", "deleted",
    "remove", "removed", "split", "merge", "merged", "renumber", "renumbered",
    "quickly", "long", "much", "many", "often", "well", "good", "bad",
    "contradictory", "contradiction", "contradictions", "conflict", "conflicts",
    "conflicting", "inconsistent", "inconsistency", "missing", "omitted", "exist",
    "exists", "existing", "additional", "equivalent", "equivalence", "discrepancy",
    "discrepancies", "summary", "summarize", "summarise", "overview", "outline",
    "list", "compare", "comparison", "compliant", "compliance", "comply", "violate", "violates",
    "violation", "impact", "affected", "affect", "relate", "related", "relationship",
    "regarding", "concerning", "respect", "whether", "anything", "something",
    "provision", "provisions", "section", "sections", "regulation", "regulations",
    "differ", "describe", "identify", "determine", "check", "specify", "contain",
    "include", "includes", "including", "introduce", "introduced", "provide", "provides",
    "mean", "means", "meaning", "change", "happen", "happened", "occur", "occurred",
}
_GENERIC_INSURANCE_TERMS = {_normalize_token(t) or t for t in _GENERIC_INSURANCE_TERMS} | _GENERIC_INSURANCE_TERMS

_CURRENCY_OR_PERCENT_RE = re.compile(
    r"(?:₹|rs\.?|inr|\$|usd)\s*\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s*(?:%|percent)\b",
    re.IGNORECASE,
)

_DATE_OR_YEAR_RE = re.compile(
    r"\b(?:19|20)\d{2}\b|\b\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{4}\b",
    re.IGNORECASE,
)


def _get(obj: Any, key: str, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def normalize_number_words(text: str) -> str:
    out = (text or "").casefold()
    extra_words = {
        "thirty-six": "36",
        "thirty six": "36",
        "twenty-four": "24",
        "twenty four": "24",
        "forty-eight": "48",
        "forty eight": "48",
    }
    for word, digit in extra_words.items():
        out = re.sub(rf"\b{re.escape(word)}\b", digit, out)
    for word, digit in sorted(_NUMBER_WORDS.items(), key=lambda kv: -len(kv[0])):
        out = re.sub(rf"\b{re.escape(word)}\b", digit, out)
    # Collapse legal dual notation like "30 (30) days" or "twenty-four (24) months" -> "30 days" / "24 months"
    out = re.sub(r"\b(\d+(?:\.\d+)?)\s*\(\s*\1\s*\)", r"\1", out)
    return out


def extract_quantities(text: str) -> List[Dict[str, Any]]:
    """Extract normalized quantities (durations, percentages, currency amounts) from text."""
    norm = normalize_number_words(text)
    found: List[Dict[str, Any]] = []
    seen = set()
    for match in _QUANTITY_RE.finditer(norm):
        raw_val = match.group(1).replace(",", "")
        unit = _quantity_unit(match.group(2))
        try:
            val = float(raw_val)
        except ValueError:
            continue
        ctx = norm[max(0, match.start() - 60):min(len(norm), match.end() + 40)]
        bound = "minimum" if _LOWER_BOUND.search(ctx) else ("maximum" if _UPPER_BOUND.search(ctx) else "exact")
        key = (val, unit, bound)
        if key not in seen:
            seen.add(key)
            found.append({"value": val, "raw": match.group(0), "unit": unit, "bound": bound, "context": ctx})
    for match in _CURRENCY_OR_PERCENT_RE.finditer(norm):
        raw = match.group(0)
        num_m = re.search(r"(\d[\d,]*(?:\.\d+)?)", raw)
        if not num_m:
            continue
        val = float(num_m.group(1).replace(",", ""))
        unit = "%" if ("%" in raw or "percent" in raw) else "currency"
        ctx = norm[max(0, match.start() - 60):min(len(norm), match.end() + 40)]
        bound = "minimum" if _LOWER_BOUND.search(ctx) else ("maximum" if _UPPER_BOUND.search(ctx) else "exact")
        key = (val, unit, bound)
        if key not in seen:
            seen.add(key)
            found.append({"value": val, "raw": raw, "unit": unit, "bound": bound, "context": ctx})
    return found


def extract_explicit_clause_refs(query: str) -> List[str]:
    refs: List[str] = []
    seen = set()
    for m in _EXPLICIT_CLAUSE_LOOKUP_RE.finditer(query or ""):
        ref = (m.group(1) or m.group(2) or "").strip(".,;:()[]{}")
        if ref and ref.casefold() not in seen:
            seen.add(ref.casefold())
            refs.append(ref)
    return refs


def classify_rag_query(
    query: str,
    resolved_selected_docs: Optional[List[Dict[str, Any]]] = None,
    doc_id: Optional[str] = None,
    named_docs: Optional[List[Dict[str, Any]]] = None,
    has_version_pair: bool = False,
) -> Dict[str, Any]:
    """Classify query intent and scope into Mode A, Mode B, Mode C, or General."""
    q = (query or "").strip()
    selected = resolved_selected_docs or []
    unique_doc_ids = {d["doc_id"] for d in selected}
    is_comparison = bool(_COMPARISON_QUERY_RE.search(q))
    is_broad_overview = bool(_BROAD_OVERVIEW_RE.match(q))
    is_topic_summary = bool(re.search(r"\b(?:summari[sz]e|list|outline)\b", q, re.I)) and not is_broad_overview
    explicit_refs = extract_explicit_clause_refs(q)
    asks_numeric = bool(_NUMERIC_QUESTION_RE.search(q))
    asks_regulatory = bool(_REGULATORY_INTENT_RE.search(q))

    mode = "general_compliance"
    clarification_needed = False
    clarification_message = None

    if selected:
        if len(unique_doc_ids) == 1 and len(selected) == 2:
            mode = "mode_c_inter_version"
        elif len(unique_doc_ids) == 2 and len(selected) >= 2:
            mode = "mode_b_inter_doc"
        elif len(selected) == 1:
            mode = "mode_a_single_doc"
        else:
            mode = "mode_b_inter_doc" if is_comparison else "general_compliance"
    elif has_version_pair and doc_id:
        mode = "mode_c_inter_version"
    elif named_docs and len(named_docs) == 2 and is_comparison:
        mode = "mode_b_inter_doc"
    elif doc_id:
        if is_comparison and named_docs and len(named_docs) == 1 and named_docs[0]["doc_id"] != doc_id and not asks_regulatory:
            mode = "mode_b_inter_doc"
        elif asks_regulatory:
            mode = "general_compliance"
        else:
            mode = "mode_a_single_doc"

    if _AMBIGUOUS_QUERY_RE.match(q) and mode not in ("mode_c_inter_version", "mode_b_inter_doc"):
        clarification_needed = True
        clarification_message = (
            "Your question is ambiguous. Please specify which provision, topic, or documents/versions "
            "you want me to check or compare."
        )
    elif (
        mode == "mode_a_single_doc"
        and is_comparison
        and not has_version_pair
        and len(selected) <= 1
        and not asks_regulatory
        and re.search(r"\b(?:compare|between|versus|vs\.?|changed|other\s+document)\b", q, re.I)
    ):
        clarification_needed = True
        clarification_message = (
            "You asked for a comparison, but only a single document/version is selected. "
            "Please select two documents (or two versions of a document) to compare."
        )

    return {
        "mode": mode,
        "is_broad_overview": is_broad_overview,
        "is_topic_summary": is_topic_summary,
        "is_comparison": is_comparison,
        "explicit_clause_refs": explicit_refs,
        "asks_numeric": asks_numeric,
        "asks_regulatory": asks_regulatory,
        "clarification_needed": clarification_needed,
        "clarification_message": clarification_message,
    }


def _clause_id_matches(clause_id: str, ref: str) -> bool:
    cid = _normalized_id(clause_id)
    target = _normalized_id(ref)
    if not cid or not target:
        return False
    if cid == target:
        return True
    # Allow matching "POL_2.1" <-> "2.1" or "REG_1.2" <-> "1.2" without matching "12.1" <-> "2.1"
    if cid.endswith(target):
        prefix = cid[:-len(target)]
        if prefix and not prefix[-1].isdigit() and prefix[-1] != ".":
            return True
    if target.endswith(cid):
        prefix = target[:-len(cid)]
        if prefix and not prefix[-1].isdigit() and prefix[-1] != ".":
            return True
    return False


def expand_clause_context(
    retrieved_items: List[Dict[str, Any]],
    all_doc_clauses_by_key: Dict[Tuple[str, int], List[Any]],
    max_total: int = 12,
) -> List[Dict[str, Any]]:
    """Expand retrieved clauses with parent headings, neighbours, definitions, and cross-references.

    Strictly stays inside the exact (doc_id, version) scopes already present in retrieved_items.
    """
    if not retrieved_items:
        return []

    expanded = list(retrieved_items)
    seen = {
        (
            str(_get(item, "doc_id") or "").casefold(),
            int(_get(item, "version") or _get(item, "version_num") or 1),
            str(_get(item, "id") or _get(item, "clause_id") or "").casefold(),
        )
        for item in expanded
    }

    def add_supporting(clause_obj: Any, doc_id: str, ver_num: int, doc_type: str, source_doc: str, reason: str):
        if len(expanded) >= max_total:
            return
        cid = str(_get(clause_obj, "clause_id") or _get(clause_obj, "id") or "")
        text = str(_get(clause_obj, "text") or "").strip()
        if not cid or not text:
            return
        key = (doc_id.casefold(), int(ver_num), cid.casefold())
        if key in seen:
            return
        seen.add(key)
        expanded.append({
            "id": cid,
            "text": text,
            "type": doc_type,
            "doc_id": doc_id,
            "version": ver_num,
            "section": _get(clause_obj, "section") or "",
            "source_doc": source_doc,
            "_context_role": reason,
            "_retrieval_score": 0.25,
        })

    for item in list(retrieved_items):
        if len(expanded) >= max_total:
            break
        doc_id = str(_get(item, "doc_id") or "")
        ver_num = int(_get(item, "version") or _get(item, "version_num") or 1)
        doc_type = str(_get(item, "type") or "policy")
        source_doc = str(_get(item, "source_doc") or doc_id)
        doc_clauses = all_doc_clauses_by_key.get((doc_id, ver_num), [])
        if not doc_clauses:
            continue

        item_cid = str(_get(item, "id") or _get(item, "clause_id") or "")
        item_text = str(_get(item, "text") or "")
        item_section = str(_get(item, "section") or "")

        idx = next(
            (i for i, c in enumerate(doc_clauses) if str(_get(c, "clause_id") or _get(c, "id") or "") == item_cid),
            None,
        )

        # 1. Cross-referenced clauses in the same document/version
        refs = [
            _normalized_id(m.group(1) or m.group(2))
            for m in _REFERENCE_RE.finditer(item_text or "")
            if (m.group(1) or m.group(2))
        ]
        if refs:
            for c in doc_clauses:
                c_id = str(_get(c, "clause_id") or _get(c, "id") or "")
                if any(_clause_id_matches(c_id, r) for r in refs):
                    add_supporting(c, doc_id, ver_num, doc_type, source_doc, f"referenced_by:{item_cid}")

        # 2. Adjacent sibling clauses when sharing section or when item mentions provisos/exceptions
        has_proviso = bool(re.search(r"\b(?:subject\s+to|except|unless|provided\s+that|see\s+above|following)\b", item_text, re.I))
        if idx is not None:
            for neighbor_idx in (idx - 1, idx + 1):
                if 0 <= neighbor_idx < len(doc_clauses):
                    nb = doc_clauses[neighbor_idx]
                    nb_sec = str(_get(nb, "section") or "")
                    same_sec = bool(item_section and nb_sec and item_section == nb_sec)
                    if same_sec or has_proviso:
                        add_supporting(nb, doc_id, ver_num, doc_type, source_doc, f"neighbour_of:{item_cid}")

        # 3. Relevant definitions clause in the same document if terms appear in item
        for c in doc_clauses:
            c_sec = str(_get(c, "section") or "")
            c_txt = str(_get(c, "text") or "")
            if is_definition_clause(c_txt, c_sec) and ("definition" in c_sec.casefold() or "means" in c_txt.casefold()):
                # Check if any quoted defined term appears in the retrieved clause
                defined_terms = re.findall(r"[\"'“‘]([A-Za-z][A-Za-z\s-]{2,35})[\"'”’]", c_txt)
                if any(term.strip().casefold() in item_text.casefold() for term in defined_terms):
                    add_supporting(c, doc_id, ver_num, doc_type, source_doc, "definition")
                    break

    return expanded[:max_total]


def _clause_id_of(clause: Any) -> str:
    return str(_get(clause, "clause_id") or _get(clause, "id") or "").strip()


def _extract_clause_title(clause: Any) -> str:
    text = str(_get(clause, "text") or "").strip()
    cid = _clause_id_of(clause)
    first_line = text.splitlines()[0].strip() if text else ""
    if cid:
        first_line = re.sub(
            rf"^(?:clause\s+|section\s+|regulation\s+|rule\s+)?{re.escape(cid)}[\s:.\-\)]+",
            "",
            first_line,
            flags=re.IGNORECASE,
        ).strip()
    else:
        first_line = re.sub(
            r"^(?:clause\s+|section\s+|regulation\s+|rule\s+)?\d+(?:\.\d+)*[\s:.\-\)]+",
            "",
            first_line,
            flags=re.IGNORECASE,
        ).strip()
    section = str(_get(clause, "section") or "").strip()
    if section and re.search(r"[a-zA-Z]{3,}", section) and section.casefold() not in first_line.casefold():
        return f"{section} {first_line}".strip()
    return first_line


def _subject_tokens(text: str, title: str = "") -> set[str]:
    raw_toks = _tokens(f"{title} {text}", include_numbers=False)
    subj = {t for t in raw_toks if t not in _BOILERPLATE_SUBJECT_STOPWORDS and len(t) > 1}
    # Light concept normalization for regulatory <-> policy phrasing differences
    syn_groups = (
        {"hospitalis", "inpatient", "admiss"},
        {"preauthoris", "preauthoriz", "cashless"},
        {"limit", "sublimit", "cap", "ceil"},
        {"grievanc", "complaint"},
        {"notif", "registr"},
        {"deduct", "excess"},
        {"propos", "eligib", "disclos"},
        {"renew", "continu"},
        {"medic", "clinic", "hospitalis"},
    )
    expanded = set(subj)
    for grp in syn_groups:
        if any(any(tok.startswith(stem) for stem in grp) for tok in subj):
            expanded.update(grp)
    return expanded


def is_structural_clause(clause: Any) -> bool:
    """Return True for non-operative document headers, preambles, definitions, or testing schedules."""
    cid = _clause_id_of(clause)
    cid_cf = cid.casefold()
    text = str(_get(clause, "text") or "").strip()
    sec = str(_get(clause, "section") or "").strip()
    if cid_cf == "preamble" or cid_cf.startswith("annexure:") or cid_cf.startswith("schedule"):
        return True
    first_line = text.splitlines()[0].strip() if text else ""
    if _STRUCTURAL_META_HEADINGS_RE.match(first_line):
        return True
    if is_definition_clause(text, sec) and "unless the context otherwise requires" in text.casefold():
        return True
    return False


def extract_domain_range_map(clauses: Sequence[Any]) -> Dict[str, str]:
    """Parse explicit Domain Coverage Index tables or Chapter headers if present in clauses."""
    range_map: Dict[str, str] = {}
    domain_patterns = (
        ("motor", re.compile(r"motor\s+insurance", re.I)),
        ("health", re.compile(r"health\s+insurance", re.I)),
        ("travel", re.compile(r"travel\s+insurance", re.I)),
        ("personal_accident", re.compile(r"personal\s+accident\s+insurance", re.I)),
        ("common", re.compile(r"common\s+policyholder|cross-domain\s+operations", re.I)),
    )
    range_re = re.compile(r"clauses?\s+(\d+)\s*[–\-to]+\s*(\d+)", re.IGNORECASE)
    for c in clauses or []:
        txt = str(_get(c, "text") or "")
        for line in txt.splitlines():
            m = range_re.search(line)
            if not m:
                continue
            start_num, end_num = int(m.group(1)), int(m.group(2))
            for dom, pat in domain_patterns:
                if pat.search(line):
                    for n in range(start_num, end_num + 1):
                        range_map[str(n)] = dom
                    break
    return range_map


def classify_clause_domain(
    clause: Any,
    doc_domain: str = "general",
    range_map: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Classify a clause's domain applicability (motor, health, travel, personal_accident, common, structural)."""
    cid = _clause_id_of(clause)
    if is_structural_clause(clause):
        return {"domain": "structural", "is_operative": False, "confidence": 1.0, "source": "structural_rule"}

    if range_map and cid in range_map:
        mapped = range_map[cid]
        return {"domain": mapped, "is_operative": True, "confidence": 0.95, "source": "document_index"}

    text = str(_get(clause, "text") or "")
    title = _extract_clause_title(clause)
    haystack = f"{title}\n{text}".casefold()

    scores: Dict[str, float] = {dom: 0.0 for dom in _PRODUCT_DOMAINS}
    for dom, kw_map in _DOMAIN_KEYWORDS.items():
        for phrase, weight in kw_map.items():
            if re.search(rf"\b{re.escape(phrase)}\b", haystack):
                # Boost phrase hits appearing in clause heading/title
                title_boost = 1.5 if re.search(rf"\b{re.escape(phrase)}\b", title.casefold()) else 1.0
                scores[dom] += weight * title_boost

    # Multi-domain / cross-domain operational clauses (e.g. "surveyor, repair network, hospital network or travel assistance")
    positive_domains = [d for d, s in scores.items() if s >= 2.5]
    if len(positive_domains) >= 2:
        # Only mark common if scores across domains are comparable (otherwise pick dominant clear winner)
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        if ranked[1][1] >= ranked[0][1] * 0.55 and ranked[1][1] >= 2.5:
            return {"domain": "common", "is_operative": True, "confidence": 0.75, "source": "multi_domain_text"}

    best_dom, best_score = max(scores.items(), key=lambda kv: kv[1])
    if best_score >= 2.0:
        return {"domain": best_dom, "is_operative": True, "confidence": min(0.95, best_score / 8.0), "source": "keyword_score"}

    # Clauses without strong product-specific terminology are domain-neutral/common
    return {"domain": "common", "is_operative": True, "confidence": 0.7, "source": "neutral_common"}


def infer_document_domain(doc_meta: Optional[Dict[str, Any]], clauses: Sequence[Any]) -> str:
    """Infer whether a document covers a single product domain or multiple domains."""
    meta = doc_meta or {}
    meta_text = " ".join(str(meta.get(k) or "") for k in ("filename", "title", "doc_id")).casefold()
    range_map = extract_domain_range_map(clauses)
    mapped_product_domains = {v for v in range_map.values() if v in _PRODUCT_DOMAINS}
    if len(mapped_product_domains) >= 2:
        return "multi_domain"

    # Check filename/title strong signals first
    meta_hits = []
    for dom in _PRODUCT_DOMAINS:
        if dom.replace("_", " ") in meta_text or (dom == "health" and "starcare" in meta_text):
            meta_hits.append(dom)

    # Check preamble / application clauses mentioning multiple lines of insurance
    head_text = " ".join(str(_get(c, "text") or "") for c in (clauses or [])[:4]).casefold()
    covered_in_head = [
        dom for dom in _PRODUCT_DOMAINS
        if re.search(rf"\b{re.escape(dom.replace('_', ' '))}\b", head_text)
    ]
    if len(covered_in_head) >= 2 or ("master" in meta_text and len(meta_hits) == 0 and len(covered_in_head) >= 2):
        return "multi_domain"

    if len(meta_hits) == 1:
        return meta_hits[0]

    # Fall back to aggregating operative clause domains
    counts: Dict[str, int] = {dom: 0 for dom in _PRODUCT_DOMAINS}
    for c in clauses or []:
        info = classify_clause_domain(c, doc_domain="common", range_map=range_map)
        if info["is_operative"] and info["domain"] in counts:
            counts[info["domain"]] += 1
    active_doms = [d for d, cnt in counts.items() if cnt >= 2]
    if len(active_doms) >= 2:
        return "multi_domain"
    best_dom, best_cnt = max(counts.items(), key=lambda kv: kv[1])
    if best_cnt >= 1:
        return best_dom
    return "general"


def is_clause_applicable(
    clause_info: Dict[str, Any],
    clause_text: str,
    target_doc_domain: str,
    source_doc_domain: str,
    source_doc_type: str = "policy",
    query: str = "",
) -> Tuple[bool, str]:
    """Determine if a source clause is applicable to the target document's domain."""
    if not clause_info.get("is_operative", True):
        return False, "Non-operative structural, preamble, definition, or metadata entry."

    c_dom = clause_info.get("domain", "common")
    if c_dom not in _PRODUCT_DOMAINS or target_doc_domain not in _PRODUCT_DOMAINS:
        return True, "Common or cross-domain provision."

    if c_dom == target_doc_domain:
        return True, f"Matches target document domain ({target_doc_domain})."

    # Different specific product domains:
    # For multi-domain / regulatory source vs single-domain policy, skip foreign product chapters as NOT_APPLICABLE
    # unless the user query explicitly asks about that foreign domain/provision.
    if source_doc_domain == "multi_domain" or source_doc_type == "regulatory":
        q_cf = (query or "").casefold()
        c_dom_words = [w for w in c_dom.split("_") if len(w) > 3]
        if any(re.search(rf"\b{re.escape(w)}\b", q_cf) for w in c_dom_words):
            return True, f"Explicitly referenced in query despite domain difference ({c_dom} vs {target_doc_domain})."
        return (
            False,
            f"Specific to {c_dom.replace('_', ' ')} insurance; not applicable to {target_doc_domain.replace('_', ' ')} policy.",
        )

    # Policy-to-policy explicit comparison across two different single-domain policies (e.g., Motor vs Travel):
    # Keep applicable for direct policy gap / missing-provision comparison.
    return True, f"Cross-domain policy comparison ({c_dom} vs {target_doc_domain})."


def _pair_similarity(
    text_a: str,
    text_b: str,
    sec_a: str = "",
    sec_b: str = "",
    title_a: str = "",
    title_b: str = "",
    dom_a: str = "",
    dom_b: str = "",
) -> float:
    toks_a = set(_tokens(text_a, include_numbers=False))
    toks_b = set(_tokens(text_b, include_numbers=False))
    if not toks_a or not toks_b:
        return 0.0

    # Penalize cross-product domain mismatch (e.g., Travel emergency abroad vs Health hospitalisation)
    if dom_a in _PRODUCT_DOMAINS and dom_b in _PRODUCT_DOMAINS and dom_a != dom_b:
        return 0.05

    jaccard = len(toks_a & toks_b) / len(toks_a | toks_b)

    subj_a = _subject_tokens(text_a, title_a)
    subj_b = _subject_tokens(text_b, title_b)
    shared_subj = subj_a & subj_b
    if subj_a and subj_b:
        dice_subj = (2.0 * len(shared_subj)) / (len(subj_a) + len(subj_b))
        contain_subj = len(shared_subj) / min(len(subj_a), len(subj_b))
    else:
        dice_subj = 0.0
        contain_subj = 0.0

    t_toks_a = _subject_tokens("", title_a) if title_a else set()
    t_toks_b = _subject_tokens("", title_b) if title_b else set()
    shared_title = t_toks_a & t_toks_b
    title_sim = (
        len(shared_title) / min(len(t_toks_a), len(t_toks_b))
        if (t_toks_a and t_toks_b)
        else 0.0
    )

    sec_toks_a = set(_tokens(sec_a, include_numbers=False))
    sec_toks_b = set(_tokens(sec_b, include_numbers=False))
    sec_bonus = 0.12 if (sec_toks_a and sec_toks_b and (sec_toks_a & sec_toks_b)) else 0.0

    combined = max(
        jaccard + sec_bonus,
        0.40 * dice_subj + 0.35 * contain_subj + 0.25 * title_sim + sec_bonus,
    )
    # Require at least 2 shared subject concepts (or strong title overlap) to avoid single-word noise
    if len(shared_subj) < 2 and title_sim < 0.5:
        combined = min(combined, 0.20)
    return min(1.0, combined)


def _extract_obligation_summary(text: str) -> List[str]:
    obligations: List[str] = []
    for m in re.finditer(r"([^.!?]*\b(?:shall\s+not|must\s+not|may\s+not|shall|must|should|required\s+to|may)\b[^.!?]*)", text or "", re.I):
        snippet = " ".join(m.group(1).split())
        if snippet and snippet not in obligations:
            obligations.append(snippet[:180])
    return obligations[:3]


def analyze_cross_document_pair(
    clause_a: Dict[str, Any],
    clause_b: Dict[str, Any],
    dom_a: str = "",
    dom_b: str = "",
) -> Dict[str, Any]:
    """Classify semantic/obligational comparison outcome and outcome level between two clauses."""
    text_a = str(_get(clause_a, "text") or "")
    text_b = str(_get(clause_b, "text") or "")
    title_a = _extract_clause_title(clause_a)
    title_b = _extract_clause_title(clause_b)
    q_a = extract_quantities(text_a)
    q_b = extract_quantities(text_b)

    num_diffs: List[str] = []
    contradiction_reasons: List[str] = []

    norm_num_a = normalize_number_words(text_a)
    norm_num_b = normalize_number_words(text_b)
    if _contradictory_limits(norm_num_a, norm_num_b):
        contradiction_reasons.append("Incompatible numerical bounds or limits on the same subject.")

    for qa in q_a:
        for qb in q_b:
            if qa["unit"] == qb["unit"] and qa["value"] != qb["value"]:
                if _shared_subject_terms(qa["context"], qb["context"]) or _shared_subject_terms(text_a, text_b):
                    num_diffs.append(f"{qa['raw']} vs {qb['raw']}")

    sim = _pair_similarity(
        text_a,
        text_b,
        str(_get(clause_a, "section") or ""),
        str(_get(clause_b, "section") or ""),
        title_a=title_a,
        title_b=title_b,
        dom_a=dom_a,
        dom_b=dom_b,
    )

    neg_a = bool(_NEGATIVE_MANDATE.search(text_a))
    neg_b = bool(_NEGATIVE_MANDATE.search(text_b))
    pos_a = bool(_POSITIVE_MANDATE.search(text_a))
    pos_b = bool(_POSITIVE_MANDATE.search(text_b))
    if sim >= 0.28 and ((neg_a and pos_b) or (neg_b and pos_a)):
        contradiction_reasons.append("Opposing positive and negative obligations/exclusions on the same subject.")

    cond_a = sorted({m.group(0).casefold() for m in _CONDITION_MARKER_RE.finditer(text_a)})
    cond_b = sorted({m.group(0).casefold() for m in _CONDITION_MARKER_RE.finditer(text_b)})
    cond_diff = sorted(set(cond_a) ^ set(cond_b))

    obligations_a = _extract_obligation_summary(text_a)
    obligations_b = _extract_obligation_summary(text_b)

    norm_a = " ".join(_tokens(text_a, include_numbers=True))
    norm_b = " ".join(_tokens(text_b, include_numbers=True))

    substantive_differences: List[str] = []
    if contradiction_reasons:
        substantive_differences.extend(contradiction_reasons)
    if num_diffs:
        substantive_differences.append("Different limits/thresholds/deadlines: " + ", ".join(num_diffs))
    if cond_diff:
        substantive_differences.append("Differing conditions/exceptions/qualifiers: " + ", ".join(cond_diff[:5]))

    # Check if one clause covers materially fewer specific concepts than the other
    subj_a = _subject_tokens(text_a, title_a)
    subj_b = _subject_tokens(text_b, title_b)
    unmatched_subj_a = sorted(subj_a - subj_b)
    unmatched_subj_b = sorted(subj_b - subj_a)
    if len(unmatched_subj_a) >= 4 and len(subj_a) > len(subj_b) * 1.4:
        substantive_differences.append(
            f"Document A imposes additional requirements/scope not detailed in Document B ({', '.join(unmatched_subj_a[:5])})."
        )
    elif len(unmatched_subj_b) >= 4 and len(subj_b) > len(subj_a) * 1.4:
        substantive_differences.append(
            f"Document B includes additional details/conditions not present in Document A ({', '.join(unmatched_subj_b[:5])})."
        )

    if contradiction_reasons:
        label = "CONTRADICTION"
        outcome = OUTCOME_PARTIAL_MATCH
        summary = " ".join(contradiction_reasons)
    elif num_diffs:
        label = "NUMERICAL_OR_DEADLINE_DIFF"
        outcome = OUTCOME_PARTIAL_MATCH
        summary = "Different numerical threshold(s)/deadline(s): " + ", ".join(num_diffs)
    elif norm_a == norm_b:
        label = "EQUIVALENT"
        outcome = OUTCOME_MATCHED
        summary = "Substantively identical provision."
    elif cond_diff and sim >= 0.30:
        label = "PARTIAL_COVERAGE" if len(text_a) != len(text_b) else "DIFFERENT_CONDITIONS"
        outcome = OUTCOME_PARTIAL_MATCH
        summary = f"Similar topic but differing conditions/exceptions ({', '.join(cond_diff[:4])})."
    elif sim >= 0.68 and not substantive_differences:
        label = "WORDING_DIFF_NO_MATERIAL_CHANGE"
        outcome = OUTCOME_MATCHED
        summary = "Materially equivalent wording with minor phrasing differences."
    elif sim >= 0.28:
        label = "PARTIAL_COVERAGE"
        outcome = OUTCOME_PARTIAL_MATCH
        summary = (
            substantive_differences[0]
            if substantive_differences
            else "Addresses overlapping topic with partial or differing scope."
        )
    elif sim >= 0.16:
        label = "INSUFFICIENT_EVIDENCE"
        outcome = OUTCOME_INSUFFICIENT_EVIDENCE
        summary = "Weak topical overlap; cannot reliably establish match or absence without verification."
    else:
        label = "UNRELATED"
        outcome = OUTCOME_NO_MATCH_FOUND
        summary = "Distinct provisions."

    return {
        "label": label,
        "outcome": outcome,
        "similarity": round(sim, 3),
        "numerical_differences": num_diffs,
        "contradiction_reasons": contradiction_reasons,
        "substantive_differences": substantive_differences,
        "obligations_a": obligations_a,
        "obligations_b": obligations_b,
        "conditions_a": cond_a,
        "conditions_b": cond_b,
        "quantities_a": [q["raw"] for q in q_a],
        "quantities_b": [q["raw"] for q in q_b],
        "summary": summary,
    }


def _to_clause_dict(clause: Any, doc_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    meta = doc_meta or {}
    if isinstance(clause, dict):
        d = dict(clause)
        if "id" not in d and "clause_id" in d:
            d["id"] = d["clause_id"]
        if "doc_id" not in d and meta.get("doc_id"):
            d["doc_id"] = meta["doc_id"]
        if "version" not in d and meta.get("version") is not None:
            d["version"] = meta["version"]
        if "source_doc" not in d and (meta.get("filename") or meta.get("title")):
            d["source_doc"] = meta.get("filename") or meta.get("title")
        if "type" not in d and meta.get("doc_type"):
            d["type"] = meta["doc_type"]
        return d
    return {
        "id": getattr(clause, "clause_id", ""),
        "clause_id": getattr(clause, "clause_id", ""),
        "text": getattr(clause, "text", ""),
        "section": getattr(clause, "section", "") or "",
        "doc_id": meta.get("doc_id", ""),
        "version": meta.get("version", 1),
        "source_doc": meta.get("filename") or meta.get("title") or meta.get("doc_id", ""),
        "type": meta.get("doc_type", "policy"),
    }


def build_cross_document_alignment(
    clauses_a: List[Dict[str, Any]],
    clauses_b: List[Dict[str, Any]],
    doc_a_meta: Optional[Dict[str, Any]] = None,
    doc_b_meta: Optional[Dict[str, Any]] = None,
    all_clauses_a: Optional[Sequence[Any]] = None,
    all_clauses_b: Optional[Sequence[Any]] = None,
    retrieved_a_count: Optional[int] = None,
    retrieved_b_count: Optional[int] = None,
    query: str = "",
    max_clauses_per_doc: int = 150,
    is_broad_comparison: bool = False,
) -> Dict[str, Any]:
    """Align clauses between Document A and Document B with domain applicability and verification scope."""
    norm_ret_a = [_to_clause_dict(c, doc_a_meta) for c in (clauses_a or [])]
    norm_ret_b = [_to_clause_dict(c, doc_b_meta) for c in (clauses_b or [])]

    full_a = [_to_clause_dict(c, doc_a_meta) for c in all_clauses_a] if all_clauses_a is not None else list(norm_ret_a)
    full_b = [_to_clause_dict(c, doc_b_meta) for c in all_clauses_b] if all_clauses_b is not None else list(norm_ret_b)

    has_full_a = all_clauses_a is not None and len(full_a) > 0
    has_full_b = all_clauses_b is not None and len(full_b) > 0
    complete_a_examined = has_full_a and len(full_a) <= max_clauses_per_doc
    complete_b_examined = has_full_b and len(full_b) <= max_clauses_per_doc

    doc_a_domain = infer_document_domain(doc_a_meta, full_a)
    doc_b_domain = infer_document_domain(doc_b_meta, full_b)
    doc_a_type = str((doc_a_meta or {}).get("doc_type") or (full_a[0].get("type") if full_a else "policy"))
    doc_b_type = str((doc_b_meta or {}).get("doc_type") or (full_b[0].get("type") if full_b else "policy"))
    name_a = str((doc_a_meta or {}).get("filename") or (doc_a_meta or {}).get("title") or (doc_a_meta or {}).get("doc_id") or "Document A")
    name_b = str((doc_b_meta or {}).get("filename") or (doc_b_meta or {}).get("title") or (doc_b_meta or {}).get("doc_id") or "Document B")

    range_map_a = extract_domain_range_map(full_a)
    range_map_b = extract_domain_range_map(full_b)

    # Decide evaluation set for each document:
    # - In broad/document-wide comparisons with full docs available, consider up to max_clauses_per_doc.
    # - In topic-scoped comparisons, focus Document A on retrieved clauses (if any) and verify against FULL B (and vice-versa).
    if is_broad_comparison and has_full_a and has_full_b:
        eval_a = full_a[:max_clauses_per_doc]
        eval_b = full_b[:max_clauses_per_doc]
        comparison_mode = "bounded_document_wide"
    elif has_full_a or has_full_b:
        eval_a = list(norm_ret_a) if norm_ret_a else full_a[:max_clauses_per_doc]
        eval_b = list(norm_ret_b) if norm_ret_b else full_b[:max_clauses_per_doc]
        comparison_mode = "topic_with_counterpart_verification"
    else:
        eval_a = list(norm_ret_a)
        eval_b = list(norm_ret_b)
        comparison_mode = "retrieval_only"

    # Candidate pools for counterpart verification
    pool_a = full_a[:max_clauses_per_doc] if has_full_a else eval_a
    pool_b = full_b[:max_clauses_per_doc] if has_full_b else eval_b

    # Annotate applicability and domain for eval sets & verification pools
    def _annotate(items: List[Dict[str, Any]], src_dom: str, tgt_dom: str, src_type: str, rmap: Dict[str, str]):
        applicable: List[Dict[str, Any]] = []
        not_applicable: List[Dict[str, Any]] = []
        for item in items:
            cinfo = classify_clause_domain(item, doc_domain=src_dom, range_map=rmap)
            is_app, app_reason = is_clause_applicable(
                cinfo,
                str(item.get("text") or ""),
                target_doc_domain=tgt_dom,
                source_doc_domain=src_dom,
                source_doc_type=src_type,
                query=query,
            )
            enriched = dict(item)
            enriched["_domain"] = cinfo["domain"]
            enriched["_is_operative"] = cinfo["is_operative"]
            enriched["_applicable"] = is_app
            enriched["_applicability_reason"] = app_reason
            if is_app:
                applicable.append(enriched)
            else:
                enriched["_comparison_outcome"] = OUTCOME_NOT_APPLICABLE
                not_applicable.append(enriched)
        return applicable, not_applicable

    app_eval_a, not_app_a = _annotate(eval_a, doc_a_domain, doc_b_domain, doc_a_type, range_map_a)
    app_eval_b, not_app_b = _annotate(eval_b, doc_b_domain, doc_a_domain, doc_b_type, range_map_b)
    app_pool_a, _ = _annotate(pool_a, doc_a_domain, doc_b_domain, doc_a_type, range_map_a)
    app_pool_b, _ = _annotate(pool_b, doc_b_domain, doc_a_domain, doc_b_type, range_map_b)

    # In topic mode with counterpart verification, ensure any applicable counterpart clause in pool_b/pool_a
    # is checked before declaring an item absent.
    search_b = app_pool_b if has_full_b else app_eval_b
    search_a = app_pool_a if has_full_a else app_eval_a

    # Score candidate pairs sorted by similarity descending so best correspondence wins cleanly
    candidate_pairs: List[Tuple[float, int, int, Dict[str, Any], Dict[str, Any]]] = []
    for idx_a, ca in enumerate(app_eval_a):
        title_a = _extract_clause_title(ca)
        for idx_b, cb in enumerate(search_b):
            sim = _pair_similarity(
                str(ca.get("text") or ""),
                str(cb.get("text") or ""),
                str(ca.get("section") or ""),
                str(cb.get("section") or ""),
                title_a=title_a,
                title_b=_extract_clause_title(cb),
                dom_a=ca.get("_domain", ""),
                dom_b=cb.get("_domain", ""),
            )
            if sim >= 0.25:
                candidate_pairs.append((sim, idx_a, idx_b, ca, cb))

    candidate_pairs.sort(key=lambda row: -row[0])
    used_a = set()
    used_b_ids = set()
    pairs: List[Dict[str, Any]] = []

    for sim, idx_a, idx_b, ca, cb in candidate_pairs:
        cb_key = str(cb.get("id") or cb.get("clause_id") or idx_b).casefold()
        if idx_a in used_a or cb_key in used_b_ids:
            continue
        analysis = analyze_cross_document_pair(ca, cb, dom_a=ca.get("_domain", ""), dom_b=cb.get("_domain", ""))
        if analysis["outcome"] in (OUTCOME_MATCHED, OUTCOME_PARTIAL_MATCH):
            used_a.add(idx_a)
            used_b_ids.add(cb_key)
            pairs.append({
                "clause_a": ca,
                "clause_b": cb,
                "analysis": analysis,
                "outcome": analysis["outcome"],
            })

    # If retrieval-only missed a match in eval_b that exists in app_eval_b, we already searched search_b (full pool_b);
    # now also check any remaining clauses in app_eval_b that weren't matched to A against full pool_a!
    matched_a_ids = {str(p["clause_a"].get("id") or "").casefold() for p in pairs}
    extra_pairs_from_b: List[Tuple[float, int, int, Dict[str, Any], Dict[str, Any]]] = []
    for idx_b, cb in enumerate(app_eval_b):
        cb_key = str(cb.get("id") or cb.get("clause_id") or idx_b).casefold()
        if cb_key in used_b_ids:
            continue
        title_b = _extract_clause_title(cb)
        for idx_a, ca in enumerate(search_a):
            ca_key = str(ca.get("id") or ca.get("clause_id") or idx_a).casefold()
            if ca_key in matched_a_ids:
                continue
            sim = _pair_similarity(
                str(ca.get("text") or ""),
                str(cb.get("text") or ""),
                str(ca.get("section") or ""),
                str(cb.get("section") or ""),
                title_a=_extract_clause_title(ca),
                title_b=title_b,
                dom_a=ca.get("_domain", ""),
                dom_b=cb.get("_domain", ""),
            )
            if sim >= 0.25:
                extra_pairs_from_b.append((sim, idx_a, idx_b, ca, cb))

    extra_pairs_from_b.sort(key=lambda row: -row[0])
    for sim, idx_a, idx_b, ca, cb in extra_pairs_from_b:
        ca_key = str(ca.get("id") or ca.get("clause_id") or idx_a).casefold()
        cb_key = str(cb.get("id") or cb.get("clause_id") or idx_b).casefold()
        if ca_key in matched_a_ids or cb_key in used_b_ids:
            continue
        analysis = analyze_cross_document_pair(ca, cb, dom_a=ca.get("_domain", ""), dom_b=cb.get("_domain", ""))
        if analysis["outcome"] in (OUTCOME_MATCHED, OUTCOME_PARTIAL_MATCH):
            matched_a_ids.add(ca_key)
            used_b_ids.add(cb_key)
            pairs.append({
                "clause_a": ca,
                "clause_b": cb,
                "analysis": analysis,
                "outcome": analysis["outcome"],
            })

    scope_b_desc = (
        f"Evaluated all {len(app_pool_b)}/{len(full_b)} applicable clauses in {name_b}"
        if complete_b_examined
        else f"Partial retrieval only ({len(app_eval_b)}/{len(full_b) or 'unknown'} clauses in {name_b} retrieved)"
    )
    scope_a_desc = (
        f"Evaluated all {len(app_pool_a)}/{len(full_a)} applicable clauses in {name_a}"
        if complete_a_examined
        else f"Partial retrieval only ({len(app_eval_a)}/{len(full_a) or 'unknown'} clauses in {name_a} retrieved)"
    )

    only_a: List[Dict[str, Any]] = []
    for idx_a, ca in enumerate(app_eval_a):
        ca_key = str(ca.get("id") or ca.get("clause_id") or idx_a).casefold()
        if idx_a in used_a or ca_key in matched_a_ids:
            continue
        best_sim = max(
            (
                _pair_similarity(
                    str(ca.get("text") or ""),
                    str(cb.get("text") or ""),
                    str(ca.get("section") or ""),
                    str(cb.get("section") or ""),
                    title_a=_extract_clause_title(ca),
                    title_b=_extract_clause_title(cb),
                    dom_a=ca.get("_domain", ""),
                    dom_b=cb.get("_domain", ""),
                )
                for cb in search_b
            ),
            default=0.0,
        )
        txt_len = len(str(ca.get("text") or "").strip())
        if txt_len < 20:
            outcome = OUTCOME_INSUFFICIENT_EVIDENCE
            reason = (
                f"Clause text is too short/incomplete ({txt_len} chars) for reliable determination "
                f"against {name_b}; requires verification."
            )
        elif not complete_b_examined and best_sim >= 0.17:
            outcome = OUTCOME_INSUFFICIENT_EVIDENCE
            reason = (
                f"Borderline similarity ({round(best_sim, 3)}) under incomplete retrieval prevents "
                f"definitive determination against {name_b}; requires verification."
            )
        elif complete_b_examined:
            outcome = OUTCOME_NOT_PRESENT_VERIFIED
            reason = f"Verified absent in {name_b}: {scope_b_desc}; no equivalent or partial provision found."
        else:
            outcome = OUTCOME_NO_MATCH_FOUND
            reason = f"No counterpart retrieved in {name_b}: {scope_b_desc}; absence is not verified."
        item = dict(ca)
        item["_comparison_outcome"] = outcome
        item["_verification_scope"] = scope_b_desc
        item["_absence_reason"] = reason
        item["_best_candidate_sim"] = round(best_sim, 3)
        only_a.append(item)

    only_b: List[Dict[str, Any]] = []
    for idx_b, cb in enumerate(app_eval_b):
        cb_key = str(cb.get("id") or cb.get("clause_id") or idx_b).casefold()
        if cb_key in used_b_ids:
            continue
        best_sim = max(
            (
                _pair_similarity(
                    str(ca.get("text") or ""),
                    str(cb.get("text") or ""),
                    str(ca.get("section") or ""),
                    str(cb.get("section") or ""),
                    title_a=_extract_clause_title(ca),
                    title_b=_extract_clause_title(cb),
                    dom_a=ca.get("_domain", ""),
                    dom_b=cb.get("_domain", ""),
                )
                for ca in search_a
            ),
            default=0.0,
        )
        txt_len = len(str(cb.get("text") or "").strip())
        if txt_len < 20:
            outcome = OUTCOME_INSUFFICIENT_EVIDENCE
            reason = (
                f"Clause text is too short/incomplete ({txt_len} chars) for reliable determination "
                f"against {name_a}; requires verification."
            )
        elif not complete_a_examined and best_sim >= 0.17:
            outcome = OUTCOME_INSUFFICIENT_EVIDENCE
            reason = (
                f"Borderline similarity ({round(best_sim, 3)}) under incomplete retrieval prevents "
                f"definitive determination against {name_a}; requires verification."
            )
        elif complete_a_examined:
            outcome = OUTCOME_NOT_PRESENT_VERIFIED
            reason = f"Verified absent in {name_a}: {scope_a_desc}; no equivalent or partial provision found."
        else:
            outcome = OUTCOME_NO_MATCH_FOUND
            reason = f"No counterpart retrieved in {name_a}: {scope_a_desc}; absence is not verified."
        item = dict(cb)
        item["_comparison_outcome"] = outcome
        item["_verification_scope"] = scope_a_desc
        item["_absence_reason"] = reason
        item["_best_candidate_sim"] = round(best_sim, 3)
        only_b.append(item)

    # Build unified, machine-readable comparison_results & coverage summary
    comparison_results: List[Dict[str, Any]] = []
    for p in pairs:
        ca, cb, an = p["clause_a"], p["clause_b"], p["analysis"]
        comparison_results.append({
            "outcome": p["outcome"],
            "relationship": an["label"],
            "source_doc": name_a,
            "source_doc_id": ca.get("doc_id"),
            "source_clause_id": ca.get("id"),
            "source_domain": ca.get("_domain"),
            "counterpart_doc": name_b,
            "counterpart_doc_id": cb.get("doc_id"),
            "counterpart_clause_id": cb.get("id"),
            "counterpart_domain": cb.get("_domain"),
            "similarity": an["similarity"],
            "summary": an["summary"],
            "substantive_differences": an.get("substantive_differences", []),
            "obligations_a": an.get("obligations_a", []),
            "obligations_b": an.get("obligations_b", []),
            "conditions_a": an.get("conditions_a", []),
            "conditions_b": an.get("conditions_b", []),
            "quantities_a": an.get("quantities_a", []),
            "quantities_b": an.get("quantities_b", []),
        })

    for ca in only_a:
        comparison_results.append({
            "outcome": ca["_comparison_outcome"],
            "relationship": ca["_comparison_outcome"],
            "source_doc": name_a,
            "source_doc_id": ca.get("doc_id"),
            "source_clause_id": ca.get("id"),
            "source_domain": ca.get("_domain"),
            "counterpart_doc": name_b,
            "counterpart_doc_id": (doc_b_meta or {}).get("doc_id"),
            "counterpart_clause_id": None,
            "verification_scope": ca.get("_verification_scope"),
            "summary": ca.get("_absence_reason"),
        })

    for cb in only_b:
        comparison_results.append({
            "outcome": cb["_comparison_outcome"],
            "relationship": cb["_comparison_outcome"],
            "source_doc": name_b,
            "source_doc_id": cb.get("doc_id"),
            "source_clause_id": cb.get("id"),
            "source_domain": cb.get("_domain"),
            "counterpart_doc": name_a,
            "counterpart_doc_id": (doc_a_meta or {}).get("doc_id"),
            "counterpart_clause_id": None,
            "verification_scope": cb.get("_verification_scope"),
            "summary": cb.get("_absence_reason"),
        })

    for na in not_app_a:
        comparison_results.append({
            "outcome": OUTCOME_NOT_APPLICABLE,
            "relationship": OUTCOME_NOT_APPLICABLE,
            "source_doc": name_a,
            "source_doc_id": na.get("doc_id"),
            "source_clause_id": na.get("id"),
            "source_domain": na.get("_domain"),
            "is_operative": na.get("_is_operative"),
            "summary": na.get("_applicability_reason"),
        })
    for nb in not_app_b:
        comparison_results.append({
            "outcome": OUTCOME_NOT_APPLICABLE,
            "relationship": OUTCOME_NOT_APPLICABLE,
            "source_doc": name_b,
            "source_doc_id": nb.get("doc_id"),
            "source_clause_id": nb.get("id"),
            "source_domain": nb.get("_domain"),
            "is_operative": nb.get("_is_operative"),
            "summary": nb.get("_applicability_reason"),
        })

    matched_count = sum(1 for p in pairs if p["outcome"] == OUTCOME_MATCHED)
    partial_match_count = sum(1 for p in pairs if p["outcome"] == OUTCOME_PARTIAL_MATCH)
    not_present_verified_count = sum(
        1 for item in (only_a + only_b) if item["_comparison_outcome"] == OUTCOME_NOT_PRESENT_VERIFIED
    )
    no_match_found_count = sum(
        1 for item in (only_a + only_b) if item["_comparison_outcome"] == OUTCOME_NO_MATCH_FOUND
    )
    insufficient_count = sum(
        1 for item in (only_a + only_b) if item["_comparison_outcome"] == OUTCOME_INSUFFICIENT_EVIDENCE
    )
    not_applicable_domain_count = sum(1 for item in (not_app_a + not_app_b) if item.get("_is_operative", True))
    not_applicable_structural_count = sum(1 for item in (not_app_a + not_app_b) if not item.get("_is_operative", True))
    not_applicable_count = len(not_app_a) + len(not_app_b)
    unmatched_count = not_present_verified_count + no_match_found_count
    needs_verification_count = no_match_found_count + insufficient_count

    ret_a_n = retrieved_a_count if retrieved_a_count is not None else len(norm_ret_a)
    ret_b_n = retrieved_b_count if retrieved_b_count is not None else len(norm_ret_b)
    total_a_n = len(full_a) if has_full_a else len(norm_ret_a)
    total_b_n = len(full_b) if has_full_b else len(norm_ret_b)

    coverage = {
        "doc_a_domain": doc_a_domain,
        "doc_b_domain": doc_b_domain,
        "total_clauses_a": total_a_n,
        "total_clauses_b": total_b_n,
        "retrieved_candidates_a": ret_a_n,
        "retrieved_candidates_b": ret_b_n,
        "retrieved_candidates": ret_a_n + ret_b_n,
        "clauses_considered_a": len(eval_a),
        "clauses_considered_b": len(eval_b),
        "clauses_considered": len(eval_a) + len(eval_b),
        "relevant_clauses_identified_a": len(app_eval_a),
        "relevant_clauses_identified_b": len(app_eval_b),
        "relevant_clauses_identified": len(app_eval_a) + len(app_eval_b),
        "matched_count": matched_count,
        "partial_match_count": partial_match_count,
        "unmatched_count": unmatched_count,
        "no_match_found_count": no_match_found_count,
        "not_present_verified_count": not_present_verified_count,
        "not_applicable_count": not_applicable_count,
        "not_applicable_domain_count": not_applicable_domain_count,
        "not_applicable_structural_count": not_applicable_structural_count,
        "insufficient_evidence_count": insufficient_count,
        "needs_verification_count": needs_verification_count,
        "complete_document_a_examined": complete_a_examined,
        "complete_document_b_examined": complete_b_examined,
        "comparison_mode": comparison_mode,
        "verification_scope": f"{scope_a_desc}; {scope_b_desc}.",
    }

    return {
        "aligned_pairs": pairs,
        "only_in_a": only_a,
        "only_in_b": only_b,
        "not_applicable_a": not_app_a,
        "not_applicable_b": not_app_b,
        "comparison_results": comparison_results,
        "coverage": coverage,
        "evaluated_clauses_a": app_eval_a,
        "evaluated_clauses_b": app_eval_b,
    }


def explain_clause_modification(old_text: str, new_text: str, old_id: str, new_id: str) -> Dict[str, Any]:
    """Produce substantive diff explanation between an old and new clause version."""
    renumbered = str(old_id) != str(new_id)
    def _strip_num(txt: str, cid: str) -> str:
        t = " ".join((txt or "").split())
        if cid:
            t = re.sub(rf"^(?:clause\s+|section\s+|regulation\s+)?{re.escape(str(cid))}[\s:.)\-]+", "", t, flags=re.I)
        return t.strip()
    old_norm = _strip_num(old_text, old_id)
    new_norm = _strip_num(new_text, new_id)
    if old_norm.casefold() == new_norm.casefold():
        return {
            "substantive_change": False,
            "renumbered": renumbered,
            "explanation": f"Renumbered from Clause {old_id} to Clause {new_id} with identical wording.",
            "stricter_or_relaxed": "unchanged",
        }

    old_q = extract_quantities(old_text)
    new_q = extract_quantities(new_text)
    notes: List[str] = []
    stricter_signals = 0
    relaxed_signals = 0

    for oq in old_q:
        for nq in new_q:
            if oq["unit"] == nq["unit"] and oq["value"] != nq["value"]:
                notes.append(f"Changed {oq['unit']} value from {oq['raw']} to {nq['raw']}.")
                # Heuristic: longer waiting period or higher deductible or shorter grace period is stricter
                ctx = (oq["context"] + " " + nq["context"]).casefold()
                if "waiting" in ctx or "deductible" in ctx or "copay" in ctx:
                    if nq["value"] > oq["value"]:
                        stricter_signals += 1
                    else:
                        relaxed_signals += 1
                elif "grace" in ctx or "coverage" in ctx or "limit" in ctx or "sum insured" in ctx:
                    if nq["value"] < oq["value"]:
                        stricter_signals += 1
                    else:
                        relaxed_signals += 1
                elif "acknowledge" in ctx or "settle" in ctx or "grievance" in ctx:
                    # Longer insurer turnaround time is weaker for policyholder; shorter policyholder notice is stricter
                    if "insurer" in ctx and nq["value"] > oq["value"]:
                        stricter_signals += 1
                    elif "policyholder" in ctx and nq["value"] < oq["value"]:
                        stricter_signals += 1

    old_conds = {m.group(0).casefold() for m in _CONDITION_MARKER_RE.finditer(old_text or "")}
    new_conds = {m.group(0).casefold() for m in _CONDITION_MARKER_RE.finditer(new_text or "")}
    added_conds = sorted(new_conds - old_conds)
    removed_conds = sorted(old_conds - new_conds)
    if added_conds:
        notes.append(f"Added condition/qualifier(s): {', '.join(added_conds)}.")
        stricter_signals += 1
    if removed_conds:
        notes.append(f"Removed condition/qualifier(s): {', '.join(removed_conds)}.")
        relaxed_signals += 1

    if not notes:
        if len(new_norm) > len(old_norm) + 15:
            notes.append("Expanded wording / added operational details.")
        elif len(old_norm) > len(new_norm) + 15:
            notes.append("Shortened wording / removed text.")
        else:
            notes.append("Modified wording.")

    if renumbered:
        notes.insert(0, f"Renumbered from Clause {old_id} to Clause {new_id}.")

    stance = "stricter" if stricter_signals > relaxed_signals else ("relaxed" if relaxed_signals > stricter_signals else "modified")
    return {
        "substantive_change": True,
        "renumbered": renumbered,
        "explanation": " ".join(notes),
        "stricter_or_relaxed": stance,
    }


def assess_answerability(
    query: str,
    query_info: Dict[str, Any],
    retrieved_context: List[Dict[str, Any]],
    scoped_docs: Optional[List[Dict[str, Any]]] = None,
    all_doc_clauses_by_key: Optional[Dict[Tuple[str, int], List[Any]]] = None,
    alignment: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evidence-based answerability gate + confidence signals before calling LLM."""
    mode = query_info.get("mode", "mode_a_single_doc")
    explicit_refs = query_info.get("explicit_clause_refs", [])
    is_broad_overview = query_info.get("is_broad_overview", False)
    asks_numeric = query_info.get("asks_numeric", False)

    # 1. Explicit non-existent clause reference check
    if explicit_refs and all_doc_clauses_by_key:
        all_known_ids = [
            str(_get(c, "clause_id") or _get(c, "id") or "")
            for clauses in all_doc_clauses_by_key.values()
            for c in clauses
        ]
        missing_refs = [
            ref for ref in explicit_refs
            if not any(_clause_id_matches(cid, ref) for cid in all_known_ids)
        ]
        if missing_refs and len(missing_refs) == len(explicit_refs):
            return {
                "answerable": False,
                "evidence_strength": "INSUFFICIENT",
                "reason": f"Requested clause reference(s) {', '.join(missing_refs)} were not found in the selected document(s).",
                "abstention_answer": (
                    f"{ABSTENTION_MESSAGE} Specifically, Clause {', '.join(missing_refs)} was not found "
                    "in the selected document(s)."
                ),
            }

    # 2. Empty retrieval check
    if not retrieved_context:
        return {
            "answerable": False,
            "evidence_strength": "INSUFFICIENT",
            "reason": "No relevant clauses were retrieved from the selected document(s).",
            "abstention_answer": ABSTENTION_MESSAGE,
        }

    # 3. Broad overview queries with representative clauses are answerable
    if is_broad_overview:
        return {
            "answerable": True,
            "evidence_strength": "STRONG" if len(retrieved_context) >= 3 else "PARTIAL",
            "reason": "Representative clauses retrieved for document overview.",
        }

    # 4. Compute retrieval agreement & relevance signals across top items
    primary_items = [c for c in retrieved_context if not c.get("_context_role")]
    if not primary_items:
        primary_items = retrieved_context

    max_score = max(float(c.get("_retrieval_score", 0.0)) for c in primary_items)
    max_matched_terms = max(int((c.get("_retrieval_signals") or {}).get("matched_terms", 0)) for c in primary_items)
    max_coverage = max(float((c.get("_retrieval_signals") or {}).get("query_coverage", 0.0)) for c in primary_items)
    min_distance = min(
        (
            float((c.get("_retrieval_signals") or {}).get("distance"))
            for c in primary_items
            if (c.get("_retrieval_signals") or {}).get("distance") is not None
        ),
        default=4.0,
    )
    any_explicit_ref = any(bool((c.get("_retrieval_signals") or {}).get("explicit_reference")) for c in primary_items)

    # Check if retrieval has at least one meaningful signal
    strong_semantic = min_distance <= 0.85
    has_lexical_evidence = max_matched_terms >= 1 and (max_coverage >= 0.25 or max_score >= 0.22)
    q_toks = set(_tokens(query, include_numbers=True))
    ctx_all_toks = set()
    for item in primary_items:
        ctx_all_toks.update(_tokens(str(item.get("text") or ""), include_numbers=True))
        ctx_all_toks.update(_tokens(str(item.get("section") or ""), include_numbers=False))

    if not (any_explicit_ref or strong_semantic or has_lexical_evidence):
        # Also allow if query tokens appear directly in retrieved text (e.g. legacy vector path without _retrieval_signals)
        direct_overlap = len(q_toks & ctx_all_toks)
        if direct_overlap == 0:
            return {
                "answerable": False,
                "evidence_strength": "INSUFFICIENT",
                "reason": "Retrieved clauses have insufficient lexical or semantic overlap with the question.",
                "abstention_answer": ABSTENTION_MESSAGE,
            }

    # 4b. Broad document-wide Mode B comparisons evaluate complete documents directly
    align_cov = (alignment or {}).get("coverage") or {}
    if mode == "mode_b_inter_doc" and align_cov.get("comparison_mode") == "bounded_document_wide":
        if align_cov.get("relevant_clauses_identified", 0) > 0:
            strength = "STRONG" if (align_cov.get("complete_document_a_examined") and align_cov.get("complete_document_b_examined")) else "PARTIAL"
            return {
                "answerable": True,
                "evidence_strength": strength,
                "reason": align_cov.get("verification_scope") or "Bounded document-wide comparison completed.",
            }

    # Check if specific non-generic subject terms in the query (e.g. "dental", "implant", "crypto")
    # are missing or only loosely matched in retrieved clauses when semantic distance is not strongly matched.
    ref_tokens = set()
    for ref in explicit_refs:
        ref_tokens.update(_tokens(ref, include_numbers=False))
    doc_identity_toks = set()
    for sd in (scoped_docs or []):
        doc_identity_toks.update(_tokens(" ".join(str(sd.get(k) or "") for k in ("doc_id", "filename", "title")), include_numbers=False))
        for w in ("motor", "health", "travel", "accident", "starcare", "irdai", "master", "regulation", "regulations", "pair", "version", "v1", "v2"):
            doc_identity_toks.add(w)
    specific_q_toks = {
        t for t in q_toks
        if t not in _GENERIC_INSURANCE_TERMS and t not in ref_tokens and t not in doc_identity_toks and not t.isdigit()
    }
    if specific_q_toks and not any_explicit_ref and min_distance > 0.7:
        try:
            from services.hybrid_retrieval import _expand_query_terms
        except ImportError:
            from backend.services.hybrid_retrieval import _expand_query_terms
        matched_specific = 0
        for stok in specific_q_toks:
            syns = set(_expand_query_terms([stok]).keys())
            if syns & ctx_all_toks:
                matched_specific += 1
        coverage_ratio = matched_specific / len(specific_q_toks)
        if matched_specific == 0 or (len(specific_q_toks) >= 2 and coverage_ratio < 0.5):
            return {
                "answerable": False,
                "evidence_strength": "INSUFFICIENT",
                "reason": (
                    f"Retrieved clauses do not sufficiently cover the specific subject term(s): "
                    f"{', '.join(sorted(specific_q_toks))}."
                ),
                "abstention_answer": ABSTENTION_MESSAGE,
            }

    # 5. Mode B check: ensure evidence is not completely absent from both docs (and distinguish verified absence from incomplete retrieval)
    if mode == "mode_b_inter_doc" and scoped_docs and len(scoped_docs) >= 2:
        doc_ids_in_ctx = {str(c.get("doc_id") or "") for c in primary_items}
        expected_doc_ids = [str(d["doc_id"]) for d in scoped_docs[:2]]
        missing_docs = [did for did in expected_doc_ids if did not in doc_ids_in_ctx]
        if len(missing_docs) == len(expected_doc_ids):
            return {
                "answerable": False,
                "evidence_strength": "INSUFFICIENT",
                "reason": "Neither selected document returned relevant supporting clauses.",
                "abstention_answer": ABSTENTION_MESSAGE,
            }
        if missing_docs:
            cov = (alignment or {}).get("coverage") or {}
            a_id, b_id = expected_doc_ids[0], expected_doc_ids[1]
            verified_absent_docs = []
            unverified_missing_docs = []
            for did in missing_docs:
                is_verified = (
                    (did == a_id and cov.get("complete_document_a_examined"))
                    or (did == b_id and cov.get("complete_document_b_examined"))
                )
                if is_verified:
                    verified_absent_docs.append(did)
                else:
                    unverified_missing_docs.append(did)
            if verified_absent_docs and not unverified_missing_docs:
                return {
                    "answerable": True,
                    "evidence_strength": "STRONG",
                    "reason": (
                        f"Relevant clauses were retrieved for one document; all applicable clauses in "
                        f"{', '.join(verified_absent_docs)} were examined and no equivalent provision was found."
                    ),
                    "missing_doc_ids": missing_docs,
                    "verified_absent_doc_ids": verified_absent_docs,
                }
            return {
                "answerable": True,
                "evidence_strength": "PARTIAL",
                "reason": (
                    f"Relevant clauses were retrieved for one document, while no matching clause was retrieved in "
                    f"{', '.join(missing_docs)} (absence not verified without complete document evaluation)."
                ),
                "missing_doc_ids": missing_docs,
                "verified_absent_doc_ids": verified_absent_docs,
            }

    # 6. Numeric value check: if user asks specifically for a numerical limit/amount/deadline, verify numbers exist in context
    if asks_numeric:
        stripped_ctx_lines = [
            re.sub(r"^\s*\d+(?:\.\d+)*\b", "", str(c.get("text") or ""))
            for c in retrieved_context
        ]
        all_ctx_text = " ".join(stripped_ctx_lines)
        ctx_quantities = extract_quantities(all_ctx_text)
        has_digits = bool(re.search(r"\b\d+(?:\.\d+)?\b", normalize_number_words(all_ctx_text)))
        asks_currency = bool(re.search(r"\b(?:rupees?|inr|rs\.?|usd|dollars?|amount|sum\s+insured|fee|cost|monetary)\b|\$", query, re.I))
        asks_percent = bool(re.search(r"\b(?:percent|percentage)\b|%", query, re.I))
        asks_duration = bool(re.search(r"\b(?:hours?|days?|weeks?|months?|years?|waiting\s+period|grace\s+period|deadline|turnaround)\b", query, re.I))

        missing_requested_unit = False
        if asks_currency and not any(q["unit"] == "currency" for q in ctx_quantities):
            missing_requested_unit = True
        elif asks_percent and not any(q["unit"] == "%" for q in ctx_quantities):
            missing_requested_unit = True
        elif asks_duration and not any(q["unit"] in {"hour", "day", "week", "month", "year"} for q in ctx_quantities):
            missing_requested_unit = True

        if (not ctx_quantities and not has_digits) or missing_requested_unit:
            return {
                "answerable": False,
                "evidence_strength": "INSUFFICIENT",
                "reason": "The question asks for a numerical threshold, limit, or period, which is absent from the retrieved clauses.",
                "abstention_answer": (
                    f"{ABSTENTION_MESSAGE} The retrieved clauses do not specify the requested numerical value or limit."
                ),
            }

    # 7. Contradiction / ambiguity check in Mode B or Mode A
    if alignment and any(p["analysis"]["label"] == "CONTRADICTION" for p in alignment.get("aligned_pairs", [])):
        strength = "STRONG" if max_coverage >= 0.4 or strong_semantic else "PARTIAL"
        return {
            "answerable": True,
            "evidence_strength": strength,
            "reason": "Evidence supports comparison with detected contradiction(s).",
        }

    strength = "STRONG" if (any_explicit_ref or strong_semantic or max_coverage >= 0.45) else "PARTIAL"
    return {
        "answerable": True,
        "evidence_strength": strength,
        "reason": "Sufficient supporting clauses retrieved.",
    }


def validate_response_grounding(
    answer_text: str,
    retrieved_context: List[Dict[str, Any]],
    scoped_docs: Optional[List[Dict[str, Any]]] = None,
    all_valid_clause_ids: Optional[Sequence[str]] = None,
    require_numeric_grounding: bool = True,
) -> Dict[str, Any]:
    """Validate citations and numerical values in the generated answer against retrieved clauses."""
    text = (answer_text or "").strip()
    if not text:
        return {
            "valid": False,
            "answer": ABSTENTION_MESSAGE,
            "ungrounded_citations": [],
            "ungrounded_numbers": [],
            "evidence_strength": "INSUFFICIENT",
        }

    ctx_text = "\n".join(str(c.get("text") or "") for c in retrieved_context)
    ctx_norm_num = normalize_number_words(ctx_text)
    valid_ids = {str(c.get("id") or c.get("clause_id") or "") for c in retrieved_context if (c.get("id") or c.get("clause_id"))}
    if all_valid_clause_ids:
        valid_ids.update(str(cid) for cid in all_valid_clause_ids if cid)

    # 1. Citation check
    cited_refs = extract_explicit_clause_refs(text)
    ungrounded_citations = [
        ref for ref in cited_refs
        if not any(_clause_id_matches(vid, ref) for vid in valid_ids)
    ]

    # 2. Numerical grounding check (quantities, currency, percentages)
    ans_quantities = extract_quantities(text)
    ctx_quantities = extract_quantities(ctx_text)
    ctx_numbers_raw = set(re.findall(r"\b\d[\d,]*(?:\.\d+)?\b", ctx_norm_num))
    ctx_numbers_clean = {n.replace(",", "") for n in ctx_numbers_raw}

    # Ignore numbers that are literally clause IDs or version numbers (e.g., v1, v2, Clause 2.1)
    clause_id_tokens = set()
    for vid in valid_ids:
        clause_id_tokens.update(re.findall(r"\d+(?:\.\d+)?", vid))

    ungrounded_numbers: List[str] = []
    if require_numeric_grounding:
        for q in ans_quantities:
            val_str = str(int(q["value"])) if q["value"].is_integer() else str(q["value"])
            if val_str in clause_id_tokens:
                continue
            matched = any(
                abs(cq["value"] - q["value"]) < 1e-6 and cq["unit"] == q["unit"]
                for cq in ctx_quantities
            )
            if not matched and val_str not in ctx_numbers_clean:
                ungrounded_numbers.append(q["raw"])

    # 3. Check if answer already abstained
    already_abstained = bool(re.search(
        r"couldn't find sufficient|could not find sufficient|not mentioned|does not specify|not contain|insufficient.*information",
        text,
        re.IGNORECASE,
    ))

    if (ungrounded_citations or ungrounded_numbers) and not already_abstained:
        notes = []
        if ungrounded_citations:
            notes.append(f"unverified clause reference(s): {', '.join(ungrounded_citations)}")
        if ungrounded_numbers:
            notes.append(f"unverified numerical value(s): {', '.join(ungrounded_numbers)}")
        # If there are ungrounded numbers AND no grounded quantities when answer asserts numeric facts, or fabricated citations:
        if ungrounded_numbers and not ctx_quantities:
            return {
                "valid": False,
                "answer": f"{ABSTENTION_MESSAGE} (Blocked ungrounded numerical claim: {', '.join(ungrounded_numbers)}.)",
                "ungrounded_citations": ungrounded_citations,
                "ungrounded_numbers": ungrounded_numbers,
                "evidence_strength": "INSUFFICIENT",
            }
        # Otherwise append explicit verification notice so unverified claims are never presented silently
        text = text + "\n\n[Grounding Verification Note: " + "; ".join(notes) + " — verify against the cited source clauses.]"
        return {
            "valid": False,
            "answer": text,
            "ungrounded_citations": ungrounded_citations,
            "ungrounded_numbers": ungrounded_numbers,
            "evidence_strength": "PARTIAL",
        }

    return {
        "valid": True,
        "answer": text,
        "ungrounded_citations": ungrounded_citations,
        "ungrounded_numbers": ungrounded_numbers,
        "evidence_strength": "INSUFFICIENT" if already_abstained else None,
    }
