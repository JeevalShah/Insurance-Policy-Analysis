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
OUTCOME_UNEVALUATED = "UNEVALUATED"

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

_SUMMARY_REQUEST = r"(?:give|provide)\s+(?:me\s+)?(?:an?\s+)?(?:(?:short|brief|quick)\s+)?(?:summary|sumamry|overview)"
_BROAD_OVERVIEW_RE = re.compile(
    r"^(?:please\s+)?(?:"
    r"(?:summari[sz]e|give\s+(?:me\s+)?(?:a\s+)?summary\s+of|provide\s+(?:an?\s+)?overview\s+of)\s+"
    r"(?:the\s+|this\s+|selected\s+)?(?:policy|document|file|circular|regulation|contract)"
    r"|what(?:\s+(?:is|does)|['’]s)\s+(?:(?:the|this|selected)\s+)*(?:policy|document|file|circular|regulation|amendment)\s+"
    r"(?:about|talking\s+about|cover|contain|say|describe|discuss)"
    rf"(?:[\s?.,!;]+(?:and\s+)?(?:please\s+)?(?:{_SUMMARY_REQUEST}|summari[sz]e)(?:\s+it)?)?"
    r"|(?:summari[sz]e|give\s+(?:me\s+)?(?:a\s+)?summary\s+of|provide\s+(?:an?\s+)?overview\s+of)\s+"
    r"(?:(?:all|both)(?:\s+of)?\s+)?(?:(?:the|these|selected)\s+)*(?:policies|documents|files|regulations|contracts)"
    r"|what\s+do\s+(?:(?:all|both|the|these|selected)\s+)+(?:policies|documents|files|regulations|contracts)\s+(?:cover|contain|say|describe|discuss)"
    rf"|(?:{_SUMMARY_REQUEST}|summari[sz]e)(?:\s+it)?"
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
    "across", "these", "those", "both", "all", "selected", "combined", "together",
    "overall", "collectively", "consolidate", "consolidated", "synthesize", "synthesise",
    "policies", "documents", "deadlines", "step", "steps", "process", "procedure",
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
            asks_comply = bool(re.search(r"\b(?:comply|complies|compliance|conformance|align(?:ed|s|ment)?)\b", q, re.I))
            mentions_single_selected = sum(
                1 for d in selected
                if (
                    re.search(r"\b(?:travel|motor|health|personal\s+accident|regulatory|regulation)\b", q, re.I)
                    and any(
                        tok in (f"{d.get('filename', '')} {d.get('title', '')} {d.get('doc_type', '')}").casefold()
                        for tok in re.findall(r"\b(?:travel|motor|health|personal|accident|regulatory|regulation)\b", q, re.I)
                    )
                )
            )
            asks_doc_provision = bool(re.search(r"\b(?:does|whether)\s+the\s+.+\b(?:provide|cover|include|allow|require)\b", q, re.I))
            if is_comparison or asks_regulatory or asks_comply or (mentions_single_selected >= 1 and asks_doc_provision):
                mode = "mode_b_inter_doc"
            else:
                mode = "mode_a_multi_doc"
        elif len(selected) == 1 or len(unique_doc_ids) == 1:
            mode = "mode_a_single_doc"
        else:
            mode = "mode_a_multi_doc"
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


_DEFINITION_HEADING_RE = re.compile(
    r"^\s*(?:clause\s+|section\s+|regulation\s+)?(?:\d+(?:\.\d+)*[.:)\-\s]+)?definitions?\b",
    re.IGNORECASE,
)
_SCOPE_PREAMBLE_HEADING_RE = re.compile(
    r"^\s*(?:clause\s+|section\s+|regulation\s+)?(?:\d+(?:\.\d+)*[.:)\-\s]+)?"
    r"(?:short\s+title(?:\s+and\s+commencement)?|application|commencement|preamble|interpretation)\b",
    re.IGNORECASE,
)
_MANDATORY_OBLIGATION_RE = re.compile(
    r"\b(?:shall\s+not|must\s+not|may\s+not|shall|must|is\s+required\s+to|are\s+required\s+to)\b",
    re.IGNORECASE,
)
_PERMISSIVE_PROVISION_RE = re.compile(
    r"\b(?:may(?!\s+not)|optional|where\s+(?:[a-z\-]+\s+){0,4}(?:offered|included|applicable))\b",
    re.IGNORECASE,
)


def classify_provision_role(clause: Any) -> str:
    """Classify a clause as mandatory_operative, permissive_operative, definition, scope_or_preamble, or structural_metadata."""
    cid = _clause_id_of(clause)
    cid_cf = cid.casefold()
    text = str(_get(clause, "text") or "").strip()
    sec = str(_get(clause, "section") or "").strip()
    first_line = text.splitlines()[0].strip() if text else ""

    if cid_cf == "preamble" or cid_cf.startswith("annexure:") or cid_cf.startswith("schedule"):
        return "structural_metadata"
    if _DEFINITION_HEADING_RE.match(first_line) or (is_definition_clause(text, sec) and "unless the context otherwise requires" in text.casefold()):
        return "definition"
    if _SCOPE_PREAMBLE_HEADING_RE.match(first_line):
        return "scope_or_preamble"
    if _STRUCTURAL_META_HEADINGS_RE.match(first_line):
        return "structural_metadata"
    if _MANDATORY_OBLIGATION_RE.search(text):
        return "mandatory_operative"
    if _PERMISSIVE_PROVISION_RE.search(text):
        return "permissive_operative"
    return "mandatory_operative"


def is_structural_clause(clause: Any) -> bool:
    """Return True for non-operative document headers, preambles, scope/commencement, definitions, or metadata."""
    return classify_provision_role(clause) in {"definition", "scope_or_preamble", "structural_metadata"}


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


def _unstemmed_meaningful_terms(text: str, title: str = "") -> List[str]:
    """Extract clean, unstemmed English content words (never truncated stems) for human-readable explanations."""
    raw = re.findall(r"[A-Za-z][A-Za-z\-]{2,}", f"{title} {text}".casefold())
    seen = set()
    cleaned: List[str] = []
    generic = _BOILERPLATE_SUBJECT_STOPWORDS | {
        "the", "and", "for", "with", "that", "this", "from", "into", "where",
        "when", "which", "such", "other", "than", "also", "more", "most",
        "each", "every", "same", "related", "general", "stated", "based",
        "time", "date", "period", "days", "hours", "months", "years", "working",
        "calendar", "eligible", "covered", "cover", "covering",
    }
    for word in raw:
        w = word.strip("-")
        if len(w) <= 3 or w in generic:
            continue
        if w not in seen:
            seen.add(w)
            cleaned.append(w)
    return cleaned


def _extract_clean_clause_body(clause: Any) -> str:
    text = str(_get(clause, "text") or "").strip()
    cid = _clause_id_of(clause)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    if len(lines) > 1:
        body = " ".join(lines[1:])
    else:
        body = lines[0]
        if cid:
            body = re.sub(
                rf"^(?:clause\s+|section\s+|regulation\s+|rule\s+)?{re.escape(cid)}[\s:.\-\)]+",
                "",
                body,
                flags=re.IGNORECASE,
            ).strip()
    return " ".join(body.split())


def resolve_comparison_intent(
    doc_a_meta: Optional[Dict[str, Any]],
    doc_b_meta: Optional[Dict[str, Any]],
    query: str = "",
) -> Dict[str, Any]:
    """Determine comparison direction: regulatory_to_policy vs symmetric_doc_comparison."""
    meta_a = doc_a_meta or {}
    meta_b = doc_b_meta or {}
    type_a = str(meta_a.get("doc_type") or "policy").strip().casefold()
    type_b = str(meta_b.get("doc_type") or "policy").strip().casefold()

    def _looks_regulatory(meta: Dict[str, Any], dtype: str) -> bool:
        if dtype == "regulatory":
            return True
        name = " ".join(str(meta.get(k) or "") for k in ("filename", "title", "doc_id")).casefold()
        return any(tok in name for tok in ("regulation", "master_reg", "irdai", "statutory", "circular_master"))

    reg_a = _looks_regulatory(meta_a, type_a)
    reg_b = _looks_regulatory(meta_b, type_b)

    name_a = str(meta_a.get("filename") or meta_a.get("title") or meta_a.get("doc_id") or "Document A")
    name_b = str(meta_b.get("filename") or meta_b.get("title") or meta_b.get("doc_id") or "Document B")

    q = (query or "").strip()
    asks_compliance_direction = bool(re.search(
        r"\b(?:comply|complies|compliant|compliance|violat\w*|conform\w*|authoritative|gap|gaps)\b",
        q,
        re.IGNORECASE,
    ))
    explicit_against = bool(re.search(r"\b(?:against|with\s+respect\s+to|under)\b", q, re.IGNORECASE))

    if reg_a and not reg_b:
        return {
            "intent": "regulatory_to_policy",
            "authoritative_side": "a",
            "evaluated_side": "b",
            "authoritative_doc": name_a,
            "evaluated_doc": name_b,
            "clarification_needed": False,
            "clarification_message": None,
        }
    if reg_b and not reg_a:
        return {
            "intent": "regulatory_to_policy",
            "authoritative_side": "b",
            "evaluated_side": "a",
            "authoritative_doc": name_b,
            "evaluated_doc": name_a,
            "clarification_needed": False,
            "clarification_message": None,
        }
    if asks_compliance_direction and not explicit_against and not (reg_a or reg_b):
        return {
            "intent": "ambiguous_direction",
            "authoritative_side": None,
            "evaluated_side": None,
            "authoritative_doc": None,
            "evaluated_doc": None,
            "clarification_needed": True,
            "clarification_message": (
                f"Both selected documents ({name_a} and {name_b}) appear to be of the same type ({type_a}). "
                f"Please clarify whether you want a symmetric comparison or which document should serve as the "
                f"authoritative baseline."
            ),
        }
    return {
        "intent": "symmetric_doc_comparison",
        "authoritative_side": None,
        "evaluated_side": None,
        "authoritative_doc": None,
        "evaluated_doc": None,
        "clarification_needed": False,
        "clarification_message": None,
    }


def _extract_obligation_summary(text: str) -> List[str]:
    obligations: List[str] = []
    for m in re.finditer(r"([^.!?]*\b(?:shall\s+not|must\s+not|may\s+not|shall|must|should|required\s+to|will|covers?|may)\b[^.!?]*)", text or "", re.I):
        snippet = " ".join(m.group(1).split())
        if snippet and snippet not in obligations:
            obligations.append(snippet[:200])
    return obligations[:3]


def _build_substantive_pair_explanation(
    clause_a: Dict[str, Any],
    clause_b: Dict[str, Any],
    label: str,
    outcome: str,
    num_diffs: List[str],
    contradiction_reasons: List[str],
    cond_diff: List[str],
    name_a: str = "Document A",
    name_b: str = "Document B",
) -> Tuple[str, List[str]]:
    """Build concise, plain-English, text-grounded comparison explanations (zero raw stems)."""
    cid_a = _clause_id_of(clause_a) or "?"
    cid_b = _clause_id_of(clause_b) or "?"
    title_a = _extract_clause_title(clause_a) or f"Clause {cid_a}"
    title_b = _extract_clause_title(clause_b) or f"Clause {cid_b}"
    body_a = _extract_clean_clause_body(clause_a)
    body_b = _extract_clean_clause_body(clause_b)
    ob_a = (_extract_obligation_summary(body_a) or [body_a[:170]])[0].rstrip(".")
    ob_b = (_extract_obligation_summary(body_b) or [body_b[:170]])[0].rstrip(".")

    differences: List[str] = []
    if contradiction_reasons:
        differences.extend(contradiction_reasons)
    if num_diffs:
        differences.append(
            f"Numerical threshold or deadline difference between {name_a} Clause {cid_a} and "
            f"{name_b} Clause {cid_b}: {'; '.join(num_diffs)}."
        )
    if cond_diff:
        differences.append(
            f"Different qualifying conditions or exceptions apply ({', '.join(cond_diff[:4])})."
        )

    words_a = _unstemmed_meaningful_terms(body_a, title_a)
    words_b = _unstemmed_meaningful_terms(body_b, title_b)
    roots_a = {_normalize_token(w) or w for w in words_a}
    roots_b = {_normalize_token(w) or w for w in words_b}
    extra_a = [w for w in words_a if (_normalize_token(w) or w) not in roots_b][:5]
    extra_b = [w for w in words_b if (_normalize_token(w) or w) not in roots_a][:5]

    if label == "EQUIVALENT":
        summary = f"{name_a} Clause {cid_a} ({title_a}) and {name_b} Clause {cid_b} ({title_b}) state substantively equivalent requirements."
    elif label == "WORDING_DIFF_NO_MATERIAL_CHANGE":
        summary = (
            f"{name_a} Clause {cid_a} ({title_a}) and {name_b} Clause {cid_b} ({title_b}) align materially "
            f"with minor differences in phrasing."
        )
    elif label == "CONTRADICTION":
        summary = (
            f"{name_a} Clause {cid_a} ({title_a}) states: \"{ob_a}\". {name_b} Clause {cid_b} ({title_b}) "
            f"states: \"{ob_b}\". Conflict: {' '.join(contradiction_reasons)}"
            + (f" Numerical discrepancy: {'; '.join(num_diffs)}." if num_diffs else "")
        )
    elif label == "NUMERICAL_OR_DEADLINE_DIFF":
        summary = (
            f"Both {name_a} Clause {cid_a} ({title_a}) and {name_b} Clause {cid_b} ({title_b}) govern the same topic "
            f"but specify different numerical values or deadlines ({'; '.join(num_diffs)})."
        )
    elif label in ("PARTIAL_COVERAGE", "DIFFERENT_CONDITIONS"):
        detail_parts: List[str] = []
        if extra_a:
            detail_parts.append(
                f"{name_a} Clause {cid_a} addresses additional elements ({', '.join(extra_a)}) not explicitly stated in {name_b} Clause {cid_b}"
            )
        if extra_b:
            detail_parts.append(
                f"{name_b} Clause {cid_b} specifies additional terms ({', '.join(extra_b)}) not stated in {name_a} Clause {cid_a}"
            )
        if detail_parts and not differences:
            differences.append("; ".join(detail_parts) + ".")
        elif detail_parts:
            differences.append(detail_parts[0] + ".")
        summary = (
            f"{name_a} Clause {cid_a} ({title_a}) states: \"{ob_a}\". "
            f"{name_b} Clause {cid_b} ({title_b}) states: \"{ob_b}\". "
            f"This indicates partial coverage or differing scope, subject to verification of any cross-referenced clauses."
        )
    elif outcome == OUTCOME_INSUFFICIENT_EVIDENCE:
        summary = (
            f"Weak or ambiguous textual overlap between {name_a} Clause {cid_a} ({title_a}) and "
            f"{name_b} Clause {cid_b} ({title_b}); cannot confirm compliance or equivalence without verification."
        )
    else:
        summary = f"{name_a} Clause {cid_a} and {name_b} Clause {cid_b} address distinct provisions."

    return summary, differences


def analyze_cross_document_pair(
    clause_a: Dict[str, Any],
    clause_b: Dict[str, Any],
    dom_a: str = "",
    dom_b: str = "",
    name_a: str = "Document A",
    name_b: str = "Document B",
) -> Dict[str, Any]:
    """Classify semantic/obligational comparison outcome separately from retrieval similarity."""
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
                    diff_entry = f"{qa['raw']} vs {qb['raw']}"
                    if diff_entry not in num_diffs:
                        num_diffs.append(diff_entry)

    # 1. Candidate similarity (nomination signal only)
    candidate_sim = _pair_similarity(
        text_a,
        text_b,
        str(_get(clause_a, "section") or ""),
        str(_get(clause_b, "section") or ""),
        title_a=title_a,
        title_b=title_b,
        dom_a=dom_a,
        dom_b=dom_b,
    )

    # 2. Independent semantic relevance check over clause contents
    subj_a = _subject_tokens(text_a, title_a)
    subj_b = _subject_tokens(text_b, title_b)
    shared_concepts = sorted(subj_a & subj_b)
    t_toks_a = _subject_tokens("", title_a) if title_a else set()
    t_toks_b = _subject_tokens("", title_b) if title_b else set()
    shared_title_concepts = sorted(t_toks_a & t_toks_b)
    same_specific_domain = bool(dom_a in _PRODUCT_DOMAINS and dom_a == dom_b)
    cross_domain_conflict = bool(dom_a in _PRODUCT_DOMAINS and dom_b in _PRODUCT_DOMAINS and dom_a != dom_b)

    is_semantically_relevant = (
        not cross_domain_conflict
        and (
            len(shared_title_concepts) >= 1
            or len(shared_concepts) >= 2
            or (same_specific_domain and len(shared_concepts) >= 1 and candidate_sim >= 0.25)
        )
        and (candidate_sim >= 0.22 or len(shared_title_concepts) >= 1)
    )

    if cross_domain_conflict:
        relevance_reason = f"Distinct product domains ({dom_a} vs {dom_b})."
    elif is_semantically_relevant:
        unstemmed_shared = [
            w for w in _unstemmed_meaningful_terms(text_a, title_a)
            if (_normalize_token(w) or w) in set(shared_concepts)
        ]
        concept_preview = ", ".join(unstemmed_shared[:5]) if unstemmed_shared else "shared subject matter"
        relevance_reason = f"Both clauses address overlapping domain/subject matter ({concept_preview})."
    else:
        relevance_reason = "Insufficient shared domain concepts between the two clauses."

    # 3. Evidence-supported classification from actual clause text (decoupled from candidate_sim alone)
    neg_a = bool(_NEGATIVE_MANDATE.search(text_a))
    neg_b = bool(_NEGATIVE_MANDATE.search(text_b))
    pos_a = bool(_POSITIVE_MANDATE.search(text_a))
    pos_b = bool(_POSITIVE_MANDATE.search(text_b))
    if is_semantically_relevant and ((neg_a and pos_b) or (neg_b and pos_a)):
        contradiction_reasons.append("Opposing positive and negative obligations/exclusions on the same subject.")

    cond_a = sorted({m.group(0).casefold() for m in _CONDITION_MARKER_RE.finditer(text_a)})
    cond_b = sorted({m.group(0).casefold() for m in _CONDITION_MARKER_RE.finditer(text_b)})
    cond_diff = sorted(set(cond_a) ^ set(cond_b))

    obligations_a = _extract_obligation_summary(text_a)
    obligations_b = _extract_obligation_summary(text_b)

    norm_a = " ".join(_tokens(text_a, include_numbers=True))
    norm_b = " ".join(_tokens(text_b, include_numbers=True))
    words_a = _unstemmed_meaningful_terms(text_a, title_a)
    words_b = _unstemmed_meaningful_terms(text_b, title_b)
    roots_a = {_normalize_token(w) or w for w in words_a}
    roots_b = {_normalize_token(w) or w for w in words_b}
    material_scope_gap = (
        len(roots_a - roots_b) >= 4
        or len(roots_b - roots_a) >= 4
        or (len(obligations_a) != len(obligations_b) and candidate_sim < 0.75)
    )

    if not is_semantically_relevant:
        if 0.17 <= candidate_sim < 0.25:
            label = "INSUFFICIENT_EVIDENCE"
            outcome = OUTCOME_INSUFFICIENT_EVIDENCE
        else:
            label = "UNRELATED"
            outcome = OUTCOME_NO_MATCH_FOUND
    elif contradiction_reasons:
        label = "CONTRADICTION"
        outcome = OUTCOME_PARTIAL_MATCH
    elif num_diffs:
        label = "NUMERICAL_OR_DEADLINE_DIFF"
        outcome = OUTCOME_PARTIAL_MATCH
    elif norm_a == norm_b:
        label = "EQUIVALENT"
        outcome = OUTCOME_MATCHED
    elif cond_diff or material_scope_gap or candidate_sim < 0.68:
        label = "DIFFERENT_CONDITIONS" if (cond_diff and not material_scope_gap) else "PARTIAL_COVERAGE"
        outcome = OUTCOME_PARTIAL_MATCH
    else:
        label = "WORDING_DIFF_NO_MATERIAL_CHANGE"
        outcome = OUTCOME_MATCHED

    summary, substantive_differences = _build_substantive_pair_explanation(
        clause_a,
        clause_b,
        label=label,
        outcome=outcome,
        num_diffs=num_diffs,
        contradiction_reasons=contradiction_reasons,
        cond_diff=cond_diff,
        name_a=name_a,
        name_b=name_b,
    )

    return {
        "label": label,
        "outcome": outcome,
        "similarity": round(candidate_sim, 3),
        "retrieval_similarity": round(candidate_sim, 3),
        "semantic_relevance": {
            "relevant": is_semantically_relevant,
            "reason": relevance_reason,
            "shared_concept_count": len(shared_concepts),
        },
        "classification_basis": f"{relevance_reason} Classified as {outcome} ({label}) from clause obligations, conditions, and quantities.",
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
    direction_info = resolve_comparison_intent(doc_a_meta, doc_b_meta, query=query)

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

    # Annotate applicability and domain for full docs, eval sets & verification pools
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
            enriched["_provision_role"] = classify_provision_role(item)
            enriched["_applicable"] = is_app
            enriched["_applicability_reason"] = app_reason
            if is_app:
                applicable.append(enriched)
            else:
                enriched["_comparison_outcome"] = OUTCOME_NOT_APPLICABLE
                not_applicable.append(enriched)
        return applicable, not_applicable

    app_full_a, not_app_full_a = _annotate(full_a, doc_a_domain, doc_b_domain, doc_a_type, range_map_a)
    app_full_b, not_app_full_b = _annotate(full_b, doc_b_domain, doc_a_domain, doc_b_type, range_map_b)
    app_eval_a, not_app_a = _annotate(eval_a, doc_a_domain, doc_b_domain, doc_a_type, range_map_a)
    app_eval_b, not_app_b = _annotate(eval_b, doc_b_domain, doc_a_domain, doc_b_type, range_map_b)
    app_pool_a, _ = _annotate(pool_a, doc_a_domain, doc_b_domain, doc_a_type, range_map_a)
    app_pool_b, _ = _annotate(pool_b, doc_b_domain, doc_a_domain, doc_b_type, range_map_b)

    # In topic mode with counterpart verification, ensure any applicable counterpart clause in pool_b/pool_a
    # is checked before declaring an item absent.
    search_b = app_pool_b if has_full_b else app_eval_b
    search_a = app_pool_a if has_full_a else app_eval_a

    # Score candidate pairs sorted by similarity descending so candidate selection nominates strong & wording-variant pairs,
    # while analyze_cross_document_pair determines final semantic relevance and classification independently of raw score.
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
            if sim >= 0.22:
                candidate_pairs.append((sim, idx_a, idx_b, ca, cb))

    candidate_pairs.sort(key=lambda row: -row[0])
    used_a = set()
    used_b_ids = set()
    pairs: List[Dict[str, Any]] = []

    for sim, idx_a, idx_b, ca, cb in candidate_pairs:
        cb_key = str(cb.get("id") or cb.get("clause_id") or idx_b).casefold()
        if idx_a in used_a or cb_key in used_b_ids:
            continue
        analysis = analyze_cross_document_pair(
            ca, cb, dom_a=ca.get("_domain", ""), dom_b=cb.get("_domain", ""), name_a=name_a, name_b=name_b
        )
        if analysis["outcome"] in (OUTCOME_MATCHED, OUTCOME_PARTIAL_MATCH):
            used_a.add(idx_a)
            used_b_ids.add(cb_key)
            pairs.append({
                "clause_a": ca,
                "clause_b": cb,
                "analysis": analysis,
                "outcome": analysis["outcome"],
            })

    # Reverse verification pass for remaining clauses in app_eval_b against full pool_a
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
            if sim >= 0.22:
                extra_pairs_from_b.append((sim, idx_a, idx_b, ca, cb))

    extra_pairs_from_b.sort(key=lambda row: -row[0])
    for sim, idx_a, idx_b, ca, cb in extra_pairs_from_b:
        ca_key = str(ca.get("id") or ca.get("clause_id") or idx_a).casefold()
        cb_key = str(cb.get("id") or cb.get("clause_id") or idx_b).casefold()
        if ca_key in matched_a_ids or cb_key in used_b_ids:
            continue
        analysis = analyze_cross_document_pair(
            ca, cb, dom_a=ca.get("_domain", ""), dom_b=cb.get("_domain", ""), name_a=name_a, name_b=name_b
        )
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
                f"Weak textual overlap ({round(best_sim, 3)}) under incomplete retrieval prevents "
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
                f"Weak textual overlap ({round(best_sim, 3)}) under incomplete retrieval prevents "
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

    # Unified machine-readable comparison_results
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
            "retrieval_similarity": an["retrieval_similarity"],
            "semantic_relevance": an["semantic_relevance"],
            "classification_basis": an["classification_basis"],
            "numerical_differences": an.get("numerical_differences", []),
            "contradiction_reasons": an.get("contradiction_reasons", []),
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
        is_pol_extra = (
            direction_info["intent"] == "regulatory_to_policy"
            and direction_info["evaluated_side"] == "a"
        )
        comparison_results.append({
            "outcome": ca["_comparison_outcome"],
            "relationship": "POLICY_ADDITIONAL_PROVISION" if is_pol_extra else ca["_comparison_outcome"],
            "source_doc": name_a,
            "source_doc_id": ca.get("doc_id"),
            "source_clause_id": ca.get("id"),
            "source_domain": ca.get("_domain"),
            "counterpart_doc": name_b,
            "counterpart_doc_id": (doc_b_meta or {}).get("doc_id"),
            "counterpart_clause_id": None,
            "policy_additional_only": is_pol_extra,
            "verification_scope": ca.get("_verification_scope"),
            "summary": ca.get("_absence_reason"),
        })

    for cb in only_b:
        is_pol_extra = (
            direction_info["intent"] == "regulatory_to_policy"
            and direction_info["evaluated_side"] == "b"
        )
        comparison_results.append({
            "outcome": cb["_comparison_outcome"],
            "relationship": "POLICY_ADDITIONAL_PROVISION" if is_pol_extra else cb["_comparison_outcome"],
            "source_doc": name_b,
            "source_doc_id": cb.get("doc_id"),
            "source_clause_id": cb.get("id"),
            "source_domain": cb.get("_domain"),
            "counterpart_doc": name_a,
            "counterpart_doc_id": (doc_a_meta or {}).get("doc_id"),
            "counterpart_clause_id": None,
            "policy_additional_only": is_pol_extra,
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
            "provision_role": na.get("_provision_role"),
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
            "provision_role": nb.get("_provision_role"),
            "is_operative": nb.get("_is_operative"),
            "summary": nb.get("_applicability_reason"),
        })

    # Record any applicable clauses in full_a / full_b that were not evaluated explicitly as UNEVALUATED
    eval_a_id_set = {str(c.get("id") or c.get("clause_id") or "").casefold() for c in app_eval_a}
    eval_b_id_set = {str(c.get("id") or c.get("clause_id") or "").casefold() for c in app_eval_b}
    if has_full_a:
        for ua in app_full_a:
            ucid = str(ua.get("id") or ua.get("clause_id") or "")
            if ucid.casefold() not in eval_a_id_set:
                comparison_results.append({
                    "outcome": OUTCOME_UNEVALUATED,
                    "relationship": OUTCOME_UNEVALUATED,
                    "source_doc": name_a,
                    "source_doc_id": ua.get("doc_id"),
                    "source_clause_id": ucid,
                    "source_domain": ua.get("_domain"),
                    "provision_role": ua.get("_provision_role"),
                    "summary": f"Applicable clause {ucid} in {name_a} was not included in the evaluated subset.",
                })
    if has_full_b:
        for ub in app_full_b:
            ucid = str(ub.get("id") or ub.get("clause_id") or "")
            if ucid.casefold() not in eval_b_id_set:
                comparison_results.append({
                    "outcome": OUTCOME_UNEVALUATED,
                    "relationship": OUTCOME_UNEVALUATED,
                    "source_doc": name_b,
                    "source_doc_id": ub.get("doc_id"),
                    "source_clause_id": ucid,
                    "source_domain": ub.get("_domain"),
                    "provision_role": ub.get("_provision_role"),
                    "summary": f"Applicable clause {ucid} in {name_b} was not included in the evaluated subset.",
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
    not_app_source_a = not_app_full_a if has_full_a else not_app_a
    not_app_source_b = not_app_full_b if has_full_b else not_app_b
    not_applicable_domain_count = sum(1 for item in (not_app_source_a + not_app_source_b) if item.get("_is_operative", True))
    not_applicable_structural_count = sum(1 for item in (not_app_source_a + not_app_source_b) if not item.get("_is_operative", True))
    not_applicable_count = len(not_app_source_a) + len(not_app_source_b)
    unmatched_count = not_present_verified_count + no_match_found_count
    needs_verification_count = no_match_found_count + insufficient_count

    ret_a_n = retrieved_a_count if retrieved_a_count is not None else len(norm_ret_a)
    ret_b_n = retrieved_b_count if retrieved_b_count is not None else len(norm_ret_b)
    total_a_n = len(full_a) if has_full_a else len(norm_ret_a)
    total_b_n = len(full_b) if has_full_b else len(norm_ret_b)

    # Strict mathematical consistency: applicable_clauses == evaluated_clauses + unevaluated_clauses
    app_total_a = len(app_full_a) if has_full_a else len(app_eval_a)
    app_total_b = len(app_full_b) if has_full_b else len(app_eval_b)
    eval_app_a = len(app_eval_a)
    eval_app_b = len(app_eval_b)
    uneval_a = max(0, app_total_a - eval_app_a)
    uneval_b = max(0, app_total_b - eval_app_b)
    applicable_total = app_total_a + app_total_b
    evaluated_total = eval_app_a + eval_app_b
    unevaluated_total = uneval_a + uneval_b

    # Authoritative regulatory compliance counts when direction is regulatory_to_policy
    if direction_info["intent"] == "regulatory_to_policy":
        if direction_info["authoritative_side"] == "a":
            reg_app, reg_eval, reg_uneval = app_total_a, eval_app_a, uneval_a
            reg_only, pol_only = only_a, only_b
            reg_complete = complete_a_examined and complete_b_examined
        else:
            reg_app, reg_eval, reg_uneval = app_total_b, eval_app_b, uneval_b
            reg_only, pol_only = only_b, only_a
            reg_complete = complete_a_examined and complete_b_examined
        reg_missing_verified = sum(1 for item in reg_only if item["_comparison_outcome"] == OUTCOME_NOT_PRESENT_VERIFIED)
        reg_no_match = sum(1 for item in reg_only if item["_comparison_outcome"] == OUTCOME_NO_MATCH_FOUND)
        pol_additional = len(pol_only)
    else:
        reg_app = reg_eval = reg_uneval = 0
        reg_missing_verified = reg_no_match = pol_additional = 0
        reg_complete = complete_a_examined and complete_b_examined

    if evaluated_total == 0:
        completeness_status = "INCOMPLETE"
    elif unevaluated_total == 0 and no_match_found_count == 0 and reg_complete:
        completeness_status = "COMPLETE"
    else:
        completeness_status = "PARTIAL"

    coverage = {
        "doc_a_domain": doc_a_domain,
        "doc_b_domain": doc_b_domain,
        "comparison_intent": direction_info["intent"],
        "authoritative_doc": direction_info.get("authoritative_doc"),
        "evaluated_doc": direction_info.get("evaluated_doc"),
        "total_clauses_a": total_a_n,
        "total_clauses_b": total_b_n,
        "applicable_clauses_a": app_total_a,
        "applicable_clauses_b": app_total_b,
        "applicable_clauses": applicable_total,
        "evaluated_clauses_a": eval_app_a,
        "evaluated_clauses_b": eval_app_b,
        "evaluated_clauses": evaluated_total,
        "unevaluated_clauses_a": uneval_a,
        "unevaluated_clauses_b": uneval_b,
        "unevaluated_clauses": unevaluated_total,
        "unevaluated_applicable_clauses": unevaluated_total,
        "regulatory_applicable_clauses": reg_app,
        "regulatory_evaluated_clauses": reg_eval,
        "regulatory_unevaluated_clauses": reg_uneval,
        "regulatory_missing_verified_count": reg_missing_verified,
        "regulatory_no_match_found_count": reg_no_match,
        "policy_additional_provisions_count": pol_additional,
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
        "overall_comparison_completeness": completeness_status,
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
        "direction_info": direction_info,
        "evaluated_clauses_a": app_eval_a,
        "evaluated_clauses_b": app_eval_b,
    }


def build_structured_comparison_report(
    alignment: Dict[str, Any],
    doc_a_meta: Optional[Dict[str, Any]] = None,
    doc_b_meta: Optional[Dict[str, Any]] = None,
    graph_context: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Single source of truth for highlights, specific comparisons, numerical discrepancies, missing provisions, conclusion, and grounded paths."""
    name_a = str((doc_a_meta or {}).get("filename") or (doc_a_meta or {}).get("title") or (doc_a_meta or {}).get("doc_id") or "Document A")
    name_b = str((doc_b_meta or {}).get("filename") or (doc_b_meta or {}).get("title") or (doc_b_meta or {}).get("doc_id") or "Document B")
    cov = alignment.get("coverage") or {}
    direction = alignment.get("direction_info") or resolve_comparison_intent(doc_a_meta, doc_b_meta)
    results = alignment.get("comparison_results") or []

    specific_comparisons = [
        r for r in results if r.get("outcome") in (OUTCOME_MATCHED, OUTCOME_PARTIAL_MATCH)
    ]
    contradictions = [
        r for r in specific_comparisons if r.get("relationship") == "CONTRADICTION"
    ]
    numerical_differences = [
        {
            "source_doc": r["source_doc"],
            "source_clause_id": r["source_clause_id"],
            "counterpart_doc": r["counterpart_doc"],
            "counterpart_clause_id": r["counterpart_clause_id"],
            "numerical_differences": r.get("numerical_differences", []),
            "relationship": r["relationship"],
            "outcome": r["outcome"],
            "summary": r["summary"],
        }
        for r in specific_comparisons
        if r.get("numerical_differences")
    ]

    # Incorporate direction into missing provisions vs additional policy provisions
    missing_provisions: List[Dict[str, Any]] = []
    additional_policy_provisions: List[Dict[str, Any]] = []
    for r in results:
        if r.get("outcome") in (OUTCOME_NOT_PRESENT_VERIFIED, OUTCOME_NO_MATCH_FOUND):
            if r.get("policy_additional_only"):
                additional_policy_provisions.append(r)
            else:
                missing_provisions.append(r)

    insufficient_items = [
        r for r in results if r.get("outcome") == OUTCOME_INSUFFICIENT_EVIDENCE
    ]
    unevaluated_items = [
        r for r in results if r.get("outcome") == OUTCOME_UNEVALUATED
    ]

    # Group NOT_APPLICABLE items cleanly by document and domain
    not_app_by_group: Dict[Tuple[str, str], List[str]] = {}
    for r in results:
        if r.get("outcome") == OUTCOME_NOT_APPLICABLE and r.get("is_operative", True):
            key = (str(r.get("source_doc") or ""), str(r.get("source_domain") or "other"))
            not_app_by_group.setdefault(key, []).append(str(r.get("source_clause_id")))
    not_applicable_summary = [
        {"doc": doc_name, "domain": dom, "clause_ids": cids, "count": len(cids)}
        for (doc_name, dom), cids in sorted(not_app_by_group.items())
    ]

    # Build highlights strictly from the same underlying findings (no finding left out)
    highlights: List[str] = []
    if direction["intent"] == "regulatory_to_policy":
        highlights.append(
            f"Regulatory-to-policy evaluation: {direction['authoritative_doc']} is the authoritative baseline; "
            f"{direction['evaluated_doc']} is evaluated against each applicable regulatory requirement."
        )
    else:
        highlights.append(f"Symmetric inter-document comparison between {name_a} and {name_b}.")

    for nd in numerical_differences:
        highlights.append(
            f"Numerical/deadline discrepancy: {nd['source_doc']} Clause {nd['source_clause_id']} vs "
            f"{nd['counterpart_doc']} Clause {nd['counterpart_clause_id']} ({'; '.join(nd['numerical_differences'])})."
        )
    for c_item in contradictions:
        if not c_item.get("numerical_differences"):
            highlights.append(
                f"Contradiction: {c_item['source_doc']} Clause {c_item['source_clause_id']} vs "
                f"{c_item['counterpart_doc']} Clause {c_item['counterpart_clause_id']} — {c_item['summary']}"
            )
    for sp in specific_comparisons:
        if not sp.get("numerical_differences") and sp.get("relationship") != "CONTRADICTION":
            highlights.append(
                f"{sp['outcome']} ({sp['relationship']}): {sp['source_doc']} Clause {sp['source_clause_id']} <-> "
                f"{sp['counterpart_doc']} Clause {sp['counterpart_clause_id']}."
            )
    if missing_provisions:
        verified_cnt = sum(1 for m in missing_provisions if m["outcome"] == OUTCOME_NOT_PRESENT_VERIFIED)
        unverified_cnt = sum(1 for m in missing_provisions if m["outcome"] == OUTCOME_NO_MATCH_FOUND)
        highlights.append(
            f"Missing provisions: {verified_cnt} verified absent (NOT_PRESENT_VERIFIED), "
            f"{unverified_cnt} unverified retrieval misses (NO_MATCH_FOUND)."
        )
    if additional_policy_provisions:
        highlights.append(
            f"Additional policy-only terms ({len(additional_policy_provisions)} clause(s)) present in "
            f"{direction.get('evaluated_doc')}; these are not compliance gaps against the regulation."
        )
    if not_applicable_summary:
        dom_parts = [f"{row['domain']} ({row['count']} clauses)" for row in not_applicable_summary]
        highlights.append(f"Excluded non-applicable domain provisions: {', '.join(dom_parts)}.")

    # Build grounded_evidence_paths (for UI `sources`) from the exact same aligned comparisons + graph edges
    grounded_evidence_paths: List[Dict[str, Any]] = []
    for sp in specific_comparisons:
        grounded_evidence_paths.append({
            "policy_id": f"{sp['source_doc']} :: Clause {sp['source_clause_id']}",
            "regulatory_id": f"{sp['counterpart_doc']} :: Clause {sp['counterpart_clause_id']}",
            "outcome": sp["outcome"],
            "relationship": sp["relationship"],
            "reasoning": sp["summary"],
            "numerical_differences": sp.get("numerical_differences", []),
            "substantive_differences": sp.get("substantive_differences", []),
            "source_doc": sp.get("source_doc_id"),
            "target_doc": sp.get("counterpart_doc_id"),
        })
    for g in (graph_context or []):
        for imp in g.get("impacts", []):
            grounded_evidence_paths.append({
                "policy_id": imp.get("policy_id"),
                "regulatory_id": imp.get("regulatory_id") or g.get("regulatory_id"),
                "relationship": imp.get("relationship"),
                "reasoning": imp.get("reasoning"),
                "source_doc": imp.get("policy_doc") or imp.get("regulatory_doc"),
            })

    completeness = cov.get("overall_comparison_completeness", "PARTIAL")
    conclusion = (
        f"Comparison completeness: {completeness} ({cov.get('evaluated_clauses', 0)}/{cov.get('applicable_clauses', 0)} "
        f"applicable clauses evaluated; {cov.get('unevaluated_clauses', 0)} unevaluated). "
        f"Found {cov.get('matched_count', 0)} MATCHED, {cov.get('partial_match_count', 0)} PARTIAL_MATCH "
        f"(including {len(numerical_differences)} numerical/deadline difference(s) and {len(contradictions)} contradiction(s)), "
        f"{cov.get('not_present_verified_count', 0)} NOT_PRESENT_VERIFIED, {cov.get('no_match_found_count', 0)} NO_MATCH_FOUND, "
        f"and {cov.get('not_applicable_count', 0)} NOT_APPLICABLE entries."
    )

    return {
        "direction": direction,
        "highlights": highlights,
        "specific_comparisons": specific_comparisons,
        "numerical_differences": numerical_differences,
        "contradictions": contradictions,
        "missing_provisions": missing_provisions,
        "additional_policy_provisions": additional_policy_provisions,
        "insufficient_evidence_items": insufficient_items,
        "unevaluated_items": unevaluated_items,
        "not_applicable_summary": not_applicable_summary,
        "coverage": cov,
        "conclusion": conclusion,
        "grounded_evidence_paths": grounded_evidence_paths,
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
    partial_topic = False
    close_scoped_match = any(
        signals.get("scoped_semantic")
        and signals.get("distance") is not None
        and signals["distance"] <= 0.7
        for signals in (item.get("_retrieval_signals") or {} for item in primary_items)
    )
    if specific_q_toks and not any_explicit_ref and not close_scoped_match:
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
        partial_topic = 0 < coverage_ratio < 0.5
        if matched_specific == 0 or (partial_topic and matched_specific < 2 and not query_info.get("is_multipart")):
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

        if ((not ctx_quantities and not has_digits) or missing_requested_unit) and query_info.get("is_multipart"):
            partial_topic = True
        elif (not ctx_quantities and not has_digits) or missing_requested_unit:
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

    strength = "STRONG" if not partial_topic and (any_explicit_ref or strong_semantic or max_coverage >= 0.45) else "PARTIAL"
    return {
        "answerable": True,
        "evidence_strength": strength,
        "reason": "Retrieved clauses support part of the question." if partial_topic else "Sufficient supporting clauses retrieved.",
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

    valid_doc_ids = {
        str(c.get("doc_id") or "").casefold()
        for c in retrieved_context
        if c.get("doc_id")
    } | {
        str(sd.get("doc_id") or "").casefold()
        for sd in (scoped_docs or [])
        if sd.get("doc_id")
    }

    # 1. Citation check (exclude valid document IDs such as REG_IRDAI_2026 / POL_STARCARE)
    cited_refs = extract_explicit_clause_refs(text)
    ungrounded_citations = [
        ref for ref in cited_refs
        if ref.casefold() not in valid_doc_ids
        and not any(_clause_id_matches(vid, ref) for vid in valid_ids)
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
