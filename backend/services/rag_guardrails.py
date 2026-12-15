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


def _pair_similarity(text_a: str, text_b: str, sec_a: str = "", sec_b: str = "") -> float:
    toks_a = set(_tokens(text_a, include_numbers=False))
    toks_b = set(_tokens(text_b, include_numbers=False))
    if not toks_a or not toks_b:
        return 0.0
    jaccard = len(toks_a & toks_b) / len(toks_a | toks_b)
    sec_toks_a = set(_tokens(sec_a, include_numbers=False))
    sec_toks_b = set(_tokens(sec_b, include_numbers=False))
    sec_bonus = 0.15 if (sec_toks_a and sec_toks_b and (sec_toks_a & sec_toks_b)) else 0.0
    return min(1.0, jaccard + sec_bonus)


def analyze_cross_document_pair(clause_a: Dict[str, Any], clause_b: Dict[str, Any]) -> Dict[str, Any]:
    """Classify semantic/obligational comparison outcome between two clauses from different documents."""
    text_a = str(_get(clause_a, "text") or "")
    text_b = str(_get(clause_b, "text") or "")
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

    neg_a = bool(_NEGATIVE_MANDATE.search(text_a))
    neg_b = bool(_NEGATIVE_MANDATE.search(text_b))
    pos_a = bool(_POSITIVE_MANDATE.search(text_a))
    pos_b = bool(_POSITIVE_MANDATE.search(text_b))
    if (neg_a and pos_b) or (neg_b and pos_a):
        contradiction_reasons.append("Opposing positive and negative obligations/exclusions on the same subject.")

    cond_a = set(m.group(0).casefold() for m in _CONDITION_MARKER_RE.finditer(text_a))
    cond_b = set(m.group(0).casefold() for m in _CONDITION_MARKER_RE.finditer(text_b))
    cond_diff = (cond_a - cond_b) or (cond_b - cond_a)

    norm_a = " ".join(_tokens(text_a, include_numbers=True))
    norm_b = " ".join(_tokens(text_b, include_numbers=True))
    sim = _pair_similarity(text_a, text_b, str(_get(clause_a, "section") or ""), str(_get(clause_b, "section") or ""))

    if contradiction_reasons:
        label = "CONTRADICTION"
        summary = " ".join(contradiction_reasons)
    elif num_diffs:
        label = "NUMERICAL_OR_DEADLINE_DIFF"
        summary = "Different numerical threshold(s)/deadline(s): " + ", ".join(num_diffs)
    elif norm_a == norm_b:
        label = "EQUIVALENT"
        summary = "Substantively identical provision."
    elif cond_diff and sim >= 0.3:
        label = "PARTIAL_COVERAGE" if len(text_a) != len(text_b) else "DIFFERENT_CONDITIONS"
        summary = f"Similar topic but differing conditions/exceptions ({', '.join(sorted(cond_diff)[:4])})."
    elif sim >= 0.65:
        label = "WORDING_DIFF_NO_MATERIAL_CHANGE"
        summary = "Materially equivalent wording with minor phrasing differences."
    elif sim >= 0.28:
        label = "PARTIAL_COVERAGE"
        summary = "Addresses overlapping topic with partial or differing scope."
    else:
        label = "UNRELATED"
        summary = "Distinct provisions."

    return {
        "label": label,
        "similarity": round(sim, 3),
        "numerical_differences": num_diffs,
        "contradiction_reasons": contradiction_reasons,
        "summary": summary,
    }


def build_cross_document_alignment(
    clauses_a: List[Dict[str, Any]],
    clauses_b: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Align retrieved clauses from Document A and Document B for grounded Mode B reasoning."""
    matched_b = set()
    pairs = []
    only_a = []

    for ca in clauses_a:
        best_cb = None
        best_sim = 0.0
        for idx_b, cb in enumerate(clauses_b):
            if idx_b in matched_b:
                continue
            sim = _pair_similarity(
                str(_get(ca, "text") or ""),
                str(_get(cb, "text") or ""),
                str(_get(ca, "section") or ""),
                str(_get(cb, "section") or ""),
            )
            if sim > best_sim:
                best_sim = sim
                best_cb = (idx_b, cb)

        if best_cb is not None and best_sim >= 0.25:
            idx_b, cb = best_cb
            matched_b.add(idx_b)
            analysis = analyze_cross_document_pair(ca, cb)
            pairs.append({"clause_a": ca, "clause_b": cb, "analysis": analysis})
        else:
            only_a.append(ca)

    only_b = [cb for idx_b, cb in enumerate(clauses_b) if idx_b not in matched_b]
    return {"aligned_pairs": pairs, "only_in_a": only_a, "only_in_b": only_b}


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

    # Check if specific non-generic subject terms in the query (e.g. "dental", "implant", "crypto")
    # are missing or only loosely matched in retrieved clauses when semantic distance is not strongly matched.
    ref_tokens = set()
    for ref in explicit_refs:
        ref_tokens.update(_tokens(ref, include_numbers=False))
    doc_identity_toks = set()
    for sd in (scoped_docs or []):
        doc_identity_toks.update(_tokens(" ".join(str(sd.get(k) or "") for k in ("doc_id", "filename", "title")), include_numbers=False))
        for w in ("motor", "health", "travel", "accident", "starcare", "irdai"):
            if w in " ".join(str(sd.get(k) or "") for k in ("doc_id", "filename", "title")).casefold():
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

    # 5. Mode B check: ensure evidence is not completely absent from both docs (or one side for specific questions)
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
            return {
                "answerable": True,
                "evidence_strength": "PARTIAL",
                "reason": f"Relevant clauses were retrieved for one document, while no matching clause was retrieved in {', '.join(missing_docs)}.",
                "missing_doc_ids": missing_docs,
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
