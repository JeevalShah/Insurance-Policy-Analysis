"""Modular hybrid query planning, evidence consolidation, and response orchestration for Mode A.

Supports both single-document QA and multi-document QA/synthesis while keeping
retrieval, LLM calls, and validation lightweight and strictly grounded.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from services.hybrid_retrieval import (
        _NUMBER_WORDS,
        _QUANTITY_RE,
        _normalize_token,
        _quantity_unit,
        _tokens,
    )
    from services.rag_guardrails import (
        _AMBIGUOUS_QUERY_RE,
        _GENERIC_INSURANCE_TERMS,
        extract_explicit_clause_refs,
        extract_quantities,
    )
    from reasoning.relationship_guard import (
        _contradictory_limits,
        _shared_subject_terms,
    )
except ImportError:
    from backend.services.hybrid_retrieval import (
        _NUMBER_WORDS,
        _QUANTITY_RE,
        _normalize_token,
        _quantity_unit,
        _tokens,
    )
    from backend.services.rag_guardrails import (
        _AMBIGUOUS_QUERY_RE,
        _GENERIC_INSURANCE_TERMS,
        extract_explicit_clause_refs,
        extract_quantities,
    )
    from backend.reasoning.relationship_guard import (
        _contradictory_limits,
        _shared_subject_terms,
    )


INTENT_TO_ANSWER_TYPE: Dict[str, str] = {
    "FACTUAL": "DIRECT_ANSWER",
    "EXPLANATORY": "EXPLANATION",
    "PROCEDURAL": "STEP_BY_STEP",
    "CONDITIONAL": "CONDITIONAL_BREAKDOWN",
    "COMPARATIVE": "COMPARISON_TABLE",
    "SUMMARIZATION": "KEY_POINTS",
    "MULTI_PART": "MULTI_SECTION",
    "CROSS_DOCUMENT_SYNTHESIS": "CROSS_DOCUMENT_SYNTHESIS",
    "AMBIGUOUS": "CLARIFICATION",
}

EVIDENCE_DIRECT_SUPPORT = "DIRECT_SUPPORT"
EVIDENCE_RELATED_CONTEXT = "RELATED_CONTEXT"
EVIDENCE_CONTRADICTORY = "CONTRADICTORY"
EVIDENCE_IRRELEVANT = "IRRELEVANT"

_PROCESS_FACETS: Dict[str, Tuple[str, ...]] = {
    "acknowledgement": ("acknowledg",),
    "settlement": ("settl", "disburse", "claim payment", "payout"),
    "grievance": ("grievanc", "complaint", "ombudsman", "redress"),
    "notification": ("intimat", "notif", "fir", "police report"),
    "survey": ("survey", "inspect", "assessor"),
    "waiting_period": ("waiting period", "pre-existing", "preexisting"),
    "grace_period": ("grace period",),
    "cancellation": ("cancel", "refund", "free look"),
    "renewal": ("renew", "continuity"),
    "pre_authorisation": ("pre-authori", "preauthori", "cashless"),
    "evacuation": ("evacuat",),
    "baggage": ("baggag", "luggage"),
    "theft": ("theft", "stolen", "burglar"),
    "garage": ("garage", "workshop"),
    "total_loss": ("total loss", "constructive total", "salvage"),
    "add_on": ("add-on", "addon", "zero depreciation"),
    "premium_receipt": ("premium receipt", "tax certificate"),
    "exclusion": ("exclu",),
}

_CLAIM_LIFECYCLE_FACETS = {"acknowledgement", "settlement", "grievance", "notification", "survey", "pre_authorisation"}

_DEFERENCE_RE = re.compile(
    r"\b(?:subject\s+to\s+clause|except\s+as\s+(?:provided|stated)\s+in\s+clause|"
    r"notwithstanding\s+clause|as\s+defined\s+in\s+clause)\b",
    re.IGNORECASE,
)


def _extract_process_facets(text: str) -> set:
    low = (text or "").casefold()
    found = set()
    for facet, markers in _PROCESS_FACETS.items():
        if any(m in low for m in markers):
            found.add(facet)
    return found

_PROCEDURAL_RE = re.compile(
    r"\b(?:how\s+(?:do\s+(?:i|we|you)|to|can\s+(?:i|we|a\s+\w+)|are\s+claims?)|"
    r"steps?\b|procedure\b|process\b|workflow\b|submit(?:ting)?\b|"
    r"file\s+(?:a|an)\b|filing\b|claim\s+settlement\s+process)\b",
    re.IGNORECASE,
)

_CONDITIONAL_RE = re.compile(
    r"\b(?:under\s+what\s+conditions?|what\s+(?:conditions?|circumstances?|exceptions?)|"
    r"when\s+(?:does|is|are|can|will|would)|unless\b|except(?:ions?)?\b|"
    r"exclu(?:de|ded|sions?)\b|eligib(?:le|ility)\b|qualif(?:y|ies|ication)\b|"
    r"what\s+happens\s+if|if\s+the\b|subject\s+to\b|pre-?condition\b)\b",
    re.IGNORECASE,
)

_COMPARATIVE_RE = re.compile(
    r"\b(?:compare|comparison|versus|vs\.?|differ(?:ence|ences|s)?|how\s+do\b.*\bdiffer|"
    r"which\s+(?:document|policy)\b|broader|narrower|stricter|more\s+generous|"
    r"contradict(?:ion|ory|s)?|inconsisten(?:t|cy|cies)|discrepan(?:t|cy|cies)|same\s+coverage)\b",
    re.IGNORECASE,
)

_SYNTHESIS_RE = re.compile(
    r"\b(?:across\s+(?:the\s+|all\s+|both\s+|these\s+)?documents?|combined|collectively|"
    r"together|synthesi[sz]e|consolidat(?:e|ed)|all\s+selected\s+documents?|overall\s+across)\b",
    re.IGNORECASE,
)

_SUMMARY_RE = re.compile(
    r"\b(?:summari[sz]e|summary|overview|key\s+points|main\s+points|outline|list\s+(?:all|the))\b",
    re.IGNORECASE,
)

_EXPLANATORY_RE = re.compile(
    r"\b(?:why\b|explain\b|clarify\b|what\s+does\b.*\bmean|implication|purpose\s+of|how\s+does\b)\b",
    re.IGNORECASE,
)

_FACTUAL_RE = re.compile(
    r"\b(?:what\s+is|what\s+are|how\s+much|how\s+many|how\s+long|maximum|minimum|limit|cap|"
    r"ceiling|deadline|turnaround|percent(?:age)?|does\s+(?:this|the)\s+\w+\s+mention|"
    r"is\s+\w+\s+covered|clause\s+[\w.]+)\b",
    re.IGNORECASE,
)

_NEGATIVE_COVERAGE_RE = re.compile(
    r"\b(?:shall\s+not|must\s+not|may\s+not|not\s+covered|excluded|exclusion|"
    r"no\s+liability|not\s+liable|not\s+payable|prohibited|declined|void)\b",
    re.IGNORECASE,
)

_POSITIVE_COVERAGE_RE = re.compile(
    r"\b(?:shall\s+cover|shall\s+pay|shall\s+reimburse|shall\s+indemnify|"
    r"is\s+covered|are\s+covered|eligible\s+for|entitled\s+to|reimburses?|"
    r"indemnifies|provides\s+coverage)\b",
    re.IGNORECASE,
)


def split_sub_questions(query: str) -> List[str]:
    """Split obvious multi-part questions into distinct sub-questions."""
    text = re.sub(r"\s+", " ", (query or "").strip())
    if not text:
        return []

    parts: List[str] = []
    # 1. Split on explicit question marks or semicolons first
    q_chunks = [p.strip(" ;") for p in re.split(r"[?;]+", text) if p.strip(" ;")]
    if len(q_chunks) >= 2:
        for chunk in q_chunks:
            if len([w for w in chunk.split() if w.strip("?.!,")]) >= 2:
                parts.append(chunk)
    if len(parts) >= 2:
        return parts[:5]

    # 2. Split on coordinated interrogatives ("... and what/how/when/which/does ...")
    coord = re.split(
        r",?\s+\band\s+(?=(?:what|how|when|where|which|who|why|does|do|is|are|can|under\s+what)\b)",
        text,
        flags=re.IGNORECASE,
    )
    coord_clean = [c.strip(" ,?.") for c in coord if len([w for w in c.split() if w.strip("?.!,")]) >= 2]
    if len(coord_clean) >= 2:
        return coord_clean[:5]

    return [text]


class HybridQueryPlanner:
    """Fast deterministic query planner with selective Ollama disambiguation."""

    def plan(
        self,
        query: str,
        scoped_docs: Optional[Sequence[Dict[str, Any]]] = None,
        query_info: Optional[Dict[str, Any]] = None,
        llm_client: Any = None,
        allow_llm: bool = True,
    ) -> Dict[str, Any]:
        started = time.perf_counter()
        q = (query or "").strip()
        docs = list(scoped_docs or [])
        q_info = dict(query_info or {})
        unique_doc_ids = {d.get("doc_id") for d in docs if d.get("doc_id")}
        doc_scope = "multi_document" if len(unique_doc_ids) > 1 else "single_document"
        sub_questions = [q] if q_info.get("is_broad_overview") else split_sub_questions(q)

        intent = "FACTUAL"
        answer_type = "DIRECT_ANSWER"
        response_depth = "standard"
        requires_clarification = bool(q_info.get("clarification_needed"))
        confidence = 0.85
        planner_used_llm = False

        is_explicit_multipart = len(sub_questions) >= 2 and (
            "?" in q[:-1] or ";" in q or not _PROCEDURAL_RE.search(q)
        )

        if requires_clarification or _AMBIGUOUS_QUERY_RE.match(q) or (
            len([w for w in q.split() if w.strip("?.!,")]) < 2
            and not q_info.get("is_broad_overview")
            and not q_info.get("is_topic_summary")
        ):
            intent = "AMBIGUOUS"
            answer_type = "CLARIFICATION"
            response_depth = "concise"
            requires_clarification = True
            confidence = 0.92
        elif is_explicit_multipart:
            intent = "MULTI_PART"
            answer_type = "MULTI_SECTION"
            response_depth = "comprehensive"
            confidence = 0.88
        elif doc_scope == "multi_document" and _COMPARATIVE_RE.search(q):
            intent = "COMPARATIVE"
            answer_type = "COMPARISON_TABLE"
            response_depth = "comprehensive"
            confidence = 0.9
        elif doc_scope == "multi_document" and _SYNTHESIS_RE.search(q):
            intent = "CROSS_DOCUMENT_SYNTHESIS"
            answer_type = "CROSS_DOCUMENT_SYNTHESIS"
            response_depth = "comprehensive"
            confidence = 0.86
        elif _SUMMARY_RE.search(q) or q_info.get("is_broad_overview") or q_info.get("is_topic_summary"):
            intent = "SUMMARIZATION"
            answer_type = "KEY_POINTS"
            response_depth = "comprehensive"
            confidence = 0.88
        elif _PROCEDURAL_RE.search(q):
            intent = "PROCEDURAL"
            answer_type = "STEP_BY_STEP"
            response_depth = "standard"
            confidence = 0.87
        elif _CONDITIONAL_RE.search(q):
            intent = "CONDITIONAL"
            answer_type = "CONDITIONAL_BREAKDOWN"
            response_depth = "standard"
            confidence = 0.86
        elif _FACTUAL_RE.search(q) or q_info.get("asks_numeric") or q_info.get("explicit_clause_refs"):
            intent = "FACTUAL"
            answer_type = "DIRECT_ANSWER"
            response_depth = "concise" if doc_scope == "single_document" else "standard"
            confidence = 0.86
        elif _EXPLANATORY_RE.search(q):
            intent = "EXPLANATORY"
            answer_type = "EXPLANATION"
            response_depth = "standard"
            confidence = 0.84
        elif doc_scope == "multi_document":
            intent = "CROSS_DOCUMENT_SYNTHESIS"
            answer_type = "CROSS_DOCUMENT_SYNTHESIS"
            response_depth = "standard"
            confidence = 0.62
        else:
            intent = "EXPLANATORY"
            answer_type = "EXPLANATION"
            response_depth = "standard"
            confidence = 0.58

        # Selective Ollama disambiguation only when deterministic confidence is genuinely low
        if allow_llm and llm_client is not None and confidence < 0.65 and not requires_clarification:
            llm_plan = self._classify_with_llm(q, doc_scope, llm_client)
            if llm_plan:
                intent = llm_plan["intent"]
                answer_type = llm_plan["answer_type"]
                requires_clarification = llm_plan.get("requires_clarification", False)
                confidence = max(confidence, 0.78)
                planner_used_llm = True

        # Only fetch Neo4j regulatory graph when both policy & regulatory docs are in scope
        # and the question asks about regulatory/compliance relationships.
        doc_types = {str(d.get("doc_type") or "policy").lower() for d in docs}
        needs_graph_context = (
            doc_scope == "multi_document"
            and "regulatory" in doc_types
            and any(t != "regulatory" for t in doc_types)
            and bool(q_info.get("asks_regulatory") or intent == "COMPARATIVE")
        )

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return {
            "intent": intent,
            "answer_type": answer_type,
            "response_depth": response_depth,
            "document_scope": doc_scope,
            "requires_clarification": requires_clarification,
            "confidence": round(confidence, 3),
            "sub_questions": sub_questions,
            "planner_used_llm": planner_used_llm,
            "needs_graph_context": needs_graph_context,
            "planner_ms": elapsed_ms,
        }

    def _classify_with_llm(self, query: str, doc_scope: str, llm_client: Any) -> Optional[Dict[str, Any]]:
        prompt = (
            "Classify the user's question intent as one of: "
            "FACTUAL, EXPLANATORY, PROCEDURAL, CONDITIONAL, COMPARATIVE, SUMMARIZATION, "
            "MULTI_PART, CROSS_DOCUMENT_SYNTHESIS, AMBIGUOUS.\n"
            f"Document scope: {doc_scope}\n"
            f"Question: {query}\n"
            'Return strict JSON only: {"intent": "...", "requires_clarification": false}'
        )
        try:
            raw = llm_client.predict(prompt)
            match = re.search(r"\{.*\}", str(raw), re.DOTALL)
            if not match:
                return None
            data = json.loads(match.group(0))
            intent = str(data.get("intent") or "").upper().strip()
            if intent not in INTENT_TO_ANSWER_TYPE:
                return None
            return {
                "intent": intent,
                "answer_type": INTENT_TO_ANSWER_TYPE[intent],
                "requires_clarification": bool(data.get("requires_clarification", False)),
            }
        except Exception:
            return None


def assess_retrieval_coverage(
    query: str,
    plan: Dict[str, Any],
    vector_context: Sequence[Dict[str, Any]],
    scoped_docs: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Decide whether one bounded adaptive retrieval expansion is justified."""
    if not scoped_docs or plan.get("intent") == "AMBIGUOUS":
        return {"should_expand": False, "reason": "not_needed"}

    if not vector_context:
        return {"should_expand": True, "reason": "empty_initial_retrieval"}

    sub_questions = plan.get("sub_questions") or [query]
    corpus_tokens = [
        set(_tokens(f"{c.get('section', '')} {c.get('text', '')}")) - _GENERIC_INSURANCE_TERMS
        for c in vector_context
    ]

    if len(sub_questions) >= 2:
        uncovered = 0
        for sub_q in sub_questions:
            sub_tokens = set(_tokens(sub_q)) - _GENERIC_INSURANCE_TERMS
            if not sub_tokens:
                continue
            best_overlap = max(
                (len(sub_tokens & ct) / max(1, min(3, len(sub_tokens))) for ct in corpus_tokens),
                default=0.0,
            )
            if best_overlap < 0.34:
                uncovered += 1
        if uncovered > 0:
            return {"should_expand": True, "reason": "incomplete_subquestion_coverage"}

    top_score = max((float(c.get("_retrieval_score") or 0.0) for c in vector_context), default=0.0)
    if plan.get("document_scope") == "multi_document":
        # Expand only if too few clauses overall AND top evidence looks weak or sparse
        unique_docs = {c.get("doc_id") for c in vector_context if c.get("doc_id")}
        if len(vector_context) < min(4, len(scoped_docs) * 2) and top_score < 0.35:
            return {"should_expand": True, "reason": "sparse_multi_doc_evidence"}
        if not unique_docs:
            return {"should_expand": True, "reason": "no_doc_coverage"}

    if plan.get("response_depth") == "comprehensive" and len(vector_context) < 6 and top_score < 0.45:
        return {"should_expand": True, "reason": "comprehensive_coverage_needed"}

    return {"should_expand": False, "reason": "sufficient_initial_evidence"}


def _quantity_signature(text: str) -> Tuple[Tuple[str, float, str], ...]:
    items = extract_quantities(text or "")
    return tuple(sorted((str(q.get("unit") or ""), round(float(q["value"]), 4), str(q.get("bound") or "")) for q in items))


def _text_fingerprint(text: str) -> str:
    norm = re.sub(r"\s+", " ", (text or "").strip().lower())
    norm = re.sub(r"[^a-z0-9 %$.-]", "", norm)
    return norm


def _detect_clause_conflict(a: Dict[str, Any], b: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Detect genuine numerical or obligation conflict (cross-doc or intra-doc) while sparing distinct processes."""
    doc_a = a.get("doc_id")
    doc_b = b.get("doc_id")
    cid_a = str(a.get("id") or "")
    cid_b = str(b.get("id") or "")
    if not doc_a or not doc_b:
        return None
    if doc_a == doc_b and int(a.get("version") or 1) == int(b.get("version") or 1) and cid_a == cid_b:
        return None
    text_a = a.get("text") or ""
    text_b = b.get("text") or ""
    if not text_a or not text_b:
        return None

    same_doc = (doc_a == doc_b and int(a.get("version") or 1) == int(b.get("version") or 1))
    # Within one document, explicit cross-clause exception/deference qualifiers are exceptions, not conflicts
    if same_doc and (_DEFERENCE_RE.search(text_a) or _DEFERENCE_RE.search(text_b)):
        return None

    full_a = f"{a.get('section', '')} {text_a}"
    full_b = f"{b.get('section', '')} {text_b}"
    shared = _shared_subject_terms(full_a, full_b)
    if len(shared) < 2:
        return None

    # Clauses governing distinct insurance processes (e.g. acknowledgement vs grievance resolution)
    # are related context rather than contradictory.
    facets_a = _extract_process_facets(full_a)
    facets_b = _extract_process_facets(full_b)
    if facets_a and facets_b and not (facets_a & facets_b):
        return None

    conflict_scope = "intra_document" if same_doc else "cross_document"
    src_a = a.get("source_doc") or doc_a
    src_b = b.get("source_doc") or doc_b

    # 1. Numerical mismatch on compatible units for the same process/topic
    q_a = extract_quantities(text_a)
    q_b = extract_quantities(text_b)
    for qa in q_a:
        for qb in q_b:
            if qa.get("unit") == qb.get("unit"):
                if abs(float(qa["value"]) - float(qb["value"])) > 1e-6:
                    return {
                        "conflict_type": "numerical_difference",
                        "conflict_scope": conflict_scope,
                        "shared_topic": ", ".join(sorted(shared)[:4]),
                        "doc_a": src_a,
                        "doc_id_a": doc_a,
                        "version_a": a.get("version", 1),
                        "clause_a": cid_a,
                        "value_a": qa["raw"],
                        "doc_b": src_b,
                        "doc_id_b": doc_b,
                        "version_b": b.get("version", 1),
                        "clause_b": cid_b,
                        "value_b": qb["raw"],
                        "summary": (
                            f"{src_a} (Clause {cid_a}) specifies "
                            f"{qa['raw']}, whereas {src_b} "
                            f"(Clause {cid_b}) specifies {qb['raw']} regarding {', '.join(sorted(shared)[:3])}."
                        ),
                    }
    if _contradictory_limits(text_a, text_b):
        return {
            "conflict_type": "threshold_conflict",
            "conflict_scope": conflict_scope,
            "shared_topic": ", ".join(sorted(shared)[:4]),
            "doc_a": src_a,
            "doc_id_a": doc_a,
            "version_a": a.get("version", 1),
            "clause_a": cid_a,
            "doc_b": src_b,
            "doc_id_b": doc_b,
            "version_b": b.get("version", 1),
            "clause_b": cid_b,
            "summary": (
                f"{src_a} (Clause {cid_a}) and "
                f"{src_b} (Clause {cid_b}) state differing limits "
                f"for {', '.join(sorted(shared)[:3])}."
            ),
        }

    # 2. Opposite coverage / obligation polarity on overlapping topic & compatible process
    a_neg = bool(_NEGATIVE_COVERAGE_RE.search(text_a))
    b_neg = bool(_NEGATIVE_COVERAGE_RE.search(text_b))
    a_pos = bool(_POSITIVE_COVERAGE_RE.search(text_a))
    b_pos = bool(_POSITIVE_COVERAGE_RE.search(text_b))
    if (a_neg and b_pos and not b_neg) or (b_neg and a_pos and not a_neg):
        return {
            "conflict_type": "obligation_polarity_conflict",
            "conflict_scope": conflict_scope,
            "shared_topic": ", ".join(sorted(shared)[:4]),
            "doc_a": src_a,
            "doc_id_a": doc_a,
            "version_a": a.get("version", 1),
            "clause_a": cid_a,
            "doc_b": src_b,
            "doc_id_b": doc_b,
            "version_b": b.get("version", 1),
            "clause_b": cid_b,
            "summary": (
                f"Potential conflict on {', '.join(sorted(shared)[:3])}: "
                f"{src_a} (Clause {cid_a}) and "
                f"{src_b} (Clause {cid_b}) express opposing "
                "coverage or restriction terms."
            ),
        }
    return None


def classify_clause_evidence(
    clause: Dict[str, Any],
    query: str,
    query_subject: set,
    query_facets: set,
    contradictory_keys: set,
    is_broad_summary: bool = False,
) -> Tuple[str, str]:
    """Classify a retrieved clause as DIRECT_SUPPORT, RELATED_CONTEXT, CONTRADICTORY, or IRRELEVANT."""
    cid = str(clause.get("id") or clause.get("clause_id") or "")
    key = (clause.get("doc_id") or "", int(clause.get("version") or 1), cid.casefold())
    score = float(clause.get("_retrieval_score") or 0.0)
    sig = clause.get("_retrieval_signals") or {}
    is_expanded = bool(clause.get("_context_expanded"))
    full_text = f"{clause.get('section', '')} {clause.get('text', '')}"
    clause_facets = _extract_process_facets(full_text)
    clause_tokens = set(_tokens(full_text))

    if key in contradictory_keys:
        return EVIDENCE_CONTRADICTORY, "Conflicts with another relevant provision on the same process or obligation."

    if sig.get("explicit_reference"):
        return EVIDENCE_DIRECT_SUPPORT, "Explicitly referenced clause identifier."

    subj_hits = len(query_subject & clause_tokens) if query_subject else 0
    subj_ratio = (subj_hits / max(1, len(query_subject))) if query_subject else 0.0
    facet_match = bool(query_facets & clause_facets) if query_facets else False

    # Broad whole-policy summary/overview without a narrow process filter keeps primary hits as direct support
    if is_broad_summary and not query_facets and not query_subject:
        if is_expanded:
            return EVIDENCE_RELATED_CONTEXT, "Surrounding section or neighbor context for broad summary."
        if score >= 0.12 or not is_expanded:
            return EVIDENCE_DIRECT_SUPPORT, "Representative operative clause for summary/overview."

    # Narrow/process-targeted query: separate same-process direct support from adjacent-process context vs unrelated noise
    if query_facets and clause_facets and not facet_match:
        adjacent = bool(
            (query_facets & _CLAIM_LIFECYCLE_FACETS)
            and (clause_facets & _CLAIM_LIFECYCLE_FACETS)
        )
        if is_expanded or (adjacent and (subj_hits >= 1 or score >= 0.15)):
            return EVIDENCE_RELATED_CONTEXT, "Adjacent lifecycle process or surrounding context; not a direct match for asked process."
        if subj_hits == 0:
            return EVIDENCE_IRRELEVANT, f"Unrelated domain/process ({', '.join(sorted(clause_facets))})."
        return EVIDENCE_RELATED_CONTEXT, "Mentions related topic terms but governs a different obligation or process."

    # Strong match on process facet or query subject
    if not is_expanded and (
        facet_match
        or (query_subject and (subj_ratio >= 0.5 or (subj_hits >= 1 and score >= 0.3)))
        or (not query_subject and not query_facets and score >= 0.35)
    ):
        return EVIDENCE_DIRECT_SUPPORT, "Matches queried process/subject terms directly."

    if is_expanded or facet_match or subj_hits >= 1 or score >= 0.25:
        if is_expanded:
            return EVIDENCE_RELATED_CONTEXT, f"Expanded context ({clause.get('_expansion_reason') or 'neighbor/definition'})."
        return EVIDENCE_RELATED_CONTEXT, "Partially overlaps query context without independently establishing the answer."

    return EVIDENCE_IRRELEVANT, "Low query-subject overlap and not contextually linked to direct support."


def consolidate_scoped_evidence(
    vector_context: Sequence[Dict[str, Any]],
    scoped_docs: Sequence[Dict[str, Any]],
    query: str,
    plan: Optional[Dict[str, Any]] = None,
    *,
    is_broad_overview: bool = False,
) -> Dict[str, Any]:
    """Classify, deduplicate, preserve provenance, detect conflicts, and separate generation vs display evidence."""
    cls_start = time.perf_counter()
    docs_by_key: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for d in scoped_docs:
        docs_by_key[(d["doc_id"], int(d.get("version") or 1))] = d

    clauses_by_doc: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for c in vector_context:
        key = (c.get("doc_id") or "", int(c.get("version") or 1))
        clauses_by_doc.setdefault(key, []).append(c)

    query_subject = set() if is_broad_overview else set(_tokens(query)) - _GENERIC_INSURANCE_TERMS
    query_facets = set() if is_broad_overview else _extract_process_facets(query)
    is_broad_summary = bool(
        is_broad_overview
        or (
            (plan or {}).get("intent") in ("SUMMARIZATION", "CROSS_DOCUMENT_SYNTHESIS")
            and not query_facets
            and len(query_subject) <= 1
        )
    )

    # First identify relevant candidates to avoid wasting conflict scans on unrelated noise
    pre_relevant: List[Tuple[Dict[str, Any], str]] = []
    for c in vector_context[:16]:
        label, _ = classify_clause_evidence(
            c, query, query_subject, query_facets, set(), is_broad_summary=is_broad_summary
        )
        if label != EVIDENCE_IRRELEVANT:
            pre_relevant.append((c, label))
    if not pre_relevant:
        pre_relevant = [(c, EVIDENCE_RELATED_CONTEXT) for c in vector_context[:10]]
    has_pre_direct = any(lbl == EVIDENCE_DIRECT_SUPPORT for _, lbl in pre_relevant)

    # Detect conflicts (both cross-doc and intra-doc) anchored in directly relevant provisions
    conflicts: List[Dict[str, Any]] = []
    seen_conflict_pairs = set()
    contradictory_keys = set()
    for i in range(len(pre_relevant)):
        a, lbl_a = pre_relevant[i]
        for j in range(i + 1, len(pre_relevant)):
            b, lbl_b = pre_relevant[j]
            if has_pre_direct and lbl_a != EVIDENCE_DIRECT_SUPPORT and lbl_b != EVIDENCE_DIRECT_SUPPORT:
                continue
            pair_key = tuple(sorted([
                f"{a.get('doc_id')}::{a.get('version')}::{a.get('id')}",
                f"{b.get('doc_id')}::{b.get('version')}::{b.get('id')}",
            ]))
            if pair_key in seen_conflict_pairs:
                continue
            conflict = _detect_clause_conflict(a, b)
            if conflict:
                seen_conflict_pairs.add(pair_key)
                conflicts.append(conflict)
                contradictory_keys.add((a.get("doc_id") or "", int(a.get("version") or 1), str(a.get("id") or "").casefold()))
                contradictory_keys.add((b.get("doc_id") or "", int(b.get("version") or 1), str(b.get("id") or "").casefold()))
                if len(conflicts) >= 5:
                    break
        if len(conflicts) >= 5:
            break

    # Classify every retrieved clause using conflict awareness
    classified_clauses: List[Tuple[Dict[str, Any], str, str]] = []
    irrelevant_count = 0
    for c in vector_context:
        label, reason = classify_clause_evidence(
            c, query, query_subject, query_facets, contradictory_keys, is_broad_summary=is_broad_summary
        )
        if label == EVIDENCE_IRRELEVANT:
            irrelevant_count += 1
        classified_clauses.append((c, label, reason))

    # Determine which selected docs contributed relevant (direct/contradictory, or contextual fallback) evidence
    docs_with_evidence: List[Dict[str, Any]] = []
    docs_without_evidence: List[Dict[str, Any]] = []
    relevant_doc_keys = set()
    for key, spec in docs_by_key.items():
        doc_classified = [(c, lbl, rsn) for c, lbl, rsn in classified_clauses if (c.get("doc_id") or "", int(c.get("version") or 1)) == key]
        direct_or_conflict = [c for c, lbl, _ in doc_classified if lbl in (EVIDENCE_DIRECT_SUPPORT, EVIDENCE_CONTRADICTORY)]
        non_irrel = [c for c, lbl, _ in doc_classified if lbl != EVIDENCE_IRRELEVANT]

        # When query asks a specific facet/subject, require at least one direct/contradictory hit (or contextual hit when broad)
        active_hits = direct_or_conflict if (query_facets or query_subject) else non_irrel
        if not active_hits and non_irrel and len(docs_by_key) == 1:
            active_hits = non_irrel

        if not active_hits and non_irrel:
            active_hits = [c for c in non_irrel if (c.get("_retrieval_signals") or {}).get("distance") is not None]

        if active_hits:
            relevant_doc_keys.add(key)
            docs_with_evidence.append({
                "doc_id": spec["doc_id"],
                "filename": spec.get("filename") or spec["doc_id"],
                "version": int(spec.get("version") or 1),
                "doc_type": spec.get("doc_type", "policy"),
                "clause_count": len(active_hits),
                "top_score": round(max(float(h.get("_retrieval_score") or 0.0) for h in active_hits), 3),
            })
        else:
            docs_without_evidence.append({
                "doc_id": spec["doc_id"],
                "filename": spec.get("filename") or spec["doc_id"],
                "version": int(spec.get("version") or 1),
                "doc_type": spec.get("doc_type", "policy"),
            })

    # Order generation evidence: DIRECT_SUPPORT / CONTRADICTORY first, then RELATED_CONTEXT; drop IRRELEVANT
    # (fallback cleanly if every single clause was IRRELEVANT so answerability/overview never breaks)
    rank_order = {
        EVIDENCE_CONTRADICTORY: 0,
        EVIDENCE_DIRECT_SUPPORT: 1,
        EVIDENCE_RELATED_CONTEXT: 2,
        EVIDENCE_IRRELEVANT: 3,
    }
    ordered_classified = sorted(
        classified_clauses,
        key=lambda tup: (rank_order.get(tup[1], 3), -float(tup[0].get("_retrieval_score") or 0.0)),
    )

    has_non_irrelevant = any(lbl != EVIDENCE_IRRELEVANT for _, lbl, _ in ordered_classified)
    grouped: List[Dict[str, Any]] = []
    fp_index: Dict[Tuple[str, Tuple[Tuple[str, float, str], ...]], int] = {}
    for c, label, reason in ordered_classified:
        if has_non_irrelevant and label == EVIDENCE_IRRELEVANT:
            continue
        doc_key = (c.get("doc_id") or "", int(c.get("version") or 1))
        if relevant_doc_keys and doc_key not in relevant_doc_keys and label == EVIDENCE_IRRELEVANT:
            continue
        text = (c.get("text") or "").strip()
        if not text:
            continue
        fp = (_text_fingerprint(text), _quantity_signature(text))
        source_ref = {
            "doc_id": c.get("doc_id"),
            "source_doc": c.get("source_doc") or c.get("doc_id"),
            "version": int(c.get("version") or 1),
            "clause_id": c.get("id"),
            "section": c.get("section", ""),
            "type": c.get("type", "policy"),
        }
        if fp in fp_index:
            item = grouped[fp_index[fp]]
            existing_ids = {(s["doc_id"], s["version"], s["clause_id"]) for s in item["sources"]}
            sig = (source_ref["doc_id"], source_ref["version"], source_ref["clause_id"])
            if sig not in existing_ids:
                item["sources"].append(source_ref)
            # Promote classification priority if merged item has stronger role
            if rank_order.get(label, 3) < rank_order.get(item["classification"], 3):
                item["classification"] = label
                item["classification_reason"] = reason
        else:
            fp_index[fp] = len(grouped)
            grouped.append({
                "primary": c,
                "text": text,
                "quantities": extract_quantities(text),
                "sources": [source_ref],
                "score": float(c.get("_retrieval_score") or 0.0),
                "classification": label,
                "classification_reason": reason,
            })

    direct_display_items = [
        g for g in grouped
        if g["classification"] in (EVIDENCE_DIRECT_SUPPORT, EVIDENCE_CONTRADICTORY)
    ]
    related_display_items = [
        g for g in grouped
        if g["classification"] == EVIDENCE_RELATED_CONTEXT
    ]

    # Build concise consolidated prompt context block with role labels
    lines: List[str] = []
    if len(docs_by_key) > 1:
        present_names = [f"{d['filename']} (v{d['version']})" for d in docs_with_evidence]
        missing_names = [f"{d['filename']} (v{d['version']})" for d in docs_without_evidence]
        lines.append(f"Selected documents with relevant retrieved evidence: {', '.join(present_names) or 'None'}")
        if missing_names:
            lines.append(f"Selected documents with NO relevant evidence retrieved for this query: {', '.join(missing_names)}")
        lines.append("")

    # Keep at least one high-ranked passage for every contributing document.
    prioritized = []
    covered_docs = set()
    for item in grouped:
        item_docs = {(source["doc_id"], source["version"]) for source in item["sources"]}
        if (item_docs & relevant_doc_keys) - covered_docs:
            prioritized.append(item)
            covered_docs.update(item_docs)
    prioritized_ids = {id(item) for item in prioritized}
    prompt_items = (prioritized + [item for item in grouped if id(item) not in prioritized_ids])[:max(12, len(prioritized))]
    for item in prompt_items:
        src_labels = [
            f"{s['source_doc']} v{s['version']} | Clause {s['clause_id']}"
            + (f" | {s['section']}" if s.get("section") else "")
            for s in item["sources"]
        ]
        corrob = " [CORROBORATED]" if len({s["doc_id"] for s in item["sources"]}) > 1 else ""
        role_tag = (
            " [CONFLICT]" if item["classification"] == EVIDENCE_CONTRADICTORY
            else " [RELATED CONTEXT]" if item["classification"] == EVIDENCE_RELATED_CONTEXT
            else ""
        )
        lines.append(f"- [{'; '.join(src_labels)}{corrob}{role_tag}] {item['text']}")

    formatted_context = "\n".join(lines).strip()
    conflicts_context = ""
    if conflicts:
        conflicts_context = "\n".join(f"- {conf['summary']}" for conf in conflicts)
    evidence_cls_ms = round((time.perf_counter() - cls_start) * 1000.0, 2)
    return {
        "evidence_items": grouped,
        "generation_evidence": grouped,
        "direct_display_items": direct_display_items,
        "related_display_items": related_display_items,
        "irrelevant_filtered_count": irrelevant_count,
        "evidence_classification_ms": evidence_cls_ms,
        "conflicts": conflicts,
        "docs_with_evidence": docs_with_evidence,
        "docs_without_evidence": docs_without_evidence,
        "formatted_context": formatted_context,
        "conflicts_context": conflicts_context,
        "context_chars": len(formatted_context) + len(conflicts_context),
    }


def build_mode_a_orchestrated_prompt(
    query: str,
    plan: Dict[str, Any],
    scoped_docs: Sequence[Dict[str, Any]],
    consolidation: Dict[str, Any],
    graph_context: Optional[Sequence[Dict[str, Any]]] = None,
    chat_history: Optional[Sequence[Dict[str, str]]] = None,
) -> str:
    """Build ONE consolidated prompt tailored to planned intent, answer_type, and document scope."""
    intent = plan.get("intent", "FACTUAL")
    answer_type = plan.get("answer_type", "DIRECT_ANSWER")
    doc_scope = plan.get("document_scope", "single_document")
    sub_questions = plan.get("sub_questions") or []

    doc_names = ", ".join(
        f"{d.get('filename') or d.get('doc_id')} (v{d.get('version', 1)})"
        for d in scoped_docs
    )

    history_str = ""
    if chat_history:
        history_str = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in chat_history)

    style_instructions = {
        "DIRECT_ANSWER": (
            "Respond with a concise direct answer first, followed by brief supporting details and exact "
            "clause citations (Document name + Clause ID)."
        ),
        "EXPLANATION": (
            "Provide a clear plain-language explanation grounded in the evidence under headings "
            "'## Explanation' and '## Key Implications', citing Document name and Clause IDs."
        ),
        "STEP_BY_STEP": (
            "Organise the answer under '## Procedural Steps' as numbered sequential steps (1., 2., 3., ...) "
            "grounded in the retrieved clauses, noting any deadlines or required documents."
        ),
        "CONDITIONAL_BREAKDOWN": (
            "Organise the answer using clear headings: '## Conditions & Eligibility', '## Coverage / Outcomes', "
            "and '## Exceptions & Exclusions', citing exact Clause IDs and numbers."
        ),
        "COMPARISON_TABLE": (
            "Present differences clearly using a Markdown comparison table under '## Document Comparison' "
            "(columns: Aspect | " + " | ".join(d.get("filename") or d.get("doc_id") for d in scoped_docs[:4]) + "), "
            "followed by '## Key Differences & Conflicts' citing exact Clause IDs."
        ),
        "KEY_POINTS": (
            "Present a curated, grouped bullet summary under '## Key Points' organized by topic, "
            "preserving exact numbers, limits, exceptions, and Clause citations."
        ),
        "MULTI_SECTION": (
            "Answer each part of the question under separate '## <Sub-topic>' headings. "
            "If evidence does not cover one sub-question, state that explicitly for that part."
        ),
        "CROSS_DOCUMENT_SYNTHESIS": (
            "Provide an integrated synthesis under '## Synthesized Findings' and, where provisions conflict "
            "or differ across documents, '## Document Attribution & Differences'. Attribute every claim "
            "to its originating document and clause. Do NOT invent hierarchy or assume one document overrides another."
        ),
    }

    guidance = style_instructions.get(answer_type, style_instructions["DIRECT_ANSWER"])
    if intent == "MULTI_PART" and len(sub_questions) >= 2:
        guidance += "\nAddress all parts: " + " | ".join(f"({i+1}) {sq}" for i, sq in enumerate(sub_questions))

    scope_rule = (
        f"You are answering strictly from the single selected document: {doc_names}."
        if doc_scope == "single_document"
        else (
            f"You are answering strictly from these selected documents: {doc_names}. "
            "Attribute every substantive point to its source document and Clause ID. "
            "Distinguish findings present in only one document from provisions corroborated by multiple documents. "
            "If two documents state conflicting numbers, deadlines, or obligations, explicitly highlight the conflict "
            "and cite both sources instead of silently merging them."
        )
    )

    missing_docs = consolidation.get("docs_without_evidence") or []
    if doc_scope == "multi_document" and missing_docs:
        missing_str = ", ".join(f"{d['filename']} (v{d['version']})" for d in missing_docs)
        scope_rule += (
            f"\nNote: No relevant clauses were retrieved from [{missing_str}] for this question; "
            "state that clearly in your answer so the user knows which selected documents contributed."
        )

    graph_block = ""
    if graph_context:
        g_lines = []
        for g in graph_context[:6]:
            for imp in g.get("impacts", [])[:4]:
                g_lines.append(
                    f"- Reg {imp.get('regulatory_id')} -> {imp.get('relationship')} -> "
                    f"Policy {imp.get('policy_id')}: {imp.get('reasoning')}"
                )
        if g_lines:
            graph_block = "\nVERIFIED GRAPH RELATIONSHIPS:\n" + "\n".join(g_lines) + "\n"

    return f"""You are a precise insurance and regulatory assistant.

SCOPE & GROUNDING RULES:
1. {scope_rule}
2. Use ONLY the retrieved evidence below. Never invent clause numbers, numerical limits, deadlines, or obligations.
3. Preserve exact numerical amounts, percentages, and deadlines from the source text.
4. Give a direct answer for every part the evidence supports. For the rest, state which detail or document lacks enough evidence, without inferring that the provision is absent.

RESPONSE STRUCTURE ({intent} -> {answer_type}):
{guidance}
{("DETECTED CONFLICTS / DIFFERENCES TO ADDRESS:\n" + consolidation["conflicts_context"] + "\n") if consolidation.get("conflicts_context") else ""}
DOCUMENT CLAUSE CONTEXT:
{consolidation.get("formatted_context", "")}
{graph_block}
Recent Conversation:
{history_str or "None"}

User Query: {query}

RESPONSE:"""


def _parse_markdown_sections(answer_text: str, answer_type: str, consolidation: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Convert generated Markdown answer + consolidated evidence into structured UI sections."""
    text = (answer_text or "").strip()
    if not text:
        return []

    raw_chunks = re.split(r"(?m)^#{2,3}\s+(.+?)\s*$", text)
    sections: List[Dict[str, Any]] = []

    if len(raw_chunks) == 1:
        sections.append({
            "type": answer_type,
            "title": "Direct Answer" if answer_type == "DIRECT_ANSWER" else answer_type.replace("_", " ").title(),
            "content": text,
        })
    else:
        lead = raw_chunks[0].strip()
        if lead:
            sections.append({
                "type": "DIRECT_ANSWER",
                "title": "Summary",
                "content": lead,
            })
        for idx in range(1, len(raw_chunks), 2):
            title = raw_chunks[idx].strip()
            body = raw_chunks[idx + 1].strip() if idx + 1 < len(raw_chunks) else ""
            if not body:
                continue
            sec_type = answer_type
            # Detect table or ordered list inside section cleanly for UI rendering hints
            if "|" in body and re.search(r"(?m)^\|.+\|$", body):
                sec_type = "COMPARISON_TABLE"
            elif re.search(r"(?m)^\s*\d+\.\s+", body):
                sec_type = "STEP_BY_STEP"
            sections.append({
                "type": sec_type,
                "title": title,
                "content": body,
            })

    # Attach clause citations and source document names detected inside each section
    clause_lookup: Dict[str, List[Dict[str, Any]]] = {}
    for item in consolidation.get("evidence_items", []):
        for s in item.get("sources", []):
            cid = str(s.get("clause_id") or "").strip()
            if cid:
                clause_lookup.setdefault(cid.casefold(), []).append(s)

    for sec in sections:
        refs = extract_explicit_clause_refs(sec.get("content", ""))
        matched_sources: List[str] = []
        seen_src = set()
        for ref in refs:
            for s in clause_lookup.get(ref.casefold(), []):
                name = s.get("source_doc") or s.get("doc_id")
                if name and name not in seen_src:
                    seen_src.add(name)
                    matched_sources.append(name)
        sec["citations"] = refs
        if matched_sources:
            sec["source_docs"] = matched_sources
            if len(matched_sources) == 1:
                sec["source_doc"] = matched_sources[0]

    return sections


def validate_mode_a_orchestration(
    answer_text: str,
    plan: Dict[str, Any],
    consolidation: Dict[str, Any],
    base_validation: Dict[str, Any],
) -> Dict[str, Any]:
    """Lightweight deterministic checks for multi-part coverage, attribution, and conflicts."""
    text = (answer_text or "").strip()
    sub_questions = plan.get("sub_questions") or []
    uncovered_parts: List[str] = []

    if plan.get("intent") == "MULTI_PART" and len(sub_questions) >= 2:
        ans_tokens = set(_tokens(text)) - _GENERIC_INSURANCE_TERMS
        for sq in sub_questions:
            sq_tokens = set(_tokens(sq)) - _GENERIC_INSURANCE_TERMS
            if sq_tokens and len(sq_tokens & ans_tokens) == 0:
                uncovered_parts.append(sq)

    docs_with_ev = consolidation.get("docs_with_evidence") or []
    attribution_present = True
    if len(docs_with_ev) > 1:
        lower_ans = text.casefold()
        mentioned_docs = sum(
            1 for d in docs_with_ev
            if (d.get("filename") or "").casefold() in lower_ans
            or (d.get("doc_id") or "").casefold() in lower_ans
        )
        attribution_present = mentioned_docs >= 1 and bool(base_validation.get("found_citations"))

    conflicts = consolidation.get("conflicts") or []
    adjusted_answer = text
    notes: List[str] = []
    if conflicts:
        lower_ans = text.casefold()
        unmentioned = [
            c for c in conflicts
            if str(c.get("clause_a") or "").casefold() not in lower_ans
            or str(c.get("clause_b") or "").casefold() not in lower_ans
        ]
        if unmentioned:
            label = "Difference note: " if plan.get("document_scope") == "single_document" else "Cross-document difference note: "
            notes.append(label + unmentioned[0]["summary"])

    missing_docs = consolidation.get("docs_without_evidence") or []
    if len(docs_with_ev) >= 1 and missing_docs and plan.get("document_scope") == "multi_document":
        lower_ans = text.casefold()
        already_disclosed = any(
            phrase in lower_ans
            for phrase in ("no relevant clauses", "did not contain relevant", "no applicable provisions")
        )
        if not already_disclosed:
            missing_names = [d["filename"] for d in missing_docs]
            notes.append(
                f"Scope note: No relevant clauses were found in {', '.join(missing_names)} for this question."
            )

    if uncovered_parts:
        notes.append(
            "Partial coverage note: Evidence for sub-question(s) could not be established cleanly: "
            + "; ".join(uncovered_parts[:2])
        )

    if notes:
        adjusted_answer = adjusted_answer.rstrip() + "\n\n" + "\n".join(notes)

    return {
        "answer": adjusted_answer,
        "uncovered_sub_questions": uncovered_parts,
        "multi_doc_attribution_ok": attribution_present,
        "conflicts_flagged": len(conflicts),
    }


def _format_display_evidence_item(grouped_item: Dict[str, Any]) -> Dict[str, Any]:
    primary = grouped_item["primary"]
    sources = grouped_item.get("sources") or []
    corroborated_by = [
        {
            "doc_id": s.get("doc_id"),
            "source_doc": s.get("source_doc") or s.get("doc_id"),
            "version": s.get("version", 1),
            "clause_id": s.get("clause_id"),
            "section": s.get("section", ""),
        }
        for s in sources[1:]
    ]
    return {
        "clause_id": primary.get("id"),
        "doc_id": primary.get("doc_id"),
        "source_doc": primary.get("source_doc") or primary.get("doc_id"),
        "version": primary.get("version", 1),
        "section": primary.get("section", ""),
        "excerpt": (primary.get("text") or "")[:450],
        "classification": grouped_item.get("classification", EVIDENCE_DIRECT_SUPPORT),
        "classification_reason": grouped_item.get("classification_reason", ""),
        **({"corroborated_by": corroborated_by} if corroborated_by else {}),
    }


def build_structured_mode_a_response(
    answer_text: str,
    plan: Dict[str, Any],
    consolidation: Dict[str, Any],
    vector_context: Sequence[Dict[str, Any]],
    limitations: Optional[str],
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """Build structured_answer separating concise supporting_evidence from expandable related_evidence."""
    sections = _parse_markdown_sections(answer_text, plan.get("answer_type", "DIRECT_ANSWER"), consolidation)
    cited_cf = {cid.casefold() for cid in extract_explicit_clause_refs(answer_text)}

    direct_items = list(consolidation.get("direct_display_items") or [])
    related_items = list(consolidation.get("related_display_items") or [])

    # Sort direct/contradictory display evidence so cited and contradictory provisions appear first
    def _display_sort_key(item: Dict[str, Any]) -> Tuple[int, int, float]:
        is_cited = any(str(s.get("clause_id") or "").casefold() in cited_cf for s in item.get("sources", []))
        is_conflict = item.get("classification") == EVIDENCE_CONTRADICTORY
        return (0 if is_cited else 1, 0 if is_conflict else 1, -float(item.get("score") or 0.0))

    direct_items.sort(key=_display_sort_key)
    related_items.sort(key=_display_sort_key)

    # Concise display support: direct + contradictory items only; fallback to cited related context only if empty
    if direct_items:
        supporting_evidence = [_format_display_evidence_item(it) for it in direct_items[:8]]
    elif related_items:
        supporting_evidence = [_format_display_evidence_item(it) for it in related_items[:4]]
        related_items = related_items[4:]
    else:
        supporting_evidence = [
            {
                "clause_id": c.get("id"),
                "doc_id": c.get("doc_id"),
                "source_doc": c.get("source_doc") or c.get("doc_id"),
                "version": c.get("version", 1),
                "section": c.get("section", ""),
                "excerpt": (c.get("text") or "")[:450],
                "classification": EVIDENCE_DIRECT_SUPPORT,
                "classification_reason": "Fallback retrieved evidence.",
            }
            for c in vector_context[:4]
        ]

    related_evidence = [_format_display_evidence_item(it) for it in related_items[:6]]

    return {
        "direct_answer": answer_text,
        "intent": plan.get("intent", "FACTUAL"),
        "answer_type": plan.get("answer_type", "DIRECT_ANSWER"),
        "response_depth": plan.get("response_depth", "standard"),
        "document_scope": plan.get("document_scope", "single_document"),
        "sections": sections,
        "conflicts": consolidation.get("conflicts", []),
        "document_scope_summary": {
            "docs_with_evidence": consolidation.get("docs_with_evidence", []),
            "docs_without_evidence": consolidation.get("docs_without_evidence", []),
        },
        "supporting_evidence": supporting_evidence,
        "related_evidence": related_evidence,
        "evidence_summary": {
            "generation_evidence_count": len(consolidation.get("generation_evidence") or []),
            "direct_support_count": sum(1 for g in direct_items if g.get("classification") == EVIDENCE_DIRECT_SUPPORT),
            "contradictory_count": sum(1 for g in direct_items if g.get("classification") == EVIDENCE_CONTRADICTORY),
            "related_context_count": len(related_evidence),
            "irrelevant_filtered_count": int(consolidation.get("irrelevant_filtered_count") or 0),
            "evidence_classification_ms": float(consolidation.get("evidence_classification_ms") or 0.0),
        },
        "limitations": limitations,
        "metrics": metrics,
    }
