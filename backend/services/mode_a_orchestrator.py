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
        sub_questions = split_sub_questions(q)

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
    """Detect material numerical or polarity contradiction between clauses from different documents."""
    if not a.get("doc_id") or a.get("doc_id") == b.get("doc_id"):
        return None
    text_a = a.get("text") or ""
    text_b = b.get("text") or ""
    if not text_a or not text_b:
        return None

    shared = _shared_subject_terms(
        f"{a.get('section', '')} {text_a}",
        f"{b.get('section', '')} {text_b}",
    )
    if len(shared) < 2:
        return None

    # 1. Numerical mismatch on compatible units with shared subject terms
    q_a = extract_quantities(text_a)
    q_b = extract_quantities(text_b)
    for qa in q_a:
        for qb in q_b:
            if qa.get("unit") == qb.get("unit"):
                if abs(float(qa["value"]) - float(qb["value"])) > 1e-6:
                    return {
                        "conflict_type": "numerical_difference",
                        "shared_topic": ", ".join(sorted(shared)[:4]),
                        "doc_a": a.get("source_doc") or a.get("doc_id"),
                        "doc_id_a": a.get("doc_id"),
                        "version_a": a.get("version", 1),
                        "clause_a": a.get("id"),
                        "value_a": qa["raw"],
                        "doc_b": b.get("source_doc") or b.get("doc_id"),
                        "doc_id_b": b.get("doc_id"),
                        "version_b": b.get("version", 1),
                        "clause_b": b.get("id"),
                        "value_b": qb["raw"],
                        "summary": (
                            f"{a.get('source_doc') or a.get('doc_id')} (Clause {a.get('id')}) specifies "
                            f"{qa['raw']}, whereas {b.get('source_doc') or b.get('doc_id')} "
                            f"(Clause {b.get('id')}) specifies {qb['raw']} regarding {', '.join(sorted(shared)[:3])}."
                        ),
                    }
    if _contradictory_limits(text_a, text_b):
        return {
            "conflict_type": "threshold_conflict",
            "shared_topic": ", ".join(sorted(shared)[:4]),
            "doc_a": a.get("source_doc") or a.get("doc_id"),
            "doc_id_a": a.get("doc_id"),
            "version_a": a.get("version", 1),
            "clause_a": a.get("id"),
            "doc_b": b.get("source_doc") or b.get("doc_id"),
            "doc_id_b": b.get("doc_id"),
            "version_b": b.get("version", 1),
            "clause_b": b.get("id"),
            "summary": (
                f"{a.get('source_doc') or a.get('doc_id')} (Clause {a.get('id')}) and "
                f"{b.get('source_doc') or b.get('doc_id')} (Clause {b.get('id')}) state differing limits "
                f"for {', '.join(sorted(shared)[:3])}."
            ),
        }

    # 2. Opposite coverage / obligation polarity on overlapping topic
    a_neg = bool(_NEGATIVE_COVERAGE_RE.search(text_a))
    b_neg = bool(_NEGATIVE_COVERAGE_RE.search(text_b))
    a_pos = bool(_POSITIVE_COVERAGE_RE.search(text_a))
    b_pos = bool(_POSITIVE_COVERAGE_RE.search(text_b))
    if (a_neg and b_pos and not b_neg) or (b_neg and a_pos and not a_neg):
        return {
            "conflict_type": "obligation_polarity_conflict",
            "shared_topic": ", ".join(sorted(shared)[:4]),
            "doc_a": a.get("source_doc") or a.get("doc_id"),
            "doc_id_a": a.get("doc_id"),
            "version_a": a.get("version", 1),
            "clause_a": a.get("id"),
            "doc_b": b.get("source_doc") or b.get("doc_id"),
            "doc_id_b": b.get("doc_id"),
            "version_b": b.get("version", 1),
            "clause_b": b.get("id"),
            "summary": (
                f"Potential conflict on {', '.join(sorted(shared)[:3])}: "
                f"{a.get('source_doc') or a.get('doc_id')} (Clause {a.get('id')}) and "
                f"{b.get('source_doc') or b.get('doc_id')} (Clause {b.get('id')}) express opposing "
                "coverage or restriction terms."
            ),
        }
    return None


def consolidate_scoped_evidence(
    vector_context: Sequence[Dict[str, Any]],
    scoped_docs: Sequence[Dict[str, Any]],
    query: str,
) -> Dict[str, Any]:
    """Deduplicate identical provisions while preserving provenance, differences, and conflicts."""
    docs_by_key: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for d in scoped_docs:
        docs_by_key[(d["doc_id"], int(d.get("version") or 1))] = d

    clauses_by_doc: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for c in vector_context:
        key = (c.get("doc_id") or "", int(c.get("version") or 1))
        clauses_by_doc.setdefault(key, []).append(c)

    query_subject = set(_tokens(query)) - _GENERIC_INSURANCE_TERMS
    docs_with_evidence: List[Dict[str, Any]] = []
    docs_without_evidence: List[Dict[str, Any]] = []
    relevant_doc_keys = set()
    for key, spec in docs_by_key.items():
        hits = clauses_by_doc.get(key, [])
        # Consider query-relevant hits vs context-expanded or unrelated low-score hits
        primary_hits = []
        for h in hits:
            if h.get("_context_expanded") and float(h.get("_retrieval_score") or 0.0) < 0.12:
                continue
            if query_subject:
                hit_tokens = set(_tokens(f"{h.get('section', '')} {h.get('text', '')}"))
                sig = h.get("_retrieval_signals") or {}
                if not (query_subject & hit_tokens) and float(h.get("_retrieval_score") or 0.0) < 0.35 and not sig.get("explicit_reference"):
                    continue
            primary_hits.append(h)

        if primary_hits:
            relevant_doc_keys.add(key)
            docs_with_evidence.append({
                "doc_id": spec["doc_id"],
                "filename": spec.get("filename") or spec["doc_id"],
                "version": int(spec.get("version") or 1),
                "doc_type": spec.get("doc_type", "policy"),
                "clause_count": len(primary_hits),
                "top_score": round(max(float(h.get("_retrieval_score") or 0.0) for h in primary_hits), 3),
            })
        else:
            docs_without_evidence.append({
                "doc_id": spec["doc_id"],
                "filename": spec.get("filename") or spec["doc_id"],
                "version": int(spec.get("version") or 1),
                "doc_type": spec.get("doc_type", "policy"),
            })

    # Group strictly identical provisions across documents, never merging different quantities.
    # If at least one selected document matched the query subject, exclude zero-relevance noise from unrelated docs.
    grouped: List[Dict[str, Any]] = []
    fp_index: Dict[Tuple[str, Tuple[Tuple[str, float, str], ...]], int] = {}
    for c in vector_context:
        doc_key = (c.get("doc_id") or "", int(c.get("version") or 1))
        if relevant_doc_keys and doc_key not in relevant_doc_keys:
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
        else:
            fp_index[fp] = len(grouped)
            grouped.append({
                "primary": c,
                "text": text,
                "quantities": extract_quantities(text),
                "sources": [source_ref],
                "score": float(c.get("_retrieval_score") or 0.0),
            })

    # Detect cross-doc conflicts/differences bounded across retrieved clauses
    conflicts: List[Dict[str, Any]] = []
    seen_conflict_pairs = set()
    active_list = list(vector_context[:14])
    for i in range(len(active_list)):
        for j in range(i + 1, len(active_list)):
            a = active_list[i]
            b = active_list[j]
            if a.get("doc_id") == b.get("doc_id"):
                continue
            pair_key = tuple(sorted([
                f"{a.get('doc_id')}::{a.get('id')}",
                f"{b.get('doc_id')}::{b.get('id')}",
            ]))
            if pair_key in seen_conflict_pairs:
                continue
            conflict = _detect_clause_conflict(a, b)
            if conflict:
                seen_conflict_pairs.add(pair_key)
                conflicts.append(conflict)
                if len(conflicts) >= 5:
                    break
        if len(conflicts) >= 5:
            break

    # Build concise consolidated prompt context block
    lines: List[str] = []
    if len(docs_by_key) > 1:
        present_names = [f"{d['filename']} (v{d['version']})" for d in docs_with_evidence]
        missing_names = [f"{d['filename']} (v{d['version']})" for d in docs_without_evidence]
        lines.append(f"Selected documents with relevant retrieved evidence: {', '.join(present_names) or 'None'}")
        if missing_names:
            lines.append(f"Selected documents with NO relevant evidence retrieved for this query: {', '.join(missing_names)}")
        lines.append("")

    for idx, item in enumerate(grouped[:12], start=1):
        src_labels = [
            f"{s['source_doc']} v{s['version']} | Clause {s['clause_id']}"
            + (f" | {s['section']}" if s.get("section") else "")
            for s in item["sources"]
        ]
        corrob = " [CORROBORATED]" if len({s["doc_id"] for s in item["sources"]}) > 1 else ""
        lines.append(f"- [{'; '.join(src_labels)}{corrob}] {item['text']}")

    formatted_context = "\n".join(lines).strip()
    conflicts_context = ""
    if conflicts:
        conflicts_context = "\n".join(f"- {conf['summary']}" for conf in conflicts)
    return {
        "evidence_items": grouped,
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
4. If the retrieved clauses do not contain enough evidence to answer part or all of the question, state that clearly.

RESPONSE STRUCTURE ({intent} -> {answer_type}):
{guidance}
{("MULTI-DOCUMENT CONFLICTS / DIFFERENCES TO ADDRESS:\n" + consolidation["conflicts_context"] + "\n") if consolidation.get("conflicts_context") else ""}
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
    if conflicts and plan.get("document_scope") == "multi_document":
        lower_ans = text.casefold()
        unmentioned = [
            c for c in conflicts
            if str(c.get("clause_a") or "").casefold() not in lower_ans
            or str(c.get("clause_b") or "").casefold() not in lower_ans
        ]
        if unmentioned:
            notes.append(
                "Cross-document difference note: " + unmentioned[0]["summary"]
            )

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


def build_structured_mode_a_response(
    answer_text: str,
    plan: Dict[str, Any],
    consolidation: Dict[str, Any],
    vector_context: Sequence[Dict[str, Any]],
    limitations: Optional[str],
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """Build backward-compatible structured_answer payload enriched with orchestrated sections."""
    sections = _parse_markdown_sections(answer_text, plan.get("answer_type", "DIRECT_ANSWER"), consolidation)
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
        "supporting_evidence": [
            {
                "clause_id": c.get("id"),
                "doc_id": c.get("doc_id"),
                "source_doc": c.get("source_doc") or c.get("doc_id"),
                "version": c.get("version", 1),
                "section": c.get("section", ""),
                "excerpt": (c.get("text") or "")[:450],
            }
            for c in vector_context[:10]
        ],
        "limitations": limitations,
        "metrics": metrics,
    }
