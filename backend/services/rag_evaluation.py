"""Reproducible RAG evaluation framework across Mode A, Mode B, Mode C, and Guardrails."""

from __future__ import annotations

import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from services.rag_guardrails import (
        ABSTENTION_MESSAGE,
        extract_explicit_clause_refs,
        extract_quantities,
        normalize_number_words,
    )
except ImportError:
    from backend.services.rag_guardrails import (
        ABSTENTION_MESSAGE,
        extract_explicit_clause_refs,
        extract_quantities,
        normalize_number_words,
    )


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> Optional[float]:
    if not relevant_ids:
        return None
    top_k = {str(cid).casefold() for cid in retrieved_ids[:k] if cid}
    rel = {str(cid).casefold() for cid in relevant_ids if cid}
    return len(top_k & rel) / len(rel)


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> Optional[float]:
    top_k = [str(cid).casefold() for cid in retrieved_ids[:k] if cid]
    if not top_k or not relevant_ids:
        return None
    rel = {str(cid).casefold() for cid in relevant_ids if cid}
    hits = sum(1 for cid in top_k if cid in rel)
    return hits / len(top_k)


def reciprocal_rank(retrieved_ids: Sequence[str], relevant_ids: Sequence[str]) -> Optional[float]:
    if not relevant_ids:
        return None
    rel = {str(cid).casefold() for cid in relevant_ids if cid}
    for rank, cid in enumerate(retrieved_ids, start=1):
        if str(cid).casefold() in rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> Optional[float]:
    if not relevant_ids:
        return None
    rel = {str(cid).casefold() for cid in relevant_ids if cid}
    dcg = 0.0
    seen = set()
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        key = str(cid).casefold()
        if key in rel and key not in seen:
            seen.add(key)
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def is_abstention_response(answer: str) -> bool:
    return bool(re.search(
        r"couldn['’]t find sufficient|could not find sufficient|insufficient.*information|"
        r"not available|not found in the selected",
        answer or "",
        re.IGNORECASE,
    ))


def evaluate_case_result(case: Dict[str, Any], response: Dict[str, Any], k: int = 8) -> Dict[str, Any]:
    """Score one RAG query result against ground-truth expectations."""
    answer = response.get("answer") or ""
    ctx = response.get("context_used") or {}
    retrieved = ctx.get("retrieved_clauses") or []
    retrieved_ids = [
        f"{c.get('doc_id')}::{c.get('id')}" if case.get("mode") == "mode_b_inter_doc" else str(c.get("id"))
        for c in retrieved
    ]
    if case.get("mode") == "mode_c_inter_version":
        retrieved_ids = list(dict.fromkeys(retrieved_ids))
    if case.get("mode") == "mode_b_inter_doc":
        relevant_ids = [f"{d}::{cid}" for d, cid in case.get("relevant_doc_clauses", [])]
    else:
        relevant_ids = list(case.get("relevant_clauses", []))

    abstained = is_abstention_response(answer) or bool(ctx.get("abstained"))
    should_abstain = bool(case.get("should_abstain", False))

    # Retrieval metrics (only on answerable queries with annotated relevant clauses)
    rec = recall_at_k(retrieved_ids, relevant_ids, k) if not should_abstain else None
    prec = precision_at_k(retrieved_ids, relevant_ids, k) if not should_abstain else None
    mrr = reciprocal_rank(retrieved_ids, relevant_ids) if not should_abstain else None
    ndcg = ndcg_at_k(retrieved_ids, relevant_ids, k) if not should_abstain else None
    full_coverage = (rec == 1.0) if rec is not None else None

    # Answer correctness & comparison accuracy
    norm_ans = normalize_number_words(answer).casefold()
    expected_terms = [normalize_number_words(t).casefold() for t in case.get("expected_terms", [])]
    forbidden_terms = [normalize_number_words(t).casefold() for t in case.get("forbidden_terms", [])]

    terms_ok = all(t in norm_ans for t in expected_terms) if expected_terms else True
    no_forbidden = all(t not in norm_ans for t in forbidden_terms) if forbidden_terms else True

    if should_abstain:
        answer_correct = abstained and no_forbidden
    else:
        answer_correct = (not abstained) and terms_ok and no_forbidden

    # Citation accuracy & faithfulness
    ungrounded_citations = ctx.get("ungrounded_citations", [])
    ungrounded_numbers = ctx.get("ungrounded_numbers", [])
    expected_citations = [str(c).casefold() for c in case.get("expected_citations", [])]
    if should_abstain:
        citation_accurate = True if not ungrounded_citations else False
    elif expected_citations:
        citation_accurate = all(ec in norm_ans for ec in expected_citations) and len(ungrounded_citations) == 0
    else:
        citation_accurate = len(ungrounded_citations) == 0

    unsupported_claim = bool(ungrounded_citations or ungrounded_numbers or (not no_forbidden))

    # Numerical accuracy
    expected_numbers = [normalize_number_words(n).casefold() for n in case.get("expected_numbers", [])]
    if expected_numbers:
        numerical_ok = all(n in norm_ans for n in expected_numbers) and len(ungrounded_numbers) == 0
    elif should_abstain:
        numerical_ok = len(ungrounded_numbers) == 0
    else:
        numerical_ok = None

    # Mode B / C label or comparison checks
    comparison_ok = None
    if case.get("mode") in ("mode_b_inter_doc", "mode_c_inter_version") and not should_abstain:
        expected_labels = case.get("expected_labels", [])
        if case.get("mode") == "mode_c_inter_version":
            v_labels = ctx.get("version_labels") or {}
            labels_ok = True
            for label_key, expected_ids in case.get("expected_version_labels", {}).items():
                actual = v_labels.get(label_key, [])
                if label_key in ("SPLIT", "MERGED"):
                    flat = [tuple(x.get("source", [])) for x in actual]
                    if not all(tuple(eid) in flat for eid in expected_ids):
                        labels_ok = False
                else:
                    actual_set = {str(x).casefold() for x in actual}
                    if not all(str(eid).casefold() in actual_set for eid in expected_ids):
                        labels_ok = False
            comparison_ok = labels_ok and answer_correct
        else:
            align_labels = (ctx.get("alignment_summary") or {}).get("labels", [])
            labels_ok = all(lbl in align_labels for lbl in expected_labels) if expected_labels else True
            comparison_ok = labels_ok and answer_correct

    # Scope isolation check (no leaked doc IDs in retrieved clauses or answer)
    allowed_doc_ids = {str(d).casefold() for d in case.get("allowed_doc_ids", [])}
    leaked = False
    if allowed_doc_ids:
        for rc in retrieved:
            if str(rc.get("doc_id") or "").casefold() not in allowed_doc_ids:
                leaked = True
                break

    return {
        "id": case["id"],
        "mode": case["mode"],
        "group": case.get("group", case["mode"]),
        "should_abstain": should_abstain,
        "abstained": abstained,
        "recall_at_k": rec,
        "precision_at_k": prec,
        "mrr": mrr,
        "ndcg_at_k": ndcg,
        "relevant_clause_coverage": full_coverage,
        "answer_correct": answer_correct,
        "citation_accurate": citation_accurate,
        "unsupported_claim": unsupported_claim,
        "numerical_accurate": numerical_ok,
        "comparison_accurate": comparison_ok,
        "scope_leaked": leaked,
        "evidence_strength": ctx.get("evidence_strength"),
    }


def _avg(values: List[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in values if v is not None]
    return round(sum(clean) / len(clean), 4) if clean else None


def aggregate_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute retrieval, answer-quality, and abstention metrics per mode."""
    by_mode: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        by_mode.setdefault(r["mode"], []).append(r)

    summary: Dict[str, Any] = {}
    for mode, items in sorted(by_mode.items()):
        unanswerable = [i for i in items if i["should_abstain"]]
        answerable = [i for i in items if not i["should_abstain"]]

        tp_abstain = sum(1 for i in unanswerable if i["abstained"])
        fn_abstain = sum(1 for i in unanswerable if not i["abstained"])
        fp_abstain = sum(1 for i in answerable if i["abstained"])
        tn_answered = sum(1 for i in answerable if not i["abstained"])

        ans_det_prec = (
            round(tn_answered / (tn_answered + fn_abstain), 4)
            if (tn_answered + fn_abstain) > 0 else None
        )
        ans_det_rec = (
            round(tn_answered / len(answerable), 4)
            if answerable else None
        )

        summary[mode] = {
            "total_cases": len(items),
            "answerable_cases": len(answerable),
            "unanswerable_cases": len(unanswerable),
            "retrieval": {
                "recall_at_k": _avg([i["recall_at_k"] for i in items]),
                "precision_at_k": _avg([i["precision_at_k"] for i in items]),
                "mrr": _avg([i["mrr"] for i in items]),
                "ndcg_at_k": _avg([i["ndcg_at_k"] for i in items]),
                "relevant_clause_coverage": _avg([1.0 if i["relevant_clause_coverage"] else 0.0 for i in items if i["relevant_clause_coverage"] is not None]),
            },
            "answer_quality": {
                "answer_correctness": _avg([1.0 if i["answer_correct"] else 0.0 for i in items]),
                "evidence_support_rate": _avg([0.0 if i["unsupported_claim"] else 1.0 for i in items]),
                "citation_accuracy": _avg([1.0 if i["citation_accurate"] else 0.0 for i in items]),
                "unsupported_claim_rate": _avg([1.0 if i["unsupported_claim"] else 0.0 for i in items]),
                "numerical_accuracy": _avg([1.0 if i["numerical_accurate"] else 0.0 for i in items if i["numerical_accurate"] is not None]),
                "comparison_accuracy": _avg([1.0 if i["comparison_accurate"] else 0.0 for i in items if i["comparison_accurate"] is not None]),
                "scope_leakage_rate": _avg([1.0 if i["scope_leaked"] else 0.0 for i in items]),
            },
            "abstention": {
                "correct_abstention_rate": round(tp_abstain / len(unanswerable), 4) if unanswerable else None,
                "false_abstention_rate": round(fp_abstain / len(answerable), 4) if answerable else None,
                "answerability_precision": ans_det_prec,
                "answerability_recall": ans_det_rec,
            },
        }
    return summary
