"""Bounded hybrid candidate ranking for regulatory-to-policy retrieval."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import re
from typing import Any, Dict, Iterable, List, Optional


_TOKEN_RE = re.compile(r"[a-z][a-z0-9-]{1,}", re.I)
_REFERENCE_RE = re.compile(
    r"\b(?:clause|section|regulation|rule|article)\s+([a-z]?\d+(?:\.\d+)*(?:(?:\([a-z0-9]+\))+(?=\W|$)|[a-z]?\b))",
    re.I,
)
_QUANTITY_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(hours?|days?|weeks?|months?|years?|%|percent)\b",
    re.I,
)
_ACTION_TERMS = {
    "approve", "cancel", "cover", "disclose", "exclude", "file", "investigate",
    "maintain", "notify", "pay", "process", "provide", "refund", "report",
    "respond", "settle", "submit", "verify", "issue", "renew", "appoint",
    "shall", "must", "required", "prohibited", "within", "maximum", "minimum",
}
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "clause", "clauses", "document", "documents", "for", "from", "has", "have",
    "in", "into", "is", "it", "its", "may", "of", "on", "or", "policy", "regulation",
    "regulations", "shall", "should", "that", "the", "their", "this", "to", "under",
    "was", "were", "which", "with", "within", "would", "must", "will",
}


def _get(value: Any, key: str, default=None):
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def _identity(clause: Any) -> str:
    return str(
        _get(clause, "stable_clause_id")
        or _get(clause, "clause_id")
        or _get(clause, "id")
        or ""
    )


def _tokens(text: str) -> List[str]:
    return [token.casefold() for token in _TOKEN_RE.findall(text or "") if token.casefold() not in _STOP_WORDS]


def _normalized_id(value: str) -> str:
    return re.sub(r"[^a-z0-9.]", "", (value or "").casefold())


def _doc_key(clause: Any) -> str:
    for key in ("doc_id", "source_doc", "document_id", "filename"):
        value = _get(clause, key)
        if value:
            return re.sub(r"\.(docx|pdf|txt)$", "", str(value).strip().casefold())
    return ""


def _quantity_unit(raw_unit: str) -> str:
    unit = (raw_unit or "").casefold().rstrip("s")
    return "%" if unit == "percent" else unit


class HybridCandidateRanker:
    """Ranks candidates without requiring one retrieval channel to succeed."""

    def __init__(self, clauses: Iterable[Any]):
        self.clauses = list(clauses)
        self.doc_tokens: List[Counter] = []
        self.postings = defaultdict(set)
        self.action_terms: List[set] = []
        self.quantity_units: List[set] = []
        self.identities: Dict[str, List[int]] = defaultdict(list)
        self.doc_identities: Dict[tuple, List[int]] = defaultdict(list)
        total_length = 0

        for index, clause in enumerate(self.clauses):
            tokens = Counter(_tokens(_get(clause, "text", "")))
            self.doc_tokens.append(tokens)
            total_length += sum(tokens.values())
            for token in tokens:
                self.postings[token].add(index)
            text = (_get(clause, "text", "") or "").casefold()
            self.action_terms.append({term for term in _ACTION_TERMS if re.search(rf"\b{re.escape(term)}\w*\b", text)})
            self.quantity_units.append({
                _quantity_unit(match.group(1))
                for match in _QUANTITY_RE.finditer(text)
            })
            doc_id = _doc_key(clause)
            for candidate_id in (
                _get(clause, "stable_clause_id"),
                _get(clause, "clause_id"),
                _get(clause, "id"),
            ):
                if candidate_id:
                    norm_id = _normalized_id(str(candidate_id))
                    self.identities[norm_id].append(index)
                    if doc_id:
                        self.doc_identities[(doc_id, norm_id)].append(index)

        self.average_length = total_length / max(1, len(self.clauses))

    def _bm25(self, query_terms: List[str], index: int) -> float:
        document = self.doc_tokens[index]
        length = sum(document.values())
        score = 0.0
        for term in set(query_terms):
            frequency = document.get(term, 0)
            if not frequency:
                continue
            document_frequency = len(self.postings.get(term, ()))
            inverse_frequency = math.log(
                1.0 + (len(self.clauses) - document_frequency + 0.5) / (document_frequency + 0.5)
            )
            denominator = frequency + 1.5 * (1.0 - 0.75 + 0.75 * length / max(1.0, self.average_length))
            score += inverse_frequency * frequency * 2.5 / denominator
        return score

    def rank(
        self,
        query: str,
        semantic_hits: Optional[List[Dict[str, Any]]] = None,
        limit: int = 12,
        exhaustive: bool = False,
        query_section: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if not self.clauses:
            return []

        semantic_hits = semantic_hits or []
        semantic_distances: Dict[int, float] = {}
        semantic_order = []
        for hit in semantic_hits:
            hit_id = _normalized_id(_identity(hit))
            if not hit_id:
                continue
            hit_doc = _doc_key(hit)
            indices = (
                self.doc_identities.get((hit_doc, hit_id))
                if hit_doc
                else None
            )
            if not indices:
                indices = self.identities.get(hit_id, [])
            for index in indices:
                distance = float(hit.get("distance", hit.get("_distance", 4.0)))
                semantic_distances[index] = min(distance, semantic_distances.get(index, float("inf")))
                semantic_order.append(index)

        query_terms = _tokens(query)
        lexical_candidates = set()
        for term in set(query_terms):
            lexical_candidates.update(self.postings.get(term, ()))
        lexical_scores = {index: self._bm25(query_terms, index) for index in lexical_candidates}
        lexical_order = sorted(lexical_scores, key=lambda i: (-lexical_scores[i], i))
        lexical_order = [index for index in lexical_order if lexical_scores[index] > 0]

        query_actions = {term for term in _ACTION_TERMS if re.search(rf"\b{re.escape(term)}\w*\b", query or "", re.I)}
        query_units = {
            _quantity_unit(match.group(1))
            for match in _QUANTITY_RE.finditer(query or "")
        }
        query_references = {_normalized_id(value) for value in _REFERENCE_RE.findall(query or "")}
        reference_indices = set()
        for reference in query_references:
            reference_indices.update(self.identities.get(reference, []))

        structured_scores = {}
        section_tokens = set(_tokens(query_section or ""))
        section = " ".join(_tokens(query_section or ""))
        for index, clause in enumerate(self.clauses):
            action_overlap = len(query_actions & self.action_terms[index]) / max(1, len(query_actions))
            quantity_overlap = len(query_units & self.quantity_units[index]) / max(1, len(query_units))
            cand_section_tokens = _tokens(_get(clause, "section", ""))
            candidate_section = " ".join(cand_section_tokens)
            if section and candidate_section:
                if section == candidate_section:
                    section_overlap = 1.0
                else:
                    cand_set = set(cand_section_tokens)
                    union_size = len(section_tokens | cand_set)
                    section_overlap = (len(section_tokens & cand_set) / union_size) if union_size else 0.0
            else:
                section_overlap = 0.0
            feature_score = action_overlap + quantity_overlap + section_overlap
            if feature_score:
                structured_scores[index] = feature_score

        semantic_order = sorted(set(semantic_order), key=lambda i: (semantic_distances.get(i, 4.0), i))
        lexical_top = lexical_order[:8]
        structured_top = sorted(structured_scores, key=lambda i: (-structured_scores[i], i))[:8]
        pool = set(semantic_order[:8]) | set(lexical_top) | set(structured_top) | reference_indices
        if exhaustive:
            pool.update(range(len(self.clauses)))
        if not pool:
            return []

        max_lexical = max((lexical_scores.get(i, 0.0) for i in pool), default=0.0)
        max_structured = max((structured_scores.get(i, 0.0) for i in pool), default=0.0)
        ranked = []
        for index in pool:
            distance = semantic_distances.get(index)
            semantic_score = max(0.0, 1.0 - min(4.0, distance) / 4.0) if distance is not None else 0.0
            lexical_score = lexical_scores.get(index, 0.0) / max_lexical if max_lexical else 0.0
            reference_score = 1.0 if index in reference_indices else 0.0
            feature_score = structured_scores.get(index, 0.0) / max_structured if max_structured else 0.0
            total = 0.42 * semantic_score + 0.40 * lexical_score + 0.24 * reference_score + 0.10 * feature_score
            ranked.append((total, index, {
                "semantic": round(semantic_score, 4),
                "lexical": round(lexical_score, 4),
                "explicit_reference": bool(reference_score),
                "context_features": round(feature_score, 4),
                "distance": distance,
            }))

        ranked.sort(key=lambda item: (-item[0], item[1]))
        if not exhaustive:
            ranked = ranked[:max(1, int(limit))]
        results = []
        for score, index, signals in ranked:
            item = dict(self.clauses[index]) if isinstance(self.clauses[index], dict) else {
                "clause_id": _get(self.clauses[index], "clause_id"),
                "stable_clause_id": _get(self.clauses[index], "stable_clause_id"),
                "text": _get(self.clauses[index], "text", ""),
                "doc_id": _get(self.clauses[index], "doc_id"),
                "section": _get(self.clauses[index], "section"),
                "parent_id": _get(self.clauses[index], "parent_id"),
            }
            item["_retrieval_score"] = round(score, 4)
            item["_retrieval_signals"] = signals
            results.append(item)
        return results
