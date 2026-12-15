"""Bounded hybrid candidate ranking for regulatory-to-policy retrieval."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import re
from typing import Any, Dict, Iterable, List, Optional


_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9-]*", re.I)
_REFERENCE_RE = re.compile(
    r"\b(?:clause|section|regulation|rule|article)\s+((?:[a-z]+[_-])?\d+(?:\.\d+)*(?:(?:\([a-z0-9]+\))+(?=\W|$)|[a-z]?\b))|"
    r"\b((?:POL|REG|RULE|AMEND)[_-][A-Za-z0-9_.]+)\b",
    re.I,
)
_QUANTITY_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:(?:consecutive|continuous|calendar|working|business|clear|complete|full)\s+){0,2}"
    r"(hours?|hrs?|days?|weeks?|months?|years?|%|percent|inr|rs\.?|usd|\$)\b",
    re.I,
)
_ACTION_TERMS = {
    "approve", "cancel", "cover", "disclose", "exclude", "file", "investigate",
    "maintain", "notify", "pay", "process", "provide", "refund", "report",
    "respond", "settle", "submit", "verify", "issue", "renew", "appoint",
    "indemnify", "reimburse", "compensate", "acknowledge", "waive", "limit",
    "shall", "must", "required", "prohibited", "within", "maximum", "minimum",
}
_EXCEPTION_TERMS = {
    "except", "exception", "exceptions", "exclude", "excluded", "exclusion",
    "exclusions", "unless", "notwithstanding", "subject", "provided", "proviso",
    "prohibit", "prohibited", "without", "waiting", "deductible", "sublimit",
    "limitation", "restrictions", "not", "never", "neither", "nor",
}
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "clause", "clauses", "document", "documents", "for", "from", "has", "have",
    "in", "into", "is", "it", "its", "may", "of", "on", "or", "policy", "regulation",
    "regulations", "shall", "should", "that", "the", "their", "this", "to", "under",
    "was", "were", "which", "with", "would", "must", "will", "what", "which", "who",
    "whom", "whose", "where", "when", "why", "how", "does", "do", "did", "say",
    "mention", "tell", "about", "explain", "summarise", "summarize", "list",
    "compare", "comparison", "difference", "differences", "between", "both",
    "same", "provide", "provides", "there", "any", "all", "than", "but", "yet",
    "though", "although", "whereas", "while", "only", "also", "other", "such",
}

_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18",
    "nineteen": "19", "twenty": "20", "twenty-four": "24", "thirty": "30",
    "forty-eight": "48", "sixty": "60", "ninety": "90", "hundred": "100",
}

_SPELLING_MAP = {
    "hospitalisation": "hospitalization",
    "hospitalisations": "hospitalizations",
    "pre-authorisation": "preauthorization",
    "preauthorisation": "preauthorization",
    "pre-authorization": "preauthorization",
    "authorisation": "authorization",
    "authorised": "authorized",
    "organisation": "organization",
    "standardised": "standardized",
    "cancelled": "canceled",
    "utilisation": "utilization",
    "utilised": "utilized",
    "recognised": "recognized",
    "summarise": "summarize",
    "summarised": "summarized",
    "favour": "favor",
    "indemnified": "indemnify",
    "reimbursed": "reimburse",
    "reimbursement": "reimburse",
}

_CANONICAL_SYNONYMS = {
    "settle": {"settlement", "payout", "pay", "disburse", "indemnify", "reimburse", "turnaround"},
    "settlement": {"settle", "payout", "turnaround", "discharge"},
    "exclude": {"exclusion", "exclusions", "excluded", "except", "exception", "exempt", "omitted"},
    "exclusion": {"exclude", "excluded", "exception", "exempt", "limitation"},
    "eligible": {"eligibility", "qualify", "qualification", "entitled", "admissible"},
    "eligibility": {"eligible", "qualify", "qualification", "criteria"},
    "preauthorization": {"cashless", "preauth", "approval", "authorization"},
    "cashless": {"preauthorization", "network"},
    "waiting": {"moratorium", "deferral"},
    "grievance": {"complaint", "dispute", "redressal", "escalation"},
    "grace": {"renewal", "lapse"},
    "limit": {"cap", "maximum", "ceiling", "sublimit", "sum"},
    "deductible": {"excess", "copay", "copayment"},
    "deadline": {"within", "turnaround", "days", "hours", "months", "timeline"},
    "hospitalization": {"inpatient", "admission", "hospital"},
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


def _normalize_token(token: str) -> str:
    t = token.casefold().strip("-")
    if not t:
        return ""
    if t in _NUMBER_WORDS:
        return _NUMBER_WORDS[t]
    t = _SPELLING_MAP.get(t, t)
    # Light domain-preserving stemmer
    if t.endswith("ations") and len(t) > 8:
        t = t[:-6] + "e"
    elif t.endswith("ation") and len(t) > 7:
        t = t[:-5] + "e"
    elif t.endswith("ments") and len(t) > 7:
        t = t[:-5]
    elif t.endswith("ment") and len(t) > 6:
        t = t[:-4]
    elif t.endswith("ities") and len(t) > 7:
        t = t[:-5] + "y"
    elif t.endswith("ility") and len(t) > 7:
        t = t[:-5] + "le"
    elif t.endswith("ings") and len(t) > 6:
        t = t[:-4]
    elif t.endswith("ing") and len(t) > 5:
        t = t[:-3]
    elif t.endswith("ies") and len(t) > 4:
        t = t[:-3] + "y"
    elif t.endswith("ied") and len(t) > 4:
        t = t[:-3] + "y"
    elif t.endswith("ed") and len(t) > 4:
        t = t[:-2]
    elif t.endswith("es") and len(t) > 4 and not t.endswith(("ses", "xes", "zes", "ches", "shes")):
        t = t[:-1]
    elif t.endswith("es") and len(t) > 4:
        t = t[:-2]
    elif t.endswith("s") and len(t) > 3 and not t.endswith("ss"):
        t = t[:-1]
    return t


def _tokens(text: str, *, include_numbers: bool = False) -> List[str]:
    out: List[str] = []
    lowered = (text or "").casefold()
    for word, digit in _NUMBER_WORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", lowered):
            lowered = re.sub(rf"\b{re.escape(word)}\b", digit, lowered)
    for raw in _TOKEN_RE.findall(lowered):
        parts = [raw]
        if "-" in raw:
            parts.append(raw.replace("-", ""))
            parts.extend(p for p in raw.split("-") if p)
        for part in parts:
            low = part.casefold()
            if low in _STOP_WORDS:
                continue
            if not include_numbers and low.isdigit():
                continue
            if len(low) < 2 and not (include_numbers and low.isdigit()):
                continue
            norm = _normalize_token(low)
            if norm and norm not in _STOP_WORDS:
                out.append(norm)
    return out


def _expand_query_terms(tokens: List[str]) -> Dict[str, float]:
    """Return weighted query terms: 1.0 for original tokens, 0.55 for domain synonyms."""
    weights: Dict[str, float] = {}
    for tok in tokens:
        weights[tok] = max(weights.get(tok, 0.0), 1.0)
        for syn in _CANONICAL_SYNONYMS.get(tok, ()):
            norm_syn = _normalize_token(syn)
            if norm_syn and norm_syn not in _STOP_WORDS:
                weights[norm_syn] = max(weights.get(norm_syn, 0.0), 0.55)
    return weights


def _normalized_id(value: str) -> str:
    return re.sub(r"[^a-z0-9.]", "", (value or "").casefold())


def _doc_key(clause: Any) -> str:
    for key in ("doc_id", "source_doc", "document_id", "filename"):
        value = _get(clause, key)
        if value:
            return re.sub(r"\.(docx|pdf|txt)$", "", str(value).strip().casefold())
    return ""


def _quantity_unit(raw_unit: str) -> str:
    unit = (raw_unit or "").casefold().strip()
    if "day" in unit:
        return "day"
    if "hour" in unit or "hr" in unit:
        return "hour"
    if "week" in unit:
        return "week"
    if "month" in unit:
        return "month"
    if "year" in unit:
        return "year"
    if unit in ("%", "percent"):
        return "%"
    if unit in ("inr", "rs", "rs.", "$", "usd"):
        return "currency"
    return unit.rstrip("s")


class HybridCandidateRanker:
    """Ranks candidates without requiring one retrieval channel to succeed."""

    def __init__(self, clauses: Iterable[Any]):
        self.clauses = list(clauses)
        self.doc_tokens: List[Counter] = []
        self.section_tokens: List[set] = []
        self.postings = defaultdict(set)
        self.action_terms: List[set] = []
        self.exception_terms: List[set] = []
        self.quantity_units: List[set] = []
        self.quantity_pairs: List[set] = []
        self.identities: Dict[str, List[int]] = defaultdict(list)
        self.doc_identities: Dict[tuple, List[int]] = defaultdict(list)
        total_length = 0

        for index, clause in enumerate(self.clauses):
            raw_text = _get(clause, "text", "") or ""
            raw_section = _get(clause, "section", "") or ""
            first_line = raw_text.splitlines()[0] if raw_text else ""
            # Include section heading tokens in lexical index so section-scoped queries match
            text_toks = _tokens(raw_text, include_numbers=True)
            sec_toks = _tokens(raw_section, include_numbers=False)
            heading_toks = set(sec_toks) | (set(_tokens(first_line, include_numbers=False)) if len(first_line) < 90 else set())
            self.section_tokens.append(heading_toks)

            combined_toks = text_toks + sec_toks
            tokens = Counter(combined_toks)
            self.doc_tokens.append(tokens)
            total_length += sum(tokens.values())
            for token in tokens:
                self.postings[token].add(index)

            text = raw_text.casefold()
            self.action_terms.append({term for term in _ACTION_TERMS if re.search(rf"\b{re.escape(term)}\w*\b", text)})
            self.exception_terms.append({term for term in _EXCEPTION_TERMS if re.search(rf"\b{re.escape(term)}\w*\b", text)})
            units = set()
            pairs = set()
            for match in _QUANTITY_RE.finditer(text):
                u = _quantity_unit(match.group(2))
                units.add(u)
                pairs.add((match.group(1), u))
            self.quantity_units.append(units)
            self.quantity_pairs.append(pairs)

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

    def _bm25(self, query_weights: Dict[str, float], index: int) -> float:
        document = self.doc_tokens[index]
        length = sum(document.values())
        score = 0.0
        for term, weight in query_weights.items():
            frequency = document.get(term, 0)
            if not frequency:
                continue
            document_frequency = len(self.postings.get(term, ()))
            inverse_frequency = math.log(
                1.0 + (len(self.clauses) - document_frequency + 0.5) / (document_frequency + 0.5)
            )
            denominator = frequency + 1.5 * (1.0 - 0.75 + 0.75 * length / max(1.0, self.average_length))
            score += weight * inverse_frequency * frequency * 2.5 / denominator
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

        base_query_terms = _tokens(query, include_numbers=True)
        query_weights = _expand_query_terms(base_query_terms)
        lexical_candidates = set()
        for term in query_weights:
            lexical_candidates.update(self.postings.get(term, ()))
        lexical_scores = {index: self._bm25(query_weights, index) for index in lexical_candidates}
        lexical_order = sorted(lexical_scores, key=lambda i: (-lexical_scores[i], i))
        lexical_order = [index for index in lexical_order if lexical_scores[index] > 0]

        query_actions = {term for term in _ACTION_TERMS if re.search(rf"\b{re.escape(term)}\w*\b", query or "", re.I)}
        query_exceptions = {term for term in _EXCEPTION_TERMS if re.search(rf"\b{re.escape(term)}\w*\b", query or "", re.I)}
        query_units = {
            _quantity_unit(match.group(2))
            for match in _QUANTITY_RE.finditer(query or "")
        }
        query_references = {
            _normalized_id(m.group(1) or m.group(2))
            for m in _REFERENCE_RE.finditer(query or "")
            if (m.group(1) or m.group(2))
        }
        reference_indices = set()
        for reference in query_references:
            reference_indices.update(self.identities.get(reference, []))

        structured_scores = {}
        section_tokens = set(_tokens(query_section or ""))
        section = " ".join(_tokens(query_section or ""))
        query_base_set = set(base_query_terms)
        for index, clause in enumerate(self.clauses):
            action_overlap = (len(query_actions & self.action_terms[index]) / len(query_actions)) if query_actions else 0.0
            exception_overlap = (len(query_exceptions & self.exception_terms[index]) / len(query_exceptions)) if query_exceptions else 0.0
            quantity_overlap = (len(query_units & self.quantity_units[index]) / len(query_units)) if query_units else 0.0
            heading_overlap = (len(query_base_set & self.section_tokens[index]) / max(1, len(query_base_set))) if (query_base_set and self.section_tokens[index]) else 0.0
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
            feature_score = action_overlap + exception_overlap + quantity_overlap + section_overlap + 0.8 * heading_overlap
            if feature_score:
                structured_scores[index] = feature_score

        pool_width = max(12, int(limit) * 2)
        semantic_order = sorted(set(semantic_order), key=lambda i: (semantic_distances.get(i, 4.0), i))
        lexical_top = lexical_order[:pool_width]
        structured_top = sorted(structured_scores, key=lambda i: (-structured_scores[i], i))[:pool_width]
        pool = set(semantic_order[:pool_width]) | set(lexical_top) | set(structured_top) | reference_indices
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
            raw_bm25 = lexical_scores.get(index, 0.0)
            rel_lexical = raw_bm25 / max_lexical if max_lexical else 0.0
            sat_lexical = raw_bm25 / (raw_bm25 + 2.5) if raw_bm25 > 0 else 0.0
            matched_base = len(query_base_set & set(self.doc_tokens[index].keys()))
            matched_expanded = len(set(query_weights.keys()) & set(self.doc_tokens[index].keys()))
            query_coverage = (
                max(matched_base, 0.65 * matched_expanded) / max(1, len(query_base_set))
                if query_base_set else 0.0
            )
            lexical_score = 0.55 * rel_lexical + 0.45 * sat_lexical
            reference_score = 1.0 if index in reference_indices else 0.0
            feature_score = structured_scores.get(index, 0.0) / max_structured if max_structured else 0.0
            total = (
                0.38 * semantic_score
                + 0.36 * lexical_score
                + 0.10 * min(1.0, query_coverage)
                + 0.24 * reference_score
                + 0.12 * feature_score
            )
            ranked.append((total, index, {
                "semantic": round(semantic_score, 4),
                "lexical": round(lexical_score, 4),
                "raw_bm25": round(raw_bm25, 4),
                "query_coverage": round(min(1.0, query_coverage), 4),
                "matched_terms": matched_base,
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
