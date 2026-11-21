"""Evidence-oriented metadata and cross-reference extraction for regulations."""

import re
from typing import Any, Dict, List, Optional


DOC_TYPE_PATTERNS = [
    ("master_circular", re.compile(r"\bmaster\s+circular\b", re.I)),
    ("circular", re.compile(r"\bcircular\b", re.I)),
    ("gazette_regulation", re.compile(r"\bregulations?\b|\bgazette\b|\bnotification\b", re.I)),
]
RELATION_PATTERNS = [
    ("REPEALS", re.compile(r"\b(?:hereby\s+)?repeal(?:s|ed|ing)?\b", re.I)),
    ("SUPERSEDES", re.compile(r"\bsupersed(?:e|es|ed|ing)\b", re.I)),
    ("AMENDS", re.compile(r"\bamend(?:s|ed|ment|ments|ing)?\b", re.I)),
    ("CONSOLIDATES", re.compile(r"\bconsolidat(?:e|es|ed|ing|ion)\b", re.I)),
    ("CLARIFIES", re.compile(r"\bclarif(?:y|ies|ied|ication|ications)\b", re.I)),
    ("ISSUED_UNDER", re.compile(r"\b(?:issued|made|framed|notified)\s+under\b", re.I)),
]
REGULATORY_ID = re.compile(
    r"\bIRDAI\s*/\s*[A-Z0-9&().-]+(?:\s*/\s*[A-Z0-9&().-]+){1,8}", re.I
)
DATE = re.compile(
    r"\b(\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}|\d{1,2}[./-]\d{1,2}[./-]\d{2,4})\b",
    re.I,
)
CLAUSE_REFERENCE = re.compile(
    r"\b(?:regulation|reg\.?|section|sec\.?|clause|paragraph|para\.?|schedule|chapter)\s+"
    r"(?:[IVXLCDM]+|\d+(?:\.\d+)*(?:\([A-Za-z0-9ivxlcdm]+\))*)",
    re.I,
)


def _unique(values: List[str]) -> List[str]:
    seen = set()
    result = []
    for value in values:
        key = re.sub(r"\s+", " ", value).strip().casefold()
        if key and key not in seen:
            seen.add(key)
            result.append(re.sub(r"\s+", " ", value).strip())
    return result


def _normalize_identifier(value: str) -> str:
    return re.sub(r"[.,;:]+$", "", re.sub(r"\s+", "", value or "")).upper()


def extract_document_metadata(
    text: str,
    filename: str = "",
    declared_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Infer document metadata from body text, retaining confidence/warnings."""
    lines = [re.sub(r"\s+", " ", line).strip() for line in (text or "").splitlines() if line.strip()]
    head = "\n".join(lines[:50])
    title_candidates = []
    for index, line in enumerate(lines[:50]):
        if not re.search(r"\b(?:master\s+circular|regulations?)\b", line, re.I):
            continue
        if re.fullmatch(r"(?:notification|extraordinary|published by authority)", line, re.I):
            continue
        candidate = line
        if index > 0 and re.match(r"^(?:and|of|for|in)\b", line, re.I):
            previous = lines[index - 1]
            if not re.search(r"\b(?:notification|extraordinary|published by authority)\b", previous, re.I):
                candidate = previous + " " + line
        elif line.endswith((",", ":", "-")) and index + 1 < len(lines):
            following = lines[index + 1]
            if re.fullmatch(r"(?:19|20)\d{2}", following) or re.match(r"^(?:and|on|of|for)\b", following, re.I):
                candidate = line + " " + following
        title_candidates.append(candidate.rstrip(" ,:-"))
    title = title_candidates[0] if title_candidates else next(
        (line for line in lines[:35] if re.search(r"\bcircular\b", line, re.I)),
        lines[0] if lines else filename,
    )
    issuer = "IRDAI" if re.search(r"\b(?:Insurance Regulatory and Development Authority of India|IRDAI)\b", head, re.I) else None
    kind = None
    for candidate, pattern in DOC_TYPE_PATTERNS:
        if pattern.search(head):
            kind = candidate
            break
    if declared_type and declared_type.lower() not in {"regulatory", "policy"}:
        kind = declared_type.lower()
    identifier_matches = list(REGULATORY_ID.finditer(head))
    primary_identifier = _normalize_identifier(identifier_matches[0].group(0)) if identifier_matches else None
    identifiers = [primary_identifier] if primary_identifier else []
    cited_identifiers = _unique([
        _normalize_identifier(match.group(0)) for match in identifier_matches[1:]
    ])
    dates = _unique([m.group(1) for m in DATE.finditer(head)])
    references = _unique([m.group(0) for m in CLAUSE_REFERENCE.finditer(text or "")])
    warnings = []
    if not title:
        warnings.append("Document title could not be identified from extracted English text.")
    if not kind:
        warnings.append("Document category could not be identified from extracted English text.")
    if not issuer:
        warnings.append("Issuing authority could not be identified from extracted English text.")
    return {
        "title": title or filename or "Unknown document",
        "document_type": kind or declared_type or "unknown",
        "declared_type": declared_type or "unknown",
        "issuer": issuer,
        "identifiers": identifiers,
        "primary_identifier": primary_identifier,
        "cited_identifiers": cited_identifiers,
        "issue_dates": dates,
        "effective_dates": _extract_effective_dates(head),
        "clause_references": references,
        "warnings": warnings,
    }


def _extract_effective_dates(text: str) -> List[str]:
    results = []
    for match in re.finditer(r"\b(?:come|comes|coming)\s+into\s+force\s+(?:on|from)?\s*([^.;\n]{3,60})", text, re.I):
        results.append(match.group(1).strip())
    for match in re.finditer(r"\beffective\s+(?:from|date)\s*[:]?\s*([^.;\n]{3,60})", text, re.I):
        results.append(match.group(1).strip())
    return _unique(results)


def extract_relationship_evidence(text: str, source_identifiers: Optional[List[str]] = None) -> List[Dict[str, str]]:
    """Find explicit relationship language with an exact regulatory ID nearby.

    Evidence is returned even when the cited target is not uploaded. Callers
    must resolve the identifier to a known document before writing a graph edge.
    """
    evidence = []
    source_ids = {_normalize_identifier(value) for value in (source_identifiers or [])}
    for relation, relation_pattern in RELATION_PATTERNS:
        for match in relation_pattern.finditer(text or ""):
            start, end = max(0, match.start() - 300), min(len(text), match.end() + 500)
            context = re.sub(r"\s+", " ", text[start:end]).strip()
            identifier_matches = list(REGULATORY_ID.finditer(context))
            identifier_match = min(
                identifier_matches,
                key=lambda item: abs((item.start() + item.end()) / 2 - (match.start() - start)),
                default=None,
            )
            if identifier_match:
                target_identifier = _normalize_identifier(identifier_match.group(0))
                if target_identifier in source_ids:
                    continue
                evidence.append({
                    "relationship": relation,
                    "target_identifier": target_identifier,
                    "evidence": context[:900],
                    "confidence": "explicit_reference",
                })
    # A cited IRDAI identifier is itself explicit evidence of a reference even
    # when no amendment/repeal verb accompanies it. Exclude the source's own ID.
    related_ids = {item["target_identifier"] for item in evidence}
    for match in REGULATORY_ID.finditer(text or ""):
        target_identifier = _normalize_identifier(match.group(0))
        if target_identifier in source_ids or target_identifier in related_ids:
            continue
        line_start = (text or "").rfind("\n", 0, match.start()) + 1
        line_end = (text or "").find("\n", match.end())
        if line_end < 0:
            line_end = len(text or "")
        evidence.append({
            "relationship": "REFERENCES",
            "target_identifier": target_identifier,
            "evidence": re.sub(r"\s+", " ", (text or "")[line_start:line_end]).strip()[:900],
            "confidence": "explicit_identifier_reference",
        })
    unique = {}
    for item in evidence:
        key = (item["relationship"], item["target_identifier"], item["evidence"])
        unique[key] = item
    return list(unique.values())
