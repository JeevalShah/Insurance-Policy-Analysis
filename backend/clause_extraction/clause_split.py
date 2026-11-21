"""Backward-compatible clause extraction with page and hierarchy metadata."""

import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("HierarchicalClauseExtractor")


class HierarchicalClauseExtractor:
    """Split regulatory and policy text while retaining source-page spans."""

    def __init__(self, pattern: Optional[str] = None):
        self.dotted_pattern = re.compile(
            pattern or r"^(?:(?:clause|section|sec\.?|regulation|reg\.?|paragraph|para\.?)\s*)?(\d{1,3}(?:\.\d{1,3})+)[.)]?\s*(.*)$",
            re.IGNORECASE,
        )
        self.section_pattern = re.compile(r"^(\d+)\.\s+([A-Z][A-Z\s()’'\-]{3,})$")
        self.single_digit_pattern = re.compile(r"^(?:(?:clause|section|sec\.?|regulation|reg\.?|paragraph|para\.?)\s*)?(\d{1,3})[.)]\s+(.*)$", re.IGNORECASE)
        self.named_number_pattern = re.compile(r"^(?:clause|section|sec\.?|regulation|reg\.?|paragraph|para\.?)\s+(\d{1,3}(?:\.\d{1,3})*(?:\([0-9A-Za-zivxlcdm]+\))*)\s*(?:[.):\-–—])\s*(.*)$", re.IGNORECASE)
        self.subclause_pattern = re.compile(
            r"^(?:\(([0-9]+|[a-z]|[ivxlcdm]{1,8})\)|([ivxlcdm]{1,8}|[a-z])[.)])\s*(.*)$", re.IGNORECASE
        )
        self.annexure_pattern = re.compile(r"^(ANNEX(?:URE)?|SCHEDULE|APPENDIX)\s*([A-Z0-9IVXLCDM.-]*)\s*[:.)-]?\s*(.*)$", re.IGNORECASE)

    def extract(self, text: str) -> List[Dict[str, Any]]:
        if not text or not text.strip():
            return []
        return self._extract_lines([(line, None) for line in text.splitlines()])

    def extract_pages(self, pages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract clauses from parser page records without losing provenance."""
        lines: List[Tuple[str, Optional[int]]] = []
        for page in pages:
            page_num = page.get("page")
            try:
                page_num = int(page_num) if page_num is not None else None
            except (TypeError, ValueError):
                page_num = None
            lines.extend((line, page_num) for line in str(page.get("text", "")).splitlines())
        return self._extract_lines(lines)

    def _extract_lines(self, lines: List[Tuple[str, Optional[int]]]) -> List[Dict[str, Any]]:
        clauses: List[Dict[str, Any]] = []
        current_id: Optional[str] = "Preamble"
        current_section: Optional[str] = None
        current_parent: Optional[str] = None
        current_text: List[str] = []
        start_page: Optional[int] = None
        end_page: Optional[int] = None
        annexure: Optional[str] = None

        def finalize(next_id: Optional[str], page: Optional[int], section: Optional[str], parent: Optional[str]):
            nonlocal current_id, current_text, start_page, end_page, current_section, current_parent
            text = "\n".join(current_text).strip()
            if current_id and (current_id != "Preamble" or text):
                if re.search(r"\([^)]+\)$", current_id):
                    parent_id = re.sub(r"\([^)]+\)$", "", current_id)
                elif "." in current_id:
                    parent_id = current_id.rsplit(".", 1)[0]
                else:
                    parent_id = None
                item: Dict[str, Any] = {
                    "clause_id": current_id,
                    "parent_id": current_parent if current_parent is not None else parent_id,
                    "section": current_section if current_section is not None else section,
                    "text": text,
                }
                if start_page is not None:
                    item["page_start"] = start_page
                if end_page is not None:
                    item["page_end"] = end_page
                if annexure:
                    item["annexure"] = annexure
                clauses.append(item)
            current_id = next_id
            current_text = []
            start_page = page
            end_page = page
            current_section = section
            current_parent = parent

        for line, page_num in lines:
            stripped = line.strip()
            if not stripped:
                continue
            annex_match = self.annexure_pattern.match(stripped)
            if annex_match:
                annexure = " ".join(part for part in annex_match.groups() if part).strip()
                next_id = "ANNEXURE:" + (annex_match.group(2) or annex_match.group(1)).upper()
                finalize(next_id, end_page, next_id, current_id)
                start_page = end_page = page_num
                current_text.append(stripped)
                continue

            named = self.named_number_pattern.match(stripped)
            dotted = self.dotted_pattern.match(stripped)
            single = self.single_digit_pattern.match(stripped)
            section_match = self.section_pattern.match(stripped)

            matched_id = None
            heading_text = stripped
            if named:
                matched_id, body = named.group(1), named.group(2)
                heading_text = f"{matched_id} {body}".strip()
            elif dotted:
                matched_id, body = dotted.group(1), dotted.group(2)
                heading_text = f"{matched_id} {body}".strip()
            elif section_match:
                matched_id = section_match.group(1)
            elif single:
                matched_id, body = single.group(1), single.group(2)
                heading_text = f"{matched_id}. {body}".strip()

            if matched_id:
                current_section = matched_id.split(".")[0]
                parent = matched_id.rsplit(".", 1)[0] if "." in matched_id else None
                finalize(matched_id, end_page, current_section, parent)
                start_page = end_page = page_num
                current_text.append(heading_text)
                continue

            sub = self.subclause_pattern.match(stripped)
            if sub and current_id and current_id != "Preamble":
                marker = sub.group(1) or sub.group(2)
                numeric_marker = marker.isdigit()
                current_marker = re.search(r"\(([^)]+)\)$", current_id)
                base_id = current_id
                if numeric_marker:
                    base_id = re.sub(r"(?:\([^)]+\))+$", "", current_id)
                elif current_marker:
                    current_value = current_marker.group(1)
                    marker_is_roman = marker.lower() in {"i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"}
                    current_is_roman = current_value.lower() in {"i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"}
                    if marker.isalpha() and not marker_is_roman and current_is_roman:
                        base_id = re.sub(r"(?:\([^)]+\))+$", "", current_id)
                    elif (marker.isalpha() and not marker_is_roman and current_value.isalpha() and not current_is_roman) or (marker_is_roman and current_is_roman):
                        base_id = current_id[:current_marker.start()]
                sub_id = f"{base_id}({marker})"
                parent_id = base_id
                finalize(sub_id, end_page, current_section, parent_id)
                start_page = end_page = page_num
                current_text.append(stripped)
                continue

            if page_num is not None:
                if start_page is None:
                    start_page = page_num
                end_page = page_num
            current_text.append(line)

        finalize(None, end_page, current_section, current_parent)
        return clauses


def split_into_clauses(text: str) -> List[Dict[str, Any]]:
    return HierarchicalClauseExtractor().extract(text)


def split_pages_into_clauses(pages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return HierarchicalClauseExtractor().extract_pages(pages)
