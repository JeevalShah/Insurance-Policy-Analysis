"""PDF text extraction with page provenance and bilingual-page handling.

English is the default output language for downstream indexing. The original
page text is retained in ``original_text`` for auditability and future
multilingual processing.
"""

import logging
import re
from collections import Counter
from threading import Lock, local
from typing import Any, Dict, List, Optional, Tuple

import pdfplumber

logger = logging.getLogger("PDFParsing")
_pdfminer_fallback_state = local()
_pdfminer_fallback_install_lock = Lock()


def _install_pdfminer_icc_fallback() -> None:
    """Retry malformed ICCBased color spaces without changing text extraction."""
    import pdfminer.pdfinterp as pdfinterp

    with _pdfminer_fallback_install_lock:
        current = pdfinterp.PDFPageInterpreter.init_resources
        if getattr(current, "_sentra_icc_fallback", False):
            return

        original_init_resources = current

        def init_resources_with_icc_fallback(interpreter, resources):
            if not getattr(_pdfminer_fallback_state, "ignore_missing_icc_n", False):
                return original_init_resources(interpreter, resources)
            try:
                return original_init_resources(interpreter, resources)
            except KeyError as exc:
                if exc.args != ("N",):
                    raise

            resource_dict = pdfinterp.dict_value(resources)
            colorspaces = resource_dict.get("ColorSpace")
            if colorspaces is None:
                raise KeyError("N")

            color_dict = pdfinterp.dict_value(colorspaces)
            safe_colors = {}
            removed_malformed_icc = False
            for color_name, spec in color_dict.items():
                resolved = pdfinterp.resolve1(spec)
                if isinstance(resolved, list) and len(resolved) >= 2:
                    try:
                        is_icc = pdfinterp.literal_name(resolved[0]) == "ICCBased"
                    except Exception:
                        is_icc = False
                    if is_icc:
                        profile = pdfinterp.stream_value(resolved[1])
                        if "N" not in profile:
                            removed_malformed_icc = True
                            continue
                safe_colors[color_name] = spec

            if not removed_malformed_icc:
                raise KeyError("N")

            # The ICC profile only describes drawing colors. Removing the
            # malformed color-space resource lets pdfminer continue reading
            # text while preserving all other page resources.
            safe_resources = dict(resource_dict)
            safe_resources["ColorSpace"] = safe_colors
            return original_init_resources(interpreter, safe_resources)

        init_resources_with_icc_fallback._sentra_icc_fallback = True
        pdfinterp.PDFPageInterpreter.init_resources = init_resources_with_icc_fallback


def _exception_chain_has_missing_icc_n(error: BaseException) -> bool:
    seen = set()
    current: Optional[BaseException] = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, KeyError) and current.args == ("N",):
            return True
        current = current.__cause__ or current.__context__
    return False


def _extract_with_icc_fallback(pdf_path: str, english_only: bool) -> List[Dict[str, Any]]:
    _install_pdfminer_icc_fallback()
    previous = getattr(_pdfminer_fallback_state, "ignore_missing_icc_n", False)
    _pdfminer_fallback_state.ignore_missing_icc_n = True
    try:
        return _extract_text_once(pdf_path, english_only)
    finally:
        _pdfminer_fallback_state.ignore_missing_icc_n = previous


def _script_counts(words: List[Dict[str, Any]]) -> Tuple[int, int]:
    latin = devanagari = 0
    for word in words:
        for char in word.get("text", ""):
            if char.isascii() and char.isalpha():
                latin += 1
            elif "\u0900" <= char <= "\u097f":
                devanagari += 1
    return latin, devanagari


def _word_text(words: List[Dict[str, Any]]) -> str:
    """Reassemble coordinate-bearing words in reading order."""
    rows: Dict[int, List[Dict[str, Any]]] = {}
    for word in words:
        row_key = round(float(word.get("top", 0)) / 3.0)
        rows.setdefault(row_key, []).append(word)
    lines = []
    for row in sorted(rows):
        line_words = sorted(rows[row], key=lambda item: float(item.get("x0", 0)))
        line = " ".join(str(item.get("text", "")) for item in line_words).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def _extract_english(page) -> Tuple[str, str, List[str], str]:
    """Choose an English column when geometry proves a parallel-column layout.

    If the page contains both scripts but columns cannot be distinguished with
    confidence, retain Latin-script words by line and emit a warning. This is
    deliberately page-local because Gazette layouts can change between pages.
    """
    raw = page.extract_text(x_tolerance=1.5, y_tolerance=3) or ""
    # Most uploaded policies and circulars are English-only. pdfplumber's
    # coordinate word extraction is substantially more expensive than text
    # extraction, so do not run it unless the extracted page actually contains
    # Devanagari that needs language/column selection.
    if not any("\u0900" <= char <= "\u097f" for char in raw):
        return raw, raw, [], "page_text"
    words = page.extract_words(x_tolerance=1.5, y_tolerance=3, use_text_flow=False) or []
    latin, devanagari = _script_counts(words)
    warnings: List[str] = []

    if devanagari == 0:
        return raw, raw, warnings, "page_text"
    if latin == 0:
        return "", raw, ["No English text detected on this page."], "english_unavailable"

    # Ignore the Gazette masthead/footer when inferring script columns; those
    # regions often contain English labels regardless of the body language.
    body_words = [
        w for w in words
        if float(page.height) * 0.08 <= float(w.get("top", 0)) <= float(page.height) * 0.94
    ]
    mid = float(page.width) / 2.0
    left = [w for w in body_words if (float(w.get("x0", 0)) + float(w.get("x1", 0))) / 2 < mid]
    right = [w for w in body_words if (float(w.get("x0", 0)) + float(w.get("x1", 0))) / 2 >= mid]
    left_latin, left_deva = _script_counts(left)
    right_latin, right_deva = _script_counts(right)

    # Require meaningful body text in each half and a strong script contrast.
    min_script_chars = 35
    left_english = left_latin >= min_script_chars and left_latin >= 2 * max(1, left_deva)
    right_english = right_latin >= min_script_chars and right_latin >= 2 * max(1, right_deva)
    left_hindi = left_deva >= min_script_chars and left_deva >= 2 * max(1, left_latin)
    right_hindi = right_deva >= min_script_chars and right_deva >= 2 * max(1, right_latin)
    if left_english and right_hindi:
        english_words = left
        method = "english_left_column"
    elif right_english and left_hindi:
        english_words = right
        method = "english_right_column"
    else:
        # Use text coordinates to separate mixed lines without deleting
        # characters from the original extracted source.
        english_words = []
        rows: Dict[int, List[Dict[str, Any]]] = {}
        for word in body_words:
            rows.setdefault(round(float(word.get("top", 0)) / 3.0), []).append(word)
        for row_words in rows.values():
            row_latin, row_deva = _script_counts(row_words)
            if row_latin == 0 or row_latin < row_deva:
                continue
            english_words.extend(
                w for w in row_words
                if not any("\u0900" <= c <= "\u097f" for c in w.get("text", ""))
            )
        method = "latin_word_fallback"
        warnings.append("Bilingual columns were not confidently separable; English words were selected by page line and script.")

    extracted = _word_text(english_words)
    if not extracted.strip():
        warnings.append("English text extraction returned no body text for a page containing multiple scripts.")
    return extracted, raw, warnings, method


def _normalized_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip().casefold()


def _has_table_cue(text: str) -> bool:
    """Return true only for a local, explicit table/annexure heading."""
    return bool(re.search(
        r"\b(?:annex(?:ure)?\s*(?:[-:]|[A-Z0-9])|appendix\s*(?:[-:]|[A-Z0-9])|"
        r"schedule\s*(?:[-:]|[A-Z0-9])|table\s+[A-Z0-9]+|"
        r"(?:sl|sr)\.?\s*no\.?\s+.{1,60}\b(?:particulars|description|date|circular)\b|"
        r"particulars\s+.{1,60}\b(?:details|description|date|circular)\b)",
        text,
        re.I,
    ))


def _strip_headers_footers(text: str, repeated_lines: Optional[set] = None) -> str:
    """Remove standalone page numbers and repeated page-edge boilerplate."""
    repeated_lines = repeated_lines or set()
    cleaned = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            cleaned.append(line)
        elif stripped.lower().startswith("page ") and "of" in stripped.lower():
            continue
        elif re.fullmatch(r"(?:xxx)?GID[HE]?xxx", stripped, re.I):
            continue
        elif re.fullmatch(r"\d{1,5}-\d{6}", stripped):
            continue
        elif stripped.isdigit() and len(stripped) <= 4:
            continue
        elif _normalized_line(stripped) in repeated_lines:
            continue
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


def _extract_text_once(pdf_path: str, english_only: bool = True) -> List[Dict[str, Any]]:
    """Extract text page-by-page, preserving original text and page metadata.

    ``text`` remains the compatibility field consumed by existing upload
    workflows. With the default, it contains English only on bilingual pages.
    """
    try:
        with pdfplumber.open(pdf_path) as pdf:
            interim = []
            edge_counts = Counter()
            for page_num, page in enumerate(pdf.pages, start=1):
                english, original, warnings, method = _extract_english(page)
                structured_tables = []
                table_lines = []
                # Table extraction uses geometric edge reconstruction and can
                # dominate runtime on long PDFs. A circular identifier appears
                # on nearly every page of some master circulars, so it must not
                # trigger table detection. Restrict it to pages with explicit
                # table/annexure structures or tabular column headings.
                table_hint = _has_table_cue(english)
                try:
                    # Table detection is expensive. Probe pages whose content
                    # signals annexures, schedules, or tabular circular lists.
                    table_data = (page.extract_tables() or []) if table_hint else []
                    for table_index, table in enumerate(table_data, start=1):
                        candidate_rows = []
                        for row_index, row in enumerate(table, start=1):
                            cells = []
                            for cell in row or []:
                                cell_text = re.sub(r"\s+", " ", str(cell or "")).strip()
                                if not cell_text:
                                    cells.append("")
                                    continue
                                latin_count = sum(c.isascii() and c.isalpha() for c in cell_text)
                                devanagari_count = sum("\u0900" <= c <= "\u097f" for c in cell_text)
                                cells.append(cell_text if latin_count >= devanagari_count else "")
                            if any(cells):
                                candidate_rows.append((row_index, cells))
                        # Single-row, single-cell detections are usually prose
                        # boxes or headings rather than a meaningful table.
                        populated_columns = max((sum(bool(cell) for cell in cells) for _, cells in candidate_rows), default=0)
                        if len(candidate_rows) >= 2 and populated_columns >= 2:
                            for row_index, cells in candidate_rows:
                                structured_tables.append({
                                    "page": page_num,
                                    "table_index": table_index,
                                    "row_index": row_index,
                                    "cells": cells,
                                })
                                row_text = " | ".join(cells).strip(" |")
                                if row_text and not all(cell.casefold() in english.casefold() for cell in cells if cell):
                                    table_lines.append(row_text)
                except Exception as table_error:
                    warnings.append(f"Table extraction warning: {type(table_error).__name__}.")
                if table_hint and not structured_tables:
                    warnings.append("Annexure/table cue found, but no structured multi-cell table was extracted from this page.")
                if table_lines:
                    english = (english.rstrip() + "\n" + "\n".join(table_lines)).strip()
                for line in set(english.splitlines()[:3] + english.splitlines()[-3:]):
                    normalized = _normalized_line(line)
                    if len(normalized) >= 8:
                        edge_counts[normalized] += 1
                interim.append({
                    "page": page_num,
                    "text": english if english_only else original,
                    "original_text": original,
                    "tables": structured_tables,
                    "extraction_method": method,
                    "warnings": warnings,
                })

            english_page_count = sum(bool(item["text"].strip()) for item in interim)
            threshold = max(2, (english_page_count + 1) // 2)
            repeated = {line for line, count in edge_counts.items() if count >= threshold}
            pages = []
            for item in interim:
                item["text"] = _strip_headers_footers(item["text"], repeated)
                pages.append(item)
        logger.info("Extracted %d pages from %s", len(pages), pdf_path)
        return pages
    except Exception as exc:
        if _exception_chain_has_missing_icc_n(exc):
            logger.debug(
                "Initial parse of %s hit an ICCBased profile missing /N; trying fallback",
                pdf_path,
            )
        else:
            logger.exception("Failed to parse PDF %s", pdf_path)
        raise


def extract_text(pdf_path: str, english_only: bool = True) -> List[Dict[str, Any]]:
    """Extract a PDF normally, retrying only malformed ICC profile failures."""
    try:
        return _extract_text_once(pdf_path, english_only)
    except Exception as exc:
        if not _exception_chain_has_missing_icc_n(exc):
            raise
        logger.warning(
            "Retrying %s after pdfminer found an ICCBased color profile without /N",
            pdf_path,
        )
        pages = _extract_with_icc_fallback(pdf_path, english_only)
        warning = "Malformed ICC color profile missing /N was ignored during PDF text extraction."
        for page in pages:
            page.setdefault("warnings", []).append(warning)
        return pages
