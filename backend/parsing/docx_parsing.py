import logging
import re
from typing import List, Dict

try:
    import docx
except ImportError:
    docx = None  # docx library not installed; parsing will be skipped.

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("DOCXParsing")


def _script_counts(text: str):
    latin = sum(char.isascii() and char.isalpha() for char in text)
    devanagari = sum("\u0900" <= char <= "\u097f" for char in text)
    return latin, devanagari


def _english_only_text(text: str) -> str:
    """Retain English words from bilingual paragraphs without corrupting originals."""
    if not text or not any("\u0900" <= char <= "\u097f" for char in text):
        return text or ""
    latin, devanagari = _script_counts(text)
    if latin < devanagari:
        return ""
    return " ".join(
        token for token in re.findall(r"\S+", text)
        if not any("\u0900" <= char <= "\u097f" for char in token)
    )


def extract_text(docx_path: str, english_only: bool = True) -> List[Dict[str, str]]:
    """Extract text from a DOCX file.
    If the python-docx library is unavailable, raises ImportError.
    """
    if docx is None:
        logger.error("python-docx library not installed; cannot parse DOCX files.")
        raise ImportError("python-docx library is required for DOCX parsing.")
    try:
        document = docx.Document(docx_path)
        original_blocks: List[str] = []
        english_blocks: List[str] = []
        tables = []
        for para in document.paragraphs:
            if para.text.strip():
                original_blocks.append(para.text)
                selected = _english_only_text(para.text) if english_only else para.text
                if selected.strip():
                    english_blocks.append(selected)
        for table_index, table in enumerate(document.tables, start=1):
            for row_index, row in enumerate(table.rows, start=1):
                original_cells = [cell.text.strip() for cell in row.cells]
                if any(original_cells):
                    original_blocks.append(" | ".join(original_cells))
                    cells = [(_english_only_text(value) if english_only else value).strip() for value in original_cells]
                    if any(cells):
                        tables.append({"table_index": table_index, "row_index": row_index, "cells": cells})
                        english_blocks.append(" | ".join(cells))
        original_text = "\n".join(original_blocks)
        full_text = "\n".join(english_blocks if english_only else original_blocks)
        warnings = []
        if english_only and _script_counts(original_text)[1]:
            warnings.append("Bilingual DOCX content was filtered to English text; original text is retained separately.")
        logger.info("Extracted %d text blocks from %s", len(english_blocks), docx_path)
        return [{"page": 1, "text": full_text, "original_text": original_text, "tables": tables, "warnings": warnings, "extraction_method": "docx_english_filter" if english_only else "docx_full_text"}]
    except Exception as e:
        logger.error(f"Failed to parse DOCX {docx_path}: {e}")
        raise
    """
    Extracts text from a DOCX file. Returns a single-page-style list so the
    caller can treat DOCX and PDF sources uniformly (`for page in pages`).

    Args:
        docx_path (str): Path to the DOCX file.

    Returns:
        List[Dict[str, str]]: [{"page": 1, "text": full_document_text}]
    """
    try:
        document = docx.Document(docx_path)
        original_blocks: List[str] = []
        english_blocks: List[str] = []
        tables = []

        for para in document.paragraphs:
            if para.text.strip():
                original_blocks.append(para.text)
                selected = _english_only_text(para.text) if english_only else para.text
                if selected.strip():
                    english_blocks.append(selected)

        for table_index, table in enumerate(document.tables, start=1):
            for row_index, row in enumerate(table.rows, start=1):
                original_cells = [cell.text.strip() for cell in row.cells]
                if any(original_cells):
                    original_blocks.append(" | ".join(original_cells))
                    cells = [(_english_only_text(value) if english_only else value).strip() for value in original_cells]
                    if any(cells):
                        tables.append({"table_index": table_index, "row_index": row_index, "cells": cells})
                        english_blocks.append(" | ".join(cells))

        original_text = "\n".join(original_blocks)
        full_text = "\n".join(english_blocks if english_only else original_blocks)
        warnings = []
        if english_only and _script_counts(original_text)[1]:
            warnings.append("Bilingual DOCX content was filtered to English text; original text is retained separately.")
        logger.info("Extracted %d text blocks from %s", len(english_blocks), docx_path)
        return [{
            "page": 1,
            "text": full_text,
            "original_text": original_text,
            "tables": tables,
            "warnings": warnings,
            "extraction_method": "docx_english_filter" if english_only else "docx_full_text",
        }]
    except Exception as e:
        logger.error(f"Failed to parse DOCX {docx_path}: {e}")
        raise
