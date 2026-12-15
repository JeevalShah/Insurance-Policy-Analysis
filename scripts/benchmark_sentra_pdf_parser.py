#!/usr/bin/env python3
"""Benchmark Sentra's PDF parser on a small sample from a local PDF corpus.

Use PDFs downloaded from olmOCR-Bench, OHR-Bench, GovText/EOTA-OCR, or another
corpus. This script calls Sentra's existing PDF text parser only; it does not
run OCR/Patram, LLMs, embeddings, or graph ingestion.

Examples from the repository root:

    python scripts/benchmark_sentra_pdf_parser.py --pdf-dir path/to/pdfs --num-pdfs 10
    python scripts/benchmark_sentra_pdf_parser.py --pdf path/to/a.pdf --pdf path/to/b.pdf
    python scripts/benchmark_sentra_pdf_parser.py --pdf-dir path/to/pdfs --reference-dir path/to/page_text

Optional page-level text references are paired by filename:
``<pdf_stem>_<page>.txt`` (as in GovText). CER and word-overlap metrics are
reported only where a reference exists. For olmOCR-Bench, pass its category
JSONL with --olmocr-jsonl to score the supported checks against Sentra's
extracted text. This is a small-sample diagnostic, not the benchmark's official
full-corpus leaderboard score.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import re
import sys
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path,
                        help="Folder containing benchmark PDFs (searched recursively).")
    parser.add_argument("--pdf", action="append", type=Path, default=[],
                        help="Explicit PDF path; repeat to add files. Overrides --pdf-dir.")
    parser.add_argument("--num-pdfs", type=int, default=10,
                        help="Number of PDFs to sample (default: 10; use 0 for all).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Fixed random seed for reproducible sampling (default: 42).")
    parser.add_argument("--benchmark-name", default="custom",
                        help="Label stored in the report, e.g. olmOCR-Bench or GovText.")
    parser.add_argument("--reference-dir", type=Path,
                        help="Optional directory of paired .txt reference transcripts.")
    parser.add_argument("--olmocr-jsonl", type=Path,
                        help="Optional olmOCR-Bench category JSONL (e.g. bench_data/multi_column.jsonl).")
    parser.add_argument("--output-dir", type=Path, default=Path("sentra_pdf_benchmark"),
                        help="Directory for JSON report and extracted page text.")
    parser.add_argument("--english-only", action=argparse.BooleanOptionalAction, default=True,
                        help="Use Sentra's English-only extraction mode (default: on).")
    return parser.parse_args()


def select_pdfs(args: argparse.Namespace) -> list[Path]:
    if args.pdf:
        candidates = args.pdf
    elif args.pdf_dir:
        root = args.pdf_dir.resolve()
        if not root.is_dir():
            raise SystemExit(f"PDF folder not found: {root}")
        candidates = sorted(root.rglob("*.pdf"))
    else:
        raise SystemExit("Provide --pdf-dir or one or more --pdf paths.")

    paths = sorted({path.expanduser().resolve() for path in candidates})
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise SystemExit("PDF file(s) not found:\n  " + "\n  ".join(missing))
    if not paths:
        raise SystemExit("No PDFs found in the selected input.")
    if args.num_pdfs < 0:
        raise SystemExit("--num-pdfs must be zero (all) or a positive number.")
    if args.num_pdfs and len(paths) > args.num_pdfs:
        paths = sorted(random.Random(args.seed).sample(paths, args.num_pdfs))
    return paths


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    return " ".join(text.split())


def word_tokens(text: str) -> list[str]:
    return re.findall(r"[\w]+", unicodedata.normalize("NFKC", str(text)).casefold(), re.UNICODE)


def levenshtein_distance(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (left_char != right_char),
            ))
        previous = current
    return previous[-1]


def olm_normalize(text: str) -> str:
    text = re.sub(r"<br/?>", " ", str(text))
    text = re.sub(r"\*\*(.*?)\*\*|__(.*?)__", lambda m: m.group(1) or m.group(2), text)
    text = re.sub(r"</?[bi]>", "", text)
    text = re.sub(r"\s+", " ", text)
    text = unicodedata.normalize("NFC", text)
    for src, dst in {"‘": "'", "’": "'", "‚": "'", "“": '"', "”": '"', "„": '"',
                     "＿": "_", "–": "-", "—": "-", "‑": "-", "‒": "-", "−": "-", "µ": "μ"}.items():
        text = text.replace(src, dst)
    return text


def fuzzy_contains(query: str, content: str, max_diffs: int) -> bool:
    """Check for a near-substring match using bounded Levenshtein distance."""
    if query in content:
        return True
    return bool(fuzzy_positions(query, content, max_diffs, first_match=True))


def fuzzy_positions(
    query: str, content: str, max_diffs: int, first_match: bool = False
) -> list[int]:
    """Return starts of approximate substring matches in O(len(query)*len(content))."""
    if not query:
        return []
    positions: list[int] = []
    # Row zero is free to start at any content offset, making this a
    # semi-global edit-distance search (the query must match a substring).
    previous = [0] * (len(content) + 1)
    previous_start = list(range(len(content) + 1))
    for query_index, query_char in enumerate(query, start=1):
        current = [query_index] + [0] * len(content)
        current_start = [0] * (len(content) + 1)
        for content_index, content_char in enumerate(content, start=1):
            choices = (
                (previous[content_index] + 1, previous_start[content_index]),
                (current[content_index - 1] + 1, current_start[content_index - 1]),
                (previous[content_index - 1] + (query_char != content_char),
                 previous_start[content_index - 1]),
            )
            distance, start = min(choices, key=lambda item: item[0])
            current[content_index] = distance
            current_start[content_index] = start
        previous, previous_start = current, current_start
    for content_index in range(1, len(content) + 1):
        if previous[content_index] <= max_diffs:
            start = previous_start[content_index]
            if start not in positions:
                positions.append(start)
                if first_match:
                    return positions
    return positions


def exact_positions(query: str, content: str) -> list[int]:
    if not query:
        return []
    positions: list[int] = []
    offset = 0
    while True:
        found = content.find(query, offset)
        if found < 0:
            return positions
        positions.append(found)
        offset = found + 1


OLMOCR_CATEGORY_NAMES = {
    "baseline": "baseline_text_quality",
    "present": "required_text_presence",
    "absent": "forbidden_text_absence",
    "order": "reading_order",
    "table": "table_structure",
    "math": "math_content",
    "format": "formatting",
    "footnote": "footnote_structure",
}


def score_olmocr_tests(jsonl_path: Path, pdf_text: dict[str, dict[int, str]], selected_names: set[str]) -> dict[str, Any]:
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    relevant = [row for row in rows if Path(str(row.get("pdf", ""))).name in selected_names]
    results: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    total_relevant = len(relevant)
    for test_num, test in enumerate(relevant, start=1):
        kind = test.get("type", "")
        pdf_name = Path(str(test.get("pdf", ""))).name
        page = int(test.get("page", 1))
        content = olm_normalize(pdf_text.get(pdf_name, {}).get(page, ""))
        max_diffs = int(test.get("max_diffs", 0))
        passed: bool | None = None
        reason = ""
        failure_subcategory = None
        details: dict[str, Any] = {}
        if kind == "order":
            before = olm_normalize(test.get("before", ""))
            after = olm_normalize(test.get("after", ""))
            details = {
                "before_text": before,
                "after_text": after,
                "max_diffs": max_diffs,
            }
            # Most matches are exact; test them first before approximate matching.
            before_positions = exact_positions(before, content)
            after_positions = exact_positions(after, content)
            passed = any(a < b for a in before_positions for b in after_positions)
            if not passed:
                before_positions += [p for p in fuzzy_positions(before, content, max_diffs)
                                     if p not in before_positions]
                after_positions += [p for p in fuzzy_positions(after, content, max_diffs)
                                    if p not in after_positions]
                passed = any(a < b for a in before_positions for b in after_positions)
            if not passed:
                reason = "Expected the before text to occur before the after text."
                if not before_positions and not after_positions:
                    failure_subcategory = "both_text_anchors_missing_or_disrupted"
                elif not before_positions:
                    failure_subcategory = "before_text_anchor_missing_or_disrupted"
                elif not after_positions:
                    failure_subcategory = "after_text_anchor_missing_or_disrupted"
                else:
                    failure_subcategory = "both_anchors_found_but_wrong_order"
        elif kind in ("present", "absent"):
            query = olm_normalize(test.get("text", ""))
            if not test.get("case_sensitive", True):
                query, content = query.lower(), content.lower()
            if test.get("first_n") and test.get("last_n"):
                content = content[:int(test["first_n"])] + content[-int(test["last_n"]):]
            elif test.get("first_n"):
                content = content[:int(test["first_n"])]
            elif test.get("last_n"):
                content = content[-int(test["last_n"]):]
            found = fuzzy_contains(query, content, max_diffs)
            passed = found if kind == "present" else not found
            if not passed:
                reason = f"Text {'not found' if kind == 'present' else 'unexpectedly found'}: {query[:80]}"
        elif kind == "baseline":
            passed = any(ch.isalnum() for ch in content)
            if not passed:
                reason = "Extracted page has no alphanumeric text."
        else:
            skipped[kind or "unknown"] += 1
            continue
        category = OLMOCR_CATEGORY_NAMES.get(kind, f"other_{kind or 'unknown'}")
        results.append({
            "pdf": pdf_name,
            "page": page,
            "id": test.get("id"),
            "type": kind,
            "category": category,
            "passed": passed,
            "failure_subcategory": failure_subcategory,
            "failure_reason": reason or None,
            **details,
        })
        if test_num % 10 == 0 or test_num == total_relevant:
            print(f"  Scored {test_num}/{total_relevant} olmOCR checks…", flush=True)
    passed_count = sum(bool(row["passed"]) for row in results)
    category_counts: dict[str, dict[str, Any]] = {}
    failure_subcategory_counts: Counter[str] = Counter()
    for row in results:
        counts = category_counts.setdefault(row["category"], {
            "test_type": row["type"], "total": 0, "passed": 0, "failed": 0,
        })
        counts["total"] += 1
        counts["passed" if row["passed"] else "failed"] += 1
        if row["failure_subcategory"]:
            failure_subcategory_counts[row["failure_subcategory"]] += 1
    for counts in category_counts.values():
        counts["pass_rate"] = counts["passed"] / counts["total"] if counts["total"] else None
    return {
        "source_jsonl": str(jsonl_path.resolve()),
        "selected_pdfs_with_tests": len({Path(str(row.get("pdf", ""))).name for row in relevant}),
        "tests_found_for_sample": len(relevant),
        "tests_scored": len(results),
        "tests_passed": passed_count,
        "tests_failed": len(results) - passed_count,
        "test_pass_rate": passed_count / len(results) if results else None,
        "category_breakdown": category_counts,
        "failure_subcategory_breakdown": dict(failure_subcategory_counts),
        "skipped_unsupported_tests": dict(skipped),
        "scoring_note": "Diagnostic subset score. Supported checks are baseline, present, absent, and order; matching uses this script's standard-library fuzzy matching and is not the official olmOCR evaluator.",
        "results": results,
    }


def compare_text(extracted: str, reference: str) -> dict[str, Any]:
    out = normalize(extracted)
    ref = normalize(reference)
    edits = levenshtein_distance(out, ref)
    ref_tokens = word_tokens(reference)
    out_tokens = word_tokens(extracted)
    ref_counts = Counter(ref_tokens)
    out_counts = Counter(out_tokens)
    overlap = sum((ref_counts & out_counts).values())
    precision = overlap / sum(out_counts.values()) if out_tokens else 0.0
    recall = overlap / sum(ref_counts.values()) if ref_tokens else (1.0 if not out_tokens else 0.0)
    return {
        "reference_characters": len(ref),
        "sentra_characters": len(out),
        "character_edit_distance": edits,
        "character_error_rate": edits / len(ref) if ref else (0.0 if not out else 1.0),
        "reference_words": len(ref_tokens),
        "sentra_words": len(out_tokens),
        "word_overlap": overlap,
        "word_precision": precision,
        "word_recall": recall,
        "word_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }


def find_reference(reference_dir: Path | None, pdf_path: Path, page_num: int) -> Path | None:
    if reference_dir is None:
        return None
    # Page-level names match GovText/EOTA-OCR. Whole-document .txt is a fallback.
    for name in (f"{pdf_path.stem}_{page_num}.txt", f"{pdf_path.stem}_pg{page_num}.txt"):
        candidate = reference_dir / name
        if candidate.is_file():
            return candidate
    return None


def main() -> int:
    args = parse_args()
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        import pdfplumber
        from backend.parsing.pdf_parsing import extract_text
    except ImportError as exc:
        raise SystemExit(
            f"Import failed: {exc}\nRun from the repository root with Sentra's venv active."
        ) from exc

    pdfs = select_pdfs(args)
    olmocr_jsonl = args.olmocr_jsonl.expanduser().resolve() if args.olmocr_jsonl else None
    if olmocr_jsonl and not olmocr_jsonl.is_file():
        raise SystemExit(f"olmOCR-Bench JSONL not found: {olmocr_jsonl}")
    output_dir = args.output_dir.expanduser()
    if not output_dir.is_absolute():
        output_dir = Path.cwd() / output_dir
    text_dir = output_dir / "extracted_text"
    text_dir.mkdir(parents=True, exist_ok=True)
    reference_dir = args.reference_dir.expanduser().resolve() if args.reference_dir else None

    files: list[dict[str, Any]] = []
    benchmark_text: dict[str, dict[int, str]] = {}
    total_started = time.perf_counter()
    for file_num, pdf_path in enumerate(pdfs, start=1):
        print(f"[{file_num}/{len(pdfs)}] Parsing {pdf_path.name} …", flush=True)
        started = time.perf_counter()
        try:
            pages = extract_text(str(pdf_path), english_only=args.english_only)
        except Exception as exc:
            elapsed = time.perf_counter() - started
            files.append({
                "pdf": str(pdf_path),
                "size_bytes": pdf_path.stat().st_size,
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "parser_seconds": elapsed,
                "page_count": None,
                "pages_per_second": None,
                "words_per_second": None,
                "reference_pages_compared": 0,
            })
            print(f"  FAILED after {elapsed:.2f}s: {type(exc).__name__}: {exc}", flush=True)
            continue
        elapsed = time.perf_counter() - started
        benchmark_text[pdf_path.name] = {
            int(page.get("page", 0)): str(page.get("text", "") or "") for page in pages
        }

        relative_name = f"{file_num:03d}_{pdf_path.stem}"
        extracted_file = text_dir / f"{relative_name}.md"
        extracted_file.write_text(
            "".join(f"\n\n## Page {page['page']}\n\n{page.get('text', '')}" for page in pages),
            encoding="utf-8",
        )

        page_rows: list[dict[str, Any]] = []
        for page in pages:
            text = page.get("text", "") or ""
            row: dict[str, Any] = {
                "page": page.get("page"),
                "characters": len(text),
                "words": len(text.split()),
                "extraction_method": page.get("extraction_method", "unknown"),
                "warnings": page.get("warnings", []),
            }
            ref_path = find_reference(reference_dir, pdf_path, int(page.get("page", 0)))
            if ref_path:
                reference = ref_path.read_text(encoding="utf-8", errors="replace")
                row["reference_file"] = str(ref_path)
                row.update(compare_text(text, reference))
            page_rows.append(row)

        page_count = len(pages)
        total_words = sum(row["words"] for row in page_rows)
        nonempty = sum(row["characters"] > 0 for row in page_rows)
        ref_rows = [row for row in page_rows if "character_error_rate" in row]
        ref_chars = sum(row["reference_characters"] for row in ref_rows)
        char_edits = sum(row["character_edit_distance"] for row in ref_rows)
        ref_words = sum(row["reference_words"] for row in ref_rows)
        word_overlap = sum(row["word_overlap"] for row in ref_rows)
        files.append({
            "pdf": str(pdf_path),
            "size_bytes": pdf_path.stat().st_size,
            "status": "ok",
            "page_count": page_count,
            "pages_with_text": nonempty,
            "nonempty_page_rate": nonempty / page_count if page_count else 0.0,
            "characters_extracted": sum(row["characters"] for row in page_rows),
            "words_extracted": total_words,
            "parser_warnings": sum(len(row["warnings"]) for row in page_rows),
            "parser_seconds": elapsed,
            "pages_per_second": page_count / elapsed if elapsed else None,
            "words_per_second": total_words / elapsed if elapsed else None,
            "reference_pages_compared": len(ref_rows),
            "character_error_rate_vs_reference": char_edits / ref_chars if ref_chars else None,
            "word_recall_vs_reference": word_overlap / ref_words if ref_words else None,
            "extracted_text_file": str(extracted_file),
            "pages": page_rows,
        })
        print(
            f"  {page_count} pages | {total_words:,} words | {elapsed:.2f}s | "
            f"{(page_count / elapsed if elapsed else 0):.2f} pages/s | "
            f"{len(ref_rows)} reference pages",
            flush=True,
        )

    total_parser_time = sum(item["parser_seconds"] for item in files)
    successful_files = [item for item in files if item["status"] == "ok"]
    failed_files = [item for item in files if item["status"] == "failed"]
    total_pages = sum(item["page_count"] for item in successful_files)
    total_ref_pages = sum(item["reference_pages_compared"] for item in files)
    total_ref_chars = sum(
        page.get("reference_characters", 0)
        for item in files for page in item.get("pages", [])
    )
    total_char_edits = sum(
        page.get("character_edit_distance", 0)
        for item in files for page in item.get("pages", [])
    )
    total_ref_words = sum(
        page.get("reference_words", 0)
        for item in files for page in item.get("pages", [])
    )
    total_word_overlap = sum(
        page.get("word_overlap", 0)
        for item in files for page in item.get("pages", [])
    )
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_name": args.benchmark_name,
        "parser": "Sentra backend.parsing.pdf_parsing.extract_text",
        "english_only": args.english_only,
        "pdfplumber_version": pdfplumber.__version__,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "seed": args.seed,
        "requested_sample_size": args.num_pdfs,
        "files_processed": len(files),
        "successful_files": len(successful_files),
        "failed_files": len(failed_files),
        "total_pages": total_pages,
        "total_parser_seconds": total_parser_time,
        "overall_pages_per_second": total_pages / total_parser_time if total_parser_time else None,
        "reference_pages_compared": total_ref_pages,
        "micro_character_error_rate_vs_reference": (
            total_char_edits / total_ref_chars if total_ref_chars else None
        ),
        "micro_word_recall_vs_reference": (
            total_word_overlap / total_ref_words if total_ref_words else None
        ),
        "accuracy_note": (
            "Text metrics are only against supplied references. They are not an official benchmark score "
            "unless the reference format and evaluator match the benchmark's published protocol."
        ),
        "files": files,
    }
    if olmocr_jsonl:
        report["olmocr_bench_accuracy"] = score_olmocr_tests(
            olmocr_jsonl, benchmark_text, {path.name for path in pdfs}
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSummary")
    print(f"  Benchmark: {args.benchmark_name}")
    print(f"  PDFs: {len(files)} total; {len(successful_files)} parsed; {len(failed_files)} failed")
    print(f"  Pages parsed: {total_pages}")
    print(f"  Parser time: {total_parser_time:.2f}s")
    print(f"  Throughput: {report['overall_pages_per_second']:.2f} pages/s")
    print(f"  Reference pages compared: {total_ref_pages}")
    print(f"  CER vs reference: {report['micro_character_error_rate_vs_reference']}")
    if "olmocr_bench_accuracy" in report:
        score = report["olmocr_bench_accuracy"]
        print(f"  olmOCR checks: {score['tests_passed']}/{score['tests_scored']} passed "
              f"({score['test_pass_rate'] if score['test_pass_rate'] is not None else 'n/a'})")
        for category, counts in score["category_breakdown"].items():
            print(f"    {category}: {counts['passed']} passed, {counts['failed']} failed "
                  f"of {counts['total']}")
        for subcategory, count in score["failure_subcategory_breakdown"].items():
            print(f"    failure detail — {subcategory}: {count}")
        if score["skipped_unsupported_tests"]:
            print(f"  Unsupported check types skipped: {score['skipped_unsupported_tests']}")
    print(f"  Outputs: {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
