import os
import sys

sys.path.insert(0, os.path.abspath("backend"))

from services.version_pipeline_service import VersionPipelineService


def verify_parsing():
    pipeline = VersionPipelineService()
    test_dir = os.path.abspath("test_documents")

    print("Verifying parsing of test documents...")
    files = sorted([f for f in os.listdir(test_dir) if f.endswith(".txt")])

    for f in files:
        file_path = os.path.join(test_dir, f)
        clauses, raw_text = pipeline.parse_document_content(file_path, f)
        print(f"\n[OK] Document: {f}")
        print(f"     Clauses extracted: {len(clauses)}")
        for idx, c in enumerate(clauses):
            cid = c.get("clause_id") or c.get("id") or f"Clause_{idx+1}"
            section = c.get("section") or ""
            text_preview = (c.get("text") or "").strip()[:70].replace("\n", " ")
            print(f"       ({idx+1}) ID: {cid:<8} | Section: {section:<25} | Text: {text_preview}...")


if __name__ == "__main__":
    verify_parsing()
