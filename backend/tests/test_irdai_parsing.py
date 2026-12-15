"""Focused regression checks for English-first IRDAI document parsing."""

import os
import json
import tempfile
import unittest

from clause_extraction.clause_split import split_pages_into_clauses
from parsing.pdf_parsing import _extract_english, _has_table_cue, extract_text
from parsing.docx_parsing import extract_text as extract_docx_text
from parsing.regulatory_structure import extract_document_metadata, extract_relationship_evidence
from reasoning.regulatory_graph import upsert_regulatory_documents
from services.graph_ingestion import GraphIngestionPipeline
from services.chat_service import ChatService
from reasoning.relationship_guard import (
    conflict_is_textually_supported,
    is_definition_clause,
    same_source_document,
    validated_relationship,
)
from versioning.targeted_reprocessor import TargetedReprocessor, TargetedReprocessingReport
from versioning.version_manager import VersionedClause
from services.user_document_registry import UserDocumentRegistry


class ClauseStructureTests(unittest.TestCase):
    def test_targeted_reprocessing_holds_unsupported_llm_conflict(self):
        class MockClassifier:
            model_name = "test-conflict-guard"

            def predict(self, _prompt, format=None):
                return json.dumps({
                    "relationship": "CONFLICTS_WITH",
                    "reasoning": "The model selected a conflict despite weak evidence.",
                })

        reprocessor = TargetedReprocessor(classifier=MockClassifier(), driver=None)
        clause = VersionedClause(
            stable_clause_id="POLICY:1", clause_id="1", doc_id="POLICY-A",
            version_num=1, text="The authority may issue a master policyholder register.",
            text_fingerprint="unique-fingerprint-relationship-test",
        )
        report = TargetedReprocessingReport(document_id="POLICY-A", session_id="session-test")

        result, _reasoning, _llm_failed = reprocessor._classify_pair_internal(
            "14(b)", "The insurer shall maintain a policyholder register.", clause,
            "test-conflict-guard", False, report,
        )
        self.assertEqual(result, "POTENTIAL_CONFLICT")

    def test_conflict_guard_rejects_definitions_and_unrelated_text(self):
        definition = 'In these regulations, unless the context otherwise requires, "Authority" means IRDAI.'
        unrelated = "The authority may issue a master policyholder register."
        self.assertTrue(is_definition_clause(definition))
        self.assertFalse(conflict_is_textually_supported(definition, unrelated))
        self.assertEqual(validated_relationship("CONFLICTS_WITH", definition, unrelated), "NOT_RELATED")

    def test_conflict_guard_accepts_only_direct_textual_incompatibility(self):
        regulation = "The pre-existing disease waiting period shall not exceed 24 months from policy inception."
        policy_conflict = "Pre-existing diseases have a mandatory waiting period of 36 months."
        policy_stricter = "Pre-existing diseases have a mandatory waiting period of 12 months."
        self.assertTrue(conflict_is_textually_supported(regulation, policy_conflict))
        self.assertFalse(conflict_is_textually_supported(regulation, policy_stricter))
        self.assertFalse(conflict_is_textually_supported("Authority means the regulator.", "The regulator may issue orders."))

    def test_conflict_guard_does_not_compare_unrelated_quantities_by_unit_only(self):
        regulation = (
            "Claim acknowledgements must be issued within 24 hours. "
            + ("General administration wording. " * 8)
            + "Premium refunds shall be processed within 30 days."
        )
        policy = "Premium refunds shall be processed within 15 hours."
        self.assertFalse(conflict_is_textually_supported(regulation, policy))

    def test_same_document_guard_compares_document_identity(self):
        self.assertTrue(same_source_document(
            {"doc_id": "REG-A"}, {"doc_id": "reg-a"}
        ))
        self.assertFalse(same_source_document(
            {"doc_id": "REG-A"}, {"doc_id": "REG-B"}
        ))

    def test_rag_prompt_treats_co_retrieval_as_non_evidence(self):
        prompt = ChatService._build_rag_prompt(None, "q", [], [], [])
        self.assertIn("Co-retrieval and similar wording are not evidence", prompt)
        self.assertIn("Never infer a relationship between two regulatory clauses", prompt)

    def test_graph_candidate_search_reuses_precomputed_query_embedding(self):
        class Embedder:
            def __init__(self):
                self.query_calls = 0

            def embed_query(self, _text):
                self.query_calls += 1
                raise AssertionError("precomputed query embedding should be reused")

            def secure_search(self, **kwargs):
                self.search_vector = kwargs["query_vector"]
                self.search_kwargs = kwargs
                return [{"clause": {"id": "p1", "text": "Policy text"}, "distance": 0.2}]

        pipeline = GraphIngestionPipeline.__new__(GraphIngestionPipeline)
        pipeline.embedder = Embedder()
        pipeline.index = object()
        pipeline.top_k = 4
        pipeline.distance_threshold = 0.6

        result = pipeline._retrieve_candidates("regulatory text", [], query_vector=[0.1, 0.2])
        self.assertEqual(pipeline.embedder.query_calls, 0)
        self.assertEqual(pipeline.embedder.search_vector, [0.1, 0.2])
        self.assertEqual(result[0]["clause_id"], "p1")
        self.assertEqual(pipeline.embedder.search_kwargs["distance_threshold"], 4.0)

    def test_graph_retrieval_preserves_document_identity_for_same_source_guard(self):
        class Embedder:
            def secure_search(self, **kwargs):
                return [{
                    "clause_id": "P-1",
                    "text": "Policy clause text",
                    "doc_id": "DOC-A",
                    "source_doc": "policy-a.pdf",
                    "distance": 3.9,
                }]

        policy_clause = {
            "clause_id": "P-1",
            "text": "Policy clause text",
            "doc_id": "DOC-A",
            "source_doc": "policy-a.pdf",
        }
        pipeline = GraphIngestionPipeline.__new__(GraphIngestionPipeline)
        pipeline.embedder = Embedder()
        pipeline.index = object()
        pipeline.top_k = 4
        result = pipeline._retrieve_candidates("unrelated search wording", [policy_clause], query_vector=[0.0])

        self.assertEqual(result[0]["doc_id"], "DOC-A")
        self.assertTrue(same_source_document({"doc_id": "DOC-A"}, result[0]))

    def test_english_pdf_page_skips_coordinate_word_extraction(self):
        class EnglishPage:
            def extract_text(self, **_kwargs):
                return "Master Circular No. IRDAI/EXAMPLE/1/2024\nClaims must be settled promptly."

            def extract_words(self, **_kwargs):
                raise AssertionError("English-only pages should not need coordinate extraction")

        selected, original, warnings, method = _extract_english(EnglishPage())
        self.assertEqual(selected, original)
        self.assertEqual(warnings, [])
        self.assertEqual(method, "page_text")

    def test_circular_number_does_not_trigger_expensive_table_probe(self):
        self.assertFalse(_has_table_cue("Master Circular No. IRDAI/HLT/CIR/PRO/84/5/2024"))
        self.assertTrue(_has_table_cue("Annexure - A: List of requirements"))
        self.assertTrue(_has_table_cue("Sl. No. Particulars and date of circular"))

    def test_bilingual_docx_keeps_english_and_preserves_original(self):
        from docx import Document

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "bilingual.docx")
            document = Document()
            document.add_paragraph("The insurer shall process claims within one hour.")
            document.add_paragraph("बीमा नियम लागू होंगे")
            table = document.add_table(rows=1, cols=2)
            table.cell(0, 0).text = "Policy wording"
            table.cell(0, 1).text = "बीमा पॉलिसी"
            document.save(path)

            page = extract_docx_text(path)[0]
            self.assertIn("process claims", page["text"])
            self.assertEqual(sum("\u0900" <= char <= "\u097f" for char in page["text"]), 0)
            self.assertGreater(sum("\u0900" <= char <= "\u097f" for char in page["original_text"]), 0)
            self.assertIn("Policy wording", page["tables"][0]["cells"])

    def test_parallel_bilingual_columns_select_english_by_coordinates(self):
        class FakePage:
            width = 600
            height = 800

            def extract_text(self, **kwargs):
                return "बीमा English mixed line"

            def extract_words(self, **kwargs):
                hindi = ["बीमा", "नियामक", "प्राधिकरण", "भारत", "नियम", "अधिनियम", "प्रावधान", "नियंत्रण", "संरक्षण"]
                english = ["Insurance", "Regulatory", "Authority", "India", "Regulations", "Act"]
                words = []
                for idx, word in enumerate(hindi):
                    words.append({"text": word, "x0": 60 + idx * 22, "x1": 80 + idx * 22, "top": 100 + idx * 20})
                for idx, word in enumerate(english):
                    words.append({"text": word, "x0": 340 + idx * 35, "x1": 375 + idx * 35, "top": 100 + idx * 20})
                return words

        selected, original, warnings, method = _extract_english(FakePage())
        self.assertEqual(method, "english_right_column")
        self.assertIn("Regulatory", selected)
        self.assertEqual(sum("\u0900" <= char <= "\u097f" for char in selected), 0)
        self.assertGreater(sum("\u0900" <= char <= "\u097f" for char in original), 0)

    def test_numbering_hierarchy_and_page_spans(self):
        clauses = split_pages_into_clauses([
            {"page": 2, "text": "7. Claims procedure\n(1) The insurer shall decide the claim."},
            {"page": 3, "text": "(a) The decision shall include reasons.\n7.2 Appeals"},
        ])
        by_id = {clause["clause_id"]: clause for clause in clauses}
        self.assertEqual(by_id["7"]["page_start"], 2)
        self.assertEqual(by_id["7(1)"]["page_end"], 2)
        self.assertEqual(by_id["7(1)(a)"]["parent_id"], "7(1)")
        self.assertEqual(by_id["7.2"]["page_start"], 3)
        alpha_clauses = split_pages_into_clauses([{
            "page": 4,
            "text": "8. Regulatory duties\na. Insurer duties\ni. First duty\nii. Second duty\nb. Intermediary duties",
        }])
        alpha_ids = [clause["clause_id"] for clause in alpha_clauses]
        self.assertIn("8(a)", alpha_ids)
        self.assertIn("8(a)(i)", alpha_ids)
        self.assertIn("8(a)(ii)", alpha_ids)
        self.assertIn("8(b)", alpha_ids)
        title_continuation = split_pages_into_clauses([{
            "page": 5,
            "text": "1. Short title\n(Protection of Policyholders' Interests) Regulations, 2024 apply.",
        }])
        self.assertEqual([clause["clause_id"] for clause in title_continuation], ["1"])
        citation_text = split_pages_into_clauses([{"page": 1, "text": "Section 14, sub section (7) of section 38 applies here."}])
        self.assertFalse(any(clause["clause_id"] == "14" for clause in citation_text))
        page_noise = split_pages_into_clauses([{"page": 1, "text": "2047. Various regulatory reforms have been undertaken."}])
        self.assertFalse(any(clause["clause_id"] == "2047" for clause in page_noise))

    def test_metadata_and_explicit_reference_evidence(self):
        text = (
            "Master Circular on Health Insurance Business\n"
            "Ref: IRDAI/HLT/CIR/PRO/84/5/2024 Date: 29.05.2024\n"
            "This Master Circular supersedes Circular Ref: IRDAI/HLT/CIR/OLD/7/2021."
        )
        metadata = extract_document_metadata(text, "health.pdf", "regulatory")
        refs = extract_relationship_evidence(text, metadata["identifiers"])
        self.assertEqual(metadata["document_type"], "master_circular")
        self.assertIn("IRDAI/HLT/CIR/PRO/84/5/2024", metadata["identifiers"])
        self.assertTrue(any(ref["relationship"] == "SUPERSEDES" and ref["target_identifier"] == "IRDAI/HLT/CIR/OLD/7/2021" for ref in refs))
        self.assertFalse(any(ref["target_identifier"] == "IRDAI/HLT/CIR/PRO/84/5/2024" for ref in refs))

        title_metadata = extract_document_metadata(
            "Master Circular on Protection of Policyholders' Interests,\n2024\nRef: IRDAI/PP&GR/CIR/MISC/117/9/2024",
            "circular.pdf",
            "regulatory",
        )
        self.assertEqual(title_metadata["title"], "Master Circular on Protection of Policyholders' Interests, 2024")

    def test_document_hierarchy_requires_exact_uploaded_identifier(self):
        class FakeResult(list):
            def single(self):
                return self[0] if self else None

        class FakeSession:
            def __init__(self, graph):
                self.graph = graph

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def run(self, query, params):
                if "MERGE (d:RegulatoryDocument" in query:
                    self.graph.nodes[(params["scope_key"], params["doc_id"])] = dict(params["props"])
                    return FakeResult()
                if "RETURN s.doc_id AS doc_id" in query:
                    return FakeResult([
                        {"doc_id": doc_id, "evidence_json": node.get("relationship_evidence_json", "[]")}
                        for (scope, doc_id), node in self.graph.nodes.items()
                        if scope == params["scope_key"]
                    ])
                if "MERGE (s)-[r:" in query:
                    source = self.graph.nodes.get((params["scope_key"], params["source_key"]))
                    targets = [
                        node for (scope, _docid), node in self.graph.nodes.items()
                        if scope == params["scope_key"]
                        and params["target_id"] in node.get("identifiers", [])
                        and node.get("doc_id") != params["source_key"]
                    ]
                    if source and len(targets) == 1:
                        self.graph.edges.append(query.split("MERGE (s)-[r:", 1)[1].split("]", 1)[0])
                        return FakeResult([{"linked": 1}])
                    return FakeResult()
                if "SET s.relationship_evidence_json" in query:
                    self.graph.nodes[(params["scope_key"], params["doc_id"])]["relationship_evidence_json"] = params["evidence_json"]
                    return FakeResult()
                raise AssertionError(f"Unexpected query: {query}")

        class FakeDriver:
            def __init__(self):
                self.nodes = {}
                self.edges = []

            def session(self):
                return FakeSession(self)

        graph = FakeDriver()
        circular = {
            "doc_id": "health-circular",
            "filename": "health-circular.pdf",
            "document_type": "master_circular",
            "identifiers": ["IRDAI/HLT/CIR/NEW/2/2024"],
            "relationship_evidence": [{
                "relationship": "SUPERSEDES",
                "target_identifier": "IRDAI/HLT/CIR/OLD/1/2021",
                "evidence": "This circular supersedes IRDAI/HLT/CIR/OLD/1/2021.",
                "confidence": "explicit_reference",
            }],
        }
        first = upsert_regulatory_documents(graph, [circular], user_id="user-a")
        self.assertEqual(first["relationships_written"], 0)
        self.assertEqual(first["unresolved_references"][0]["status"], "uncertain_unresolved_target")
        self.assertEqual(graph.edges, [])

        target = {
            "doc_id": "old-circular",
            "filename": "old-circular.pdf",
            "document_type": "circular",
            "identifiers": ["IRDAI/HLT/CIR/OLD/1/2021"],
            "relationship_evidence": [],
        }
        second = upsert_regulatory_documents(graph, [target], user_id="user-a")
        self.assertEqual(second["relationships_written"], 1)
        self.assertEqual(graph.edges, ["SUPERSEDES"])
        self.assertEqual(graph.nodes[("user:user-a", "health-circular")]["relationship_evidence_json"], json.dumps([dict(circular["relationship_evidence"][0], resolution_status="linked")], ensure_ascii=False))

    def test_document_registry_persists_extracted_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = UserDocumentRegistry(os.path.join(directory, "registry.sqlite"))
            stored = registry.register_document(
                user_id="user-a",
                doc_id="REG_HEALTH_2024",
                filename="health-circular.pdf",
                doc_type="regulatory",
                metadata={"document_type": "master_circular", "identifiers": ["IRDAI/HLT/CIR/PRO/84/5/2024"]},
            )
            self.assertEqual(stored["metadata"]["document_type"], "master_circular")
            self.assertEqual(stored["metadata"]["identifiers"], ["IRDAI/HLT/CIR/PRO/84/5/2024"])


class RealIrdaiPdfTests(unittest.TestCase):
    ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    DOCUMENTS = [
        os.path.join(ROOT, "data", "Gazette", "IRDAI--Insurance-Products--Regulations--2024.pdf"),
        os.path.join(ROOT, "data", "Gazette", "IRDAI--Protection-of--Policyholder-s-Interests--operations-and-allied-matters-of-insurers--Regulations--2024.pdf"),
        os.path.join(ROOT, "data", "mastercircular", "5. Master Circular on Health Insurance Business 2024.pdf"),
        os.path.join(ROOT, "data", "mastercircular", "MC_Protection_of_Policyholders_interests_2024.pdf"),
    ]

    def test_real_ir_dai_pdfs_are_english_only_and_keep_pages(self):
        for path in self.DOCUMENTS:
            with self.subTest(document=os.path.basename(path)):
                self.assertTrue(os.path.isfile(path), f"Missing local evaluation document: {path}")
                pages = extract_text(path)
                selected = "\n".join(page["text"] for page in pages)
                original = "\n".join(page["original_text"] for page in pages)
                clauses = split_pages_into_clauses(pages)
                self.assertGreater(len(pages), 0)
                self.assertGreater(len(clauses), 0)
                self.assertEqual(sum("\u0900" <= char <= "\u097f" for char in selected), 0)
                self.assertTrue(any(clause.get("page_start") for clause in clauses))
                if "Gazette" in path:
                    self.assertGreater(sum("\u0900" <= char <= "\u097f" for char in original), 0)
                if "Master Circular on Health Insurance" in path:
                    self.assertGreater(sum(len(page.get("tables", [])) for page in pages), 0)


if __name__ == "__main__":
    unittest.main()
