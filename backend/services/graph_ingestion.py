"""
graph_ingestion.py

Owns the entire Neo4j ingestion contract. Called once per document set
upload; never called at query time.

Ingestion stages (in order):
1. Clear stale graph data for this session's source docs (idempotency)
2. Write RegulatoryClause nodes (Batched UNWIND)
3. Write PolicyClause nodes (Batched UNWIND)
4. Write DEPENDS_ON edges (Batched UNWIND)
5. Find candidate pairs (FAISS — candidate generation)
6. Classify each pair & extract reasoning (LLM - Batched & Concurrent)
7. Write specific edges (CONFLICTS_WITH, COMPLIES_WITH, etc. with reasoning)
8. Return IngestionReport (timing + counts for benchmarking)
"""

import time
import logging
import math
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import re
import json

from reasoning.graph_store import (
    driver,
    NODE_REGULATORY,
    NODE_POLICY,
    EDGE_DEPENDS_ON,
    LABEL_TO_REL_TYPE,
    REL_NOT_RELATED,
    ALL_COMPLIANCE_RELS,
    ensure_indexes,
)
from reasoning.relationship_guard import (
    is_definition_clause,
    same_source_document,
    validated_relationship,
    conflict_is_textually_supported,
)
from reasoning.llm_cache import llm_cache
from embeddings.embedding_cache import compute_text_fingerprint
from reasoning.regulatory_graph import upsert_regulatory_documents
try:
    from services.hybrid_retrieval import HybridCandidateRanker
except ImportError:
    from backend.services.hybrid_retrieval import HybridCandidateRanker

logger = logging.getLogger(__name__)

_CLASSIFIER_CACHE_REVISION = "relationship-evidence-v2"


@dataclass
class StageTimer:
    name: str
    elapsed_s: float
    record_count: int
    notes: str = ""


@dataclass
class IngestionReport:
    session_id: str
    source_docs: List[str]
    regulatory_clauses_written: int = 0
    policy_clauses_written: int     = 0
    dependency_edges_written: int   = 0
    candidate_pairs_found: int      = 0
    compliance_edges_written: int   = 0
    unrelated_pairs_classified: int = 0
    potential_conflicts_held: int = 0
    llm_calls_made: int             = 0
    stages: List[StageTimer]        = field(default_factory=list)
    errors: List[str]               = field(default_factory=list)

    @property
    def total_elapsed_s(self) -> float:
        return sum(s.elapsed_s for s in self.stages)

    def summary(self) -> str:
        lines = [
            f"[IngestionReport] session={self.session_id}",
            f"  Regulatory clauses : {self.regulatory_clauses_written}",
            f"  Policy clauses     : {self.policy_clauses_written}",
            f"  DEPENDS_ON edges   : {self.dependency_edges_written}",
            f"  Candidate pairs    : {self.candidate_pairs_found}",
            f"  COMPLIANCE edges   : {self.compliance_edges_written}",
            f"  Unrelated pairs    : {self.unrelated_pairs_classified}",
            f"  Conflicts held     : {self.potential_conflicts_held}",
            f"  LLM calls made     : {self.llm_calls_made}",
            f"  Total time         : {self.total_elapsed_s:.2f}s",
        ]
        for st in self.stages:
            lines.append(f"    [{st.name}] {st.elapsed_s:.2f}s  ({st.record_count} records)  {st.notes}")
        if self.errors:
            lines.append(f"  Errors ({len(self.errors)}):")
            for e in self.errors:
                lines.append(f"    - {e}")
        return "\n".join(lines)


class GraphIngestionPipeline:
    """
    Orchestrates the full ingestion sequence for one document upload session.
    """

    def __init__(
        self,
        embedder,
        classifier,
        index,
        top_k: int = 10,
        model: str = "llama3",
        distance_threshold: float = 0.6,  # Tightened FAISS Distance Guardrails
        max_embedding_workers: int = 10,
        max_llm_workers: int = 2,
    ):
        self.embedder           = embedder
        self.classifier         = classifier
        self.index              = index
        self.top_k              = top_k
        self.model              = model
        self.distance_threshold = distance_threshold
        # Set only by the opt-in experiments.instrumented_app launcher. When
        # absent, production writes follow the existing run path unchanged.
        self.experiment_recorder = None
        
        # Tune Concurrency Limits: Decouple lightweight tasks from heavy LLM generation
        self.embedding_executor = ThreadPoolExecutor(max_workers=max_embedding_workers)
        self.llm_executor       = ThreadPoolExecutor(max_workers=max_llm_workers)
        ensure_indexes()

    def _run_experiment_write(self, session, stage: str, query: str, parameters: Dict[str, Any]):
        """Run a write query, consuming its result only in instrumented mode."""
        recorder = self.experiment_recorder
        if recorder is None:
            return session.run(query, parameters)

        started_ns = time.perf_counter_ns()
        try:
            result = session.run(query, parameters)
            summary = result.consume()
            metrics = {
                "duration_ns": time.perf_counter_ns() - started_ns,
                "query_count": 1,
                "failure_count": 0,
            }
            server_ms = getattr(summary, "result_consumed_after", None)
            if server_ms is not None:
                metrics["server_result_consumed_ms"] = server_ms
            recorder.record(stage, "write_complete", metrics)
            return result
        except Exception:
            try:
                recorder.record(stage, "write_failed", {
                    "duration_ns": time.perf_counter_ns() - started_ns,
                    "query_count": 1,
                    "failure_count": 1,
                })
            except Exception:
                logger.exception("Experiment timing record failed for %s", stage)
            raise

    def ingest(
        self,
        session_id: str,
        regulation_clauses: List[Dict[str, Any]],
        policy_clauses: List[Dict[str, Any]],
        dependency_graph: Dict[str, List[str]],
        source_docs: Optional[List[str]] = None,
        user_id: Optional[str] = None,
    ) -> IngestionReport:
        report = IngestionReport(
            session_id=session_id,
            source_docs=source_docs or [],
        )

        steps = [
            ("clear_stale",        lambda: self._clear_session_nodes(session_id, report)),
            ("regulatory_hierarchy", lambda: self._write_regulatory_hierarchy(
                regulation_clauses, user_id, session_id, report)),
            ("write_reg_nodes",    lambda: self._write_regulatory_nodes(regulation_clauses, session_id, report)),
            ("write_pol_nodes",    lambda: self._write_policy_nodes(policy_clauses, session_id, report)),
            ("write_dep_edges",    lambda: self._write_dependency_edges(dependency_graph, session_id, report)),
            ("classify_and_write", lambda: self._classify_and_write_compliance_edges(
                                               regulation_clauses, policy_clauses,
                                               session_id, report)),
        ]

        for stage_name, fn in steps:
            t0 = time.perf_counter()
            try:
                fn()
            except Exception as e:
                msg = f"Stage '{stage_name}' failed: {e}"
                logger.exception(msg)
                report.errors.append(msg)
            finally:
                elapsed = time.perf_counter() - t0
                if not report.stages or report.stages[-1].name != stage_name:
                    report.stages.append(StageTimer(stage_name, elapsed, 0, "fallback timer"))

        logger.info(report.summary())
        return report

    def _write_regulatory_hierarchy(self, clauses, user_id, session_id, report):
        started = time.perf_counter()
        documents = {}
        for clause in clauses:
            metadata = clause.get("document_metadata") or {}
            filename = clause.get("source_doc") or metadata.get("filename")
            if not filename:
                continue
            item = dict(metadata)
            item.update({"filename": filename, "doc_id": filename, "version_num": 1})
            documents[filename] = item
        if documents:
            try:
                result = upsert_regulatory_documents(
                    driver, list(documents.values()), user_id=user_id, session_id=session_id
                )
                report.stages.append(StageTimer(
                    "regulatory_hierarchy", time.perf_counter() - started,
                    result.get("relationships_written", 0),
                    f"{result.get('documents_written', 0)} documents; "
                    f"{len(result.get('unresolved_references', []))} unresolved references",
                ))
            except Exception as exc:
                report.errors.append(f"Stage 'regulatory_hierarchy' failed: {exc}")
                report.stages.append(StageTimer("regulatory_hierarchy", time.perf_counter() - started, 0, "failed safely"))
        else:
            report.stages.append(StageTimer("regulatory_hierarchy", time.perf_counter() - started, 0, "no document metadata"))

    def _clear_session_nodes(self, session_id: str, report: IngestionReport) -> None:
        t0 = time.perf_counter()
        if not driver:
            report.stages.append(StageTimer("clear_stale", time.perf_counter() - t0, 0, "Neo4j driver offline"))
            return
        with driver.session() as session:
            session.run(
                f"MATCH (n:{NODE_REGULATORY} {{session_id: $sid}}) DETACH DELETE n",
                {"sid": session_id}
            )
            session.run(
                f"MATCH (n:{NODE_POLICY} {{session_id: $sid}}) DETACH DELETE n",
                {"sid": session_id}
            )
        elapsed = time.perf_counter() - t0
        report.stages.append(StageTimer("clear_stale", elapsed, 0,
            f"cleared stale nodes for session {session_id}"))
        logger.info(f"Cleared stale graph data for session={session_id}")

    def _write_regulatory_nodes(self, clauses: List[Dict[str, Any]], session_id: str, report: IngestionReport) -> None:
        t0 = time.perf_counter()
        batch = []
        for clause in clauses:
            clause_id  = clause.get("clause_id") or clause.get("id") or ""
            text       = clause.get("text", "")
            if not clause_id or not text:
                continue
            batch.append({
                "id": clause_id,
                "text": text[:2000],
                "source_doc": clause.get("source_doc", ""),
                "section": clause.get("section", ""),
                "page_start": clause.get("page_start"),
                "page_end": clause.get("page_end"),
            })

        written = len(batch) if driver else 0
        if batch and driver:
            cypher = f"""
            UNWIND $batch AS item
            MERGE (n:{NODE_REGULATORY} {{id: item.id, session_id: $sid}})
            SET   n.text       = item.text,
                  n.source_doc = item.source_doc,
                  n.section    = item.section,
                  n.page_start = item.page_start,
                  n.page_end   = item.page_end
            """
            with driver.session() as session:
                self._run_experiment_write(
                    session, "neo4j_node_writes", cypher, {"batch": batch, "sid": session_id}
                )

        elapsed = time.perf_counter() - t0
        report.regulatory_clauses_written = written
        report.stages.append(StageTimer("write_reg_nodes", elapsed, written))

    def _write_policy_nodes(self, clauses: List[Dict[str, Any]], session_id: str, report: IngestionReport) -> None:
        t0 = time.perf_counter()
        batch = []
        for clause in clauses:
            clause_id  = clause.get("clause_id") or clause.get("id") or ""
            text       = clause.get("text", "")
            if not clause_id or not text:
                continue
            batch.append({
                "id": clause_id,
                "text": text[:2000],
                "source_doc": clause.get("source_doc", ""),
                "section": clause.get("section", ""),
                "page_start": clause.get("page_start"),
                "page_end": clause.get("page_end"),
            })

        written = len(batch) if driver else 0
        if batch and driver:
            cypher = f"""
            UNWIND $batch AS item
            MERGE (n:{NODE_POLICY} {{id: item.id, session_id: $sid}})
            SET   n.text       = item.text,
                  n.source_doc = item.source_doc,
                  n.section    = item.section,
                  n.page_start = item.page_start,
                  n.page_end   = item.page_end
            """
            with driver.session() as session:
                self._run_experiment_write(
                    session, "neo4j_node_writes", cypher, {"batch": batch, "sid": session_id}
                )

        elapsed = time.perf_counter() - t0
        report.policy_clauses_written = written
        report.stages.append(StageTimer("write_pol_nodes", elapsed, written))

    def _write_dependency_edges(self, dependency_graph: Dict[str, List[str]], session_id: str, report: IngestionReport) -> None:
        t0 = time.perf_counter()
        pairs = [{"src": s, "tgt": t} for s, targets in dependency_graph.items() for t in targets]
        written = len(pairs) if driver else 0
        if pairs and driver:
            cypher = f"""
            UNWIND $pairs AS pair
            MATCH (s:{NODE_POLICY} {{id: pair.src, session_id: $sid}})
            MATCH (t:{NODE_POLICY} {{id: pair.tgt, session_id: $sid}})
            MERGE (s)-[:{EDGE_DEPENDS_ON}]->(t)
            """
            with driver.session() as session:
                self._run_experiment_write(
                    session, "neo4j_dependency_edge_writes", cypher, {"pairs": pairs, "sid": session_id}
                )

        elapsed = time.perf_counter() - t0
        report.dependency_edges_written = written
        report.stages.append(StageTimer("write_dep_edges", elapsed, written))

    def _classify_and_write_compliance_edges(
        self,
        regulation_clauses: List[Dict[str, Any]],
        policy_clauses: List[Dict[str, Any]],
        session_id: str,
        report: IngestionReport,
    ) -> None:
        logger.info("Starting policy embedding generation")
        embedding_started = time.perf_counter()
        eligible_policy_clauses = [
            clause for clause in policy_clauses
            if (clause.get("text") or "").strip()
            and not is_definition_clause(clause.get("text", ""), clause.get("section"))
        ]
        if not eligible_policy_clauses:
            report.stages.append(StageTimer(
                "policy_embeddings", time.perf_counter() - embedding_started,
                0, "no eligible policy clauses"
            ))
            return

        try:
            vectors, valid_clauses = self.embedder.generate_embeddings(eligible_policy_clauses)
            if not valid_clauses or getattr(vectors, "size", 0) == 0:
                report.stages.append(StageTimer(
                    "policy_embeddings", time.perf_counter() - embedding_started,
                    0, "no embeddings generated"
                ))
                return
            logger.info("Embedding generation complete: %d clauses", len(valid_clauses))
            logger.info("Building FAISS index")
            self.index = self.embedder.build_index(vectors)
            logger.info("FAISS index built")
        except Exception as emb_exc:
            logger.warning("Embedding/FAISS stage skipped safely: %s", emb_exc)
            report.errors.append(f"Embedding fallback: {emb_exc}")
            report.stages.append(StageTimer(
                "policy_embeddings", time.perf_counter() - embedding_started,
                0, "embedding fallback"
            ))
            return

        report.stages.append(StageTimer(
            "policy_embeddings", time.perf_counter() - embedding_started,
            len(valid_clauses), "policy clause embeddings and FAISS index"
        ))
        logger.info("Starting regulatory clause candidate retrieval")
        # Embedding every regulatory query synchronously used to serialize one
        # Ollama request per clause. Master circulars can contain hundreds of
        # clauses, so use the embedder's existing concurrent, cached document
        # embedding path once and then do only local FAISS searches below.
        retrieval_started = time.perf_counter()
        valid_regulations = [
            clause for clause in regulation_clauses
            if (clause.get("clause_id") or clause.get("id"))
            and clause.get("text", "").strip()
            and not is_definition_clause(clause.get("text", ""), clause.get("section"))
        ]
        try:
            query_vectors = self.embedder.embed_documents([
                (clause.get("text") or "")[:4000] for clause in valid_regulations
            ]) if valid_regulations else []
        except Exception as q_exc:
            logger.warning("Regulatory query embedding failed safely: %s", q_exc)
            report.errors.append(f"Query embedding fallback: {q_exc}")
            query_vectors = []

        # 1. Retrieve candidates for all regulatory clauses
        reg_to_policies = {}
        for reg_clause, query_vector in zip(valid_regulations, query_vectors):
            reg_id = reg_clause.get("clause_id") or reg_clause.get("id") or ""
            reg_text = reg_clause.get("text", "")
            candidates = self._retrieve_candidates(
                reg_text,
                valid_clauses,
                query_vector=query_vector,
                query_section=reg_clause.get("section", ""),
            )
            candidates = [
                candidate for candidate in candidates
                if not same_source_document(reg_clause, candidate)
            ]
            report.candidate_pairs_found += len(candidates)
                         
            if candidates:
                reg_to_policies[reg_id] = {
                    "reg_text": reg_text,
                    "reg_section": reg_clause.get("section", ""),
                    "candidates": candidates
                }

        report.stages.append(StageTimer(
            "candidate_retrieval", time.perf_counter() - retrieval_started,
            report.candidate_pairs_found,
            f"{len(valid_regulations)} regulatory queries; cached concurrent embeddings"
        ))
        
        

        # 2. Concurrently process LLM batches
        classification_started = time.perf_counter()
        futures = []
        for reg_id, data in reg_to_policies.items():
            report.llm_calls_made += 1
            futures.append(
                self.llm_executor.submit(self._process_batch, reg_id, data, session_id, report)
            )

        # Wait for completion and aggregate edges written
        for future in as_completed(futures):
            try:
                edges_written, unrelated_written, potential_conflicts = future.result()
                report.compliance_edges_written += edges_written
                report.unrelated_pairs_classified += unrelated_written
                report.potential_conflicts_held += potential_conflicts
            except Exception as e:
                report.errors.append(f"Batch processing error: {e}")

        elapsed = time.perf_counter() - classification_started
        report.stages.append(StageTimer(
            "classify_and_write", elapsed, report.compliance_edges_written,
            f"{report.llm_calls_made} LLM calls for {report.candidate_pairs_found} pairs"
        ))

    def _process_batch(self, reg_id: str, data: Dict, session_id: str, report: IngestionReport) -> tuple[int, int, int]:
        """Handles LLM interaction and Neo4j edge generation for a single regulatory trigger."""
        reg_text_safe = data['reg_text'][:2400] + "…" if len(data['reg_text']) > 2400 else data['reg_text']
        policy_candidates = [
            {
                'policy_id': c.get('clause_id') or c.get('id'),
                'doc_id': c.get('doc_id'),
                'source_doc': c.get('source_doc'),
                'section': c.get('section', ''),
                'text': (c.get('text', '')[:2400] + "…") if len(c.get('text', '')) > 2400 else c.get('text', '')
            }
            for c in data.get('candidates', [])
        ]

        edges_written = 0
        unrelated_written = 0
        potential_conflicts = 0
        source_text_by_id = {
            str(c.get("clause_id") or c.get("id") or ""): c.get("text", "")
            for c in data.get("candidates", [])
        }
        candidate_ids = {
            str(candidate.get("clause_id") or candidate.get("id") or "")
            for candidate in data.get("candidates", [])
        }
        candidate_ids.discard("")

        reg_fp = compute_text_fingerprint(f"{data['reg_text']}\n{data.get('reg_section', '')}")
        cache_model = f"{self.model}:{_CLASSIFIER_CACHE_REVISION}"
        classifications = []
        uncached_candidates = []

        # Check LLM Classification Cache for each candidate
        for c in policy_candidates:
            pol_fp = compute_text_fingerprint(f"{c.get('section', '')}\n{c['text']}")
            cached = llm_cache.get(reg_fp, pol_fp, cache_model)
            if cached:
                classifications.append({
                    "policy_id": c["policy_id"],
                    "relationship": cached["relationship"],
                    "reasoning": cached["reasoning"]
                })
            else:
                uncached_candidates.append(c)

        if uncached_candidates:
            response_schema = {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "policy_id": {"type": "string", "enum": [str(c["policy_id"]) for c in uncached_candidates]},
                        "relationship": {
                            "type": "string",
                            "enum": ["CONFLICTS_WITH", "COMPLIES_WITH", "SUPPORTS", "IS_REDUNDANT", "NOT_RELATED"],
                        },
                        "reasoning": {"type": "string"},
                    },
                    "required": ["policy_id", "relationship", "reasoning"],
                    "additionalProperties": False,
                },
                "minItems": len(uncached_candidates),
                "maxItems": len(uncached_candidates),
            }

            prompt = f"""
        Compare the regulatory baseline clause with each policy/circular clause. Check actor, covered subject, scope, trigger/eligibility condition, action, exception, threshold, and deadline. Use section labels as context only. Definitions and title/authority wording are not operative requirements.

        Classify each relationship as one of:
        - CONFLICTS_WITH: Use only when the quoted operative terms cannot both be satisfied. Compare units and bound directions; a stricter compatible limit is not a conflict.
        - COMPLIES_WITH: The policy affirmatively covers the applicable obligation; wording similarity alone is insufficient.
        - SUPPORTS: The policy adds a concrete control/procedure that helps implement the requirement. State any incomplete coverage; do not call partial coverage complete compliance.
        - IS_REDUNDANT: The same obligation is repeated without a distinct control.
        - NOT_RELATED: This clause pair does not establish another relationship. A NOT_RELATED pair does not prove that the full policy set lacks coverage.
        Do not infer a missing requirement from a single pair. For every label, give concise rationale and quote exact evidence, including values, actors, conditions, or exceptions. If evidence is insufficient, say so.

        Regulation:
        {reg_text_safe}
        Regulatory section: {data.get('reg_section') or 'not specified'}

        Policies:
        {json.dumps(uncached_candidates, ensure_ascii=False)}

        Evaluate each policy against the regulation. Return a structured JSON array. 
        For each policy, provide:
        - "policy_id": The ID of the policy
        - "relationship": One of [CONFLICTS_WITH, COMPLIES_WITH, SUPPORTS, IS_REDUNDANT, NOT_RELATED]
        - "reasoning": A concise rationale grounded in exact operative text from both clauses. For CONFLICTS_WITH, quote incompatible requirements and identify the specific impossibility.
        
        Output ONLY valid, raw JSON. Do not include markdown backticks (```), explanations, or conversational filler. Your entire response must be parsable by json.loads.
        """

            try:
                client = self.classifier.llm if hasattr(self.classifier, 'llm') else self.classifier
                if client is None:
                    raise ValueError("LLM classifier is not configured")
                try:
                    response = client.predict(prompt, format=response_schema).strip()
                except Exception as schema_error:
                    logger.warning(
                        "Structured output was rejected for reg %s; retrying in JSON mode: %s",
                        reg_id,
                        schema_error,
                    )
                    response = client.predict(prompt, format="json").strip()
                
                # Sanitize the LLM Output Before Parsing
                clean_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", response, flags=re.MULTILINE)
                match = re.search(r"(\{.*\}|\[.*\])", clean_text, re.DOTALL)
                if match:
                    clean_text = match.group(1)
                
                new_classifications = json.loads(clean_text)
                if isinstance(new_classifications, dict):
                    new_classifications = [new_classifications]
                elif not isinstance(new_classifications, list):
                    new_classifications = []

                # Cache newly classified pairs
                cand_text_by_id = {str(c["policy_id"]): c["text"] for c in uncached_candidates}
                for item in new_classifications:
                    if isinstance(item, dict):
                        p_id = str(item.get("policy_id", "")).strip()
                        rel = str(item.get("relationship", "")).upper().strip()
                        reason = item.get("reasoning", "")
                        if p_id in cand_text_by_id:
                            candidate = next(c for c in uncached_candidates if str(c["policy_id"]) == p_id)
                            pol_fp = compute_text_fingerprint(f"{candidate.get('section', '')}\n{cand_text_by_id[p_id]}")
                            llm_cache.put(reg_fp, pol_fp, cache_model, rel, reason)

                classifications.extend(new_classifications)
            except Exception as e:
                logger.warning(f"LLM batch fallback for reg {reg_id}: {e}")
                report.errors.append(f"Batch fallback for reg {reg_id}: {e}")
                for c in uncached_candidates:
                    p_text = source_text_by_id.get(str(c["policy_id"]), c.get("text", ""))
                    if conflict_is_textually_supported(data.get("reg_text", ""), p_text):
                        rel = "CONFLICTS_WITH"
                        reason = "Direct contradiction supported by the quoted subject and incompatible quantity, bound, or operative mandate."
                    else:
                        rel = "NOT_RELATED"
                        reason = "No relationship could be verified without the classifier; lexical overlap alone is not evidence of compliance or support."
                    classifications.append({
                        "policy_id": c["policy_id"],
                        "relationship": rel,
                        "reasoning": reason,
                    })
        else:
            logger.info(f"All {len(policy_candidates)} candidates for reg {reg_id} retrieved from LLM cache.")

        # Some model versions still omit items despite the schema. Keep
        # every retrieved candidate classified so it does not appear as
        # silently unclassified in the graph/dashboard.
        returned_ids = {
            str(item.get("policy_id", "")).strip()
            for item in classifications
            if isinstance(item, dict)
        }
        missing_ids = candidate_ids - returned_ids
        if missing_ids:
            logger.warning(
                "Classifier omitted %d candidate(s) for reg %s; marking omitted results NOT_RELATED",
                len(missing_ids),
                reg_id,
            )
            classifications.extend(
                {
                    "policy_id": policy_id,
                    "relationship": "NOT_RELATED",
                    "reasoning": "The classifier returned no result for this retrieved pair. No relationship is verified; assess overall regulatory coverage separately.",
                }
                for policy_id in sorted(missing_ids)
            )
        
        if not driver:
            return edges_written, unrelated_written, potential_conflicts

        with driver.session() as session:
            for item in classifications:
                # FIX: Guard against string outputs or malformed list items
                if not isinstance(item, dict):
                    continue
                    
                raw_label = str(item.get("relationship", "")).upper().strip()
                rel_type = LABEL_TO_REL_TYPE.get(raw_label, REL_NOT_RELATED)
                reasoning = item.get("reasoning", "")
                pol_id = str(item.get("policy_id", "")).strip()
                
                if not rel_type or not pol_id or pol_id not in candidate_ids:
                    continue

                if rel_type == "CONFLICTS_WITH":
                    checked = validated_relationship(
                        raw_label, data.get("reg_text", ""), source_text_by_id.get(pol_id, "")
                    )
                    if checked == "POTENTIAL_CONFLICT":
                        potential_conflicts += 1
                        logger.info(
                            "Held unsupported conflict label for review: regulatory=%s policy=%s",
                            reg_id, pol_id,
                        )
                        continue
                    
                query = f"""
                    MATCH (r:{NODE_REGULATORY} {{id: $rid, session_id: $sid}})
                    MATCH (p:{NODE_POLICY}    {{id: $pid, session_id: $sid}})
                    MERGE (r)-[e:{rel_type}]->(p)
                    SET   e.classified_at = $ts,
                          e.model         = $model,
                          e.reasoning     = $reasoning,
                          e.conflict_evidence_verified = $conflict_verified
                    """
                parameters = {
                    "rid": reg_id,
                    "sid": session_id,
                    "pid": pol_id,
                    "ts": int(time.time()),
                    "model": self.model,
                    "reasoning": reasoning,
                    "conflict_verified": rel_type == "CONFLICTS_WITH",
                }
                self._run_experiment_write(
                    session, "neo4j_compliance_edge_writes", query, parameters
                )
                edges_written += 1
                if rel_type == REL_NOT_RELATED:
                    unrelated_written += 1
            
        return edges_written, unrelated_written, potential_conflicts

    def _retrieve_candidates(
        self,
        query_text: str,
        policy_clauses: List[Dict[str, Any]],
        query_vector=None,
        query_section: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        semantic_hits = []
        if self.embedder and self.index is not None:
            try:
                if query_vector is None:
                    safe_query = query_text[:4000] if len(query_text) > 4000 else query_text
                    query_vector = self.embedder.embed_query(safe_query)
                semantic_hits = self.embedder.secure_search(
                    index=self.index,
                    query_vector=query_vector,
                    clauses=policy_clauses,
                    k=min(max(8, self.top_k * 2), len(policy_clauses)),
                    # Keep the nearest results even when all distances are
                    # weak; lexical and structured signals rerank them below.
                    distance_threshold=4.0,
                )
            except Exception as e:
                logger.warning("Semantic candidate retrieval failed; retaining lexical channels: %s", e)

        try:
            normalized_hits = []
            for hit in semantic_hits:
                clause_data = hit.get("clause", hit)
                normalized = dict(clause_data)
                normalized["distance"] = hit.get("distance", hit.get("_distance", 4.0))
                normalized_hits.append(normalized)
            if not policy_clauses:
                return [
                    {
                        **hit,
                        "clause_id": hit.get("clause_id") or hit.get("id"),
                        "_distance": hit.get("distance"),
                        "_retrieval_score": max(0.0, 1.0 - min(4.0, float(hit.get("distance", 4.0))) / 4.0),
                    }
                    for hit in normalized_hits
                    if (hit.get("clause_id") or hit.get("id")) and hit.get("text")
                ]
            ranker = HybridCandidateRanker(policy_clauses)
            ranked = ranker.rank(
                query_text,
                semantic_hits=normalized_hits,
                limit=min(12, max(8, self.top_k * 2)),
                exhaustive=len(policy_clauses) <= 8,
                query_section=query_section,
            )
            candidates = []
            seen_candidates = set()
            for candidate in ranked:
                cid = candidate.get("clause_id") or candidate.get("id")
                text = candidate.get("text")
                if not cid or not text:
                    continue
                dedup_key = (
                    str(candidate.get("doc_id") or candidate.get("source_doc") or "").casefold(),
                    str(candidate.get("stable_clause_id") or cid).casefold(),
                )
                if dedup_key in seen_candidates:
                    continue
                seen_candidates.add(dedup_key)
                candidate["_distance"] = candidate.get("_retrieval_signals", {}).get("distance")
                candidates.append(candidate)
            return candidates
        except Exception as e:
            logger.error("Hybrid candidate ranking failed for query '%s...': %s", query_text[:60], e)
            return []


# ---------------------------------------------------------------------------
# Query helpers — called by runtime components
# ---------------------------------------------------------------------------

def get_direct_impacts(
    reg_clause_id: str,
    session_id: str,
    rel_types: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    if rel_types is None:
        rel_types = ALL_COMPLIANCE_RELS

    rel_pattern = "|".join(rel_types)
    if not driver:
        return []

    with driver.session() as session:
        result = session.run(
            f"""
            MATCH (r:{NODE_REGULATORY} {{id: $rid, session_id: $sid}})
                  -[e:{rel_pattern}]->
                  (p:{NODE_POLICY})
            RETURN p.id          AS clause_id,
                   p.text        AS text,
                   p.section     AS section,
                   type(e)       AS relationship,
                   e.classified_at AS classified_at,
                   e.reasoning     AS reasoning
            ORDER BY relationship, p.id
            """,
            {"rid": reg_clause_id, "sid": session_id}
        )
        return [record.data() for record in result]


def get_indirect_impacts(
    reg_clause_id: str,
    session_id: str,
    max_hops: int = 3,
) -> List[Dict[str, Any]]:
    if not driver:
        return []
    with driver.session() as session:
        result = session.run(
            f"""
            MATCH (r:{NODE_REGULATORY} {{id: $rid, session_id: $sid}})
                  -[e:CONFLICTS_WITH|COMPLIES_WITH|SUPPORTS]->
                  (direct:{NODE_POLICY})
            WITH direct
            MATCH (direct)-[:{EDGE_DEPENDS_ON}*1..{max_hops}]->(indirect:{NODE_POLICY})
            WHERE indirect.id <> direct.id
            RETURN DISTINCT
                   indirect.id      AS clause_id,
                   indirect.text    AS text,
                   indirect.section AS section,
                   'INDIRECT'       AS relationship
            """,
            {"rid": reg_clause_id, "sid": session_id}
        )
        return [record.data() for record in result]
