"""
targeted_reprocessor.py

Executes targeted embedding generation, candidate retrieval, and LLM classification
strictly for affected (added/modified) clauses during incremental knowledge graph updates.
Preserves existing embeddings and classifications for all unchanged clauses.
Integrates with persistent embedding_cache and llm_cache for maximum throughput.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import json
import hashlib
import logging
import re
import threading
import time
from typing import List, Dict, Set, Optional, Tuple, Any

try:
    from config import LLM_MAX_CONCURRENCY
except ImportError:
    try:
        from backend.config import LLM_MAX_CONCURRENCY
    except ImportError:
        LLM_MAX_CONCURRENCY = 2

from .version_manager import VersionedClause, DocumentVersion
from .change_manifest import ChangeManifest, ChangeType
from .relationship_invalidator import RelationshipInvalidator, InvalidationReport
try:
    from reasoning.graph_store import (
        LABEL_TO_REL_TYPE,
        REL_NOT_RELATED,
        ALL_COMPLIANCE_RELS,
        NODE_POLICY,
        NODE_REGULATORY
    )
    from reasoning.llm_cache import llm_cache
    from reasoning.relationship_guard import is_definition_clause, same_source_document, validated_relationship, conflict_is_textually_supported, _shared_subject_terms
    try:
        from embeddings.embedding_cache import compute_text_fingerprint
    except ImportError:
        def compute_text_fingerprint(text: str) -> str:
            return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
except ImportError:
    try:
        from backend.reasoning.graph_store import (
            LABEL_TO_REL_TYPE,
            REL_NOT_RELATED,
            ALL_COMPLIANCE_RELS,
            NODE_POLICY,
            NODE_REGULATORY
        )
        from backend.reasoning.llm_cache import llm_cache
        from backend.reasoning.relationship_guard import is_definition_clause, same_source_document, validated_relationship, conflict_is_textually_supported, _shared_subject_terms
        try:
            from backend.embeddings.embedding_cache import compute_text_fingerprint
        except ImportError:
            def compute_text_fingerprint(text: str) -> str:
                return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
    except ImportError:
        # Fallback constants for isolated unit testing
        LABEL_TO_REL_TYPE = {
            "CONFLICTS_WITH": "CONFLICTS_WITH",
            "COMPLIES_WITH": "COMPLIES_WITH",
            "SUPPORTS": "SUPPORTS",
            "IS_REDUNDANT": "IS_REDUNDANT",
            "NONE": "NOT_RELATED"
        }
        REL_NOT_RELATED = "NOT_RELATED"
        ALL_COMPLIANCE_RELS = ["CONFLICTS_WITH", "COMPLIES_WITH", "SUPPORTS", "IS_REDUNDANT"]
        def validated_relationship(relationship, _regulatory_text, _policy_text):
            return relationship
        def is_definition_clause(_text, _section=None):
            return False
        def same_source_document(_regulatory_clause, _policy_clause):
            return False
        def conflict_is_textually_supported(_reg, _pol):
            return False
        def _shared_subject_terms(_l, _r):
            return set()
        NODE_POLICY = "PolicyClause"
        NODE_REGULATORY = "RegulatoryClause"
        def compute_text_fingerprint(text: str) -> str:
            return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
        class DummyLLMCache:
            def get(self, *args, **kwargs): return None
            def put(self, *args, **kwargs): pass
        llm_cache = DummyLLMCache()

logger = logging.getLogger(__name__)

try:
    from services.hybrid_retrieval import HybridCandidateRanker
except ImportError:
    from backend.services.hybrid_retrieval import HybridCandidateRanker

_CLAUSE_REF_PATTERN = re.compile(
    r'\bclause[s]?\.?\s+(\d+(?:\.\d+)*)\b',
    re.IGNORECASE
)
_CONTEXT_REF_PATTERN = re.compile(
    r"\b(?:clause|section|regulation|rule)\s+([A-Za-z]?\d+(?:\.\d+)*(?:(?:\([A-Za-z0-9]+\))+(?=\W|$)|[A-Za-z]?\b))",
    re.IGNORECASE,
)
_CLASSIFIER_CACHE_REVISION = "relationship-evidence-v2"
@dataclass
class TargetedReprocessingReport:
    """
    Metrics and audit data for a targeted reprocessing run.
    """
    document_id: str
    session_id: str
    embeddings_generated: int = 0
    embeddings_reused: int = 0
    candidate_pairs_evaluated: int = 0
    llm_classification_calls: int = 0
    potential_conflicts_held: int = 0
    compliance_edges_written: int = 0
    dependency_edges_written: int = 0
    relationships_reused: int = 0
    relationships_deactivated: int = 0
    duration_seconds: float = 0.0
    errors: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def percentage_embeddings_saved(self) -> float:
        total = self.embeddings_generated + self.embeddings_reused
        if total == 0:
            return 100.0
        return round((self.embeddings_reused / total) * 100.0, 1)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "document_id": self.document_id,
            "session_id": self.session_id,
            "embeddings_generated": self.embeddings_generated,
            "embeddings_reused": self.embeddings_reused,
            "percentage_embeddings_saved": self.percentage_embeddings_saved,
            "candidate_pairs_evaluated": self.candidate_pairs_evaluated,
            "llm_classification_calls": self.llm_classification_calls,
            "potential_conflicts_held": self.potential_conflicts_held,
            "compliance_edges_written": self.compliance_edges_written,
            "dependency_edges_written": self.dependency_edges_written,
            "relationships_reused": self.relationships_reused,
            "relationships_deactivated": self.relationships_deactivated,
            "duration_seconds": round(self.duration_seconds, 4),
            "errors": self.errors,
            "details": self.details,
        }


class TargetedReprocessor:
    """
    Coordinates targeted embedding, candidate retrieval, and relationship generation.
    """

    def __init__(
        self,
        embedder=None,
        classifier=None,
        driver=None,
        invalidator: Optional[RelationshipInvalidator] = None,
    ):
        self.embedder = embedder
        self.classifier = classifier
        self.driver = driver
        self.invalidator = invalidator or RelationshipInvalidator(driver=driver)

    def _fetch_active_regulatory_clauses(self, session_id: str, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Retrieves active regulatory clauses from Neo4j."""
        if not self.driver:
            return []
        try:
            query = f"""
            MATCH (r:{NODE_REGULATORY})
            WHERE coalesce(r.status, 'active') = 'active'
              AND (($uid IS NOT NULL AND r.user_id = $uid)
                   OR ($uid IS NULL AND r.session_id = $sid))
            RETURN r.id AS id, r.text AS text, r.source_doc AS source_doc, r.section AS section
            """
            with self.driver.session() as session:
                res = session.run(query, {"uid": user_id, "sid": session_id})
                return [dict(rec) for rec in res]
        except Exception as e:
            logger.warning(f"Could not fetch active regulatory clauses from Neo4j: {e}")
            return []

    def _fetch_previously_connected_regulatory_ids(
        self, old_clause_ids: Set[str], session_id: str,
        user_id: Optional[str] = None, doc_id: Optional[str] = None,
        old_graph_id: Optional[str] = None, by_policy: bool = False,
    ):
        """Finds regulatory clauses previously connected to modified policy clauses."""
        if not self.driver or not old_clause_ids:
            return set()
        try:
            query = f"""
            MATCH (r:{NODE_REGULATORY})-[e]->(p:{NODE_POLICY})
            WHERE p.id IN $old_ids
              AND ($doc_id IS NULL OR p.doc_id = $doc_id)
              AND (($uid IS NOT NULL AND p.user_id = $uid AND r.user_id = $uid)
                   OR ($uid IS NULL AND p.session_id = $sid AND r.session_id = $sid))
              AND ($graph_id IS NULL OR e.graph_id = $graph_id)
            RETURN DISTINCT r.id AS rid, r.doc_id AS rdoc, p.id AS pid
            """
            with self.driver.session() as session:
                res = session.run(query, {
                    "old_ids": list(old_clause_ids),
                    "uid": user_id,
                    "sid": session_id,
                    "doc_id": doc_id,
                    "graph_id": old_graph_id,
                })
                if by_policy:
                    return {(rec["pid"], rec["rdoc"], rec["rid"]) for rec in res}
                return {rec["rid"] for rec in res}
        except Exception as e:
            logger.warning(f"Failed to query previously connected relationships: {e}")
            return set()

    def _deterministic_classify_pair(
        self,
        reg_text: str,
        pol_text: str,
    ) -> Tuple[str, str]:
        """Deterministic textual classification fallback when LLM is unavailable or timed out."""
        if conflict_is_textually_supported(reg_text, pol_text):
            return (
                "CONFLICTS_WITH",
                "Direct contradiction supported by the quoted subject and incompatible quantity, bound, or operative mandate.",
            )
        return (
            REL_NOT_RELATED,
            "No relationship was verified without a classifier; shared vocabulary alone is not evidence of compliance or support.",
        )

    @staticmethod
    def _clause_context(target, clauses, max_chars: int = 900) -> str:
        """Collect nearby same-section and explicitly referenced clauses as context."""
        if not target or not clauses:
            return ""

        def value(clause, name, default=None):
            return clause.get(name, default) if isinstance(clause, dict) else getattr(clause, name, default)

        target_id = value(target, "stable_clause_id") or value(target, "clause_id") or value(target, "id")
        target_text = value(target, "text", "")
        target_section = value(target, "section")
        target_parent = value(target, "parent_id")
        target_index = next((
            index for index, clause in enumerate(clauses)
            if clause is target or (
                (value(clause, "stable_clause_id") or value(clause, "clause_id") or value(clause, "id")) == target_id
                and value(clause, "text", "") == target_text
            )
        ), None)

        related = []
        if target_index is not None:
            for index in (target_index - 1, target_index + 1):
                if index < 0 or index >= len(clauses):
                    continue
                clause = clauses[index]
                same_parent = target_parent and value(clause, "parent_id") == target_parent
                same_section = target_section and value(clause, "section") == target_section
                if same_parent or same_section:
                    related.append(clause)

        references = {_ref.casefold() for _ref in _CONTEXT_REF_PATTERN.findall(target_text or "")}
        target_doc = value(target, "doc_id") or value(target, "source_doc")
        if references:
            for clause in clauses:
                clause_id = str(value(clause, "clause_id") or value(clause, "id") or "").casefold()
                clause_doc = value(clause, "doc_id") or value(clause, "source_doc")
                if target_doc and clause_doc and str(target_doc).casefold() != str(clause_doc).casefold():
                    continue
                if clause_id in references and clause is not target:
                    related.append(clause)

        output = []
        seen = set()
        for clause in related:
            clause_id = str(value(clause, "clause_id") or value(clause, "id") or "")
            text = " ".join((value(clause, "text", "") or "").split())
            if not text or clause_id in seen:
                continue
            seen.add(clause_id)
            snippet = f"{clause_id}: {text[:450]}"
            output.append(snippet)
        context = " | ".join(output)
        return context[:max_chars]

    def _classify_pair_internal(
        self,
        reg_id: str,
        reg_text: str,
        pol_c: VersionedClause,
        model_name: str,
        dry_run: bool,
        report: TargetedReprocessingReport,
        use_llm: bool = True,
        reg_context: str = "",
        policy_context: str = "",
    ) -> Tuple[Optional[str], str, bool]:
        """Classifies a regulatory-policy clause pair using cache, LLM, or fallback.
        Returns (rel_type, reasoning, llm_failed).
        """
        reg_fp = compute_text_fingerprint(f"{reg_text}\n{reg_context}")
        pol_fp = compute_text_fingerprint(f"{pol_c.text}\n{policy_context}")
        cache_model_name = f"{model_name}:{_CLASSIFIER_CACHE_REVISION}"

        cached = llm_cache.get(reg_fp, pol_fp, cache_model_name)
        if cached:
            relationship = validated_relationship(cached["relationship"], reg_text, pol_c.text)
            if relationship == "POTENTIAL_CONFLICT":
                return relationship, cached.get("reasoning", ""), False
            rel_type = LABEL_TO_REL_TYPE.get(relationship, REL_NOT_RELATED)
            return rel_type, cached.get("reasoning", ""), False

        if self.classifier and not dry_run and use_llm:
            try:
                report.llm_classification_calls += 1
                prompt = f"""
Compare the regulatory requirement with the policy/circular clause. Return exactly one relationship:
CONFLICTS_WITH, COMPLIES_WITH, SUPPORTS, IS_REDUNDANT, or NOT_RELATED.

Guidelines:
- Check the same actor, covered subject, scope, trigger/eligibility condition, action, exception, and effective deadline.
- CONFLICTS_WITH: use only when quoted operative wording cannot be satisfied together. Compare actual units and bound directions; a stricter compatible limit is not a conflict.
- COMPLIES_WITH: use only when the policy clause affirmatively covers the applicable regulatory obligation. Similar wording alone is insufficient.
- SUPPORTS: use when the policy adds an operational control or procedure that helps implement the requirement; state any uncovered part and do not call partial coverage complete compliance.
- IS_REDUNDANT: use only when it repeats the same obligation without adding a distinct control.
- NOT_RELATED: the pair does not establish one of the relationships above. Do not use it to claim the whole policy set lacks coverage.
- If a possible contradiction lacks direct evidence in the supplied wording, return NOT_RELATED and explain what would need review; do not guess.
- Give a concise rationale quoting the exact phrases, values, units, actor, or condition supporting the label. State when evidence is insufficient.

Definitions, headings, and preamble statements are not operative requirements and must NOT alone produce any compliance relationship.

Regulatory clause ({reg_id}):
{reg_text[:2400]}

Related regulatory context (for references/conditions only; not independent proof):
{reg_context[:900] or "None available."}

Policy clause ({pol_c.clause_id}):
{pol_c.text[:2400]}

Related policy context (for references/conditions only; not independent proof):
{policy_context[:900] or "None available."}

Return JSON:
{{"relationship": "...", "reasoning": "..."}}. For a conflict, reasoning must identify the textually supported incompatible requirements.
"""
                client = self.classifier.llm if hasattr(self.classifier, 'llm') else self.classifier
                resp = client.predict(prompt, format="json").strip()
                clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", resp, flags=re.MULTILINE)
                m = re.search(r"(\{.*\})", clean, re.DOTALL)
                if m:
                    clean = m.group(1)
                parsed = json.loads(clean)
                raw_rel = str(parsed.get("relationship", "")).upper().strip()
                relationship = validated_relationship(raw_rel, reg_text, pol_c.text)
                if relationship == "POTENTIAL_CONFLICT":
                    return relationship, parsed.get("reasoning", ""), False
                rel_type = LABEL_TO_REL_TYPE.get(relationship, REL_NOT_RELATED)
                reasoning = parsed.get("reasoning", "")
                llm_cache.put(reg_fp, pol_fp, cache_model_name, raw_rel, reasoning)
                return rel_type, reasoning, False
            except Exception as e:
                logger.warning(f"LLM classification fallback for reg {reg_id} -> pol {pol_c.clause_id}: {e}")
                report.errors.append(f"Classification fallback for reg {reg_id} -> pol {pol_c.clause_id}: {e}")
                rel_type, reasoning = self._deterministic_classify_pair(reg_text, pol_c.text)
                return rel_type, reasoning, True
        else:
            rel_type, reasoning = self._deterministic_classify_pair(reg_text, pol_c.text)
            return rel_type, reasoning, False

    def _classify_reg_batch(
        self,
        reg: Dict[str, Any],
        pol_candidates: List[VersionedClause],
        regulatory_clauses: List[Dict[str, Any]],
        policy_clauses: List[VersionedClause],
        model_name: str,
        dry_run: bool,
        report: TargetedReprocessingReport,
        use_llm: bool = True,
        lock: Optional[threading.Lock] = None,
    ) -> List[Tuple[VersionedClause, Optional[str], str, bool]]:
        """
        Classify all candidate policy clauses for a single regulatory clause using
        cache lookups first and a single batched JSON LLM prompt for uncached pairs.
        """
        reg_id = str(reg.get("clause_id") or reg.get("id") or "")
        reg_text = reg.get("text", "")
        reg_context = self._clause_context(reg, regulatory_clauses)
        reg_fp = compute_text_fingerprint(f"{reg_text}\n{reg_context}")
        cache_model_name = f"{model_name}:{_CLASSIFIER_CACHE_REVISION}"

        results_by_pid: Dict[str, Tuple[VersionedClause, Optional[str], str, bool]] = {}
        uncached: List[Tuple[VersionedClause, str, str]] = []

        for pol_c in pol_candidates:
            pol_context = self._clause_context(pol_c, policy_clauses)
            pol_fp = compute_text_fingerprint(f"{pol_c.text}\n{pol_context}")
            cached = llm_cache.get(reg_fp, pol_fp, cache_model_name)
            if cached:
                relationship = validated_relationship(cached["relationship"], reg_text, pol_c.text)
                if relationship == "POTENTIAL_CONFLICT":
                    results_by_pid[pol_c.stable_clause_id] = (pol_c, relationship, cached.get("reasoning", ""), False)
                else:
                    rel_type = LABEL_TO_REL_TYPE.get(relationship, REL_NOT_RELATED)
                    results_by_pid[pol_c.stable_clause_id] = (pol_c, rel_type, cached.get("reasoning", ""), False)
            else:
                uncached.append((pol_c, pol_context, pol_fp))

        if uncached:
            if self.classifier and not dry_run and use_llm:
                if len(uncached) == 1:
                    pol_c, pol_context, _ = uncached[0]
                    if lock:
                        with lock:
                            rel_type, reasoning, failed = self._classify_pair_internal(
                                reg_id, reg_text, pol_c, model_name, dry_run, report,
                                use_llm=True, reg_context=reg_context, policy_context=pol_context,
                            )
                    else:
                        rel_type, reasoning, failed = self._classify_pair_internal(
                            reg_id, reg_text, pol_c, model_name, dry_run, report,
                            use_llm=True, reg_context=reg_context, policy_context=pol_context,
                        )
                    results_by_pid[pol_c.stable_clause_id] = (pol_c, rel_type, reasoning, failed)
                else:
                    try:
                        if lock:
                            with lock:
                                report.llm_classification_calls += 1
                        else:
                            report.llm_classification_calls += 1

                        cand_blocks = []
                        for idx, (pol_c, pol_context, _) in enumerate(uncached, start=1):
                            cand_blocks.append(
                                f"[{idx}] Policy clause_id={pol_c.clause_id}\n"
                                f"Text: {pol_c.text[:1600]}\n"
                                f"Related context: {pol_context[:500] or 'None'}"
                            )

                        prompt = (
                            "Compare the regulatory requirement against each candidate policy clause below.\n"
                            "For each candidate, return exactly one relationship from: "
                            "CONFLICTS_WITH, COMPLIES_WITH, SUPPORTS, IS_REDUNDANT, or NOT_RELATED.\n\n"
                            "Guidelines:\n"
                            "- CONFLICTS_WITH: quoted operative wording cannot be satisfied together (compare units & bound directions; stricter compatible limit is not a conflict).\n"
                            "- COMPLIES_WITH: policy clause affirmatively covers the regulatory obligation.\n"
                            "- SUPPORTS: policy adds an operational control/procedure helping implement the requirement.\n"
                            "- IS_REDUNDANT: repeats the same obligation without adding a distinct control.\n"
                            "- NOT_RELATED: does not establish any relationship above.\n\n"
                            f"Regulatory clause ({reg_id}):\n{reg_text[:2000]}\n"
                            f"Related regulatory context: {reg_context[:600] or 'None'}\n\n"
                            "Candidate Policy Clauses:\n" + "\n\n".join(cand_blocks) + "\n\n"
                            "Return ONLY valid JSON in this exact shape:\n"
                            '{"results": [{"policy_clause_id": "...", "relationship": "...", "reasoning": "..."}]}'
                        )

                        client = self.classifier.llm if hasattr(self.classifier, "llm") else self.classifier
                        resp = client.predict(prompt, format="json").strip()
                        clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", resp, flags=re.MULTILINE)
                        m = re.search(r"(\{.*\})", clean, re.DOTALL)
                        if m:
                            clean = m.group(1)
                        parsed = json.loads(clean)
                        items = parsed.get("results", []) if isinstance(parsed, dict) else []
                        by_cid = {
                            str(item.get("policy_clause_id", "")).strip(): item
                            for item in items if isinstance(item, dict)
                        }
                        single_fallback = (
                            parsed
                            if isinstance(parsed, dict) and not items and "relationship" in parsed
                            else None
                        )

                        for pol_c, _, pol_fp in uncached:
                            item = by_cid.get(str(pol_c.clause_id).strip()) or single_fallback
                            if not item:
                                rel_type, reasoning = self._deterministic_classify_pair(reg_text, pol_c.text)
                                results_by_pid[pol_c.stable_clause_id] = (pol_c, rel_type, reasoning, False)
                                continue
                            raw_rel = str(item.get("relationship", "")).upper().strip()
                            reasoning = str(item.get("reasoning", "")).strip()
                            relationship = validated_relationship(raw_rel, reg_text, pol_c.text)
                            if relationship == "POTENTIAL_CONFLICT":
                                results_by_pid[pol_c.stable_clause_id] = (pol_c, relationship, reasoning, False)
                            else:
                                rel_type = LABEL_TO_REL_TYPE.get(relationship, REL_NOT_RELATED)
                                llm_cache.put(reg_fp, pol_fp, cache_model_name, raw_rel, reasoning)
                                results_by_pid[pol_c.stable_clause_id] = (pol_c, rel_type, reasoning, False)
                    except Exception as exc:
                        logger.warning("Batched LLM classification fallback for reg %s: %s", reg_id, exc)
                        if lock:
                            with lock:
                                report.errors.append(f"Batched classification fallback for reg {reg_id}: {exc}")
                        else:
                            report.errors.append(f"Batched classification fallback for reg {reg_id}: {exc}")
                        for pol_c, _, _ in uncached:
                            rel_type, reasoning = self._deterministic_classify_pair(reg_text, pol_c.text)
                            results_by_pid[pol_c.stable_clause_id] = (pol_c, rel_type, reasoning, True)
            else:
                for pol_c, _, _ in uncached:
                    rel_type, reasoning = self._deterministic_classify_pair(reg_text, pol_c.text)
                    results_by_pid[pol_c.stable_clause_id] = (pol_c, rel_type, reasoning, False)

        return [results_by_pid[p.stable_clause_id] for p in pol_candidates if p.stable_clause_id in results_by_pid]

    def _classify_incremental_batches(
        self, groups, regulatory_clauses, policy_clauses, model_name, dry_run, report,
    ):
        """Run a bounded set of model calls and keep deterministic results on model failure."""
        if not groups:
            return
        started = time.perf_counter()
        workers = max(1, min(LLM_MAX_CONCURRENCY, len(groups)))
        consecutive_failures = 0

        def classify(group, use_llm):
            reg, candidates = group
            batch_report = TargetedReprocessingReport(report.document_id, report.session_id)
            results = self._classify_reg_batch(
                reg, candidates, regulatory_clauses, policy_clauses,
                model_name, dry_run, batch_report, use_llm=use_llm,
            )
            return reg, results, batch_report

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(groups), workers):
                wave = groups[start:start + workers]
                use_llm = consecutive_failures < 2 and time.perf_counter() - started < 30
                if use_llm and self.classifier and not dry_run:
                    pending = [pool.submit(classify, group, True) for group in wave]
                    completed = (future.result() for future in pending)
                else:
                    completed = (classify(group, False) for group in wave)
                for reg, results, batch_report in completed:
                    report.llm_classification_calls += batch_report.llm_classification_calls
                    if batch_report.errors:
                        report.details.setdefault("classification_warnings", []).extend(batch_report.errors)
                        consecutive_failures += 1
                    elif batch_report.llm_classification_calls:
                        consecutive_failures = 0
                    yield reg, results

    def _select_candidate_pairs(
        self,
        regulatory_clauses: List[Dict[str, Any]],
        policy_version: DocumentVersion,
        cached_only: bool = False,
    ) -> List[Tuple[Dict[str, Any], VersionedClause]]:
        """Use bounded hybrid retrieval, with exhaustive classification for small sets."""
        policy_clauses = policy_version.clauses
        eligible_policies = [
            pol_c for pol_c in policy_clauses
            if (pol_c.text or "").strip() and not is_definition_clause(pol_c.text, pol_c.section)
        ]
        eligible_regs = [
            reg for reg in regulatory_clauses
            if (reg.get("clause_id") or reg.get("id"))
            and (reg.get("text") or "").strip()
            and not is_definition_clause(reg.get("text", ""), reg.get("section"))
            and not same_source_document(reg, policy_version)
        ]
        if not eligible_policies or not eligible_regs:
            return []

        ranker = HybridCandidateRanker(eligible_policies)
        exhaustive = False
        semantic_hits_by_reg = {}

        # Run FAISS semantic retrieval whenever an embedder is available so
        # HybridCandidateRanker combines semantic + lexical + quantity signals.
        if self.embedder and all(
            hasattr(self.embedder, name)
            for name in ("generate_embeddings", "build_index", "embed_documents", "secure_search")
        ):
            try:
                pol_dicts = [
                    {
                        "clause_id": c.clause_id,
                        "stable_clause_id": c.stable_clause_id,
                        "text": c.text,
                        "parent_id": c.parent_id,
                        "doc_id": c.doc_id,
                        "source_doc": c.metadata.get("source_doc"),
                        "section": c.section,
                    }
                    for c in eligible_policies
                ]
                if cached_only:
                    index, valid_pol_dicts = self.embedder.cached_clause_index(pol_dicts)
                else:
                    vectors, valid_pol_dicts = self.embedder.generate_embeddings(pol_dicts)
                    index = self.embedder.build_index(vectors) if len(valid_pol_dicts) else None
                if index is not None:
                    reg_texts = [(r.get("text") or "")[:4000] for r in eligible_regs]
                    query_vectors = self.embedder.embed_documents(reg_texts)
                    for reg_index, (reg, q_vec) in enumerate(zip(eligible_regs, query_vectors)):
                        semantic_hits_by_reg[reg_index] = self.embedder.secure_search(
                            index=index,
                            query_vector=q_vec,
                            clauses=valid_pol_dicts,
                            k=min(4, len(valid_pol_dicts)),
                            distance_threshold=1.2,
                        )
            except Exception as exc:
                logger.warning("Hybrid retrieval will continue without semantic hits: %s", exc)

        pairs = []
        seen = set()
        per_reg_limit = 4
        by_identity = {c.stable_clause_id: c for c in eligible_policies}
        for reg_index, reg in enumerate(eligible_regs):
            ranked = ranker.rank(
                reg.get("text", ""),
                semantic_hits=semantic_hits_by_reg.get(reg_index, []),
                limit=per_reg_limit,
                exhaustive=exhaustive,
                query_section=reg.get("section"),
            )
            for candidate in ranked:
                policy_clause = by_identity.get(candidate.get("stable_clause_id"))
                if not policy_clause:
                    # Older/malformed clause snapshots may not have stable IDs.
                    policy_clause = next((
                        c for c in eligible_policies
                        if c.clause_id == candidate.get("clause_id")
                        and c.text == candidate.get("text")
                    ), None)
                if not policy_clause or same_source_document(reg, policy_clause):
                    continue
                pair_key = (reg_index, policy_clause.stable_clause_id)
                if pair_key not in seen:
                    seen.add(pair_key)
                    pairs.append((reg, policy_clause))
        return pairs

    def evaluate_policy_against_baseline(
        self,
        policy_version: DocumentVersion,
        regulatory_clauses: List[Dict[str, Any]],
        session_id: str,
        user_id: Optional[str] = None,
        graph_id: Optional[str] = None,
        baseline_id: Optional[str] = None,
        dry_run: bool = False,
    ) -> TargetedReprocessingReport:
        """
        Evaluates a complete policy version against an active regulatory baseline.
        Used on initial policy upload or when generating a historical combination.
        """
        t0 = time.perf_counter()
        report = TargetedReprocessingReport(
            document_id=policy_version.doc_id,
            session_id=session_id,
        )

        model_name = getattr(self.classifier, "model_name", "llama3") if self.classifier else "llama3"
        policy_clauses = policy_version.clauses
        report.embeddings_generated = len(policy_clauses)

        # 1. Intra-policy dependencies
        known_ids = {c.clause_id for c in policy_clauses}
        dependencies = []
        for c in policy_clauses:
            referenced = set(_CLAUSE_REF_PATTERN.findall(c.text))
            referenced = {r for r in referenced if r in known_ids and r != c.clause_id}
            for target_id in referenced:
                dependencies.append({"src": c.clause_id, "tgt": target_id})
        report.dependency_edges_written = len(dependencies)

        if self.driver and dependencies and not dry_run:
            try:
                with self.driver.session() as session:
                    cypher_dep = f"""
                    UNWIND $deps AS d
                    MATCH (s:{NODE_POLICY} {{id: d.src, doc_id: $pdoc, user_id: $uid}})
                    MATCH (t:{NODE_POLICY} {{id: d.tgt, doc_id: $pdoc, user_id: $uid}})
                    WHERE ($ver IS NULL OR (s.version_num = $ver AND t.version_num = $ver))
                    MERGE (s)-[:DEPENDS_ON]->(t)
                    """
                    session.run(cypher_dep, {
                        "deps": dependencies,
                        "pdoc": policy_version.doc_id,
                        "uid": user_id or "default_user",
                        "ver": policy_version.version_num
                    })
            except Exception as e:
                logger.error(f"Failed to write dependencies: {e}")

        # 2. Evaluate candidate pairs (batched per regulatory clause + bounded concurrency)
        candidate_pairs = self._select_candidate_pairs(regulatory_clauses, policy_version)
        new_edges = []
        coverage_outcomes: Dict[Tuple[str, str], List[Optional[str]]] = {}

        # Group candidate policy clauses by regulatory clause for 1-prompt-per-reg batching
        grouped_regs: Dict[str, Tuple[Dict[str, Any], List[VersionedClause]]] = {}
        for reg, pol_c in candidate_pairs:
            key = f"{reg.get('doc_id') or reg.get('source_doc') or ''}:{reg.get('clause_id') or reg.get('id') or ''}"
            if key not in grouped_regs:
                grouped_regs[key] = (reg, [])
            grouped_regs[key][1].append(pol_c)

        report_lock = threading.Lock()
        batch_results: List[Tuple[Dict[str, Any], List[Tuple[VersionedClause, Optional[str], str, bool]]]] = []
        max_workers = max(1, min(LLM_MAX_CONCURRENCY, len(grouped_regs) or 1))

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(
                    self._classify_reg_batch,
                    reg,
                    pol_list,
                    regulatory_clauses,
                    policy_version.clauses,
                    model_name,
                    dry_run,
                    report,
                    True,
                    report_lock,
                ): reg
                for reg, pol_list in grouped_regs.values()
            }
            for fut in as_completed(futures):
                reg = futures[fut]
                batch_results.append((reg, fut.result()))

        for reg, classified_list in batch_results:
            reg_id = reg.get("clause_id") or reg.get("id") or ""
            outcome_key = (
                str(reg.get("doc_id") or reg.get("source_doc") or ""),
                str(reg_id),
            )
            for pol_c, rel_type, reasoning, _llm_failed in classified_list:
                report.candidate_pairs_evaluated += 1
                coverage_outcomes.setdefault(outcome_key, []).append(rel_type)

                if rel_type == "POTENTIAL_CONFLICT":
                    report.potential_conflicts_held += 1
                    continue
                if rel_type and rel_type in ALL_COMPLIANCE_RELS:
                    report.compliance_edges_written += 1
                    new_edges.append({
                        "rid": reg_id,
                        "rdoc": reg.get("doc_id"),
                        "pid": pol_c.clause_id,
                        "rel": rel_type,
                        "reasoning": reasoning,
                        "ts": int(time.time()),
                        "model": model_name,
                        "conflict_verified": rel_type == "CONFLICTS_WITH",
                        "ver": policy_version.version_num,
                        "sid": session_id,
                        "gid": graph_id or f"graph_{user_id}_{baseline_id}_{policy_version.doc_id}_v{policy_version.version_num}",
                        "bid": baseline_id or "default_baseline",
                        "uid": user_id or "default_user",
                        "pdoc": policy_version.doc_id
                    })

        potential_gaps = []
        for reg in regulatory_clauses:
            reg_id = str(reg.get("clause_id") or reg.get("id") or "")
            if (
                not reg_id
                or not (reg.get("text") or "").strip()
                or is_definition_clause(reg.get("text", ""), reg.get("section"))
                or same_source_document(reg, policy_version)
            ):
                continue
            outcome_key = (str(reg.get("doc_id") or reg.get("source_doc") or ""), reg_id)
            outcomes = coverage_outcomes.get(outcome_key, [])
            if any(result in {"CONFLICTS_WITH", "COMPLIES_WITH", "SUPPORTS", "IS_REDUNDANT"} for result in outcomes):
                continue
            if any(result == "POTENTIAL_CONFLICT" for result in outcomes):
                potential_gaps.append({
                    "regulatory_doc_id": outcome_key[0],
                    "regulatory_clause_id": reg_id,
                    "status": "REVIEW_REQUIRED",
                    "reason": "A possible conflict was held because the supplied clauses did not provide enough direct evidence to verify it.",
                })
            else:
                potential_gaps.append({
                    "regulatory_doc_id": outcome_key[0],
                    "regulatory_clause_id": reg_id,
                    "status": "POTENTIAL_COVERAGE_GAP",
                    "reason": "No retrieved policy clause established a relationship. This is a review signal, not proof that the policy omits the requirement.",
                })
        report.details["potential_coverage_gaps"] = potential_gaps

        # 3. Write edges to Neo4j
        if self.driver and new_edges and not dry_run:
            try:
                with self.driver.session() as session:
                    with session.begin_transaction() as tx:
                        for edge in new_edges:
                            rel_name = edge["rel"]
                            cypher = f"""
                            MATCH (r:{NODE_REGULATORY} {{id: $rid, doc_id: $rdoc, user_id: $uid}})
                            MATCH (p:{NODE_POLICY} {{id: $pid, doc_id: $pdoc, user_id: $uid}})
                            WHERE ($ver IS NULL OR p.version_num = $ver)
                            MERGE (r)-[e:{rel_name}]->(p)
                            SET e.graph_id = $gid,
                                e.regulatory_baseline_id = $bid,
                                e.policy_doc_id = $pdoc,
                                e.policy_version_num = $ver,
                                e.user_id = $uid,
                                e.classified_at = $ts,
                                e.model = $model,
                                e.reasoning = $reasoning,
                                e.conflict_evidence_verified = $conflict_verified,
                                e.status = 'active'
                            """
                            tx.run(cypher, edge)
                        tx.commit()
            except Exception as e:
                logger.error(f"Failed to write compliance edges to Neo4j: {e}")
                report.errors.append(str(e))

        report.details["edges"] = new_edges
        report.duration_seconds = time.perf_counter() - t0
        return report

    def reprocess_incremental_regulatory(
        self,
        manifest: ChangeManifest,
        regulatory_clauses: List[Dict[str, Any]],
        policy_versions: List[DocumentVersion],
        session_id: str,
        user_id: Optional[str] = None,
        baseline_id: Optional[str] = None,
        dry_run: bool = False,
    ) -> TargetedReprocessingReport:
        """
        Executes incremental updates across active policy documents when regulatory requirements change.
        Only re-evaluates candidate pairs for added or modified regulatory clauses.
        """
        t0 = time.perf_counter()
        report = TargetedReprocessingReport(
            document_id=manifest.document_id,
            session_id=session_id,
        )

        affected_reg_ids = set(manifest.added) | set(manifest.modified)
        unchanged_reg_ids = set(manifest.unchanged)

        updated_document_clauses = [
            reg for reg in regulatory_clauses
            if not reg.get("doc_id") or reg["doc_id"] == manifest.document_id
        ]
        affected_regs = [r for r in updated_document_clauses if (r.get("clause_id") or r.get("id")) in affected_reg_ids]
        unchanged_regs = [r for r in updated_document_clauses if (r.get("clause_id") or r.get("id")) in unchanged_reg_ids]

        report.embeddings_reused = len(unchanged_regs)
        report.embeddings_generated = len(affected_regs)

        model_name = getattr(self.classifier, "model_name", "llama3") if self.classifier else "llama3"
        all_new_edges = []
        for pol_ver in policy_versions:
            new_edges = []
            policy_coverage_outcomes: Dict[Tuple[str, str], List[Optional[str]]] = {}
            policy_key = hashlib.sha256(pol_ver.doc_id.encode("utf-8")).hexdigest()[:20]
            policy_session_id = f"version_{user_id}_{policy_key}" if user_id else session_id
            gid = f"graph_{user_id}_{baseline_id}_{pol_ver.doc_id}_v{pol_ver.version_num}"
            groups = {}
            for reg, pol_c in self._select_candidate_pairs(affected_regs, pol_ver, cached_only=True):
                groups.setdefault(id(reg), (reg, []))[1].append(pol_c)
            for reg, classified in self._classify_incremental_batches(
                list(groups.values()), regulatory_clauses, pol_ver.clauses, model_name, dry_run, report,
            ):
                reg_id = reg.get("clause_id") or reg.get("id") or ""
                coverage_key = (str(reg.get("doc_id") or reg.get("source_doc") or ""), str(reg_id))
                for pol_c, rel_type, reasoning, _failed in classified:
                    report.candidate_pairs_evaluated += 1
                    policy_coverage_outcomes.setdefault(coverage_key, []).append(rel_type)
                    if rel_type == "POTENTIAL_CONFLICT":
                        report.potential_conflicts_held += 1
                        continue
                    if rel_type and rel_type in ALL_COMPLIANCE_RELS:
                        report.compliance_edges_written += 1
                        edge_dict = {
                            "rid": reg_id,
                            "rdoc": reg.get("doc_id"),
                            "pid": pol_c.clause_id,
                            "rel": rel_type,
                            "reasoning": reasoning,
                            "ts": int(time.time()),
                            "model": model_name,
                            "conflict_verified": rel_type == "CONFLICTS_WITH",
                            "ver": pol_ver.version_num,
                            "sid": policy_session_id,
                            "gid": gid,
                            "bid": baseline_id or "default_baseline",
                            "uid": user_id or "default_user",
                            "pdoc": pol_ver.doc_id
                        }
                        new_edges.append(edge_dict)
                        all_new_edges.append(edge_dict)

            for reg in affected_regs:
                reg_id = str(reg.get("clause_id") or reg.get("id") or "")
                if not reg_id or is_definition_clause(reg.get("text", ""), reg.get("section")):
                    continue
                coverage_key = (str(reg.get("doc_id") or reg.get("source_doc") or ""), reg_id)
                outcomes = policy_coverage_outcomes.get(coverage_key, [])
                if any(result in {"CONFLICTS_WITH", "COMPLIES_WITH", "SUPPORTS", "IS_REDUNDANT"} for result in outcomes):
                    continue
                if any(result == "POTENTIAL_CONFLICT" for result in outcomes):
                    gap_status = "REVIEW_REQUIRED"
                    reason = "A possible conflict was held because direct evidence was insufficient."
                else:
                    gap_status = "POTENTIAL_COVERAGE_GAP"
                    reason = "No retrieved policy clause established a relationship; review this requirement across the full policy set."
                report.details.setdefault("potential_coverage_gaps", []).append({
                    "policy_doc_id": pol_ver.doc_id,
                    "policy_version": pol_ver.version_num,
                    "regulatory_doc_id": coverage_key[0],
                    "regulatory_clause_id": reg_id,
                    "status": gap_status,
                    "reason": reason,
                })

            if self.driver and new_edges and not dry_run:
                try:
                    with self.driver.session() as session:
                        with session.begin_transaction() as tx:
                            edges_by_type = {}
                            for edge in new_edges:
                                edges_by_type.setdefault(edge["rel"], []).append(edge)
                            for rel_name, edges in edges_by_type.items():
                                cypher = f"""
                                UNWIND $edges AS edge
                                MATCH (r:{NODE_REGULATORY} {{id: edge.rid, doc_id: edge.rdoc, user_id: edge.uid}})
                                MATCH (p:{NODE_POLICY} {{id: edge.pid, doc_id: edge.pdoc, user_id: edge.uid}})
                                WHERE (edge.ver IS NULL OR p.version_num = edge.ver)
                                MERGE (r)-[e:{rel_name}]->(p)
                                SET e.graph_id = edge.gid,
                                    e.regulatory_baseline_id = edge.bid,
                                    e.policy_doc_id = edge.pdoc,
                                    e.policy_version_num = edge.ver,
                                    e.user_id = edge.uid,
                                    e.classified_at = edge.ts,
                                    e.model = edge.model,
                                    e.reasoning = edge.reasoning,
                                    e.conflict_evidence_verified = edge.conflict_verified,
                                    e.status = 'active'
                                """
                                tx.run(cypher, {"edges": edges})
                            tx.commit()
                except Exception as e:
                    logger.error(f"Failed to write incremental regulatory compliance edges: {e}")
                    report.errors.append(str(e))

        report.details["edges"] = all_new_edges
        report.duration_seconds = time.perf_counter() - t0
        return report

    def reprocess_incremental_policy(
        self,
        manifest: ChangeManifest,
        session_id: str,
        new_version: DocumentVersion,
        old_version: Optional[DocumentVersion] = None,
        regulatory_clauses: Optional[List[Dict[str, Any]]] = None,
        dry_run: bool = False,
        user_id: Optional[str] = None,
        graph_id: Optional[str] = None,
        old_graph_id: Optional[str] = None,
        baseline_id: Optional[str] = None,
    ) -> TargetedReprocessingReport:
        """
        Executes targeted reprocessing when a Policy Document is updated.
        Only generates embeddings for added/modified policy clauses.
        Only runs LLM classification for candidate pairs involving added/modified clauses.
        """
        t0 = time.perf_counter()
        report = TargetedReprocessingReport(
            document_id=manifest.document_id,
            session_id=session_id,
        )

        policy_key = hashlib.sha256(new_version.doc_id.encode("utf-8")).hexdigest()[:20]
        policy_session_id = f"version_{user_id}_{policy_key}" if user_id else session_id

        # 1. Separate unchanged vs affected clauses
        new_clauses_map = {c.clause_id: c for c in new_version.clauses}
        affected_clause_ids = set(manifest.added) | set(manifest.modified)
        unchanged_clause_ids = set(manifest.unchanged)

        affected_clauses = [new_clauses_map[cid] for cid in affected_clause_ids if cid in new_clauses_map]
        unchanged_clauses = [new_clauses_map[cid] for cid in unchanged_clause_ids if cid in new_clauses_map]

        report.embeddings_reused = len(unchanged_clauses)
        report.embeddings_generated = len(affected_clauses)

        # 2. Generate embeddings ONLY for affected clauses (via embedder with caching)
        clause_embeddings: Dict[str, List[float]] = {}
        if self.embedder and affected_clauses and not dry_run:
            try:
                for c in affected_clauses:
                    emb = self.embedder.embed_query(c.text)
                    if emb:
                        clause_embeddings[c.clause_id] = emb
            except Exception as e:
                msg = f"Targeted embedding generation error: {e}"
                logger.error(msg)
                report.details.setdefault("embedding_warnings", []).append(msg)

        # 3. Targeted Dependency Re-evaluation (DEPENDS_ON)
        known_ids = {c.clause_id for c in new_version.clauses}
        new_dependencies = []
        for c in affected_clauses:
            referenced = set(_CLAUSE_REF_PATTERN.findall(c.text))
            referenced = {r for r in referenced if r in known_ids and r != c.clause_id}
            for target_id in referenced:
                new_dependencies.append({"src": c.clause_id, "tgt": target_id})

        report.dependency_edges_written = len(new_dependencies)

        # Write dependencies to Neo4j if not dry_run and driver available
        if self.driver and new_dependencies and not dry_run:
            try:
                with self.driver.session() as session:
                    with session.begin_transaction() as tx:
                        cypher_dep = f"""
                        UNWIND $deps AS d
                        MATCH (s:{NODE_POLICY} {{id: d.src, doc_id: $pdoc, user_id: $uid}})
                        MATCH (t:{NODE_POLICY} {{id: d.tgt, doc_id: $pdoc, user_id: $uid}})
                        WHERE ($ver IS NULL OR (s.version_num = $ver AND t.version_num = $ver))
                        MERGE (s)-[:DEPENDS_ON]->(t)
                        """
                        tx.run(cypher_dep, {
                            "deps": new_dependencies,
                            "pdoc": new_version.doc_id,
                            "uid": user_id or "default_user",
                            "ver": new_version.version_num
                        })
                        tx.commit()
            except Exception as e:
                logger.error(f"Failed to write targeted dependency edges: {e}")

        # 4. Fetch Regulatory Triggers if not explicitly supplied
        if regulatory_clauses is None:
            regulatory_clauses = self._fetch_active_regulatory_clauses(session_id, user_id=user_id)

        # Rank the baseline once per changed policy clause and retain its own previous links.
        prior_ids_by_new_id = {
            record.clause_id: record.old_clause_id
            for record in manifest.records
            if record.change_type == ChangeType.MODIFIED and record.old_clause_id
        }
        previous_links = self._fetch_previously_connected_regulatory_ids(
            set(prior_ids_by_new_id.values()), session_id, user_id=user_id,
            doc_id=new_version.doc_id, old_graph_id=old_graph_id, by_policy=True,
        )

        new_edges = []
        if regulatory_clauses and affected_clauses:
            eligible_regs = [
                dict(reg, clause_id=reg.get("clause_id") or reg.get("id"), _baseline_index=index)
                for index, reg in enumerate(regulatory_clauses)
                if (reg.get("clause_id") or reg.get("id"))
                and (reg.get("text") or "").strip()
                and not is_definition_clause(reg.get("text", ""), reg.get("section"))
                and not same_source_document(reg, new_version)
            ]
            ranker = HybridCandidateRanker(eligible_regs)
            index, indexed_regs = None, []
            if clause_embeddings and callable(getattr(type(self.embedder), "cached_clause_index", None)):
                try:
                    index, indexed_regs = self.embedder.cached_clause_index(eligible_regs)
                except Exception as exc:
                    logger.warning("Incremental candidate index unavailable: %s", exc)

            groups = {}
            for clause in affected_clauses:
                previous_policy_id = prior_ids_by_new_id.get(clause.clause_id)
                semantic_hits = []
                if index is not None and clause.clause_id in clause_embeddings:
                    semantic_hits = self.embedder.secure_search(
                        index=index, query_vector=clause_embeddings[clause.clause_id],
                        clauses=indexed_regs, k=min(8, len(indexed_regs)), distance_threshold=1.3,
                    )
                ranked = ranker.rank(clause.text, semantic_hits=semantic_hits, limit=8, query_section=clause.section)
                candidate_indices = {
                    item["_baseline_index"] for item in ranked
                    if item["_retrieval_signals"]["explicit_reference"]
                    or item["_retrieval_signals"]["matched_terms"]
                    or item["_retrieval_signals"]["lexical"] > 0
                    or item["_retrieval_signals"]["distance"] is not None
                }
                for reg in eligible_regs:
                    reg_index = reg["_baseline_index"]
                    old_link = (previous_policy_id, reg.get("doc_id"), reg.get("clause_id") or reg.get("id"))
                    if reg_index in candidate_indices or old_link in previous_links:
                        groups.setdefault(reg_index, (regulatory_clauses[reg_index], []))[1].append(clause)

            model_name = getattr(self.classifier, "model_name", "llama3") if self.classifier else "llama3"
            for reg, classified in self._classify_incremental_batches(
                list(groups.values()), regulatory_clauses, new_version.clauses, model_name, dry_run, report,
            ):
                reg_id = reg.get("clause_id") or reg.get("id") or ""
                for pol_c, rel_type, reasoning, _failed in classified:
                    report.candidate_pairs_evaluated += 1
                    if rel_type == "POTENTIAL_CONFLICT":
                        report.potential_conflicts_held += 1
                        continue
                    if rel_type and rel_type in ALL_COMPLIANCE_RELS:
                        report.compliance_edges_written += 1
                        gid = graph_id or f"graph_{user_id}_{baseline_id}_{new_version.doc_id}_v{new_version.version_num}"
                        new_edges.append({
                            "rid": reg_id,
                            "rdoc": reg.get("doc_id"),
                            "pid": pol_c.clause_id,
                            "rel": rel_type,
                            "reasoning": reasoning,
                            "ts": int(time.time()),
                            "model": model_name,
                            "conflict_verified": rel_type == "CONFLICTS_WITH",
                            "ver": new_version.version_num,
                            "sid": policy_session_id,
                            "gid": gid,
                            "bid": baseline_id or "default_baseline",
                            "uid": user_id or "default_user",
                            "pdoc": new_version.doc_id
                        })

            # 7. Write new compliance edges to Neo4j
            if self.driver and new_edges and not dry_run:
                try:
                    with self.driver.session() as session:
                        with session.begin_transaction() as tx:
                            edges_by_type = {}
                            for edge in new_edges:
                                edges_by_type.setdefault(edge["rel"], []).append(edge)
                            for rel_name, edges in edges_by_type.items():
                                cypher_edge = f"""
                                UNWIND $edges AS edge
                                MATCH (r:{NODE_REGULATORY} {{id: edge.rid, doc_id: edge.rdoc, user_id: edge.uid}})
                                MATCH (p:{NODE_POLICY} {{id: edge.pid, doc_id: edge.pdoc, user_id: edge.uid}})
                                WHERE (edge.ver IS NULL OR p.version_num = edge.ver)
                                MERGE (r)-[e:{rel_name}]->(p)
                                SET e.graph_id = edge.gid,
                                    e.regulatory_baseline_id = edge.bid,
                                    e.policy_doc_id = edge.pdoc,
                                    e.policy_version_num = edge.ver,
                                    e.user_id = edge.uid,
                                    e.classified_at = edge.ts,
                                    e.model = edge.model,
                                    e.reasoning = edge.reasoning,
                                    e.conflict_evidence_verified = edge.conflict_verified,
                                    e.version_num = edge.ver,
                                    e.status = 'active'
                                """
                                tx.run(cypher_edge, {"edges": edges})
                            tx.commit()
                except Exception as e:
                    logger.error(f"Failed to write incremental compliance edges to Neo4j: {e}")
                    report.errors.append(str(e))

        # 8. Re-link unaffected relationships for unchanged clauses to the new graph_id
        if unchanged_clauses:
            unchanged_ids = [c.clause_id for c in unchanged_clauses]
            if self.driver and not dry_run:
                try:
                    target_gid = graph_id or f"graph_{user_id}_{baseline_id}_{new_version.doc_id}_v{new_version.version_num}"
                    with self.driver.session() as session:
                        res = session.run("""
                            MATCH (r:RegulatoryClause)-[old_e]->(p:PolicyClause)
                            WHERE p.id IN $uids AND p.doc_id = $doc_id AND p.user_id = $uid
                              AND old_e.user_id = $uid AND old_e.policy_doc_id = $doc_id
                              AND type(old_e) IN ['CONFLICTS_WITH', 'COMPLIES_WITH', 'SUPPORTS', 'IS_REDUNDANT']
                              AND (type(old_e) <> 'CONFLICTS_WITH' OR old_e.conflict_evidence_verified = true)
                            SET old_e.graph_id = $graph_id,
                                old_e.regulatory_baseline_id = $baseline_id,
                                old_e.policy_version_num = $version_num,
                                old_e.version_num = $version_num
                            RETURN count(old_e) as count
                        """, {
                            "uids": unchanged_ids,
                            "doc_id": new_version.doc_id,
                            "uid": user_id or "default_user",
                            "graph_id": target_gid,
                            "baseline_id": baseline_id or "default_baseline",
                            "version_num": new_version.version_num,
                        })
                        rec = res.single()
                        if rec:
                            report.relationships_reused = rec["count"]
                except Exception as e:
                    logger.warning(f"Could not count reused relationships: {e}")
                    report.relationships_reused = len(unchanged_clauses)
            else:
                report.relationships_reused = len(unchanged_clauses)

        report.details["edges"] = new_edges
        report.duration_seconds = time.perf_counter() - t0
        return report
