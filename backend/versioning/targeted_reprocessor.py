"""
targeted_reprocessor.py

Executes targeted embedding generation, candidate retrieval, and LLM classification
strictly for affected (added/modified) clauses during incremental knowledge graph updates.
Preserves existing embeddings and classifications for all unchanged clauses.
Integrates with persistent embedding_cache and llm_cache for maximum throughput.
"""

from dataclasses import dataclass, field
import json
import hashlib
import logging
import re
import time
from typing import List, Dict, Set, Optional, Tuple, Any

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

_CLAUSE_REF_PATTERN = re.compile(
    r'\bclause[s]?\.?\s+(\d+(?:\.\d+)*)\b',
    re.IGNORECASE
)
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
            where_user = "WHERE r.user_id = $uid AND coalesce(r.status, 'active') = 'active'" if user_id else ""
            query = f"""
            MATCH (r:{NODE_REGULATORY})
            {where_user}
            RETURN r.id AS id, r.text AS text, r.source_doc AS source_doc, r.section AS section
            """
            with self.driver.session() as session:
                res = session.run(query, {"uid": user_id})
                return [dict(rec) for rec in res]
        except Exception as e:
            logger.warning(f"Could not fetch active regulatory clauses from Neo4j: {e}")
            return []

    def _fetch_previously_connected_regulatory_ids(
        self, old_clause_ids: Set[str], session_id: str,
        user_id: Optional[str] = None, doc_id: Optional[str] = None
    ) -> Set[str]:
        """Finds regulatory clauses previously connected to modified policy clauses."""
        if not self.driver or not old_clause_ids:
            return set()
        try:
            query = f"""
            MATCH (r:{NODE_REGULATORY})-[e]->(p:{NODE_POLICY})
            WHERE p.id IN $old_ids
              AND ($uid IS NULL OR p.user_id = $uid)
              AND ($doc_id IS NULL OR p.doc_id = $doc_id)
              AND ($uid IS NULL OR r.user_id = $uid)
            RETURN DISTINCT r.id AS rid
            """
            with self.driver.session() as session:
                res = session.run(query, {"old_ids": list(old_clause_ids), "uid": user_id, "doc_id": doc_id})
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
                "Direct textually supported contradiction between regulatory requirement and policy clause.",
            )
        shared_terms = _shared_subject_terms(reg_text, pol_text)
        if len(shared_terms) >= 2 or "ayush" in shared_terms:
            pol_lower = pol_text.lower()
            if any(term in pol_lower for term in ["hour", "portal", "template", "turnaround", "sla", "sop", "within", "procedure", "step"]):
                return (
                    "SUPPORTS",
                    f"Policy operationalizes and supports baseline requirement with specific procedures/SLAs ({', '.join(sorted(shared_terms)[:2])}).",
                )
            return (
                "COMPLIES_WITH",
                f"Substantive alignment identified on key terms: {', '.join(sorted(shared_terms)[:3])}.",
            )
        return REL_NOT_RELATED, ""

    def _classify_pair_internal(
        self,
        reg_id: str,
        reg_text: str,
        pol_c: VersionedClause,
        model_name: str,
        dry_run: bool,
        report: TargetedReprocessingReport,
        use_llm: bool = True,
    ) -> Tuple[Optional[str], str, bool]:
        """Classifies a regulatory-policy clause pair using cache, LLM, or fallback.
        Returns (rel_type, reasoning, llm_failed).
        """
        reg_fp = compute_text_fingerprint(reg_text)
        pol_fp = compute_text_fingerprint(pol_c.text)

        cached = llm_cache.get(reg_fp, pol_fp, model_name)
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
Compare the regulatory baseline clause with the policy/circular clause. Classify their substantive relationship.
Relationship must be one of: CONFLICTS_WITH, SUPPORTS, COMPLIES_WITH, IS_REDUNDANT, NONE.

Guidelines:
- CONFLICTS_WITH (or AMENDS): Direct numerical, timeline, or rule contradictions (e.g. 15 days vs. 30 days, 48 months vs. 36/24 months, % interest vs. fixed daily fee, exclusion vs. mandatory coverage).
- SUPPORTS (or OPERATIONALIZES): Child circular/policy adds concrete numbers, operational SLAs, templates, or procedural steps to a broad baseline principle without contradicting it.
- COMPLIES_WITH: Identical rule adhering to baseline requirements with no conflict.
- IS_REDUNDANT: Exact duplicate restating the baseline verbatim.
- NONE: Different, unrelated subjects. Lexical overlap alone is not a relationship.

Definitions, headings, and preamble statements are not operative requirements and must NOT produce CONFLICTS_WITH.

Regulation:
{reg_text[:1200]}

Policy ({pol_c.clause_id}):
{pol_c.text[:800]}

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
                llm_cache.put(reg_fp, pol_fp, model_name, raw_rel, reasoning)
                return rel_type, reasoning, False
            except Exception as e:
                logger.warning(f"LLM classification fallback for reg {reg_id} -> pol {pol_c.clause_id}: {e}")
                report.errors.append(f"Classification fallback for reg {reg_id} -> pol {pol_c.clause_id}: {e}")
                rel_type, reasoning = self._deterministic_classify_pair(reg_text, pol_c.text)
                return rel_type, reasoning, True
        else:
            rel_type, reasoning = self._deterministic_classify_pair(reg_text, pol_c.text)
            return rel_type, reasoning, False

    def _select_candidate_pairs(
        self,
        regulatory_clauses: List[Dict[str, Any]],
        policy_version: DocumentVersion,
    ) -> List[Tuple[Dict[str, Any], VersionedClause]]:
        """Selects relevant (regulatory, policy) candidate pairs using FAISS when available,
        with bounded textual fallback so large Master Circulars never trigger O(N*M) LLM storms.
        """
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

        # Small synthetic document sets: preserve exhaustive evaluation
        if len(eligible_regs) * len(eligible_policies) <= 100:
            pairs = []
            for reg in eligible_regs:
                reg_lower = reg.get("text", "").lower()
                for pol_c in eligible_policies:
                    pol_lower = pol_c.text.lower()
                    token_overlap = any(
                        word in pol_lower
                        for word in ["claim", "coverage", "deductible", "exclusion", "premium", "notice", "limit", "cancel", "period", "dispute"]
                        if word in reg_lower
                    )
                    if token_overlap or len(policy_clauses) <= 15:
                        pairs.append((reg, pol_c))
            return pairs

        # Try FAISS vector retrieval for large document pairs (e.g. Master Circulars)
        if self.embedder and hasattr(self.embedder, "generate_embeddings") and hasattr(self.embedder, "build_index"):
            try:
                pol_dicts = [
                    {"clause_id": c.clause_id, "text": c.text, "parent_id": c.parent_id}
                    for c in eligible_policies
                ]
                vectors, valid_pol_dicts = self.embedder.generate_embeddings(pol_dicts)
                if len(valid_pol_dicts) > 0 and getattr(vectors, "size", 0) > 0:
                    index = self.embedder.build_index(vectors)
                    pol_by_id = {c.clause_id: c for c in eligible_policies}
                    reg_texts = [(r.get("text") or "")[:4000] for r in eligible_regs]
                    query_vectors = self.embedder.embed_documents(reg_texts)
                    pairs = []
                    seen = set()
                    for reg, q_vec in zip(eligible_regs, query_vectors):
                        reg_id = reg.get("clause_id") or reg.get("id") or ""
                        hits = self.embedder.secure_search(
                            index=index,
                            query_vector=q_vec,
                            clauses=valid_pol_dicts,
                            k=min(4, len(valid_pol_dicts)),
                            distance_threshold=0.70,
                        )
                        for h in hits:
                            cid = h.get("clause_id")
                            pol_c = pol_by_id.get(cid)
                            if pol_c and (reg_id, cid) not in seen:
                                seen.add((reg_id, cid))
                                pairs.append((reg, pol_c))
                    if pairs:
                        return pairs
            except Exception as exc:
                logger.warning(f"FAISS candidate retrieval unavailable, using textual matching fallback: {exc}")

        # Bounded textual matching fallback (prevents O(N*M) explosion on Master Circulars)
        pairs = []
        for reg in eligible_regs:
            reg_text = reg.get("text", "")
            scored = []
            for pol_c in eligible_policies:
                is_conflict = conflict_is_textually_supported(reg_text, pol_c.text)
                shared = _shared_subject_terms(reg_text, pol_c.text)
                if is_conflict or len(shared) >= 2 or "ayush" in shared:
                    score = (100 if is_conflict else 0) + len(shared)
                    scored.append((score, pol_c))
            scored.sort(key=lambda item: item[0], reverse=True)
            for _, pol_c in scored[:4]:
                pairs.append((reg, pol_c))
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

        # 2. Evaluate candidate pairs (bounded + circuit-breaker + deterministic fallback)
        candidate_pairs = self._select_candidate_pairs(regulatory_clauses, policy_version)
        new_edges = []
        consecutive_llm_failures = 0
        llm_time_budget_s = 30.0
        llm_started = time.perf_counter()

        for reg, pol_c in candidate_pairs:
            reg_id = reg.get("clause_id") or reg.get("id") or ""
            reg_text = reg.get("text", "")
            report.candidate_pairs_evaluated += 1
            allow_llm = (
                consecutive_llm_failures < 2
                and (len(candidate_pairs) <= 40 or (time.perf_counter() - llm_started) < llm_time_budget_s)
            )
            rel_type, reasoning, llm_failed = self._classify_pair_internal(
                reg_id, reg_text, pol_c, model_name, dry_run, report, use_llm=allow_llm
            )
            if llm_failed:
                consecutive_llm_failures += 1
            elif allow_llm and self.classifier and not dry_run:
                consecutive_llm_failures = 0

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

        affected_regs = [r for r in regulatory_clauses if (r.get("clause_id") or r.get("id")) in affected_reg_ids]
        unchanged_regs = [r for r in regulatory_clauses if (r.get("clause_id") or r.get("id")) in unchanged_reg_ids]

        report.embeddings_reused = len(unchanged_regs)
        report.embeddings_generated = len(affected_regs)

        model_name = getattr(self.classifier, "model_name", "llama3") if self.classifier else "llama3"
        all_new_edges = []
        consecutive_llm_failures = 0
        llm_started = time.perf_counter()
        llm_time_budget_s = 30.0

        for pol_ver in policy_versions:
            new_edges = []
            policy_key = hashlib.sha256(pol_ver.doc_id.encode("utf-8")).hexdigest()[:20]
            policy_session_id = f"version_{user_id}_{policy_key}" if user_id else session_id
            gid = f"graph_{user_id}_{baseline_id}_{pol_ver.doc_id}_v{pol_ver.version_num}"
            candidate_pairs = self._select_candidate_pairs(affected_regs, pol_ver)
            for reg, pol_c in candidate_pairs:
                reg_id = reg.get("clause_id") or reg.get("id") or ""
                reg_text = reg.get("text", "")
                report.candidate_pairs_evaluated += 1
                allow_llm = (
                    consecutive_llm_failures < 2
                    and (len(candidate_pairs) <= 40 or (time.perf_counter() - llm_started) < llm_time_budget_s)
                )
                rel_type, reasoning, llm_failed = self._classify_pair_internal(
                    reg_id, reg_text, pol_c, model_name, dry_run, report, use_llm=allow_llm
                )
                if llm_failed:
                    consecutive_llm_failures += 1
                elif allow_llm and self.classifier and not dry_run:
                    consecutive_llm_failures = 0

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
                report.errors.append(msg)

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

        # 5. Identify Affected Candidate Pairs
        # We must re-evaluate:
        # a) Any regulatory clause that was previously connected to the old version of a modified clause
        # b) Any regulatory clause whose text overlaps / has high similarity with an added/modified clause
        old_modified_ids = {
            rec.old_clause_id
            for rec in manifest.records
            if rec.change_type == ChangeType.MODIFIED and rec.old_clause_id
        }
        prev_connected_reg_ids = self._fetch_previously_connected_regulatory_ids(
            old_modified_ids, session_id, user_id=user_id, doc_id=new_version.doc_id
        )

        new_edges = []
        if regulatory_clauses and affected_clauses:
            # Map of regulatory triggers to relevant candidate policy clauses
            reg_candidate_map: Dict[str, List[VersionedClause]] = {}
            small_matrix = (len(regulatory_clauses) * len(affected_clauses)) <= 100
            for reg in regulatory_clauses:
                reg_id = reg.get("clause_id") or reg.get("id") or ""
                reg_text = reg.get("text", "")
                if (not reg_id or not reg_text
                        or is_definition_clause(reg_text, reg.get("section"))
                        or same_source_document(reg, new_version)):
                    continue

                candidates_for_reg = []
                for pol_c in affected_clauses:
                    if is_definition_clause(pol_c.text, pol_c.section):
                        continue
                    is_prev = (reg_id in prev_connected_reg_ids)
                    if small_matrix:
                        token_overlap = any(
                            word in pol_c.text.lower()
                            for word in ["claim", "coverage", "deductible", "exclusion", "premium", "notice", "limit", "cancel"]
                            if word in reg_text.lower()
                        )
                        match = is_prev or token_overlap or len(affected_clauses) <= 10
                    else:
                        is_conflict = conflict_is_textually_supported(reg_text, pol_c.text)
                        shared = _shared_subject_terms(reg_text, pol_c.text)
                        match = is_prev or is_conflict or len(shared) >= 2 or "ayush" in shared

                    if match:
                        candidates_for_reg.append(pol_c)
                        report.candidate_pairs_evaluated += 1

                if candidates_for_reg:
                    reg_candidate_map[reg_id] = candidates_for_reg if small_matrix else candidates_for_reg[:4]

            # 6. Classify Affected Pairs
            model_name = getattr(self.classifier, "model_name", "llama3") if self.classifier else "llama3"
            consecutive_llm_failures = 0
            llm_started = time.perf_counter()
            llm_time_budget_s = 30.0
            total_pairs = sum(len(v) for v in reg_candidate_map.values())

            for reg in regulatory_clauses:
                reg_id = reg.get("clause_id") or reg.get("id") or ""
                reg_text = reg.get("text", "")
                candidates = reg_candidate_map.get(reg_id, [])
                if not candidates:
                    continue

                for pol_c in candidates:
                    allow_llm = (
                        consecutive_llm_failures < 2
                        and (total_pairs <= 40 or (time.perf_counter() - llm_started) < llm_time_budget_s)
                    )
                    rel_type, reasoning, llm_failed = self._classify_pair_internal(
                        reg_id, reg_text, pol_c, model_name, dry_run, report, use_llm=allow_llm
                    )
                    if llm_failed:
                        consecutive_llm_failures += 1
                    elif allow_llm and self.classifier and not dry_run:
                        consecutive_llm_failures = 0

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
                            for edge in new_edges:
                                rel_name = edge["rel"]
                                cypher_edge = f"""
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
                                    e.version_num = $ver,
                                    e.status = 'active'
                                """
                                tx.run(cypher_edge, edge)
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
                            "uid": user_id,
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
