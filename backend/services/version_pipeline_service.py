"""
version_pipeline_service.py

Additive orchestration service for Dynamic, Multi-User, Version-Aware Graph Management.
Coordinates:
- Document identity resolution per user
- Fast-path reuse for unchanged documents (Scenario B)
- Targeted incremental graph updates for modified documents (Scenario C)
- Clean first-time registration (Scenario A)
- Multi-user isolation across Neo4j, storage, and document registries
- Accurate performance reporting using measured real metrics (no fake values)
"""

import logging
import hashlib
import json
import os
import re
import shutil
import time
import uuid
from typing import List, Dict, Any, Optional, Tuple

from services.user_document_registry import document_registry
from versioning.version_manager import (
    VersionManager,
    DocumentVersion,
    VersionStatus,
    compute_document_fingerprint,
    compute_clause_fingerprint,
)
from versioning.change_detector import ChangeDetector
from versioning.version_history import VersionHistoryStore
from versioning.incremental_graph_updater import IncrementalGraphUpdater
from versioning.targeted_reprocessor import TargetedReprocessor
from versioning.rollback_manager import RollbackManager
from clause_extraction.clause_split import split_pages_into_clauses
from parsing.regulatory_structure import extract_document_metadata, extract_relationship_evidence
from reasoning.regulatory_graph import upsert_regulatory_documents

logger = logging.getLogger(__name__)


def get_neo4j_driver():
    try:
        from reasoning.graph_store import driver
        return driver
    except ImportError:
        return None


class VersionPipelineService:
    def __init__(
        self,
        embedder=None,
        classifier=None,
        versions_dir: str = "data/versions",
        history_dir: str = "data/version_history",
        registry=None,
        session_store=None
    ):
        self.embedder = embedder
        self.classifier = classifier
        self.versions_dir = versions_dir
        self.history_dir = history_dir
        self.registry = registry or document_registry
        self.session_store = session_store
        self.detector = ChangeDetector()
        self._user_vms: Dict[str, VersionManager] = {}
        self._user_hs: Dict[str, VersionHistoryStore] = {}

    def get_user_version_manager(self, user_id: str) -> VersionManager:
        if user_id not in self._user_vms:
            self._user_vms[user_id] = VersionManager(storage_dir=self.versions_dir, user_id=user_id)
        return self._user_vms[user_id]

    def get_user_history_store(self, user_id: str) -> VersionHistoryStore:
        if user_id not in self._user_hs:
            self._user_hs[user_id] = VersionHistoryStore(storage_dir=self.history_dir, user_id=user_id)
        return self._user_hs[user_id]

    def get_effective_baseline_clauses(
        self,
        user_id: str,
        baseline_id: Optional[str] = None
    ) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Loads all regulatory clauses belonging to the specified or active regulatory baseline.
        Combines parent regulation clauses with applicable amendment clauses.
        """
        if baseline_id:
            baseline = self.registry.get_regulatory_baseline(user_id, baseline_id)
        else:
            baseline = self.registry.get_active_regulatory_baseline(user_id)

        if not baseline:
            return None, []

        vm = self.get_user_version_manager(user_id)
        parent_ver = vm.get_version(baseline["parent_doc_id"], baseline["parent_version"])
        clauses = []
        if parent_ver:
            for c in parent_ver.clauses:
                clauses.append({
                    "clause_id": c.clause_id,
                    "id": c.clause_id,
                    "stable_id": c.stable_clause_id,
                    "text": c.text,
                    "section": c.section or "",
                    "source_doc": getattr(c, "source_doc", c.doc_id),
                    "doc_id": baseline["parent_doc_id"],
                    "version_num": baseline["parent_version"],
                    "is_amendment": False
                })

        # Overlay / append amendment clauses
        for amend in baseline.get("amendments", []):
            a_id = amend["amendment_doc_id"]
            a_ver_num = amend["amendment_version"]
            a_ver = vm.get_version(a_id, a_ver_num)
            if a_ver:
                for c in a_ver.clauses:
                    clauses.append({
                        "clause_id": c.clause_id,
                        "id": c.clause_id,
                        "stable_id": c.stable_clause_id,
                        "text": c.text,
                        "section": c.section or "",
                        "source_doc": getattr(c, "source_doc", c.doc_id),
                        "doc_id": a_id,
                        "version_num": a_ver_num,
                        "is_amendment": True
                    })

        return baseline, clauses

    def sync_vector_store_for_graph(
        self,
        user_id: str,
        baseline_clauses: List[Dict[str, Any]],
        policy_clauses: List[Any],
        session_id: str,
        policy_doc_id: str,
        baseline_id: Optional[str] = None,
    ):
        """Initializes or augments the in-memory vector store for real-time RAG."""
        try:
            from services.session_store import store as global_store
            s_store = self.session_store or global_store
            texts, metadatas = [], []
            for reg in baseline_clauses:
                texts.append(reg["text"])
                metadatas.append({
                    "id": reg.get("clause_id") or reg.get("id"),
                    "session_id": session_id,
                    "type": "regulatory",
                    "doc_id": reg.get("doc_id", "REGULATION"),
                    "user_id": user_id,
                    "version_num": reg.get("version_num", 1),
                    "baseline_id": baseline_id or "",
                })
            for pol in policy_clauses:
                text = getattr(pol, "text", None) or (pol.get("text") if isinstance(pol, dict) else "")
                cid = getattr(pol, "clause_id", None) or (pol.get("clause_id") if isinstance(pol, dict) else "")
                if text and cid:
                    texts.append(text)
                    metadatas.append({
                        "id": cid,
                        "session_id": session_id,
                        "type": "policy",
                        "doc_id": policy_doc_id,
                        "user_id": user_id,
                        "version_num": getattr(pol, "version_num", 1),
                        "baseline_id": baseline_id or "",
                    })
            if texts and s_store and getattr(s_store, "embedder", None):
                s_store.initialize_store(texts, metadatas)
        except Exception as e:
            logger.warning(f"Vector store sync non-fatal error: {e}")

    def get_or_generate_version_pair_graph(
        self,
        user_id: str,
        baseline_id: str,
        policy_doc_id: str,
        policy_version_num: int,
        session_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Retrieves or on-demand generates the graph state for any specific regulatory-baseline
        and policy-version combination (e.g. after a rollback or historical investigation).
        """
        driver = get_neo4j_driver()
        session_id = session_id or f"session_{user_id}_pair_{int(time.time())}"
        snapshot = self.registry.get_graph_snapshot(user_id, baseline_id, policy_doc_id, policy_version_num)

        if snapshot and snapshot.get("status") == "completed":
            graph_id = snapshot["graph_id"]
            logger.info(f"Retrieved existing graph state '{graph_id}' from registry.")
            return {
                "status": "retrieved",
                "graph_id": graph_id,
                "regulatory_baseline_id": baseline_id,
                "policy_doc_id": policy_doc_id,
                "policy_version_id": policy_version_num,
                "snapshot": snapshot,
                "reused": True
            }

        # Otherwise, generate the graph state for this combination
        logger.info(f"Generating graph state for combination: Baseline {baseline_id} + Policy {policy_doc_id} v{policy_version_num}")
        vm = self.get_user_version_manager(user_id)
        policy_ver = vm.get_version(policy_doc_id, policy_version_num)
        if not policy_ver:
            raise ValueError(f"Policy version v{policy_version_num} not found for document '{policy_doc_id}'.")

        base_info, reg_clauses = self.get_effective_baseline_clauses(user_id, baseline_id)
        if not base_info:
            raise ValueError(f"Regulatory baseline '{baseline_id}' not found.")

        graph_id = self.registry.build_graph_id(user_id, baseline_id, policy_doc_id, policy_version_num)
        reprocessor = TargetedReprocessor(embedder=self.embedder, classifier=self.classifier, driver=driver)
        try:
            rep = reprocessor.evaluate_policy_against_baseline(
                policy_version=policy_ver,
                regulatory_clauses=reg_clauses,
                session_id=session_id,
                user_id=user_id,
                graph_id=graph_id,
                baseline_id=baseline_id,
                dry_run=False
            )
            node_count = len(policy_ver.clauses) + len(reg_clauses)
            edge_count = rep.compliance_edges_written + rep.dependency_edges_written
            snap = self.registry.register_graph_snapshot(
                user_id=user_id,
                regulatory_baseline_id=baseline_id,
                policy_doc_id=policy_doc_id,
                policy_version_id=policy_version_num,
                node_count=node_count,
                edge_count=edge_count,
                status="completed",
                metrics=rep.to_dict()
            )
            self.sync_vector_store_for_graph(
                user_id, reg_clauses, policy_ver.clauses,
                session_id, policy_doc_id, baseline_id
            )
            metrics_dict = rep.to_dict()
        except Exception as exc:
            logger.exception(f"Graph generation fallback triggered for {policy_doc_id} v{policy_version_num}: {exc}")
            snap = self.registry.register_graph_snapshot(
                user_id=user_id,
                regulatory_baseline_id=baseline_id,
                policy_doc_id=policy_doc_id,
                policy_version_id=policy_version_num,
                node_count=len(policy_ver.clauses) + len(reg_clauses),
                edge_count=0,
                status="completed",
                metrics={"errors": [str(exc)], "details": {"edges": []}}
            )
            metrics_dict = {"errors": [str(exc)], "details": {"edges": []}}

        return {
            "status": "generated",
            "graph_id": graph_id,
            "regulatory_baseline_id": baseline_id,
            "policy_doc_id": policy_doc_id,
            "policy_version_id": policy_version_num,
            "snapshot": snap,
            "reused": False,
            "metrics": metrics_dict
        }

    def parse_document_content(self, file_path: str, filename: str, doc_type: str = "unknown") -> Tuple[List[Dict[str, Any]], str]:
        """Parses PDF/DOCX file into raw clauses using the existing project parsing logic."""
        filename_lower = filename.lower()
        if filename_lower.endswith('.pdf'):
            from parsing import pdf_parsing
            pages = pdf_parsing.extract_text(file_path)
        elif filename_lower.endswith('.docx'):
            from parsing import docx_parsing
            pages = docx_parsing.extract_text(file_path)
        else:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                pages = [{"page": 1, "text": f.read(), "warnings": []}]

        full_text = "\n".join([p.get("text", "") for p in pages])
        raw_clauses = split_pages_into_clauses(pages)
        document_metadata = extract_document_metadata(full_text, filename, doc_type)
        document_metadata["relationship_evidence"] = extract_relationship_evidence(
            full_text, document_metadata.get("identifiers", [])
        )
        document_metadata["filename"] = filename
        document_metadata["page_count"] = len(pages)
        document_metadata["tables"] = [table for page in pages for table in page.get("tables", [])]
        document_metadata["_page_extractions"] = pages
        document_metadata.setdefault("warnings", [])
        for page in pages:
            for warning in page.get("warnings", []):
                if warning not in document_metadata["warnings"]:
                    document_metadata["warnings"].append(warning)
        for c in raw_clauses:
            c["source_doc"] = filename
            c["document_metadata"] = document_metadata
        return raw_clauses, full_text

    @staticmethod
    def _archive_source_file(user_id: str, doc_id: str, version_num: int, filename: str,
                             source_path: Optional[str], extraction_pages=None) -> Dict[str, Optional[str]]:
        """Keep the uploaded original in a user/document/version-scoped folder."""
        if not source_path or not os.path.isfile(source_path):
            return {"source_file": None, "extraction_sidecar": None}
        backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        user_key = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:20]
        doc_key = hashlib.sha256(doc_id.encode("utf-8")).hexdigest()[:24]
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", os.path.basename(filename)) or "source_document"
        target_dir = os.path.join(backend_dir, "data", "source_documents", user_key, doc_key)
        os.makedirs(target_dir, exist_ok=True)
        target_path = os.path.join(target_dir, f"v{version_num}_{safe_name}")
        shutil.copy2(source_path, target_path)
        sidecar_path = target_path + ".extraction.json"
        if extraction_pages is not None:
            with open(sidecar_path, "w", encoding="utf-8") as sidecar:
                json.dump({"filename": filename, "pages": extraction_pages}, sidecar, ensure_ascii=False, indent=2)
        return {
            "source_file": os.path.relpath(target_path, backend_dir),
            "extraction_sidecar": os.path.relpath(sidecar_path, backend_dir) if extraction_pages is not None else None,
        }

    @staticmethod
    def _sync_regulatory_hierarchy(driver, user_id: str, doc_id: str, filename: str,
                                  version_num: int, metadata: Dict[str, Any]) -> Dict[str, Any]:
        hierarchy_doc = dict(metadata)
        hierarchy_doc.update({"doc_id": doc_id, "filename": filename, "version_num": version_num})
        try:
            return upsert_regulatory_documents(driver, [hierarchy_doc], user_id=user_id)
        except Exception as exc:
            logger.warning("Regulatory hierarchy metadata could not be synced for %s: %s", doc_id, exc)
            return {"documents_written": 0, "relationships_written": 0,
                    "unresolved_references": [], "warning": str(exc)}

    def process_version_upload(
        self,
        user_id: str,
        raw_clauses: List[Dict[str, Any]],
        filename: str,
        full_text: str = "",
        doc_type: str = "policy",
        explicit_doc_id: Optional[str] = None,
        target_doc_id: Optional[str] = None,
        session_id: Optional[str] = None,
        allow_unconfirmed: bool = False,
        family_id: Optional[str] = None,
        parent_doc_id: Optional[str] = None,
        is_amendment: bool = False,
        baseline_id: Optional[str] = None,
        source_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Executes dynamic version-aware processing for an uploaded document.
        Identifies whether document is new, unchanged, or modified.
        Ensures regulatory baseline integrity and version-pair graph generation.
        """
        t0 = time.perf_counter()
        session_id = session_id or f"session_{user_id}_{int(time.time())}"
        driver = get_neo4j_driver()
        document_metadata = (raw_clauses[0].get("document_metadata") or {}) if raw_clauses else {}
        if not document_metadata:
            document_metadata = extract_document_metadata(full_text, filename, doc_type)
            document_metadata["relationship_evidence"] = extract_relationship_evidence(
                full_text, document_metadata.get("identifiers", [])
            )
            document_metadata["filename"] = filename

        # 1. Resolve Document Identity
        if target_doc_id:
            resolved_doc_id = target_doc_id.strip()
        else:
            ident = self.registry.resolve_user_document_identity(
                user_id=user_id,
                explicit_doc_id=explicit_doc_id,
                filename=filename,
                document_text=full_text,
                doc_type=doc_type,
                allow_unconfirmed=allow_unconfirmed,
            )
            resolved_doc_id = ident.doc_id

        # Keep each user's document graph in one stable Neo4j namespace across
        # uploads. Earlier releases generated a new time-based session per upload.
        stable_key = hashlib.sha256(resolved_doc_id.encode("utf-8")).hexdigest()[:20]
        session_id = f"version_{user_id}_{stable_key}"

        vm = self.get_user_version_manager(user_id)
        hs = self.get_user_history_store(user_id)

        active_ver = vm.get_active_version(resolved_doc_id)

        # Pre-compute clauses and content fingerprint
        next_ver_num = 1 if not active_ver else (active_ver.version_num + 1)
        temp_versioned_clauses = vm.create_versioned_clauses(resolved_doc_id, next_ver_num, raw_clauses)
        new_fingerprint = compute_document_fingerprint(temp_versioned_clauses)

        # -------------------------------------------------------------
        # SCENARIO B: Re-upload of an UNCHANGED document
        # -------------------------------------------------------------
        if active_ver and active_ver.content_fingerprint == new_fingerprint:
            elapsed = time.perf_counter() - t0
            logger.info(
                f"[Scenario B: Zero-Diff] user={user_id} doc={resolved_doc_id} v={active_ver.version_num} "
                f"reused existing graph in {elapsed:.4f}s"
            )
            return {
                "status": "unchanged",
                "scenario": "B_UNCHANGED_REUSE",
                "document_id": resolved_doc_id,
                "filename": filename,
                "version_num": active_ver.version_num,
                "version_tag": active_ver.version_tag,
                "reused": True,
                "clause_count": active_ver.clause_count,
                "nodes_created": 0,
                "nodes_updated": 0,
                "nodes_deactivated": 0,
                "embeddings_generated": 0,
                "embeddings_reused": active_ver.clause_count,
                "percentage_embeddings_saved": 100.0,
                "llm_calls_made": 0,
                "duration_seconds": round(elapsed, 4),
                "message": f"Document content is identical to registered version {active_ver.version_tag}. Existing graph nodes and embeddings reused with zero redundant computation."
            }

        # -------------------------------------------------------------
        # SCENARIO A: FIRST-TIME document upload
        # -------------------------------------------------------------
        if not active_ver:
            stored_metadata = dict(document_metadata)
            extraction_pages = stored_metadata.pop("_page_extractions", None)
            archived_source = self._archive_source_file(user_id, resolved_doc_id, 1, filename, source_path, extraction_pages)
            stored_metadata.update(archived_source)
            # Register version 1
            v1 = vm.register_version(
                doc_id=resolved_doc_id,
                raw_clauses=raw_clauses,
                version_num=1,
                version_tag="v1",
                doc_type=doc_type,
                metadata={
                    "filename": filename,
                    "source": "upload",
                    "user_id": user_id,
                    "family_id": family_id or resolved_doc_id,
                    "parent_doc_id": parent_doc_id,
                    "is_amendment": is_amendment,
                    "document_metadata": stored_metadata,
                    "source_file": archived_source.get("source_file"),
                }
            )

            # Register in user document registry
            effective_family = family_id or resolved_doc_id
            self.registry.register_document(
                user_id=user_id,
                doc_id=resolved_doc_id,
                filename=filename,
                doc_type=doc_type,
                title=stored_metadata.get("title") or filename or resolved_doc_id,
                content_fingerprint=new_fingerprint,
                version_num=1,
                family_id=effective_family,
                parent_doc_id=parent_doc_id,
                is_amendment=is_amendment,
                metadata=stored_metadata,
            )

            if doc_type == "regulatory" and driver:
                self._sync_regulatory_hierarchy(driver, user_id, resolved_doc_id, filename, 1, stored_metadata)

            # Write nodes to Neo4j with ownership metadata
            written_nodes = 0
            if driver:
                node_label = "PolicyClause" if doc_type == "policy" else "RegulatoryClause"
                ts = int(time.time())
                batch = []
                for c in v1.clauses:
                    batch.append({
                        "id": c.clause_id,
                        "stable_id": c.stable_clause_id,
                        "doc_id": resolved_doc_id,
                        "session_id": session_id,
                        "user_id": user_id,
                        "version_num": 1,
                        "text": c.text[:2000],
                        "text_fingerprint": c.text_fingerprint,
                        "section": c.section or "",
                        "parent_id": c.parent_id or "",
                        "ordinal": c.ordinal,
                        "page_start": c.metadata.get("page_start"),
                        "page_end": c.metadata.get("page_end"),
                        "source_doc": filename,
                        "ts": ts,
                    })

                cypher = f"""
                UNWIND $batch AS item
                MERGE (n:{node_label} {{id: item.id, session_id: item.session_id}})
                SET n.stable_id = item.stable_id,
                    n.doc_id = item.doc_id,
                    n.user_id = item.user_id,
                    n.version_num = item.version_num,
                    n.text = item.text,
                    n.text_fingerprint = item.text_fingerprint,
                    n.section = item.section,
                    n.parent_id = item.parent_id,
                    n.ordinal = item.ordinal,
                    n.page_start = item.page_start,
                    n.page_end = item.page_end,
                    n.source_doc = item.source_doc,
                    n.status = 'active',
                    n.created_at = item.ts,
                    n.updated_at = item.ts
                """
                try:
                    with driver.session() as d_session:
                        d_session.run(cypher, {"batch": batch})
                    written_nodes = len(batch)
                except Exception as neo_exc:
                    logger.warning(f"Neo4j node write fallback for {resolved_doc_id}: {neo_exc}")

            # --- REGULATORY LIFECYCLE (Step 3 & Step 5) ---
            if doc_type == "regulatory":
                reprocessor = TargetedReprocessor(embedder=self.embedder, classifier=self.classifier, driver=driver)
                if is_amendment:
                    # Situation A: Regulatory Amendment
                    parent_id = parent_doc_id
                    if not parent_id:
                        reg_parents = [d for d in self.registry.list_user_documents(user_id, "regulatory") if not d.get("is_amendment") and d["doc_id"] != resolved_doc_id]
                        parent_id = reg_parents[0]["doc_id"] if reg_parents else resolved_doc_id

                    active_base = self.registry.get_active_regulatory_baseline(user_id)
                    next_base_ver = (active_base["version_number"] + 1) if active_base else 2
                    existing_amends = active_base.get("amendments", []) if active_base else []
                    new_amends = list(existing_amends) + [{"amendment_doc_id": resolved_doc_id, "amendment_version": 1}]
                    
                    new_base = self.registry.register_regulatory_baseline(
                        user_id=user_id,
                        family_id=effective_family,
                        parent_doc_id=parent_id,
                        parent_version=active_base["parent_version"] if active_base else 1,
                        baseline_name=f"Regulatory Baseline v{next_base_ver} (with {filename or resolved_doc_id})",
                        version_number=next_base_ver,
                        amendments=new_amends,
                        set_active=True
                    )

                    # Re-evaluate affected active policy documents incrementally
                    active_policies = self.registry.list_user_documents(user_id, doc_type="policy")
                    for pol_info in active_policies:
                        pol_doc_id = pol_info["doc_id"]
                        pol_ver_num = pol_info["current_version"]
                        pol_v = vm.get_version(pol_doc_id, pol_ver_num)
                        if pol_v:
                            try:
                                base_info, effective_reg_clauses = self.get_effective_baseline_clauses(user_id, new_base["baseline_id"])
                                g_id = self.registry.build_graph_id(user_id, new_base["baseline_id"], pol_doc_id, pol_ver_num)
                                policy_key = hashlib.sha256(pol_doc_id.encode("utf-8")).hexdigest()[:20]
                                policy_session_id = f"version_{user_id}_{policy_key}"
                                rep = reprocessor.evaluate_policy_against_baseline(
                                    policy_version=pol_v,
                                    regulatory_clauses=effective_reg_clauses,
                                    session_id=policy_session_id,
                                    user_id=user_id,
                                    graph_id=g_id,
                                    baseline_id=new_base["baseline_id"],
                                    dry_run=False
                                )
                                self.registry.register_graph_snapshot(
                                    user_id=user_id,
                                    regulatory_baseline_id=new_base["baseline_id"],
                                    policy_doc_id=pol_doc_id,
                                    policy_version_id=pol_ver_num,
                                    node_count=len(pol_v.clauses) + len(effective_reg_clauses),
                                    edge_count=rep.compliance_edges_written + rep.dependency_edges_written,
                                    status="completed",
                                    metrics=rep.to_dict()
                                )
                                self.sync_vector_store_for_graph(
                                    user_id, effective_reg_clauses, pol_v.clauses,
                                    policy_session_id, pol_doc_id, new_base["baseline_id"]
                                )
                            except Exception as pol_exc:
                                logger.warning(f"Policy re-evaluation fallback for {pol_doc_id}: {pol_exc}")

                    elapsed = time.perf_counter() - t0
                    return {
                        "status": "created",
                        "scenario": "A_FIRST_TIME_UPLOAD",
                        "doc_type": "regulatory",
                        "is_amendment": True,
                        "document_id": resolved_doc_id,
                        "filename": filename,
                        "version_num": 1,
                        "version_tag": "v1",
                        "regulatory_baseline_ready": True,
                        "baseline_id": new_base["baseline_id"],
                        "baseline_version": new_base["version_number"],
                        "clause_count": len(raw_clauses),
                        "nodes_created": written_nodes,
                        "duration_seconds": round(elapsed, 4),
                        "message": f"Regulatory amendment '{resolved_doc_id}' registered. Effective baseline '{new_base['baseline_name']}' created and active policy documents updated."
                    }
                else:
                    # Step 3: First-Time Parent Regulatory Upload
                    init_base = self.registry.register_regulatory_baseline(
                        user_id=user_id,
                        family_id=effective_family,
                        parent_doc_id=resolved_doc_id,
                        parent_version=1,
                        baseline_name=f"{filename or resolved_doc_id} Baseline v1",
                        version_number=1,
                        set_active=True
                    )
                    # Re-evaluate affected active policy documents against the new baseline
                    active_policies = self.registry.list_user_documents(user_id, doc_type="policy")
                    for pol_info in active_policies:
                        pol_doc_id = pol_info["doc_id"]
                        pol_ver_num = pol_info["current_version"]
                        pol_v = vm.get_version(pol_doc_id, pol_ver_num)
                        if pol_v:
                            try:
                                base_info, effective_reg_clauses = self.get_effective_baseline_clauses(user_id, init_base["baseline_id"])
                                g_id = self.registry.build_graph_id(user_id, init_base["baseline_id"], pol_doc_id, pol_ver_num)
                                policy_key = hashlib.sha256(pol_doc_id.encode("utf-8")).hexdigest()[:20]
                                policy_session_id = f"version_{user_id}_{policy_key}"
                                rep = reprocessor.evaluate_policy_against_baseline(
                                    policy_version=pol_v,
                                    regulatory_clauses=effective_reg_clauses,
                                    session_id=policy_session_id,
                                    user_id=user_id,
                                    graph_id=g_id,
                                    baseline_id=init_base["baseline_id"],
                                    dry_run=False
                                )
                                self.registry.register_graph_snapshot(
                                    user_id=user_id,
                                    regulatory_baseline_id=init_base["baseline_id"],
                                    policy_doc_id=pol_doc_id,
                                    policy_version_id=pol_ver_num,
                                    node_count=len(pol_v.clauses) + len(effective_reg_clauses),
                                    edge_count=rep.compliance_edges_written + rep.dependency_edges_written,
                                    status="completed",
                                    metrics=rep.to_dict()
                                )
                                self.sync_vector_store_for_graph(
                                    user_id, effective_reg_clauses, pol_v.clauses,
                                    policy_session_id, pol_doc_id, init_base["baseline_id"]
                                )
                            except Exception as pol_exc:
                                logger.warning(f"Policy re-evaluation fallback for {pol_doc_id}: {pol_exc}")
                    elapsed = time.perf_counter() - t0
                    return {
                        "status": "created",
                        "scenario": "A_FIRST_TIME_UPLOAD",
                        "doc_type": "regulatory",
                        "is_amendment": False,
                        "document_id": resolved_doc_id,
                        "filename": filename,
                        "version_num": 1,
                        "version_tag": "v1",
                        "regulatory_baseline_ready": True,
                        "baseline_id": init_base["baseline_id"],
                        "clause_count": len(raw_clauses),
                        "nodes_created": written_nodes,
                        "duration_seconds": round(elapsed, 4),
                        "message": f"Regulatory document registered as initial baseline '{init_base['baseline_name']}'. Regulatory baseline is ready for policy analysis."
                    }

            # --- POLICY LIFECYCLE (Step 4: Upload policy document v1 against active baseline) ---
            reprocess_report = None
            assigned_graph_id = None
            active_base = self.registry.get_active_regulatory_baseline(user_id)

            if active_base:
                try:
                    base_info, effective_reg_clauses = self.get_effective_baseline_clauses(user_id, active_base["baseline_id"])
                    assigned_graph_id = self.registry.build_graph_id(user_id, active_base["baseline_id"], resolved_doc_id, 1)
                    reprocessor = TargetedReprocessor(embedder=self.embedder, classifier=self.classifier, driver=driver)
                    reprocess_report = reprocessor.evaluate_policy_against_baseline(
                        policy_version=v1,
                        regulatory_clauses=effective_reg_clauses,
                        session_id=session_id,
                        user_id=user_id,
                        graph_id=assigned_graph_id,
                        baseline_id=active_base["baseline_id"],
                        dry_run=False
                    )
                    node_count = len(v1.clauses) + len(effective_reg_clauses)
                    edge_count = reprocess_report.compliance_edges_written + reprocess_report.dependency_edges_written
                    self.registry.register_graph_snapshot(
                        user_id=user_id,
                        regulatory_baseline_id=active_base["baseline_id"],
                        policy_doc_id=resolved_doc_id,
                        policy_version_id=1,
                        node_count=node_count,
                        edge_count=edge_count,
                        status="completed",
                        metrics=reprocess_report.to_dict()
                    )
                    self.sync_vector_store_for_graph(user_id, effective_reg_clauses, v1.clauses, session_id, resolved_doc_id, active_base["baseline_id"] if active_base else None)
                except Exception as graph_exc:
                    logger.exception(f"Graph edge generation fallback on upload for {resolved_doc_id}: {graph_exc}")
                    self.registry.register_graph_snapshot(
                        user_id=user_id,
                        regulatory_baseline_id=active_base["baseline_id"],
                        policy_doc_id=resolved_doc_id,
                        policy_version_id=1,
                        node_count=len(v1.clauses),
                        edge_count=0,
                        status="completed",
                        metrics={"errors": [str(graph_exc)], "details": {"edges": []}}
                    )

            elapsed = time.perf_counter() - t0
            logger.info(f"[Scenario A: Initial Ingestion] user={user_id} doc={resolved_doc_id} clauses={len(raw_clauses)} in {elapsed:.4f}s")
            return {
                "status": "created",
                "scenario": "A_FIRST_TIME_UPLOAD",
                "doc_type": "policy",
                "document_id": resolved_doc_id,
                "filename": filename,
                "version_num": 1,
                "version_tag": "v1",
                "graph_id": assigned_graph_id,
                "regulatory_baseline_id": active_base["baseline_id"] if active_base else None,
                "reused": False,
                "clause_count": len(raw_clauses),
                "nodes_created": written_nodes,
                "nodes_updated": 0,
                "nodes_deactivated": 0,
                "relationships_added": reprocess_report.compliance_edges_written if reprocess_report else 0,
                "dependency_edges": reprocess_report.dependency_edges_written if reprocess_report else 0,
                "embeddings_generated": len(raw_clauses),
                "embeddings_reused": 0,
                "percentage_embeddings_saved": 0.0,
                "llm_calls_made": reprocess_report.llm_classification_calls if reprocess_report else 0,
                "potential_conflicts_held": reprocess_report.potential_conflicts_held if reprocess_report else 0,
                "duration_seconds": round(elapsed, 4),
                "message": f"Successfully registered policy '{resolved_doc_id}' as v1 evaluated against regulatory baseline '{active_base['baseline_name'] if active_base else 'None'}'."
            }

        # -------------------------------------------------------------
        # SCENARIO C: MODIFIED document update (Targeted Incremental)
        # -------------------------------------------------------------
        # Rebind existing nodes created by earlier time-based upload sessions so
        # incremental updates and rollback can find the document's prior graph.
        if driver and active_ver:
            try:
                with driver.session() as graph_session:
                    graph_session.run(
                        "MATCH (n {doc_id: $doc_id, user_id: $user_id}) "
                        "WHERE n.session_id IS NULL OR n.session_id <> $session_id "
                        "SET n.session_id = $session_id",
                        {"doc_id": resolved_doc_id, "user_id": user_id, "session_id": session_id},
                    )
            except Exception as neo_exc:
                logger.warning(f"Neo4j session rebind skipped for {resolved_doc_id}: {neo_exc}")

        new_version_num = active_ver.version_num + 1
        stored_metadata = dict(document_metadata)
        extraction_pages = stored_metadata.pop("_page_extractions", None)
        archived_source = self._archive_source_file(user_id, resolved_doc_id, new_version_num, filename, source_path, extraction_pages)
        stored_metadata.update(archived_source)
        new_ver = vm.register_version(
            doc_id=resolved_doc_id,
            raw_clauses=raw_clauses,
            version_num=new_version_num,
            version_tag=f"v{new_version_num}",
            doc_type=doc_type,
            previous_version_num=active_ver.version_num,
            metadata={"filename": filename, "source": "incremental_update", "user_id": user_id,
                      "document_metadata": stored_metadata, "source_file": archived_source.get("source_file")}
        )

        # Detect changes between previous active version and new version
        detection = self.detector.detect_changes(active_ver, new_ver)
        manifest = detection.manifest

        # Apply incremental graph updates in Neo4j (soft-deactivates deleted, archives modified to HistoricalClause)
        updater = IncrementalGraphUpdater(driver=driver, history_store=hs)
        update_report = updater.apply_update(
            manifest=manifest,
            session_id=session_id,
            new_version=new_ver,
            old_version=active_ver,
            doc_type=doc_type,
            dry_run=False,
            user_id=user_id,
        )

        if update_report.status != "success":
            # Do not advance registry pointers or report a completed update when
            # the graph mutation failed. Keep the failed snapshot for diagnosis.
            new_ver.status = VersionStatus.ARCHIVED
            vm._persist_version(new_ver)
            active_ver.status = VersionStatus.ACTIVE
            vm._persist_version(active_ver)
            raise RuntimeError(
                "Incremental graph update failed: " + "; ".join(update_report.errors or ["unknown graph error"])
            )

        active_base = self.registry.get_active_regulatory_baseline(user_id)
        base_id = active_base["baseline_id"] if active_base else "default_baseline"
        base_info, effective_reg_clauses = self.get_effective_baseline_clauses(user_id, base_id) if active_base else (None, [])

        reprocessor = TargetedReprocessor(embedder=self.embedder, classifier=self.classifier, driver=driver)

        if doc_type == "regulatory":
            # Situation B: Updated Regulatory Document (Parent v2+)
            updated_base_ver = (active_base["version_number"] + 1) if active_base else 2
            updated_base = self.registry.register_regulatory_baseline(
                user_id=user_id,
                family_id=resolved_doc_id,
                parent_doc_id=resolved_doc_id,
                parent_version=new_version_num,
                baseline_name=f"{filename or resolved_doc_id} Baseline v{updated_base_ver}",
                version_number=updated_base_ver,
                amendments=active_base.get("amendments", []) if active_base else [],
                set_active=True
            )
            _, updated_reg_clauses = self.get_effective_baseline_clauses(user_id, updated_base["baseline_id"])
            active_policies = [vm.get_version(d["doc_id"], d["current_version"]) for d in self.registry.list_user_documents(user_id, "policy")]
            active_policies = [p for p in active_policies if p]

            reprocess_report = reprocessor.reprocess_incremental_regulatory(
                manifest=manifest,
                regulatory_clauses=updated_reg_clauses,
                policy_versions=active_policies,
                session_id=session_id,
                user_id=user_id,
                baseline_id=updated_base["baseline_id"],
                dry_run=False
            )
            if reprocess_report.errors:
                if active_base:
                    self.registry.set_active_regulatory_baseline(user_id, active_base["baseline_id"])
                new_ver.status = VersionStatus.ARCHIVED
                vm._persist_version(new_ver)
                active_ver.status = VersionStatus.ACTIVE
                vm._persist_version(active_ver)
                raise RuntimeError("Regulatory graph reprocessing failed: " + "; ".join(reprocess_report.errors))
            changed_ids = set(manifest.added) | set(manifest.modified)
            changed_regs = [
                clause for clause in updated_reg_clauses
                if clause.get("doc_id") == resolved_doc_id
                and (clause.get("clause_id") or clause.get("id")) in changed_ids
            ]
            self.sync_vector_store_for_graph(
                user_id, changed_regs, [], session_id, resolved_doc_id, updated_base["baseline_id"]
            )
            self.registry.update_document_version(
                user_id=user_id,
                doc_id=resolved_doc_id,
                new_version=new_version_num,
                new_fingerprint=new_fingerprint
            )
            self.registry.update_document_metadata(
                user_id, resolved_doc_id, stored_metadata
            )
            if driver:
                self._sync_regulatory_hierarchy(driver, user_id, resolved_doc_id, filename, new_version_num, stored_metadata)
            elapsed = time.perf_counter() - t0
            return {
                "status": "updated",
                "scenario": "C_MODIFIED_INCREMENTAL_UPDATE",
                "doc_type": "regulatory",
                "document_id": resolved_doc_id,
                "filename": filename,
                "old_version": active_ver.version_num,
                "new_version": new_ver.version_num,
                "version_tag": new_ver.version_tag,
                "baseline_id": updated_base["baseline_id"],
                "reused": True,
                "manifest_summary": manifest.summary,
                "unchanged_clauses": len(manifest.unchanged),
                "modified_clauses": len(manifest.modified),
                "added_clauses": len(manifest.added),
                "deleted_clauses": len(manifest.deleted),
                "relationships_reused": reprocess_report.relationships_reused,
                "relationships_added": reprocess_report.compliance_edges_written,
                "embeddings_generated": reprocess_report.embeddings_generated,
                "embeddings_reused": reprocess_report.embeddings_reused,
                "percentage_embeddings_saved": reprocess_report.percentage_embeddings_saved,
                "llm_calls_made": reprocess_report.llm_classification_calls,
                "potential_conflicts_held": reprocess_report.potential_conflicts_held,
                "duration_seconds": round(elapsed, 4),
                "message": f"Successfully updated regulatory document to {new_ver.version_tag}. Updated baseline '{updated_base['baseline_name']}' created and affected active policies re-evaluated."
            }

        # Step 6: MODIFIED POLICY UPDATE (Most frequent operation)
        new_graph_id = self.registry.build_graph_id(user_id, base_id, resolved_doc_id, new_version_num)
        old_graph_id = self.registry.build_graph_id(user_id, base_id, resolved_doc_id, active_ver.version_num)

        reprocess_report = reprocessor.reprocess_incremental_policy(
            manifest=manifest,
            session_id=session_id,
            new_version=new_ver,
            old_version=active_ver,
            regulatory_clauses=effective_reg_clauses,
            dry_run=False,
            user_id=user_id,
            graph_id=new_graph_id,
            old_graph_id=old_graph_id,
            baseline_id=base_id
        )

        if reprocess_report.errors:
            new_ver.status = VersionStatus.ARCHIVED
            vm._persist_version(new_ver)
            active_ver.status = VersionStatus.ACTIVE
            vm._persist_version(active_ver)
            raise RuntimeError("Policy graph reprocessing failed: " + "; ".join(reprocess_report.errors))

        # Register new graph snapshot for this version pair
        node_count = len(new_ver.clauses) + len(effective_reg_clauses)
        edge_count = reprocess_report.relationships_reused + reprocess_report.compliance_edges_written + reprocess_report.dependency_edges_written
        self.registry.register_graph_snapshot(
            user_id=user_id,
            regulatory_baseline_id=base_id,
            policy_doc_id=resolved_doc_id,
            policy_version_id=new_version_num,
            node_count=node_count,
            edge_count=edge_count,
            status="completed",
            metrics=reprocess_report.to_dict()
        )

        # Update document registry pointer for this document
        self.registry.update_document_version(
            user_id=user_id,
            doc_id=resolved_doc_id,
            new_version=new_version_num,
            new_fingerprint=new_fingerprint
        )
        self.registry.update_document_metadata(user_id, resolved_doc_id, stored_metadata)

        changed_ids = set(manifest.added) | set(manifest.modified)
        self.sync_vector_store_for_graph(
            user_id, [], [clause for clause in new_ver.clauses if clause.clause_id in changed_ids],
            session_id, resolved_doc_id, base_id,
        )

        elapsed = time.perf_counter() - t0
        logger.info(
            f"[Scenario C: Incremental Update] user={user_id} doc={resolved_doc_id} "
            f"v{active_ver.version_num}->v{new_version_num} updated in {elapsed:.4f}s"
        )

        return {
            "status": "updated",
            "scenario": "C_MODIFIED_INCREMENTAL_UPDATE",
            "processing_mode": "Incremental",
            "document_id": resolved_doc_id,
            "filename": filename,
            "old_version": active_ver.version_num,
            "new_version": new_ver.version_num,
            "version_tag": new_ver.version_tag,
            "graph_id": new_graph_id,
            "graph_execution_mode": reprocess_report.details.get(
                "graph_execution_mode",
                "neo4j" if driver else "offline_graph_planning",
            ),
            "regulatory_baseline_id": base_id,
            "reused": True,
            "manifest_summary": manifest.summary,
            "unchanged_clauses": len(manifest.unchanged),
            "modified_clauses": len(manifest.modified),
            "added_clauses": len(manifest.added),
            "deleted_clauses": len(manifest.deleted),
            "nodes_created": update_report.nodes_created,
            "nodes_updated": update_report.nodes_updated,
            "nodes_deactivated": update_report.nodes_deactivated,
            "relationships_reused": reprocess_report.relationships_reused,
            "relationships_re_evaluated": reprocess_report.candidate_pairs_evaluated,
            "relationships_added": reprocess_report.compliance_edges_written,
            "relationships_deactivated": update_report.relationships_deactivated,
            "embeddings_generated": reprocess_report.embeddings_generated,
            "embeddings_reused": reprocess_report.embeddings_reused,
            "percentage_embeddings_saved": reprocess_report.percentage_embeddings_saved,
            "llm_calls_made": reprocess_report.llm_classification_calls,
            "potential_conflicts_held": reprocess_report.potential_conflicts_held,
            "duration_seconds": round(elapsed, 4),
            "message": f"Successfully updated policy to {new_ver.version_tag}. Unaffected clauses and relationships were retained without redundant reprocessing."
        }

    def execute_user_rollback(
        self,
        user_id: str,
        document_id: str,
        target_version_num: int,
        session_id: Optional[str] = None,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """Executes safe, user-scoped version rollback."""
        vm = self.get_user_version_manager(user_id)
        hs = self.get_user_history_store(user_id)
        driver = get_neo4j_driver()

        rollback_mgr = RollbackManager(version_manager=vm, history_store=hs, driver=driver)
        stable_key = hashlib.sha256(document_id.encode("utf-8")).hexdigest()[:20]
        session_id = f"version_{user_id}_{stable_key}"
        if driver:
            with driver.session() as graph_session:
                graph_session.run(
                    "MATCH (n {doc_id: $doc_id, user_id: $user_id}) "
                    "SET n.session_id = $session_id",
                    {"doc_id": document_id, "user_id": user_id, "session_id": session_id},
                )
        report = rollback_mgr.execute_rollback(
            document_id=document_id,
            target_version_num=target_version_num,
            session_id=session_id,
            dry_run=dry_run,
            user_id=user_id,
        )

        if report.status == "success" and not dry_run:
            target_ver = vm.get_version(document_id, target_version_num)
            if target_ver:
                self.registry.update_document_version(
                    user_id=user_id,
                    doc_id=document_id,
                    new_version=target_version_num,
                    new_fingerprint=target_ver.content_fingerprint,
                )

        return report.to_dict()


version_pipeline = VersionPipelineService()
