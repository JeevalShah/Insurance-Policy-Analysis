"""
chat_service.py

Handles conversational RAG queries from the user (/api/chat).
Combines FAISS vector retrieval with pre-computed Neo4j graph context 
to provide highly grounded, hallucination-free answers.
"""

import logging
import re
from typing import Dict, Any, List, Optional, Tuple
from reasoning.graph_store import driver, NODE_REGULATORY, NODE_POLICY
from reasoning.impact_analysis import ImpactAnalyzer

try:
    from services.hybrid_retrieval import HybridCandidateRanker
except ImportError:
    from backend.services.hybrid_retrieval import HybridCandidateRanker

logger = logging.getLogger(__name__)

CHAT_HISTORY_MAX_MESSAGES = 6
CHAT_HISTORY_MAX_MESSAGE_CHARS = 1200

_RAG_STOP_WORDS = {
    "which", "what", "when", "where", "does", "do", "did", "the", "and", "for",
    "with", "from", "into", "that", "this", "these", "those", "about", "explain",
    "tell", "me", "show", "find", "does", "have", "has", "are", "was", "were",
    "clause", "clauses", "regulatory", "regulation", "policy", "document", "documents",
    "master", "authority", "compliance", "related", "relationship", "version",
}

class ChatService:
    def __init__(self, llm_client, session_store, embedder, version_pipeline=None, registry=None):
        self.llm = llm_client
        self.session_store = session_store # Store the reference to the parent object
        self.embedder = embedder
        self.version_pipeline = version_pipeline
        self.registry = registry
        self.impact_analyzer = ImpactAnalyzer()

    @staticmethod
    def _bound_chat_history(chat_history: Any) -> List[Dict[str, str]]:
        """Accept only recent user/assistant messages and cap prompt size."""
        if not isinstance(chat_history, list):
            return []
        bounded = []
        for item in chat_history:
            if not isinstance(item, dict) or item.get("role") not in {"user", "assistant"}:
                continue
            content = item.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            bounded.append({
                "role": item["role"],
                "content": content.strip()[:CHAT_HISTORY_MAX_MESSAGE_CHARS],
            })
        return bounded[-CHAT_HISTORY_MAX_MESSAGES:]

    @staticmethod
    def _retrieval_query_with_history(query: str, chat_history: List[Dict[str, str]]) -> str:
        """Use the previous user question to anchor short or referential follow-ups."""
        if not chat_history:
            return query
        normalized_query = query.strip().casefold().rstrip("?.! ")
        is_follow_up = normalized_query in {"why", "how", "what changed", "and then"} or bool(re.match(
            r"^(?:and\b|also\b|what about\b|how about\b|how so\b|"
            r"why (?:is that|does it|did it|would that)\b|"
            r"what does (?:that|it|this)\b|what do (?:those|they)\b|"
            r"(?:it|they|those|them|that|this|these)\b|"
            r"explain (?:that|it|this)\b|elaborate(?: on (?:that|it|this))?\b)",
            query.strip(),
            re.IGNORECASE,
        ))
        if not is_follow_up:
            return query
        previous_user_query = next(
            (item["content"] for item in reversed(chat_history) if item["role"] == "user"),
            None,
        )
        if not previous_user_query:
            return query
        return f"Previous user question: {previous_user_query}\nCurrent follow-up: {query}"

    @staticmethod
    def _is_document_overview_query(query: str) -> bool:
        """Recognize broad requests that need representative clauses, not keyword matches."""
        normalized = " ".join(re.findall(r"[a-z0-9]+", (query or "").casefold()))
        if re.search(
            r"\b(?:compare|comparison|difference|conflict|impact|affected|relationship|"
            r"compliance|requirement|regulation|clause\s+[a-z0-9])\b",
            normalized,
        ):
            return False
        return bool(re.search(
            r"\b(?:summari[sz]e|summary|overview|key points|main points)\b|"
            r"\bwhat (?:does|is) (?:the )?(?:(?:attached|selected|this|that|my|our) )?"
            r"(?:(?:policy|regulatory|main regulatory) )?(?:doc|document|file|circular) "
            r"(?:talk about|cover|contain|say|describe|about|discuss)\b|"
            r"\bwhat (?:is|are) the (?:main )?(?:topic|subject|content)s? (?:of|in)\b",
            normalized,
        ))

    @staticmethod
    def _representative_policy_context(doc_id, policy_version, user_id, version_pipeline):
        """Pick up to eight evenly spaced clauses from the selected saved version."""
        if not version_pipeline:
            return []
        try:
            version_manager = version_pipeline.get_user_version_manager(user_id)
            version = (
                version_manager.get_version(doc_id, policy_version)
                if policy_version else version_manager.get_active_version(doc_id)
            )
            clauses = list(version.clauses) if version else []
        except Exception as exc:
            logger.warning("Could not load selected document clauses for overview: %s", exc)
            return []

        if not clauses:
            return []
        count = min(8, len(clauses))
        if count == len(clauses):
            selected = clauses
        elif count == 1:
            selected = [clauses[0]]
        else:
            indices = [round(i * (len(clauses) - 1) / (count - 1)) for i in range(count)]
            selected = [clauses[index] for index in indices]
        return [
            {
                "id": clause.clause_id,
                "text": clause.text,
                "type": "policy",
                "doc_id": doc_id,
                "version": version.version_num,
            }
            for clause in selected
            if getattr(clause, "text", "")
        ]

    @staticmethod
    def _requested_version_pair(query: str, selected_version: int = None):
        """Return a requested same-document version pair for explicit comparisons."""
        if not re.search(
            r"\b(?:difference|differences|differ\w*|compare|comparison|changed|changes|between|versus|vs)\b",
            query or "",
            re.IGNORECASE,
        ):
            return None
        versions = [
            int(match.group(1))
            for match in re.finditer(r"\b(?:v|version\s*)\s*(\d+)\b", query or "", re.IGNORECASE)
        ]
        if len(versions) >= 2:
            return versions[0], versions[1]
        if len(versions) == 1 and versions[0] > 1 and re.search(r"\b(?:changed|changes)\b", query, re.I):
            return versions[0] - 1, versions[0]
        if not versions and selected_version and selected_version > 1 and re.search(
            r"\b(?:changed|changes)\b", query or "", re.IGNORECASE
        ):
            return selected_version - 1, selected_version
        return None

    def _named_comparison_documents(self, query: str, user_id: str):
        """Find saved policy documents whose names are explicitly present in the query."""
        try:
            registry = self.registry
            if not registry:
                from services.user_document_registry import document_registry as registry
            documents = registry.list_user_documents(user_id, doc_type="policy")
        except Exception as exc:
            logger.warning("Could not list saved documents for comparison: %s", exc)
            return []

        def normalize(value):
            return " ".join(re.findall(r"[a-z0-9]+", (value or "").casefold()))

        normalized_query = f" {normalize(query)} "
        matches = []
        generic_aliases = {"policy", "circular", "document", "file", "regulation", "regulatory"}
        for document in documents:
            aliases = [document.get("title", "")]
            filename = document.get("filename", "")
            aliases.append(re.sub(r"\.(?:pdf|docx?)$", "", filename, flags=re.IGNORECASE))
            matched_aliases = []
            for alias in aliases:
                normalized_alias = normalize(alias)
                if not normalized_alias or normalized_alias in generic_aliases:
                    continue
                if f" {normalized_alias} " in normalized_query:
                    matched_aliases.append(normalized_alias)
            if matched_aliases:
                best_alias = max(matched_aliases, key=len)
                matches.append((normalized_query.find(f" {best_alias} "), document))
        matches.sort(key=lambda item: item[0])
        return [document for _, document in matches]

    def _compare_document_versions(
        self,
        doc_id: str,
        user_id: str,
        old_num: int,
        new_num: int,
        other_doc_id: str = None,
        old_label: str = None,
        new_label: str = None,
    ):
        """Build a grounded, clause-by-clause answer from saved version snapshots."""
        try:
            from versioning.change_detector import ChangeDetector

            version_manager = self.version_pipeline.get_user_version_manager(user_id)
            old_version = version_manager.get_version(doc_id, old_num)
            new_version = version_manager.get_version(other_doc_id or doc_id, new_num)
            if not old_version or not new_version:
                missing = old_num if not old_version else new_num
                missing_label = old_label if not old_version else new_label
                return {
                    "status": "success",
                    "answer": (
                        f"I can’t compare these versions because v{missing} is not available "
                        f"for {missing_label or 'the selected document'}. Choose a version that exists in its history."
                    ),
                    "sources": [],
                    "context_used": {"version_comparison": True, "version_diff_records": 0},
                }

            detection = ChangeDetector().detect_changes(old_version, new_version)
            manifest = detection.manifest
            summary = manifest.summary
            is_cross_document = bool(other_doc_id and other_doc_id != doc_id)
            old_label = old_label or f"v{old_num}"
            new_label = new_label or f"v{new_num}"
            if is_cross_document:
                header = f"Document comparison: {old_label} (v{old_num}) → {new_label} (v{new_num})"
                summary_line = (
                    f"The clause matcher found {summary['modified_count']} similar or modified clause pairs, "
                    f"{summary['added_count']} clauses found only in the second document, "
                    f"{summary['deleted_count']} found only in the first, "
                    f"{summary['split_count']} possible splits, and {summary['merged_count']} possible merges. "
                    f"{summary['unchanged_count']} clauses matched exactly."
                )
            else:
                header = f"Version comparison: v{old_num} → v{new_num}"
                summary_line = (
                    f"The clause comparison found {summary['modified_count']} modified or renumbered, "
                    f"{summary['added_count']} added, {summary['deleted_count']} removed, "
                    f"{summary['split_count']} split, and {summary['merged_count']} merged clauses. "
                    f"{summary['unchanged_count']} clauses were unchanged."
                )
            answer = [
                header,
                summary_line,
            ]
            if is_cross_document:
                answer.append(
                    "Only-in counts mean the matcher did not find a sufficiently similar clause in the other document; "
                    "they do not by themselves prove that a requirement was intentionally removed."
                )
            if summary["ambiguous_count"]:
                answer.append(
                    f"\n{summary['ambiguous_count']} clause match(es) are ambiguous and need human review."
                )

            def clip(text, limit=900):
                text = " ".join((text or "").split())
                return text if len(text) <= limit else text[:limit].rstrip() + "…"

            detail_count = 0
            detail_limit = 12
            version_sources = []

            if detection.modified_clauses:
                answer.append("\nSimilar or modified clause pairs:" if is_cross_document else "\nModified or renumbered clauses:")
                for item in detection.modified_clauses:
                    old_clause = item["old_clause"]
                    new_clause = item["new_clause"]
                    similarity = item.get("similarity")
                    is_renumbered = old_clause.clause_id != new_clause.clause_id
                    version_sources.append({
                        "policy_id": f"{old_clause.clause_id} -> {new_clause.clause_id}",
                        "regulatory_id": f"{new_label} v{new_num}",
                        "relationship": "MODIFIED",
                        "renumbered": is_renumbered,
                        "source_doc": old_clause.doc_id,
                        "target_doc": new_clause.doc_id,
                        "source_version": old_num,
                        "target_version": new_num,
                        "reasoning": (
                            f"Renumbered and matched ({similarity:.2f} similarity)"
                            if is_renumbered and similarity is not None
                            else f"Modified clause ({similarity:.2f} similarity)" if similarity is not None
                            else "Modified clause"
                        ),
                    })
                    if detail_count >= detail_limit:
                        continue
                    pair_label = f"{old_clause.clause_id} → {new_clause.clause_id}"
                    if is_cross_document and similarity is not None:
                        pair_label += f" (text similarity {similarity:.2f})"
                    answer.append(
                        f"- [MODIFIED] {pair_label}\n"
                        f"  - {old_label} (v{old_num}): {clip(old_clause.text)}\n"
                        f"  - {new_label} (v{new_num}): {clip(new_clause.text)}"
                    )
                    detail_count += 1

            if detection.added_clauses:
                answer.append("\nClauses found only in the second document:" if is_cross_document else "\nAdded in the newer version:")
                for clause in detection.added_clauses:
                    version_sources.append({
                        "policy_id": clause.clause_id,
                        "regulatory_id": f"{new_label} v{new_num}",
                        "relationship": "ADDED",
                        "source_doc": clause.doc_id,
                        "source_version": new_num,
                        "reasoning": f"Present in {new_label} (v{new_num}) only.",
                    })
                    if detail_count >= detail_limit:
                        continue
                    answer.append(f"- [ADDED] {clause.clause_id} ({new_label} v{new_num}): {clip(clause.text)}")
                    detail_count += 1

            if detection.deleted_clauses:
                answer.append("\nClauses found only in the first document:" if is_cross_document else "\nRemoved from the newer version:")
                for clause in detection.deleted_clauses:
                    version_sources.append({
                        "policy_id": clause.clause_id,
                        "regulatory_id": f"{old_label} v{old_num}",
                        "relationship": "DELETED",
                        "source_doc": clause.doc_id,
                        "source_version": old_num,
                        "reasoning": f"Present in {old_label} (v{old_num}) only.",
                    })
                    if detail_count >= detail_limit:
                        continue
                    answer.append(f"- [DELETED] {clause.clause_id} ({old_label} v{old_num}): {clip(clause.text)}")
                    detail_count += 1

            for event_name, label_name, events in (
                ("Split clauses", "SPLIT", manifest.splits),
                ("Merged clauses", "MERGED", manifest.merges),
            ):
                if not events:
                    continue
                answer.append(f"\n{event_name}:")
                for event in events:
                    version_sources.append({
                        "policy_id": f"{', '.join(event.source_clause_ids)} -> {', '.join(event.target_clause_ids)}",
                        "regulatory_id": f"{new_label} v{new_num}",
                        "relationship": label_name,
                        "source_doc": doc_id,
                        "target_doc": other_doc_id or doc_id,
                        "source_version": old_num,
                        "target_version": new_num,
                        "reasoning": event.notes or label_name,
                    })
                    if detail_count >= detail_limit:
                        continue
                    answer.append(
                        f"- [{label_name}] {', '.join(event.source_clause_ids)} → {', '.join(event.target_clause_ids)}"
                        + (f": {event.notes}" if event.notes else "")
                    )
                    detail_count += 1

            for clause in detection.unchanged_clauses:
                version_sources.append({
                    "policy_id": clause.clause_id,
                    "regulatory_id": f"{new_label} v{new_num}",
                    "relationship": "UNCHANGED",
                    "source_doc": clause.doc_id,
                    "source_version": new_num,
                    "reasoning": "Exact clause match.",
                })

            if manifest.ambiguous and detail_count < detail_limit:
                answer.append("\nMatches needing review:")
                for event in manifest.ambiguous[:detail_limit - detail_count]:
                    answer.append(f"- {event.clause_id}: {event.notes or 'The matching is uncertain.'}")
                    detail_count += 1

            if (
                summary["total_changes"] == 0
                and not summary["split_count"]
                and not summary["merged_count"]
                and not summary["ambiguous_count"]
            ):
                answer.append("\nNo clause-level changes were detected between these versions.")
            elif detail_count >= detail_limit:
                answer.append("\nShowing the first 12 change details; the counts above cover the full comparison.")

            retrieved_clauses = [
                {
                    "id": c.clause_id,
                    "doc_id": c.doc_id,
                    "version": old_num,
                    "type": old_version.doc_type,
                    "source_doc": old_label,
                    "text": c.text,
                }
                for c in old_version.clauses
            ] + [
                {
                    "id": c.clause_id,
                    "doc_id": c.doc_id,
                    "version": new_num,
                    "type": new_version.doc_type,
                    "source_doc": new_label,
                    "text": c.text,
                }
                for c in new_version.clauses
            ]

            return {
                "status": "success",
                "answer": "\n".join(answer),
                "sources": version_sources[:12],
                "context_used": {
                    "version_comparison": True,
                    "cross_document_comparison": is_cross_document,
                    "old_version_clauses": old_version.clause_count,
                    "new_version_clauses": new_version.clause_count,
                    "version_diff_records": len(manifest.records),
                    "version_labels": {
                        "UNCHANGED": list(manifest.unchanged),
                        "MODIFIED": list(manifest.modified),
                        "ADDED": list(manifest.added),
                        "DELETED": list(manifest.deleted),
                        "SPLIT": [
                            {"source": s.source_clause_ids, "target": s.target_clause_ids}
                            for s in manifest.splits
                        ],
                        "MERGED": [
                            {"source": m.source_clause_ids, "target": m.target_clause_ids}
                            for m in manifest.merges
                        ],
                    },
                    "selected_documents": [
                        {"doc_id": doc_id, "version": old_num},
                        {"doc_id": other_doc_id or doc_id, "version": new_num},
                    ],
                    "retrieved_clauses": retrieved_clauses,
                },
            }
        except Exception as exc:
            logger.exception("Same-document version comparison failed")
            return {
                "status": "success",
                "answer": "I couldn’t compare these versions because the saved version history could not be loaded. Please check that both versions are available for the selected document.",
                "sources": [],
                "context_used": {"version_comparison": True, "version_diff_records": 0},
            }

    def _resolve_selected_documents(
        self,
        user_id: Optional[str],
        selected_documents: List[Any],
    ) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
        """Validate and normalize explicit document/version selections for this user."""
        if not selected_documents:
            return [], None

        reg = self.registry
        if not reg:
            from services.user_document_registry import document_registry as reg

        vm = None
        if self.version_pipeline and user_id:
            try:
                vm = self.version_pipeline.get_user_version_manager(user_id)
            except Exception as exc:
                logger.warning("Could not access VersionManager for explicit selection: %s", exc)

        resolved: List[Dict[str, Any]] = []
        seen = set()
        for entry in selected_documents:
            if isinstance(entry, dict):
                raw_doc_id = entry.get("doc_id") or entry.get("document_id") or entry.get("id")
                raw_ver = entry.get("version") if entry.get("version") is not None else entry.get("version_num")
            else:
                raw_doc_id = entry
                raw_ver = None

            if not raw_doc_id or not isinstance(raw_doc_id, str):
                return None, "Each selected document must include a valid 'doc_id'."

            if user_id:
                owned_doc = reg.get_document(user_id, raw_doc_id)
                if not owned_doc:
                    return None, f"Selected document '{raw_doc_id}' was not found or is not accessible."
                canonical_id = owned_doc["doc_id"]
                doc_type = owned_doc.get("doc_type", "policy")
                default_filename = owned_doc.get("filename") or owned_doc.get("title") or canonical_id
                title = owned_doc.get("title") or default_filename
                default_version = int(owned_doc.get("current_version") or 1)
            else:
                if not isinstance(entry, dict) or not entry.get("doc_id"):
                    return None, f"Selected document '{raw_doc_id}' requires an authenticated user."
                canonical_id = raw_doc_id
                doc_type = entry.get("doc_type", "policy")
                default_filename = entry.get("filename") or canonical_id
                title = entry.get("title") or default_filename
                default_version = int(raw_ver or 1)

            resolved_version = None
            version_filename = default_filename
            if raw_ver is not None:
                try:
                    resolved_version = int(str(raw_ver).lower().lstrip("v"))
                except (TypeError, ValueError):
                    return None, f"Invalid version '{raw_ver}' for document '{canonical_id}'."
                if vm:
                    ver_obj = vm.get_version(canonical_id, resolved_version)
                    if not ver_obj:
                        return None, f"Selected version v{resolved_version} for document '{canonical_id}' was not found."
                    version_filename = (
                        (ver_obj.metadata or {}).get("filename")
                        or (ver_obj.clauses[0].metadata.get("source_doc") if ver_obj.clauses else None)
                        or default_filename
                    )
            else:
                if vm:
                    active_ver = vm.get_active_version(canonical_id)
                    if active_ver:
                        resolved_version = active_ver.version_num
                        version_filename = (
                            (active_ver.metadata or {}).get("filename")
                            or (active_ver.clauses[0].metadata.get("source_doc") if active_ver.clauses else None)
                            or default_filename
                        )
                    else:
                        resolved_version = default_version
                else:
                    resolved_version = default_version

            key = (canonical_id, resolved_version)
            if key not in seen:
                seen.add(key)
                resolved.append({
                    "doc_id": canonical_id,
                    "version": resolved_version,
                    "doc_type": doc_type,
                    "filename": version_filename,
                    "title": title,
                })
        return resolved, None

    def generate_response(
        self,
        session_id: str,
        query: str,
        chat_history: List[Dict[str, str]] = None,
        doc_id: str = None,
        user_id: str = None,
        policy_version: int = None,
        baseline_id: str = None,
        selected_documents: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        chat_history = self._bound_chat_history(chat_history)
        logger.info(
            f"Processing chat query for session {session_id}, doc={doc_id}, "
            f"baseline={baseline_id}, selected={len(selected_documents or [])}: {query}"
        )

        # Normalize doc_id, baseline_id, policy_version
        reg = self.registry
        if not reg:
            from services.user_document_registry import document_registry as reg

        resolved_selected_docs: List[Dict[str, Any]] = []
        if selected_documents:
            resolved_selected_docs, sel_err = self._resolve_selected_documents(user_id, selected_documents)
            if sel_err:
                return {
                    "status": "error",
                    "code": 404,
                    "message": sel_err,
                    "answer": sel_err,
                    "sources": [],
                }

        if resolved_selected_docs:
            unique_doc_ids = {item["doc_id"] for item in resolved_selected_docs}
            is_comparison_request = bool(re.search(
                r"\b(?:difference|differences|diff|differ\w*|compare|comparison|changed|changes|between|versus|vs|split|merge|renumber\w*)\b",
                query or "",
                re.IGNORECASE,
            ))

            # Explicit two-version selection for the same document -> version comparison workflow
            if len(unique_doc_ids) == 1 and len(resolved_selected_docs) == 2:
                ordered = sorted(resolved_selected_docs, key=lambda d: d["version"])
                first_spec, second_spec = ordered
                return self._compare_document_versions(
                    first_spec["doc_id"],
                    user_id,
                    first_spec["version"],
                    second_spec["version"],
                    old_label=first_spec["filename"],
                    new_label=second_spec["filename"],
                )

            # Explicit two-document comparison (e.g., two different policy documents)
            if (
                len(resolved_selected_docs) == 2
                and len(unique_doc_ids) == 2
                and is_comparison_request
                and resolved_selected_docs[0]["doc_type"] == resolved_selected_docs[1]["doc_type"]
            ):
                first_spec, second_spec = resolved_selected_docs
                return self._compare_document_versions(
                    first_spec["doc_id"],
                    user_id,
                    first_spec["version"],
                    second_spec["version"],
                    other_doc_id=second_spec["doc_id"],
                    old_label=first_spec["filename"],
                    new_label=second_spec["filename"],
                )

            # Scoped RAG strictly over the explicitly selected documents
            retrieval_query = self._retrieval_query_with_history(query, chat_history)
            vector_context = self._get_scoped_vector_context(
                resolved_selected_docs, retrieval_query, user_id=user_id
            )
            graph_context = self._get_graph_context(
                session_id,
                vector_context,
                user_id=user_id,
                query=query,
                scoped_docs=resolved_selected_docs,
            )
            prompt = self._build_rag_prompt(query, vector_context, graph_context, chat_history)
            try:
                response_text = self.llm.predict(prompt)
            except Exception as e:
                logger.error(f"LLM generation failed for explicit document selection: {e}")
                return {"status": "error", "message": "Failed to generate response."}

            sources = []
            for g in graph_context:
                for imp in g.get("impacts", []):
                    sources.append({
                        "policy_id": imp.get("policy_id"),
                        "regulatory_id": imp.get("regulatory_id") or g.get("regulatory_id"),
                        "relationship": imp.get("relationship"),
                        "reasoning": imp.get("reasoning"),
                        "source_doc": imp.get("policy_doc") or imp.get("regulatory_doc"),
                    })
            if not sources:
                for c in vector_context[:6]:
                    sources.append({
                        "policy_id": f"{c.get('source_doc') or c.get('doc_id')} v{c.get('version', 1)} :: Clause {c.get('id')}",
                        "regulatory_id": c.get("doc_id"),
                        "relationship": (c.get("type") or "document").upper(),
                        "reasoning": (c.get("text") or "")[:180],
                        "source_doc": c.get("doc_id"),
                        "version": c.get("version", 1),
                    })

            return {
                "status": "success",
                "session_id": session_id,
                "answer": response_text,
                "sources": sources[:6],
                "context_used": {
                    "vector_results": len(vector_context),
                    "graph_results": len(graph_context),
                    "explicit_selection": True,
                    "selected_documents": [
                        {"doc_id": d["doc_id"], "version": d["version"], "filename": d["filename"]}
                        for d in resolved_selected_docs
                    ],
                    "retrieved_clauses": [
                        {
                            "id": c.get("id"),
                            "doc_id": c.get("doc_id"),
                            "version": c.get("version"),
                            "type": c.get("type"),
                            "source_doc": c.get("source_doc"),
                        }
                        for c in vector_context
                    ],
                },
            }

        if doc_id and user_id:
            doc_rec = reg.get_document(user_id, doc_id)
            if doc_rec:
                doc_id = doc_rec["doc_id"]
        if baseline_id and user_id:
            base_rec = reg.get_regulatory_baseline(user_id, baseline_id)
            if base_rec:
                baseline_id = base_rec["baseline_id"]
        elif user_id and not baseline_id:
            active_base = reg.get_active_regulatory_baseline(user_id)
            if active_base:
                baseline_id = active_base["baseline_id"]

        if policy_version is not None:
            try:
                policy_version = int(str(policy_version).lower().lstrip("v"))
            except (ValueError, TypeError):
                policy_version = None

        version_pair = self._requested_version_pair(query, policy_version)

        is_comparison_request = bool(re.search(
            r"\b(?:difference|differences|diff|differ\w*|compare|comparison|changed|changes|between|versus|vs)\b",
            query or "",
            re.IGNORECASE,
        ))
        if is_comparison_request and user_id:
            named_docs = self._named_comparison_documents(query, user_id)
            selected_doc = reg.get_document(user_id, doc_id) if doc_id else None
            comparison_docs = named_docs
            mentions_regulatory_baseline = bool(re.search(
                r"\b(?:main regulatory|regulatory document|baseline|regulations?)\b",
                query or "",
                re.IGNORECASE,
            ))
            if (
                len(named_docs) == 1
                and selected_doc
                and named_docs[0]["doc_id"] != selected_doc["doc_id"]
                and not mentions_regulatory_baseline
            ):
                comparison_docs = [selected_doc, named_docs[0]]

            if len(comparison_docs) == 2:
                try:
                    manager = self.version_pipeline.get_user_version_manager(user_id) if self.version_pipeline else None
                except Exception:
                    manager = None

                def selected_or_active_version(document):
                    if manager and document["doc_id"] == doc_id and policy_version:
                        selected = manager.get_version(document["doc_id"], policy_version)
                        if selected:
                            return selected.version_num
                    active = manager.get_active_version(document["doc_id"]) if manager else None
                    return active.version_num if active else int(document.get("current_version") or 1)

                first_doc, second_doc = comparison_docs
                first_version = selected_or_active_version(first_doc)
                second_version = selected_or_active_version(second_doc)
                first_label = first_doc.get("filename") or first_doc.get("title") or first_doc["doc_id"]
                second_label = second_doc.get("filename") or second_doc.get("title") or second_doc["doc_id"]
                return self._compare_document_versions(
                    first_doc["doc_id"],
                    user_id,
                    first_version,
                    second_version,
                    other_doc_id=second_doc["doc_id"],
                    old_label=first_label,
                    new_label=second_label,
                )

            if len(comparison_docs) > 2:
                names = ", ".join(
                    doc.get("filename") or doc.get("title") or doc["doc_id"]
                    for doc in comparison_docs[:5]
                )
                return {
                    "status": "success",
                    "answer": f"I found more than two saved documents in your question ({names}). Please name the two documents you want to compare.",
                    "sources": [],
                    "context_used": {"cross_document_comparison": True, "version_diff_records": 0},
                }

        if version_pair and doc_id and user_id:
            return self._compare_document_versions(doc_id, user_id, *version_pair)

        if doc_id and not session_id:
            session_id = f"session_{user_id or 'default'}_{doc_id}"

        # Ensure version pair graph is generated if not yet present
        if doc_id and baseline_id and user_id and self.version_pipeline:
            snap = reg.get_graph_snapshot(user_id, baseline_id, doc_id, policy_version or 1)
            if not snap or snap.get("edge_count", 0) == 0:
                try:
                    self.version_pipeline.get_or_generate_version_pair_graph(
                        user_id=user_id,
                        baseline_id=baseline_id,
                        policy_doc_id=doc_id,
                        policy_version_num=policy_version or 1
                    )
                except Exception as exc:
                    logger.warning(f"On-demand graph generation in chat failed: {exc}")

        retrieval_query = self._retrieval_query_with_history(query, chat_history)
        vector_context = self._get_vector_context(
            session_id, retrieval_query, doc_id=doc_id, user_id=user_id,
            policy_version=policy_version, baseline_id=baseline_id
        )
        graph_context = self._get_graph_context(
            session_id, vector_context, doc_id=doc_id, user_id=user_id,
            policy_version=policy_version, baseline_id=baseline_id,
            query=query
        )

        # Supplement vector_context with clause texts from graph_context if missing
        existing_pol_ids = {item["id"] for item in vector_context if item.get("type") == "policy"}
        existing_reg_ids = {item["id"] for item in vector_context if item.get("type") == "regulatory"}
        needed_pol_ids = set()
        needed_reg_ids = set()
        for g in graph_context:
            if g.get("regulatory_id") and g["regulatory_id"] not in existing_reg_ids:
                needed_reg_ids.add(g["regulatory_id"])
            for imp in g.get("impacts", []):
                if imp.get("policy_id") and imp["policy_id"] not in existing_pol_ids:
                    needed_pol_ids.add(imp["policy_id"])
                if imp.get("regulatory_id") and imp["regulatory_id"] not in existing_reg_ids:
                    needed_reg_ids.add(imp["regulatory_id"])

        if (needed_pol_ids or needed_reg_ids) and doc_id and user_id:
            try:
                vm = self.version_pipeline.get_user_version_manager(user_id) if self.version_pipeline else None
                if vm and needed_pol_ids:
                    p_ver = vm.get_version(doc_id, policy_version) if policy_version else vm.get_active_version(doc_id)
                    if p_ver:
                        for c in p_ver.clauses:
                            if c.clause_id in needed_pol_ids:
                                vector_context.append({
                                    "id": c.clause_id,
                                    "text": c.text,
                                    "type": "policy",
                                    "doc_id": doc_id,
                                    "version": p_ver.version_num
                                })
                if self.version_pipeline and needed_reg_ids:
                    _, reg_clauses = self.version_pipeline.get_effective_baseline_clauses(user_id, baseline_id)
                    for r in reg_clauses:
                        rid = r.get("clause_id") or r.get("id")
                        if rid in needed_reg_ids:
                            vector_context.append({
                                "id": rid,
                                "text": r.get("text", ""),
                                "type": "regulatory",
                                "doc_id": r.get("doc_id", "REGULATION"),
                                "version": r.get("version_num", 1)
                            })
            except Exception as exc:
                logger.warning(f"Could not supplement clause context from graph: {exc}")

        prompt = self._build_rag_prompt(query, vector_context, graph_context, chat_history)
        
        try:
            response_text = self.llm.predict(prompt)
            # Build structured sources for frontend transparency
            sources = []
            for g in graph_context:
                for relation in g.get("hierarchy", []):
                    sources.append({
                        "source_doc": relation.get("source_doc_id"),
                        "source_title": relation.get("source_title"),
                        "regulatory_id": relation.get("target_doc_id"),
                        "regulatory_title": relation.get("target_title"),
                        "relationship": relation.get("relationship"),
                        "reasoning": relation.get("evidence"),
                    })
                for imp in g.get("impacts", []):
                    sources.append({
                        "policy_id": imp.get("policy_id"),
                        "regulatory_id": imp.get("regulatory_id") or g.get("regulatory_id"),
                        "relationship": imp.get("relationship"),
                        "reasoning": imp.get("reasoning"),
                        "source_doc": imp.get("policy_doc") or imp.get("regulatory_doc") or doc_id
                    })

            return {
                "status": "success",
                "session_id": session_id,
                "answer": response_text,
                "sources": sources[:6],
                "context_used": {
                    "vector_results": len(vector_context),
                    "graph_results": len(graph_context)
                }
            }
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            return {"status": "error", "message": "Failed to generate response."}

    def _get_scoped_vector_context(
        self,
        scoped_docs: List[Dict[str, Any]],
        query: str,
        user_id: Optional[str] = None,
        k: int = 4,
    ) -> List[Dict[str, Any]]:
        """Retrieve and hybrid-rank clauses strictly from explicitly selected documents."""
        if not scoped_docs or not self.version_pipeline or not user_id:
            return []

        vm = self.version_pipeline.get_user_version_manager(user_id)
        is_overview = self._is_document_overview_query(query)

        query_vec = None
        vector_store = self.session_store.vector_store if self.session_store else None
        if vector_store and self.embedder and not is_overview:
            try:
                query_vec = self.embedder.embed_query(query)
            except Exception as exc:
                logger.warning("Scoped query embedding failed; using lexical/structured channels: %s", exc)

        combined: List[Dict[str, Any]] = []
        for spec in scoped_docs:
            doc_id = spec["doc_id"]
            version_num = spec["version"]
            doc_type = spec.get("doc_type", "policy")
            filename = spec.get("filename") or doc_id

            ver = vm.get_version(doc_id, version_num) if version_num is not None else vm.get_active_version(doc_id)
            if not ver or not ver.clauses:
                continue

            if is_overview:
                per_doc_limit = max(2, 8 // max(1, len(scoped_docs)))
                step_clauses = ver.clauses
                count = min(per_doc_limit, len(step_clauses))
                if count == len(step_clauses):
                    chosen = list(step_clauses)
                elif count == 1:
                    chosen = [step_clauses[0]]
                else:
                    indices = [round(i * (len(step_clauses) - 1) / (count - 1)) for i in range(count)]
                    chosen = [step_clauses[idx] for idx in indices]
                for c in chosen:
                    if getattr(c, "text", ""):
                        combined.append({
                            "id": c.clause_id,
                            "text": c.text,
                            "type": doc_type,
                            "doc_id": doc_id,
                            "version": ver.version_num,
                            "section": c.section or "",
                            "source_doc": filename,
                            "_retrieval_score": 1.0,
                        })
                continue

            doc_clauses = [
                {
                    "clause_id": c.clause_id,
                    "stable_clause_id": c.stable_clause_id,
                    "text": c.text,
                    "section": c.section or "",
                    "parent_id": c.parent_id,
                    "doc_id": doc_id,
                    "version": ver.version_num,
                    "type": doc_type,
                    "source_doc": filename,
                }
                for c in ver.clauses
                if (c.text or "").strip()
            ]
            if not doc_clauses:
                continue

            semantic_hits = []
            if vector_store and query_vec is not None:
                try:
                    vs_filter = {
                        "user_id": user_id,
                        "doc_id": doc_id,
                        "version_num": int(ver.version_num),
                    }
                    if hasattr(vector_store, "similarity_search_with_score_by_vector"):
                        scored = vector_store.similarity_search_with_score_by_vector(
                            query_vec, k=max(6, k), filter=vs_filter
                        )
                        for doc_obj, score in scored:
                            meta = getattr(doc_obj, "metadata", {}) or {}
                            if meta.get("doc_id") != doc_id:
                                continue
                            if meta.get("version_num") is not None and int(meta.get("version_num")) != int(ver.version_num):
                                continue
                            semantic_hits.append({
                                "clause_id": meta.get("id"),
                                "doc_id": doc_id,
                                "text": doc_obj.page_content,
                                "distance": float(score),
                            })
                    else:
                        raw_docs = vector_store.similarity_search_by_vector(
                            query_vec, k=max(6, k), filter=vs_filter
                        )
                        for idx, doc_obj in enumerate(raw_docs):
                            meta = getattr(doc_obj, "metadata", {}) or {}
                            if meta.get("doc_id") != doc_id:
                                continue
                            if meta.get("version_num") is not None and int(meta.get("version_num")) != int(ver.version_num):
                                continue
                            semantic_hits.append({
                                "clause_id": meta.get("id"),
                                "doc_id": doc_id,
                                "text": doc_obj.page_content,
                                "distance": min(3.5, 0.3 + 0.15 * idx),
                            })
                except Exception as exc:
                    logger.warning("Scoped vector search failed for %s v%s: %s", doc_id, ver.version_num, exc)

            ranker = HybridCandidateRanker(doc_clauses)
            ranked = ranker.rank(
                query,
                semantic_hits=semantic_hits,
                limit=max(4, k),
                exhaustive=len(doc_clauses) <= 12,
            )
            for item in ranked:
                combined.append({
                    "id": item.get("clause_id") or item.get("id"),
                    "text": item.get("text", ""),
                    "type": doc_type,
                    "doc_id": doc_id,
                    "version": ver.version_num,
                    "section": item.get("section", ""),
                    "source_doc": filename,
                    "_retrieval_score": item.get("_retrieval_score", 0.0),
                    "_retrieval_signals": item.get("_retrieval_signals", {}),
                })

        seen = set()
        deduped = []
        for item in sorted(combined, key=lambda r: -float(r.get("_retrieval_score", 0.0))):
            identity = (
                item.get("type"),
                str(item.get("doc_id") or "").casefold(),
                item.get("version"),
                str(item.get("id") or "").casefold(),
            )
            if identity not in seen:
                seen.add(identity)
                deduped.append(item)
        return deduped[:max(8, k * len(scoped_docs))]

    def _get_vector_context(
        self,
        session_id: str,
        query: str,
        k: int = 4,
        doc_id: str = None,
        user_id: str = None,
        policy_version: int = None,
        baseline_id: str = None
    ) -> List[Dict[str, Any]]:
        results = []

        # Broad document questions often have no useful keyword overlap with
        # individual clauses. Use representative clauses from the exact
        # selected saved version rather than returning an empty context.
        if doc_id and user_id and self._is_document_overview_query(query):
            overview_context = self._representative_policy_context(
                doc_id, policy_version, user_id, self.version_pipeline
            )
            if overview_context:
                return overview_context

        try:
            # 1. Try vector store search if available
            if self.session_store and self.session_store.vector_store and self.embedder:
                query_vec = self.embedder.embed_query(query)
                vector_store = self.session_store.vector_store
                if doc_id and user_id:
                    if not baseline_id:
                        reg = self.registry
                        if not reg:
                            from services.user_document_registry import document_registry as reg
                        active_baseline = reg.get_active_regulatory_baseline(user_id)
                        baseline_id = active_baseline.get("baseline_id") if active_baseline else None
                    policy_filter = {"doc_id": doc_id, "user_id": user_id, "type": "policy"}
                    if policy_version is not None:
                        policy_filter["version_num"] = int(policy_version)
                    vs_results = vector_store.similarity_search_by_vector(query_vec, k=k, filter=policy_filter)
                    if baseline_id:
                        regulatory_filter = {
                            "user_id": user_id,
                            "type": "regulatory",
                            "baseline_id": baseline_id,
                        }
                        vs_results += vector_store.similarity_search_by_vector(query_vec, k=k, filter=regulatory_filter)
                else:
                    vs_results = vector_store.similarity_search_by_vector(
                        query_vec, k=k, filter={"session_id": session_id}
                    )
                for doc in vs_results:
                    results.append({
                        "id": doc.metadata.get("id", "unknown"),
                        "text": doc.page_content,
                        "type": doc.metadata.get("type", "document"),
                        "doc_id": doc.metadata.get("doc_id", doc_id),
                        "version": doc.metadata.get("version_num", policy_version or 1)
                    })
        except Exception as e:
            logger.warning(f"Vector search failed: {e}")

        # 2. Document snapshot fallback / augmentation from saved version files
        if len(results) < 2 and doc_id and user_id:
            try:
                from services.version_pipeline_service import version_pipeline as global_vp
                from services.user_document_registry import document_registry as global_reg
                vp = self.version_pipeline or global_vp
                reg = self.registry or global_reg
                vm = vp.get_user_version_manager(user_id)
                # Snapshot fallback is used only to fill missing vector results.
                # The old any-token substring check appended every loosely
                # related clause and could make unrelated clauses look aligned.
                query_lower = query.casefold()
                query_tokens = {
                    token for token in re.findall(r"[a-z0-9][a-z0-9.-]{2,}", query_lower)
                    if token not in _RAG_STOP_WORDS
                }
                explicit_ids = {
                    match.group(1).strip(".,;:()[]{}").casefold()
                    for match in re.finditer(
                        r"\b(?:clause|regulation|section|policy\s+clause)\s+([A-Za-z0-9_.()/-]+)",
                        query, re.I,
                    )
                }

                def relevance(clause_id, text):
                    cid = str(clause_id or "").casefold()
                    if cid and (cid in explicit_ids or re.search(rf"(?<![A-Za-z0-9]){re.escape(cid)}(?![A-Za-z0-9])", query_lower)):
                        return len(query_tokens) + 100
                    content = {token.casefold() for token in re.findall(r"[a-z0-9][a-z0-9.-]{2,}", text or "")}
                    return len(query_tokens & content)

                fallback_by_type = {"policy": [], "regulatory": []}
                # Load policy clauses
                pol_ver = vm.get_version(doc_id, policy_version) if policy_version else vm.get_active_version(doc_id)
                if pol_ver:
                    for c in pol_ver.clauses:
                        score = relevance(c.clause_id, c.text)
                        if score >= 2:
                            fallback_by_type["policy"].append((score, {
                                "id": c.clause_id,
                                "text": c.text,
                                "type": "policy",
                                "doc_id": doc_id,
                                "version": pol_ver.version_num
                            }))

                # Load baseline regulatory clauses
                base_info, reg_clauses = vp.get_effective_baseline_clauses(user_id, baseline_id)
                for r in reg_clauses:
                    score = relevance(r.get("clause_id"), r.get("text", ""))
                    if score >= 2:
                        fallback_by_type["regulatory"].append((score, {
                            "id": r["clause_id"],
                            "text": r["text"],
                            "type": "regulatory",
                            "doc_id": r.get("doc_id", "REGULATION"),
                            "version": r.get("version_num", 1)
                        }))
                for clause_type in ("policy", "regulatory"):
                    fallback_by_type[clause_type].sort(key=lambda item: item[0], reverse=True)
                    for _, item in fallback_by_type[clause_type][:2]:
                        results.append(item)
            except Exception as e:
                logger.warning(f"Snapshot fallback retrieval warning: {e}")

        # Deduplicate results by ID
        seen = set()
        deduped = []
        for r in results:
            identity = (
                r.get("type"), str(r.get("doc_id") or "").casefold(),
                r.get("version"), str(r.get("id") or "").casefold(),
            )
            if identity not in seen:
                seen.add(identity)
                deduped.append(r)
        return deduped[:8]

    def _get_graph_context(
        self,
        session_id: str,
        vector_context: List[Dict[str, Any]],
        doc_id: str = None,
        user_id: str = None,
        policy_version: int = None,
        baseline_id: str = None,
        query: str = None,
        scoped_docs: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieves connected compliance relationships and pre-computed reasoning
        from Neo4j, bidirectional from both regulatory triggers and policy clauses.
        """
        if scoped_docs is not None:
            scoped_pol_ids = {d["doc_id"] for d in scoped_docs if d.get("doc_type") != "regulatory"}
            scoped_reg_ids = {d["doc_id"] for d in scoped_docs if d.get("doc_type") == "regulatory"}
            # Only return compliance graph edges when BOTH policy and regulatory
            # documents are explicitly in scope; never pull unselected docs.
            if not scoped_pol_ids or not scoped_reg_ids or not user_id or not driver:
                return []
            graph_data = []
            try:
                with driver.session() as s:
                    rows = s.run(f"""
                        MATCH (r:{NODE_REGULATORY})-[e:CONFLICTS_WITH|COMPLIES_WITH|SUPPORTS|IS_REDUNDANT]->(p:{NODE_POLICY})
                        WHERE p.user_id = $user_id AND r.user_id = $user_id AND e.user_id = $user_id
                          AND p.doc_id IN $pol_ids AND r.doc_id IN $reg_ids
                          AND (type(e) <> 'CONFLICTS_WITH' OR e.conflict_evidence_verified = true)
                        RETURN r.id as regulatory_id, p.id as policy_id, type(e) as relationship, e.reasoning as reasoning,
                               p.text as policy_text, r.text as regulatory_text, r.doc_id as regulatory_doc, p.doc_id as policy_doc
                        ORDER BY CASE WHEN type(e) = 'CONFLICTS_WITH' THEN 0 ELSE 1 END
                        LIMIT 15
                    """, {
                        "user_id": user_id,
                        "pol_ids": list(scoped_pol_ids),
                        "reg_ids": list(scoped_reg_ids),
                    }).data()
                for row in rows:
                    imp = {
                        "policy_id": row["policy_id"],
                        "regulatory_id": row["regulatory_id"],
                        "relationship": row["relationship"],
                        "reasoning": row["reasoning"],
                        "policy_doc": row.get("policy_doc"),
                        "regulatory_doc": row.get("regulatory_doc"),
                    }
                    existing_entry = next((g for g in graph_data if g.get("regulatory_id") == row["regulatory_id"]), None)
                    if existing_entry:
                        existing_entry.setdefault("impacts", []).append(imp)
                    else:
                        graph_data.append({"regulatory_id": row["regulatory_id"], "impacts": [imp]})
            except Exception as exc:
                logger.warning("Scoped graph retrieval warning: %s", exc)
            return graph_data

        graph_data = []
        reg_items = [item for item in vector_context if item.get("type") == "regulatory"]
        pol_ids = [item["id"] for item in vector_context if item.get("type") == "policy"]

        # 1. Seeding from regulatory triggers
        for item in reg_items:
            rid = item["id"]
            if doc_id and user_id:
                impacts = self.impact_analyzer._get_direct_impacts_by_doc(
                    doc_id, user_id, rid, policy_version=policy_version, baseline_id=baseline_id,
                    regulatory_doc_id=item.get("doc_id"),
                )
            else:
                impacts = self.impact_analyzer._get_direct_impacts(session_id, rid)
            if impacts:
                graph_data.append({
                    "regulatory_id": rid,
                    "impacts": impacts
                })

        # 2. Seeding from policy clauses
        for pid in pol_ids:
            p_impacts = self.impact_analyzer.get_impacts_for_policy_clause(
                pid, doc_id=doc_id, user_id=user_id,
                policy_version=policy_version, baseline_id=baseline_id
            )
            if p_impacts:
                graph_data.append({
                    "policy_id": pid,
                    "impacts": p_impacts
                })

        # 3. Direct pair relationship retrieval (e.g. when query asks for contradictions or conflicts)
        if doc_id and user_id and driver:
            try:
                where_clauses = ["p.user_id = $user_id", "r.user_id = $user_id", "e.user_id = $user_id", "e.policy_doc_id = $doc_id"]
                params = {"user_id": user_id, "doc_id": doc_id}
                if policy_version:
                    where_clauses.append("e.policy_version_num = $policy_version")
                    params["policy_version"] = policy_version
                if baseline_id:
                    where_clauses.append("e.regulatory_baseline_id = $baseline_id")
                    params["baseline_id"] = baseline_id

                with driver.session() as s:
                    rows = s.run(f"""
                        MATCH (r:{NODE_REGULATORY})-[e:CONFLICTS_WITH|COMPLIES_WITH|SUPPORTS|IS_REDUNDANT]->(p:{NODE_POLICY})
                        WHERE {' AND '.join(where_clauses)}
                          AND (type(e) <> 'CONFLICTS_WITH' OR e.conflict_evidence_verified = true)
                        RETURN r.id as regulatory_id, p.id as policy_id, type(e) as relationship, e.reasoning as reasoning,
                               p.text as policy_text, r.text as regulatory_text, r.doc_id as regulatory_doc, p.doc_id as policy_doc
                        ORDER BY CASE WHEN type(e) = 'CONFLICTS_WITH' THEN 0 ELSE 1 END
                        LIMIT 15
                    """, params).data()

                is_contradiction_query = bool(query and re.search(r"\b(?:contradict\w*|conflict\w*|discrepan\w*|violat\w*)\b", query, re.I))
                for row in rows:
                    if is_contradiction_query and row["relationship"] != "CONFLICTS_WITH":
                        continue
                    imp = {
                        "policy_id": row["policy_id"],
                        "regulatory_id": row["regulatory_id"],
                        "relationship": row["relationship"],
                        "reasoning": row["reasoning"],
                        "policy_doc": row.get("policy_doc") or doc_id,
                        "regulatory_doc": row.get("regulatory_doc"),
                    }
                    existing_entry = next((g for g in graph_data if g.get("regulatory_id") == row["regulatory_id"]), None)
                    if existing_entry:
                        if not any(i.get("policy_id") == imp["policy_id"] and i.get("relationship") == imp["relationship"] for i in existing_entry.get("impacts", [])):
                            existing_entry.setdefault("impacts", []).append(imp)
                    else:
                        graph_data.append({
                            "regulatory_id": row["regulatory_id"],
                            "impacts": [imp]
                        })
            except Exception as exc:
                logger.warning(f"Direct pair graph retrieval error: {exc}")

        # Add document-level regulatory authority and lifecycle references for
        # retrieved regulatory clauses. One bounded query covers all sources.
        if user_id and driver:
            reg_doc_ids = sorted({
                str(item.get("doc_id")) for item in vector_context
                if item.get("type") == "regulatory" and item.get("doc_id")
            })
            if reg_doc_ids:
                try:
                    with driver.session() as graph_session:
                        rows = graph_session.run(
                            "MATCH (d:RegulatoryDocument {scope_key: $scope_key})-[rel]-(other:RegulatoryDocument) "
                            "WHERE d.doc_id IN $doc_ids "
                            "RETURN startNode(rel).title AS source_title, startNode(rel).doc_id AS source_doc_id, "
                            "type(rel) AS relationship, endNode(rel).title AS target_title, "
                            "endNode(rel).doc_id AS target_doc_id, rel.evidence AS evidence",
                            {"scope_key": f"user:{user_id}", "doc_ids": reg_doc_ids},
                        )
                        hierarchy = [row.data() for row in rows]
                    if hierarchy:
                        graph_data.append({"hierarchy": hierarchy})
                except Exception as exc:
                    logger.warning("Regulatory hierarchy lookup failed: %s", exc)

        return graph_data

    def _build_rag_prompt(
        self, 
        query: str, 
        vector_context: List[Dict[str, Any]], 
        graph_context: List[Dict[str, Any]],
        chat_history: List[Dict[str, str]]
    ) -> str:
        """
        Formats retrieved vector text and structured graph relationships into a grounded prompt.
        """
        text_context_str = "\n".join([
            f"- [{'MAIN REGULATORY' if c.get('type') == 'regulatory' else 'POLICY / MASTER CIRCULAR' if c.get('type') == 'policy' else c.get('type', 'doc').upper()} Clause {c.get('id', '')} (Source document ID: {c.get('doc_id', 'unknown')}, v{c.get('version', 1)})]: {(c.get('text', '')[:1000] + '...') if len(c.get('text', '')) > 1000 else c.get('text', '')}"
            for c in vector_context
        ])
        
        graph_context_str = ""
        for g in graph_context:
            for relation in g.get("hierarchy", []):
                graph_context_str += (
                    f"- Regulatory document {relation.get('source_title') or relation.get('source_doc_id')} "
                    f"{relation.get('relationship')} Regulatory document "
                    f"{relation.get('target_title') or relation.get('target_doc_id')}. "
                    f"Source evidence: {(relation.get('evidence') or '')[:500]}\n"
                )
            for impact in g.get("impacts", []):
                rel = impact.get("relationship", "RELATED_TO")
                p_id = impact.get("policy_id", "Policy")
                r_id = impact.get("regulatory_id", g.get("regulatory_id", "Regulation"))
                reasoning = impact.get("reasoning", "")
                graph_context_str += f"- Policy / Master Circular clause {p_id} {rel} Main Regulatory Requirement {r_id}. Rationale: {reasoning}\n"

        history_str = ""
        if chat_history:
            history_str = "\nRecent Conversation (for resolving follow-ups; document evidence must still come from the contexts below):\n" + "\n".join([f"{msg['role']}: {msg['content']}" for msg in chat_history[-CHAT_HISTORY_MAX_MESSAGES:]])

        prompt = f"""
You are Sentra Engine, an expert assistant comparing Policy / Master Circular documents against the selected Main Regulatory Document.
Answer the user's query with rigorous, fact-grounded explanations using strictly the provided context.

DOCUMENT CLAUSE CONTEXT:
{text_context_str if text_context_str else "None available."}

COMPLIANCE KNOWLEDGE GRAPH CONTEXT:
{graph_context_str if graph_context_str else "None available."}
{history_str}

User Query: {query}

Instructions:
1. Base your answer strictly on the Document Clause Context and Compliance Knowledge Graph Context.
1a. Co-retrieval and similar wording are not evidence of a relationship. Report CONFLICTS_WITH, COMPLIES_WITH, SUPPORTS, or IS_REDUNDANT only when that exact relationship is present in the Compliance Knowledge Graph Context for the cited Policy / Master Circular and Main Regulatory Document clause IDs. Never infer a relationship between two regulatory clauses from their proximity in retrieved context.
1b. A clause defining a term is context only, not a standalone obligation. Do not call it a conflict. A conflict requires operative requirements for the same actor and scope that cannot both be followed; if the supplied text does not establish that, say no verified conflict is present.
2. For any affected policy clause, specify:
   - Policy / Master Circular clause number and relevant text
   - Main Regulatory Document requirement and text
   - Classification relationship (COMPLIES_WITH, CONFLICTS_WITH, SUPPORTS, IS_REDUNDANT, DEPENDS_ON)
   - Detailed rationale explaining why and how it is affected
   - Whether impact is direct or an indirect dependency
3. Cite clause IDs explicitly.
4. If the provided context does not contain sufficient facts to answer, explicitly state that rather than assuming or fabricating requirements.
5. For a document overview or summary request, summarize the supplied clauses from the selected document. Do not refuse solely because no graph relationship was retrieved. If only representative clauses are supplied, make clear that the summary is based on those clauses.
"""
        return prompt.strip()
