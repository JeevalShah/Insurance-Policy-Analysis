"""
chat_service.py

Handles conversational RAG queries from the user (/api/chat).
Combines FAISS vector retrieval with pre-computed Neo4j graph context 
to provide highly grounded, hallucination-free answers.
"""

import logging
import re
import time
from typing import Dict, Any, List, Optional, Tuple
from reasoning.graph_store import driver, NODE_REGULATORY, NODE_POLICY

try:
    from services.mode_a_orchestrator import (
        HybridQueryPlanner,
        assess_retrieval_coverage,
        build_mode_a_orchestrated_prompt,
        build_structured_mode_a_response,
        consolidate_scoped_evidence,
        validate_mode_a_orchestration,
    )
except ImportError:
    from backend.services.mode_a_orchestrator import (
        HybridQueryPlanner,
        assess_retrieval_coverage,
        build_mode_a_orchestrated_prompt,
        build_structured_mode_a_response,
        consolidate_scoped_evidence,
        validate_mode_a_orchestration,
    )
from reasoning.impact_analysis import ImpactAnalyzer

try:
    from services.hybrid_retrieval import HybridCandidateRanker
except ImportError:
    from backend.services.hybrid_retrieval import HybridCandidateRanker

try:
    from services.rag_guardrails import (
        ABSTENTION_MESSAGE,
        _BROAD_OVERVIEW_RE,
        assess_answerability,
        build_cross_document_alignment,
        build_structured_comparison_report,
        classify_rag_query,
        expand_clause_context,
        explain_clause_modification,
        is_structural_clause,
        resolve_comparison_intent,
        validate_response_grounding,
    )
except ImportError:
    from backend.services.rag_guardrails import (
        ABSTENTION_MESSAGE,
        _BROAD_OVERVIEW_RE,
        assess_answerability,
        build_cross_document_alignment,
        build_structured_comparison_report,
        classify_rag_query,
        expand_clause_context,
        explain_clause_modification,
        is_structural_clause,
        resolve_comparison_intent,
        validate_response_grounding,
    )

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
        self._mode_a_planner = HybridQueryPlanner()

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
        return f"{previous_user_query}\n{query}"

    @staticmethod
    def _is_document_overview_query(query: str) -> bool:
        """Recognize broad whole-document summary requests, excluding topic-specific summaries."""
        return bool(_BROAD_OVERVIEW_RE.match((query or "").strip()))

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
        """Return a requested same-document version pair (old, new) for explicit comparisons."""
        if not re.search(
            r"\b(?:difference|differences|differ\w*|compare|comparison|changed|changes|between|versus|vs|split|merge|renumber\w*)\b",
            query or "",
            re.IGNORECASE,
        ):
            return None
        from_to = re.search(
            r"\bfrom\s+(?:v|version\s*)\s*(\d+)\s+to\s+(?:v|version\s*)\s*(\d+)\b",
            query or "",
            re.IGNORECASE,
        )
        if from_to:
            return int(from_to.group(1)), int(from_to.group(2))
        versions = [
            int(match.group(1))
            for match in re.finditer(r"\b(?:v|version\s*)\s*(\d+)\b", query or "", re.IGNORECASE)
        ]
        if len(versions) >= 2:
            v_a, v_b = versions[0], versions[1]
            return (min(v_a, v_b), max(v_a, v_b)) if v_a != v_b else (v_a, v_b)
        if len(versions) == 1 and versions[0] > 1 and re.search(r"\b(?:changed|changes|stricter|split|merge|added|deleted)\b", query, re.I):
            return versions[0] - 1, versions[0]
        if not versions and selected_version and selected_version > 1 and re.search(
            r"\b(?:changed|changes|stricter|split|merge)\b", query or "", re.IGNORECASE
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
        query: str = None,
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
                    "context_used": {"version_comparison": True, "version_diff_records": 0, "evidence_strength": "INSUFFICIENT"},
                }

            detection = ChangeDetector().detect_changes(old_version, new_version)
            manifest = detection.manifest
            summary = manifest.summary
            is_cross_document = bool(other_doc_id and other_doc_id != doc_id)
            old_label = old_label or f"v{old_num}"
            new_label = new_label or f"v{new_num}"

            # Separate renumbered-only and metadata-only (preamble/version header) changes from substantive clause modifications
            renumbered_only = []
            substantively_modified = []
            metadata_only_changes = []
            for item in detection.modified_clauses:
                old_c = item["old_clause"]
                new_c = item["new_clause"]
                mod_info = explain_clause_modification(old_c.text, new_c.text, old_c.clause_id, new_c.clause_id)
                enriched = dict(item, **mod_info)
                is_meta_only = (
                    str(old_c.clause_id).casefold() == "preamble"
                    and str(new_c.clause_id).casefold() == "preamble"
                ) or (is_structural_clause(old_c) and is_structural_clause(new_c))
                if is_meta_only:
                    metadata_only_changes.append(enriched)
                elif not mod_info["substantive_change"]:
                    renumbered_only.append(enriched)
                else:
                    substantively_modified.append(enriched)

            if is_cross_document:
                header = f"Document comparison: {old_label} (v{old_num}) → {new_label} (v{new_num})"
                summary_line = (
                    f"The clause matcher found {len(substantively_modified)} modified/differing pairs, "
                    f"{len(renumbered_only)} renumbered-only matches, "
                    f"{summary['added_count']} clauses found only in the second document, "
                    f"{summary['deleted_count']} found only in the first, "
                    f"{summary['split_count']} possible splits, and {summary['merged_count']} possible merges. "
                    f"{summary['unchanged_count']} clauses matched with identical ID and text."
                )
            else:
                header = f"Version comparison: {old_label} (v{old_num}) → {new_label} (v{new_num})"
                summary_line = (
                    f"Detected {len(substantively_modified)} MODIFIED, "
                    f"{summary['added_count']} ADDED, {summary['deleted_count']} DELETED, "
                    f"{summary['split_count']} SPLIT, {summary['merged_count']} MERGED, "
                    f"and {summary['unchanged_count'] + len(renumbered_only)} UNCHANGED clauses "
                    f"(including {len(renumbered_only)} renumbered without content change)."
                    + (
                        f" Excluded {len(metadata_only_changes)} metadata-only preamble/header change(s) from substantive modifications."
                        if metadata_only_changes
                        else ""
                    )
                )

            answer = [header, summary_line]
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

            q_lower = (query or "").casefold()
            focus_splits = bool(re.search(r"\bsplit\w*\b", q_lower))
            focus_merges = bool(re.search(r"\bmerg\w*\b", q_lower))
            focus_stricter = bool(re.search(r"\b(?:stricter|strict|tighter|restrict\w*|relaxed)\b", q_lower))
            focus_added_deleted = bool(re.search(r"\b(?:added|deleted|removed|omitted|inserted)\b", q_lower))
            focus_modified = bool(re.search(r"\b(?:modif\w*|changed|renumber\w*|numerical|value|deadline)\b", q_lower))

            detail_count = 0
            detail_limit = 25
            version_sources = []

            if focus_stricter:
                stricter_items = [m for m in substantively_modified if m.get("stricter_or_relaxed") == "stricter"]
                if stricter_items:
                    answer.append("\nChanges introducing stricter conditions:")
                    for item in stricter_items:
                        old_c = item["old_clause"]
                        new_c = item["new_clause"]
                        answer.append(
                            f"- [MODIFIED — Stricter] Previous Clause {old_c.clause_id} → New Clause {new_c.clause_id}\n"
                            f"  - Previous (v{old_num}): {clip(old_c.text)}\n"
                            f"  - New (v{new_num}): {clip(new_c.text)}\n"
                            f"  - Substantive difference: {item['explanation']}"
                        )
                        detail_count += 1
                else:
                    answer.append("\nNo modified clause clearly introduced stricter numerical thresholds or added restrictive conditions.")

            # Order sections according to query focus so asked change types are never truncated
            sections_order = ["modified", "renumbered", "added", "deleted", "splits", "merges"]
            if focus_splits or focus_merges:
                sections_order = ["splits", "merges", "modified", "renumbered", "added", "deleted"]
            elif focus_added_deleted and not focus_modified:
                sections_order = ["added", "deleted", "modified", "splits", "merges", "renumbered"]

            for sec_name in sections_order:
                if sec_name == "modified" and substantively_modified:
                    answer.append("\nSubstantively modified clauses:")
                    for item in substantively_modified:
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
                            "reasoning": item["explanation"],
                        })
                        if detail_count >= detail_limit:
                            continue
                        pair_label = f"Previous {old_clause.clause_id} → New {new_clause.clause_id}"
                        if similarity is not None:
                            pair_label += f" (similarity {similarity:.2f})"
                        answer.append(
                            f"- [MODIFIED] {pair_label}\n"
                            f"  - Previous ({old_label} v{old_num}): {clip(old_clause.text)}\n"
                            f"  - New ({new_label} v{new_num}): {clip(new_clause.text)}\n"
                            f"  - Substantive difference: {item['explanation']}"
                        )
                        detail_count += 1

                elif sec_name == "renumbered" and renumbered_only:
                    answer.append("\nRenumbered clauses (content unchanged):")
                    for item in renumbered_only:
                        old_clause = item["old_clause"]
                        new_clause = item["new_clause"]
                        version_sources.append({
                            "policy_id": f"{old_clause.clause_id} -> {new_clause.clause_id}",
                            "regulatory_id": f"{new_label} v{new_num}",
                            "relationship": "UNCHANGED",
                            "renumbered": True,
                            "source_doc": old_clause.doc_id,
                            "target_doc": new_clause.doc_id,
                            "source_version": old_num,
                            "target_version": new_num,
                            "reasoning": item["explanation"],
                        })
                        if detail_count >= detail_limit:
                            continue
                        answer.append(
                            f"- [UNCHANGED — Renumbered] Previous {old_clause.clause_id} → New {new_clause.clause_id}\n"
                            f"  - Evidence: Identical wording preserved ({clip(new_clause.text, 300)})"
                        )
                        detail_count += 1

                elif sec_name == "added" and detection.added_clauses:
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
                        answer.append(f"- [ADDED] New Clause {clause.clause_id} ({new_label} v{new_num}): {clip(clause.text)}")
                        detail_count += 1

                elif sec_name == "deleted" and detection.deleted_clauses:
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
                        answer.append(f"- [DELETED] Previous Clause {clause.clause_id} ({old_label} v{old_num}): {clip(clause.text)}")
                        detail_count += 1

                elif sec_name in ("splits", "merges"):
                    event_name, label_name, events = (
                        ("Split clauses", "SPLIT", manifest.splits)
                        if sec_name == "splits"
                        else ("Merged clauses", "MERGED", manifest.merges)
                    )
                    if events:
                        old_map = {c.clause_id: c.text for c in old_version.clauses}
                        new_map = {c.clause_id: c.text for c in new_version.clauses}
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
                            src_snippets = " | ".join(f"{cid}: {clip(old_map.get(cid, ''), 250)}" for cid in event.source_clause_ids)
                            tgt_snippets = " | ".join(f"{cid}: {clip(new_map.get(cid, ''), 250)}" for cid in event.target_clause_ids)
                            answer.append(
                                f"- [{label_name}] Previous {', '.join(event.source_clause_ids)} → New {', '.join(event.target_clause_ids)}\n"
                                f"  - Previous (v{old_num}): {src_snippets}\n"
                                f"  - New (v{new_num}): {tgt_snippets}"
                                + (f"\n  - Evidence: {event.notes}" if event.notes else "")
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
                answer.append(f"\nShowing the first {detail_limit} change details; the counts above cover the full comparison.")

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

            unchanged_ids = list(manifest.unchanged) + [item["new_clause"].clause_id for item in renumbered_only]
            substantive_modified_ids = [item["new_clause"].clause_id for item in substantively_modified]

            old_text_map = {c.clause_id: c.text for c in old_version.clauses}
            new_text_map = {c.clause_id: c.text for c in new_version.clauses}
            version_report = {
                "old_label": old_label,
                "new_label": new_label,
                "old_version": old_num,
                "new_version": new_num,
                "is_cross_document": is_cross_document,
                "summary": summary_line,
                "counts": {
                    "modified": len(substantively_modified),
                    "added": len(detection.added_clauses),
                    "deleted": len(detection.deleted_clauses),
                    "unchanged": len(detection.unchanged_clauses) + len(renumbered_only),
                    "renumbered_unchanged": len(renumbered_only),
                    "split": len(manifest.splits),
                    "merged": len(manifest.merges),
                    "ambiguous": summary["ambiguous_count"],
                    "metadata_only": len(metadata_only_changes),
                },
                "modified_items": [
                    {
                        "old_clause_id": item["old_clause"].clause_id,
                        "new_clause_id": item["new_clause"].clause_id,
                        "old_text": clip(item["old_clause"].text, 1200),
                        "new_text": clip(item["new_clause"].text, 1200),
                        "explanation": item.get("explanation", ""),
                        "stricter_or_relaxed": item.get("stricter_or_relaxed", "modified"),
                        "renumbered": item["old_clause"].clause_id != item["new_clause"].clause_id,
                        "similarity": round(float(item.get("similarity", 0.0)), 3) if item.get("similarity") is not None else None,
                    }
                    for item in substantively_modified
                ],
                "added_items": [
                    {"clause_id": c.clause_id, "text": clip(c.text, 900)}
                    for c in detection.added_clauses
                ],
                "deleted_items": [
                    {"clause_id": c.clause_id, "text": clip(c.text, 900)}
                    for c in detection.deleted_clauses
                ],
                "split_items": [
                    {
                        "source_ids": list(ev.source_clause_ids),
                        "target_ids": list(ev.target_clause_ids),
                        "previous_snippets": [{"clause_id": cid, "text": clip(old_text_map.get(cid, ""), 500)} for cid in ev.source_clause_ids],
                        "new_snippets": [{"clause_id": cid, "text": clip(new_text_map.get(cid, ""), 500)} for cid in ev.target_clause_ids],
                        "notes": ev.notes or "",
                    }
                    for ev in manifest.splits
                ],
                "merged_items": [
                    {
                        "source_ids": list(ev.source_clause_ids),
                        "target_ids": list(ev.target_clause_ids),
                        "previous_snippets": [{"clause_id": cid, "text": clip(old_text_map.get(cid, ""), 500)} for cid in ev.source_clause_ids],
                        "new_snippets": [{"clause_id": cid, "text": clip(new_text_map.get(cid, ""), 500)} for cid in ev.target_clause_ids],
                        "notes": ev.notes or "",
                    }
                    for ev in manifest.merges
                ],
                "renumbered_items": [
                    {
                        "old_clause_id": item["old_clause"].clause_id,
                        "new_clause_id": item["new_clause"].clause_id,
                        "text": clip(item["new_clause"].text, 500),
                    }
                    for item in renumbered_only
                ],
                "unchanged_items": [
                    {"clause_id": c.clause_id, "text": clip(c.text, 350)}
                    for c in detection.unchanged_clauses
                ],
                "metadata_only_items": [
                    {
                        "old_clause_id": item["old_clause"].clause_id,
                        "new_clause_id": item["new_clause"].clause_id,
                        "note": "Document preamble or header metadata difference (excluded from substantive clause changes).",
                    }
                    for item in metadata_only_changes
                ],
            }

            return {
                "status": "success",
                "answer": "\n".join(answer),
                "sources": version_sources[:20],
                "context_used": {
                    "mode": "mode_c_inter_version",
                    "evidence_strength": "AMBIGUOUS" if manifest.ambiguous else "STRONG",
                    "version_comparison": True,
                    "cross_document_comparison": is_cross_document,
                    "old_version_clauses": old_version.clause_count,
                    "new_version_clauses": new_version.clause_count,
                    "version_diff_records": len(manifest.records),
                    "version_report": version_report,
                    "version_labels": {
                        "UNCHANGED": unchanged_ids,
                        "MODIFIED": substantive_modified_ids,
                        "RENUMBERED_UNCHANGED": [
                            {"old": item["old_clause"].clause_id, "new": item["new_clause"].clause_id}
                            for item in renumbered_only
                        ],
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
                "context_used": {"version_comparison": True, "version_diff_records": 0, "evidence_strength": "INSUFFICIENT"},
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
                role = entry.get("role") if isinstance(entry, dict) else None
                resolved.append({
                    "doc_id": canonical_id,
                    "version": resolved_version,
                    "doc_type": doc_type,
                    "filename": version_filename,
                    "title": title,
                    **({"role": str(role).strip().lower()} if role else {}),
                })
        return resolved, None

    @staticmethod
    def _order_version_pair_specs(specs: List[Dict[str, Any]], query: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Determine (old_spec, new_spec) using explicit roles, explicit 'from vX to vY', or version order."""
        a, b = specs[0], specs[1]
        old_roles = {"old", "previous", "prev", "base", "baseline"}
        new_roles = {"new", "current", "target", "updated", "latest"}
        if a.get("role") in old_roles or b.get("role") in new_roles:
            return a, b
        if b.get("role") in old_roles or a.get("role") in new_roles:
            return b, a
        from_to = re.search(
            r"\bfrom\s+(?:v|version\s*)\s*(\d+)\s+to\s+(?:v|version\s*)\s*(\d+)\b",
            query or "",
            re.IGNORECASE,
        )
        if from_to:
            v_old, v_new = int(from_to.group(1)), int(from_to.group(2))
            if a["version"] == v_old and b["version"] == v_new:
                return a, b
            if b["version"] == v_old and a["version"] == v_new:
                return b, a
        ordered = sorted([a, b], key=lambda d: d["version"])
        return ordered[0], ordered[1]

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
            query_info = classify_rag_query(query, resolved_selected_docs=resolved_selected_docs)

            if query_info["clarification_needed"]:
                return {
                    "status": "success",
                    "session_id": session_id,
                    "answer": query_info["clarification_message"],
                    "sources": [],
                    "context_used": {
                        "mode": query_info["mode"],
                        "clarification_requested": True,
                        "evidence_strength": "AMBIGUOUS",
                        "explicit_selection": True,
                        "selected_documents": [
                            {"doc_id": d["doc_id"], "version": d["version"], "filename": d["filename"]}
                            for d in resolved_selected_docs
                        ],
                    },
                }

            # Mode C: Explicit two-version selection for the same document -> version comparison workflow
            if len(unique_doc_ids) == 1 and len(resolved_selected_docs) == 2:
                first_spec, second_spec = self._order_version_pair_specs(resolved_selected_docs, query)
                return self._compare_document_versions(
                    first_spec["doc_id"],
                    user_id,
                    first_spec["version"],
                    second_spec["version"],
                    old_label=first_spec["filename"],
                    new_label=second_spec["filename"],
                    query=query,
                )

            # Mode B: Explicit two-document formal comparison / compliance check
            if query_info.get("mode") == "mode_b_inter_doc" and len(resolved_selected_docs) == 2 and len(unique_doc_ids) == 2:
                return self._compare_inter_documents(
                    resolved_selected_docs,
                    session_id=session_id,
                    query=query,
                    chat_history=chat_history,
                    user_id=user_id,
                    query_info=query_info,
                )

            # Mode A (single-document or multi-document QA/synthesis): Scoped RAG strictly over explicitly selected documents
            return self._answer_scoped_rag(
                resolved_selected_docs,
                session_id=session_id,
                query=query,
                chat_history=chat_history,
                user_id=user_id,
                query_info=query_info,
            )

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
            r"\b(?:difference|differences|diff|differ\w*|compare|comparison|changed|changes|"
            r"between|versus|vs\.?|same\s+coverage|broader|narrower|contradict\w*|missing|"
            r"inconsisten\w*|equivalent)\b",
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
                specs = [
                    {
                        "doc_id": first_doc["doc_id"],
                        "version": first_version,
                        "doc_type": first_doc.get("doc_type", "policy"),
                        "filename": first_label,
                        "title": first_doc.get("title") or first_label,
                    },
                    {
                        "doc_id": second_doc["doc_id"],
                        "version": second_version,
                        "doc_type": second_doc.get("doc_type", "policy"),
                        "filename": second_label,
                        "title": second_doc.get("title") or second_label,
                    },
                ]
                q_info = classify_rag_query(query, resolved_selected_docs=specs)
                return self._compare_inter_documents(
                    specs,
                    session_id=session_id,
                    query=query,
                    chat_history=chat_history,
                    user_id=user_id,
                    query_info=q_info,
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
            return self._compare_document_versions(doc_id, user_id, *version_pair, query=query)

        if doc_id and not session_id:
            session_id = f"session_{user_id or 'default'}_{doc_id}"

        if policy_version is None and doc_id and user_id and self.version_pipeline:
            active_version = self.version_pipeline.get_user_version_manager(user_id).get_active_version(doc_id)
            if active_version:
                policy_version = active_version.version_num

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
        legacy_q_info = classify_rag_query(query, doc_id=doc_id, has_version_pair=bool(version_pair))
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

        all_clauses_by_key: Dict[Tuple[str, int], List[Any]] = {}
        if doc_id and user_id and self.version_pipeline:
            try:
                vm = self.version_pipeline.get_user_version_manager(user_id)
                p_ver = vm.get_version(doc_id, policy_version) if policy_version else vm.get_active_version(doc_id)
                if p_ver:
                    all_clauses_by_key[(doc_id, p_ver.version_num)] = list(p_ver.clauses)
                    if needed_pol_ids:
                        for c in p_ver.clauses:
                            if c.clause_id in needed_pol_ids:
                                vector_context.append({
                                    "id": c.clause_id,
                                    "text": c.text,
                                    "type": "policy",
                                    "doc_id": doc_id,
                                    "version": p_ver.version_num
                                })
                if needed_reg_ids:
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

        if legacy_q_info.get("clarification_needed"):
            return {
                "status": "success",
                "session_id": session_id,
                "answer": legacy_q_info["clarification_message"],
                "sources": [],
                "context_used": {
                    "vector_results": len(vector_context),
                    "graph_results": len(graph_context),
                    "clarification_requested": True,
                    "evidence_strength": "AMBIGUOUS",
                },
            }

        answerability = assess_answerability(
            query,
            legacy_q_info,
            vector_context,
            all_doc_clauses_by_key=all_clauses_by_key or None,
        )
        if not answerability["answerable"] and not graph_context:
            return {
                "status": "success",
                "session_id": session_id,
                "answer": answerability.get("abstention_answer", ABSTENTION_MESSAGE),
                "sources": [],
                "context_used": {
                    "vector_results": len(vector_context),
                    "graph_results": len(graph_context),
                    "evidence_strength": "INSUFFICIENT",
                    "abstained": True,
                    "abstention_reason": answerability.get("reason"),
                },
            }

        prompt = self._build_rag_prompt(query, vector_context, graph_context, chat_history)
        
        try:
            response_text = self.llm.predict(prompt)
            validation = validate_response_grounding(
                response_text,
                vector_context,
                all_valid_clause_ids=[
                    cid
                    for clauses in all_clauses_by_key.values()
                    for cid in [getattr(c, "clause_id", None) for c in clauses]
                    if cid
                ],
            )
            response_text = validation["answer"]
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
                    "graph_results": len(graph_context),
                    "evidence_strength": validation.get("evidence_strength") or answerability.get("evidence_strength"),
                }
            }
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            return {"status": "error", "message": "Failed to generate response."}

    @staticmethod
    def _clause_excerpt_answer(clauses, intro):
        """Return cited source wording when an answer cannot be generated."""
        excerpts = []
        seen = set()
        for clause in clauses:
            key = (clause.get("doc_id"), clause.get("version"))
            snippet = " ".join((clause.get("text") or "").split())
            if not snippet or key in seen:
                continue
            seen.add(key)
            name = clause.get("source_doc") or clause.get("doc_id")
            if clause.get("version") is not None:
                name = f"{name} v{clause['version']}"
            excerpts.append(f"- **{name}, Clause {clause.get('id')}** — {snippet[:400]}{'…' if len(snippet) > 400 else ''}")
            if len(excerpts) == 4:
                break
        return intro + "\n\n" + "\n".join(excerpts) if excerpts else ABSTENTION_MESSAGE

    def _answer_scoped_rag(
        self,
        scoped_docs: List[Dict[str, Any]],
        session_id: str,
        query: str,
        chat_history: List[Dict[str, str]],
        user_id: Optional[str],
        query_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Mode A (single-document and multi-document QA/synthesis) with hybrid orchestration and guardrails."""
        total_start = time.perf_counter()
        llm_calls = 0
        embedding_calls = 0
        retrieval_ops = 0
        adaptive_expanded = False

        try:
            plan = self._mode_a_planner.plan(
                query,
                scoped_docs=scoped_docs,
                query_info=query_info,
                llm_client=self.llm,
                allow_llm=True,
            )
        except Exception as exc:
            logger.warning("Mode A hybrid planner failed; using deterministic fallback: %s", exc)
            is_single = len({d["doc_id"] for d in scoped_docs}) == 1
            plan = {
                "intent": "FACTUAL",
                "answer_type": "DIRECT_ANSWER",
                "response_depth": "standard",
                "document_scope": "single_document" if is_single else "multi_document",
                "requires_clarification": False,
                "confidence": 0.5,
                "sub_questions": [query],
                "planner_used_llm": False,
                "needs_graph_context": not is_single,
                "planner_ms": 0.0,
            }

        if plan.get("planner_used_llm"):
            llm_calls += 1

        if plan.get("requires_clarification") and plan.get("intent") == "AMBIGUOUS":
            clar_msg = query_info.get("clarification_message") or (
                "Your question is ambiguous across the selected document(s). "
                "Please clarify which provision, topic, or comparison you want."
            )
            return {
                "status": "success",
                "session_id": session_id,
                "answer": clar_msg,
                "sources": [],
                "context_used": {
                    "mode": query_info.get("mode", "mode_a_single_doc"),
                    "clarification_requested": True,
                    "explicit_selection": True,
                    "orchestration_plan": plan,
                    "selected_documents": [
                        {"doc_id": d["doc_id"], "version": d["version"], "filename": d["filename"]}
                        for d in scoped_docs
                    ],
                },
            }

        retrieval_start = time.perf_counter()
        retrieval_query = self._retrieval_query_with_history(query, chat_history)
        if plan.get("response_depth") == "comprehensive" or query_info.get("is_topic_summary"):
            per_doc_k = 8
        elif plan.get("response_depth") == "concise" and len(scoped_docs) == 1:
            per_doc_k = 5
        else:
            per_doc_k = 6

        vector_context, all_clauses_by_key, query_vec = self._get_scoped_vector_context(
            scoped_docs,
            retrieval_query,
            user_id=user_id,
            k=per_doc_k,
            return_clause_map=True,
            return_query_vec=True,
            sub_questions=plan.get("sub_questions"),
        )
        retrieval_ops += 1
        if query_vec is not None:
            embedding_calls += 1

        # Adaptive bounded expansion: reuse exact same query_vec (zero extra embedding cost)
        coverage_check = assess_retrieval_coverage(retrieval_query, plan, vector_context, scoped_docs)
        if coverage_check.get("should_expand") and not query_info.get("is_broad_overview"):
            expanded_k = min(12, per_doc_k + 4)
            vector_context, all_clauses_by_key = self._get_scoped_vector_context(
                scoped_docs,
                retrieval_query,
                user_id=user_id,
                k=expanded_k,
                return_clause_map=True,
                precomputed_query_vec=query_vec,
                sub_questions=plan.get("sub_questions"),
            )
            retrieval_ops += 1
            adaptive_expanded = True

        # Expand retrieved clauses with parent headings, neighbours, cross-references, and definitions
        if not query_info.get("is_broad_overview") and vector_context:
            vector_context = expand_clause_context(
                vector_context,
                all_clauses_by_key,
                max_total=max(10, per_doc_k * max(1, min(3, len(scoped_docs))) + 4),
            )

        # Avoid Neo4j round-trip unless both policy & regulatory docs are in scope AND regulatory intent detected
        graph_context: List[Dict[str, Any]] = []
        if plan.get("needs_graph_context"):
            graph_context = self._get_graph_context(
                session_id,
                vector_context,
                user_id=user_id,
                query=query,
                scoped_docs=scoped_docs,
            )

        consolidation = consolidate_scoped_evidence(
            vector_context, scoped_docs, query, plan=plan,
            is_broad_overview=query_info.get("is_broad_overview", False),
        )
        retrieval_ms = round((time.perf_counter() - retrieval_start) * 1000.0, 2)

        answerability = assess_answerability(
            retrieval_query,
            {**query_info, "is_multipart": plan.get("intent") == "MULTI_PART"},
            vector_context,
            scoped_docs=scoped_docs,
            all_doc_clauses_by_key=all_clauses_by_key,
        )
        if not answerability["answerable"]:
            total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
            return {
                "status": "success",
                "session_id": session_id,
                "answer": answerability.get("abstention_answer", ABSTENTION_MESSAGE),
                "sources": [],
                "context_used": {
                    "mode": query_info.get("mode", "mode_a_single_doc"),
                    "vector_results": len(vector_context),
                    "graph_results": len(graph_context),
                    "explicit_selection": True,
                    "evidence_strength": "INSUFFICIENT",
                    "abstained": True,
                    "abstention_reason": answerability.get("reason"),
                    "orchestration_plan": plan,
                    "orchestration_metrics": {
                        "total_ms": total_ms,
                        "planner_ms": plan.get("planner_ms", 0.0),
                        "retrieval_ms": retrieval_ms,
                        "generation_ms": 0.0,
                        "validation_ms": 0.0,
                        "llm_calls": llm_calls,
                        "embedding_calls": embedding_calls,
                        "retrieval_ops": retrieval_ops,
                        "adaptive_expanded": adaptive_expanded,
                        "retrieved_clauses_count": len(vector_context),
                        "consolidated_evidence_count": len(consolidation.get("evidence_items", [])),
                        "evidence_classification_ms": consolidation.get("evidence_classification_ms", 0.0),
                        "context_chars": consolidation.get("context_chars", 0),
                    },
                    "selected_documents": [
                        {"doc_id": d["doc_id"], "version": d["version"], "filename": d["filename"]}
                        for d in scoped_docs
                    ],
                    "retrieved_clauses": [],
                },
            }

        is_single_doc = len({d["doc_id"] for d in scoped_docs}) == 1
        try:
            prompt = build_mode_a_orchestrated_prompt(
                query=query,
                plan=plan,
                scoped_docs=scoped_docs,
                consolidation=consolidation,
                graph_context=graph_context,
                chat_history=chat_history,
            )
        except Exception as exc:
            logger.warning("Orchestrated prompt build failed; falling back to legacy Mode A prompt: %s", exc)
            if is_single_doc:
                prompt = self._build_single_doc_prompt(
                    query, scoped_docs[0], vector_context, chat_history, is_overview=query_info.get("is_broad_overview", False)
                )
            else:
                prompt = self._build_rag_prompt(query, vector_context, graph_context, chat_history)

        gen_start = time.perf_counter()
        llm_calls += 1
        try:
            response_text = self.llm.predict(prompt)
        except Exception as exc:
            logger.warning("Scoped answer generation failed: %s", exc)
            response_text = ""
        excerpt_fallback = not (response_text or "").strip() or response_text.strip().startswith(ABSTENTION_MESSAGE)
        if excerpt_fallback:
            evidence_items = consolidation.get("direct_display_items", []) + consolidation.get("related_display_items", [])
            clauses = [item["primary"] for item in evidence_items]
            if query_info.get("is_broad_overview"):
                clauses.sort(key=is_structural_clause)
            response_text = self._clause_excerpt_answer(
                clauses,
                "I couldn't produce a complete answer. These are the relevant passages I found.",
            )
        generation_ms = round((time.perf_counter() - gen_start) * 1000.0, 2)

        val_start = time.perf_counter()
        all_valid_ids = [
            getattr(c, "clause_id", None) or (c.get("clause_id") if isinstance(c, dict) else None)
            for clauses in all_clauses_by_key.values()
            for c in clauses
        ]
        validation = validate_response_grounding(
            response_text,
            vector_context,
            scoped_docs=scoped_docs,
            all_valid_clause_ids=all_valid_ids,
        )
        orch_val = validate_mode_a_orchestration(
            validation["answer"],
            plan=plan,
            consolidation=consolidation,
            base_validation=validation,
        )
        response_text = orch_val["answer"]
        final_strength = validation.get("evidence_strength") or answerability.get("evidence_strength", "STRONG")
        if (excerpt_fallback or orch_val.get("uncovered_sub_questions")) and final_strength == "STRONG":
            final_strength = "PARTIAL"
        validation_ms = round((time.perf_counter() - val_start) * 1000.0, 2)
        total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)

        metrics = {
            "total_ms": total_ms,
            "planner_ms": plan.get("planner_ms", 0.0),
            "retrieval_ms": retrieval_ms,
            "generation_ms": generation_ms,
            "validation_ms": validation_ms,
            "evidence_classification_ms": consolidation.get("evidence_classification_ms", 0.0),
            "llm_calls": llm_calls,
            "embedding_calls": embedding_calls,
            "retrieval_ops": retrieval_ops,
            "adaptive_expanded": adaptive_expanded,
            "retrieved_clauses_count": len(vector_context),
            "consolidated_evidence_count": len(consolidation.get("evidence_items", [])),
            "context_chars": consolidation.get("context_chars", 0),
        }

        limitations_text = (
            answerability.get("reason")
            if (final_strength in ("PARTIAL", "INSUFFICIENT") or not validation.get("valid", True))
            else None
        )
        structured_answer = build_structured_mode_a_response(
            answer_text=response_text,
            plan=plan,
            consolidation=consolidation,
            vector_context=vector_context,
            limitations=limitations_text,
            metrics=metrics,
        )

        # Build concise grounded sources prioritized from direct supporting display evidence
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
            display_pool = structured_answer.get("supporting_evidence") or structured_answer.get("related_evidence") or []
            for ev in display_pool[:10]:
                sources.append({
                    "policy_id": f"{ev.get('source_doc') or ev.get('doc_id')} v{ev.get('version', 1)} :: Clause {ev.get('clause_id')}",
                    "regulatory_id": ev.get("doc_id"),
                    "relationship": ev.get("classification") or "DIRECT_SUPPORT",
                    "reasoning": ev.get("excerpt") or "",
                    "source_doc": ev.get("source_doc") or ev.get("doc_id"),
                    "doc_id": ev.get("doc_id"),
                    "version": ev.get("version", 1),
                    "clause_id": ev.get("clause_id"),
                    "section": ev.get("section", ""),
                })

        # Order retrieved_clauses cleanly with direct/generation evidence first while preserving full recall
        cls_by_key = {}
        for item in consolidation.get("generation_evidence") or []:
            lbl = item.get("classification")
            for src in item.get("sources") or []:
                cls_by_key[(src.get("doc_id"), src.get("version"), str(src.get("clause_id") or "").casefold())] = lbl

        ordered_retrieved = sorted(
            vector_context,
            key=lambda c: (
                0 if cls_by_key.get((c.get("doc_id"), c.get("version", 1), str(c.get("id") or "").casefold())) in ("CONTRADICTORY", "DIRECT_SUPPORT")
                else 1 if cls_by_key.get((c.get("doc_id"), c.get("version", 1), str(c.get("id") or "").casefold())) == "RELATED_CONTEXT"
                else 2
            ),
        )

        return {
            "status": "success",
            "session_id": session_id,
            "answer": response_text,
            "sources": sources[:10],
            "context_used": {
                "mode": query_info.get("mode", "mode_a_single_doc" if is_single_doc else "mode_a_multi_doc"),
                "evidence_strength": final_strength,
                "grounding_valid": validation.get("valid", True),
                "ungrounded_citations": validation.get("ungrounded_citations", []),
                "ungrounded_numbers": validation.get("ungrounded_numbers", []),
                "orchestration_plan": plan,
                "orchestration_metrics": metrics,
                "structured_answer": structured_answer,
                "vector_results": len(vector_context),
                "graph_results": len(graph_context),
                "explicit_selection": True,
                "selected_documents": [
                    {"doc_id": d["doc_id"], "version": d["version"], "filename": d["filename"]}
                    for d in scoped_docs
                ],
                "retrieved_clauses": [
                    {
                        "id": c.get("id"),
                        "doc_id": c.get("doc_id"),
                        "version": c.get("version"),
                        "type": c.get("type"),
                        "source_doc": c.get("source_doc"),
                        "section": c.get("section", ""),
                        "classification": cls_by_key.get((c.get("doc_id"), c.get("version", 1), str(c.get("id") or "").casefold()), "IRRELEVANT"),
                    }
                    for c in ordered_retrieved
                ],
            },
        }

    def _compare_inter_documents(
        self,
        scoped_docs: List[Dict[str, Any]],
        session_id: str,
        query: str,
        chat_history: List[Dict[str, str]],
        user_id: Optional[str],
        query_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Mode B: Grounded inter-document comparison maintaining strict document isolation."""
        from services.hybrid_retrieval import _tokens
        from services.rag_guardrails import _GENERIC_INSURANCE_TERMS

        doc_a, doc_b = scoped_docs[0], scoped_docs[1]
        q_toks = set(_tokens(query, include_numbers=True))
        doc_identity_text = " ".join(
            str(d.get(k) or "")
            for d in (doc_a, doc_b)
            for k in ("doc_id", "filename", "title")
        )
        doc_identity_toks = set(_tokens(doc_identity_text, include_numbers=False))
        # Also include common domain labels from document type / first clause header
        for d in (doc_a, doc_b):
            for w in (
                "motor", "health", "travel", "accident", "starcare", "irdai",
                "master", "regulation", "regulations", "pair", "version", "v1", "v2",
            ):
                doc_identity_toks.add(w)
        topic_toks = {
            t for t in q_toks
            if t not in _GENERIC_INSURANCE_TERMS and t not in doc_identity_toks and not t.isdigit()
        }
        is_broad_comparison = len(topic_toks) == 0

        retrieval_query = self._retrieval_query_with_history(query, chat_history)
        per_doc_k = 150 if is_broad_comparison else 8

        vector_context, all_clauses_by_key = self._get_scoped_vector_context(
            scoped_docs,
            retrieval_query,
            user_id=user_id,
            k=per_doc_k,
            return_clause_map=True,
            include_all_operative=is_broad_comparison,
        )

        clauses_a = [c for c in vector_context if str(c.get("doc_id")) == str(doc_a["doc_id"])]
        clauses_b = [c for c in vector_context if str(c.get("doc_id")) == str(doc_b["doc_id"])]

        def _full_clauses_for(doc_spec: Dict[str, Any]) -> List[Any]:
            target_did = str(doc_spec.get("doc_id") or "")
            target_ver = doc_spec.get("version")
            if (target_did, target_ver) in all_clauses_by_key:
                return all_clauses_by_key[(target_did, target_ver)]
            for (did, _ver), clist in all_clauses_by_key.items():
                if str(did) == target_did:
                    return clist
            return []

        all_clauses_a = _full_clauses_for(doc_a)
        all_clauses_b = _full_clauses_for(doc_b)

        alignment = build_cross_document_alignment(
            clauses_a,
            clauses_b,
            doc_a_meta=doc_a,
            doc_b_meta=doc_b,
            all_clauses_a=all_clauses_a if all_clauses_a else None,
            all_clauses_b=all_clauses_b if all_clauses_b else None,
            retrieved_a_count=len(clauses_a),
            retrieved_b_count=len(clauses_b),
            query=query,
            max_clauses_per_doc=150,
            is_broad_comparison=is_broad_comparison,
        )

        dir_info = alignment.get("direction_info") or {}
        if dir_info.get("clarification_needed"):
            return {
                "status": "success",
                "session_id": session_id,
                "answer": dir_info["clarification_message"],
                "sources": [],
                "context_used": {
                    "mode": "mode_b_inter_doc",
                    "cross_document_comparison": True,
                    "clarification_requested": True,
                    "evidence_strength": "AMBIGUOUS",
                    "explicit_selection": True,
                    "comparison_direction": dir_info,
                    "selected_documents": [
                        {"doc_id": d["doc_id"], "version": d["version"], "filename": d["filename"]}
                        for d in scoped_docs
                    ],
                },
            }

        # Ensure any counterpart clauses discovered during verification are present in vector_context
        existing_ctx_keys = {
            (str(c.get("doc_id") or "").casefold(), str(c.get("id") or "").casefold())
            for c in vector_context
        }
        for pair in alignment.get("aligned_pairs", []):
            for side in (pair["clause_a"], pair["clause_b"]):
                key = (str(side.get("doc_id") or "").casefold(), str(side.get("id") or "").casefold())
                if key not in existing_ctx_keys:
                    existing_ctx_keys.add(key)
                    added = dict(side)
                    added.setdefault("_retrieval_score", 0.5)
                    added["_context_role"] = "counterpart_verified"
                    vector_context.append(added)

        # Targeted context expansion within each document's own clauses for narrow queries
        if vector_context and not is_broad_comparison:
            vector_context = expand_clause_context(vector_context, all_clauses_by_key, max_total=24)

        graph_context = self._get_graph_context(
            session_id,
            vector_context,
            user_id=user_id,
            query=query,
            scoped_docs=scoped_docs,
        )
        comparison_report = build_structured_comparison_report(
            alignment,
            doc_a_meta=doc_a,
            doc_b_meta=doc_b,
            graph_context=graph_context,
        )

        answerability = assess_answerability(
            query,
            query_info,
            vector_context,
            scoped_docs=scoped_docs,
            all_doc_clauses_by_key=all_clauses_by_key,
            alignment=alignment,
        )
        if not answerability["answerable"]:
            return {
                "status": "success",
                "session_id": session_id,
                "answer": answerability.get("abstention_answer", ABSTENTION_MESSAGE),
                "sources": [],
                "context_used": {
                    "mode": "mode_b_inter_doc",
                    "cross_document_comparison": True,
                    "vector_results": len(vector_context),
                    "graph_results": len(graph_context),
                    "explicit_selection": True,
                    "evidence_strength": "INSUFFICIENT",
                    "abstained": True,
                    "abstention_reason": answerability.get("reason"),
                    "comparison_coverage": alignment.get("coverage"),
                    "comparison_results": alignment.get("comparison_results", []),
                    "comparison_report": comparison_report,
                    "comparison_direction": dir_info,
                    "selected_documents": [
                        {"doc_id": d["doc_id"], "version": d["version"], "filename": d["filename"]}
                        for d in scoped_docs
                    ],
                    "retrieved_clauses": [],
                },
            }

        prompt = self._build_inter_doc_prompt(
            query, doc_a, doc_b, alignment, vector_context, graph_context, chat_history, answerability,
            comparison_report=comparison_report,
        )
        try:
            response_text = self.llm.predict(prompt)
        except Exception as exc:
            logger.warning("Comparison answer generation failed: %s", exc)
            response_text = ""
        excerpt_fallback = not (response_text or "").strip() or response_text.strip().startswith(ABSTENTION_MESSAGE)
        if excerpt_fallback:
            response_text = self._clause_excerpt_answer(
                vector_context,
                comparison_report.get("conclusion") or "These are the relevant passages I found.",
            )

        # Validate citations/numbers against all evaluated clauses (not just top-k prompt snippets)
        validation_context = list(vector_context)
        val_seen = {
            (str(c.get("doc_id") or "").casefold(), str(c.get("id") or "").casefold())
            for c in validation_context
        }
        for eval_item in (alignment.get("evaluated_clauses_a", []) + alignment.get("evaluated_clauses_b", [])):
            vkey = (str(eval_item.get("doc_id") or "").casefold(), str(eval_item.get("id") or "").casefold())
            if vkey not in val_seen:
                val_seen.add(vkey)
                validation_context.append(eval_item)

        all_valid_ids = [
            getattr(c, "clause_id", None) or (c.get("clause_id") if isinstance(c, dict) else None)
            for clauses in all_clauses_by_key.values()
            for c in clauses
        ]
        validation = validate_response_grounding(
            response_text,
            validation_context,
            scoped_docs=scoped_docs,
            all_valid_clause_ids=all_valid_ids,
        )
        response_text = validation["answer"]
        final_strength = validation.get("evidence_strength") or answerability.get("evidence_strength", "STRONG")
        if excerpt_fallback and final_strength == "STRONG":
            final_strength = "PARTIAL"

        sources = list(comparison_report.get("grounded_evidence_paths", []))
        if not sources:
            for c in vector_context[:8]:
                sources.append({
                    "policy_id": f"{c.get('source_doc') or c.get('doc_id')} v{c.get('version', 1)} :: Clause {c.get('id')}",
                    "regulatory_id": c.get("doc_id"),
                    "relationship": (c.get("type") or "document").upper(),
                    "reasoning": (c.get("text") or "")[:200],
                    "source_doc": c.get("doc_id"),
                    "version": c.get("version", 1),
                })

        cov = alignment.get("coverage") or {}
        alignment_summary = {
            "aligned_count": len(alignment.get("aligned_pairs", [])),
            "matched_count": cov.get("matched_count", 0),
            "partial_match_count": cov.get("partial_match_count", 0),
            "only_in_a_count": len(alignment.get("only_in_a", [])),
            "only_in_b_count": len(alignment.get("only_in_b", [])),
            "not_present_verified_count": cov.get("not_present_verified_count", 0),
            "no_match_found_count": cov.get("no_match_found_count", 0),
            "not_applicable_count": cov.get("not_applicable_count", 0),
            "needs_verification_count": cov.get("needs_verification_count", 0),
            "labels": [p["analysis"]["label"] for p in alignment.get("aligned_pairs", [])],
            "outcomes": [p.get("outcome") for p in alignment.get("aligned_pairs", [])],
        }

        return {
            "status": "success",
            "session_id": session_id,
            "answer": response_text,
            "sources": sources[:14],
            "context_used": {
                "mode": "mode_b_inter_doc",
                "cross_document_comparison": True,
                "evidence_strength": final_strength,
                "grounding_valid": validation.get("valid", True),
                "ungrounded_citations": validation.get("ungrounded_citations", []),
                "ungrounded_numbers": validation.get("ungrounded_numbers", []),
                "alignment_summary": alignment_summary,
                "comparison_coverage": cov,
                "comparison_results": alignment.get("comparison_results", []),
                "comparison_report": comparison_report,
                "comparison_direction": dir_info,
                "vector_results": len(vector_context),
                "graph_results": len(graph_context),
                "explicit_selection": True,
                "selected_documents": [
                    {"doc_id": d["doc_id"], "version": d["version"], "filename": d["filename"]}
                    for d in scoped_docs
                ],
                "retrieved_clauses": [
                    {
                        "id": c.get("id"),
                        "doc_id": c.get("doc_id"),
                        "version": c.get("version"),
                        "type": c.get("type"),
                        "source_doc": c.get("source_doc"),
                        "section": c.get("section", ""),
                    }
                    for c in vector_context
                ],
            },
        }

    def _get_scoped_vector_context(
        self,
        scoped_docs: List[Dict[str, Any]],
        query: str,
        user_id: Optional[str] = None,
        k: int = 4,
        return_clause_map: bool = False,
        include_all_operative: bool = False,
        precomputed_query_vec: Any = None,
        return_query_vec: bool = False,
        sub_questions: Optional[List[str]] = None,
    ):
        """Retrieve and hybrid-rank clauses strictly from explicitly selected documents."""
        if not scoped_docs or not self.version_pipeline or not user_id:
            if return_clause_map and return_query_vec:
                return [], {}, None
            return ([], {}) if return_clause_map else []

        vm = self.version_pipeline.get_user_version_manager(user_id)
        is_overview = self._is_document_overview_query(query)

        query_vec = precomputed_query_vec
        can_search_cache = callable(getattr(type(self.embedder), "cached_clause_index", None))
        vector_store = self.session_store.vector_store if self.session_store else None
        if query_vec is None and (vector_store or can_search_cache) and self.embedder and not is_overview and not include_all_operative:
            try:
                query_vec = self.embedder.embed_query(query) or False
            except Exception as exc:
                query_vec = False
                logger.warning("Scoped query embedding failed; using lexical/structured channels: %s", exc)

        per_doc_buckets: List[List[Dict[str, Any]]] = []
        all_clauses_by_key: Dict[Tuple[str, int], List[Any]] = {}

        for spec in scoped_docs:
            doc_id = spec["doc_id"]
            version_num = spec["version"]
            doc_type = spec.get("doc_type", "policy")
            filename = spec.get("filename") or doc_id

            ver = vm.get_version(doc_id, version_num) if version_num is not None else vm.get_active_version(doc_id)
            if not ver or not ver.clauses:
                continue

            all_clauses_by_key[(doc_id, ver.version_num)] = list(ver.clauses)
            bucket: List[Dict[str, Any]] = []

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
                        bucket.append({
                            "id": c.clause_id,
                            "text": c.text,
                            "type": doc_type,
                            "doc_id": doc_id,
                            "version": ver.version_num,
                            "section": c.section or "",
                            "source_doc": filename,
                            "_retrieval_score": 1.0,
                        })
                per_doc_buckets.append(bucket)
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

            if include_all_operative:
                from services.rag_guardrails import is_structural_clause
                operative = [
                    c for c in doc_clauses
                    if not is_structural_clause(c)
                ]
                chosen = (operative or doc_clauses)[:max(12, k)]
                for item in chosen:
                    bucket.append({
                        "id": item["clause_id"],
                        "text": item["text"],
                        "type": doc_type,
                        "doc_id": doc_id,
                        "version": ver.version_num,
                        "section": item.get("section", ""),
                        "source_doc": filename,
                        "_retrieval_score": 0.75,
                        "_retrieval_signals": {"query_coverage": 0.5, "matched_terms": 1},
                    })
                per_doc_buckets.append(bucket)
                continue

            semantic_hits = []
            if can_search_cache and query_vec is not None and query_vec is not False:
                try:
                    index, indexed_clauses = self.embedder.cached_clause_index(doc_clauses)
                    if index is not None:
                        semantic_hits = self.embedder.secure_search(
                            index, query_vec, indexed_clauses,
                            k=min(len(indexed_clauses), max(8, k)), distance_threshold=1.3,
                        )
                except Exception as exc:
                    logger.warning("Saved clause index unavailable for %s v%s: %s", doc_id, ver.version_num, exc)
            if not semantic_hits and vector_store and query_vec is not None and query_vec is not False:
                try:
                    vs_filter = {
                        "user_id": user_id,
                        "doc_id": doc_id,
                        "version_num": int(ver.version_num),
                    }
                    if hasattr(vector_store, "similarity_search_with_score_by_vector"):
                        scored = vector_store.similarity_search_with_score_by_vector(
                            query_vec, k=max(8, k), filter=vs_filter, fetch_k=max(40, k * 8)
                        )
                        for doc_obj, score in scored:
                            meta = getattr(doc_obj, "metadata", {}) or {}
                            if meta.get("user_id") and meta.get("user_id") != user_id:
                                continue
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
                            query_vec, k=max(8, k), filter=vs_filter
                        )
                        for idx, doc_obj in enumerate(raw_docs):
                            meta = getattr(doc_obj, "metadata", {}) or {}
                            if meta.get("user_id") and meta.get("user_id") != user_id:
                                continue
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
            cached_hit_ids = {hit["clause_id"] for hit in semantic_hits if "faiss_id" in hit}
            ranked = ranker.rank(
                query,
                semantic_hits=semantic_hits,
                limit=max(4, k),
                exhaustive=False,
            )
            if sub_questions and len(sub_questions) > 1:
                per_part = [ranker.rank(part, limit=2) for part in sub_questions]
                preferred = [
                    items[depth] for depth in range(2) for items in per_part
                    if depth < len(items) and (
                        items[depth]["_retrieval_signals"]["explicit_reference"]
                        or items[depth]["_retrieval_signals"]["lexical"] > 0
                    )
                ]
                unique = {}
                for item in preferred + ranked:
                    unique.setdefault(item["clause_id"], item)
                for item in ranked:
                    if item.get("_retrieval_signals", {}).get("distance") is not None:
                        unique[item["clause_id"]] = item
                ranked = list(unique.values())[:max(4, k)]
            for item in ranked:
                sig = item.get("_retrieval_signals") or {}
                sig["scoped_semantic"] = item.get("clause_id") in cached_hit_ids
                dist = sig.get("distance")
                if (
                    float(item.get("_retrieval_score", 0.0)) < 0.08
                    and not sig.get("explicit_reference")
                    and (dist is None or float(dist) > 1.3)
                ):
                    continue
                bucket.append({
                    "id": item.get("clause_id") or item.get("id"),
                    "text": item.get("text", ""),
                    "type": doc_type,
                    "doc_id": doc_id,
                    "version": ver.version_num,
                    "section": item.get("section", ""),
                    "source_doc": filename,
                    "_retrieval_score": item.get("_retrieval_score", 0.0),
                    "_retrieval_signals": sig,
                })
            per_doc_buckets.append(bucket)

        # Merge per-document buckets in balanced round-robin order so no document starves another
        combined: List[Dict[str, Any]] = []
        max_len = max((len(b) for b in per_doc_buckets), default=0)
        for idx in range(max_len):
            for bucket in per_doc_buckets:
                if idx < len(bucket):
                    combined.append(bucket[idx])

        seen = set()
        deduped = []
        for item in combined:
            identity = (
                item.get("type"),
                str(item.get("doc_id") or "").casefold(),
                item.get("version"),
                str(item.get("id") or "").casefold(),
            )
            if identity not in seen:
                seen.add(identity)
                deduped.append(item)
        final = deduped[:max(8, k * len(scoped_docs))]
        if return_clause_map and return_query_vec:
            return final, all_clauses_by_key, query_vec
        return (final, all_clauses_by_key) if return_clause_map else final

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
                    vs_pol = vector_store.similarity_search_by_vector(query_vec, k=k, filter=policy_filter)
                    for doc in vs_pol:
                        meta = getattr(doc, "metadata", {}) or {}
                        if meta.get("user_id") != user_id or meta.get("doc_id") != doc_id:
                            continue
                        if policy_version is not None and meta.get("version_num") is not None and int(meta.get("version_num")) != int(policy_version):
                            continue
                        results.append({
                            "id": meta.get("id", "unknown"),
                            "text": doc.page_content,
                            "type": meta.get("type", "policy"),
                            "doc_id": meta.get("doc_id", doc_id),
                            "version": meta.get("version_num", policy_version or 1),
                        })
                    if baseline_id:
                        regulatory_filter = {
                            "user_id": user_id,
                            "type": "regulatory",
                            "baseline_id": baseline_id,
                        }
                        vs_reg = vector_store.similarity_search_by_vector(query_vec, k=k, filter=regulatory_filter)
                        for doc in vs_reg:
                            meta = getattr(doc, "metadata", {}) or {}
                            if meta.get("user_id") != user_id or meta.get("baseline_id") != baseline_id:
                                continue
                            results.append({
                                "id": meta.get("id", "unknown"),
                                "text": doc.page_content,
                                "type": meta.get("type", "regulatory"),
                                "doc_id": meta.get("doc_id", "REGULATION"),
                                "version": meta.get("version_num", 1),
                            })
                else:
                    vs_results = vector_store.similarity_search_by_vector(
                        query_vec, k=k, filter={"session_id": session_id}
                    )
                    for doc in vs_results:
                        meta = getattr(doc, "metadata", {}) or {}
                        if meta.get("session_id") and meta.get("session_id") != session_id:
                            continue
                        results.append({
                            "id": meta.get("id", "unknown"),
                            "text": doc.page_content,
                            "type": meta.get("type", "document"),
                            "doc_id": meta.get("doc_id", doc_id),
                            "version": meta.get("version_num", policy_version or 1),
                        })
        except Exception as e:
            logger.warning(f"Vector search failed: {e}")

        # 2. Hybrid snapshot fallback / augmentation from saved version files
        if doc_id and user_id:
            try:
                from services.version_pipeline_service import version_pipeline as global_vp
                vp = self.version_pipeline or global_vp
                vm = vp.get_user_version_manager(user_id)

                pol_ver = vm.get_version(doc_id, policy_version) if policy_version else vm.get_active_version(doc_id)
                if pol_ver and pol_ver.clauses:
                    pol_dicts = [
                        {
                            "clause_id": c.clause_id,
                            "stable_clause_id": c.stable_clause_id,
                            "text": c.text,
                            "section": c.section or "",
                            "parent_id": c.parent_id,
                            "doc_id": doc_id,
                            "version": pol_ver.version_num,
                        }
                        for c in pol_ver.clauses
                        if (c.text or "").strip()
                    ]
                    pol_ranked = HybridCandidateRanker(pol_dicts).rank(query, limit=max(3, k), exhaustive=False)
                    for item in pol_ranked:
                        if float(item.get("_retrieval_score", 0.0)) >= 0.12 or (item.get("_retrieval_signals") or {}).get("explicit_reference"):
                            results.append({
                                "id": item["clause_id"],
                                "text": item["text"],
                                "type": "policy",
                                "doc_id": doc_id,
                                "version": pol_ver.version_num,
                                "section": item.get("section", ""),
                                "_retrieval_score": item.get("_retrieval_score", 0.0),
                                "_retrieval_signals": item.get("_retrieval_signals", {}),
                            })

                _, reg_clauses = vp.get_effective_baseline_clauses(user_id, baseline_id)
                if reg_clauses:
                    reg_dicts = [
                        {
                            "clause_id": r.get("clause_id") or r.get("id"),
                            "text": r.get("text", ""),
                            "section": r.get("section", ""),
                            "doc_id": r.get("doc_id", "REGULATION"),
                            "version": r.get("version_num", 1),
                        }
                        for r in reg_clauses
                        if (r.get("text") or "").strip()
                    ]
                    reg_ranked = HybridCandidateRanker(reg_dicts).rank(query, limit=max(3, k), exhaustive=False)
                    reg_added = 0
                    for item in reg_ranked:
                        if float(item.get("_retrieval_score", 0.0)) >= 0.12 or (item.get("_retrieval_signals") or {}).get("explicit_reference"):
                            results.append({
                                "id": item["clause_id"],
                                "text": item["text"],
                                "type": "regulatory",
                                "doc_id": item.get("doc_id", "REGULATION"),
                                "version": item.get("version", 1),
                                "section": item.get("section", ""),
                                "_retrieval_score": item.get("_retrieval_score", 0.0),
                                "_retrieval_signals": item.get("_retrieval_signals", {}),
                            })
                            reg_added += 1
                    # If user asked by policy clause ID (e.g. "Which regulatory clause does POL_2.1 violate?"),
                    # also search baseline regulatory clauses using the matched policy clause text.
                    if reg_added == 0:
                        pol_texts = [r["text"] for r in results if r.get("type") == "policy" and r.get("text")]
                        if pol_texts:
                            reg_from_pol = HybridCandidateRanker(reg_dicts).rank(pol_texts[0], limit=2, exhaustive=False)
                            for item in reg_from_pol:
                                if float(item.get("_retrieval_score", 0.0)) >= 0.15:
                                    results.append({
                                        "id": item["clause_id"],
                                        "text": item["text"],
                                        "type": "regulatory",
                                        "doc_id": item.get("doc_id", "REGULATION"),
                                        "version": item.get("version", 1),
                                        "section": item.get("section", ""),
                                        "_retrieval_score": item.get("_retrieval_score", 0.0),
                                        "_retrieval_signals": item.get("_retrieval_signals", {}),
                                    })
            except Exception as e:
                logger.warning(f"Snapshot fallback retrieval warning: {e}")

        elif len(results) < 2 and not doc_id and user_id:
            try:
                from services.version_pipeline_service import version_pipeline as global_vp
                vp = self.version_pipeline or global_vp
                reg = self.registry
                if not reg:
                    from services.user_document_registry import document_registry as reg
                user_docs = reg.list_user_documents(user_id) if reg else []
                vm = vp.get_user_version_manager(user_id) if vp else None
                corpus_dicts = []
                if vm:
                    for doc_rec in user_docs:
                        did = doc_rec["doc_id"]
                        ver = vm.get_active_version(did)
                        if not ver or not ver.clauses:
                            continue
                        dtype = doc_rec.get("doc_type", "policy")
                        for c in ver.clauses:
                            if (c.text or "").strip():
                                corpus_dicts.append({
                                    "clause_id": c.clause_id,
                                    "text": c.text,
                                    "section": c.section or "",
                                    "doc_id": did,
                                    "version": ver.version_num,
                                    "type": dtype,
                                })
                if not corpus_dicts and vp:
                    _, reg_clauses = vp.get_effective_baseline_clauses(user_id, baseline_id)
                    for r in reg_clauses or []:
                        if (r.get("text") or "").strip():
                            corpus_dicts.append({
                                "clause_id": r.get("clause_id") or r.get("id"),
                                "text": r.get("text", ""),
                                "section": r.get("section", ""),
                                "doc_id": r.get("doc_id", "REGULATION"),
                                "version": r.get("version_num", 1),
                                "type": "regulatory",
                            })
                if corpus_dicts:
                    ranked = HybridCandidateRanker(corpus_dicts).rank(query, limit=max(4, k), exhaustive=False)
                    for item in ranked:
                        if float(item.get("_retrieval_score", 0.0)) >= 0.12 or (item.get("_retrieval_signals") or {}).get("explicit_reference"):
                            results.append({
                                "id": item["clause_id"],
                                "text": item["text"],
                                "type": item.get("type", "document"),
                                "doc_id": item["doc_id"],
                                "version": item.get("version", 1),
                                "section": item.get("section", ""),
                                "_retrieval_score": item.get("_retrieval_score", 0.0),
                                "_retrieval_signals": item.get("_retrieval_signals", {}),
                            })
            except Exception as e:
                logger.warning(f"General corpus snapshot fallback warning: {e}")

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
            elif driver:
                impacts = self.impact_analyzer._get_direct_impacts(session_id, rid)
            else:
                impacts = []
            if impacts:
                graph_data.append({
                    "regulatory_id": rid,
                    "impacts": impacts
                })

        # 2. Seeding from policy clauses
        for pid in pol_ids:
            if (doc_id and user_id) or driver:
                p_impacts = self.impact_analyzer.get_impacts_for_policy_clause(
                    pid, doc_id=doc_id, user_id=user_id,
                    policy_version=policy_version, baseline_id=baseline_id
                )
            else:
                p_impacts = []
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

    def _build_single_doc_prompt(
        self,
        query: str,
        doc_spec: Dict[str, Any],
        vector_context: List[Dict[str, Any]],
        chat_history: List[Dict[str, str]],
        is_overview: bool = False,
    ) -> str:
        """Mode A prompt: strictly grounded QA over a single selected document."""
        doc_name = doc_spec.get("filename") or doc_spec.get("title") or doc_spec.get("doc_id")
        doc_id = doc_spec.get("doc_id")
        version = doc_spec.get("version", 1)

        clause_lines = []
        for c in vector_context:
            sec = f" | Section: {c['section']}" if c.get("section") else ""
            role = f" | Context: {c['_context_role']}" if c.get("_context_role") else ""
            snippet = (c.get("text", "")[:1200] + "...") if len(c.get("text", "")) > 1200 else c.get("text", "")
            clause_lines.append(f"- [Document: {doc_name} (ID: {doc_id}, v{version}) | Clause {c.get('id', '')}{sec}{role}]: {snippet}")

        history_str = ""
        if chat_history:
            history_str = "\nRecent Conversation (context only):\n" + "\n".join(
                f"{msg['role']}: {msg['content']}" for msg in chat_history[-CHAT_HISTORY_MAX_MESSAGES:]
            )

        overview_note = (
            "\nNote: The clauses below are representative samples for an overview; state clearly what they cover."
            if is_overview else ""
        )

        prompt = f"""You are Sentra Engine answering a question strictly about ONE selected document: "{doc_name}" (ID: {doc_id}, v{version}).

RETRIEVED CLAUSES FROM {doc_name}:
{chr(10).join(clause_lines) if clause_lines else "None available."}
{history_str}

User Query: {query}

Instructions:
1. Answer using EXCLUSIVELY the retrieved clauses above from "{doc_name}". Do NOT use outside knowledge or assume provisions from any other document.
2. Cite the exact document name ("{doc_name}") and exact clause numbers (e.g., Clause X.Y) for every substantive statement.
3. Preserve all numerical limits, percentages, waiting periods, deadlines, conditions, and exceptions verbatim without silently altering units or values.
4. Combine evidence across multiple retrieved clauses when the answer depends on distributed provisions, exceptions, or referenced clauses.
5. If the retrieved clauses do not contain sufficient information to answer the question (or a requested value is absent), respond clearly that the selected document does not provide sufficient supporting information.{overview_note}
"""
        return prompt.strip()

    def _build_inter_doc_prompt(
        self,
        query: str,
        doc_a: Dict[str, Any],
        doc_b: Dict[str, Any],
        alignment: Dict[str, Any],
        vector_context: List[Dict[str, Any]],
        graph_context: List[Dict[str, Any]],
        chat_history: List[Dict[str, str]],
        answerability: Dict[str, Any],
        comparison_report: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Mode B prompt: grounded inter-document comparison generated from one canonical structured report."""
        name_a = doc_a.get("filename") or doc_a.get("title") or doc_a.get("doc_id")
        name_b = doc_b.get("filename") or doc_b.get("title") or doc_b.get("doc_id")
        report = comparison_report or build_structured_comparison_report(
            alignment, doc_a_meta=doc_a, doc_b_meta=doc_b, graph_context=graph_context
        )
        cov = report.get("coverage") or alignment.get("coverage") or {}
        dir_info = report.get("direction") or alignment.get("direction_info") or {}

        coverage_lines = [
            f"- Comparison intent: {dir_info.get('intent', 'symmetric_doc_comparison')}"
            + (
                f" (Authoritative source: {dir_info.get('authoritative_doc')} -> Evaluated policy: {dir_info.get('evaluated_doc')})"
                if dir_info.get("intent") == "regulatory_to_policy"
                else ""
            ),
            f"- Document A ({name_a}): domain={cov.get('doc_a_domain', 'unknown')}, total_clauses={cov.get('total_clauses_a', 0)}, "
            f"applicable_clauses={cov.get('applicable_clauses_a', 0)}, evaluated_clauses={cov.get('evaluated_clauses_a', 0)}, "
            f"unevaluated={cov.get('unevaluated_clauses_a', 0)}, retrieved_candidates={cov.get('retrieved_candidates_a', 0)}",
            f"- Document B ({name_b}): domain={cov.get('doc_b_domain', 'unknown')}, total_clauses={cov.get('total_clauses_b', 0)}, "
            f"applicable_clauses={cov.get('applicable_clauses_b', 0)}, evaluated_clauses={cov.get('evaluated_clauses_b', 0)}, "
            f"unevaluated={cov.get('unevaluated_clauses_b', 0)}, retrieved_candidates={cov.get('retrieved_candidates_b', 0)}",
            f"- Overall completeness: {cov.get('overall_comparison_completeness', 'PARTIAL')} "
            f"(evaluated {cov.get('evaluated_clauses', 0)}/{cov.get('applicable_clauses', 0)} applicable clauses; "
            f"unevaluated={cov.get('unevaluated_clauses', 0)}; retrieved_candidates={cov.get('retrieved_candidates', 0)})",
            f"- Comparison outcomes: MATCHED={cov.get('matched_count', 0)}, PARTIAL_MATCH={cov.get('partial_match_count', 0)}, "
            f"NOT_PRESENT_VERIFIED={cov.get('not_present_verified_count', 0)}, NO_MATCH_FOUND={cov.get('no_match_found_count', 0)}, "
            f"NOT_APPLICABLE={cov.get('not_applicable_count', 0)} (domain={cov.get('not_applicable_domain_count', 0)}, structural={cov.get('not_applicable_structural_count', 0)}), "
            f"INSUFFICIENT_EVIDENCE={cov.get('insufficient_evidence_count', 0)}, NEEDS_VERIFICATION={cov.get('needs_verification_count', 0)}",
            f"- Verification scope ({cov.get('comparison_mode', 'standard')}): {cov.get('verification_scope', 'N/A')}",
        ]

        highlight_lines = [f"- {h}" for h in report.get("highlights", [])]
        num_diff_lines = [
            f"- {nd['source_doc']} Clause {nd['source_clause_id']} vs {nd['counterpart_doc']} Clause {nd['counterpart_clause_id']}: "
            f"{'; '.join(nd['numerical_differences'])} ({nd['summary']})"
            for nd in report.get("numerical_differences", [])
        ]

        alignment_lines = []
        for sp in report.get("specific_comparisons", []):
            diffs = sp.get("substantive_differences", [])
            diff_note = f" | Substantive differences: {'; '.join(diffs)}" if diffs else ""
            alignment_lines.append(
                f"- [{sp['outcome']} / {sp['relationship']}] {sp['source_doc']} Clause {sp['source_clause_id']} vs "
                f"{sp['counterpart_doc']} Clause {sp['counterpart_clause_id']} "
                f"(retrieval_similarity={sp.get('retrieval_similarity', sp.get('similarity'))}): {sp['summary']}{diff_note}"
            )
        for item in report.get("missing_provisions", []):
            alignment_lines.append(
                f"- [{item['outcome']}] {item['source_doc']} Clause {item['source_clause_id']} has no close counterpart in "
                f"{item['counterpart_doc']}. {item['summary']}"
            )
        for item in report.get("additional_policy_provisions", []):
            alignment_lines.append(
                f"- [POLICY_ADDITIONAL_PROVISION / {item['outcome']}] {item['source_doc']} Clause {item['source_clause_id']} "
                f"is a policy-specific term without a direct regulatory counterpart in {item['counterpart_doc']} (not a compliance gap)."
            )
        for item in report.get("insufficient_evidence_items", []):
            alignment_lines.append(
                f"- [INSUFFICIENT_EVIDENCE] {item['source_doc']} Clause {item['source_clause_id']}: {item['summary']}"
            )
        for row in report.get("not_applicable_summary", []):
            target_label = name_b if row["doc"] == name_a else name_a
            alignment_lines.append(
                f"- [NOT_APPLICABLE] {row['doc']} {row['domain']} clause(s) ({', '.join(row['clause_ids'])}) "
                f"do not apply to {target_label}."
            )

        # Build bounded clause evidence lists prioritizing matched/partial-matched and verified-absent clauses
        prioritized_a: List[Dict[str, Any]] = []
        prioritized_b: List[Dict[str, Any]] = []
        seen_a = set()
        seen_b = set()
        for p in alignment.get("aligned_pairs", []):
            ca, cb = p["clause_a"], p["clause_b"]
            if str(ca.get("id")) not in seen_a:
                seen_a.add(str(ca.get("id")))
                prioritized_a.append(ca)
            if str(cb.get("id")) not in seen_b:
                seen_b.add(str(cb.get("id")))
                prioritized_b.append(cb)
        for ca in alignment.get("only_in_a", []):
            if str(ca.get("id")) not in seen_a:
                seen_a.add(str(ca.get("id")))
                prioritized_a.append(ca)
        for cb in alignment.get("only_in_b", []):
            if str(cb.get("id")) not in seen_b:
                seen_b.add(str(cb.get("id")))
                prioritized_b.append(cb)
        for c in vector_context:
            if str(c.get("doc_id")) == str(doc_a["doc_id"]) and str(c.get("id")) not in seen_a:
                seen_a.add(str(c.get("id")))
                prioritized_a.append(c)
            elif str(c.get("doc_id")) == str(doc_b["doc_id"]) and str(c.get("id")) not in seen_b:
                seen_b.add(str(c.get("id")))
                prioritized_b.append(c)

        def _format_clause_lines(items: List[Dict[str, Any]]) -> List[str]:
            lines = []
            for c in items[:20]:
                sec = f" | Section: {c['section']}" if c.get("section") else ""
                snippet = (c.get("text", "")[:900] + "...") if len(c.get("text", "")) > 900 else c.get("text", "")
                lines.append(f"- [Clause {c.get('id', '')}{sec}]: {snippet}")
            return lines

        clauses_a_lines = _format_clause_lines(prioritized_a)
        clauses_b_lines = _format_clause_lines(prioritized_b)

        graph_lines = []
        for g in graph_context:
            for imp in g.get("impacts", []):
                graph_lines.append(
                    f"- Verified Graph Edge: {imp.get('regulatory_id')} {imp.get('relationship')} {imp.get('policy_id')}. "
                    f"Rationale: {imp.get('reasoning', '')}"
                )

        partial_note = ""
        if answerability.get("verified_absent_doc_ids"):
            partial_note = (
                f"\nVerified Absence Notice: Full applicable clause examination ran for "
                f"{', '.join(answerability['verified_absent_doc_ids'])}; no equivalent provision was found."
            )
        elif answerability.get("missing_doc_ids"):
            partial_note = (
                f"\nPartial Retrieval Notice: No matching clauses were retrieved from "
                f"{', '.join(answerability['missing_doc_ids'])} for this query. Report NO_MATCH_FOUND and do not claim "
                "verified absence unless full document inspection is confirmed above."
            )

        prompt = f"""You are Sentra Engine performing an inter-document comparison between:
- Document A: "{name_a}" (ID: {doc_a['doc_id']}, v{doc_a['version']}, type: {doc_a.get('doc_type', 'policy')}, domain: {cov.get('doc_a_domain', 'general')})
- Document B: "{name_b}" (ID: {doc_b['doc_id']}, v{doc_b['version']}, type: {doc_b.get('doc_type', 'policy')}, domain: {cov.get('doc_b_domain', 'general')})

COMPARISON COVERAGE & VERIFICATION SCOPE:
{chr(10).join(coverage_lines)}

COMPARISON HIGHLIGHTS:
{chr(10).join(highlight_lines) if highlight_lines else "None."}

NUMERICAL & DEADLINE DISCREPANCIES:
{chr(10).join(num_diff_lines) if num_diff_lines else "None detected."}

AUTOMATED CLAUSE ALIGNMENT & INCONSISTENCY SIGNALS:
{chr(10).join(alignment_lines) if alignment_lines else "None available."}

CONCLUSION:
{report.get('conclusion', '')}

DOCUMENT A CLAUSES ({name_a}):
{chr(10).join(clauses_a_lines) if clauses_a_lines else "No matching clauses retrieved."}

DOCUMENT B CLAUSES ({name_b}):
{chr(10).join(clauses_b_lines) if clauses_b_lines else "No matching clauses retrieved."}

VERIFIED COMPLIANCE GRAPH EDGES (if applicable):
{chr(10).join(graph_lines) if graph_lines else "None."}
{partial_note}

User Query: {query}

Instructions:
1. Answer the user's question first. For a topic-specific question, focus on that topic and give any supported comparison or partial finding. For a document-wide comparison, summarize the structured findings, discrepancies, and coverage.
2. Follow the detected comparison direction: in regulatory-to-policy mode, evaluate whether the policy satisfies, partially addresses, or omits each applicable regulatory requirement (policy-only extras are not regulatory compliance gaps).
3. Respect the comparison outcomes (MATCHED, PARTIAL_MATCH, NOT_PRESENT_VERIFIED, NO_MATCH_FOUND, NOT_APPLICABLE, INSUFFICIENT_EVIDENCE). Cite exact document names, clause numbers, numbers, and units verbatim.
4. Never invent clauses or claim COMPLETE coverage if overall_comparison_completeness is PARTIAL or INCOMPLETE.
"""
        return prompt.strip()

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
