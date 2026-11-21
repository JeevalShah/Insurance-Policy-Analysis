"""
chat_service.py

Handles conversational RAG queries from the user (/api/chat).
Combines FAISS vector retrieval with pre-computed Neo4j graph context 
to provide highly grounded, hallucination-free answers.
"""

import logging
import re
from typing import Dict, Any, List
from reasoning.graph_store import driver, NODE_REGULATORY, NODE_POLICY
from reasoning.impact_analysis import ImpactAnalyzer

logger = logging.getLogger(__name__)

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

    def generate_response(
        self,
        session_id: str,
        query: str,
        chat_history: List[Dict[str, str]] = None,
        doc_id: str = None,
        user_id: str = None,
        policy_version: int = None,
        baseline_id: str = None
    ) -> Dict[str, Any]:
        logger.info(f"Processing chat query for session {session_id}, doc={doc_id}, baseline={baseline_id}: {query}")

        # Normalize doc_id, baseline_id, policy_version
        reg = self.registry
        if not reg:
            from services.user_document_registry import document_registry as reg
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

        vector_context = self._get_vector_context(
            session_id, query, doc_id=doc_id, user_id=user_id,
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
        query: str = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieves connected compliance relationships and pre-computed reasoning
        from Neo4j, bidirectional from both regulatory triggers and policy clauses.
        """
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
            history_str = "\nRecent Conversation:\n" + "\n".join([f"{msg['role']}: {msg['content']}" for msg in chat_history[-3:]])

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
"""
        return prompt.strip()
