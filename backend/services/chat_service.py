"""
chat_service.py

Handles conversational RAG queries from the user (/api/chat).
Combines FAISS vector retrieval with pre-computed Neo4j graph context 
to provide highly grounded, hallucination-free answers.
"""

import logging
from typing import Dict, Any, List
from reasoning.graph_store import driver, NODE_REGULATORY, NODE_POLICY
from reasoning.impact_analysis import ImpactAnalyzer

logger = logging.getLogger(__name__)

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

        if doc_id and not session_id:
            session_id = f"session_{user_id or 'default'}_{doc_id}"

        vector_context = self._get_vector_context(
            session_id, query, doc_id=doc_id, user_id=user_id,
            policy_version=policy_version, baseline_id=baseline_id
        )
        graph_context = self._get_graph_context(
            session_id, vector_context, doc_id=doc_id, user_id=user_id,
            policy_version=policy_version, baseline_id=baseline_id
        )
        prompt = self._build_rag_prompt(query, vector_context, graph_context, chat_history)
        
        try:
            response_text = self.llm.predict(prompt)
            # Build structured sources for frontend transparency
            sources = []
            for g in graph_context:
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
                meta_filter = {"doc_id": doc_id, "user_id": user_id} if (doc_id and user_id) else {"session_id": session_id}
                vs_results = self.session_store.vector_store.similarity_search_by_vector(query_vec, k=k, filter=meta_filter)
                if not vs_results and doc_id:
                    vs_results = self.session_store.vector_store.similarity_search_by_vector(query_vec, k=k)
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
                # Load policy clauses
                pol_ver = vm.get_version(doc_id, policy_version) if policy_version else vm.get_active_version(doc_id)
                if pol_ver:
                    for c in pol_ver.clauses:
                        if any(w in c.text.lower() for w in query.lower().split() if len(w) > 3) or c.clause_id in query:
                            results.append({
                                "id": c.clause_id,
                                "text": c.text,
                                "type": "policy",
                                "doc_id": doc_id,
                                "version": pol_ver.version_num
                            })

                # Load baseline regulatory clauses
                base_info, reg_clauses = vp.get_effective_baseline_clauses(user_id, baseline_id)
                for r in reg_clauses:
                    if any(w in r["text"].lower() for w in query.lower().split() if len(w) > 3) or r["clause_id"] in query:
                        results.append({
                            "id": r["clause_id"],
                            "text": r["text"],
                            "type": "regulatory",
                            "doc_id": r.get("doc_id", "REGULATION"),
                            "version": r.get("version_num", 1)
                        })
            except Exception as e:
                logger.warning(f"Snapshot fallback retrieval warning: {e}")

        # Deduplicate results by ID
        seen = set()
        deduped = []
        for r in results:
            if r["id"] not in seen:
                seen.add(r["id"])
                deduped.append(r)
        return deduped[:8]

    def _get_graph_context(
        self,
        session_id: str,
        vector_context: List[Dict[str, Any]],
        doc_id: str = None,
        user_id: str = None,
        policy_version: int = None,
        baseline_id: str = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieves connected compliance relationships and pre-computed reasoning
        from Neo4j, bidirectional from both regulatory triggers and policy clauses.
        """
        graph_data = []
        reg_ids = [item["id"] for item in vector_context if item.get("type") == "regulatory"]
        pol_ids = [item["id"] for item in vector_context if item.get("type") == "policy"]

        # 1. Seeding from regulatory triggers
        for rid in reg_ids:
            if doc_id and user_id:
                impacts = self.impact_analyzer._get_direct_impacts_by_doc(doc_id, user_id, rid)
                if not impacts:
                    impacts = self.impact_analyzer._get_direct_impacts(session_id, rid)
            else:
                impacts = self.impact_analyzer._get_direct_impacts(session_id, rid)
            if impacts:
                graph_data.append({
                    "regulatory_id": rid,
                    "impacts": impacts
                })

        # 2. Seeding from policy clauses
        for pid in pol_ids:
            p_impacts = self.impact_analyzer.get_impacts_for_policy_clause(pid, doc_id=doc_id, user_id=user_id)
            if p_impacts:
                graph_data.append({
                    "policy_id": pid,
                    "impacts": p_impacts
                })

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
            f"- [{c.get('type', 'doc').upper()} Clause {c.get('id', '')} (Doc: {c.get('doc_id', 'unknown')}, v{c.get('version', 1)})]: {(c.get('text', '')[:1000] + '...') if len(c.get('text', '')) > 1000 else c.get('text', '')}"
            for c in vector_context
        ])
        
        graph_context_str = ""
        for g in graph_context:
            for impact in g.get("impacts", []):
                rel = impact.get("relationship", "RELATED_TO")
                p_id = impact.get("policy_id", "Policy")
                r_id = impact.get("regulatory_id", g.get("regulatory_id", "Regulation"))
                reasoning = impact.get("reasoning", "")
                graph_context_str += f"- Policy {p_id} {rel} Regulatory Requirement {r_id}. Rationale: {reasoning}\n"

        history_str = ""
        if chat_history:
            history_str = "\nRecent Conversation:\n" + "\n".join([f"{msg['role']}: {msg['content']}" for msg in chat_history[-3:]])

        prompt = f"""
You are Sentra Engine, an expert version-aware insurance regulatory compliance reasoning assistant.
Answer the user's query with rigorous, fact-grounded explanations using strictly the provided context.

DOCUMENT CLAUSE CONTEXT:
{text_context_str if text_context_str else "None available."}

COMPLIANCE KNOWLEDGE GRAPH CONTEXT:
{graph_context_str if graph_context_str else "None available."}
{history_str}

User Query: {query}

Instructions:
1. Base your answer strictly on the Document Clause Context and Compliance Knowledge Graph Context.
2. For any affected policy clause, specify:
   - Policy clause number and relevant text
   - Governing regulatory requirement and text
   - Classification relationship (COMPLIES_WITH, CONFLICTS_WITH, SUPPORTS, IS_REDUNDANT, DEPENDS_ON)
   - Detailed rationale explaining why and how it is affected
   - Whether impact is direct or an indirect dependency
3. Cite clause IDs explicitly.
4. If the provided context does not contain sufficient facts to answer, explicitly state that rather than assuming or fabricating requirements.
"""
        return prompt.strip()