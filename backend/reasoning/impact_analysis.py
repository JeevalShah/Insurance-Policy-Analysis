"""
impact_analysis.py

Executes zero-LLM query-time impact analysis.
Relies entirely on the pre-computed compliance graph in Neo4j to guarantee
sub-second response times and eliminate redundant generative LLM costs.
"""

import logging
from typing import Dict, Any, List, Optional

# Adjust the import path based on your project structure
from reasoning.graph_store import (
    driver, 
    NODE_REGULATORY, 
    NODE_POLICY, 
    EDGE_DEPENDS_ON
)

logger = logging.getLogger(__name__)

class ImpactAnalyzer:
    """
    Analyzes regulatory impacts exclusively through Graph Traversals.
    No LLM calls or vector searches occur here.
    """
    def __init__(self, max_hops: int = 3):
        self.max_hops = max_hops

    def analyze_regulatory_impact(self, session_id: str, reg_clause_id: str) -> Dict[str, Any]:
        """
        Fetches direct and indirect policy impacts instantly from the Neo4j graph.
        """
        logger.info(f"Running zero-LLM impact analysis for reg_clause_id={reg_clause_id}, session_id={session_id}")
        
        try:
            direct_impacts = self._get_direct_impacts(session_id, reg_clause_id)
            indirect_impacts = self._get_indirect_impacts(session_id, reg_clause_id)
            
            return {
                "status": "success",
                "session_id": session_id,
                "regulatory_clause_id": reg_clause_id,
                "direct_impacts": direct_impacts,
                "indirect_impacts": indirect_impacts,
                "total_impacted_policies": len(direct_impacts) + len(indirect_impacts),
                "analysis_type": "Zero-LLM Graph Traversal"
            }
        except Exception as e:
            logger.error(f"Failed to analyze impact for {reg_clause_id}: {e}")
            return {
                "status": "error",
                "message": "Impact analysis failed."
            }

    def _get_direct_impacts(self, session_id: str, reg_clause_id: str) -> List[Dict[str, Any]]:
        """
        Retrieves pre-computed compliance relationships and their cached LLM reasoning.
        """
        query = f"""
        MATCH (r:{NODE_REGULATORY} {{id: $rid, session_id: $sid}})
              -[e:CONFLICTS_WITH|COMPLIES_WITH|SUPPORTS|IS_REDUNDANT]->
              (p:{NODE_POLICY})
        WHERE type(e) <> 'CONFLICTS_WITH' OR e.conflict_evidence_verified = true
        RETURN p.id          AS policy_id,
               p.text        AS text,
               p.section     AS section,
               type(e)       AS relationship,
               e.classified_at AS classified_at,
               e.reasoning     AS reasoning
        ORDER BY relationship, p.id
        """
        with driver.session() as session:
            result = session.run(query, {"rid": reg_clause_id, "sid": session_id})
            return [record.data() for record in result]

    def _get_direct_impacts_by_doc(
        self, doc_id: str, user_id: str, reg_clause_id: str,
        policy_version: Optional[int] = None, baseline_id: Optional[str] = None,
        regulatory_doc_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieves compliance relationships scoped to a specific policy document identity
        (doc_id + user_id), used by the chatbot when querying a saved document.
        """
        if not driver:
            return []
        query = f"""
        MATCH (r:{NODE_REGULATORY} {{id: $rid}})
              -[e:CONFLICTS_WITH|COMPLIES_WITH|SUPPORTS|IS_REDUNDANT]->
              (p:{NODE_POLICY} {{doc_id: $doc_id}})
        WHERE p.user_id = $user_id AND ($policy_version IS NULL OR p.version_num = $policy_version)
          AND ($reg_doc_id IS NULL OR r.doc_id = $reg_doc_id)
          AND (type(e) <> 'CONFLICTS_WITH' OR e.conflict_evidence_verified = true)
          AND e.user_id = $user_id AND e.policy_doc_id = $doc_id
          AND r.user_id = $user_id
          AND ($baseline_id IS NULL OR e.regulatory_baseline_id = $baseline_id)
          AND e.policy_version_num = p.version_num
        RETURN p.id          AS policy_id,
               p.text        AS text,
               p.section     AS section,
               p.doc_id      AS doc_id,
               p.version_num AS version_num,
               r.id          AS regulatory_id,
               r.text        AS regulatory_text,
               r.source_doc  AS regulatory_doc,
               type(e)       AS relationship,
               e.classified_at AS classified_at,
               e.reasoning     AS reasoning
        ORDER BY relationship, p.id
        """
        try:
            with driver.session() as session:
                result = session.run(query, {
                    "rid": reg_clause_id, "doc_id": doc_id, "user_id": user_id,
                    "policy_version": policy_version, "baseline_id": baseline_id,
                    "reg_doc_id": regulatory_doc_id,
                })
                return [record.data() for record in result]
        except Exception as e:
            logger.warning(f"Failed to query direct impacts by doc: {e}")
            return []

    def get_impacts_for_policy_clause(
        self,
        policy_clause_id: str,
        doc_id: Optional[str] = None,
        user_id: Optional[str] = None,
        graph_id: Optional[str] = None,
        policy_version: Optional[int] = None,
        baseline_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Finds compliance relationships and regulatory triggers impacting a specific policy clause.
        """
        if not driver:
            return []
        where_clauses = ["p.user_id = $user_id", "r.user_id = $user_id", "e.user_id = $user_id"]
        if doc_id:
            where_clauses.append("p.doc_id = $doc_id")
            where_clauses.append("e.policy_doc_id = $doc_id")
        if policy_version is not None:
            where_clauses.extend(["p.version_num = $policy_version", "e.policy_version_num = $policy_version"])
        if baseline_id:
            where_clauses.append("e.regulatory_baseline_id = $baseline_id")
        if graph_id:
            where_clauses.append("e.graph_id = $graph_id")

        where_stmt = " AND ".join(where_clauses)
        query = f"""
        MATCH (r:{NODE_REGULATORY})-[e:CONFLICTS_WITH|COMPLIES_WITH|SUPPORTS|IS_REDUNDANT]->(p:{NODE_POLICY} {{id: $pid}})
        WHERE {where_stmt}
          AND (type(e) <> 'CONFLICTS_WITH' OR e.conflict_evidence_verified = true)
        RETURN r.id          AS regulatory_id,
               r.text        AS regulatory_text,
               r.source_doc  AS regulatory_doc,
               r.section     AS regulatory_section,
               p.id          AS policy_id,
               p.text        AS policy_text,
               p.doc_id      AS policy_doc,
               p.version_num AS policy_version,
               type(e)       AS relationship,
               e.reasoning   AS reasoning,
               e.classified_at AS classified_at
        """
        try:
            with driver.session() as session:
                result = session.run(query, {
                    "pid": policy_clause_id,
                    "doc_id": doc_id,
                    "user_id": user_id,
                    "graph_id": graph_id,
                    "policy_version": policy_version,
                    "baseline_id": baseline_id,
                })
                return [record.data() for record in result]
        except Exception as e:
            logger.warning(f"Failed to get impacts for policy clause: {e}")
            return []

    def _get_indirect_impacts(self, session_id: str, reg_clause_id: str) -> List[Dict[str, Any]]:
        """
        Traverses DEPENDS_ON edges to find operational documents impacted by direct policy changes.
        """
        hops = int(self.max_hops) if self.max_hops else 3
        query = f"""
        MATCH (r:{NODE_REGULATORY} {{id: $rid, session_id: $sid}})
              -[e:CONFLICTS_WITH|COMPLIES_WITH|SUPPORTS]->
              (direct:{NODE_POLICY})
        WHERE type(e) <> 'CONFLICTS_WITH' OR e.conflict_evidence_verified = true
        WITH direct
        MATCH path = (direct)-[:{EDGE_DEPENDS_ON}*1..{hops}]->(indirect:{NODE_POLICY} {{session_id: $sid}})
        WHERE indirect.id <> direct.id
        RETURN DISTINCT
               indirect.id      AS policy_id,
               indirect.text    AS text,
               indirect.section AS section,
               length(path)     AS hop_count,
               direct.id        AS triggered_by,
               [n IN nodes(path) | n.id] AS impact_chain,
               'INDIRECT_DEPENDENCY' AS relationship
        ORDER BY hop_count, indirect.id
        """
        with driver.session() as session:
            result = session.run(query, {"rid": reg_clause_id, "sid": session_id})
            return [record.data() for record in result]
