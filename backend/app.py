


import uuid
import threading

# Global dictionary to keep track of async upload jobs
import logging
import traceback
import os
import shutil
import hashlib
import json
import uuid
import threading
try:
    import ollama
except ImportError:
    class DummyOllama:
        def chat(self, **kwargs):
            return {"message": {"content": ""}}
    ollama = DummyOllama()

from flask import Flask, request, jsonify, g
from flask_cors import CORS
from werkzeug.utils import secure_filename

import config
from benchmark import run_benchmark
from services.session_store import store  # Updated to import global instance
from services.pipeline_service import UploadPipelineService
from services.chat_service import ChatService
from services.chat_service import CHAT_HISTORY_MAX_MESSAGES
from services.chat_transcript_store import ChatTranscriptStore
from services.graph_ingestion import GraphIngestionPipeline
from reasoning.impact_analysis import ImpactAnalyzer
from reasoning.graph_store import driver
from reasoning.risk_scorer import compute_document_risk, compute_clause_risk
from reasoning.cross_impact import detect_regulatory_crossfire, detect_co_impact_clusters
from reasoning.dependency_graph import build_dependency_graph
from embeddings.embedder import PolicyEmbedder
from parsing import pdf_parsing, docx_parsing
from clause_extraction.clause_split import split_pages_into_clauses
from parsing.regulatory_structure import extract_document_metadata, extract_relationship_evidence
from versioning.version_routes import version_bp, init_version_services, version_pipeline
from services.auth_routes import auth_bp
from services.review_routes import review_bp
from services.user_document_registry import document_registry
from services.auth_service import require_auth

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("App")

app = Flask(__name__)
CORS(app, supports_credentials=True)
MAX_CONTENT_LENGTH = 50 * 1024 * 1024
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# Register blueprints
app.register_blueprint(version_bp, url_prefix="/api/version")
app.register_blueprint(auth_bp, url_prefix="/api/auth")
app.register_blueprint(review_bp, url_prefix="/api/reviews")
class LocalOllamaClient:
    def __init__(self, model_name):
        self.model_name = model_name

    def predict(self, prompt: str, format: str = None) -> str:
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False
        }
        if format:
            payload["format"] = format
            
        res = ollama.chat(**payload)
        return res.get("message", {}).get("content", "")

llm_client = LocalOllamaClient(config.CHAT_MODEL)

# Initialize core dependencies
embedder = PolicyEmbedder(model_name=config.EMBED_MODEL, max_workers=config.EMBED_MAX_WORKERS)
store.embedder = embedder # Attach embedder to the global store

graph_pipeline = GraphIngestionPipeline(
    embedder=embedder,
    classifier=llm_client, # Fixed: Replaced None with working LLM client
    index=None,
    top_k=config.SEARCH_TOP_K,
    model=config.CHAT_MODEL,
    distance_threshold=config.SEARCH_DISTANCE_THRESHOLD,
    max_embedding_workers=config.EMBED_MAX_WORKERS,
    max_llm_workers=config.LLM_MAX_CONCURRENCY 
)

pipeline_service = UploadPipelineService(session_store=store, graph_pipeline=graph_pipeline)

# Wire live embedder and LLM classifier into the versioning pipeline
init_version_services(embedder=embedder, classifier=llm_client)

# Fixed: Pass the `store` instance directly, not `store.vector_store` (which is None at startup)
chat_service = ChatService(
    llm_client=llm_client,
    session_store=store,
    embedder=embedder,
    version_pipeline=version_pipeline,
    registry=document_registry
)
chat_transcript_store = ChatTranscriptStore()
impact_analyzer = ImpactAnalyzer()

def error_response(message: str, status: int = 400):
    return jsonify({"error": message}), status


def internal_error_response():
    return jsonify({"error": "Internal server error."}), 500

@app.errorhandler(413)
def too_large(e):
    return error_response("Uploaded file(s) too large (limit 50MB total).", 413)

def parse_files(files, declared_type="unknown", session_id=None, user_id=None) -> list:
    parsed_docs = []
    for file in files:
        # Fixed: Path traversal vulnerability
        filename = secure_filename(file.filename.lower())
        if not filename:
            continue
            
        temp_path = os.path.join(config.UPLOAD_DIR, f"{uuid.uuid4().hex}_{filename}")
        file.save(temp_path)
        
        pages = []
        try:
            if filename.endswith('.pdf'):
                pages = pdf_parsing.extract_text(temp_path)
            elif filename.endswith('.docx'):
                pages = docx_parsing.extract_text(temp_path)
            elif filename.endswith('.txt'):
                with open(temp_path, "r", encoding="utf-8", errors="ignore") as f:
                    pages = [{"page": 1, "text": f.read(), "warnings": []}]
            full_text = "\n".join([p.get("text", "") for p in pages])
            clauses = split_pages_into_clauses(pages)
            doc_metadata = extract_document_metadata(full_text, filename, declared_type)
            doc_metadata["relationship_evidence"] = extract_relationship_evidence(
                full_text, doc_metadata.get("identifiers", [])
            )
            doc_metadata["filename"] = filename
            doc_metadata.setdefault("warnings", [])
            if session_id and user_id:
                user_key = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:20]
                source_dir = os.path.join(config.SESSIONS_DIR, user_key, session_id, declared_type)
                os.makedirs(source_dir, exist_ok=True)
                source_path = os.path.join(source_dir, f"{uuid.uuid4().hex}_{filename}")
                shutil.copy2(temp_path, source_path)
                doc_metadata["source_file"] = os.path.relpath(source_path, os.path.dirname(config.SESSIONS_DIR))
                sidecar_path = source_path + ".extraction.json"
                with open(sidecar_path, "w", encoding="utf-8") as sidecar:
                    json.dump({"filename": filename, "pages": pages}, sidecar, ensure_ascii=False, indent=2)
                doc_metadata["extraction_sidecar"] = os.path.relpath(sidecar_path, os.path.dirname(config.SESSIONS_DIR))
            doc_metadata["page_count"] = len(pages)
            doc_metadata["tables"] = [table for page in pages for table in page.get("tables", [])]
            for page in pages:
                for warning in page.get("warnings", []):
                    if warning not in doc_metadata["warnings"]:
                        doc_metadata["warnings"].append(warning)
            for c in clauses:
                c["source_doc"] = filename
                c["document_metadata"] = doc_metadata
            parsed_docs.extend(clauses)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
    return parsed_docs

@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "status": "ok",
        "service": "Sentra Engine Backend API",
        "health_check": "/api/health",
        "frontend": "http://localhost:5173"
    })

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/api/session", methods=["POST"])
@require_auth
def create_session():
    session = store.create(user_id=g.user_id)
    return jsonify({"session_id": session.session_id, "status": session.status})

@app.route("/api/upload", methods=["POST"])
@require_auth
def upload_documents():
    session_id = request.form.get("session_id")
    if not session_id:
        return error_response("Missing 'session_id'.")
        
    try:
        session = store.require(session_id, g.user_id)
    except KeyError:
        return error_response("Unknown session_id. Create a session first.", 404)
    except PermissionError:
        return error_response("Session not found or not owned by you.", 404)
        
    regulation_files = request.files.getlist("regulation")
    policy_files = request.files.getlist("policy")
    
    if not regulation_files or not policy_files:
        return error_response("Upload a Main Regulatory Document and at least one Policy / Master Circular document.")
        
    try:
        reg_docs = parse_files(regulation_files, "regulatory", session_id, g.user_id)
        policy_docs = parse_files(policy_files, "policy", session_id, g.user_id)
        
        dependency_graph = build_dependency_graph(policy_docs)
        
        result = pipeline_service.process_upload(
            session_id=session_id, 
            reg_docs=reg_docs, 
            policy_docs=policy_docs, 
            dependency_graph=dependency_graph,
            user_id=g.user_id,
        )
        
        if result.get("status") == "error":
            return internal_error_response()
            
        return jsonify({
            "session_id": session_id, 
            "status": "completed",
            "policy_clause_count": len(policy_docs),
            "regulation_clause_count": len(reg_docs),
            "metrics": result.get("ingestion_metrics", {})
        })
    except Exception as e:
        logger.error(traceback.format_exc())
        return internal_error_response()

@app.route("/api/analyze", methods=["POST"])
@require_auth
def analyze():
    payload = request.get_json(silent=True) or {}
    session_id = payload.get("session_id")
    reg_clause_id = payload.get("regulatory_clause_id")
    
    if not session_id:
        return error_response("Missing 'session_id'.")

    try:
        store.require(session_id, g.user_id)
    except (KeyError, PermissionError):
        return error_response("Session not found or not owned by you.", 404)
        
    try:
        # If specific clause requested, return just that one
        if reg_clause_id:
            result = impact_analyzer.analyze_regulatory_impact(session_id, reg_clause_id)
            if result.get("status") == "error":
                return internal_error_response()
            return jsonify(result)
            
        # BULK ANALYSIS: Fetch all impacts for the frontend
        with driver.session() as session:
            res = session.run(
                "MATCH (r:RegulatoryClause {session_id: $sid}) RETURN r.id as id, r.text as text", 
                {"sid": session_id}
            )
            triggers = [{"id": rec["id"], "text": rec["text"]} for rec in res]
            
        aggregated_results = []
        for t in triggers:
            impact = impact_analyzer.analyze_regulatory_impact(session_id, t["id"])
            
            # Reshape direct impacts into a dict keyed by policy_id for the frontend
            direct_dict = {}
            for d in impact.get("direct_impacts", []):
                direct_dict[d["policy_id"]] = {
                    "relationship": d["relationship"],
                    "text": d["text"],
                    "reasoning": d["reasoning"]
                }
                
            aggregated_results.append({
                "trigger_id": t["id"],
                "trigger_text": t["text"],
                "direct": direct_dict,
                "indirect": impact.get("indirect_impacts", [])
            })
            
        return jsonify({"result": aggregated_results})
        
    except Exception as e:
        logger.error(traceback.format_exc())
        return internal_error_response()

@app.route("/api/documents", methods=["GET"])
@require_auth
def get_user_documents():
    """Returns the authenticated user's saved documents from the registry."""
    from flask import g
    docs = document_registry.list_user_documents(g.user_id)
    return jsonify({"status": "success", "documents": docs})


@app.route("/api/chat/conversations", methods=["GET"])
@require_auth
def list_chat_conversations():
    conversations = chat_transcript_store.list_conversations(g.user_id)
    return jsonify({"status": "success", "conversations": conversations})


def _validate_selected_documents(user_id, raw_selected_documents, raw_selected_doc_ids=None):
    """Validate explicit document/version selections for chat & conversation endpoints."""
    if raw_selected_documents is not None and not isinstance(raw_selected_documents, list):
        return None, error_response("'selected_documents' must be a list.")
    if raw_selected_doc_ids is not None and not isinstance(raw_selected_doc_ids, list):
        return None, error_response("'selected_doc_ids' must be a list.")

    items_to_validate = list(raw_selected_documents or [])
    if raw_selected_doc_ids:
        existing_ids = {
            str(item.get("doc_id") if isinstance(item, dict) else item)
            for item in items_to_validate
        }
        for did in raw_selected_doc_ids:
            if str(did) not in existing_ids:
                items_to_validate.append({"doc_id": did})

    if not items_to_validate:
        return [], None

    vm = version_pipeline.get_user_version_manager(user_id)
    seen_keys = set()
    selected_documents = []
    for entry in items_to_validate:
        if isinstance(entry, dict):
            req_doc_id = entry.get("doc_id") or entry.get("document_id") or entry.get("id")
            req_version = entry.get("version") if entry.get("version") is not None else entry.get("version_num")
        else:
            req_doc_id = entry
            req_version = None
        if not req_doc_id or not isinstance(req_doc_id, str):
            return None, error_response("Each selected document must include a valid 'doc_id'.")

        owned_doc = document_registry.get_document(user_id, req_doc_id)
        if not owned_doc:
            return None, error_response(f"Selected document '{req_doc_id}' was not found or is not accessible.", 404)

        if req_version is not None:
            try:
                resolved_version = int(str(req_version).lower().lstrip("v"))
            except (TypeError, ValueError):
                return None, error_response(f"Invalid version '{req_version}' for document '{owned_doc['doc_id']}'.")
            if not vm.get_version(owned_doc["doc_id"], resolved_version):
                return None, error_response(
                    f"Selected version v{resolved_version} for document '{owned_doc['doc_id']}' was not found.",
                    404,
                )
        else:
            active_ver = vm.get_active_version(owned_doc["doc_id"])
            resolved_version = active_ver.version_num if active_ver else int(owned_doc.get("current_version") or 1)

        dedup_key = (owned_doc["doc_id"], resolved_version)
        if dedup_key not in seen_keys:
            seen_keys.add(dedup_key)
            req_role = entry.get("role") if isinstance(entry, dict) else None
            selected_documents.append({
                "doc_id": owned_doc["doc_id"],
                "version": resolved_version,
                "doc_type": owned_doc.get("doc_type", "policy"),
                "filename": owned_doc.get("filename") or owned_doc.get("title") or owned_doc["doc_id"],
                "title": owned_doc.get("title") or owned_doc.get("filename") or owned_doc["doc_id"],
                **({"role": str(req_role).strip().lower()} if req_role else {}),
            })
    return selected_documents, None


@app.route("/api/chat/conversations", methods=["POST"])
@require_auth
def create_chat_conversation():
    payload = request.get_json(silent=True) or {}
    selected_documents, sel_err = _validate_selected_documents(
        g.user_id,
        payload.get("selected_documents"),
        payload.get("selected_doc_ids"),
    )
    if sel_err:
        return sel_err

    requested_doc_id = payload.get("doc_id")
    doc_id = ""
    policy_version = 0
    if requested_doc_id:
        doc = document_registry.get_document(g.user_id, requested_doc_id)
        if not doc:
            return error_response("Select a document that belongs to your account.", 404)
        doc_id = doc["doc_id"]
        try:
            policy_version = int(payload.get("policy_version") or doc.get("current_version") or 1)
        except (TypeError, ValueError):
            return error_response("'policy_version' must be a valid version number.")
        version_manager = version_pipeline.get_user_version_manager(g.user_id)
        if not version_manager.get_version(doc_id, policy_version):
            return error_response("The selected document version was not found.", 404)
    elif selected_documents:
        doc_id = selected_documents[0]["doc_id"]
        policy_version = int(selected_documents[0]["version"] or 1)

    requested_baseline_id = payload.get("baseline_id")
    baseline_id = None
    if requested_baseline_id:
        baseline = document_registry.get_regulatory_baseline(g.user_id, requested_baseline_id)
        if not baseline:
            return error_response("The selected regulatory baseline was not found.", 404)
        baseline_id = baseline["baseline_id"]
    elif doc_id:
        baseline = document_registry.get_active_regulatory_baseline(g.user_id)
        baseline_id = baseline["baseline_id"] if baseline else None

    conversation = chat_transcript_store.create_conversation(
        user_id=g.user_id,
        doc_id=doc_id,
        policy_version=policy_version,
        baseline_id=baseline_id,
        selected_documents=selected_documents,
        title=payload.get("title"),
    )
    return jsonify({"status": "success", "conversation": conversation}), 201


@app.route("/api/chat/conversations/<conversation_id>/messages", methods=["POST"])
@require_auth
def save_chat_conversation_message(conversation_id):
    """Recovery endpoint allowing the client to retry saving an assistant message after a transient save failure."""
    payload = request.get_json(silent=True) or {}
    content = payload.get("content")
    if not content or not isinstance(content, str):
        return error_response("Missing assistant message 'content'.")
    ok = chat_transcript_store.add_assistant_message(
        user_id=g.user_id,
        conversation_id=conversation_id,
        content=content,
        sources=payload.get("sources") or [],
        metadata=payload.get("metadata") or {},
    )
    if not ok:
        return error_response("Conversation not found.", 404)
    return jsonify({"status": "success", "conversation_id": conversation_id, "persisted": True})


@app.route("/api/chat/conversations/<conversation_id>", methods=["GET"])
@require_auth
def get_chat_conversation(conversation_id):
    conversation = chat_transcript_store.get_conversation(g.user_id, conversation_id)
    if not conversation:
        return error_response("Conversation not found.", 404)
    return jsonify({"status": "success", "conversation": conversation})


@app.route("/api/chat/conversations/<conversation_id>", methods=["DELETE"])
@require_auth
def delete_chat_conversation(conversation_id):
    if not chat_transcript_store.delete_conversation(g.user_id, conversation_id):
        return error_response("Conversation not found.", 404)
    return jsonify({"status": "success", "conversation_id": conversation_id})


def _extract_persisted_metadata(context_used):
    if not isinstance(context_used, dict):
        return {}
    keep_keys = (
        "mode",
        "evidence_strength",
        "grounding_valid",
        "abstained",
        "abstention_reason",
        "clarification_requested",
        "selected_documents",
        "comparison_direction",
        "comparison_coverage",
        "comparison_report",
        "version_report",
        "version_labels",
        "structured_answer",
        "orchestration_plan",
        "orchestration_metrics",
    )
    return {k: context_used[k] for k in keep_keys if k in context_used and context_used[k] is not None}


@app.route("/api/chat", methods=["POST"])
@require_auth
def chat_endpoint():
    payload = request.get_json(silent=True) or {}
    session_id = payload.get("session_id")
    message = (payload.get("message") or "").strip()
    chat_history = payload.get("chat_history", [])
    conversation_id = payload.get("conversation_id")
    doc_id = payload.get("doc_id")
    policy_version = payload.get("policy_version")
    baseline_id = payload.get("baseline_id")
    raw_selected_documents = payload.get("selected_documents")
    raw_selected_doc_ids = payload.get("selected_doc_ids")
    retry_last_user = bool(payload.get("retry_last_user", False))

    if not session_id or not message:
        return error_response("Missing 'session_id' or 'message'.")

    try:
        store.require(session_id, g.user_id)
    except (KeyError, PermissionError):
        return error_response("Session not found or not owned by you.", 404)

    user_id = g.user_id

    # Validate any explicitly selected documents (IDs + optional versions) up front
    # so the backend never silently falls back to unselected documents.
    selected_documents, sel_err = _validate_selected_documents(
        user_id, raw_selected_documents, raw_selected_doc_ids
    )
    if sel_err:
        return sel_err

    # A saved conversation owns its document/version/baseline context and its
    # history; never accept another user's context or client-invented history.
    if conversation_id:
        turn = chat_transcript_store.begin_turn(
            user_id=g.user_id,
            conversation_id=conversation_id,
            user_message=message,
            history_limit=CHAT_HISTORY_MAX_MESSAGES,
            selected_documents=selected_documents if selected_documents else None,
            retry_existing=retry_last_user,
        )
        if not turn:
            return error_response("Conversation not found.", 404)
        saved_conversation, chat_history = turn
        if not selected_documents:
            saved_sel = saved_conversation.get("selected_documents") or []
            if saved_sel:
                selected_documents = saved_sel
            elif saved_conversation.get("doc_id"):
                doc_id = saved_conversation["doc_id"]
                policy_version = saved_conversation["policy_version"]
                baseline_id = saved_conversation["baseline_id"]

    # If doc_id provided, validate ownership before answering
    if doc_id:
        owned_doc = document_registry.get_document(user_id, doc_id)
        if not owned_doc:
            return error_response("Document not found or not owned by you.", 404)
        doc_id = owned_doc["doc_id"]

    if baseline_id:
        owned_base = document_registry.get_regulatory_baseline(user_id, baseline_id)
        if owned_base:
            baseline_id = owned_base["baseline_id"]

    if policy_version is not None:
        try:
            policy_version = int(str(policy_version).lower().lstrip("v"))
        except (ValueError, TypeError):
            policy_version = None

    try:
        result = chat_service.generate_response(
            session_id, message, chat_history,
            doc_id=doc_id, user_id=user_id,
            policy_version=policy_version, baseline_id=baseline_id,
            selected_documents=selected_documents or None,
        )
        if result.get("status") == "error":
            if result.get("code") in (400, 403, 404):
                return error_response(result.get("message") or "Invalid document selection.", result["code"])
            return internal_error_response()
        if conversation_id:
            persisted_meta = _extract_persisted_metadata(result.get("context_used"))
            persisted = chat_transcript_store.add_assistant_message(
                user_id=g.user_id,
                conversation_id=conversation_id,
                content=result.get("answer", ""),
                sources=result.get("sources", []),
                metadata=persisted_meta,
            )
            result["conversation_id"] = conversation_id
            result["persisted"] = persisted
        return jsonify(result)
    except Exception as e:
        logger.error(traceback.format_exc())
        return internal_error_response()

@app.route("/api/graph/<session_id>", methods=["GET"])
@require_auth
def get_graph_data(session_id):
    if not driver:
        return error_response("Graph database is currently offline.", 503)

    try:
        store.require(session_id, g.user_id)
    except (KeyError, PermissionError):
        return error_response("Session not found or not owned by you.", 404)
        
    try:
        with driver.session() as session:
            query = """
            MATCH (n) WHERE n.session_id = $sid
            OPTIONAL MATCH (n)-[r]->(m)
            WHERE m.session_id = $sid
              AND (r IS NULL OR type(r) <> 'CONFLICTS_WITH' OR r.conflict_evidence_verified = true)
            RETURN n, r, m
            """
            result = session.run(query, {"sid": session_id})
            
            nodes, edges = {}, []

            def graph_node_id(node):
                label = next(iter(node.labels), "Clause")
                return f"{label}:{node['id']}"

            for record in result:
                n, r, m = record.get("n"), record.get("r"), record.get("m")
                
                if n and graph_node_id(n) not in nodes:
                    node_key = graph_node_id(n)
                    node_type = next(iter(n.labels), "Clause")
                    short_type = "Main Regulatory" if node_type in ("RegulatoryClause", "RegulatoryDocument") else "Policy / Master Circular"
                    nodes[node_key] = {
                        "id": node_key,
                        "clause_id": n["id"],
                        "label": n.get("title") if node_type == "RegulatoryDocument" else f"{short_type} {n.get('section') or n['id']}",
                        "group": node_type,
                        "text": (n.get("text") or n.get("title") or "")[:200],
                    }
                if m and graph_node_id(m) not in nodes:
                    node_key = graph_node_id(m)
                    node_type = next(iter(m.labels), "Clause")
                    short_type = "Main Regulatory" if node_type in ("RegulatoryClause", "RegulatoryDocument") else "Policy / Master Circular"
                    nodes[node_key] = {
                        "id": node_key,
                        "clause_id": m["id"],
                        "label": m.get("title") if node_type == "RegulatoryDocument" else f"{short_type} {m.get('section') or m['id']}",
                        "group": node_type,
                        "text": (m.get("text") or m.get("title") or "")[:200],
                    }
                    
                if r:
                    edges.append({
                        "source": graph_node_id(n),
                        "target": graph_node_id(m),
                        "label": r.type,
                        "color": "#C0392B" if r.type == "CONFLICTS_WITH" else "#2ECC71" if r.type == "COMPLIES_WITH" else "#3498DB" if r.type == "SUPPORTS" else "#F39C12" if r.type == "IS_REDUNDANT" else "#BDC3C7"
                    })
            return jsonify({"nodes": list(nodes.values()), "links": edges, "edges": edges})
    except Exception as e:
        logger.error(f"Graph fetch failed: {e}")
        return internal_error_response()

@app.route("/api/risk/<session_id>", methods=["GET"])
@require_auth
def get_document_risk(session_id):
    """Returns aggregate compliance risk score for the session."""
    try:
        store.require(session_id, g.user_id)
        result = compute_document_risk(session_id)
        if not result:
            return error_response("No graph data found for this session.", 404)
        return jsonify(result)
    except Exception as e:
        if isinstance(e, (KeyError, PermissionError)):
            return error_response("Session not found or not owned by you.", 404)
        logger.error(f"Risk computation failed: {e}")
        return internal_error_response()


@app.route("/api/risk/<session_id>/<clause_id>", methods=["GET"])
@require_auth
def get_clause_risk(session_id, clause_id):
    """Returns risk score for a specific policy clause."""
    try:
        store.require(session_id, g.user_id)
        result = compute_clause_risk(session_id, clause_id)
        if not result:
            return error_response("Clause not found.", 404)
        return jsonify(result)
    except Exception as e:
        if isinstance(e, (KeyError, PermissionError)):
            return error_response("Session not found or not owned by you.", 404)
        logger.error(f"Clause risk computation failed: {e}")
        return internal_error_response()


@app.route("/api/crossfire/<session_id>", methods=["GET"])
@require_auth
def get_crossfire(session_id):
    """Finds policy clauses caught between contradictory regulatory demands."""
    try:
        store.require(session_id, g.user_id)
        crossfire = detect_regulatory_crossfire(session_id)
        clusters = detect_co_impact_clusters(session_id)
        return jsonify({
            "crossfire": crossfire,
            "co_impact_clusters": clusters,
        })
    except Exception as e:
        if isinstance(e, (KeyError, PermissionError)):
            return error_response("Session not found or not owned by you.", 404)
        logger.error(f"Cross-impact detection failed: {e}")
        return internal_error_response()


@app.route("/api/graph/<session_id>/neighbourhood/<clause_id>", methods=["GET"])
@require_auth
def get_clause_neighbourhood(session_id, clause_id):
    """Returns the 1-hop neighbourhood of a specific clause for progressive graph exploration."""
    try:
        store.require(session_id, g.user_id)
        with driver.session() as session:
            result = session.run(
                """
                MATCH (center {id: $cid, session_id: $sid})
                OPTIONAL MATCH (center)-[r]-(neighbour)
                WHERE neighbour.session_id = $sid
                  AND (r IS NULL OR type(r) <> 'CONFLICTS_WITH' OR r.conflict_evidence_verified = true)
                RETURN center, r, neighbour, labels(center) AS center_labels, 
                       CASE WHEN neighbour IS NOT NULL THEN labels(neighbour) ELSE [] END AS neighbour_labels
                """,
                {"cid": clause_id, "sid": session_id}
            )
            
            nodes, edges = {}, []
            for record in result:
                center = record.get("center")
                r = record.get("r")
                neighbour = record.get("neighbour")
                center_labels = record.get("center_labels", [])
                neighbour_labels = record.get("neighbour_labels", [])
                
                if center and center["id"] not in nodes:
                    nodes[center["id"]] = {
                        "id": center["id"],
                        "label": center.get("section", center["id"]),
                        "group": center_labels[0] if center_labels else "Unknown",
                        "text": center.get("text", "")[:200],
                    }
                if neighbour and neighbour["id"] not in nodes:
                    nodes[neighbour["id"]] = {
                        "id": neighbour["id"],
                        "label": neighbour.get("section", neighbour["id"]),
                        "group": neighbour_labels[0] if neighbour_labels else "Unknown",
                        "text": neighbour.get("text", "")[:200],
                    }
                
                if r and center and neighbour:
                    edge_color = "#C0392B" if r.type == "CONFLICTS_WITH" else "#2ECC71" if r.type == "COMPLIES_WITH" else "#3498DB" if r.type == "SUPPORTS" else "#F39C12" if r.type == "DEPENDS_ON" else "#BDC3C7"
                    edges.append({
                        "source": center["id"],
                        "target": neighbour["id"],
                        "label": r.type,
                        "color": edge_color,
                    })
            
            return jsonify({"nodes": list(nodes.values()), "links": edges, "center": clause_id})
    except Exception as e:
        if isinstance(e, (KeyError, PermissionError)):
            return error_response("Session not found or not owned by you.", 404)
        logger.error(f"Neighbourhood fetch failed: {e}")
        return internal_error_response()
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
