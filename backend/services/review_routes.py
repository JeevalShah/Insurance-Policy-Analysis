"""
review_routes.py

Flask Blueprint for the isolated Reviews / Sign-Off workflow:
- POST  /api/reviews
- GET   /api/reviews
- PATCH /api/reviews/<review_id>
- GET   /api/reviews/<review_id>/history
- GET   /api/reviews/count
"""

from flask import Blueprint, g, jsonify, request

from .auth_service import require_auth
from .review_store import review_store

review_bp = Blueprint("reviews", __name__)


def _fallback_actor() -> str:
    user = getattr(g, "current_user", None) or {}
    return (user.get("username") or user.get("email") or "Reviewer").strip()


@review_bp.route("", methods=["POST"])
@require_auth
def flag_for_review():
    payload = request.get_json(silent=True) or {}
    graph_id = payload.get("graph_id")
    if not graph_id or not str(graph_id).strip():
        return jsonify({"error": "graph_id is required"}), 400

    try:
        item, already_flagged = review_store.flag_item(
            user_id=g.user_id,
            graph_id=str(graph_id),
            clause_id=payload.get("clause_id"),
            title_summary=payload.get("title_summary", ""),
            change_type=payload.get("change_type", "FLAGGED"),
            severity=payload.get("severity", "MEDIUM"),
            assigned_to=payload.get("assigned_to", ""),
            actor_name=payload.get("actor_name"),
            comment=payload.get("comment", ""),
            fallback_actor=_fallback_actor(),
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    status_code = 200 if already_flagged else 201
    return jsonify({
        "status": "success",
        "already_flagged": already_flagged,
        "item": item,
    }), status_code


@review_bp.route("", methods=["GET"])
@require_auth
def list_reviews():
    status_filter = request.args.get("status")
    graph_id_filter = request.args.get("graph_id")
    try:
        items = review_store.list_items(
            user_id=g.user_id,
            status=status_filter,
            graph_id=graph_id_filter,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify({"items": items}), 200


@review_bp.route("/count", methods=["GET"])
@require_auth
def get_review_count():
    counts = review_store.get_counts(user_id=g.user_id)
    return jsonify(counts), 200


@review_bp.route("/<review_id>", methods=["PATCH"])
@require_auth
def update_review(review_id: str):
    payload = request.get_json(silent=True) or {}
    to_status = payload.get("status")
    if not to_status:
        return jsonify({"error": "status is required"}), 400

    try:
        item = review_store.update_status(
            user_id=g.user_id,
            review_id=review_id,
            to_status=str(to_status),
            actor_name=payload.get("actor_name") or payload.get("reviewer_name"),
            comment=payload.get("comment", ""),
            fallback_actor=_fallback_actor(),
        )
    except LookupError as exc:
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify({"status": "success", "item": item}), 200


@review_bp.route("/<review_id>/history", methods=["GET"])
@require_auth
def get_review_history(review_id: str):
    try:
        history = review_store.get_history(user_id=g.user_id, review_id=review_id)
    except LookupError as exc:
        return jsonify({"error": str(exc)}), 404

    return jsonify({"history": history}), 200
