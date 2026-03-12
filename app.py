"""
Flask API server for the Multi-Agent Healthcare Assistant.
Provides REST endpoints for the web frontend.
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from agents import run_assistant
from langchain_core.messages import HumanMessage, AIMessage
import os
import time

app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app)

# In-memory session storage (for demo purposes)
sessions: dict[str, list] = {}

AGENT_LABELS = {
    "ADMISSION": {"name": "Admission Specialist", "icon": "📋", "color": "#6C63FF"},
    "SURGERY_PREP": {"name": "Surgery Prep Specialist", "icon": "🏥", "color": "#FF6584"},
    "DISCHARGE": {"name": "Discharge Specialist", "icon": "📄", "color": "#43E97B"},
    "FOLLOWUP": {"name": "Follow-up Specialist", "icon": "🩺", "color": "#F8D800"},
    "GENERAL": {"name": "General Assistant", "icon": "💬", "color": "#00D2FF"},
}


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_message = data.get("message", "").strip()
    session_id = data.get("session_id", "default")

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    # Get or create session history
    if session_id not in sessions:
        sessions[session_id] = []

    history = sessions[session_id]

    try:
        response_text, agent_used = run_assistant(user_message, history)

        # Update session history
        history.append(HumanMessage(content=user_message))
        history.append(AIMessage(content=response_text))

        agent_info = AGENT_LABELS.get(agent_used, AGENT_LABELS["GENERAL"])

        return jsonify({
            "response": response_text,
            "agent": {
                "id": agent_used,
                "name": agent_info["name"],
                "icon": agent_info["icon"],
                "color": agent_info["color"],
            },
            "timestamp": time.time(),
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/reset", methods=["POST"])
def reset():
    data = request.get_json()
    session_id = data.get("session_id", "default")
    sessions.pop(session_id, None)
    return jsonify({"status": "ok"})


@app.route("/api/suggestions", methods=["GET"])
def suggestions():
    return jsonify({
        "suggestions": [
            {"text": "What documents do I need for hospital admission?", "icon": "📋", "category": "Admission"},
            {"text": "What should I pack before surgery?", "icon": "🎒", "category": "Surgery Prep"},
            {"text": "What happens during the discharge process?", "icon": "📄", "category": "Discharge"},
            {"text": "What follow-up care is needed after hospitalisation?", "icon": "🩺", "category": "Follow-up"},
            {"text": "How do I prepare for a cashless insurance claim?", "icon": "💳", "category": "Admission"},
            {"text": "What are warning signs after surgery?", "icon": "⚠️", "category": "Follow-up"},
        ]
    })


if __name__ == "__main__":
    print("\n[+] Healthcare AI Assistant Server")
    print("=" * 40)
    print("Open http://localhost:5000 in your browser\n")
    app.run(debug=True, port=5000)
