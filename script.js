/* ============================================================
   MedPrep AI — Frontend Logic
   Chat interactions, agent routing visualization, and markdown
   ============================================================ */

const API_BASE = "";
let sessionId = crypto.randomUUID();
let isWaiting = false;

// ---------- DOM References ----------
const chatMessages = document.getElementById("chatMessages");
const chatInput = document.getElementById("chatInput");
const btnSend = document.getElementById("btnSend");
const welcomeScreen = document.getElementById("welcomeScreen");
const suggestionGrid = document.getElementById("suggestionGrid");
const sidebar = document.getElementById("sidebar");

// ---------- Agent ID → sidebar card mapping ----------
const AGENT_MAP = {
    ADMISSION: "admission",
    SURGERY_PREP: "surgery",
    DISCHARGE: "discharge",
    FOLLOWUP: "followup",
    GENERAL: null,
};

// ---------- Initialise ----------
document.addEventListener("DOMContentLoaded", () => {
    loadSuggestions();
    chatInput.addEventListener("input", autoResize);
    chatInput.addEventListener("keydown", handleKeyDown);
});

// ---------- Suggestions ----------
async function loadSuggestions() {
    try {
        const res = await fetch(`${API_BASE}/api/suggestions`);
        const data = await res.json();
        renderSuggestions(data.suggestions);
    } catch {
        renderSuggestions([
            { text: "What documents do I need for hospital admission?", icon: "📋", category: "Admission" },
            { text: "What should I pack before surgery?", icon: "🎒", category: "Surgery Prep" },
            { text: "What happens during the discharge process?", icon: "📄", category: "Discharge" },
            { text: "What follow-up care is needed after hospitalisation?", icon: "🩺", category: "Follow-up" },
        ]);
    }
}

function renderSuggestions(suggestions) {
    suggestionGrid.innerHTML = suggestions
        .map(
            (s) => `
        <div class="suggestion-card" onclick="useSuggestion('${escapeAttr(s.text)}')">
            <div class="suggestion-icon">${s.icon}</div>
            <div class="suggestion-content">
                <div class="suggestion-category">${s.category}</div>
                <div class="suggestion-text">${s.text}</div>
            </div>
        </div>
    `
        )
        .join("");
}

function useSuggestion(text) {
    chatInput.value = text;
    autoResize();
    updateSendButton();
    sendMessage();
}

// ---------- Input Handling ----------
function autoResize() {
    chatInput.style.height = "auto";
    chatInput.style.height = Math.min(chatInput.scrollHeight, 120) + "px";
    updateSendButton();
}

function updateSendButton() {
    btnSend.disabled = !chatInput.value.trim() || isWaiting;
}

function handleKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        if (!btnSend.disabled) sendMessage();
    }
}

// ---------- Send Message ----------
async function sendMessage() {
    const text = chatInput.value.trim();
    if (!text || isWaiting) return;

    // Hide welcome screen
    if (welcomeScreen) {
        welcomeScreen.style.display = "none";
    }

    // Render user bubble
    appendMessage("user", text);

    // Clear input
    chatInput.value = "";
    autoResize();
    isWaiting = true;
    updateSendButton();

    // Show typing indicator
    showTyping();

    // Highlight supervisor in sidebar
    highlightAgent("supervisor");

    try {
        const res = await fetch(`${API_BASE}/api/chat`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ message: text, session_id: sessionId }),
        });

        const data = await res.json();
        hideTyping();

        if (data.error) {
            appendMessage("assistant", `⚠️ Error: ${data.error}`, {
                name: "System",
                icon: "⚠️",
                color: "#EF4444",
            });
        } else {
            // Highlight the specialist agent
            const sidebarKey = AGENT_MAP[data.agent.id];
            if (sidebarKey) highlightAgent(sidebarKey);

            appendMessage("assistant", data.response, data.agent);
        }
    } catch (err) {
        hideTyping();
        appendMessage("assistant", `⚠️ Network error. Please ensure the server is running on http://localhost:5000`, {
            name: "System",
            icon: "⚠️",
            color: "#EF4444",
        });
    }

    isWaiting = false;
    updateSendButton();
    chatInput.focus();
}

// ---------- Message Rendering ----------
function appendMessage(role, text, agentInfo = null) {
    const row = document.createElement("div");
    row.className = `message-row ${role}`;

    const avatar = document.createElement("div");
    avatar.className = "message-avatar";

    const body = document.createElement("div");
    body.className = "message-body";

    const meta = document.createElement("div");
    meta.className = "message-meta";

    const sender = document.createElement("span");
    sender.className = "message-sender";

    if (role === "user") {
        avatar.textContent = "U";
        sender.textContent = "You";
    } else {
        avatar.innerHTML = agentInfo ? agentInfo.icon : "🤖";
        sender.textContent = agentInfo ? agentInfo.name : "Assistant";

        if (agentInfo && agentInfo.name !== "System") {
            const badge = document.createElement("span");
            badge.className = "message-agent-badge";
            badge.style.background = agentInfo.color || "#6C63FF";
            badge.textContent = agentInfo.name;
            meta.appendChild(badge);
        }
    }

    meta.prepend(sender);

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    bubble.innerHTML = role === "user" ? escapeHtml(text) : formatMarkdown(text);

    const time = document.createElement("div");
    time.className = "message-time";
    time.textContent = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

    body.appendChild(meta);
    body.appendChild(bubble);
    body.appendChild(time);

    row.appendChild(avatar);
    row.appendChild(body);

    chatMessages.appendChild(row);
    scrollToBottom();
}

// ---------- Typing Indicator ----------
function showTyping() {
    const div = document.createElement("div");
    div.className = "typing-indicator";
    div.id = "typingIndicator";

    const avatar = document.createElement("div");
    avatar.className = "message-avatar";
    avatar.style.background = "var(--accent-gradient)";
    avatar.style.color = "white";
    avatar.innerHTML = "🤖";

    const dots = document.createElement("div");
    dots.className = "typing-dots";
    dots.innerHTML = `
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
    `;

    const label = document.createElement("span");
    label.className = "typing-label";
    label.textContent = "Routing to specialist agent…";

    div.appendChild(avatar);
    div.appendChild(dots);
    div.appendChild(label);
    chatMessages.appendChild(div);
    scrollToBottom();
}

function hideTyping() {
    const el = document.getElementById("typingIndicator");
    if (el) el.remove();
}

// ---------- Agent Highlighting ----------
function highlightAgent(agentKey) {
    // Remove all highlights first
    document.querySelectorAll(".agent-card").forEach((card) => {
        card.classList.remove("highlight");
        card.querySelector(".agent-status").classList.remove("active");
    });

    // Supervisor is always active
    const supervisorCard = document.querySelector('[data-agent="supervisor"]');
    if (supervisorCard) {
        supervisorCard.querySelector(".agent-status").classList.add("active");
    }

    // Highlight the target agent
    const targetCard = document.querySelector(`[data-agent="${agentKey}"]`);
    if (targetCard) {
        targetCard.classList.add("highlight");
        targetCard.querySelector(".agent-status").classList.add("active");
    }
}

// ---------- Reset Chat ----------
async function resetChat() {
    try {
        await fetch(`${API_BASE}/api/reset`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ session_id: sessionId }),
        });
    } catch {}

    sessionId = crypto.randomUUID();
    chatMessages.innerHTML = "";

    // Re-add welcome screen
    const welcome = document.createElement("div");
    welcome.className = "welcome-screen";
    welcome.id = "welcomeScreen";
    welcome.innerHTML = `
        <div class="welcome-icon">
            <div class="pulse-ring"></div>
            <div class="welcome-cross">
                <svg width="48" height="48" viewBox="0 0 48 48" fill="none">
                    <rect x="8" y="18" width="32" height="12" rx="3" fill="url(#grad1)"/>
                    <rect x="18" y="8" width="12" height="32" rx="3" fill="url(#grad1)"/>
                    <defs>
                        <linearGradient id="grad1" x1="0" y1="0" x2="48" y2="48">
                            <stop offset="0%" stop-color="#6C63FF"/>
                            <stop offset="100%" stop-color="#FF6584"/>
                        </linearGradient>
                    </defs>
                </svg>
            </div>
        </div>
        <h2>Welcome to MedPrep AI</h2>
        <p>I'm your multi-agent hospital preparation assistant. Ask me anything about getting ready for a hospital visit.</p>
        <div class="suggestion-grid" id="suggestionGrid"></div>
    `;

    chatMessages.appendChild(welcome);
    loadSuggestions();

    // Reset sidebar highlights
    document.querySelectorAll(".agent-card").forEach((card) => {
        card.classList.remove("highlight");
        card.querySelector(".agent-status").classList.remove("active");
    });
    const supervisorCard = document.querySelector('[data-agent="supervisor"]');
    if (supervisorCard) {
        supervisorCard.querySelector(".agent-status").classList.add("active");
    }
}

// ---------- Sidebar Toggle ----------
function toggleSidebar() {
    sidebar.classList.toggle("mobile-open");
}

// ---------- Markdown Formatting ----------
function formatMarkdown(text) {
    let html = escapeHtml(text);

    // Bold **text**
    html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    // Italic *text*
    html = html.replace(/(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)/g, "<em>$1</em>");

    // Headers ### ## #
    html = html.replace(/^#### (.+)$/gm, "<h4>$1</h4>");
    html = html.replace(/^### (.+)$/gm, "<h3>$1</h3>");
    html = html.replace(/^## (.+)$/gm, "<h3>$1</h3>");
    html = html.replace(/^# (.+)$/gm, "<h3>$1</h3>");

    // Unordered lists (• – - *)
    html = html.replace(/^[\s]*[•–\-\*]\s+(.+)$/gm, "<li>$1</li>");
    // Wrap consecutive <li>s in <ul>
    html = html.replace(/((?:<li>.*?<\/li>\n?)+)/g, "<ul>$1</ul>");

    // Numbered lists
    html = html.replace(/^\d+\.\s+(.+)$/gm, "<li>$1</li>");

    // Line breaks
    html = html.replace(/\n\n/g, "</p><p>");
    html = html.replace(/\n/g, "<br>");

    // Wrap in paragraph
    html = `<p>${html}</p>`;

    // Clean up empty paragraphs
    html = html.replace(/<p>\s*<\/p>/g, "");
    html = html.replace(/<p><ul>/g, "<ul>");
    html = html.replace(/<\/ul><\/p>/g, "</ul>");
    html = html.replace(/<p><h(\d)>/g, "<h$1>");
    html = html.replace(/<\/h(\d)><\/p>/g, "</h$1>");

    return html;
}

// ---------- Utilities ----------
function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
}

function escapeAttr(str) {
    return str.replace(/'/g, "\\'").replace(/"/g, "&quot;");
}

function scrollToBottom() {
    requestAnimationFrame(() => {
        chatMessages.scrollTop = chatMessages.scrollHeight;
    });
}
