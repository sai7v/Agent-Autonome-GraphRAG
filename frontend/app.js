/**
 * GraphRAG — Frontend Application Logic
 * Handles file upload, chat, mode switching, and graph visualization.
 */

// --- State ---
const chatHistories = {}; // Maps docId -> innerHTML of messagesContainer

const state = {
    activeDocId: null,
    activeDocName: null,
    currentMode: 'graph',  // 'basic', 'graph', 'compare'
    isLoading: false,
    graphPanelOpen: false,
    messages: [],
};

// --- DOM Elements ---
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

const uploadZone = $('#uploadZone');
const fileInput = $('#fileInput');
const uploadProgress = $('#uploadProgress');
const progressFilename = $('#progressFilename');
const progressPercent = $('#progressPercent');
const progressFill = $('#progressFill');
const progressStatus = $('#progressStatus');
const documentsList = $('#documentsList');
const chatArea = $('#chatArea');
const messagesContainer = $('#messagesContainer');
const welcomeScreen = $('#welcomeScreen');
const questionInput = $('#questionInput');
const sendBtn = $('#sendBtn');
const activeDocEl = $('#activeDoc');
const toggleSidebar = $('#toggleSidebar');
const sidebar = $('#sidebar');
const modeToggle = $('#modeToggle');
const currentModeHint = $('#currentModeHint');
const toggleGraph = $('#toggleGraph');
const graphModal = $('#graphModal');
const closeGraph = $('#closeGraph');
const graphIframe = $('#graphIframe');
const statNodes = $('#statNodes');
const statEdges = $('#statEdges');
const statDensity = $('#statDensity');

// --- Initialize ---
document.addEventListener('DOMContentLoaded', () => {
    loadDocuments();
    setupEventListeners();
});

function setupEventListeners() {
    // Upload
    uploadZone.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', handleFileSelect);
    uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadZone.classList.add('drag-over');
    });
    uploadZone.addEventListener('dragleave', () => {
        uploadZone.classList.remove('drag-over');
    });
    uploadZone.addEventListener('drop', handleDrop);

    // Chat
    sendBtn.addEventListener('click', sendMessage);
    questionInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });
    questionInput.addEventListener('input', autoResize);

    // Mode toggle
    modeToggle.querySelectorAll('.mode-btn').forEach(btn => {
        btn.addEventListener('click', () => switchMode(btn.dataset.mode));
    });

    // Sidebar toggle
    toggleSidebar.addEventListener('click', () => {
        sidebar.classList.toggle('collapsed');
    });

    // Graph modal
    toggleGraph.addEventListener('click', () => {
        state.graphPanelOpen = !state.graphPanelOpen;
        graphModal.classList.toggle('open', state.graphPanelOpen);
        toggleGraph.classList.toggle('active', state.graphPanelOpen);
        if (state.graphPanelOpen && state.activeDocId) {
            loadGraphVisualization();
        }
    });
    closeGraph.addEventListener('click', closeGraphModal);
    graphModal.addEventListener('click', (e) => {
        if (e.target === graphModal) closeGraphModal();
    });
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && state.graphPanelOpen) closeGraphModal();
    });
}

// --- File Upload ---
function handleFileSelect(e) {
    const file = e.target.files[0];
    if (file) uploadFile(file);
}

function handleDrop(e) {
    e.preventDefault();
    uploadZone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file && file.name.toLowerCase().endsWith('.pdf')) {
        uploadFile(file);
    } else {
        alert('Veuillez uploader un fichier PDF.');
    }
}

async function uploadFile(file) {
    if (state.isLoading) return;
    state.isLoading = true;

    // Show progress
    uploadProgress.style.display = 'block';
    progressFilename.textContent = file.name;
    updateProgress(0, 'Préparation...');

    const formData = new FormData();
    formData.append('file', file);

    try {
        updateProgress(10, 'Upload du fichier...');
        
        // Simulate progress steps — real processing takes 5-10 minutes
        const progressSteps = [
            { pct: 20, msg: 'Extraction du texte...' },
            { pct: 35, msg: 'Découpage sémantique...' },
            { pct: 50, msg: 'Génération des embeddings...' },
            { pct: 65, msg: 'Construction du Knowledge Graph (5-10 min)...' },
            { pct: 70, msg: '⏳ Extraction des entités en cours...' },
            { pct: 75, msg: '⏳ Extraction des entités en cours...' },
            { pct: 78, msg: '⏳ Extraction des entités en cours...' },
            { pct: 80, msg: '⏳ Construction des relations...' },
            { pct: 82, msg: '⏳ Construction des relations...' },
            { pct: 85, msg: '⏳ Finalisation du graphe...' },
        ];

        let stepIdx = 0;
        const interval = setInterval(() => {
            if (stepIdx < progressSteps.length) {
                updateProgress(progressSteps[stepIdx].pct, progressSteps[stepIdx].msg);
                stepIdx++;
            }
        }, 8000);

        const response = await fetch('/api/upload', {
            method: 'POST',
            body: formData,
        });

        clearInterval(interval);

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || 'Upload failed');
        }

        const data = await response.json();
        updateProgress(100, 'Terminé !');

        setTimeout(() => {
            uploadProgress.style.display = 'none';
            loadDocuments();
            selectDocument(data.document.doc_id, data.document.doc_name);
        }, 1000);

    } catch (err) {
        console.error('Upload error:', err);
        updateProgress(0, `Erreur: ${err.message}`);
        progressFill.style.background = 'var(--red)';
        setTimeout(() => {
            uploadProgress.style.display = 'none';
            progressFill.style.background = '';
        }, 3000);
    } finally {
        state.isLoading = false;
        fileInput.value = '';
    }
}

function updateProgress(percent, status) {
    progressPercent.textContent = `${percent}%`;
    progressFill.style.width = `${percent}%`;
    progressStatus.textContent = status;
}

// --- Documents ---
async function loadDocuments() {
    try {
        const response = await fetch('/api/documents');
        const data = await response.json();
        renderDocuments(data.documents || []);
    } catch (err) {
        console.error('Error loading documents:', err);
    }
}

function renderDocuments(documents) {
    if (documents.length === 0) {
        documentsList.innerHTML = `
            <div class="empty-state">
                <p>Aucun document</p>
                <p class="empty-hint">Uploadez un PDF pour commencer</p>
            </div>
        `;
        return;
    }

    documentsList.innerHTML = documents.map(doc => `
        <div class="doc-card ${doc.doc_id === state.activeDocId ? 'active' : ''}" 
             data-doc-id="${doc.doc_id}" 
             data-doc-name="${doc.doc_name}"
             onclick="selectDocument('${doc.doc_id}', '${doc.doc_name.replace(/'/g, "\\'")}')">
            <div class="doc-card-name">${doc.doc_name}</div>
            <div class="doc-card-stats">
                <span class="doc-card-stat">📄 ${doc.total_pages} pages</span>
                <span class="doc-card-stat">🧩 ${doc.total_chunks} chunks</span>
                <span class="doc-card-stat">🔗 ${doc.graph_nodes} entités</span>
            </div>
            <button class="doc-card-delete" onclick="event.stopPropagation(); deleteDocument('${doc.doc_id}')" title="Supprimer">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="14" height="14">
                    <polyline points="3 6 5 6 21 6"/>
                    <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>
                </svg>
            </button>
        </div>
    `).join('');
}

function selectDocument(docId, docName) {
    // Save current chat history before switching
    if (state.activeDocId) {
        chatHistories[state.activeDocId] = messagesContainer.innerHTML;
    }

    state.activeDocId = docId;
    state.activeDocName = docName;

    // Update UI
    document.querySelectorAll('.doc-card').forEach(card => {
        card.classList.toggle('active', card.dataset.docId === docId);
    });

    activeDocEl.innerHTML = `
        <span class="active-doc-label">📄 ${docName}</span>
    `;

    // Enable input
    questionInput.disabled = false;
    sendBtn.disabled = false;
    questionInput.placeholder = `Posez une question sur "${docName}"...`;
    questionInput.focus();

    // Restore or clear messages
    welcomeScreen.style.display = 'none';
    if (chatHistories[docId]) {
        messagesContainer.innerHTML = chatHistories[docId];
    } else {
        messagesContainer.innerHTML = '';
        state.messages = [];
    }

    // Load graph if panel is open
    if (state.graphPanelOpen) {
        loadGraphVisualization();
    }
    
    setTimeout(() => scrollToBottom(), 10);
}

async function deleteDocument(docId) {
    if (!confirm('Supprimer ce document et toutes ses données ?')) return;

    try {
        await fetch(`/api/documents/${docId}`, { method: 'DELETE' });
        
        // Clear history from memory
        delete chatHistories[docId];
        
        if (state.activeDocId === docId) {
            state.activeDocId = null;
            state.activeDocName = null;
            questionInput.disabled = true;
            sendBtn.disabled = true;
            questionInput.placeholder = 'Posez une question sur votre document...';
            activeDocEl.innerHTML = '<span class="active-doc-label">Aucun document sélectionné</span>';
            messagesContainer.innerHTML = '';
            welcomeScreen.style.display = '';
        }
        loadDocuments();
    } catch (err) {
        console.error('Delete error:', err);
    }
}

// --- Chat ---
async function sendMessage() {
    const question = questionInput.value.trim();
    if (!question || !state.activeDocId || state.isLoading) return;

    state.isLoading = true;
    welcomeScreen.style.display = 'none';

    // Add user message
    addMessage('user', question);
    questionInput.value = '';
    autoResize();

    // Add typing indicator
    const typingId = addTypingIndicator();

    try {
        const response = await fetch('/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                doc_id: state.activeDocId,
                question: question,
                mode: state.currentMode,
            }),
        });

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || 'Chat request failed');
        }

        const data = await response.json();
        removeTypingIndicator(typingId);

        if (state.currentMode === 'compare') {
            addCompareMessage(data);
        } else {
            addAssistantMessage(data);
        }

    } catch (err) {
        console.error('Chat error:', err);
        removeTypingIndicator(typingId);
        addMessage('assistant', `❌ Erreur: ${err.message}`);
    } finally {
        state.isLoading = false;
    }
}

function addMessage(role, text) {
    const div = document.createElement('div');
    div.className = `message ${role}`;
    
    const avatarText = role === 'user' ? '👤' : '🤖';
    
    div.innerHTML = `
        <div class="message-avatar">${avatarText}</div>
        <div class="message-content">
            <div class="message-bubble">${role === 'assistant' ? renderMarkdown(text) : escapeHtml(text)}</div>
        </div>
    `;
    
    messagesContainer.appendChild(div);
    scrollToBottom();
}

function addAssistantMessage(data) {
    const div = document.createElement('div');
    div.className = 'message assistant';
    
    let metricsHtml = '';
    if (data.metrics) {
        metricsHtml = `
            <div class="message-metrics">
                <span class="metric">⏱️ <span class="metric-value">${data.metrics.time_seconds}s</span></span>
                <span class="metric">📄 <span class="metric-value">${data.metrics.chunks_retrieved}</span> chunks</span>
                ${data.metrics.entities_found > 0 ? `<span class="metric">🔗 <span class="metric-value">${data.metrics.entities_found}</span> entités</span>` : ''}
                ${data.metrics.relationships_found > 0 ? `<span class="metric">↔️ <span class="metric-value">${data.metrics.relationships_found}</span> relations</span>` : ''}
                <span class="metric">📊 <span class="metric-value">${data.metrics.mode}</span></span>
            </div>
        `;
    }

    let graphContextHtml = '';
    if (data.graph_data && data.graph_data.entities && data.graph_data.entities.length > 0) {
        const entitiesHtml = data.graph_data.entities.slice(0, 10).map(e => 
            `<span class="entity-tag ${e.type}">${e.name}</span>`
        ).join('');
        
        const relsHtml = data.graph_data.relationships ? data.graph_data.relationships.slice(0, 5).map(r =>
            `<div class="relation-item">${r.source} <span class="relation-arrow">→[${r.relation}]→</span> ${r.target}</div>`
        ).join('') : '';

        graphContextHtml = `
            <div class="graph-context-box">
                <div class="graph-context-title">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="14" height="14">
                        <circle cx="12" cy="12" r="3"/><circle cx="5" cy="6" r="2"/><circle cx="19" cy="6" r="2"/>
                        <line x1="7" y1="7" x2="10" y2="10"/><line x1="17" y1="7" x2="14" y2="10"/>
                    </svg>
                    Contexte du Knowledge Graph
                </div>
                <div>${entitiesHtml}</div>
                ${relsHtml ? `<div style="margin-top: 8px">${relsHtml}</div>` : ''}
            </div>
        `;
    }

    let sourcesHtml = '';
    if (data.sources && data.sources.length > 0) {
        const sourceItems = data.sources.map(s => `
            <div class="source-item">
                <span class="source-page">Page ${s.page}</span>
                ${s.section ? `<span style="color: var(--text-muted); font-size: 10px;">${s.section}</span>` : ''}
                <span class="source-score">${(s.score * 100).toFixed(0)}%</span>
                <div class="source-preview">${escapeHtml(s.text_preview)}</div>
            </div>
        `).join('');

        sourcesHtml = `
            <div class="message-sources">
                <button class="sources-toggle" onclick="this.nextElementSibling.classList.toggle('expanded'); this.textContent = this.nextElementSibling.classList.contains('expanded') ? '▼ Masquer les sources' : '▶ Voir les sources (${data.sources.length})'">
                    ▶ Voir les sources (${data.sources.length})
                </button>
                <div class="sources-list">${sourceItems}</div>
            </div>
        `;
    }

    div.innerHTML = `
        <div class="message-avatar">🤖</div>
        <div class="message-content">
            <div class="message-bubble">${renderMarkdown(data.answer)}</div>
            ${metricsHtml}
            ${graphContextHtml}
            ${sourcesHtml}
        </div>
    `;

    messagesContainer.appendChild(div);
    scrollToBottom();
}

function addCompareMessage(data) {
    const div = document.createElement('div');
    div.className = 'message assistant';

    const basicData = data.basic_rag;
    const graphData = data.graph_rag;

    div.innerHTML = `
        <div class="message-avatar">🤖</div>
        <div class="message-content">
            <div class="message-bubble">
                <p style="margin-bottom: 12px; font-weight: 600; color: var(--accent-tertiary);">Comparaison des deux modes RAG :</p>
                <div class="compare-container">
                    <div class="compare-column basic">
                        <div class="compare-header">
                            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="14" height="14">
                                <circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>
                            </svg>
                            Basic RAG
                        </div>
                        <div class="compare-body">${renderMarkdown(basicData.answer)}</div>
                        <div class="compare-metrics">
                            <span class="metric">⏱️ <span class="metric-value">${basicData.metrics.time_seconds}s</span></span>
                            <span class="metric">📄 <span class="metric-value">${basicData.metrics.chunks_retrieved}</span> chunks</span>
                        </div>
                    </div>
                    <div class="compare-column graph">
                        <div class="compare-header">
                            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="14" height="14">
                                <circle cx="12" cy="12" r="3"/><circle cx="5" cy="6" r="2"/><circle cx="19" cy="6" r="2"/>
                                <line x1="7" y1="7" x2="10" y2="10"/><line x1="17" y1="7" x2="14" y2="10"/>
                            </svg>
                            GraphRAG
                        </div>
                        <div class="compare-body">${renderMarkdown(graphData.answer)}</div>
                        <div class="compare-metrics">
                            <span class="metric">⏱️ <span class="metric-value">${graphData.metrics.time_seconds}s</span></span>
                            <span class="metric">📄 <span class="metric-value">${graphData.metrics.chunks_retrieved}</span> chunks</span>
                            <span class="metric">🔗 <span class="metric-value">${graphData.metrics.entities_found}</span> entités</span>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    `;

    messagesContainer.appendChild(div);
    scrollToBottom();
}

// --- Typing Indicator ---
let typingCounter = 0;

function addTypingIndicator() {
    const id = `typing-${++typingCounter}`;
    const div = document.createElement('div');
    div.className = 'message assistant';
    div.id = id;
    div.innerHTML = `
        <div class="message-avatar">🤖</div>
        <div class="message-content">
            <div class="message-bubble">
                <div class="typing-indicator">
                    <div class="typing-dot"></div>
                    <div class="typing-dot"></div>
                    <div class="typing-dot"></div>
                </div>
            </div>
        </div>
    `;
    messagesContainer.appendChild(div);
    scrollToBottom();
    return id;
}

function removeTypingIndicator(id) {
    const el = document.getElementById(id);
    if (el) el.remove();
}

// --- Mode Switching ---
function switchMode(mode) {
    state.currentMode = mode;
    modeToggle.querySelectorAll('.mode-btn').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.mode === mode);
    });
    
    const modeNames = { basic: 'Basic RAG', graph: 'GraphRAG', compare: 'Compare' };
    currentModeHint.textContent = `Mode: ${modeNames[mode]}`;
}

// --- Graph Visualization ---
function closeGraphModal() {
    state.graphPanelOpen = false;
    graphModal.classList.remove('open');
    toggleGraph.classList.remove('active');
}

async function loadGraphVisualization() {
    if (!state.activeDocId) return;

    try {
        // Load stats
        const statsRes = await fetch(`/api/graph/${state.activeDocId}/stats`);
        if (statsRes.ok) {
            const stats = await statsRes.json();
            statNodes.textContent = stats.nodes;
            statEdges.textContent = stats.edges;
            statDensity.textContent = stats.density;
        }

        // Load visualization
        graphIframe.src = `/api/graph/${state.activeDocId}`;
    } catch (err) {
        console.error('Graph load error:', err);
    }
}

// --- Utilities ---
function renderMarkdown(text) {
    if (typeof marked !== 'undefined') {
        return marked.parse(text || '');
    }
    return escapeHtml(text || '').replace(/\n/g, '<br>');
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function autoResize() {
    questionInput.style.height = 'auto';
    questionInput.style.height = Math.min(questionInput.scrollHeight, 120) + 'px';
}

function scrollToBottom() {
    chatArea.scrollTop = chatArea.scrollHeight;
}
