const API = '';
let token = localStorage.getItem('token') || '';
let refreshToken = localStorage.getItem('refreshToken') || '';
let currentUser = safeParse(localStorage.getItem('user')) || {};
let chatMode = 'rag';
let currentSessionId = '';

function safeParse(str) {
    try { return str && str !== 'undefined' ? JSON.parse(str) : null; }
    catch(e) { return null; }
}

// 初始化
document.addEventListener('DOMContentLoaded', () => {
    if (token) showApp();
    updateTime();
    setInterval(updateTime, 1000);
    
    // 输入框自动高度
    const chatInput = document.getElementById('chatInput');
    if (chatInput) {
        chatInput.addEventListener('input', function() {
            this.style.height = 'auto';
            this.style.height = Math.min(this.scrollHeight, 120) + 'px';
        });
    }
    
    // 拖拽上传
    const dropZone = document.getElementById('dropZone');
    if (dropZone) {
        dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('dragover'); });
        dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
        dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropZone.classList.remove('dragover');
            handleUpload(e.dataTransfer.files);
        });
    }
    
    // 主题初始化
    const savedTheme = localStorage.getItem('theme') || 'light';
    document.documentElement.setAttribute('data-theme', savedTheme);
});

function updateTime() {
    const el = document.getElementById('currentTime');
    if (!el) return;
    const now = new Date();
    el.textContent = now.toLocaleString('zh-CN', { year:'numeric', month:'2-digit', day:'2-digit', hour:'2-digit', minute:'2-digit' });
}

// 认证
function showRegister() { document.getElementById('loginForm').style.display='none'; document.getElementById('registerForm').style.display='block'; }
function showLogin() { document.getElementById('registerForm').style.display='none'; document.getElementById('loginForm').style.display='block'; }

async function handleLogin() {
    const username = document.getElementById('username').value.trim();
    const password = document.getElementById('password').value;
    if (!username || !password) { toast('请填写完整信息', 'error'); return; }
    try {
        const res = await fetch(`${API}/auth/login`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ username, password })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || '登录失败');
        saveTokens(data.data);
        toast('登录成功', 'success');
        showApp();
    } catch(e) { toast(e.message || '网络错误', 'error'); }
}

function saveTokens(data) {
    token = data.access_token;
    refreshToken = data.refresh_token || '';
    currentUser = data.user || {};
    localStorage.setItem('token', token);
    if (refreshToken) localStorage.setItem('refreshToken', refreshToken);
    localStorage.setItem('user', JSON.stringify(currentUser));
}

async function tryRefreshToken() {
    if (!refreshToken) return false;
    try {
        const res = await fetch(`${API}/auth/refresh`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ refresh_token: refreshToken })
        });
        if (!res.ok) return false;
        const data = await res.json();
        token = data.data.access_token;
        refreshToken = data.data.refresh_token || '';
        localStorage.setItem('token', token);
        if (refreshToken) localStorage.setItem('refreshToken', refreshToken);
        return true;
    } catch(e) { return false; }
}

async function handleRegister() {
    const username = document.getElementById('regUsername').value.trim();
    const email = document.getElementById('regEmail').value.trim();
    const password = document.getElementById('regPassword').value;
    if (!username || !password) { toast('请填写完整信息', 'error'); return; }
    if (password.length < 6) { toast('密码至少6位', 'error'); return; }
    try {
        const res = await fetch(`${API}/auth/register`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ username, email: email || undefined, password })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || '注册失败');
        toast('注册成功！请登录', 'success');
        showLogin();
    } catch(e) { toast(e.message || '注册失败', 'error'); }
}

function handleLogout() {
    token = ''; refreshToken = ''; currentUser = {};
    localStorage.removeItem('token');
    localStorage.removeItem('refreshToken');
    localStorage.removeItem('user');
    document.getElementById('appLayout').classList.remove('active');
    document.getElementById('loginPage').style.display = '';
    document.getElementById('password').value = '';
}

function showApp() {
    document.getElementById('loginPage').style.display = 'none';
    document.getElementById('appLayout').classList.add('active');
    document.getElementById('userName').textContent = currentUser.username || '用户';
    document.getElementById('userEmail').textContent = currentUser.email || '-';
    document.getElementById('userAvatar').textContent = (currentUser.username || 'U')[0].toUpperCase();
    loadStats(); loadDocuments();
}

// 导航
function switchView(name) {
    document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
    document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
    const viewEl = document.getElementById('view-' + name);
    if (viewEl) viewEl.classList.add('active');
    const navItem = document.querySelector(`.nav-item[data-view="${name}"]`);
    if (navItem) navItem.classList.add('active');
    const titles = { dashboard:'工作台', documents:'文档管理', chat:'AI 对话', sessions:'会话历史' };
    document.getElementById('pageTitle').textContent = titles[name] || name;
}

function toggleSidebar() {
    document.querySelector('.sidebar').classList.toggle('open');
}

// 主题切换
function toggleTheme() {
    const html = document.documentElement;
    const current = html.getAttribute('data-theme');
    const next = current === 'dark' ? 'light' : 'dark';
    html.setAttribute('data-theme', next);
    localStorage.setItem('theme', next);
    // 更新图标
    const icon = document.querySelector('.theme-toggle i');
    if (icon) icon.setAttribute('data-lucide', next === 'dark' ? 'moon' : 'sun');
    lucide.createIcons();
}

// 统计
async function loadStats() {
    try {
        const res = await authFetch(`${API}/documents/stats/overview`);
        const d = await res.json();
        if (d.data?.document_count != null) document.getElementById('statDocs').textContent = d.data.document_count;
        if (d.data?.chunk_count != null) document.getElementById('statChunks').textContent = d.data.chunk_count;
        document.getElementById('statChats').textContent = d.data?.chat_count ?? 0;
        document.getElementById('statUsers').textContent = d.data?.user_count ?? 0;
    } catch(e) { console.log('Stats load error'); }
}

// 文档管理
async function loadDocuments() {
    try {
        const res = await authFetch(`${API}/documents/list?page=1&page_size=50`);
        const data = await res.json();
        const tbody = document.getElementById('docTableBody');
        const items = data.data?.items || [];
        if (items.length === 0) {
            tbody.innerHTML = '<tr><td colspan="6"><div class="empty-state"><div class="icon"><i data-lucide="inbox"></i></div><h3>暂无文档</h3><p>请先上传文件</p></div></td></tr>';
            lucide.createIcons();
            return;
        }
        tbody.innerHTML = items.map(doc => {
            const ext = doc.filename.split('.').pop().toLowerCase();
            const typeClass = ['pdf','docx','txt','md'].includes(ext) ? ext : 'txt';
            const typeLabel = {pdf:'PDF',docx:'DOCX',txt:'TXT',md:'MD'}[ext] || ext.toUpperCase();
            return `
            <tr>
                <td><div class="file-name"><div class="file-icon ${typeClass}">${typeLabel}</div>${esc(doc.filename)}</div></td>
                <td>${esc(doc.file_type || '-')}</td>
                <td><span class="status-badge status-${doc.status === 'READY' ? 'ready' : doc.status === 'UPLOADED' || doc.status === 'PARSING' || doc.status === 'VECTORIZING' ? 'processing' : 'failed'}">${statusText(doc.status)}</span></td>
                <td>${formatSize(doc.file_size)}</td>
                <td>${doc.chunk_count || '-'}</td>
                <td><button class="btn btn-sm btn-ghost" style="color:var(--danger)" onclick="deleteDoc('${doc.id}')"><i data-lucide="trash-2"></i></button></td>
            </tr>`;
        }).join('');
        lucide.createIcons();
    } catch(e) { console.log('Doc list error'); }
}

async function handleUpload(files) {
    if (!files || files.length === 0) return;
    loading(true);
    for (const file of files) {
        const formData = new FormData();
        formData.append('file', file);
        try {
            const res = await authFetch(`${API}/documents/upload`, { method: 'POST', isFormData: true, body: formData });
            const d = await res.json();
            if (res.ok) toast(`${file.name} 上传成功`, 'success');
            else toast(`${file.name}: ${d.detail || '上传失败'}`, 'error');
        } catch(e) { toast(`${file.name}: 网络错误`, 'error'); }
    }
    loading(false);
    loadDocuments(); loadStats();
    document.getElementById('fileInput').value = '';
}

async function deleteDoc(id) {
    if (!confirm('确定删除此文档？')) return;
    try {
        await authFetch(`${API}/documents/${id}`, { method: 'DELETE' });
        toast('删除成功', 'success');
        loadDocuments(); loadStats();
    } catch(e) { toast('删除失败', 'error'); }
}

// 聊天
const modeConfig = {
    rag: { icon: 'search', title: 'RAG 增强问答', desc: '基于知识库检索 + 大模型生成，获得精准的参考来源回答', placeholder: '输入您的问题，例如：公司的报销流程是什么？' },
    agent: { icon: 'bot', title: 'Agent 智能对话', desc: 'AI Agent 自主规划任务、调用工具，处理复杂多步骤问题', placeholder: '描述您的任务，例如：帮我总结最近上传的文档要点' },
    search: { icon: 'book-open', title: '知识检索', desc: '直接从知识库中检索最相关的文档片段', placeholder: '输入检索关键词，例如：人工智能 技术架构' }
};

function switchChatMode(mode, el) {
    chatMode = mode;
    document.querySelectorAll('.chat-tab').forEach(t => t.classList.remove('active'));
    el.classList.add('active');
    const emptyState = document.getElementById('chatEmptyState');
    if (emptyState) {
        const cfg = modeConfig[mode] || modeConfig.rag;
        document.getElementById('emptyIcon').innerHTML = `<i data-lucide="${cfg.icon}"></i>`;
        document.getElementById('emptyTitle').textContent = cfg.title;
        document.getElementById('emptyDesc').textContent = cfg.desc;
        lucide.createIcons();
    }
    document.getElementById('chatInput').placeholder = modeConfig[mode].placeholder;
}

async function sendMessage() {
    const input = document.getElementById('chatInput');
    const question = input.value.trim();
    if (!question) return;
    const msgs = document.getElementById('chatMessages');
    const empty = msgs.querySelector('.empty-state');
    if (empty) empty.remove();
    msgs.innerHTML += `<div class="message user"><div class="msg-avatar user-avatar">${(currentUser.username||'U')[0].toUpperCase()}</div><div class="msg-body">${esc(question)}</div></div>`;
    input.value = ''; input.style.height = 'auto';
    scrollToBottom();
    if (chatMode === 'search') {
        try {
            const res = await authFetch(`${API}/chat/search?query=${encodeURIComponent(question)}&top_k=5`);
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || '搜索失败');
            const results = data.data || [];
            let resultHtml = '<div class="message bot"><div class="msg-avatar bot"><i data-lucide="bot"></i></div><div class="msg-body">';
            if (results.length === 0) { resultHtml += '未找到相关文档。'; }
            else {
                resultHtml += '<strong>检索结果：</strong><br><br>';
                results.forEach((r, i) => {
                    resultHtml += `<div class="msg-source"><div class="msg-source-title"><i data-lucide="paperclip"></i> ${esc(r.document_name)} (相似度: ${(r.similarity_score||0).toFixed(2)})</div><div class="msg-source-text">${esc(r.content_snippet || '')}</div></div>`;
                });
            }
            resultHtml += '</div></div>';
            msgs.innerHTML += resultHtml;
            lucide.createIcons();
            scrollToBottom();
        } catch(e) { addBotMessage('搜索失败：' + (e.message || '网络错误')); }
        return;
    }
    const typingId = 'typing-' + Date.now();
    msgs.innerHTML += `<div id="${typingId}" class="message bot"><div class="msg-avatar bot"><i data-lucide="bot"></i></div><div class="typing-indicator"><div class="typing-dot"></div><div class="typing-dot"></div><div class="typing-dot"></div></div></div>`;
    lucide.createIcons();
    scrollToBottom();
    let endpoint = `/chat/${chatMode}`;
    try {
        const res = await authFetch(`${API}${endpoint}`, {
            method: 'POST',
            body: JSON.stringify({ message: question, session_id: currentSessionId || '', stream: true })
        });
        const newSessionId = res.headers.get('X-Session-Id');
        if (newSessionId) currentSessionId = newSessionId;
        const typingEl = document.getElementById(typingId);
        if (typingEl) typingEl.remove();
        if (!res.ok) {
            const errData = await res.json().catch(() => ({}));
            addBotMessage(errData.detail || `请求失败 (${res.status})`);
            return;
        }
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let fullContent = '';
        let sources = [];
        const msgId = 'bot-' + Date.now();
        msgs.innerHTML += `<div id="${msgId}" class="message bot"><div class="msg-avatar bot"><i data-lucide="bot"></i></div><div class="msg-body" id="${msgId}-body"></div></div>`;
        lucide.createIcons();
        const bodyEl = document.getElementById(msgId + '-body');
        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            const chunk = decoder.decode(value, { stream: true });
            const lines = chunk.split('\n');
            for (const line of lines) {
                if (line.startsWith('data: ')) {
                    const dataStr = line.slice(6).trim();
                    if (dataStr === '[DONE]' || !dataStr) continue;
                    try {
                        const parsed = JSON.parse(dataStr);
                        if (parsed.content !== undefined) {
                            fullContent += parsed.content;
                            bodyEl.innerHTML = formatMarkdown(fullContent);
                        }
                        if (parsed.sources && parsed.sources.length > 0) { sources = parsed.sources; }
                        scrollToBottom();
                    } catch(e) {}
                }
            }
        }
        if (sources.length > 0 && bodyEl) {
            bodyEl.innerHTML += `<div class="msg-source"><div class="msg-source-title"><i data-lucide="paperclip"></i> 参考来源</div><div class="msg-source-text">${sources.map(s => esc(s.document_name)).join('、')}</div></div>`;
            lucide.createIcons();
        }
        scrollToBottom();
        loadStats();
    } catch(e) {
        document.getElementById(typingId)?.remove();
        addBotMessage('连接服务器失败，请检查网络或服务是否正常运行。');
    }
}

function addBotMessage(text) {
    const msgs = document.getElementById('chatMessages');
    msgs.innerHTML += `<div class="message bot"><div class="msg-avatar bot"><i data-lucide="bot"></i></div><div class="msg-body">${formatMarkdown(text)}</div></div>`;
    lucide.createIcons();
    scrollToBottom();
}

function scrollToBottom() {
    const el = document.getElementById('chatMessages');
    el.scrollTop = el.scrollHeight;
}

// 会话历史
async function loadSessions() {
    try {
        const res = await authFetch(`${API}/chat/sessions?page=1&page_size=50`);
        const data = await res.json();
        const container = document.getElementById('sessionList');
        const sessions = data.data?.items || [];
        if (sessions.length === 0) {
            container.innerHTML = '<div class="empty-state"><div class="icon"><i data-lucide="inbox"></i></div><h3>暂无会话</h3><p>开始对话后将显示历史记录</p></div>';
            lucide.createIcons();
            return;
        }
        container.innerHTML = sessions.map(s => `
            <div class="session-item" onclick="loadSessionHistory('${esc(s.session_id)}')">
                <div>
                    <div class="session-item-title">${esc(s.title || s.session_id)}</div>
                    <div class="session-item-meta">
                        <span><i data-lucide="calendar"></i> ${new Date(s.created_at).toLocaleString('zh-CN')}</span>
                        <span><i data-lucide="message-square"></i> ${s.message_count || 0} 条消息</span>
                    </div>
                </div>
                <button class="session-delete-btn" onclick="event.stopPropagation(); deleteSession('${esc(s.session_id)}', '${esc(s.title || '新对话')}')" title="删除会话">
                    <i data-lucide="trash-2"></i>
                </button>
            </div>
        `).join('');
        lucide.createIcons();
    } catch(e) {
        document.getElementById('sessionList').innerHTML = '<div class="empty-state"><div class="icon"><i data-lucide="alert-circle"></i></div><h3>加载失败</h3><p>请稍后重试</p></div>';
        lucide.createIcons();
    }
}

async function loadSessionHistory(sessionId) {
    currentSessionId = sessionId;
    switchView('chat');
    try {
        const res = await authFetch(`${API}/chat/sessions/${encodeURIComponent(sessionId)}/history?limit=50`);
        const data = await res.json();
        const msgs = document.getElementById('chatMessages');
        msgs.innerHTML = '';
        const history = data.data || [];
        if (history.length === 0) {
            const cfg = modeConfig[chatMode];
            msgs.innerHTML = `<div class="empty-state"><div class="icon"><i data-lucide="${cfg.icon}"></i></div><h3>空会话</h3><p>该会话暂无消息</p></div>`;
            lucide.createIcons();
            return;
        }
        history.forEach(m => {
            if (m.role === 'user') {
                msgs.innerHTML += `<div class="message user"><div class="msg-avatar user-avatar">${(currentUser.username||'U')[0].toUpperCase()}</div><div class="msg-body">${esc(m.content || '')}</div></div>`;
            } else {
                msgs.innerHTML += `<div class="message bot"><div class="msg-avatar bot"><i data-lucide="bot"></i></div><div class="msg-body">${formatMarkdown(m.content || '')}</div></div>`;
            }
        });
        lucide.createIcons();
        scrollToBottom();
    } catch(e) { console.log('Load history error:', e); }
}

async function deleteSession(sessionId, sessionTitle) {
    if (!confirm(`确定要删除会话"${sessionTitle}"吗？此操作不可恢复。`)) {
        return;
    }
    
    try {
        const res = await authFetch(`${API}/chat/sessions/${encodeURIComponent(sessionId)}`, {
            method: 'DELETE'
        });
        
        if (res.ok) {
            toast('会话已删除', 'success');
            // 如果当前正在查看被删除的会话，清空聊天区域
            if (currentSessionId === sessionId) {
                currentSessionId = '';
                const msgs = document.getElementById('chatMessages');
                const cfg = modeConfig[chatMode];
                msgs.innerHTML = `<div class="empty-state"><div class="icon"><i data-lucide="${cfg.icon}"></i></div><h3>${cfg.title}</h3><p>${cfg.placeholder}</p></div>`;
                lucide.createIcons();
            }
            // 重新加载会话列表
            loadSessions();
        } else {
            const data = await res.json();
            toast(data.detail || '删除失败', 'error');
        }
    } catch(e) {
        console.error('Delete session error:', e);
        toast('删除会话时出错', 'error');
    }
}

// 工具函数
function authHeaders(isFormData = false) {
    const h = { 'Authorization': `Bearer ${token}` };
    if (!isFormData) h['Content-Type'] = 'application/json';
    return h;
}

async function authFetch(url, options = {}) {
    const { isFormData, ...fetchOpts } = options;
    const headers = { ...fetchOpts.headers, ...authHeaders(isFormData) };
    const res = await fetch(url, { ...fetchOpts, headers });
    if (res.status === 401 && refreshToken) {
        const refreshed = await tryRefreshToken();
        if (refreshed) {
            const retryHeaders = { ...fetchOpts.headers, ...authHeaders(isFormData) };
            return fetch(url, { ...fetchOpts, headers: retryHeaders });
        }
        handleLogout();
        toast('登录已过期，请重新登录', 'error');
    }
    return res;
}

function esc(s) {
    if (!s) return '';
    const d = document.createElement('div');
    d.textContent = s;
    return d.innerHTML;
}

function formatSize(bytes) {
    if (!bytes) return '-'; bytes = Number(bytes);
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1048576) return (bytes/1024).toFixed(1) + ' KB';
    return (bytes/1048576).toFixed(1) + ' MB';
}

function statusText(s) {
    const m = { READY: '就绪', UPLOADED: '已上传', PARSING: '解析中', VECTORIZING: '向量化中', FAILED: '失败' };
    return m[s] || s || '-';
}

function formatMarkdown(text) {
    if (!text) return '';
    return esc(text)
        .replace(/\n/g, '<br>')
        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
        .replace(/`(.*?)`/g, '<code style="background:var(--bg-secondary);padding:2px 6px;border-radius:4px;font-size:13px;">$1</code>');
}

function toast(msg, type = '') {
    const container = document.getElementById('toastContainer');
    const t = document.createElement('div');
    t.className = `toast ${type}`;
    const iconName = type === 'error' ? 'x-circle' : type === 'success' ? 'check-circle' : 'info';
    t.innerHTML = `<i data-lucide="${iconName}"></i><span>${msg}</span>`;
    container.appendChild(t);
    lucide.createIcons();
    setTimeout(() => { t.style.opacity = '0'; setTimeout(() => t.remove(), 300); }, 3000);
}

function loading(show) {
    document.getElementById('loadingOverlay').classList.toggle('show', show);
}