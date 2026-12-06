window.agentBackendLabels = {
    codex: 'Codex', claude: 'Claude', gemini: 'Gemini',
    opencode: 'OpenCode', ollama: 'Ollama (via Codex CLI)', custom: 'Custom CLI',
};

window.requestAgents = async function(path, method = 'GET', body) {
    const options = { method };
    if (body !== undefined) {
        options.headers = { 'Content-Type': 'application/json' };
        options.body = JSON.stringify(body);
    }
    const response = await fetch('/api/agents' + path, options);
    if (!response.ok) {
        const details = (await response.json().catch(() => ({}))).detail;
        const message = Array.isArray(details) ? details.map(item => item.msg).join(' · ') : details;
        const error = new Error(typeof message === 'string' ? message : `Request failed (${response.status}).`);
        error.status = response.status;
        throw error;
    }
    if (response.status !== 204) return response.json();
};

document.addEventListener('alpine:init', () => {
    Alpine.store('agentChat', {
        state: null,

        get storageKey() {
            const auth = Alpine.store('cloudAuth');
            if (!auth?.shouldShowAdminTab || (!auth.loaded && !auth.currentUser)) return null;
            return 'agents.interact.' + (auth.currentUser?.id ?? 'local');
        },
        get conversation() {
            return this.state?.storageKey === this.storageKey ? this.state : null;
        },
        async open() {
            const storageKey = this.storageKey;
            if (!storageKey || this.conversation) return;
            const id = sessionStorage.getItem(storageKey);
            this.state = {
                storageKey, sessionId: '', messages: [], draft: '', templateId: '',
                provideInfo: sessionStorage.getItem(storageKey + '.context') !== 'off',
                busy: !!id, chatError: '',
            };
            const chat = this.conversation;
            if (!id) return;
            try {
                const history = await window.requestAgents('/interact/' + encodeURIComponent(id));
                if (chat !== this.conversation) return;
                chat.sessionId = id;
                chat.templateId = history.template_id || '';
                chat.messages = history.messages;
            } catch (error) {
                if (chat !== this.conversation) return;
                if (error.status === 404) sessionStorage.removeItem(storageKey);
                chat.chatError = error.message;
            } finally {
                chat.busy = false;
            }
        },
        resetChat() {
            const chat = this.conversation;
            if (!chat || chat.busy) return;
            chat.messages = [];
            chat.sessionId = chat.draft = chat.templateId = chat.chatError = '';
            sessionStorage.removeItem(chat.storageKey);
        },
        setContext(checked) {
            const chat = this.conversation;
            if (!chat) return;
            chat.provideInfo = checked;
            sessionStorage.setItem(chat.storageKey + '.context', checked ? 'on' : 'off');
        },
        async sendMessage() {
            const chat = this.conversation;
            if (!chat || chat.busy) return;
            const message = chat.draft.trim();
            if (!message) return;
            chat.busy = true;
            chat.chatError = '';
            const body = {message};
            if (chat.sessionId) body.session_id = chat.sessionId;
            else if (chat.templateId) body.template_id = chat.templateId;
            const { activeEnvironment } = Alpine.store('trainer');
            if (chat.provideInfo && activeEnvironment) body.environment = activeEnvironment;
            chat.messages.push({role: 'user', content: message});
            chat.draft = '';
            try {
                const result = await window.requestAgents('/interact', 'POST', body);
                if (chat !== this.conversation) return;
                chat.sessionId = result.session_id;
                sessionStorage.setItem(chat.storageKey, result.session_id);
                chat.messages.push({role: 'assistant', content: result.reply});
                const action = result.action;
                if (action?.type === 'parameter_search' && typeof action.query === 'string' &&
                        action.query.trim().length >= 2 && action.query.length <= 128 &&
                        [...document.querySelectorAll('[data-agent-chat]')].some(view => view.getClientRects().length > 0)) {
                    window.dispatchEvent(new CustomEvent('agent-parameter-search', {detail: {query: action.query.trim()}}));
                }
            } catch (error) {
                if (chat !== this.conversation) return;
                chat.messages.pop();
                chat.draft = message;
                chat.chatError = error.message;
            } finally {
                chat.busy = false;
            }
        },
    });
    const chat = Alpine.store('agentChat');
    Alpine.effect(() => {
        if (chat.state && !chat.conversation) chat.state = null;
    });
});

window.agentInteract = function() {
    return {
        get chat() {
            return this.$store.agentChat.conversation;
        },
        resetChat() {
            this.$store.agentChat.resetChat();
            this.$nextTick(() => this.$refs.chatInput.focus());
        },
        scrollToReply(length) {
            if (!length) return;
            this.$nextTick(() => {
                const history = this.$refs.chatHistory;
                if (history) history.scrollTop = history.scrollHeight;
            });
        },
    };
};
