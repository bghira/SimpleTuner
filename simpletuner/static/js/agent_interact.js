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
        get pendingForm() {
            const latest = this.conversation?.messages.at(-1);
            return latest?.role === 'assistant' && latest.action?.type === 'request_form' ? latest.action : null;
        },
        async open() {
            const storageKey = this.storageKey;
            if (!storageKey || this.conversation) return;
            const id = sessionStorage.getItem(storageKey);
            this.state = {
                storageKey, sessionId: '', messages: [], draft: '', templateId: '',
                provideInfo: sessionStorage.getItem(storageKey + '.context') !== 'off',
                form: null,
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
            chat.form = null;
            chat.sessionId = chat.draft = chat.templateId = chat.chatError = '';
            sessionStorage.removeItem(chat.storageKey);
        },
        setContext(checked) {
            const chat = this.conversation;
            if (!chat) return;
            chat.provideInfo = checked;
            sessionStorage.setItem(chat.storageKey + '.context', checked ? 'on' : 'off');
        },
        addContext(chat, body) {
            const { activeEnvironment } = Alpine.store('trainer');
            if (chat.provideInfo && activeEnvironment) {
                body.environment = activeEnvironment;
                body.include_datasets = true;
            }
        },
        openForm(formId) {
            const chat = this.conversation;
            const action = this.pendingForm;
            if (!chat || chat.busy || action?.form_id !== formId) return;
            if (chat.form?.id !== formId) {
                chat.form = {
                    id: formId, open: false, error: '',
                    values: Object.fromEntries(action.fields.map(field => [field.id, ''])),
                };
            }
            chat.form.open = true;
        },
        dismissForm() {
            if (this.conversation?.form) this.conversation.form.open = false;
        },
        async submitForm() {
            const chat = this.conversation;
            const form = chat?.form;
            const action = this.pendingForm;
            if (!form?.open || chat.busy || action?.form_id !== form.id) return;
            form.error = '';
            const entries = [];
            for (const field of action.fields) {
                const rawValue = form.values[field.id];
                const value = field.type === 'select' || field.type === 'dataset_path' ? rawValue : String(rawValue).trim();
                if (!String(value).trim()) {
                    if (!field.required) continue;
                    form.error = `Enter a value for ${field.label}.`;
                    return;
                }
                const number = Number(value);
                if (field.type === 'number' && (!Number.isFinite(number) || Math.abs(number) > 1e308)) {
                    form.error = `Enter a finite number for ${field.label}.`;
                    return;
                }
                entries.push([field.id, field.type === 'number' ? number : value]);
            }
            const body = {session_id: chat.sessionId, form_response: {form_id: form.id, values: Object.fromEntries(entries)}};
            this.addContext(chat, body);
            chat.busy = true;
            chat.chatError = '';
            try {
                const result = await window.requestAgents('/interact', 'POST', body);
                if (chat !== this.conversation) return;
                chat.messages.push(result.user_message);
                this.acceptReply(chat, result);
            } catch (error) {
                if (chat !== this.conversation) return;
                if (form.open) form.error = error.message;
                else chat.chatError = error.message;
                return;
            } finally {
                chat.busy = false;
            }
            if (chat !== this.conversation) return;
            this.maybeOpenReplyForm();
        },
        acceptReply(chat, result) {
            chat.sessionId = result.session_id;
            sessionStorage.setItem(chat.storageKey, result.session_id);
            chat.form = null;
            const action = result.action;
            chat.messages.push({role: 'assistant', content: result.reply, action});
            if (action?.type === 'parameter_search' && typeof action.query === 'string' &&
                action.query.trim().length >= 2 && action.query.length <= 128 && this.hasVisibleChat()) {
                window.dispatchEvent(new CustomEvent('agent-parameter-search', {detail: {query: action.query.trim()}}));
            }
        },
        hasVisibleChat() {
            return [...document.querySelectorAll('[data-agent-chat]')].some(view => view.getClientRects().length > 0);
        },
        maybeOpenReplyForm() {
            const form = this.pendingForm;
            if (form && this.hasVisibleChat()) this.openForm(form.form_id);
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
            this.addContext(chat, body);
            chat.messages.push({role: 'user', content: message});
            chat.draft = '';
            try {
                const result = await window.requestAgents('/interact', 'POST', body);
                if (chat !== this.conversation) return;
                this.acceptReply(chat, result);
            } catch (error) {
                if (chat !== this.conversation) return;
                chat.messages.pop();
                chat.draft = message;
                chat.chatError = error.message;
                return;
            } finally {
                chat.busy = false;
            }
            this.maybeOpenReplyForm();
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

window.agentFormDialog = function() {
    return {
        picker: null,
        shownId: null,

        get chat() {
            return this.$store.agentChat.conversation;
        },
        get form() {
            return this.chat?.form;
        },
        get action() {
            return this.$store.agentChat.pendingForm;
        },
        get busy() {
            return this.chat?.busy;
        },

        syncDialog() {
            const nextId = this.form?.open && this.form.id === this.action?.form_id ? this.form.id : null;
            if (nextId === this.shownId) return;
            this.shownId = nextId;
            this.picker = null;
            this.$nextTick(() => {
                if (nextId !== this.shownId) return;
                if (nextId) {
                    if (!this.$root.open) this.$root.showModal();
                    this.$root.querySelector('[data-agent-form-field]')?.focus();
                } else if (this.$root.open) {
                    this.$root.close();
                    if (document.activeElement === document.body) {
                        [...document.querySelectorAll('[data-agent-chat-input]:not(:disabled)')]
                            .find(input => input.getClientRects().length)?.focus({ preventScroll: true });
                    }
                }
            });
        },
        cancel(event) {
            event.preventDefault();
            if (this.picker) this.closePicker();
            else this.$store.agentChat.dismissForm();
        },
        async browse(field) {
            this.picker = {field, data: null, busy: false, error: '', request: 0};
            this.$nextTick(() => this.$refs.pickerHeading?.focus());
            await this.loadPaths();
        },
        async loadPaths(path, cursor) {
            const picker = this.picker;
            const { sessionId } = this.$store.agentChat.conversation;
            const query = new URLSearchParams({field_id: picker.field.id});
            if (path !== undefined) query.set('path', path);
            if (cursor) query.set('cursor', cursor);
            const request = ++picker.request;
            picker.busy = true;
            picker.error = '';
            try {
                const data = await window.requestAgents(`/interact/${encodeURIComponent(sessionId)}/forms/${encodeURIComponent(this.form.id)}/browse?${query}`);
                if (picker === this.picker && request === picker.request) {
                    picker.data = cursor ? {
                        ...data,
                        directories: [...picker.data.directories, ...data.directories],
                        files: [...picker.data.files, ...data.files],
                    } : data;
                }
            } catch (error) {
                if (picker === this.picker && request === picker.request) picker.error = error.message;
            } finally {
                if (request === picker.request) {
                    picker.busy = false;
                    if (picker === this.picker && document.activeElement === document.body) {
                        this.$refs.pickerHeading?.focus();
                    }
                }
            }
        },
        closePicker() {
            const fieldId = this.picker.field.id;
            const browse = [...this.$root.querySelectorAll('[data-agent-form-browse]')]
                .find(button => button.dataset.agentFormBrowse === fieldId);
            this.picker = null;
            this.$nextTick(() => browse?.focus());
        },
        selectPath(path) {
            this.form.values[this.picker.field.id] = path;
            this.closePicker();
        },
    };
};
