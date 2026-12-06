window.agentInteract = function() {
    return {
        sessionId: '',
        messages: [],
        draft: '',
        templateId: '',
        provideInfo: true,
        busy: false,
        chatError: '',

        get storageKey() {
            return 'agents.interact.' + (this.$store.cloudAuth.currentUser?.id ?? 'local');
        },
        async init() {
            const id = sessionStorage.getItem(this.storageKey);
            this.provideInfo = sessionStorage.getItem(this.storageKey + '.context') !== 'off';
            if (!id) return;
            this.busy = true;
            try {
                const chat = await this.request('/interact/' + encodeURIComponent(id));
                this.sessionId = id;
                this.templateId = chat.template_id || '';
                this.messages = chat.messages;
                this.scrollToReply();
            } catch (error) {
                if (error.status === 404) sessionStorage.removeItem(this.storageKey);
                this.chatError = error.message;
            } finally {
                this.busy = false;
            }
        },
        resetChat() {
            if (this.busy) return;
            this.messages = [];
            this.sessionId = this.draft = this.templateId = this.chatError = '';
            sessionStorage.removeItem(this.storageKey);
            this.$nextTick(() => this.$refs.chatInput.focus());
        },
        scrollToReply() {
            this.$nextTick(() => {
                const history = this.$refs.chatHistory;
                if (history) history.scrollTop = history.scrollHeight;
            });
        },
        async sendMessage() {
            const message = this.draft.trim();
            if (!message || this.busy || !this.backendReady) return;
            this.busy = true;
            this.chatError = '';
            const body = {message};
            if (this.sessionId) body.session_id = this.sessionId;
            else if (this.templateId) body.template_id = this.templateId;
            if (this.provideInfo && this.$store.trainer.activeEnvironment) {
                body.environment = this.$store.trainer.activeEnvironment;
            }
            this.messages.push({role: 'user', content: message});
            this.draft = '';
            this.scrollToReply();
            try {
                const result = await this.request('/interact', 'POST', body);
                this.sessionId = result.session_id;
                sessionStorage.setItem(this.storageKey, result.session_id);
                this.messages.push({role: 'assistant', content: result.reply});
                this.scrollToReply();
                const action = result.action;
                if (this.$el.isConnected && this.agentSection === 'interact' && action?.type === 'parameter_search' &&
                        typeof action.query === 'string' && action.query.trim().length >= 2 && action.query.length <= 128) {
                    this.$dispatch('agent-parameter-search', {query: action.query.trim()});
                }
            } catch (error) {
                this.messages.pop();
                this.draft = message;
                this.chatError = error.message;
            } finally {
                this.busy = false;
            }
        },
    };
};
