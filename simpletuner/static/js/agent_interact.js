window.agentBackendLabels = {
    codex: 'Codex', claude: 'Claude', gemini: 'Gemini',
    opencode: 'OpenCode', ollama: 'Ollama (via Codex CLI)', custom: 'Custom CLI',
};

const agentSearchLabels = new Map([
    ['selected', 'The sidebar selected the only match.'],
    ['multiple', 'Several matches. Choose one in the sidebar to open it.'],
    ['none', 'No matches. Try a different search term.'],
    ['unavailable', 'The sidebar could not open the search or its result.'],
    ['interrupted', 'Another search replaced this one.'],
]);

const agentSwitchLabels = new Map([
    ['switched', 'Environment switched.'], ['already_active', 'Environment already active.'],
    ['cancelled', 'Switch cancelled.'], ['unavailable', 'Environment switch unavailable.'],
    ['failed', 'Environment switch failed.'],
]);

const agentProgressLabels = new Map([
    ['restoring', 'Restoring conversation…'],
    ['waiting', 'Waiting for the agent…'],
    ['working', 'Agent is working…'],
    ['thinking', 'Agent is thinking…'],
    ['tool', 'Agent is using a tool…'],
    ['responding', 'Agent is preparing a response…'],
]);
window.agentWaitLabel = wait => {
    const events = {
        'job.started': 'Training starts',
        'job.completed': 'Training completes',
        'job.failed': 'Training fails',
        'host.unavailable': 'Training host is unavailable',
        'job.cancelled': 'Training is cancelled',
        checkpoint_saved: 'Checkpoint saved',
        validation_completed: 'Validation completes',
    };
    return events[wait.event] || wait.event;
};

const agentStreamStatuses = new Set(['working', 'thinking', 'tool', 'responding']);
const agentStreamType = 'application/x-ndjson';
const agentWizardSources = new Set(['training-wizard', 'dataset-wizard', 'onboarding-environment']);
const maxAgentMessageLength = 4000;
function validWizardHandoff(handoff) {
    return agentWizardSources.has(handoff?.source) && typeof handoff.message === 'string' &&
        handoff.message.length <= maxAgentMessageLength && !!handoff.message.trim();
}

const maxAgentFrameLength = 512 * 1024;

function agentRequestError(status, details) {
    const message = Array.isArray(details) ? details.map(item => item.msg).join(' · ') : details;
    const error = new Error(typeof message === 'string' ? message : `Request failed (${status}).`);
    error.status = status;
    return error;
}

async function readAgentResponse(response) {
    if (!response.ok) {
        const details = (await response.json().catch(() => ({}))).detail;
        throw agentRequestError(response.status, details);
    }
    if (response.status !== 204) return response.json();
}

window.requestAgents = async function(path, method = 'GET', body) {
    const options = { method };
    if (body !== undefined) {
        options.headers = { 'Content-Type': 'application/json' };
        options.body = JSON.stringify(body);
    }
    return readAgentResponse(await fetch('/api/agents' + path, options));
};

async function readAgentStream(body, onProgress) {
    const interrupted = () => new Error('The agent connection closed before a reply was received.');
    const invalid = () => new Error('The agent returned an invalid progress stream.');
    if (!body) throw interrupted();
    const reader = body.getReader();
    const decoder = new TextDecoder('utf-8', {fatal: true});
    let pending = '';
    try {
        while (true) {
            const {done, value} = await reader.read().catch(() => { throw interrupted(); });
            let chunk;
            try {
                chunk = done ? decoder.decode() : decoder.decode(value, {stream: true});
            } catch {
                throw invalid();
            }
            let start = 0;
            while (start < chunk.length || (done && pending)) {
                const newline = chunk.indexOf('\n', start);
                const end = newline === -1 ? chunk.length : newline;
                if (pending.length + end - start > maxAgentFrameLength) throw invalid();
                pending += chunk.slice(start, end);
                if (newline === -1 && !done) break;
                start = end + 1;
                const line = pending.trim();
                pending = '';
                if (!line) continue;
                let frame;
                try {
                    frame = JSON.parse(line);
                } catch {
                    if (done && newline === -1) throw interrupted();
                    throw invalid();
                }
                if (frame?.type === 'progress') {
                    if (agentStreamStatuses.has(frame.status)) onProgress(frame.status);
                } else if (frame?.type === 'result' && typeof frame.result?.session_id === 'string' &&
                           typeof frame.result.reply === 'string') {
                    return frame.result;
                } else if (frame?.type === 'error' && Number.isInteger(frame.status) && typeof frame.detail === 'string') {
                    throw agentRequestError(frame.status, frame.detail);
                } else {
                    throw invalid();
                }
            }
            if (done) throw interrupted();
        }
    } finally {
        reader.cancel().catch(() => {});
        reader.releaseLock();
    }
}

async function requestAgentTurn(body, onProgress, signal) {
    const response = await fetch('/api/agents/interact', {
        method: 'POST',
        headers: {'Content-Type': 'application/json', 'Accept': agentStreamType},
        body: JSON.stringify(body),
        signal,
    });
    const mediaType = response.headers.get('Content-Type')?.split(';')[0].trim().toLowerCase();
    if (!response.ok || mediaType !== agentStreamType) {
        return readAgentResponse(response);
    }
    onProgress('working');
    return readAgentStream(response.body, onProgress);
}

document.addEventListener('alpine:init', () => {
    let waitRefresh;
    Alpine.store('agentChat', {
        state: null,
        wizardHandoff: null,
        wizardScope: null,

        get storageKey() {
            const auth = Alpine.store('cloudAuth');
            if (!auth?.shouldShowAdminTab || (!auth.loaded && !auth.currentUser)) return null;
            return 'agents.interact.' + (auth.currentUser?.id ?? 'local');
        },
        get pendingWizardHandoff() {
            // Track both fields even before auth and the persisted scope agree.
            const {wizardHandoff, wizardScope} = this;
            return this.storageKey === wizardScope ? wizardHandoff : null;
        },
        get wizardHandoffConflicts() {
            const chat = this.conversation;
            return !!(chat?.sessionId || chat?.messages.length || chat?.draft || chat?.templateId || chat?.form ||
                (this.storageKey && sessionStorage.getItem(this.storageKey)));
        },
        syncWizardScope() {
            const scope = this.storageKey;
            if (scope === this.wizardScope) return;
            this.wizardScope = scope;
            this.wizardHandoff = null;
            if (!scope) return;
            const stored = sessionStorage.getItem(scope + '.wizard');
            if (!stored) return;
            try {
                const handoff = JSON.parse(stored);
                if (validWizardHandoff(handoff)) {
                    this.wizardHandoff = {source: handoff.source, message: handoff.message};
                    return;
                }
            } catch {
                // Invalid session storage is not a pending wizard request.
            }
            sessionStorage.removeItem(scope + '.wizard');
        },
        handoffFromWizard(handoff) {
            this.syncWizardScope();
            if (!this.storageKey || !validWizardHandoff(handoff) || this.pendingWizardHandoff) return false;
            const {source, message} = handoff;
            const pending = {source, message};
            sessionStorage.setItem(this.storageKey + '.wizard', JSON.stringify(pending));
            this.wizardHandoff = pending;
            return true;
        },
        cancelWizardHandoff() {
            if (!this.pendingWizardHandoff) return;
            sessionStorage.removeItem(this.storageKey + '.wizard');
            this.wizardHandoff = null;
        },
        sendWizardHandoff(startNew = false) {
            const handoff = this.pendingWizardHandoff;
            const chat = this.conversation;
            if (!handoff || !chat || chat.busy || (this.wizardHandoffConflicts && !startNew)) return false;
            this.resetChat();
            chat.draft = handoff.message;
            this.cancelWizardHandoff();
            this.sendMessage();
            return true;
        },
        get conversation() {
            return this.state?.storageKey === this.storageKey ? this.state : null;
        },
        get pendingForm() {
            const latest = this.conversation?.messages.at(-1);
            return latest?.role === 'assistant' && latest.action?.type === 'request_form' ? latest.action : null;
        },
        get progressLabel() {
            return agentProgressLabels.get(this.conversation?.progress) || '';
        },
        async open() {
            const storageKey = this.storageKey;
            if (!storageKey || this.conversation) return;
            this.state?.cancelTurn?.();
            const id = sessionStorage.getItem(storageKey);
            this.state = {
                storageKey, sessionId: '', title: '', revision: null, historyChange: null, messages: [], wait: null,
                draft: sessionStorage.getItem(storageKey + '.draft') || '',
                templateId: id ? '' : sessionStorage.getItem(storageKey + '.template') || '',
                provideInfo: sessionStorage.getItem(storageKey + '.context') !== 'off',
                form: null,
                busy: !!id, progress: id ? 'restoring' : '', chatError: '',
            };
            if (id) await this.loadSession(id, true);
        },
        async loadSession(id, restoring = false) {
            const chat = this.conversation;
            if (!chat) return false;
            if (id === chat.sessionId) return true;
            if (!restoring) {
                if (chat.busy || chat.historyChange) return false;
                if ((chat.draft || chat.form || (!chat.sessionId && chat.templateId)) &&
                    !window.confirm('Switch chats and discard the unsent input in this chat?')) return false;
            }
            chat.busy = true;
            chat.progress = 'restoring';
            chat.chatError = '';
            try {
                const history = await window.requestAgents('/interact/' + encodeURIComponent(id));
                if (chat !== this.conversation) return false;
                if (!restoring) chat.draft = '';
                chat.form = null;
                chat.sessionId = id;
                this.applyHistory(chat, history);
                sessionStorage.setItem(chat.storageKey, id);
                return true;
            } catch (error) {
                if (chat !== this.conversation) return false;
                if (restoring && error.status === 404) sessionStorage.removeItem(chat.storageKey);
                chat.chatError = error.message;
                return false;
            } finally {
                chat.busy = false;
                chat.progress = '';
            }
        },
        applyHistory(chat, history) {
            chat.revision = history.revision;
            chat.title = history.title || '';
            chat.templateId = history.template_id || '';
            chat.messages = history.messages;
            chat.wait = history.wait ?? null;
            const latest = chat.messages.at(-1);
            if (latest?.action?.type === 'parameter_search') {
                const saved = sessionStorage.getItem(this.searchResultKey(chat, latest.action));
                if (agentSearchLabels.has(saved)) {
                    latest.parameter_search_result = {query: latest.action.query, outcome: saved};
                }
            }
            if (latest?.action?.type === 'switch_environment') {
                const saved = JSON.parse(sessionStorage.getItem(this.switchResultKey(chat)));
                if (saved?.revision === chat.revision) latest.switch_result = saved.result;
            }
        },
        async refreshWait() {
            const chat = this.conversation;
            if (!chat?.wait || chat.busy || chat.historyChange || waitRefresh === chat ||
                document.hidden || !this.hasVisibleChat()) return;
            const {sessionId, revision, wait, title} = chat;
            waitRefresh = chat;
            try {
                const history = await window.requestAgents('/interact/' + encodeURIComponent(sessionId));
                if (chat !== this.conversation || chat.sessionId !== sessionId || chat.revision !== revision ||
                    chat.wait !== wait || chat.busy || chat.historyChange) return;
                if (history.revision === revision && history.wait?.event === wait.event &&
                    history.wait?.job_id === wait.job_id && history.wait?.deadline === wait.deadline) return;
                if (chat.title !== title) history.title = chat.title;
                this.applyHistory(chat, history);
            } catch (error) {
                if (error.status === 404 && chat === this.conversation && chat.sessionId === sessionId &&
                    chat.revision === revision && chat.wait === wait && !chat.busy) {
                    chat.wait = null;
                    chat.chatError = error.message;
                }
            } finally {
                if (waitRefresh === chat) waitRefresh = null;
            }
        },
        async cancelWait() {
            const chat = this.conversation;
            if (!chat?.wait || chat.busy || chat.historyChange) return;
            const path = '/interact/' + encodeURIComponent(chat.sessionId) + '/wait';
            const query = chat.revision ? '?revision=' + encodeURIComponent(chat.revision) : '';
            chat.busy = true;
            chat.chatError = '';
            try {
                const history = await window.requestAgents(path + query, 'DELETE');
                if (chat === this.conversation) this.applyHistory(chat, history);
            } catch (error) {
                if (chat === this.conversation) chat.chatError = error.message;
            } finally {
                chat.busy = false;
            }
        },
        async saveHistoryChange() {
            const chat = this.conversation;
            const change = chat?.historyChange;
            if (!change || chat.busy) return;
            chat.busy = true;
            change.error = '';
            const {index, operation} = change;
            const body = {index, operation, revision: chat.revision};
            if (operation === 'edit') body.content = change.content.trim();
            try {
                const history = await window.requestAgents('/interact/' + encodeURIComponent(chat.sessionId), 'PATCH', body);
                if (chat !== this.conversation) return;
                if (operation === 'rewind' || index === chat.messages.length - 1) {
                    this.clearBrowserReceipt(chat, chat.messages.at(-1));
                }
                this.applyHistory(chat, history);
                if (chat.form?.id !== this.pendingForm?.form_id) chat.form = null;
                chat.historyChange = null;
            } catch (error) {
                change.error = error.message;
            } finally {
                chat.busy = false;
            }
        },
        searchResultKey(chat, action) {
            return chat.storageKey + '.' + chat.sessionId + '.search.' + action.query;
        },
        searchLabel(message) {
            return agentSearchLabels.get(message.parameter_search_result?.outcome) || '';
        },
        switchResultKey(chat) {
            return chat.storageKey + '.' + chat.sessionId + '.switch';
        },
        switchLabel(result) {
            return (agentSwitchLabels.get(result?.outcome) || '') + (result?.active ? ' Active: ' + result.active : '');
        },
        clearBrowserReceipt(chat, message) {
            sessionStorage.removeItem(this.switchResultKey(chat));
            const action = message?.action;
            if (action?.type === 'parameter_search') sessionStorage.removeItem(this.searchResultKey(chat, action));
        },
        resetChat() {
            const chat = this.conversation;
            if (!chat || chat.busy) return;
            this.clearBrowserReceipt(chat, chat.messages.at(-1));
            chat.messages = [];
            chat.wait = null;
            chat.historyChange = chat.revision = null;
            chat.form = null;
            chat.sessionId = chat.title = chat.draft = chat.templateId = chat.chatError = '';
            sessionStorage.removeItem(chat.storageKey);
        },
        setContext(checked) {
            const chat = this.conversation;
            if (!chat) return;
            chat.provideInfo = checked;
            sessionStorage.setItem(chat.storageKey + '.context', checked ? 'on' : 'off');
        },
        addContext(chat, body) {
            if (chat.revision) body.revision = chat.revision;
            const feedback = chat.messages.at(-1)?.parameter_search_result;
            if (feedback) body.parameter_search_result = feedback;
            const receipt = chat.messages.at(-1)?.switch_result;
            if (receipt) {
                body.switch_result = {...receipt};
                if (!chat.provideInfo && receipt.active !== receipt.requested) body.switch_result.active = null;
            }
            const {activeEnvironment, formDirty} = Alpine.store('trainer');
            if (chat.provideInfo && activeEnvironment) {
                body.environment = activeEnvironment;
                body.include_datasets = true;
                if (formDirty) body.unsaved_edits = true;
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
        async requestTurn(chat, body) {
            const controller = new AbortController();
            chat.cancelTurn = () => controller.abort();
            chat.progress = 'waiting';
            try {
                return await requestAgentTurn(body, status => {
                    if (chat === this.conversation) chat.progress = status;
                }, controller.signal);
            } finally {
                chat.cancelTurn = null;
                chat.progress = '';
            }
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
                const result = await this.requestTurn(chat, body);
                if (chat !== this.conversation) return;
                chat.messages.push(result.user_message);
                await this.acceptReply(chat, result);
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
        async acceptReply(chat, result) {
            this.clearBrowserReceipt(chat, chat.messages.at(-2));
            chat.sessionId = result.session_id;
            sessionStorage.setItem(chat.storageKey, result.session_id);
            chat.form = null;
            const action = result.action;
            chat.messages.push({role: 'assistant', content: result.reply, action});
            chat.revision = result.revision;
            chat.wait = result.wait ?? null;
            if (chat.messages.length > result.retained_messages) {
                chat.messages.splice(0, chat.messages.length - result.retained_messages);
            }
            if (!action) return;
            if (action.type === 'switch_environment') {
                let outcome = 'unavailable';
                if (this.hasVisibleChat()) {
                    const detail = {environment: action.environment, completion: null};
                    window.dispatchEvent(new CustomEvent('agent-switch-environment', {detail}));
                    try {
                        outcome = await detail.completion;
                    } catch {
                        outcome = 'failed';
                    }
                }
                if (chat !== this.conversation) return;
                const receipt = {
                    requested: action.environment, active: Alpine.store('trainer').activeEnvironment || null,
                    outcome: agentSwitchLabels.has(outcome) ? outcome : 'unavailable',
                };
                chat.messages.at(-1).switch_result = receipt;
                sessionStorage.setItem(this.switchResultKey(chat), JSON.stringify({revision: chat.revision, result: receipt}));
                return;
            }
            if (!this.hasVisibleChat()) return;
            if (action.type === 'parameter_search' && typeof action.query === 'string' &&
                action.query.trim().length >= 2 && action.query.length <= 128) {
                const detail = {query: action.query.trim(), completion: null};
                window.dispatchEvent(new CustomEvent('agent-parameter-search', {detail}));
                let outcome;
                try {
                    outcome = await detail.completion;
                } catch (error) {
                    console.error('Could not complete the sidebar search:', error);
                }
                if (chat !== this.conversation) return;
                if (!agentSearchLabels.has(outcome)) outcome = 'unavailable';
                chat.messages.at(-1).parameter_search_result = {query: detail.query, outcome};
                sessionStorage.setItem(this.searchResultKey(chat, action), outcome);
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
            if (!chat || chat.busy || chat.historyChange) return;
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
                const result = await this.requestTurn(chat, body);
                if (chat !== this.conversation) return;
                await this.acceptReply(chat, result);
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
    let waitPoll;
    Alpine.effect(() => {
        if (chat.conversation?.wait) {
            if (!waitPoll) waitPoll = setInterval(() => chat.refreshWait(), 3000);
        } else if (waitPoll) {
            clearInterval(waitPoll);
            waitPoll = null;
        }
    });
    Alpine.effect(() => {
        chat.syncWizardScope();
        if (chat.state && !chat.conversation) {
            chat.state.cancelTurn?.();
            chat.state = null;
        }
        const current = chat.conversation;
        if (current && !current.busy) {
            const key = current.storageKey;
            if (current.draft) sessionStorage.setItem(key + '.draft', current.draft);
            else sessionStorage.removeItem(key + '.draft');
            if (!current.sessionId && current.templateId) sessionStorage.setItem(key + '.template', current.templateId);
            else sessionStorage.removeItem(key + '.template');
        }
    });
});

window.agentInteract = function() {
    return {
        get chat() {
            return this.$store.agentChat.conversation;
        },
        sessions: [],
        sessionsLoading: false,
        sessionError: '',
        nameDraft: '',
        get sessionLabel() {
            return this.chat.title || this.chat.messages[0]?.content.slice(0, 80) || 'New chat';
        },
        async showSessions() {
            const chat = this.chat;
            this.$refs.sessionPicker.showModal();
            if (this.sessionsLoading) return;
            this.sessionError = '';
            this.sessions = [];
            this.sessionsLoading = true;
            try {
                const data = await window.requestAgents('/interact/sessions');
                if (chat === this.chat) this.sessions = data.sessions;
            } catch (error) {
                if (chat === this.chat) this.sessionError = error.message;
            } finally {
                this.sessionsLoading = false;
            }
        },
        async chooseSession(id, floating) {
            const chat = this.chat;
            if (id && !await this.$store.agentChat.loadSession(id)) {
                if (chat === this.chat) this.sessionError = chat.chatError;
                return;
            }
            if (!chat || chat !== this.chat) return;
            this.$refs.sessionPicker.close();
            if (floating) {
                const detail = {completion: null};
                window.dispatchEvent(new CustomEvent('agent-open-chat-window', {detail}));
                if (!await detail.completion && chat === this.chat) chat.chatError = 'The floating chat is unavailable.';
            }
        },
        editSessionName() {
            this.nameDraft = this.sessionLabel;
            this.sessionError = '';
            this.$refs.renameDialog.showModal();
            this.$refs.sessionName.select();
        },
        async saveSessionName() {
            const chat = this.chat;
            const title = this.nameDraft.trim();
            if (!chat?.sessionId || chat.busy || !title || title.length > 80) return;
            chat.busy = true;
            this.sessionError = '';
            try {
                await window.requestAgents('/interact/' + encodeURIComponent(chat.sessionId) + '/title', 'PUT', {title});
                if (chat !== this.chat) return;
                chat.title = title;
                this.$refs.renameDialog.close();
            } catch (error) {
                if (chat === this.chat) this.sessionError = error.message;
            } finally {
                chat.busy = false;
            }
        },
        resetChat() {
            this.$store.agentChat.resetChat();
            this.$nextTick(() => this.$refs.chatInput.focus());
        },
        async copyMessage(content) {
            try {
                await window.UIHelpers.writeToClipboard(content);
                window.showToast('Message copied', 'success');
            } catch {
                window.showToast('Could not copy the message. Select the text and copy it manually.', 'error');
            }
        },
        beginHistoryChange(button, index, operation) {
            const chat = this.chat;
            if (!chat?.revision || chat.busy || chat.historyChange) return;
            const row = button.closest('.agents-chat-message');
            chat.historyChange = {index, operation, content: chat.messages[index].content, error: ''};
            this.$nextTick(() => row.querySelector('.agents-history-editor textarea, .agents-history-editor button')?.focus());
        },
        async finishHistoryChange(element, save) {
            if (this.chat.busy) return;
            const row = element.closest('.agents-chat-message');
            if (save) await this.$store.agentChat.saveHistoryChange();
            else this.chat.historyChange = null;
            if (row.isConnected && this.chat && !this.chat.historyChange) {
                this.$nextTick(() => row.querySelector('.agents-history-tool')?.focus({preventScroll: true}));
            }
        },
        awayFromBottom: false,
        historyObserver: null,
        eventsDock: null,
        observeChatHistory(messages, fullView) {
            const history = this.$refs.chatHistory;
            this.historyObserver = new ResizeObserver(() => {
                if (!this.awayFromBottom) history.scrollTop = history.scrollHeight;
                this.updateScrollPosition();
                this.positionJumpButton();
            });
            if (fullView) {
                this.eventsDock = document.querySelector('.event-dock');
                this.historyObserver.observe(this.eventsDock);
            }
            this.historyObserver.observe(history);
            this.historyObserver.observe(messages);
        },
        updateScrollPosition() {
            const history = this.$refs.chatHistory;
            if (history.clientHeight) {
                const away = history.scrollHeight - history.clientHeight - history.scrollTop > 1;
                if (away && !this.awayFromBottom) this.positionJumpButton();
                this.awayFromBottom = away;
            }
        },
        positionJumpButton() {
            if (!this.eventsDock) return;
            const history = this.$refs.chatHistory;
            const covered = Math.max(0, history.getBoundingClientRect().bottom - this.eventsDock.getBoundingClientRect().top);
            history.parentElement.style.setProperty('--chat-history-covered', covered + 'px');
        },
        jumpToLatest() {
            const history = this.$refs.chatHistory;
            history.scrollTop = history.scrollHeight;
            history.focus({ preventScroll: true });
            this.updateScrollPosition();
        },
        destroy() {
            this.historyObserver?.disconnect();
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
