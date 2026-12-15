const agentSections = ['interact', 'runs', 'configuration', 'templates'];
let agentNavigationWrite = Promise.resolve();
const agentLogBatchSize = 200;
const agentRunPageSize = 10;

document.addEventListener('alpine:init', () => {
    let scope = null;
    let timer;
    let request = 0;
    Alpine.store('agentRunStatus', {
        unreadFailure: null,
        get adminScope() {
            const auth = Alpine.store('cloudAuth');
            return auth?.shouldShowAdminTab ? (auth.currentUser?.id ?? 'local') : null;
        },
        setScope(nextScope) {
            if (scope === nextScope) return;
            scope = nextScope;
            clearInterval(timer);
            this.setUnreadFailure(null);
            if (scope === null) return;
            this.refresh();
            timer = setInterval(() => this.refresh(), 15000);
        },
        setUnreadFailure(failure) {
            ++request;
            this.unreadFailure = failure ?? null;
        },
        async refresh() {
            if (scope === null || scope !== this.adminScope || document.hidden) return;
            const currentRequest = ++request;
            try {
                const { unread_failure } = await window.requestAgents('/runs/unread-failure');
                if (currentRequest === request && scope === this.adminScope) this.unreadFailure = unread_failure;
            } catch (error) {
                if (currentRequest !== request) return;
                if (error.status === 401 || error.status === 403) this.setUnreadFailure(null);
                else console.warn('Could not refresh unread agent failures:', error);
            }
        },
    });
});

function parseAgentLogJSON(text) {
    const source = text.trim();
    const fenced = source.match(/^```json\r?\n([\s\S]+)\r?\n```$/i);
    const json = fenced?.[1] ?? source;
    if (/^[\[{"]/.test(json)) {
        try {
            return JSON.parse(json);
        } catch {
            // CLI output can contain fragments and ordinary terminal text.
        }
    }
}

function agentLogText(value, depth = 0) {
    if (depth >= 8 || value == null) return '';
    if (typeof value === 'string') {
        const decoded = parseAgentLogJSON(value);
        return decoded === undefined ? value : agentLogText(decoded, depth + 1);
    }
    if (Array.isArray(value)) {
        return value.map(block => agentLogText(block, depth + 1)).filter(Boolean).join('\n');
    }
    if (typeof value !== 'object') return '';
    const content = value.summary ? [value.summary, value.last_context]
        : value.text ?? value.content ?? value.reply ?? value.result ?? value.aggregated_output ??
            value.output ?? value.message ?? value.context;
    return agentLogText(value.command ? [value.command, content] : content, depth + 1);
}

function newAgentLog() {
    return {
        view: 'readable', page: null, pageNumber: 0, cursors: [0], entries: [],
        visibleEntries: agentLogBatchSize, loading: false, error: '',
    };
}

function agentLogEntries(page) {
    if (!page?.text) return [];
    const entries = [];
    const pendingCommands = new Map();
    const lines = page.text.split('\n');
    const trailingPartial = (page.has_more || ['queued', 'running'].includes(page.status)) && !page.text.endsWith('\n');
    const addText = (text) => {
        if (entries.at(-1)?.type === 'text') entries.at(-1).text += text;
        else entries.push({ type: 'text', text });
    };
    const addCommand = (item, eventType) => {
        let entry = pendingCommands.get(item.id);
        if (!entry) {
            if (typeof item.command !== 'string' || !item.command) return false;
            entry = { type: 'command', text: item.command, output: '', expanded: false };
            entries.push(entry);
        }
        entry.output = item.aggregated_output ?? item.output ?? entry.output;
        entry.failure = item.status === 'failed' ? 'Failed' : '';
        if (item.exit_code) entry.failure = `Exit ${item.exit_code}`;
        if (item.id != null && (eventType === 'item.started' || eventType === 'item.updated')) {
            pendingCommands.set(item.id, entry);
        } else {
            pendingCommands.delete(item.id);
        }
        return true;
    };
    for (const [index, line] of lines.entries()) {
        const last = index === lines.length - 1;
        const partial = (index === 0 && page.starts_mid_line) || (last && trailingPartial);
        const data = partial ? undefined : parseAgentLogJSON(line);
        if (data && typeof data === 'object') {
            const item = data.item ?? data.part;
            const execution = item ?? data;
            if (execution.type === 'command_execution' && addCommand(execution, data.type)) {
                continue;
            }
            const message = data.message;
            const label = item?.type ?? message?.role ?? data.role ?? data.type ?? data.status ?? 'JSON event';
            const content = message?.content ?? data.content;
            const tool = item?.tool ?? item?.name ?? data.tool_name ??
                (Array.isArray(content) ? content.find(block => block?.type === 'tool_use')?.name : null);
            entries.push({
                type: 'event', label: [label, tool].filter(part => typeof part === 'string').join(' · '),
                text: agentLogText(item) || agentLogText(message) || agentLogText(data),
                details: JSON.stringify(data, null, 2),
            });
            continue;
        }
        if (typeof data === 'string') {
            addText(agentLogText(data) + (last ? '' : '\n'));
            continue;
        }
        if (line || !last) addText(line + (last ? '' : '\n'));
    }
    if (trailingPartial) {
        entries.push({ type: 'notice', text: 'This page ends in the middle of a line. The fragment is shown as terminal text.' });
    }
    return entries;
}

window.agentsComponent = function() {
    const readSection = () => {
        const section = new URLSearchParams(window.location.search).get('agents');
        return agentSections.includes(section) ? section : null;
    };
    return {
        agentSection: 'configuration',
        backendReady: false,
        canOpen(section) {
            return (section !== 'interact' && section !== 'runs') || this.backendReady;
        },
        rememberSection(section) {
            agentNavigationWrite = agentNavigationWrite.then(async () => {
                const response = await fetch('/api/webui/ui-state/agents', {
                    method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({section}),
                });
                if (!response.ok) throw new Error('Could not save your Agents tab preference.');
            }).catch(error => { this.error = error.message; });
        },
        agentHref(section) {
            const url = new URL(window.location.href);
            url.searchParams.set('agents', section);
            url.hash = 'agents';
            return url.href;
        },
        followAgentLink(event, section) {
            if (!this.canOpen(section)) { event.preventDefault(); return; }
            if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
            event.preventDefault();
            this.switchAgentSection(section);
        },
        switchAgentSection(section) {
            if (!this.loaded || !this.canOpen(section) || section === this.agentSection) return;
            window.history.pushState(window.history.state, '', this.agentHref(section));
            this.notice = '';
            this.agentSection = section;
            this.rememberSection(section);
        },
        readAgentLocation(preferred = null) {
            if (!this.loaded || window.location.hash !== '#agents') return;
            const requested = readSection() || preferred || 'configuration';
            const section = this.canOpen(requested) ? requested : 'configuration';
            if (section !== this.agentSection) this.notice = '';
            this.agentSection = section;
            if (readSection() !== this.agentSection) {
                window.history.replaceState(window.history.state, '', this.agentHref(this.agentSection));
            }
            if (this.agentSection !== preferred && !this.wizardSetupPending) this.rememberSection(this.agentSection);
        },

        ...window.HintMixin.createSingleHint({ useApi: false, storageKey: 'agents_easy_mode_dismissed' }),
        wizardSetup: null,
        wizardSetupAdvanced: false,
        get wizardSetupPending() {
            return !!this.$store.agentChat.pendingWizardHandoff && !this.backendReady;
        },
        get showEasySetup() {
            return this.wizardSetup ? !this.wizardSetupAdvanced : this.showHeroCTA;
        },
        syncWizardSetup() {
            const handoff = this.$store.agentChat.pendingWizardHandoff;
            if (!handoff) {
                this.wizardSetup = null;
                return;
            }
            if (!this.loaded || this.backendReady || this.agentSection !== 'configuration' || this.wizardSetup === handoff) return;
            this.wizardSetup = handoff;
            this.wizardSetupAdvanced = false;
            this.failureRule = null;
            this.startSetup();
        },
        cancelSetup() {
            this.$store.agentChat.cancelWizardHandoff();
            if (this.showHeroCTA) this.goToSetupStep(0);
            else {
                this.setupStep = 0;
                this.$nextTick(() => this.$refs.easySwitch.focus());
            }
        },
        setupStep: 0,
        setupBackend: 'codex',
        setupModel: '',
        setupContextTokens: null,
        contextWindowTokens: null,
        ollamaModels: [],
        loadingModels: false,
        modelError: '',
        failureRule: null,
        savedConfig: {},
        launcherPreferences: { visible: true, destination: 'floating' },
        savedLauncherPreferences: { visible: true, destination: 'floating' },
        installed: {},
        setupGuides: {
            codex: 'https://developers.openai.com/codex/cli/',
            claude: 'https://code.claude.com/docs/en/quickstart',
            gemini: 'https://geminicli.com/docs/get-started/installation/',
            opencode: 'https://opencode.ai/docs/',
        },
        runEnvironment: '',
        trainingJobs: [],
        jobRequest: 0,
        jobsMessage: '',
        config: {
            enabled: false, backend: 'codex', model: '', instruction_dirs: '',
            binary: '', arguments: '', api_url: '', log_retention_jobs: 20, max_context_tokens: null,
        },
        backends: window.agentBackendLabels,
        install: {},
        events: [],
        variables: [],
        templates: [],
        runs: [],
        hasCompletedRuns: false,
        canClearHistory: false,
        viewingArchive: false,
        historyPage: 0,
        hasMoreRuns: false,
        get unreadFailure() { return this.$store.agentRunStatus.unreadFailure; },
        editor: null,
        deletingTemplate: null,
        selectedRun: null,
        runLog: newAgentLog(),
        logRun: null,
        sessionLog: newAgentLog(),
        logTrigger: null,
        runForm: { template_id: '', job_id: '' },
        pending: '',
        loaded: false,
        error: '',
        notice: '',

        async init() {
            if (!await window.waitForAuthReady()) return;
            if (!this.$store.cloudAuth.shouldShowAdminTab) {
                this.error = 'Agent settings and runs are available to administrators only.';
                return;
            }
            await this.loadHeroCTAState();
            this.$watch('agentSection', section => {
                if (section === 'runs' && !this.selectedRun && this.runs.length) {
                    this.$nextTick(() => this.work('Loading run details…', () => this.refreshSelectedRun()));
                }
            });
            await this.loadAgents();
        },

        get runEnvironments() {
            const names = new Set(this.$store.trainer.environments.map(env => env.name));
            if (this.runEnvironment) names.add(this.runEnvironment);
            return [...names];
        },

        get runTemplate() {
            return this.templates.find(template => template.id === this.runForm.template_id);
        },

        async selectEnvironment(environment, previousRun = null) {
            const request = ++this.jobRequest;
            this.runEnvironment = environment;
            this.runForm.job_id = '';
            this.trainingJobs = [];
            this.jobsMessage = '';
            if (!environment) {
                if (previousRun) this.runForm.job_id = previousRun.job_id;
                return;
            }
            this.jobsMessage = 'Loading training runs…';
            try {
                const { jobs } = await this.request('/training-jobs?' + new URLSearchParams({ environment }));
                if (request !== this.jobRequest) return;
                this.trainingJobs = jobs;
                this.runForm.job_id = previousRun
                    ? (jobs.find(job => job.job_id === previousRun.job_id)?.job_id || '')
                    : (jobs[0]?.job_id || '');
                this.jobsMessage = !jobs.length ? 'This environment has no recorded training runs.' :
                    (previousRun && !this.runForm.job_id ? 'The previous job is unavailable. Choose a run.' : '');
            } catch (error) {
                if (request === this.jobRequest) this.jobsMessage = error.message;
            }
        },

        request: window.requestAgents,

        async work(message, action) {
            if (this.pending) return;
            this.pending = message;
            this.error = '';
            this.notice = '';
            try {
                await action();
            } catch (error) {
                this.error = error.message;
            } finally {
                this.pending = '';
            }
        },

        applyConfig(data) {
            for (const key of Object.keys(this.config)) {
                this.config[key] = data[key] ?? '';
            }
            this.config.max_context_tokens = data.max_context_tokens ?? null;
            this.contextWindowTokens = data.context_window_tokens ?? null;
            this.savedConfig = { ...this.config };
            this.backendReady = data.backend_ready === true;
            this.installed = data.installed;
            this.install = data.install;
            this.events = data.events;
            this.variables = data.variables;
            this.applyLauncherState({ ...data.launcher, backend_ready: this.backendReady });
            window.dispatchEvent(new Event('agent-chat-metadata-changed'));
        },

        get launcherPreferencesDirty() {
            return this.launcherPreferences.visible !== this.savedLauncherPreferences.visible ||
                this.launcherPreferences.destination !== this.savedLauncherPreferences.destination;
        },

        applyLauncherState({ visible, destination, backend_ready }, preserveDraft = true) {
            const keepDraft = preserveDraft && this.launcherPreferencesDirty;
            this.savedLauncherPreferences = { visible, destination };
            if (!keepDraft) this.launcherPreferences = { visible, destination };
            window.dispatchEvent(new CustomEvent('agent-launcher-state', { detail: { visible, destination, backend_ready } }));
        },

        async saveLauncherPreferences(preferences = this.launcherPreferences) {
            await this.work('Saving chat launcher preferences…', async () => {
                this.applyLauncherState(await this.request('/launcher', 'PUT', preferences), false);
                this.notice = 'Chat launcher preferences saved.';
            });
        },

        get setupTool() {
            return this.setupBackend === 'ollama' ? 'codex' : this.setupBackend;
        },

        get setupReady() {
            return this.contextValid(this.setupContextTokens, this.setupBackend, this.setupModel) && this.installed[this.setupTool] && (this.setupBackend !== 'ollama' ||
                (!this.loadingModels && this.ollamaModels.includes(this.setupModel)));
        },

        modelContextLimit(backend, model) {
            return backend === this.savedConfig.backend && model === this.savedConfig.model ? this.contextWindowTokens : null;
        },

        contextValid(value, backend, model) {
            if (value === null || value === '') return true;
            const limit = this.modelContextLimit(backend, model);
            return Number.isSafeInteger(value) && value > 0 && (!limit || value <= limit);
        },

        chooseSetupBackend(backend) {
            this.notice = this.error = '';
            this.setupModel = backend === this.savedConfig.backend ? this.savedConfig.model : '';
            if (backend === 'ollama') this.loadOllamaModels();
        },

        async loadOllamaModels() {
            if (this.loadingModels) return;
            this.loadingModels = true;
            this.modelError = '';
            this.ollamaModels = [];
            try {
                this.ollamaModels = (await this.request('/ollama/models')).models;
                if (this.setupBackend === 'ollama' && !this.ollamaModels.includes(this.setupModel)) {
                    this.setupModel = this.ollamaModels.length === 1 ? this.ollamaModels[0] : '';
                }
            } catch (error) {
                this.modelError = error.message;
            } finally {
                this.loadingModels = false;
            }
        },

        get repairTemplate() {
            return this.templates.find(t => t.id === 'job-repair' && t.events.length === 1 && t.events[0] === 'job.failed');
        },

        manageAutomaticRuns() {
            this.notice = this.error = '';
            if (!this.repairTemplate) {
                this.switchAgentSection('templates');
                return;
            }
            this.failureRule = { enabled: this.repairTemplate.enabled, threshold: this.repairTemplate.threshold };
            this.$nextTick(() => this.$refs.automaticSwitch.focus());
        },

        closeFailureRule() {
            const manageRuns = this.$refs.manageRuns;
            this.failureRule = null;
            this.$nextTick(() => requestAnimationFrame(() => manageRuns.focus()));
        },

        async saveFailureRule() {
            await this.work('Saving automatic repairs…', async () => {
                const id = encodeURIComponent(this.repairTemplate.id);
                const rule = { ...this.failureRule };
                if (!rule.enabled) rule.threshold = this.repairTemplate.threshold;
                const updated = await this.request('/templates/' + id + '/failure-trigger', 'PATCH', rule);
                this.templates = this.templates.map(template => template.id === updated.id ? updated : template);
                this.closeFailureRule();
                this.notice = 'Automatic repair settings saved.';
            });
        },

        get automaticTemplates() {
            return this.templates.filter(template => template.enabled && template.events.length);
        },

        goToSetupStep(step) {
            this.notice = this.error = '';
            this.setupStep = step;
            this.$nextTick(() => this.$refs[['setupStart', 'setupProvider', 'setupReview'][step]]?.focus());
        },

        startSetup() {
            this.setupBackend = this.savedConfig.backend;
            if (!this.savedConfig.enabled && this.setupBackend === 'codex' && !this.installed.codex) {
                this.setupBackend = Object.keys(this.installed).find(tool => this.installed[tool]) || 'codex';
            }
            this.setupModel = this.setupBackend === this.savedConfig.backend ? this.savedConfig.model : '';
            this.setupContextTokens = this.savedConfig.max_context_tokens ?? null;
            this.goToSetupStep(1);
            if (this.setupBackend === 'ollama') this.loadOllamaModels();
        },

        async checkSetupTools() {
            await this.work('Checking installed tools…', async () => {
                this.installed = (await this.request('/config')).installed;
                if (this.installed[this.setupTool]) this.notice = 'Tool found on the server.';
                else this.error = 'Tool is still missing.';
            });
        },

        async finishSetup() {
            const wizardSetup = this.wizardSetup;
            await this.saveConfig({
                ...this.savedConfig, backend: this.setupBackend, model: this.setupModel,
                max_context_tokens: this.setupContextTokens, enabled: true,
            });
            if (!this.error && (!wizardSetup || this.backendReady)) {
                this.setupStep = 0;
                if (!wizardSetup) this.$nextTick(() => requestAnimationFrame(() => this.$refs.setupStart.focus()));
            }
        },

        setMode(easy) {
            if (easy === this.showEasySetup) return;
            if (!easy && this.setupStep > 0) {
                this.config.backend = this.setupBackend;
                this.config.model = this.setupModel;
                this.config.max_context_tokens = this.setupContextTokens;
            }
            this.setupStep = 0;
            this.failureRule = null;
            this.error = this.notice = '';
            if (this.wizardSetup) this.wizardSetupAdvanced = !easy;
            else if (easy) this.restoreHeroCTA();
            else this.dismissHeroCTA();
        },

        async loadAgents() {
            await this.work('Loading agent settings…', async () => {
                const [config, templates] = await Promise.all([
                    this.request('/config'), this.request('/templates'), this.fetchRunPage(),
                ]);
                this.applyConfig(config);
                this.templates = templates.templates;
                await agentNavigationWrite;
                const response = await fetch('/api/webui/ui-state/agents');
                if (!response.ok) throw new Error('Could not load your Agents tab preference.');
                const preference = await response.json();
                this.loaded = true;
                this.readAgentLocation(preference.section);
            });
        },

        async saveConfig(settings = this.config) {
            await this.work('Saving agent settings…', async () => {
                this.applyConfig(await this.request('/config', 'PUT', { ...settings, max_context_tokens: settings.max_context_tokens === '' ? null : settings.max_context_tokens }));
                this.notice = 'Agent settings saved.';
            });
        },

        editTemplate(template) {
            this.deletingTemplate = null;
            this.editor = template ? { ...template, events: [...template.events] } : {
                name: '', description: '', builtin: false, prompt: '', enabled: false, events: [], threshold: 1,
            };
            this.error = '';
            this.notice = '';
            this.$nextTick(() => this.$refs.templateName.focus());
        },

        async saveTemplate() {
            await this.work('Saving template…', async () => {
                const { id, ...form } = this.editor;
                await this.request(id ? `/templates/${encodeURIComponent(id)}` : '/templates', id ? 'PUT' : 'POST', form);
                window.dispatchEvent(new Event('agent-chat-metadata-changed'));
                this.editor = null;
                this.templates = (await this.request('/templates')).templates;
                this.notice = 'Template saved.';
            });
        },

        async deleteTemplate() {
            await this.work('Deleting template…', async () => {
                const { id } = this.deletingTemplate;
                await this.request(`/templates/${encodeURIComponent(id)}`, 'DELETE');
                window.dispatchEvent(new Event('agent-chat-metadata-changed'));
                this.deletingTemplate = null;
                if (this.editor?.id === id) this.editor = null;
                if (this.runForm.template_id === id) this.runForm.template_id = '';
                this.templates = (await this.request('/templates')).templates;
                this.notice = 'Template deleted.';
            });
        },

        prepareRun(templateId, previousRun = null) {
            this.error = '';
            this.notice = '';
            if (!this.canOpen('runs')) return;
            this.runForm.template_id = templateId;
            this.selectEnvironment(previousRun?.config_name || '', previousRun);
            this.$refs.manualRun.showModal();
            this.$nextTick(() => this.$refs.runJob.focus());
        },

        async submitRun() {
            await this.work('Submitting agent run…', async () => {
                const run = await this.request('/runs', 'POST', this.runForm);
                this.$refs.manualRun.close();
                this.showRun(run);
                this.switchAgentSection('runs');
                this.notice = 'Agent run submitted.';
                await this.fetchRunPage(false, 0);
                this.$refs.runList.scrollTop = 0;
            });
        },

        async fetchRunPage(archived = this.viewingArchive, page = this.historyPage) {
            const query = new URLSearchParams({ page_size: agentRunPageSize, page });
            if (archived) query.set('archived', 'true');
            const data = await this.request('/runs?' + query);
            if (page > 0 && !data.runs.length) return this.fetchRunPage(archived, 0);
            this.applyRuns(data, archived, page);
        },

        applyRuns(data, archived, page) {
            this.viewingArchive = archived;
            this.historyPage = page;
            this.runs = data.runs;
            this.hasCompletedRuns = data.has_completed;
            this.canClearHistory = data.can_clear_history;
            this.hasMoreRuns = data.has_more;
            this.$store.agentRunStatus.setUnreadFailure(data.unread_failure);
        },

        async markAllRead() {
            await this.work('Marking agent failures as read…', async () => {
                const { acknowledged, unread_failure } = await this.request('/runs/acknowledge-all', 'POST');
                this.$store.agentRunStatus.setUnreadFailure(unread_failure);
                this.notice = acknowledged === 1 ? 'Marked 1 failure as read.' : `Marked ${acknowledged} failures as read.`;
            });
        },

        async openRun(id) {
            await this.work('Loading run details…', async () => {
                const path = `/runs/${encodeURIComponent(id)}`;
                const run = await this.request(path);
                const archived = run.history_state === 'archived';
                this.showRun(run);
                await this.$nextTick();
                if (this.agentSection !== 'runs' || !this.$refs.runDetails?.getClientRects().length) return;
                if (run.failure_version && !run.acknowledged_at) {
                    await this.request(path + '/acknowledge', 'POST', { version: run.failure_version });
                }
                await this.fetchRunPage(archived, archived === this.viewingArchive ? this.historyPage : 0);
            });
        },

        showRun(run) {
            if (this.selectedRun?.id !== run.id) this.runLog = newAgentLog();
            this.selectedRun = run;
            this.loadLogPage(run, this.runLog, this.runLog.pageNumber);
        },

        openLog(run, trigger) {
            this.logRun = run;
            this.logTrigger = trigger;
            this.sessionLog = newAgentLog();
            this.$refs.sessionLog.showModal();
            this.loadLogPage(run, this.sessionLog, 0);
        },

        closeLog() {
            this.logRun = null;
            this.sessionLog = newAgentLog();
            this.logTrigger?.focus();
            this.logTrigger = null;
        },

        async loadLogPage(run, log, page, cursor = log.cursors[page]) {
            if (!run || log.loading) return;
            log.loading = true;
            log.error = '';
            try {
                const result = await this.request(`/runs/${encodeURIComponent(run.id)}/log?` +
                    new URLSearchParams({ after: cursor }));
                log.cursors[page] = cursor;
                log.pageNumber = page;
                log.page = result;
                log.entries = agentLogEntries(result);
                log.visibleEntries = agentLogBatchSize;
            } catch (error) {
                log.error = error.message;
            } finally {
                log.loading = false;
            }
        },

        showMoreLogEntries(log) {
            log.visibleEntries += agentLogBatchSize;
        },

        emptyLogMessage(page) {
            if (!page) return '';
            if (page.retention === 'expired') return 'This session log has expired.';
            if (page.status === 'waiting') return 'Waiting for a training event. Refresh log to check again.';
            if (['queued', 'running'].includes(page.status)) return 'Waiting for output. Refresh log to check again.';
            if (page.retention === 'not_recorded') return 'A full session log was not recorded for this run.';
            return 'This run produced no session output.';
        },

        get savedRunOutput() {
            if (this.runLog.loading || (this.runLog.page?.text && this.selectedRun?.status !== 'failed')) return [];
            return agentLogEntries({text: this.selectedRun?.output, status: this.selectedRun?.status});
        },

        async loadRunHistory(archived, page = 0) {
            await this.work('Loading run history…', async () => {
                await this.fetchRunPage(archived, page);
                await this.refreshSelectedRun();
            });
        },

        async archiveCompletedRuns(runId) {
            await this.work('Archiving completed runs…', async () => {
                const query = new URLSearchParams({ page_size: agentRunPageSize });
                if (runId) query.set('run_id', runId);
                const data = await this.request('/runs/archive-completed?' + query, 'POST');
                this.applyRuns(data, false, 0);
                await this.refreshSelectedRun();
                this.notice = data.archived === 1 ? 'Archived 1 completed run.' : `Archived ${data.archived} completed runs.`;
            });
        },

        async clearHistory() {
            const scope = this.viewingArchive ? 'archived runs' : 'completed and failed runs in run history';
            if (!window.confirm(`Clear all ${scope} and permanently delete their session logs and saved output?`)) return;
            await this.work('Clearing run history…', async () => {
                const query = new URLSearchParams({ page_size: agentRunPageSize });
                const path = this.viewingArchive ? '/runs/clear-completed' : '/runs/clear-history';
                if (this.viewingArchive) query.set('archived', 'true');
                const data = await this.request(path + '?' + query, 'POST');
                this.applyRuns(data, this.viewingArchive, 0);
                await this.refreshSelectedRun();
                this.notice = data.cleared === 1 ? 'Cleared 1 run.' : `Cleared ${data.cleared} runs.`;
            });
        },

        async refreshSelectedRun() {
            if (!this.runs.some(run => run.id === this.selectedRun?.id)) {
                this.selectedRun = null;
                this.runLog = newAgentLog();
                this.$refs.runList.scrollTop = 0;
            }
            const id = this.selectedRun?.id ?? this.runs[0]?.id;
            if (!id || (!this.selectedRun && this.unreadFailure?.id === id)) return;
            const run = await this.request(`/runs/${encodeURIComponent(id)}`);
            if (run.history_state === 'cleared' || (run.history_state === 'archived') !== this.viewingArchive) {
                this.selectedRun = null;
                this.runLog = newAgentLog();
            } else {
                this.showRun(run);
            }
        },
    };
};
