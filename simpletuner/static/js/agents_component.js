const agentSections = ['interact', 'runs', 'configuration', 'templates'];
let agentNavigationWrite = Promise.resolve();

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
            this.agentSection = section;
            this.rememberSection(section);
        },
        readAgentLocation(preferred = null) {
            if (!this.loaded || window.location.hash !== '#agents') return;
            const requested = readSection() || preferred || 'configuration';
            this.agentSection = this.canOpen(requested) ? requested : 'configuration';
            if (readSection() !== this.agentSection) {
                window.history.replaceState(window.history.state, '', this.agentHref(this.agentSection));
            }
            if (this.agentSection !== preferred) this.rememberSection(this.agentSection);
        },

        ...window.HintMixin.createSingleHint({ useApi: false, storageKey: 'agents_easy_mode_dismissed' }),
        setupStep: 0,
        setupBackend: 'codex',
        setupModel: '',
        ollamaModels: [],
        loadingModels: false,
        modelError: '',
        failureRule: null,
        savedConfig: {},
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
            binary: '', arguments: '', api_url: '',
        },
        backends: {
            codex: 'Codex', claude: 'Claude', gemini: 'Gemini',
            opencode: 'OpenCode', ollama: 'Ollama (via Codex CLI)', custom: 'Custom CLI',
        },
        install: {},
        events: [],
        variables: [],
        templates: [],
        runs: [],
        unreadFailure: null,
        editor: null,
        deletingTemplate: null,
        selectedRun: null,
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

        async request(path, method = 'GET', body) {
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
        },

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
            this.savedConfig = { ...this.config };
            this.backendReady = data.backend_ready === true;
            this.installed = data.installed;
            this.install = data.install;
            this.events = data.events;
            this.variables = data.variables;
        },

        get setupTool() {
            return this.setupBackend === 'ollama' ? 'codex' : this.setupBackend;
        },

        get setupReady() {
            return this.installed[this.setupTool] && (this.setupBackend !== 'ollama' ||
                (!this.loadingModels && this.ollamaModels.includes(this.setupModel)));
        },

        async loadOllamaModels() {
            if (this.loadingModels) return;
            this.loadingModels = true;
            this.modelError = '';
            this.ollamaModels = [];
            try {
                this.ollamaModels = (await this.request('/ollama/models')).models;
                if (!this.ollamaModels.includes(this.setupModel)) {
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

        async saveFailureRule() {
            await this.work('Saving automatic repairs…', async () => {
                const id = encodeURIComponent(this.repairTemplate.id);
                const rule = { ...this.failureRule };
                if (!rule.enabled) rule.threshold = this.repairTemplate.threshold;
                const updated = await this.request('/templates/' + id + '/failure-trigger', 'PATCH', rule);
                this.templates = this.templates.map(template => template.id === updated.id ? updated : template);
                this.failureRule = null;
                this.notice = 'Automatic repair settings saved.';
                this.$nextTick(() => this.$refs.manageRuns.focus());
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
            this.setupModel = this.savedConfig.backend === 'ollama' ? this.savedConfig.model : '';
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
            const model = this.setupBackend === 'ollama' ? this.setupModel :
                (this.setupBackend === this.savedConfig.backend ? this.savedConfig.model : '');
            await this.saveConfig({ ...this.savedConfig, backend: this.setupBackend, model, enabled: true });
            if (!this.error) {
                this.setupStep = 0;
                this.$nextTick(() => this.$refs.setupStart.focus());
            }
        },

        switchSetupMode(advanced) {
            if (advanced && this.setupStep > 0) {
                if (this.config.backend !== this.setupBackend) this.config.model = '';
                this.config.backend = this.setupBackend;
                if (this.setupBackend === 'ollama') this.config.model = this.setupModel;
            }
            this.setupStep = 0;
            this.failureRule = null;
            this.error = this.notice = '';
            if (advanced) {
                this.dismissHeroCTA();
                this.$nextTick(() => this.$refs.easySwitch.focus());
            } else {
                this.restoreHeroCTA();
                this.$nextTick(() => this.$refs.setupStart.focus());
            }
        },

        async loadAgents() {
            await this.work('Loading agent settings…', async () => {
                const [config, templates, runs] = await Promise.all([
                    this.request('/config'), this.request('/templates'), this.request('/runs'),
                ]);
                this.applyConfig(config);
                this.templates = templates.templates;
                this.applyRuns(runs);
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
                this.applyConfig(await this.request('/config', 'PUT', settings));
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
                this.editor = null;
                this.templates = (await this.request('/templates')).templates;
                this.notice = 'Template saved.';
            });
        },

        async deleteTemplate() {
            await this.work('Deleting template…', async () => {
                const { id } = this.deletingTemplate;
                await this.request(`/templates/${encodeURIComponent(id)}`, 'DELETE');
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
            this.switchAgentSection('runs');
            this.$nextTick(() => this.$refs.runJob.focus());
        },

        async submitRun() {
            await this.work('Submitting agent run…', async () => {
                this.selectedRun = await this.request('/runs', 'POST', this.runForm);
                this.applyRuns(await this.request('/runs'));
                this.notice = 'Agent run submitted.';
            });
        },

        applyRuns(data) {
            this.runs = data.runs;
            this.unreadFailure = data.unread_failure ?? null;
        },

        async openRun(id) {
            await this.work('Loading run details…', async () => {
                const path = `/runs/${encodeURIComponent(id)}`;
                const run = await this.request(path);
                this.selectedRun = run;
                await this.$nextTick();
                if (this.agentSection !== 'runs' || !this.$refs.runDetails?.getClientRects().length) return;
                if (run.failure_version && !run.acknowledged_at) {
                    await this.request(path + '/acknowledge', 'POST', { version: run.failure_version });
                }
                this.applyRuns(await this.request('/runs'));
            });
        },

        async refreshRuns() {
            await this.work('Refreshing agent runs…', async () => {
                this.applyRuns(await this.request('/runs'));
                if (this.selectedRun) {
                    this.selectedRun = await this.request(`/runs/${encodeURIComponent(this.selectedRun.id)}`);
                }
            });
        },
    };
};
