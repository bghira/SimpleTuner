window.navigateSettingsTabs = event => {
    const tabs = [...event.currentTarget.querySelectorAll('[role="tab"]')];
    const index = tabs.indexOf(event.target);
    const next = {
        ArrowLeft: (index + tabs.length - 1) % tabs.length,
        ArrowRight: (index + 1) % tabs.length,
        Home: 0, End: tabs.length - 1,
    }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    tabs[next].focus();
    tabs[next].click();
};

function outputChoices(settings, scope, parent) {
    const options = [{
        value: parent || scope === 'worker' ? '@environment' : '', title: 'Training configuration',
        help: parent ? 'Use the run’s output directory and publishing settings, ignoring the inherited default.' : {
            local: 'Save to the output directory in the training configuration on this server.',
            worker: 'Leave results in the run’s output directory on the worker.',
            cloud: 'Use the run’s own settings. Files on temporary disks can be lost when a rental ends.',
        }[scope],
    }];
    if (scope === 'vast') {
        options[0] = {value: '@environment', title: 'Ask before launch',
            help: 'Choose durable storage at submission unless the run already returns outputs to the server.'};
    }
    if (!parent && scope === 'worker') {
        options.unshift({value: '', title: 'Ask before launch', help: 'Choose where results go when you submit a job.'});
    }
    if (scope !== 'local') {
        options.push({
            value: '@return', title: 'Return to orchestrator',
            help: 'Send the completed output directory back to this server.' +
                (['replicate', 'cloud'].includes(scope) ? ' Replicate needs a reachable webhook.' : ''),
        });
    }
    for (const target of settings.destinations) {
        if (target.kind === 'directory' && !['local', 'worker'].includes(scope)) continue;
        const help = {
            directory: 'Save each run in its own folder under ' + target.path + ' on the training machine.',
            hub: 'Publish to ' + target.repo + ' on Hugging Face Hub.',
            s3: 'Upload each run to its own folder in s3://' + target.bucket + '/' + target.path,
        }[target.kind];
        options.push({value: target.name, title: target.name, help});
    }
    if (parent) {
        const inherited = !parent.value && scope === 'worker' ?
            {title: 'Ask before launch', help: 'Choose a destination before training starts.'} :
            options.find(option => option.value === (parent.value || '@environment')) ||
            {title: 'Choose a durable target', help: 'This worker cannot keep results on its disk.'};
        options.unshift({value: '', title: 'Inherit · ' + inherited.title,
            help: 'Follows ' + parent.name + '. ' + (inherited.value === '@environment' && scope !== 'vast' ?
                'Use the run’s output directory and publishing settings.' : inherited.help)});
    }
    return options;
}

async function storageRequest(url, options) {
    const response = await fetch(url, options);
    const data = await response.json();
    if (!response.ok) {
        const validation = data.errors?.[0];
        const message = validation ? [validation.field, validation.message].join(' · ') : data.error ?? data.detail;
        throw new Error(Array.isArray(message) ? message[0].msg : message);
    }
    return data;
}

function saveStorage(settings) {
    return storageRequest('/api/storage', {
        method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(settings),
    });
}

function providerRequest(path, data, method = 'POST') {
    return storageRequest('/api/storage/' + path, {
        method, headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data),
    });
}

const storageEditor = {
    accountId: '', accountToken: '', connectedAccount: '', jurisdiction: 'default', newBucket: '',
    namespaces: [], namespace: '', repos: [], newRepo: '', modelSearch: '', moreModels: false, hubAccountToken: '', setupKind: '',
    editing: false,
    async request(send, done) {
        this.error = this.notice = '';
        this.busy = true;
        try {
            done(await send());
        } catch (err) {
            this.error = err.message;
        } finally {
            this.busy = false;
        }
    },
    start(kind, existing = null) {
        this.editing = !!existing;
        this.setupKind = existing?.r2_jurisdiction ? 'r2' : kind;
        this.jurisdiction = existing?.r2_jurisdiction || 'default';
        this.accountId = this.accountToken = this.connectedAccount = this.newBucket = '';
        this.namespace = this.newRepo = this.modelSearch = this.hubAccountToken = '';
        this.moreModels = false;
        this.namespaces = [];
        this.repos = [];
        this.buckets = [];
        this.draft = existing ? {...existing} : {kind: kind === 'r2' ? 's3' : kind, name: '', path: '', repo: '', endpoint: '', region: '', bucket: '',
            access_key: null, secret_key: null, hub_token: null, checkpoints: false, full_training_state: false, validations: false};
        this.error = this.notice = '';
        if (!existing && kind === 'r2') return this.discover();
        if (!existing && kind === 'hub') return this.hub('namespaces');
    },
    clearBuckets() {
        this.buckets = [];
        this.draft.bucket = this.connectedAccount = '';
    },
    discover(connect = false) {
        this.clearBuckets();
        return this.request(async () => {
            if (connect) {
                await providerRequest('r2/account', {account: this.accountId, token: this.accountToken}, 'PUT');
                this.accountToken = '';
            }
            return storageRequest('/api/storage/r2/buckets?jurisdiction=' + this.jurisdiction);
        }, data => {
            this.buckets = data.buckets;
            this.connectedAccount = data.account;
            if (!data.buckets.length) this.notice = 'No buckets in this jurisdiction.';
        });
    },
    createBucket() {
        return this.request(() => providerRequest('r2/buckets', {account: this.connectedAccount,
            jurisdiction: this.jurisdiction, bucket: this.newBucket}), ({bucket}) => {
            this.buckets.push(bucket);
            this.draft.bucket = bucket;
            this.newBucket = '';
        });
    },
    hub(action) {
        return this.request(() => providerRequest('hub/' + action, {
            token: this.hubAccountToken || null, namespace: this.namespace, repo: this.newRepo, search: this.modelSearch,
        }), data => {
            if (action === 'namespaces') {
                this.namespaces = data.namespaces;
                this.namespace = '';
                this.repos = [];
            } else if (action === 'models') {
                this.repos = data.repos;
                this.moreModels = data.more;
            } else {
                this.repos.push(data.repo);
                this.draft.repo = data.repo;
                this.newRepo = '';
            }
        });
    },
    persistDraft() {
        if (this.setupKind === 'r2' && !this.editing) {
            const {name, path, bucket, checkpoints, validations} = this.draft;
            return providerRequest('r2/targets', {name, path, bucket, checkpoints, validations,
                revision: this.settings.revision, account: this.connectedAccount, jurisdiction: this.jurisdiction});
        }
        const destinations = this.editing ? this.settings.destinations.map(target =>
            target.name === this.draft.name ? this.draft : target) : [...this.settings.destinations, this.draft];
        return saveStorage({...this.settings, destinations});
    },
};

window.storagePage = () => ({
    ...window.HintMixin.createSingleHint({useApi: false, storageKey: 'storage_hero_dismissed'}),
    tab: 'outputs', defaults: {},
    settings: null, workers: [], error: '', notice: '', busy: false, draft: null, buckets: [],
    ...storageEditor,
    init() {
        this.loadHeroCTAState();
        return this.request(() => storageRequest('/api/storage'), data => {
            this.settings = data.settings;
            for (const row of this.rows) this.defaults[row.key] = data.settings[row.key];
            this.workers = data.workers;
            this.localCache = data.local_cache;
            if (!this.localCache) this.cacheWorker = this.cacheWorkers[0]?.id || '';
        });
    },
    localCache: false, cacheWorker: '', inventory: null,
    get cacheWorkers() {
        return this.workers.filter(w => !w.removed);
    },
    size(bytes) {
        return new Intl.NumberFormat(undefined, {maximumFractionDigits: 2}).format(bytes / 2 ** 30) + ' GiB';
    },
    cacheFilter: '', cachePage: 1, cachePageSize: 10, cacheMatches: [], cacheSelection: new Set(),
    get cachePages() {
        return Math.max(1, Math.ceil(this.cacheMatches.length / this.cachePageSize));
    },
    get visibleCache() {
        const start = (this.cachePage - 1) * this.cachePageSize;
        return this.cacheMatches.slice(start, start + this.cachePageSize);
    },
    get selectedOnPage() {
        return this.visibleCache.filter(row => this.cacheSelection.has(this.cacheKey(row))).length;
    },
    get pageSelected() {
        return this.visibleCache.length > 0 && this.selectedOnPage === this.visibleCache.length;
    },
    cacheKey(row) {
        return row.model + '/' + row.revision;
    },
    filterCache(value, page = 1) {
        this.cacheFilter = value;
        const term = value.trim().toLowerCase();
        const rows = this.inventory?.revisions || [];
        this.cacheMatches = term ? rows.filter(row =>
            [row.model, row.revision, ...row.refs].some(text => text.toLowerCase().includes(term))
        ) : rows;
        this.cacheSelection.clear();
        this.cachePage = Math.min(page, this.cachePages);
    },
    selectVisibleCache(checked) {
        for (const row of this.visibleCache) this.toggleCacheRow(row, checked);
    },
    selectAllMatches() {
        this.cacheSelection = new Set(this.cacheMatches.map(row => this.cacheKey(row)));
    },
    toggleCacheRow(row, checked) {
        const key = this.cacheKey(row);
        if (checked) this.cacheSelection.add(key);
        else this.cacheSelection.delete(key);
    },
    reviewSelectedCache() {
        const selected = this.cacheMatches.filter(row => this.cacheSelection.has(this.cacheKey(row)));
        if (selected.length) return this.cache('preview', selected);
    },
    async cache(action = 'list', rows = [], confirmation) {
        const query = this.cacheWorker ? '?worker_id=' + encodeURIComponent(this.cacheWorker) : '';
        const targets = rows.map(({model, revision}) => ({model, revision}));
        const selection = targets.length > 1 ? {targets} : targets[0];
        const request = {method:'POST', headers:{'Content-Type': 'application/json'},
            body:JSON.stringify({action, ...selection, confirmation})};
        let reply;
        await this.request(() => storageRequest('/api/storage/model-cache' + query, request), data => { reply = data; });
        if (!reply) return;
        if (action === 'list') {
            this.inventory = reply;
            this.filterCache(this.cacheFilter, this.cachePage);
        }
        if (action === 'preview') {
            const host = this.cacheWorkers.find(w => w.id === this.cacheWorker)?.name || 'this server';
            const summary = targets.length === 1 ? targets[0].model + ' at ' + targets[0].revision :
                targets.length + ' cached revisions';
            const preview = targets.slice(0, this.cachePageSize).map(t => t.model + ' · ' + t.revision.slice(0, 12));
            if (preview.length < targets.length) preview.push('… and ' + (targets.length - preview.length) + ' more');
            const details = targets.length > 1 ? '\n\n' + preview.join('\n') : '';
            const message = 'Remove ' + summary + ' from ' + host + '?\n' +
                'Estimated space freed · ' + this.size(reply.bytes) + '. The next run may need to download these files again.' + details;
            if (confirm(message)) await this.cache('delete', targets, reply.confirmation);
        }
        if (action === 'delete') {
            this.inventory = null;
            this.cacheSelection.clear();
            await this.cache();
        }
    },
    rows: [
        {key: 'local', name: 'Local training'},
        {key: 'worker', name: 'Self-managed GPU workers'},
        {key: 'cloud', name: 'Cloud providers'},
        {key: 'replicate', name: 'Replicate', inherit: true},
        {key: 'vast', name: 'Vast.ai', inherit: true},
    ],
    choices(row) {
        return outputChoices(this.settings, row.key, row.inherit && {name: 'Cloud providers', value: this.defaults.cloud});
    },
    switchTab(tab) {
        this.tab = tab;
        this.error = this.notice = '';
    },
    get changed() {
        return this.rows.some(row => this.defaults[row.key] !== this.settings[row.key]);
    },
    saveDefaults() {
        return this.request(() => saveStorage({...this.settings, ...this.defaults}), settings => {
            this.settings = settings;
            this.notice = 'Output defaults saved.';
        });
    },
    saveTarget() {
        return this.request(() => this.persistDraft(), settings => {
            this.settings = settings;
            this.draft = null;
            this.accountToken = this.hubAccountToken = '';
            this.notice = 'Target saved. Select it in Training outputs or Configure Worker → Storage.';
        });
    },
    removeTarget(name) {
        this.error = this.notice = '';
        if (this.rows.some(row => this.settings[row.key] === name || this.defaults[row.key] === name)) {
            this.error = 'Choose and save another destination in Training outputs first.';
            return;
        }
        const workers = {...this.settings.workers};
        const users = this.workers.filter(w => workers[w.id] === name);
        const active = users.filter(w => !w.removed);
        if (active.length) {
            this.error = 'Change the target in Configure Worker → Storage for ' + active.map(w => w.name).join(', ') + '.';
            return;
        }
        const target = this.settings.destinations.find(d => d.name === name);
        const tokenNote = target.r2_jurisdiction ? ' Revoke the “SimpleTuner ' + name + '” token in Cloudflare when its workers finish.' : '';
        const cleanup = users.length ? ' This also clears references from deleted workers.' : '';
        if (!confirm('Remove “' + name + '”? Stored files will stay in place.' + tokenNote + cleanup)) return;
        for (const w of users) delete workers[w.id];
        const destinations = this.settings.destinations.filter(d => d.name !== name);
        return this.request(() => saveStorage({...this.settings, destinations, workers}), settings => {
            this.settings = settings;
            this.notice = 'Target removed.';
        });
    },
});

window.workerStoragePicker = (provider, workerId) => ({
    choices: [], message: '', settings: null, output: '',
    async init() {
        try {
            const {settings, workers} = await storageRequest('/api/storage');
            const worker = workers.find(w => w.id === workerId && !w.removed);
            if (workerId && !worker) {
                this.message = 'Only the worker owner can change its output destination.';
                return;
            }
            const scope = worker ? worker.provider : provider;
            const parent = {
                worker: {name: 'Self-managed GPU workers', value: settings.worker},
                vast: {name: 'Vast.ai', value: settings.vast || settings.cloud},
                replicate: {name: 'Replicate', value: settings.replicate || settings.cloud},
            }[scope] || {name: 'Cloud providers', value: settings.cloud};
            this.choices = outputChoices(settings, scope, parent);
            if (workerId) {
                this.settings = settings;
                this.output = settings.workers[workerId] || '';
            }
        } catch (error) {
            this.message = 'Unable to load storage defaults. ' + error.message;
        }
    },
    get changed() {
        return this.settings && this.output !== (this.settings.workers[workerId] || '');
    },
    async save() {
        const workers = {...this.settings.workers};
        if (this.output) workers[workerId] = this.output;
        else delete workers[workerId];
        this.settings = await saveStorage({...this.settings, workers});
    },
});

window.requestDiskEstimate = (inputs, form) => {
    if (form) {
        for (const field of form.querySelectorAll('[data-disk-input]')) {
            if (field.value !== '') inputs[field.dataset.diskInput] = Number(field.value);
        }
    }
    return storageRequest('/api/training/worker-disk', {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(inputs),
    });
};

window.workerDiskPreview = () => ({
    get space() {
        return this.copyDatasets && this.disk?.copy ? this.disk.copy : this.disk;
    },
    get stagingCheckpoint() {
        return !!this.source && this.source !== '@choose';
    },
    get requiredGB() {
        return this.stagingCheckpoint ? this.space.resume_disk_gb : this.space.disk_gb;
    },
    get partial() {
        return this.disk.partial || this.disk.cache_partial;
    },
    get unmeasured() {
        const d = this.disk;
        const missing = [];
        if (!d.model_bytes) missing.push('model files');
        if (!d.trainable_parameters) missing.push('trainable weights');
        if (d.standard === null || d.rolling === null) missing.push('checkpoint count');
        if (d.cache_partial) missing.push('some storage costs');
        return missing.join(', ');
    },
    get finalOnly() {
        return this.disk.standard === 0 && this.disk.rolling === 0;
    },
    get segments() {
        const d = this.disk;
        const parts = [
            ['image', 'Container image', d.container_bytes],
            ['model', 'Model files', d.model_bytes],
            ['outputs', this.finalOnly ? 'Final export' : 'Peak outputs', d.output_peak_bytes],
            ['dataset', 'Hub dataset', d.dataset_bytes],
            ['latents', d.vae_cache_label, d.vae_cache_bytes],
            ['text', d.text_cache_label, d.text_cache_bytes],
            ['shards', 'Webshart shards', d.webshart_bytes],
            ['indexes', 'Indexes & transforms', d.webshart_index_bytes],
            ['downloads', 'Shard downloads', d.webshart_download_bytes],
            ['copy', 'Dataset copy', this.space.transfer_bytes],
            ['resume', 'Staged checkpoint', this.stagingCheckpoint ? d.checkpoint_bytes || null : 0],
            ['extra', 'Extra disk', d.extra_bytes],
            ['buffer', 'Buffer (15%)', this.stagingCheckpoint ? this.space.resume_buffer_bytes : this.space.buffer_bytes],
        ];
        return parts.filter(([key, , bytes]) => bytes > 0 || (key === 'resume' && bytes === null))
            .map(([key, label, bytes]) => ({key, label, bytes, color: 'var(--disk-' + key + ')'}));
    },
    get chart() {
        const parts = this.segments.filter(part => part.bytes > 0);
        const total = parts.reduce((sum, part) => sum + part.bytes, 0);
        if (!total) return 'none';
        let used = 0;
        const stops = parts.map(part => {
            const start = used;
            used += part.bytes;
            return part.color + ' ' + (start * 100 / total) + '% ' + (used * 100 / total) + '%';
        });
        return 'conic-gradient(' + stops.join(', ') + ')';
    },
    size(bytes) {
        if (bytes == null) return 'Unknown';
        if (!bytes) return '0 B';
        if (bytes < 1000) return bytes + ' B';
        const exponent = Math.min(4, Math.floor(Math.log10(bytes) / 3));
        return (bytes / 1000 ** exponent).toLocaleString(undefined, {maximumFractionDigits: 2}) +
            ' ' + ['B', 'KB', 'MB', 'GB', 'TB'][exponent];
    },
});

window.remoteOutputSetup = () => ({
    copyDatasets: false, keepAmount: 1, keepUnit: 24,
    get retentionHours() {
        return this.keepAmount * this.keepUnit;
    },
    disk: null,
    ...storageEditor,
    settings: null, workerId: '', workerName: '', provider: '', choice: '@return', scope: '',
    reason: '', hubToken: '', busy: false, error: '', notice: '', draft: null, buckets: [], button: null,
    runs: [], source: '', names: [], checkpoint: '', requested: '', loadingNames: false, inventoryError: '',
    async open({button, provider, reason, review}) {
        this.button = button;
        this.workerId = button.dataset.destination.split(',')[0];
        this.provider = provider;
        this.settings = null;
        this.copyDatasets = false;
        this.keepAmount = 1;
        this.keepUnit = 24;
        this.disk = review?.disk || null;
        this.reason = review?.output_error || reason;
        this.hubToken = '';
        this.choice = review?.output || '@return';
        this.requested = review?.requested;
        this.runs = review?.runs || [];
        this.source = '';
        this.names = [];
        this.checkpoint = '';
        this.loadingNames = false;
        this.inventoryError = '';
        this.scope = 'run';
        this.draft = null;
        this.$refs.outputDialog.showModal();
        await this.request(() => storageRequest('/api/storage'), ({settings, workers}) => {
            this.workerName = workers.find(row => row.id === this.workerId)?.name || this.workerId;
            if (this.choice === '@environment' && provider !== 'worker') this.choice = '@return';
            this.settings = settings;
        });
        if (!this.settings) return;
        const listed = this.$store.trainer.resumeSelection;
        const named = this.requested && !['latest', 'None'].includes(this.requested);
        let source = '';
        if (this.requested && this.requested !== 'None') {
            if (named && !/^(s3|r2|https):\/\//.test(this.requested)) {
                source = listed?.environment === button.dataset.environment && listed.name === this.requested &&
                    this.runs.some(run => run.id === listed.job) ? listed.job : '@choose';
            } else if (this.configuredResume) source = '@configured';
            else if (review?.source) source = review.source;
        }
        await this.loadSource(source, named ? this.requested : '');
    },
    get configuredResume() {
        return this.choice === '@environment' || /^(s3|r2|https):\/\//.test(this.requested || '');
    },
    async loadSource(source, preferred = '') {
        const request = Symbol();
        this.inventoryRequest = request;
        this.source = source;
        this.inventoryError = '';
        this.error = '';
        this.names = [];
        this.checkpoint = '';
        this.loadingNames = !!source && !source.startsWith('@');
        if (!this.loadingNames) return;
        try {
            const environment = this.button.dataset.environment;
            const query = new URLSearchParams({environment, job_id: source});
            const data = await storageRequest('/api/checkpoints/for-resume?' + query);
            if (request !== this.inventoryRequest) return;
            this.names = data.checkpoints.map(item => item.name);
            this.checkpoint = preferred ? (this.names.includes(preferred) ? preferred : '') : (this.names[0] || '');
            if (!this.checkpoint) this.inventoryError = 'The requested checkpoint is unavailable. Choose another checkpoint, an earlier run, or start fresh.';
        } catch (err) {
            if (request === this.inventoryRequest) this.inventoryError = err.message;
        } finally {
            if (request === this.inventoryRequest) this.loadingNames = false;
        }
    },
    get validRetention() {
        return Number.isInteger(this.keepAmount) && this.retentionHours >= 1 && this.retentionHours <= 366 * 24;
    },
    get canSubmit() {
        if (this.copyDatasets && (!this.disk?.copy || !this.validRetention)) return false;
        return !this.busy && !this.loadingNames && this.settings && this.source !== '@choose' &&
            !(this.draft && this.setupKind === 'r2' && !this.draft.bucket) &&
            (!this.source || this.source === '@configured' || this.checkpoint);
    },
    get targets() {
        return this.settings.destinations.filter(d => this.provider === 'worker' || d.kind !== 'directory');
    },
    select(value) {
        this.hubToken = '';
        this.choice = value;
        this.reason = '';
        if (this.source === '@configured' && !this.configuredResume) this.loadSource('@choose');
        this.draft = null;
        this.notice = this.error = '';
        if (['@hub', '@s3', '@r2'].includes(value)) {
            this.start(value.slice(1));
        }
    },
    async submit() {
        if (!this.canSubmit) return;
        const button = this.button;
        if (!button.isConnected || button.dataset.environment !== (this.$store.trainer.activeEnvironment || 'default')) {
            this.error = 'The active environment changed. Cancel and choose your worker again.';
            return;
        }
        const value = this.draft ? this.draft.name.trim() : this.choice;
        if (!value) {
            this.error = 'Enter a target name.';
            return;
        }
        if (this.draft || this.hubToken) {
            const updateToken = () => saveStorage({...this.settings, destinations: this.settings.destinations.map(
                target => target.name === value ? {...target, hub_token: this.hubToken} : target)});
            let saved = false;
            await this.request(() => this.draft ? this.persistDraft() : updateToken(), settings => {
                this.settings = settings;
                this.draft = null;
                this.hubToken = '';
                this.choice = value;
                saved = true;
            });
            if (!saved) return;
        }
        const mode = this.source === '@configured' ? 'configured' : this.source ? 'source' : 'fresh';
        button.dataset.workerLaunch = encodeURIComponent(JSON.stringify({
            output: value, remember: this.scope, revision: this.settings.revision, mode,
            ...(this.copyDatasets ? {dataset_copy: {fingerprint: this.disk.copy.fingerprint, hours: this.retentionHours}} : {}),
            source_id: mode === 'source' ? this.source : null, checkpoint: mode === 'source' ? this.checkpoint : null,
        }));
        this.busy = true;
        htmx.trigger(button, 'launch-selected');
    },
    finish({button, error}) {
        if (this.button !== button) return;
        this.busy = false;
        if (error) this.error = error;
        else this.$refs.outputDialog.close();
    },
});

window.vastPublishing = () => ({
    request: storageEditor.request,
    settings: null, choice: '', options: [], busy: false, error: '', notice: '',
    init() {
        return this.request(() => storageRequest('/api/storage'), ({settings}) => {
            this.options = outputChoices(settings, 'vast', {name: 'Cloud providers', value: settings.cloud});
            this.settings = settings;
            this.choice = settings.vast;
        });
    },
    save() {
        return this.request(() => saveStorage({...this.settings, vast: this.choice}), settings => {
            this.settings = settings;
            this.notice = 'Vast.ai destination saved.';
        });
    },
});
