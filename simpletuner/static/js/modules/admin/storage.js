window.storagePage = () => ({
    settings: null, workers: [], error: '', notice: '', busy: false, draft: null, buckets: [],
    async request(url, options, done) {
        this.error = this.notice = '';
        this.busy = true;
        try {
            const response = await fetch(url, options);
            const data = await response.json();
            if (!response.ok) {
                throw new Error(Array.isArray(data.detail) ? data.detail[0].msg : data.detail);
            }
            done(data);
        } catch (err) {
            this.error = err.message;
        } finally {
            this.busy = false;
        }
    },
    init() {
        return this.request('/api/storage', {}, data => {
            this.settings = data.settings;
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
    async cache(action = 'list', row, confirmation) {
        const query = this.cacheWorker ? '?worker_id=' + encodeURIComponent(this.cacheWorker) : '';
        const request = {method:'POST', headers:{'Content-Type': 'application/json'},
            body:JSON.stringify({action, model:row?.model, revision:row?.revision, confirmation})};
        let reply;
        await this.request('/api/storage/model-cache' + query, request, data => { reply = data; });
        if (!reply) return;
        if (action === 'list') this.inventory = reply;
        if (action === 'preview') {
            const host = this.cacheWorkers.find(w => w.id === this.cacheWorker)?.name || 'this server';
            const message = 'Remove ' + row.model + ' at ' + row.revision + ' from ' + host + '?\n' +
                'Estimated space freed · ' + this.size(reply.bytes) + '. The next run may need to download it again.';
            if (confirm(message)) await this.cache('delete', row, reply.confirmation);
        }
        if (action === 'delete') {
            this.inventory = null;
            await this.cache();
        }
    },
    get rows() {
        const settings = this.settings;
        if (!settings) return [];
        const label = value => value === '@return' ? 'Return to orchestrator' :
            (!value || value === '@environment' ? 'Training configuration' : value);
        const cloud = settings.cloud;
        return [
            {key: 'local', name: 'Local training'},
            {key: 'worker', name: 'Self-managed GPU workers'},
            {key: 'cloud', name: 'Cloud providers'},
            {key: 'replicate', name: 'Replicate', inherit: label(cloud)},
            {key: 'vast', name: 'Vast.ai', inherit: label(cloud)},
            ...this.workers.map(w => ({
                key: w.id, name: w.name, worker: true,
                inherit: label(w.provider === 'worker' ? settings.worker :
                    (w.provider === 'vast' && settings.vast) || cloud),
            })),
        ];
    },
    choices(row) {
        const options = [{value: '', title: row.inherit ? 'Inherit · ' + row.inherit : 'Training configuration'}];
        if (row.inherit) options.push({value: '@environment', title: 'Training configuration'});
        if (row.key !== 'local') options.push({value: '@return', title: 'Return to orchestrator'});
        for (const d of this.settings.destinations) {
            if (d.kind === 'directory' && ['cloud', 'replicate'].includes(row.key)) continue;
            options.push({value: d.name, title: d.name});
        }
        return options;
    },
    edit(row, value) {
        this.notice = '';
        if (!row.worker) this.settings[row.key] = value;
        else if (value) this.settings.workers[row.key] = value;
        else delete this.settings.workers[row.key];
    },
    start(kind) {
        this.buckets = [];
        this.draft = {kind, name: '', path: '', repo: '', endpoint: '', region: '', bucket: '',
            access_key: null, secret_key: null, checkpoints: false, validations: false};
        this.notice = '';
    },
    discover() {
        this.request('/api/system/remote-access/r2-buckets?jurisdiction=default', {
            method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}',
        }, data => {
            this.buckets = data.buckets;
            Object.assign(this.draft, {endpoint: data.endpoint, region: 'auto', bucket: ''});
            if (!data.buckets.length) this.notice = 'No R2 buckets found.';
        });
    },
    save(remove = null) {
        const destinations = this.settings.destinations.filter(d => d.name !== remove);
        if (this.draft) destinations.push(this.draft);
        return this.request('/api/storage', {
            method: 'PUT', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({...this.settings, destinations}),
        }, settings => {
            this.settings = settings;
            this.draft = null;
            this.notice = 'Storage saved.';
        });
    },
});

window.workerStoragePicker = provider => ({
    choices: [],
    message: '',
    async init() {
        try {
            const response = await fetch('/api/storage');
            if (!response.ok) throw new Error('Unable to load storage defaults.');
            const {settings} = await response.json();
            const value = provider === 'vast' ? settings.vast || settings.cloud : settings.worker;
            const inherited = value === '@return' ? 'Return to orchestrator' :
                (!value || value === '@environment' ? 'Training configuration' : value);
            this.choices = [
                {value: '', title: 'Inherit · ' + inherited},
                {value: '@environment', title: 'Training configuration'},
                {value: '@return', title: 'Return to orchestrator'},
                ...settings.destinations.map(d => ({value: d.name, title: d.name})),
            ];
        } catch (error) {
            this.message = error.message;
        }
    },
});
