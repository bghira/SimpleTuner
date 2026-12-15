window.workerGroupSelection = function (allowOnDemand = false) {
    return {
        workers: [],
        localOutputDefault: '',
        selected: [],
        allowMixedGpuModels: false,
        loading: false,
        error: '',
        lookup(id) {
            return this.workers.find(worker => worker.id === id);
        },
        isAvailable(worker) {
            return worker?.status === 'idle' || worker?.status === 'busy' || (allowOnDemand && ['on_demand', 'starting'].includes(worker?.status));
        },
        workerStatus(worker) {
            return {
                busy: allowOnDemand ? 'Busy · queue here' : 'Busy · can queue',
                idle: 'Available',
                on_demand: 'On demand',
                starting: allowOnDemand ? 'Starting · queue here' : 'Starting',
                offline: 'Offline',
                connecting: 'Connecting',
                stopping: 'Stopping',
                draining: 'Draining',
            }[worker.status] || worker.status;
        },
        workerSummary(worker) {
            const gpu = worker.multinode_gpus ? worker.multinode_gpus + ' × ' + worker.gpu : worker.gpu;
            const provider = worker.provider === 'vast' ? 'Vast.ai' : worker.provider;
            return [gpu, provider].filter(Boolean).join(' · ');
        },
        modelsMatch(first, second) {
            return this.allowMixedGpuModels || first.gpu === second.gpu;
        },
        groupHosts() {
            return this.workers.filter(worker => this.isAvailable(worker) && worker.multinode_gpus && !worker.lifetime_limited);
        },
        hasCompatiblePair() {
            const hosts = this.groupHosts();
            return hosts.length > 1 && (this.allowMixedGpuModels || new Set(hosts.map(w => w.gpu)).size < hosts.length);
        },
        setMixedGpuModels(enabled) {
            this.allowMixedGpuModels = enabled;
            const leader = this.lookup(this.selected[0]);
            const ids = enabled || !leader ? this.selected : this.selected.filter(id => {
                const worker = this.lookup(id);
                return !worker || this.modelsMatch(leader, worker);
            });
            this.setSelection(ids);
        },
        selectionIssue(worker) {
            if (!this.isAvailable(worker)) {
                if (worker.status === 'on_demand') return 'Launch individually from Run, or connect first to join a group.';
                if (worker.status === 'starting' || worker.status === 'connecting') return 'Refresh when the worker connects.';
                if (worker.status === 'offline') return 'Reconnect this worker to select it.';
                return 'This worker is not accepting jobs.';
            }
            if (!this.selected.length || (this.selected.length === 1 && this.selected[0] === worker.id)) return '';
            const leader = this.lookup(this.selected[0]);
            if (!leader || !this.isAvailable(leader)) return 'Reconnect or remove rank 0 first.';
            if (leader.lifetime_limited || worker.lifetime_limited) return 'Workers with a lifetime limit can only run alone.';
            if (!leader.multinode_gpus || !worker.multinode_gpus) return 'Groups require connected CUDA workers with a distributed address.';
            if (!this.modelsMatch(leader, worker)) return 'GPU differs from rank 0. Enable mixed GPU models to combine them.';
            return '';
        },
        compatible(worker) {
            return !this.selectionIssue(worker);
        },
        toggle(id, checked) {
            this.setSelection(checked ? [...this.selected, id] : this.selected.filter(item => item !== id));
        },
        setSelection(ids) {
            this.selected = ids;
        },
        groupSummary() {
            if (this.selected.length < 2) return '';
            const count = Math.min(...this.selected.map(id => this.lookup(id)?.multinode_gpus || 0));
            if (!count) return 'Review the unavailable workers.';
            const perWorker = count === 1 ? '1 GPU' : count + ' GPUs';
            return this.selected.length + ' workers · ' + perWorker + ' per worker · ' + (count * this.selected.length) + ' GPUs total';
        },
        async loadWorkers(environment, includeOffline = false) {
            this.loading = true;
            this.error = '';
            try {
                const query = new URLSearchParams({environment, include_offline: String(includeOffline)});
                const response = await ApiClient.fetch('/api/training/launch-workers?' + query);
                if (!response.ok) throw new Error('Could not load this environment’s workers. Refresh and retry.');
                const group = await response.json();
                if ((this.$store.trainer.activeEnvironment || 'default') !== environment) return;
                this.workers = group.workers;
                this.localOutputDefault = group.local_output_default || '';
                return group;
            } catch (error) {
                this.error = error.message;
                window.showToast?.(this.error, 'error');
            } finally {
                this.loading = false;
            }
        },
    };
};

window.hardwareWorkerGroup = function () {
    return {
        ...window.workerGroupSelection(),
        workerQuery: '',
        get filteredWorkers() {
            const query = this.workerQuery.trim().toLowerCase();
            if (!query) return this.workers;
            const terms = query.split(/\s+/);
            return this.workers.filter(worker => {
                const text = [
                    worker.name, worker.id, worker.address, worker.status, this.workerStatus(worker),
                    this.workerSummary(worker), worker.output_default,
                ].join(' ').toLowerCase();
                return terms.every(term => text.includes(term));
            });
        },
        get workerListSummary() {
            if (this.loading) return 'Loading workers…';
            const total = this.workers.length;
            if (!total) return this.error ? '' : 'No workers found. Register one in GPU Workers.';
            const count = this.filteredWorkers.length;
            if (!count) return 'No matching workers.';
            const label = total === 1 ? '1 worker' : total + ' workers';
            return this.workerQuery.trim() ? count + ' of ' + label : label;
        },
        datasetCheck: null,
        datasetCheckError: '',
        checkingDatasets: false,
        datasetCheckVersion: 0,
        invalidateDatasetCheck() {
            this.datasetCheckVersion++;
            this.datasetCheck = null;
            this.datasetCheckError = '';
        },
        async testDatasets() {
            if (this.checkingDatasets || !this.selected.length) return;
            this.invalidateDatasetCheck();
            const version = this.datasetCheckVersion;
            const environment = this.$store.trainer.activeEnvironment || 'default';
            this.checkingDatasets = true;
            try {
                const response = await ApiClient.fetch('/api/datasets/worker-preflight', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({environment, worker_ids: this.selected}),
                });
                const result = await response.json();
                if (!response.ok) {
                    throw new Error(typeof result.detail === 'string' ? result.detail : 'Could not check worker datasets.');
                }
                if (!this.disposed && version === this.datasetCheckVersion) this.datasetCheck = result;
            } catch (error) {
                if (!this.disposed && version === this.datasetCheckVersion) this.datasetCheckError = error.message;
            } finally {
                this.checkingDatasets = false;
            }
        },
        check: null,
        checking: false,
        checkTimer: null,
        disposed: false,
        destroy() {
            this.disposed = true;
            clearTimeout(this.checkTimer);
        },
        get canCheck() {
            return this.selected.length >= 2 && this.selected.every(id => {
                const w = this.lookup(id);
                return w?.status === 'idle' && w.group_check && this.compatible(w);
            });
        },
        rendezvousEndpoint() {
            const address = this.lookup(this.selected[0])?.address;
            if (!address) return 'Unavailable';
            const host = address.includes(':') && !address.startsWith('[') ? `[${address}]` : address;
            return `${host}:${this.setting('main_process_port') || 29500}`;
        },
        async testGroup() {
            if (!this.canCheck || this.checking) return;
            this.checking = true;
            this.check = null;
            this.error = '';
            try {
                const response = await ApiClient.fetch('/api/training/worker-group-checks', {
                    method: 'POST', headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({worker_ids: this.selected, allow_mixed_gpu_models: this.allowMixedGpuModels, port: Number(this.setting('main_process_port') || 29500)}),
                });
                const data = await response.json();
                if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Invalid group check settings.');
                await this.readCheck(data.job_id);
            } catch (error) {
                this.error = error.message;
                this.checking = false;
            }
        },
        async readCheck(id) {
            if (this.disposed) return;
            try {
                const response = await ApiClient.fetch('/api/training/worker-group-checks/' + encodeURIComponent(id));
                if (!response.ok) throw new Error('Could not read the NCCL result.');
                this.check = await response.json();
                this.checking = !this.check.terminal;
                if (this.checking && !this.disposed) this.checkTimer = setTimeout(() => this.readCheck(id), 1000);
            } catch (error) {
                this.error = error.message;
                this.checking = false;
            }
        },
        async refresh() {
            this.invalidateDatasetCheck();
            const environment = this.$store.trainer.activeEnvironment || 'default';
            const group = await this.loadWorkers(environment, true);
            if (!group) return;
            const draft = this.$store.trainer.workerGroupDraft;
            const currentDraft = draft?.environment === environment ? draft : null;
            this.selected = [...(currentDraft?.ids ?? group.default_worker_ids)];
            this.allowMixedGpuModels = currentDraft?.allowMixedGpuModels ?? group.allow_mixed_gpu_models ?? false;
        },
        setSelection(ids) {
            this.invalidateDatasetCheck();
            this.selected = ids;
            const trainer = this.$store.trainer;
            trainer.workerGroupDraft = {environment: trainer.activeEnvironment || 'default', ids: [...ids], allowMixedGpuModels: this.allowMixedGpuModels};
            trainer.markFormDirty();
        },
        move(index, direction) {
            const ids = [...this.selected];
            const other = index + direction;
            [ids[index], ids[other]] = [ids[other], ids[index]];
            this.setSelection(ids);
        },
        setting(key) {
            const trainer = this.$store.trainer;
            const canonical = trainer.canonicalizeKey(key);
            return trainer.formValueStore?.[canonical]?.value ?? trainer.configValues?.[canonical] ?? trainer.activeEnvironmentConfig?.[canonical];
        },
    };
};
