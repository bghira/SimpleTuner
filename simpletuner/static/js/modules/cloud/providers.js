/**
 * Cloud Dashboard - Provider Management Module
 *
 * Handles provider loading, configuration, API key validation, and token management.
 */

async function fetchReplicateValidation() {
    const response = await fetch('/api/cloud/providers/replicate/validate', { cache: 'no-store' });
    return response.ok ? response.json() : { valid: false, error: 'API key validation failed' };
}

function cloudProviderTabKey(user) {
    return 'cloud_provider_tab.' + (user?.id ?? 'local');
}

window.cloudProviderMethods = {
    async testProviderConnection() {
        const { id, name } = this.selectedProviderTab;
        if (this.testingProviderConnections[id]) return;
        this.testingProviderConnections[id] = true;
        try {
            let valid;
            if (id === 'vast') {
                const response = await fetch('/api/cloud/providers/vast/test-access', { method: 'POST' });
                valid = response.ok && (await response.json()).success === true;
            } else {
                valid = (await fetchReplicateValidation()).valid === true;
            }
            window.showToast(
                valid ? `${name} API connection test passed.` : `${name} API connection test failed. Check the API key in Configuration.`,
                valid ? 'success' : 'error'
            );
        } catch {
            window.showToast(`Could not complete the ${name} API connection test.`, 'error');
        } finally {
            delete this.testingProviderConnections[id];
        }
    },

    selectProviderTab(id, remember = true) {
        const provider = this.providers.find(p => p.id === id);
        if (!provider || provider.coming_soon) return;
        const previous = this.workerMarketplace || this.activeProvider;
        if (provider.supports_job_submission === false) {
            this.workerMarketplace = id;
        } else {
            this.workerMarketplace = null;
            this.activeProvider = id;
        }
        if (previous !== id) this.loadMetrics();
        if (remember || !this.providersLoading) this.loadCostLimitStatus();
        if (remember) {
            try {
                localStorage.setItem(cloudProviderTabKey(this.currentUser), id);
            } catch (error) {
                console.warn('Could not save the Cloud provider tab', error);
            }
        }
    },

    async loadProviders() {
        this.providersLoading = true;
        try {
            const response = await fetch('/api/cloud/providers');
            if (response.ok) {
                const data = await response.json();
                const firstLoad = !this.providers.length;
                this.providers = data.providers || [];
                if (firstLoad) {
                    let saved;
                    try {
                        saved = localStorage.getItem(cloudProviderTabKey(this.currentUser));
                    } catch (error) {
                        console.warn('Could not read the Cloud provider tab', error);
                    }
                    if (saved) this.selectProviderTab(saved, false);
                }
            }
        } catch (error) {
            console.error('Failed to load providers:', error);
        } finally {
            await this.loadProviderConfig();
            this.providersLoading = false;
            await this.validateApiKey();
        }
    },

    async loadProviderConfig() {
        if (!this.activeProvider) return;
        try {
            const response = await fetch(`/api/cloud/providers/${this.activeProvider}/config`);
            if (response.ok) {
                const data = await response.json();
                this.providerConfig = data.config || data || {};
                this.savedWebhookUrl = this.providerConfig.webhook_url || '';
                this.webhookUrl = this.savedWebhookUrl;
                this.loadCostLimitStatus();
            }
        } catch (error) {
            console.error('Failed to load provider config:', error);
        }
    },

    async loadCostLimitStatus() {
        const provider = this.workerMarketplace || this.activeProvider;
        const request = (this.costLimit.request || 0) + 1;
        this.costLimit.request = request;
        this.costLimit.loading = true;
        if (this.costLimit.provider !== provider) this.costLimit.status = null;
        this.costLimit.provider = provider;
        try {
            const response = await fetch(`/api/cloud/cost-limit/status?provider=${encodeURIComponent(provider)}`);
            if (!response.ok) throw new Error('Could not read spending limit');
            const status = await response.json();
            if (request === this.costLimit.request) this.costLimit.status = status;
        } catch (error) {
            if (request === this.costLimit.request) this.costLimit.status = null;
            console.error('Failed to load cost limit status:', error);
        } finally {
            if (request === this.costLimit.request) this.costLimit.loading = false;
        }
    },

    async updateCostLimitSetting(field, value) {
        const provider = this.workerMarketplace || this.activeProvider;
        const setting = {
            enabled: 'cost_limit_enabled',
            limit_amount: 'cost_limit_amount',
            period: 'cost_limit_period',
            action: 'cost_limit_action',
            stop_running: 'cost_limit_stop_running',
        }[field];
        if (!setting || this.costLimit.saving) return;
        const updates = { [setting]: value };
        if (field === 'enabled' && value && !this.costLimit.status?.limit_amount) {
            updates.cost_limit_amount = 50;
        }
        this.costLimit.saving = true;
        try {
            const response = await fetch(`/api/cloud/providers/${provider}/config`, {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(updates),
            });
            const data = await response.json();
            if (!response.ok) throw new Error(data.detail || 'Failed to update cost limit');
            if (provider === this.activeProvider) this.providerConfig = data.config;
            window.showToast?.('Cost limit settings updated', 'success');
        } catch (error) {
            window.showToast?.(error.message, 'error');
        } finally {
            if (provider === (this.workerMarketplace || this.activeProvider)) await this.loadCostLimitStatus();
            this.costLimit.saving = false;
        }
    },

    async loadVersions() {
        this.versionsLoading = true;
        this.versionsError = null;
        try {
            const response = await fetch('/api/cloud/providers/replicate/versions');
            if (response.ok) {
                const data = await response.json();
                this.versions = data.versions || [];
            } else {
                this.versionsError = 'Failed to load versions';
            }
        } catch (error) {
            this.versionsError = 'Network error loading versions';
            console.error('Failed to load versions:', error);
        } finally {
            this.versionsLoading = false;
        }
    },

    async saveVersionOverride(version) {
        try {
            const response = await fetch('/api/cloud/providers/replicate/config', {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    version_override: version || null,
                }),
            });

            if (response.ok) {
                await this.loadProviderConfig();
                if (window.showToast) {
                    window.showToast(version ? 'Version override saved' : 'Using latest version', 'success');
                }
            } else {
                if (window.showToast) {
                    window.showToast('Failed to save version', 'error');
                }
            }
        } catch (error) {
            console.error('Failed to save version:', error);
            if (window.showToast) {
                window.showToast('Failed to save version', 'error');
            }
        }
    },

    async validateApiKey() {
        const requestId = ++this.apiKeyState.requestId;
        this.apiKeyState.loading = true;
        this.apiKeyState.error = null;
        this.apiKeyState.userInfo = null;

        try {
            const data = await fetchReplicateValidation();
            if (requestId !== this.apiKeyState.requestId) return;
            this.apiKeyState.valid = data?.valid === true;
            this.apiKeyState.userInfo = data?.user_info || null;
            this.apiKeyState.error = data?.error || null;
        } catch (error) {
            if (requestId === this.apiKeyState.requestId) {
                this.apiKeyState.valid = false;
                this.apiKeyState.error = 'Network error';
            }
            console.error('Failed to validate API key:', error);
        } finally {
            if (requestId === this.apiKeyState.requestId) this.apiKeyState.loading = false;
        }
    },

    async saveReplicateToken() {
        if (!this.tokenInput.trim()) {
            this.tokenError = 'API token is required';
            return;
        }

        this.tokenSaving = true;
        this.tokenError = null;
        this.tokenSuccess = false;

        try {
            const response = await fetch('/api/cloud/providers/replicate/token', {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ api_token: this.tokenInput.trim() }),
            });

            if (response.ok) {
                this.tokenSuccess = true;
                this.tokenInput = '';
                await this.loadProviders();
                await this.validateApiKey();
                if (window.showToast) {
                    window.showToast('Replicate API token saved successfully', 'success');
                }
            } else {
                const data = await response.json();
                this.tokenError = data.detail || 'Failed to save token';
            }
        } catch (error) {
            this.tokenError = 'Network error saving token';
            console.error('Failed to save token:', error);
        } finally {
            this.tokenSaving = false;
        }
    },

    async deleteReplicateToken() {
        if (!confirm('Are you sure you want to remove the Replicate API token? This will disconnect your account.')) {
            return;
        }

        try {
            const response = await fetch('/api/cloud/providers/replicate/token', {
                method: 'DELETE',
            });

            if (response.ok) {
                this.apiKeyState.valid = false;
                this.apiKeyState.userInfo = null;
                await this.loadProviders();
                if (window.showToast) {
                    window.showToast('API token removed', 'success');
                }
            } else {
                if (window.showToast) {
                    window.showToast('Failed to remove token', 'error');
                }
            }
        } catch (error) {
            console.error('Failed to delete token:', error);
            if (window.showToast) {
                window.showToast('Failed to remove token', 'error');
            }
        }
    },

    async loadPublishingStatus() {
        this.publishingStatus.loading = true;
        try {
            const response = await fetch('/api/cloud/publishing-status');
            if (response.ok) {
                const data = await response.json();
                Object.assign(this.publishingStatus, data);
            }
        } catch (error) {
            console.error('Failed to load publishing status:', error);
        } finally {
            this.publishingStatus.loading = false;
        }
    },

    async loadAvailableConfigs() {
        try {
            const response = await fetch('/api/configs');
            if (response.ok) {
                const data = await response.json();
                this.availableConfigs = data.configs || [];
            }
        } catch (error) {
            console.error('Failed to load available configs:', error);
        }
    },

    async loadPendingApprovals() {
        if (this.pendingApprovals.loading) return;
        this.pendingApprovals.loading = true;
        try {
            const response = await fetch('/api/queue?status=blocked&limit=100');
            if (response.ok) {
                const data = await response.json();
                this.pendingApprovals.count = (data.entries || []).filter(job => job.status === 'blocked' && job.requires_approval).length;
                this.pendingApprovals.lastLoaded = new Date();
            }
        } catch (error) {
            console.warn('Failed to load pending approvals:', error);
        } finally {
            this.pendingApprovals.loading = false;
        }
    },
};

window.cloudVastMarketplace = function() {
    const regionNames = new Intl.DisplayNames(undefined, {type: 'region'});
    const collator = new Intl.Collator(undefined, {numeric: true, sensitivity: 'base'});
    const transferPrice = new Intl.NumberFormat('en-US', {
        style: 'currency', currency: 'USD', maximumFractionDigits: 6,
    });

    function newWorkerRequestId() {
        return Array.from(crypto.getRandomValues(new Uint8Array(16)), byte => byte.toString(16).padStart(2, '0')).join('');
    }

    const searchDefaults = {
        numGpus: 1,
        minVram: 24,
        minHours: 6,
        diskGB: 60,
        minDownloadMbps: null,
        minUploadMbps: null,
        downloadTiB: 0,
        uploadTiB: 0,
        hostPool: '',
    };
    let restoredSearchKey;
    let diskRequest = 0;
    let offerSizing;

    return {
        vastPanel: null,
        settings: null,
        preferences: {pool_names: [], pools: {}, bans: {}, hero_dismissed: false},
        settingsError: '',
        hostBusy: false,
        hostError: '',
        ...searchDefaults,
        disk: null,
        estimatingDisk: false,
        copyDatasets: false,
        get diskEnvironment() {
            return this.$store.trainer.activeEnvironment || 'default';
        },
        get offersEnvironment() {
            return this.workerMarketplace === 'vast' && this.vastPanel === 'offers' ? this.diskEnvironment : null;
        },
        refreshOfferDisk(form) {
            if (this.offersEnvironment) {
                form.reset();
                offerSizing = this.estimateDisk();
            } else {
                ++diskRequest;
                offerSizing = null;
                this.estimatingDisk = false;
                this.disk = null;
            }
        },
        async estimateDisk(form) {
            const request = ++diskRequest;
            const initialGB = this.diskGB;
            this.estimatingDisk = true;
            this.copyDatasets = false;
            this.disk = null;
            const inputs = {provider: 'vast', environment: this.diskEnvironment};
            let result;
            try {
                result = await window.requestDiskEstimate(inputs, form);
            } catch (error) {
                result = {error: error.message};
            }
            if (request !== diskRequest) return;
            this.estimatingDisk = false;
            if (inputs.environment !== this.diskEnvironment) return;
            this.disk = result;
            if (!form && result.disk_gb > 0 && this.diskGB === initialGB) {
                this.diskGB = result.partial || result.cache_partial ? Math.max(initialGB, result.disk_gb) : result.disk_gb;
            }
        },
        poolName: '',
        instances: [],
        instancesBusy: false,
        instancesError: '',
        banId: '',
        manualBan: false,
        banNote: '',
        countryToExclude: '',
        searchFilters: null,
        selectedOfferId: null,
        checkedOfferIds: [],
        bulkPoolName: '',
        poolResults: [],
        workerOffer: null,
        workerPoolName: null,
        workerOutput: '',
        workerResult: null,
        workerError: '',
        workerBusy: false,
        storageOnly: false,
        volumeData: false,
        deleteStopped: true,
        workerRequestId: null,
        offers: [],
        offerQuery: '',
        offerCountry: '',
        offerSort: 'estimatedUsdPerHour',
        offerAscending: true,
        offerPage: 1,
        offersPerPage: 10,
        loading: false,
        searched: false,
        error: '',
        volumeId: null,
        volumes: [],
        volumeKey: '',
        volumeBusy: false,
        volumeNeedsKey: false,
        volumeError: '',
        volumeMessage: '',
        volumeOffers: [],
        volumeSize: 60,
        volumeName: '',
        volumeLoaded: false,
        volumeQuoteSize: null,
        volumeConfirmation: null,
        showNewVolume: false,

        get searchStorageKey() {
            return 'cloud_vast_search.' + (this.currentUser?.id ?? 'local');
        },

        dialLevel(value, stops) {
            const index = stops.findIndex(stop => stop >= value);
            if (index === -1) return 1;
            const start = index ? stops[index - 1] : 0;
            return (index + (Math.max(0, value) - start) / (stops[index] - start)) / stops.length;
        },

        dialValue(event, stops, discrete) {
            const rect = event.currentTarget.getBoundingClientRect();
            const x = event.clientX - rect.left - rect.width / 2;
            const y = event.clientY - rect.top - rect.height / 2;
            const angle = Math.atan2(x, -y) * 180 / Math.PI;
            const position = Math.min(1, Math.max(0, (angle + 135) / 270)) * stops.length;
            if (discrete) return stops[Math.max(1, Math.round(position)) - 1];
            const index = Math.min(stops.length - 1, Math.floor(position));
            const start = index ? stops[index - 1] : 0;
            return Math.max(1, Math.round(start + (stops[index] - start) * (position - index)));
        },

        restoreSearch() {
            const key = this.searchStorageKey;
            if (restoredSearchKey === key) return;
            let saved;
            try {
                saved = JSON.parse(localStorage.getItem(key));
            } catch (error) {
                console.warn('Could not read the last Vast.ai search', error);
            }
            for (const [field, initial] of Object.entries(searchDefaults)) {
                this[field] = saved && Object.hasOwn(saved, field) ? saved[field] : initial;
            }
            restoredSearchKey = key;
        },

        rememberSearch() {
            const values = Object.fromEntries(Object.keys(searchDefaults).map(field => [field, this[field]]));
            try {
                localStorage.setItem(this.searchStorageKey, JSON.stringify(values));
            } catch (error) {
                console.warn('Could not save the Vast.ai search', error);
            }
        },

        async loadVastSettings() {
            this.restoreSearch();
            this.settingsError = '';
            try {
                this.settings = await this.vastRequest('/api/cloud/providers/vast/settings');
                this.preferences = this.settings.preferences;
                if (this.hostPool && !Object.hasOwn(this.preferences.pools, this.hostPool)) this.hostPool = '';
                if (this.preferences.hero_dismissed && !this.vastPanel) this.openVastPanel('offers');
            } catch (error) {
                this.settingsError = error.message;
            }
        },

        async testVastAccess() {
            await this.runVolumeAction(async () => {
                await this.vastRequest('/api/cloud/providers/vast/test-access', {method: 'POST'});
                this.volumeMessage = 'Vast.ai accepted the active API key.';
            });
        },

        writeVast(path, method, data) {
            return this.vastRequest('/api/cloud/providers/vast/' + path, {
                method, headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data),
            });
        },

        async updateHosts(path, method, data) {
            if (this.hostBusy) return;
            this.hostBusy = true;
            this.hostError = '';
            try {
                this.preferences = await this.writeVast(path, method, data);
                if (path.startsWith('excluded-countries/')) {
                    this.countryToExclude = '';
                    this.clearOfferFilters();
                    this.selectedOfferId = null;
                } else {
                    this.poolName = '';
                    this.manualBan = false;
                    this.banId = '';
                    this.banNote = '';
                }
                if (this.hostPool && !Object.hasOwn(this.preferences.pools, this.hostPool)) this.hostPool = '';
                if (this.searchFilters?.pool && !Object.hasOwn(this.preferences.pools, this.searchFilters.pool)) {
                    this.resetOffers();
                } else {
                    this.offers = this.offers.filter(offer => this.offerAllowed(offer));
                    this.checkedOfferIds = this.checkedOfferIds.filter(id => this.offers.some(offer => offer.id === id));
                }
                this.offerPage = Math.min(this.offerPage, this.offerPages || 1);
                if (this.preferences.hero_dismissed && !this.vastPanel) this.openVastPanel('offers');
            } catch (error) {
                this.hostError = error.message;
            } finally {
                this.hostBusy = false;
            }
        },

        get knownHosts() {
            const hosts = new Map();
            const add = (id, source) => {
                if (!id || this.preferences.bans[id]) return;
                if (!hosts.has(id)) hosts.set(id, new Set());
                hosts.get(id).add(source);
            };
            for (const [pool, ids] of Object.entries(this.preferences.pools)) {
                for (const id of ids) add(id, pool);
            }
            for (const instance of this.instances) add(instance.host_id, 'Instance #' + instance.id);
            for (const offer of this.offers) add(offer.host_id, offer.gpu_name);
            return Array.from(hosts, ([id, sources]) => ({id, label: 'Host #' + id + ' · ' + [...sources].join(', ')}));
        },

        get availableCountries() {
            return (this.settings?.country_codes || [])
                .filter(code => !this.preferences.excluded_countries?.includes(code))
                .map(code => ({code, name: regionNames.of(code)}))
                .sort((a, b) => collator.compare(a.name, b.name));
        },

        get hostCountries() {
            const hosts = new Map();
            for (const {host_id, geolocation} of [...this.instances, ...this.offers]) {
                const code = this.countryCode(geolocation);
                if (host_id && !this.preferences.bans[host_id] && code) hosts.set(host_id, code);
            }
            const counts = new Map();
            for (const code of hosts.values()) counts.set(code, (counts.get(code) || 0) + 1);
            return Array.from(counts, ([code, count]) => ({code, count, name: regionNames.of(code)}))
                .sort((a, b) => b.count - a.count || collator.compare(a.name, b.name));
        },

        prepareBan(id) {
            this.banId = id;
            this.manualBan = false;
            this.banNote = '';
            this.openVastPanel('hosts');
            this.$nextTick(() => this.$refs.banNote.focus());
        },

        offerAllowed(offer) {
            const pool = this.searchFilters?.pool;
            return !this.preferences.bans[offer.host_id] &&
                !this.preferences.excluded_countries?.includes(this.countryCode(offer.geolocation)) &&
                (!pool || this.preferences.pools[pool]?.includes(offer.host_id));
        },

        selectOffer(id) {
            this.selectedOfferId = this.selectedOfferId === id ? null : id;
            this.poolName = '';
            this.hostError = '';
        },

        get pageSelection() {
            const ids = this.visibleOffers.map(offer => offer.id);
            const count = ids.filter(id => this.checkedOfferIds.includes(id)).length;
            return {
                ids,
                all: count > 0 && count === ids.length,
                partial: count > 0 && count < ids.length,
                hidden: this.checkedOfferIds.length - count,
            };
        },

        checkOfferPage(checked) {
            const {ids} = this.pageSelection;
            this.checkedOfferIds = checked
                ? [...new Set([...this.checkedOfferIds, ...ids])]
                : this.checkedOfferIds.filter(id => !ids.includes(id));
        },

        async addSelectedToPool() {
            const pool = this.bulkPoolName.trim();
            if (this.hostBusy || this.workerBusy || !pool || !this.settings) return;
            const offers = this.offers.filter(offer => this.checkedOfferIds.includes(offer.id));
            if (!offers.length) return;

            const register = this.settings.can_register;
            this.$refs.poolResultsDialog.showModal();
            this.hostBusy = true;
            this.hostError = '';
            this.poolResults = [];
            for (const offer of offers) {
                try {
                    if (register) {
                        const {preferences, worker_id, token} = await this.requestVastWorker(offer, {
                            request_id: newWorkerRequestId(), deployment: 'manual', add_to_pool: pool,
                        });
                        this.preferences = preferences;
                        this.poolResults.push({offer, worker_id, token});
                    } else {
                        this.preferences = await this.writeVast('hosts/' + offer.host_id + '/pool', 'PUT', {pool});
                        this.poolResults.push({offer});
                    }
                } catch (error) {
                    this.poolResults.push({offer, error: error.message});
                }
            }
            this.checkedOfferIds = this.poolResults.filter(row => row.error).map(row => row.offer.id);
            this.hostBusy = false;
            if (this.poolResults.some(row => row.worker_id)) window.dispatchEvent(new CustomEvent('worker-registered'));
        },

        addOfferToPool(offer) {
            const pool = this.poolName.trim();
            if (this.hostBusy || this.workerBusy || !pool || !this.settings) return;
            if (!this.settings.can_register) {
                return this.updateHosts('hosts/' + offer.host_id + '/pool', 'PUT', {pool});
            }
            this.setupWorker(offer, pool);
            return this.registerVastWorker('manual');
        },

        setupWorker(offer, pool = null) {
            this.workerOffer = offer;
            this.workerPoolName = pool;
            this.workerOutput = '';
            this.workerRequestId = newWorkerRequestId();
            this.workerError = '';
            this.storageOnly = false;
            this.volumeData = false;
            this.deleteStopped = true;
            this.$refs.workerDialog.showModal();
        },

        requestVastWorker(offer, options) {
            return this.writeVast('workers', 'POST', {
                ...this.searchFilters, ...options,
                offer_id: offer.id, host_id: offer.host_id, machine_id: offer.machine_id,
                max_usd_per_hour: offer.usd_per_hour, max_storage_usd_per_gb_month: offer.storage_usd_per_gb_month,
            });
        },

        async registerVastWorker(deployment) {
            if (this.workerBusy) return;
            this.workerBusy = true;
            this.workerError = '';
            try {
                this.workerResult = await this.requestVastWorker(this.workerOffer, {
                    output_destination: this.workerOutput || undefined,
                    request_id: this.workerRequestId, deployment,
                    add_to_pool: this.workerPoolName || undefined,
                    delete_stopped: deployment === 'manual' ? undefined : this.deleteStopped,
                    volume_data: deployment !== 'manual' && this.searchFilters?.volume_id ? this.volumeData : undefined,
                });
                if (this.workerPoolName) {
                    this.preferences = this.workerResult.preferences;
                    this.poolName = '';
                }
                window.dispatchEvent(new CustomEvent('worker-registered'));
            } catch (error) {
                this.workerError = error.message;
            } finally {
                this.workerBusy = false;
            }
        },

        workerConnection({worker_id, deployment}) {
            let timer;
            const controller = new AbortController();
            return {
                ready: false,
                message: 'Checking worker connection…',

                async init() {
                    const {signal} = controller;
                    try {
                        const worker = await this.vastRequest(
                            '/api/admin/workers/' + encodeURIComponent(worker_id) + '/revision',
                            {signal, cache: 'no-store'},
                        );
                        this.ready = worker.connected && worker.status === 'idle';
                        if (this.ready) {
                            this.message = 'Worker connected and ready for jobs.';
                        } else if (worker.connected) {
                            this.message = 'Worker connected. Status: ' + worker.status + '.';
                        } else if (deployment === 'stopped') {
                            this.message = 'Worker offline. Select it in Run to start the GPU on demand.';
                        } else {
                            this.message = 'Waiting for the worker to connect…';
                        }
                    } catch (error) {
                        if (signal.aborted) return;
                        this.ready = false;
                        this.message = 'Unable to verify the worker connection. Retrying…';
                    }
                    if (!signal.aborted) timer = setTimeout(() => this.init(), 5000);
                },

                destroy() {
                    clearTimeout(timer);
                    controller.abort();
                },
            };
        },

        countryCode(geolocation) {
            const code = geolocation?.split(',').pop().trim().toUpperCase();
            return /^[A-Z]{2}$/.test(code) ? code : null;
        },

        countryFlag(geolocation) {
            const code = this.countryCode(geolocation);
            if (!code) return '—';
            return String.fromCodePoint(...Array.from(code, letter => 0x1F1E6 + letter.charCodeAt(0) - 65));
        },

        countryName(geolocation) {
            const code = this.countryCode(geolocation);
            return code ? regionNames.of(code) : geolocation?.split(',').pop().trim() || null;
        },

        get offerCountries() {
            const countries = this.offers.map(offer => this.countryName(offer.geolocation));
            return [...new Set(countries.filter(Boolean))].sort(collator.compare);
        },

        clearOfferFilters() {
            this.offerQuery = '';
            this.offerCountry = '';
            this.offerPage = 1;
        },

        sortOffers(column) {
            this.offerAscending = this.offerSort !== column || !this.offerAscending;
            this.offerSort = column;
            this.offerPage = 1;
        },

        estimatedHourlyPrice(offer) {
            let total = offer.usd_per_hour;
            for (const [traffic, rate] of [
                [this.downloadTiB, offer.download_usd_per_tib],
                [this.uploadTiB, offer.upload_usd_per_tib],
            ]) {
                if (traffic == null || traffic === '' || traffic === 0) continue;
                if (!Number.isFinite(traffic) || traffic < 0 || rate == null) return null;
                total += traffic * rate;
            }
            return Number.isFinite(total) ? total : null;
        },

        offerRow(offer) {
            const estimatedUsdPerHour = this.estimatedHourlyPrice(offer);
            const country = this.countryName(offer.geolocation);
            const capacity = Math.max(this.searchFilters.min_vram_gb, Math.round(offer.vram_mib / 1024));
            const cells = {
                gpu_name: `${capacity}GB ${offer.gpu_name}`,
                host: `Host #${offer.host_id}`,
                machine: `Machine #${offer.machine_id}`,
                base: '$' + offer.usd_per_hour.toFixed(3),
                storage: offer.storage_usd_per_gb_month == null ? '—' : transferPrice.format(offer.storage_usd_per_gb_month * 1.073741824),
                storageHour: offer.storage_usd_per_gb_month == null ? '—' : transferPrice.format(offer.storage_usd_per_gb_month * this.searchFilters.disk_gb / 720),
                country: country ?? '—',
                duration_seconds: `${Math.floor(offer.duration_seconds / 3600).toLocaleString()} h`,
                estimatedUsdPerHour: estimatedUsdPerHour == null ? 'Unavailable' : '$' + estimatedUsdPerHour.toFixed(3),
            };
            for (const direction of ['download', 'upload']) {
                const speed = direction + '_mbps';
                const rate = direction + '_usd_per_tib';
                cells[speed] = offer[speed]?.toLocaleString() ?? '—';
                cells[rate] = offer[rate] == null ? '—' : transferPrice.format(offer[rate]);
            }
            const baseShare = estimatedUsdPerHour ? 100 * offer.usd_per_hour / estimatedUsdPerHour : null;
            return {...offer, country, flag: this.countryFlag(offer.geolocation), estimatedUsdPerHour, baseShare, cells};
        },

        get filteredOffers() {
            const terms = this.offerQuery.toLowerCase().split(/\s+/).filter(Boolean);
            return this.offers.map(offer => this.offerRow(offer)).filter(row => {
                if (this.offerCountry && row.country !== this.offerCountry) return false;
                if (!terms.length) return true;
                const text = Object.values(row.cells).join(' ').toLowerCase();
                const ungrouped = text.replaceAll(',', '');
                return terms.every(term => text.includes(term) || ungrouped.includes(term));
            });
        },

        get lowestOfferCost() {
            let lowest = null;
            for (const offer of this.filteredOffers) {
                if (offer.estimatedUsdPerHour == null) continue;
                if (!lowest || offer.estimatedUsdPerHour < lowest.estimatedUsdPerHour) lowest = offer;
            }
            if (!lowest) return null;
            const total = lowest.estimatedUsdPerHour;
            return {
                gpu: lowest.gpu_name,
                hourly: lowest.cells.estimatedUsdPerHour + '/hr',
                base: lowest.cells.base,
                transfer: '$' + (total - lowest.usd_per_hour).toFixed(3),
                baseShare: lowest.baseShare,
            };
        },

        get offerPages() {
            return Math.ceil(this.filteredOffers.length / this.offersPerPage);
        },

        get visibleOffers() {
            const start = (this.offerPage - 1) * this.offersPerPage;
            const column = this.offerSort;
            const offers = this.filteredOffers;
            const highest = Math.max(0, ...offers.map(row => row.estimatedUsdPerHour));
            for (const row of offers) {
                row.priceShare = highest ? 100 * row.estimatedUsdPerHour / highest : 0;
            }
            return offers.sort((left, right) => {
                const a = left[column];
                const b = right[column];
                if (a == null || b == null) return Number(a == null) - Number(b == null);
                const order = typeof a === 'number' ? a - b : collator.compare(a, b);
                return this.offerAscending ? order : -order;
            }).slice(start, start + this.offersPerPage);
        },

        get offerSummary() {
            const count = this.filteredOffers.length;
            const first = count ? (this.offerPage - 1) * this.offersPerPage + 1 : 0;
            const last = Math.min(this.offerPage * this.offersPerPage, count);
            const filtered = count === this.offers.length ? '' : ` (filtered from ${this.offers.length})`;
            return `Showing ${first}–${last} of ${count} offer${count === 1 ? '' : 's'}${filtered}`;
        },

        instanceState(instance) {
            return instance.cost?.state || instance.actual_status || instance.cur_state || 'unknown';
        },

        rentalRate(value, unit = 'hr') {
            return value == null ? '—' : '$' + value.toFixed(4) + '/' + unit;
        },

        async loadInstances() {
            if (this.instancesBusy) return;
            this.instancesBusy = true;
            this.instancesError = '';
            this.instances = [];
            try {
                this.instances = await this.vastRequest('/api/cloud/providers/vast/instances', {cache: 'no-store'});
            } catch (error) {
                this.instancesError = error.message;
            } finally {
                this.instancesBusy = false;
            }
        },

        openVastPanel(panel, focusHeading = true) {
            this.vastPanel = panel;
            if (panel === 'instances' || (panel === 'hosts' && !this.banId && this.settings?.can_register &&
                (this.settings.server_key || this.settings.saved_key))) this.loadInstances();
            this.volumeConfirmation = null;
            if (panel === 'volumes' && !this.volumeLoaded) this.loadVolumes();
            if (focusHeading) this.$nextTick(() => this.$root.querySelector(`#cloud-vast-${panel}-heading`)?.focus());
        },

        async findGpusForVolume(volume) {
            this.volumeId = volume.id;
            this.hostPool = '';
            this.openVastPanel('offers');
            await this.$nextTick();
            return this.search();
        },

        resetOffers() {
            this.offers = [];
            this.searched = false;
            this.selectedOfferId = null;
            this.checkedOfferIds = [];
            this.bulkPoolName = '';
        },

        clearVolumeFilter() {
            this.volumeId = null;
            this.resetOffers();
            this.error = '';
        },

        async search(remember = false) {
            const sizing = offerSizing;
            await sizing;
            if (sizing !== offerSizing || !this.offersEnvironment || this.loading) return;
            if (remember) this.rememberSearch();
            this.loading = true;
            this.error = '';
            this.resetOffers();
            this.clearOfferFilters();
            this.searchFilters = {
                num_gpus: this.numGpus,
                min_vram_gb: this.minVram,
                min_hours: this.minHours,
                disk_gb: this.diskGB,
            };
            if (this.minDownloadMbps) this.searchFilters.min_download_mbps = this.minDownloadMbps;
            if (this.minUploadMbps) this.searchFilters.min_upload_mbps = this.minUploadMbps;
            if (this.volumeId) this.searchFilters.volume_id = this.volumeId;
            if (this.hostPool) this.searchFilters.pool = this.hostPool;
            const params = new URLSearchParams(this.searchFilters);
            const fallback = 'Could not load Vast.ai offers. Try again shortly.';
            try {
                const response = await fetch(`/api/cloud/providers/vast/offers?${params}`);
                const data = await response.json();
                if (response.ok) {
                    this.offers = data.offers.filter(offer => this.offerAllowed(offer));
                } else {
                    this.error = typeof data.detail === 'string' ? data.detail : fallback;
                }
            } catch {
                this.error = fallback;
            } finally {
                this.searched = true;
                this.loading = false;
            }
        },

        async vastRequest(path, options) {
            const response = await fetch(path, options);
            const payload = await response.json();
            if (!response.ok) {
                const fallback = 'Vast.ai request failed. Try again shortly.';
                const error = new Error(typeof payload.detail === 'string' ? payload.detail : fallback);
                error.status = response.status;
                throw error;
            }
            if (payload.cost_limit_warning) window.showToast?.(payload.cost_limit_warning, 'warning');
            return payload;
        },

        async runVolumeAction(action) {
            if (this.volumeBusy) return;
            this.volumeBusy = true;
            this.volumeError = '';
            this.volumeMessage = '';
            try {
                await action();
            } catch (error) {
                if (error.status === 412) {
                    this.volumeNeedsKey = true;
                } else {
                    this.volumeError = error.message || 'Vast.ai request failed.';
                }
            } finally {
                this.volumeBusy = false;
            }
        },

        volumeRate(hourly) {
            if (hourly == null) return '—';
            return '$' + hourly.toFixed(6) + '/hr · ~$' + (hourly * 24 * 30).toFixed(2) + ' for 30 days';
        },

        async refreshVolumeList() {
            const data = await this.vastRequest('/api/cloud/providers/vast/volumes');
            this.volumes = data.volumes;
            this.volumeLoaded = true;
            this.volumeNeedsKey = false;
            if (this.volumeId && !this.volumes.some(volume => volume.id === this.volumeId)) {
                this.clearVolumeFilter();
            }
        },

        async loadVolumes() {
            await this.runVolumeAction(() => this.refreshVolumeList());
        },

        async saveVolumeKey() {
            const key = this.volumeKey.trim();
            if (!key) return;
            this.volumeKey = '';
            await this.runVolumeAction(async () => {
                await this.vastRequest('/api/users/me/credentials', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ provider: 'vast', credential_name: 'api_token', value: key }),
                });
                await this.loadVastSettings();
                this.volumes = [];
                this.volumeOffers = [];
                if (this.volumeId) this.clearVolumeFilter();
                this.volumeConfirmation = null;
                this.showNewVolume = false;
                await this.refreshVolumeList();
                this.volumeMessage = 'Vast.ai API key saved.';
            });
        },

        async searchVolumeOffers() {
            const size = this.volumeSize;
            this.volumeConfirmation = null;
            this.volumeOffers = [];
            await this.runVolumeAction(async () => {
                const data = await this.vastRequest(`/api/cloud/providers/vast/volume-offers?size_gb=${size}`);
                this.volumeOffers = data.offers;
                this.volumeQuoteSize = size;
                if (!this.volumeOffers.length) this.volumeMessage = 'No local-volume offers match this size.';
            });
        },

        async confirmVolumeChange() {
            const change = this.volumeConfirmation;
            if (!change) return;
            this.volumeConfirmation = null;
            await this.runVolumeAction(async () => {
                if (change.kind === 'create') {
                    const result = await this.vastRequest('/api/cloud/providers/vast/volumes', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            offer_id: change.offer.id,
                            size_gb: change.size,
                            name: change.name,
                            max_usd_per_hour: change.offer.usd_per_hour,
                        }),
                    });
                    this.volumeName = '';
                    this.volumeOffers = [];
                    this.showNewVolume = false;
                    this.volumeMessage = `Volume #${result.volume_id} requested. Refresh if it hasn't appeared yet.`;
                } else {
                    await this.vastRequest(`/api/cloud/providers/vast/volumes/${change.volume.id}`, { method: 'DELETE' });
                    this.volumeMessage = `Volume #${change.volume.id} deleted.`;
                }
                await this.refreshVolumeList();
            });
        },
    };
};
