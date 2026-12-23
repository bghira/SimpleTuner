window.cloudWorkerPools = function() {
    const base = '/api/cloud/worker-pools';
    let timer;
    let historyRequest = 0;
    function stopHistory() {
        clearTimeout(timer);
        historyRequest++;
    }
    async function request(path, method = 'GET', body) {
        const response = await fetch(base + path, {
            method, cache: 'no-store', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(body),
        });
        const data = await response.json();
        if (!response.ok) {
            throw new Error(typeof data.detail === 'string' ? data.detail : 'Check the pool settings and try again.');
        }
        return data;
    }

    return {
        pools: {}, pricingPolicies: {}, profiles: [], versions: null, deployments: [],
        pricingLabels: {
            lowest_total: 'Lowest estimated total',
            best_vram_value: 'Most GPU memory per dollar',
            lowest_base: 'Lowest base rate',
            lowest_transfer: 'Lowest estimated transfer cost',
        },
        name: '', newName: '', provider: '', host: '', profile: 'h100', version: '',
        page: 'members', error: '', busy: false, preview: null, limit: null, timeout: 15,
        filters: {}, transport: 'inherit', defaultTransport: 'direct',

        get resolvedTransport() { return this.transport === 'inherit' ? this.defaultTransport : this.transport; },

        changeTransport(value) {
            this.transport = value;
            this.preview = null;
            this.versions = null;
            if (this.page === 'members') this.loadVersions();
        },

        get members() { return this.pools[this.name] || []; },
        get pricingPolicy() {
            return Object.hasOwn(this.pricingPolicies, this.name) ? this.pricingPolicies[this.name] : 'lowest_total';
        },
        get showValue() { return this.pricingPolicy === 'best_vram_value'; },
        get hasVast() { return this.members.some(m => m.provider === 'vast'); },
        get hasReplicate() { return this.members.some(m => m.provider === 'replicate'); },
        get target() {
            return this.provider === 'vast' ? this.host.trim() : this.profile + ':' + this.version;
        },
        get duplicate() {
            return this.members.some(m => m.provider === this.provider && m.target === this.target);
        },
        get canAdd() {
            if (this.duplicate) return false;
            if (!this.name && (!this.newName.trim() || Object.hasOwn(this.pools, this.newName.trim()))) return false;
            return this.provider === 'vast' ? /^[1-9][0-9]*$/.test(this.host.trim()) : !!this.version;
        },

        selectPool(name, filters) {
            this.name = name;
            this.newName = '';
            this.preview = null;
            const first = this.members[0];
            this.filters = {
                num_gpus: first && !this.hasVast ? this.hardware(first).num_gpus : 1,
                min_vram_gb: 24, min_hours: 6, disk_gb: 60, download_tib: 0, upload_tib: 0, ...filters,
            };
        },

        async action(fn) {
            if (this.busy) return;
            this.error = '';
            this.busy = true;
            try {
                await fn();
            } catch (error) {
                this.error = error.message;
            } finally {
                this.busy = false;
            }
        },

        async open(detail) {
            this.preview = null;
            const tab = this.selectedProviderTab.id;
            this.host = detail?.host ? String(detail.host) : '';
            this.versions = null;
            this.version = '';
            this.$refs.poolDialog.showModal();
            this.$refs.poolBody.scrollTop = 0;
            await this.action(async () => {
                const data = await request('');
                this.transport = 'inherit';
                this.defaultTransport = data.default_transport;
                this.pools = data.pools;
                this.pricingPolicies = data.pricing_policies;
                this.profiles = data.profiles;
                const names = Object.keys(this.pools);
                const matching = tab === 'cloudflare' ? names[0] : names.find(name => this.pools[name].some(m => m.provider === tab));
                this.provider = tab === 'cloudflare' ? (matching ? this.pools[matching][0].provider : 'replicate') : tab;
                this.selectPool(detail?.pool || matching || names[0] || '', detail?.filters);
                this.page = matching && !this.host ? 'deploy' : 'members';
            });
            if (!this.error && this.page === 'members') this.loadVersions();
        },

        async loadVersions() {
            this.version = '';
            this.versions = null;
            this.error = '';
            if (this.provider === 'replicate') await this.action(async () => {
                this.versions = await request('/replicate/versions?' + new URLSearchParams({profile: this.profile, transport: this.resolvedTransport}));
                this.version = this.versions[0] || '';
            });
        },

        async member(remove) {
            await this.action(async () => {
                const pool = this.name || this.newName.trim();
                this.pools = await request('/members', remove ? 'DELETE' : 'PUT', {
                    pool, member: remove || {provider: this.provider, target: this.target}, transport: this.resolvedTransport,
                });
                if (!Object.hasOwn(this.pools, pool)) delete this.pricingPolicies[pool];
                this.host = '';
                this.selectPool(Object.hasOwn(this.pools, pool) ? pool : Object.keys(this.pools)[0] || '');
                this.$dispatch('worker-pools-changed');
            });
        },

        async savePricingPolicy(select) {
            this.preview = null;
            await this.action(async () => {
                this.pricingPolicies = await request('/pricing-policy', 'PUT', {
                    pool: this.name, pricing_policy: select.value,
                });
            });
            select.value = this.pricingPolicy;
        },

        hardware(member) {
            const [profile] = member.target.split(':');
            return this.profiles.find(p => p.id === profile);
        },

        describe(member) {
            if (member.provider === 'vast') return 'Vast.ai · Host #' + member.target;
            const [, version] = member.target.split(':');
            return 'Replicate · ' + this.hardware(member).label + ' · ' + version.slice(0, 12);
        },

        async compare() {
            this.preview = null;
            await this.action(async () => {
                const filters = {...this.filters, pool: this.name, transport: this.transport};
                filters.min_download_mbps ??= 0;
                filters.min_upload_mbps ??= 0;
                const data = await request('/quotes', 'POST', filters);
                if (this.transport === 'inherit') this.defaultTransport = data.transport;
                this.pricingPolicies = {...this.pricingPolicies, [this.name]: data.pricing_policy};
                this.preview = {...data, filters, request_id: Array.from(crypto.getRandomValues(new Uint8Array(16)),
                    byte => byte.toString(16).padStart(2, '0')).join('')};
                this.limit = data.offers.length ? Math.min(...data.offers.map(o => o.usd_per_hour)) : null;
            });
            if (this.preview && this.$refs.poolDialog.open) {
                await this.$nextTick();
                this.$refs.poolResults.focus({preventScroll: true});
                this.$refs.poolResults.scrollIntoView({block: 'start'});
            }
        },

        get approved() {
            if (!Number.isFinite(this.limit)) return [];
            return (this.preview?.offers || []).filter(o => o.usd_per_hour <= this.limit);
        },

        async deploy() {
            if (!this.approved.length) return;
            await this.action(async () => {
                const {request_id, filters, pricing_policy} = this.preview;
                await request('/deployments', 'POST', {
                    ...filters, request_id, pricing_policy, quoted_transport: this.preview.transport,
                    timeout_minutes: this.timeout, max_usd_per_hour: this.limit,
                    offers: this.approved.map(({member, offer_id}) => ({member, offer_id})),
                });
                this.preview = null;
                this.changePage('history');
            });
        },

        changePage(page) {
            stopHistory();
            this.error = '';
            this.page = page;
            this.$refs.poolBody.scrollTop = 0;
            if (page === 'members' && !this.versions) this.loadVersions();
            if (page === 'history') this.refresh();
        },

        async refresh() {
            clearTimeout(timer);
            const id = ++historyRequest;
            try {
                const deployments = await request('/deployments');
                if (id !== historyRequest) return;
                this.deployments = deployments;
                this.error = '';
            } catch (error) {
                if (id !== historyRequest) return;
                this.error = error.message;
            }
            if (this.$refs.poolDialog.open) timer = setTimeout(() => this.refresh(), 5000);
        },

        async cancel(id) {
            await this.action(async () => {
                await request('/deployments/' + id + '/cancel', 'POST');
                await this.refresh();
            });
        },

        destroy: stopHistory,
    };
};
