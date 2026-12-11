window.cloudWorkerPools = function() {
    const base = '/api/cloud/worker-pools';
    let timer;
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
        pools: {}, profiles: [], versions: null, deployments: [],
        name: '', provider: 'vast', host: '', profile: 'h100', version: '',
        page: 'deploy', error: '', busy: false, preview: null, limit: null, timeout: 15,
        filters: {num_gpus: 1, min_vram_gb: 24, min_hours: 6, download_tib: 0, upload_tib: 0},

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
            this.$refs.poolDialog.showModal();
            await this.action(async () => {
                const data = await request('');
                this.pools = data.pools;
                this.profiles = data.profiles;
                this.name = detail?.pool || Object.keys(this.pools)[0] || '';
                if (detail?.filters) this.filters = {...detail.filters};
                this.page = this.name ? 'deploy' : 'members';
            });
        },

        async loadVersions() {
            this.version = '';
            this.versions = null;
            if (this.provider === 'replicate') await this.action(async () => {
                this.versions = await request('/replicate/versions?profile=' + encodeURIComponent(this.profile));
                this.version = this.versions[0] || '';
            });
        },

        async member(remove) {
            const target = this.provider === 'vast' ? String(this.host).trim() : this.profile + ':' + this.version;
            await this.action(async () => {
                this.name = this.name.trim();
                this.pools = await request('/members', remove ? 'DELETE' : 'PUT', {
                    pool: this.name, member: remove || {provider: this.provider, target},
                });
                this.host = '';
                this.preview = null;
                this.$dispatch('worker-pools-changed');
            });
        },

        describe(member) {
            if (member.provider === 'vast') return 'Vast.ai · Host #' + member.target;
            const [profile, version] = member.target.split(':');
            return 'Replicate · ' + profile + ' · ' + version.slice(0, 12);
        },

        async compare() {
            this.preview = null;
            await this.action(async () => {
                const filters = {...this.filters, pool: this.name};
                filters.min_download_mbps ??= 0;
                filters.min_upload_mbps ??= 0;
                const data = await request('/quotes', 'POST', filters);
                this.preview = {...data, filters, request_id: Array.from(crypto.getRandomValues(new Uint8Array(16)),
                    byte => byte.toString(16).padStart(2, '0')).join('')};
                this.limit = data.offers.length ? Math.ceil(data.offers[0].usd_per_hour * 1000) / 1000 : null;
            });
        },

        get approved() {
            if (!Number.isFinite(this.limit)) return [];
            return (this.preview?.offers || []).filter(o => o.usd_per_hour <= this.limit);
        },

        async deploy() {
            if (!this.approved.length) return;
            await this.action(async () => {
                const {request_id, filters} = this.preview;
                await request('/deployments', 'POST', {
                    ...filters, request_id, timeout_minutes: this.timeout, max_usd_per_hour: this.limit,
                    offers: this.approved.map(({member, offer_id}) => ({member, offer_id})),
                });
                this.preview = null;
                this.changePage('history');
            });
        },

        changePage(page) {
            clearTimeout(timer);
            this.error = '';
            this.page = page;
            if (page === 'history') this.refresh();
        },

        async refresh() {
            clearTimeout(timer);
            try {
                this.deployments = await request('/deployments');
                this.error = '';
            } catch (error) {
                this.error = error.message;
            }
            if (this.page === 'history' && this.$refs.poolDialog?.open) timer = setTimeout(() => this.refresh(), 5000);
        },

        async cancel(id) {
            await this.action(async () => {
                await request('/deployments/' + id + '/cancel', 'POST');
                await this.refresh();
            });
        },

        destroy() { clearTimeout(timer); },
    };
};
