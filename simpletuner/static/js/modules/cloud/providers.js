/**
 * Cloud Dashboard - Provider Management Module
 *
 * Handles provider loading, configuration, API key validation, and token management.
 */

window.cloudProviderMethods = {
    selectProviderTab(provider) {
        if (provider.coming_soon) return;
        if (provider.supports_job_submission === false) {
            this.workerMarketplace = provider.id;
            return;
        }
        this.workerMarketplace = null;
        this.activeProvider = provider.id;
    },

    async loadProviders() {
        this.providersLoading = true;
        try {
            const response = await fetch('/api/cloud/providers');
            if (response.ok) {
                const data = await response.json();
                this.providers = data.providers || [];
            }
        } catch (error) {
            console.error('Failed to load providers:', error);
        } finally {
            this.providersLoading = false;
            this.loadProviderConfig();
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
        this.costLimit.loading = true;
        try {
            const response = await fetch('/api/cloud/cost-limit/status');
            if (response.ok) {
                this.costLimit.status = await response.json();
            }
        } catch (error) {
            console.error('Failed to load cost limit status:', error);
        } finally {
            this.costLimit.loading = false;
        }
    },

    async updateCostLimitSetting(field, value) {
        this.costLimit.saving = true;
        try {
            // Map UI field names to provider config field names
            const fieldMapping = {
                enabled: 'cost_limit_enabled',
                limit_amount: 'cost_limit_amount',
                period: 'cost_limit_period',
                action: 'cost_limit_action',
            };

            const configField = fieldMapping[field] || `cost_limit_${field}`;
            const updates = {};
            updates[configField] = value;

            const response = await fetch('/api/cloud/providers/replicate/config', {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(updates),
            });

            if (response.ok) {
                await this.loadCostLimitStatus();
                if (window.showToast) {
                    window.showToast('Cost limit settings updated', 'success');
                }
            } else {
                const data = await response.json();
                if (window.showToast) {
                    window.showToast(data.detail || 'Failed to update', 'error');
                }
            }
        } catch (error) {
            console.error('Failed to update cost limit setting:', error);
            if (window.showToast) {
                window.showToast('Failed to update cost limit', 'error');
            }
        } finally {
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
            const response = await fetch('/api/cloud/providers/replicate/validate');
            const data = response.ok ? await response.json() : null;
            if (requestId !== this.apiKeyState.requestId) return;
            this.apiKeyState.valid = data?.valid === true;
            this.apiKeyState.userInfo = data?.user_info || null;
            this.apiKeyState.error = data?.error || (response.ok ? null : 'API key validation failed');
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
    const transferPrice = new Intl.NumberFormat('en-US', {
        style: 'currency', currency: 'USD', maximumFractionDigits: 6,
    });

    return {
        vastPanel: null,
        numGpus: 1,
        minVram: 24,
        minHours: 6,
        downloadTiB: 0,
        uploadTiB: 0,
        offers: [],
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

        countryName(geolocation) {
            const country = geolocation?.split(',').pop().trim();
            return /^[A-Z]{2}$/.test(country) ? regionNames.of(country) : country || '—';
        },

        formatTransferPrice(rate) {
            return rate == null ? 'Rate unavailable' : transferPrice.format(rate) + '/TiB';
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

        get pricedOffers() {
            return this.offers
                .map(offer => ({...offer, estimatedUsdPerHour: this.estimatedHourlyPrice(offer)}))
                .sort((a, b) => (a.estimatedUsdPerHour ?? Infinity) - (b.estimatedUsdPerHour ?? Infinity));
        },

        openVastPanel(panel) {
            this.vastPanel = panel;
            this.volumeConfirmation = null;
            if (panel === 'volumes' && !this.volumeLoaded) this.loadVolumes();
            this.$nextTick(() => this.$root.querySelector(`#cloud-vast-${panel}-heading`)?.focus());
        },

        findGpusForVolume(volume) {
            this.volumeId = volume.id;
            this.openVastPanel('offers');
            this.search();
        },

        clearVolumeFilter() {
            this.volumeId = null;
            this.offers = [];
            this.searched = false;
            this.error = '';
        },

        async search() {
            if (this.loading) return;
            this.loading = true;
            this.error = '';
            this.offers = [];
            const params = new URLSearchParams({
                num_gpus: this.numGpus,
                min_vram_gb: this.minVram,
                min_hours: this.minHours,
            });
            if (this.volumeId) params.set('volume_id', this.volumeId);
            const fallback = 'Could not load Vast.ai offers. Try again shortly.';
            try {
                const response = await fetch(`/api/cloud/providers/vast/offers?${params}`);
                const data = await response.json();
                if (response.ok) {
                    this.offers = data.offers;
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

        async volumeRequest(path, options) {
            const response = await fetch(path, options);
            const payload = await response.json();
            if (!response.ok) {
                const fallback = 'Vast.ai volume request failed. Try again shortly.';
                const error = new Error(typeof payload.detail === 'string' ? payload.detail : fallback);
                error.status = response.status;
                throw error;
            }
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
                    this.volumeError = error.message || 'Vast.ai volume request failed.';
                }
            } finally {
                this.volumeBusy = false;
            }
        },

        async refreshVolumeList() {
            const data = await this.volumeRequest('/api/cloud/providers/vast/volumes');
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
                await this.volumeRequest('/api/users/me/credentials', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ provider: 'vast', credential_name: 'api_token', value: key }),
                });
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
                const data = await this.volumeRequest(`/api/cloud/providers/vast/volume-offers?size_gb=${size}`);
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
                    const result = await this.volumeRequest('/api/cloud/providers/vast/volumes', {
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
                    await this.volumeRequest(`/api/cloud/providers/vast/volumes/${change.volume.id}`, { method: 'DELETE' });
                    this.volumeMessage = `Volume #${change.volume.id} deleted.`;
                }
                await this.refreshVolumeList();
            });
        },
    };
};
