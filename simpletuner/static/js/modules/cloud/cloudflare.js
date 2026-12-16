/**
 * Cloud Dashboard - Cloudflare Integration Panel
 *
 * Manages Cloudflare account connection, platform default worker transport,
 * R2 storage targets, Durable Objects relay status, and Tunnel / Access.
 */

window.cloudCloudflarePanel = function() {
    return {
        cfTab: 'overview',
        cfLoading: false,
        cfBusy: false,
        cfError: '',
        cfNotice: '',
        cfSettings: null,
        cfCapabilities: null,
        cfAccountId: '',
        cfAccountToken: '',
        cfTransportDefault: 'direct',

        // Storage (R2) sub-tab state
        r2Jurisdiction: 'default',
        r2Buckets: [],
        r2BucketsLoaded: false,
        r2NewBucket: '',
        r2SelectedBucket: '',
        r2TargetName: '',
        r2TargetPath: '',
        r2TargetCheckpoints: true,
        r2TargetValidations: true,
        r2StorageRevision: 0,

        selectCfTab(tab) {
            this.cfTab = tab;
            this.cfError = '';
            this.cfNotice = '';
            if (tab === 'storage' && this.cfSettings?.configured && !this.r2BucketsLoaded) {
                this.loadR2Buckets();
            }
        },

        async loadCloudflareSettings() {
            if (this.cfLoading) return;
            this.cfLoading = true;
            this.cfError = '';
            try {
                const response = await fetch('/api/cloud/providers/cloudflare/settings', { cache: 'no-store' });
                const data = await response.json();
                if (!response.ok) {
                    this.cfError = data.detail || 'Could not load Cloudflare settings.';
                    return;
                }
                this.cfSettings = data;
                if (data.account_id && !this.cfAccountId) {
                    this.cfAccountId = data.account_id;
                }
                this.cfTransportDefault = data.default_worker_transport || 'direct';
                if (this.cfTab === 'storage' && data.configured && !this.r2BucketsLoaded) {
                    await this.loadR2Buckets();
                }
            } catch {
                this.cfError = 'Could not reach the server to load Cloudflare settings.';
            } finally {
                this.cfLoading = false;
            }
        },

        async connectCloudflareAccount() {
            if (this.cfBusy) return;
            this.cfBusy = true;
            this.cfError = '';
            this.cfNotice = '';
            try {
                const response = await fetch('/api/cloud/providers/cloudflare/account', {
                    method: 'PUT',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        account_id: this.cfAccountId.trim(),
                        token: this.cfAccountToken,
                    }),
                });
                const data = await response.json();
                if (!response.ok) {
                    this.cfError = data.detail || 'Could not connect Cloudflare account.';
                    return;
                }
                this.cfAccountToken = '';
                this.cfCapabilities = data.capabilities || null;
                this.cfNotice = 'Cloudflare account connected.';
                this.r2BucketsLoaded = false;
                await this.loadCloudflareSettings();
                if (typeof this.loadProviders === 'function') await this.loadProviders();
            } catch {
                this.cfError = 'Unable to reach Cloudflare account endpoint.';
            } finally {
                this.cfBusy = false;
            }
        },

        async disconnectCloudflareAccount() {
            if (this.cfBusy) return;
            this.cfBusy = true;
            this.cfError = '';
            this.cfNotice = '';
            try {
                const response = await fetch('/api/cloud/providers/cloudflare/account', { method: 'DELETE' });
                const data = await response.json();
                if (!response.ok) {
                    this.cfError = data.detail || 'Could not disconnect Cloudflare account.';
                    return;
                }
                this.cfCapabilities = null;
                this.r2Buckets = [];
                this.r2BucketsLoaded = false;
                this.cfNotice = 'Saved Cloudflare account credential removed.';
                await this.loadCloudflareSettings();
                if (typeof this.loadProviders === 'function') await this.loadProviders();
            } catch {
                this.cfError = 'Unable to disconnect Cloudflare account.';
            } finally {
                this.cfBusy = false;
            }
        },

        async testCloudflareAccess() {
            if (this.cfBusy) return;
            this.cfBusy = true;
            this.cfError = '';
            this.cfNotice = '';
            try {
                const response = await fetch('/api/cloud/providers/cloudflare/test-access', { method: 'POST' });
                const data = await response.json();
                if (!response.ok) {
                    this.cfError = data.detail || 'Cloudflare access check failed.';
                    return;
                }
                this.cfCapabilities = data.capabilities || null;
                this.cfNotice = data.success
                    ? 'Cloudflare API token verified.'
                    : 'Token authenticated, but none of R2, Workers, or Durable Objects are permitted.';
            } catch {
                this.cfError = 'Unable to run Cloudflare access check.';
            } finally {
                this.cfBusy = false;
            }
        },

        async saveTransportDefault() {
            if (this.cfBusy) return;
            this.cfBusy = true;
            this.cfError = '';
            this.cfNotice = '';
            try {
                const response = await fetch('/api/cloud/providers/cloudflare/transport', {
                    method: 'PUT',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ default_worker_transport: this.cfTransportDefault }),
                });
                const data = await response.json();
                if (!response.ok) {
                    this.cfError = data.detail || 'Could not update default worker transport.';
                    return;
                }
                this.cfTransportDefault = data.default_worker_transport;
                this.cfNotice = data.message || 'Default worker transport updated.';
                await this.loadCloudflareSettings();
            } catch {
                this.cfError = 'Unable to update default worker transport.';
            } finally {
                this.cfBusy = false;
            }
        },

        async loadR2Buckets() {
            if (this.cfBusy) return;
            this.cfBusy = true;
            this.cfError = '';
            try {
                const [bucketsResp, storageResp] = await Promise.all([
                    fetch('/api/storage/r2/buckets?jurisdiction=' + encodeURIComponent(this.r2Jurisdiction)),
                    fetch('/api/storage'),
                ]);
                const bucketsData = await bucketsResp.json();
                if (!bucketsResp.ok) {
                    this.cfError = bucketsData.detail || 'Could not list R2 buckets.';
                    return;
                }
                this.r2Buckets = bucketsData.buckets || [];
                this.r2BucketsLoaded = true;
                if (this.r2Buckets.length && !this.r2SelectedBucket) {
                    this.r2SelectedBucket = this.r2Buckets[0];
                }
                if (storageResp.ok) {
                    const storageData = await storageResp.json();
                    this.r2StorageRevision = storageData.revision || 0;
                }
            } catch {
                this.cfError = 'Unable to load Cloudflare R2 buckets.';
            } finally {
                this.cfBusy = false;
            }
        },

        async createR2Bucket() {
            const bucket = this.r2NewBucket.trim();
            if (this.cfBusy || !bucket || !this.cfSettings?.account_id) return;
            this.cfBusy = true;
            this.cfError = '';
            this.cfNotice = '';
            try {
                const response = await fetch('/api/storage/r2/buckets', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        account: this.cfSettings.account_id,
                        jurisdiction: this.r2Jurisdiction,
                        bucket,
                    }),
                });
                const data = await response.json();
                if (!response.ok) {
                    this.cfError = data.detail || 'Could not create R2 bucket.';
                    return;
                }
                if (!this.r2Buckets.includes(data.bucket)) this.r2Buckets.push(data.bucket);
                this.r2SelectedBucket = data.bucket;
                this.r2NewBucket = '';
                this.cfNotice = `Created R2 bucket "${data.bucket}".`;
            } catch {
                this.cfError = 'Unable to create R2 bucket.';
            } finally {
                this.cfBusy = false;
            }
        },

        async saveR2Target() {
            if (this.cfBusy || !this.cfSettings?.account_id || !this.r2SelectedBucket || !this.r2TargetName.trim()) return;
            this.cfBusy = true;
            this.cfError = '';
            this.cfNotice = '';
            try {
                const response = await fetch('/api/storage/r2/targets', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        name: this.r2TargetName.trim(),
                        path: this.r2TargetPath.trim(),
                        bucket: this.r2SelectedBucket,
                        jurisdiction: this.r2Jurisdiction,
                        account: this.cfSettings.account_id,
                        checkpoints: this.r2TargetCheckpoints,
                        validations: this.r2TargetValidations,
                        revision: this.r2StorageRevision,
                    }),
                });
                const data = await response.json();
                if (!response.ok) {
                    this.cfError = data.detail || 'Could not save R2 storage target.';
                    return;
                }
                this.r2StorageRevision = data.revision ?? this.r2StorageRevision + 1;
                this.r2TargetName = '';
                this.r2TargetPath = '';
                this.cfNotice = 'Saved R2 storage target with bucket-scoped credentials.';
                await this.loadCloudflareSettings();
            } catch {
                this.cfError = 'Unable to save R2 storage target.';
            } finally {
                this.cfBusy = false;
            }
        },
    };
};
