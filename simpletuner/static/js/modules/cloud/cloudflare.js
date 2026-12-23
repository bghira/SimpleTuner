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
        r2TargetDatasets: false,
        r2StorageRevision: null,
        r2RetentionDays: 30,
        r2DefaultArtifacts: true,

        // Relay (Durable Objects) sub-tab state
        relayScriptName: 'simpletuner-relay',
        relayBucket: '',
        relayCustomUrl: '',
        relayManualBucket: '',
        relayOrchToken: '',
        relayWorkerSecret: '',
        relayHealth: null,
        relayChecking: false,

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
                const previous = this.cfSettings?.relay;
                this.cfSettings = data;
                if (data.account_id && !this.cfAccountId) {
                    this.cfAccountId = data.account_id;
                }
                this.cfTransportDefault = data.default_worker_transport || 'direct';
                if (typeof data.validation_retention_days === 'number') {
                    this.r2RetentionDays = data.validation_retention_days;
                }
                if (typeof data.default_r2_artifacts === 'boolean') {
                    this.r2DefaultArtifacts = data.default_r2_artifacts;
                }
                const relay = data.relay;
                if (!previous || previous.url !== relay?.url || previous.bucket !== relay?.bucket ||
                    previous.deployed_at !== relay?.deployed_at) {
                    this.relayHealth = null;
                    this.relayScriptName = relay?.script_name || 'simpletuner-relay';
                    this.relayBucket = relay?.bucket || '';
                    this.relayCustomUrl = relay?.deployed_at ? '' : relay?.url || '';
                    this.relayManualBucket = this.relayCustomUrl ? this.relayBucket : '';
                    this.relayOrchToken = '';
                    this.relayWorkerSecret = '';
                }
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
                this.r2StorageRevision = null;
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
                const bound = this.cfSettings.relay?.bucket;
                if (!this.r2Buckets.includes(this.r2SelectedBucket)) {
                    this.r2SelectedBucket = this.r2Buckets.includes(bound) ? bound : '';
                }
                const storage = await storageResp.json();
                if (!storageResp.ok || !Number.isInteger(storage.settings?.revision)) {
                    this.cfError = storage.detail || 'Reload storage settings before adding a target.';
                    return;
                }
                this.r2StorageRevision = storage.settings.revision;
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
            if (this.cfBusy || !this.cfSettings?.account_id || this.r2StorageRevision === null || !this.r2SelectedBucket || !this.r2TargetName.trim()) return;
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
                        datasets: this.r2TargetDatasets,
                        revision: this.r2StorageRevision,
                    }),
                });
                const data = await response.json();
                if (!response.ok) {
                    this.cfError = data.detail || 'Could not save R2 storage target.';
                    return;
                }
                this.r2StorageRevision = data.revision;
                this.r2TargetName = '';
                this.r2TargetPath = '';
                this.r2TargetDatasets = false;
                this.cfNotice = 'Saved R2 storage target with bucket-scoped credentials.';
                await this.loadCloudflareSettings();
            } catch {
                this.cfError = 'Unable to save R2 storage target.';
            } finally {
                this.cfBusy = false;
            }
        },

        async deployRelay() {
            if (this.cfBusy) return;
            this.cfBusy = true;
            this.cfError = '';
            this.cfNotice = '';
            try {
                const response = await fetch('/api/cloud/providers/cloudflare/relay/deploy', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        script_name: this.relayScriptName.trim() || 'simpletuner-relay',
                        bucket: this.relayBucket.trim() || null,
                    }),
                });
                const data = await response.json();
                if (!response.ok) {
                    this.cfError = data.detail || 'Could not deploy Cloudflare relay worker.';
                    return;
                }
                this.cfNotice = `Deployed relay worker at ${data.relay?.url}.`;
                this.relayHealth = null;
                await this.loadCloudflareSettings();
            } catch {
                this.cfError = 'Unable to deploy Cloudflare relay worker.';
            } finally {
                this.cfBusy = false;
            }
        },

        async saveManualRelay() {
            if (this.cfBusy || !this.relayCustomUrl.trim() || !this.relayOrchToken || !this.relayWorkerSecret) return;
            this.cfBusy = true;
            this.cfError = '';
            this.cfNotice = '';
            try {
                const response = await fetch('/api/cloud/providers/cloudflare/relay', {
                    method: 'PUT',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        url: this.relayCustomUrl.trim(),
                        orchestrator_token: this.relayOrchToken,
                        worker_secret: this.relayWorkerSecret,
                        bucket: this.relayManualBucket.trim() || null,
                    }),
                });
                const data = await response.json();
                if (!response.ok) {
                    this.cfError = data.detail || 'Could not save Cloudflare relay configuration.';
                    return;
                }
                this.relayOrchToken = '';
                this.relayWorkerSecret = '';
                this.relayHealth = null;
                this.cfNotice = 'Saved Cloudflare relay configuration.';
                await this.loadCloudflareSettings();
            } catch {
                this.cfError = 'Unable to save Cloudflare relay configuration.';
            } finally {
                this.cfBusy = false;
            }
        },

        async checkRelayHealth() {
            if (this.cfBusy) return;
            this.cfBusy = true;
            this.relayChecking = true;
            this.relayHealth = null;
            this.cfError = '';
            this.cfNotice = '';
            try {
                const response = await fetch('/api/cloud/providers/cloudflare/relay/health', { method: 'POST' });
                const data = await response.json();
                if (!response.ok) {
                    this.cfError = data.detail || 'Relay health check failed.';
                    return;
                }
                this.relayHealth = data;
            } catch {
                this.cfError = 'Unable to reach relay health endpoint.';
            } finally {
                this.relayChecking = false;
                this.cfBusy = false;
            }
        },

        async rotateRelayTokens() {
            if (this.cfBusy) return;
            this.cfBusy = true;
            this.cfError = '';
            this.cfNotice = '';
            try {
                const response = await fetch('/api/cloud/providers/cloudflare/relay/rotate-tokens', { method: 'POST' });
                const data = await response.json();
                if (!response.ok) {
                    this.cfError = data.detail || 'Could not rotate relay tokens.';
                    return;
                }
                this.relayHealth = null;
                this.cfNotice = 'Relay tokens rotated and redeployed. Reconnect workers with the updated relay secret.';
                await this.loadCloudflareSettings();
            } catch {
                this.cfError = 'Unable to rotate relay tokens.';
            } finally {
                this.cfBusy = false;
            }
        },

        async saveR2Lifecycle(applyToBucket = false) {
            if (this.cfBusy) return;
            this.cfBusy = true;
            this.cfError = '';
            this.cfNotice = '';
            try {
                const payload = {
                    validation_retention_days: Number(this.r2RetentionDays) || 0,
                    default_r2_artifacts: Boolean(this.r2DefaultArtifacts),
                    jurisdiction: this.r2Jurisdiction || 'default',
                    apply_to_bucket: Boolean(applyToBucket),
                };
                if (applyToBucket) {
                    payload.bucket = this.cfSettings.relay?.bucket;
                    if (!payload.bucket) return;
                    payload.jurisdiction = this.cfSettings.relay.jurisdiction ||
                        this.cfSettings.r2_targets?.find(target => target.bucket === payload.bucket)?.jurisdiction || 'default';
                }
                const response = await fetch('/api/cloud/providers/cloudflare/storage/lifecycle', {
                    method: 'PUT',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload),
                });
                const data = await response.json();
                if (!response.ok) {
                    this.cfError = data.detail || 'Could not update R2 validation lifecycle settings.';
                    return;
                }
                this.cfNotice = applyToBucket && data.lifecycle
                    ? `Applied ${data.lifecycle.retention_days}-day validation retention rule to bucket ${data.lifecycle.bucket}.`
                    : 'Saved R2 validation retention and artifact defaults.';
                await this.loadCloudflareSettings();
            } catch {
                this.cfError = 'Unable to update R2 validation lifecycle settings.';
            } finally {
                this.cfBusy = false;
            }
        },

        async disconnectRelay() {
            if (this.cfBusy) return;
            this.cfBusy = true;
            this.cfError = '';
            this.cfNotice = '';
            try {
                const response = await fetch('/api/cloud/providers/cloudflare/relay', { method: 'DELETE' });
                const data = await response.json();
                if (!response.ok) {
                    this.cfError = data.detail || 'Could not disconnect relay.';
                    return;
                }
                this.relayHealth = null;
                this.cfNotice = 'Cloudflare relay configuration cleared.';
                await this.loadCloudflareSettings();
            } catch {
                this.cfError = 'Unable to disconnect relay.';
            } finally {
                this.cfBusy = false;
            }
        },
    };
};
