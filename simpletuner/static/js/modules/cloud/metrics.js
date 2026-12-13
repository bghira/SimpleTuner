/**
 * Cloud Dashboard - Metrics Module
 *
 * Handles metrics loading, period selection, and billing refresh.
 */

window.cloudMetricsMethods = {
    async loadMetrics() {
        const provider = this.workerMarketplace || this.activeProvider;
        const days = this.metricsPeriod;
        const request = ++this.metricsRequest;
        this.metricsLoading = true;
        if (this.metricsProvider !== provider || this.metrics.period_days !== days) this.metricsProvider = null;

        try {
            const params = new URLSearchParams({days, provider});
            const response = await fetch(`/api/metrics?${params}`);
            if (!response.ok) throw new Error('Could not read provider metrics');
            const data = await response.json();
            if (request !== this.metricsRequest) return;
            this.metrics = data;
            this.metricsProvider = provider;
        } catch (error) {
            if (request !== this.metricsRequest) return;
            this.metricsProvider = null;
            console.error('Failed to load metrics:', error);
        } finally {
            if (request === this.metricsRequest) this.metricsLoading = false;
        }
    },

    setMetricsPeriod(days) {
        this.metricsPeriod = days;
        this.loadMetrics();
    },

    async refreshBilling() {
        if (this.billingState.loading) return;
        this.billingState.loading = true;
        this.billingState.error = null;
        try {
            const response = await fetch('/api/cloud/billing/refresh', { method: 'POST' });
            if (response.ok) {
                const data = await response.json();
                if (data.credit_balance !== undefined) {
                    this.metrics.credit_balance = data.credit_balance;
                }
                this.billingState.fetched = true;
                if (window.showToast) {
                    window.showToast('Billing info refreshed', 'success');
                }
            } else {
                this.billingState.error = 'Failed to refresh billing';
            }
        } catch (error) {
            console.error('Failed to refresh billing:', error);
            this.billingState.error = 'Network error';
        } finally {
            this.billingState.loading = false;
        }
    },

    replicateCallbackUrl(origin) {
        const base = origin.replace(/\/$/, '');
        const url = new URL(base);
        if (!url.search && !url.hash && ['/', '/api/cloud/webhook/replicate', '/api/webhooks/replicate', '/api/webhooks/replicate/prediction'].includes(url.pathname)) {
            return url.origin + '/api/webhooks/replicate/prediction';
        }
        return base;
    },

    async saveWebhookConfig(url = this.webhookUrl) {
        this.configSaving = true;
        const webhookUrl = typeof url === 'string' ? url.trim() : '';
        try {
            const response = await fetch('/api/cloud/providers/replicate/config', {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ webhook_url: webhookUrl }),
            });

            let data = {};
            try {
                data = await response.json();
            } catch (_) {}

            if (!response.ok) {
                throw new Error(data.detail || 'Failed to save webhook config');
            }

            const savedUrl = (data.config && data.config.webhook_url) || data.webhook_url || webhookUrl || '';
            this.webhookTestResult = null;
            this.savedWebhookUrl = savedUrl;
            this.webhookUrl = savedUrl;
            if (this.publishingStatus) {
                this.publishingStatus.local_upload_available = savedUrl.length > 0;
                if (!savedUrl) {
                    this.publishingStatus.local_upload_dir = null;
                }
            }

            if (window.showToast) {
                window.showToast('Webhook configuration saved', 'success');
            }
            return true;
        } catch (error) {
            if (window.showToast) {
                window.showToast(error.message || 'Failed to save webhook config', 'error');
            }
            return false;
        } finally {
            this.configSaving = false;
        }
    },

    async requestWebhookCheck(external = false) {
        const endpoint = external ? 'test-webhook-external' : 'test-webhook';
        const response = await fetch('/api/cloud/providers/replicate/' + endpoint, { method: 'POST' });
        const result = await response.json();
        if (!response.ok) throw new Error(result.detail || 'Webhook check failed');
        return result;
    },

    async testWebhook(external = false) {
        if (!this.savedWebhookUrl || this.webhookTesting || this.configSaving) return;
        this.webhookTesting = true;
        this.webhookTestMode = external ? 'external' : 'internal';
        this.webhookTestResult = null;
        try {
            this.webhookTestResult = await this.requestWebhookCheck(external);
        } catch (error) {
            this.webhookTestResult = { success: false, error: error.message };
        } finally {
            this.webhookTesting = false;
        }
    },
};
