/**
 * Job Queue - scheduling and approvals
 *
 * Handles queue stats, concurrency settings, and queue admin operations.
 */

window.cloudQueueMethods = {
    jobDisplayName(job) {
        const metadata = job.metadata || {};
        const config = metadata.runtime_config || {};
        const project = metadata.tracker_project_name || config['--tracker_project_name'] || config.tracker_project_name;
        const run = metadata.tracker_run_name || config['--tracker_run_name'] || config.tracker_run_name ||
            metadata.run_name || job.config_name || job.job_id.substring(0, 8);
        return project ? `${project} / ${run}` : run;
    },

    formatWaitTime(seconds) {
        return window.UIHelpers?.formatWaitTime(seconds) || 'N/A';
    },

    getJobWaitTime(job) {
        if (!job.queued_at) return 'N/A';
        const queuedAt = new Date(job.queued_at).getTime();
        const now = Date.now();
        const seconds = (now - queuedAt) / 1000;
        return this.formatWaitTime(seconds);
    },

    async fetchPollingStatus() {
        if (this.pollingStatus.loading) return;
        this.pollingStatus.loading = true;
        try {
            const response = await fetch('/api/cloud/polling/status');
            if (!response.ok) throw new Error('Failed to load cloud polling status');
            const data = await response.json();
            this.pollingStatus.active = data.is_active;
            this.pollingStatus.preference = data.preference;
        } catch (error) {
            window.showToast?.(error.message, 'error');
        } finally {
            this.pollingStatus.loading = false;
        }
    },

    async togglePolling() {
        const current = this.pollingStatus.preference;
        const newValue = !(current ?? this.pollingStatus.active);

        this.pollingStatus.loading = true;
        try {
            const response = await fetch('/api/cloud/polling/setting', {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ enabled: newValue }),
            });

            if (response.ok) {
                const data = await response.json();
                this.pollingStatus.active = data.is_active;
                this.pollingStatus.preference = data.enabled;

                if (window.showToast) {
                    const statusMsg = data.is_active ? 'active' : 'inactive';
                    window.showToast(`Background polling is now ${statusMsg}`, 'success');
                }
            } else {
                if (window.showToast) window.showToast('Failed to update polling setting', 'error');
            }
        } catch (error) {
            console.error('Failed to toggle polling:', error);
            if (window.showToast) window.showToast('Failed to toggle polling', 'error');
        } finally {
            this.pollingStatus.loading = false;
        }
    },

    async syncJobs() {
        if (this.syncing) return;
        this.syncing = true;
        try {
            const response = await fetch('/api/cloud/jobs/sync', {method: 'POST'});
            if (!response.ok) throw new Error('Failed to sync Replicate jobs');
            const data = await response.json();
            window.showToast?.(data.message, 'success');
            await this.loadJobs();
        } catch (error) {
            window.showToast?.(error.message, 'error');
        } finally {
            this.syncing = false;
        }
    },

    async continueJob(job) {
        const trainer = Alpine.store('trainer');
        if (trainer.continuingJob || job.job_type !== 'local' || job.status !== 'failed') return;
        trainer.continuingJob = job.job_id;
        try {
            const switched = await trainer.switchEnvironment(job.metadata?.env_name || job.config_name);
            if (!switched) return;
            trainer.switchTab('basic');
            await htmx.ajax('GET', '/web/trainer/tabs/basic', { target: '#tab-content', swap: 'innerHTML' });
            await Alpine.nextTick();
            document.getElementById('runBtn').click();
        } catch (error) {
            console.error('Failed to continue job:', error);
            window.showToast('Failed to continue job', 'error');
        } finally {
            trainer.continuingJob = null;
        }
    },

    toggleQueuePanel() {
        if (this.showQueuePanel) {
            if (!this.leaveScheduler()) return;
            this.$nextTick(() => this.$refs.queueToggle.focus());
            return;
        }
        this.showQueuePanel = true;
        this.schedulerTab = 'limits';
        this.mobileDetails = true;
        this.fetchPollingStatus();
        this.$nextTick(() => this.$refs.limits.focus());
    },

    leaveScheduler() {
        if (!this.showQueuePanel) return true;
        if (this.savingQueueSettings || (this.limitsChanged && !confirm('Discard unsaved scheduling limits?'))) return false;
        this.queueSettings = {...this.savedSettings};
        this.showQueuePanel = false;
        this.mobileDetails = false;
        return true;
    },

    refreshQueuePanel() {
        const requests = [this.loadQueueEntries('pending'), this.loadQueueEntries('blocked')];
        if (this.canManage || this.hasQueuePermission('queue.view')) requests.push(this.refreshQueueStats());
        return Promise.all(requests);
    },

    setLimits(data) {
        this.savedSettings = {
            max_concurrent: data.max_concurrent,
            user_max_concurrent: data.user_max_concurrent,
            team_max_concurrent: data.team_max_concurrent,
            enable_fair_share: data.enable_fair_share,
        };
        this.queueSettings = {...this.savedSettings};
    },

    async refreshQueueStats() {
        const request = ++this.statsRequest;
        this.loadingQueueStats = true;
        try {
            const response = await fetch('/api/queue/stats');
            if (!response.ok) throw new Error('Failed to load scheduler statistics');
            const data = await response.json();
            if (request !== this.statsRequest) return;
            this.queueStats = data;
            if (!this.limitsChanged && !this.savingQueueSettings) this.setLimits(data);
            this.queueErrors.stats = false;
        } catch (error) {
            if (request === this.statsRequest) this.queueErrors.stats = true;
        } finally {
            if (request === this.statsRequest) this.loadingQueueStats = false;
        }
    },

    async loadQueueEntries(status) {
        const request = ++this.queueRequests[status];
        const entries = [];
        const limit = 200;
        try {
            while (!this.destroyed) {
                const response = await fetch(`/api/queue?status=${status}&limit=${limit}&offset=${entries.length}`);
                if (!response.ok) throw new Error('Failed to load queue entries');
                const page = await response.json();
                if (request !== this.queueRequests[status] || this.destroyed) return;
                entries.push(...page.entries);
                if (page.entries.length < limit) break;
            }
            if (status === 'pending') this.queuePendingJobs = entries;
            else this.queueBlockedJobs = entries.filter(job => job.status === 'blocked' && job.requires_approval);
            this.queueErrors[status] = false;
        } catch (error) {
            if (request === this.queueRequests[status]) this.queueErrors[status] = true;
        }
    },

    async updateConcurrencyLimits() {
        if (!this.canManage || this.savingQueueSettings || !this.limitsChanged) return;
        this.savingQueueSettings = true;
        try {
            const response = await fetch('/api/queue/concurrency', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(this.queueSettings),
            });

            if (response.ok) {
                const data = await response.json();
                ++this.statsRequest;
                this.loadingQueueStats = false;
                this.setLimits(data);
                Object.assign(this.queueStats, this.savedSettings);
                if (window.showToast) {
                    window.showToast('Queue settings updated', 'success');
                }
            } else {
                const data = await response.json();
                if (window.showToast) {
                    window.showToast(data.detail || 'Failed to update settings', 'error');
                }
            }
        } catch (error) {
            console.error('Failed to update concurrency:', error);
            if (window.showToast) {
                window.showToast('Failed to update settings', 'error');
            }
        } finally {
            this.savingQueueSettings = false;
        }
    },

    async processQueue() {
        if (this.processingQueue || !confirm('Dispatch eligible jobs now? Cloud jobs may incur charges.')) return;
        this.processingQueue = true;
        try {
            const response = await fetch('/api/queue/process', { method: 'POST' });
            if (response.ok) {
                const data = await response.json();
                if (window.showToast) {
                    window.showToast(`Dispatched ${data.dispatched} job(s)`, 'success');
                }
                await Promise.all([this.refreshQueuePanel(), this.loadJobs()]);
            } else {
                const data = await response.json();
                if (window.showToast) {
                    window.showToast(data.detail || 'Failed to process queue', 'error');
                }
            }
        } catch (error) {
            console.error('Failed to process queue:', error);
            if (window.showToast) {
                window.showToast('Failed to process queue', 'error');
            }
        } finally {
            this.processingQueue = false;
        }
    },

    async cleanupQueue() {
        if (this.cleaningQueue || !Number.isInteger(this.cleanupDays) || this.cleanupDays < 1 || this.cleanupDays > 365) return;

        this.cleaningQueue = true;
        try {
            const response = await fetch(`/api/queue/cleanup?days=${this.cleanupDays}`, {
                method: 'POST',
            });
            if (response.ok) {
                const data = await response.json();
                this.lastCleanupResult = data;
                this.$refs.cleanup.close();
                await this.refreshQueuePanel();
                if (window.showToast) {
                    window.showToast(`Cleaned up ${data.deleted} entries`, 'success');
                }
            } else {
                if (window.showToast) {
                    window.showToast('Failed to cleanup queue', 'error');
                }
            }
        } catch (error) {
            console.error('Failed to cleanup queue:', error);
            if (window.showToast) {
                window.showToast('Failed to cleanup queue', 'error');
            }
        } finally {
            this.cleaningQueue = false;
        }
    },

    async cancelQueuedJob(jobId) {
        if (!confirm('Cancel this queued job?')) return;
        try {
            const response = await fetch(`/api/queue/${encodeURIComponent(jobId)}/cancel`, { method: 'POST' });
            if (response.ok) {
                if (window.showToast) {
                    window.showToast('Job cancelled', 'success');
                }
                await Promise.all([this.refreshQueuePanel(), this.loadJobs()]);
            } else {
                const data = await response.json();
                if (window.showToast) {
                    window.showToast(data.detail || 'Failed to cancel job', 'error');
                }
            }
        } catch (error) {
            console.error('Failed to cancel job:', error);
            if (window.showToast) {
                window.showToast('Failed to cancel job', 'error');
            }
        }
    },

    openApprovalModal(action, job) {
        this.approvalModal = {action, job, reason: '', processing: false};
        this.$nextTick(() => this.$refs.approvalDialog.showModal());
    },

    async submitApprovalAction() {
        const modal = this.approvalModal;
        if (!this.canApprove || !modal.job || modal.processing) return;
        const reason = modal.reason.trim();
        if (modal.action === 'reject' && !reason) return;

        modal.processing = true;
        const query = modal.action === 'reject' ? '?reason=' + encodeURIComponent(reason) : '';
        const url = '/api/queue/' + encodeURIComponent(modal.job.job_id) + '/' + modal.action + query;
        try {
            const response = await fetch(url, {method: 'POST'});
            const data = await response.json();
            if (!response.ok) throw new Error(data.detail || 'Failed to review job');
            this.$refs.approvalDialog.close();
            this.selectJob(null);
            window.showToast?.(modal.action === 'approve' ? 'Job approved' : 'Job rejected', 'success');
            await Promise.all([this.refreshQueuePanel(), this.loadJobs()]);
        } catch (error) {
            window.showToast?.(error.message, 'error');
        } finally {
            modal.processing = false;
        }
    },
};
