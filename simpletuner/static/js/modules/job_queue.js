/**
 * Job Queue Manager - Unified view of local and cloud training jobs
 */

if (!window.jobQueueManager) {
window.jobQueueManager = function jobQueueManager() {
    return {
        // Hero CTA state (using HintMixin)
        ...(window.HintMixin?.createSingleHint({
            useApi: true,
            hintKey: 'job_queue_hero',
        }) || { heroDismissed: false, loadHeroCTAState() {}, dismissHeroCTA() {}, restoreHeroCTA() {} }),
        loaded: false,

        // State
        jobs: [],
        runtimeDays: 0,
        totalRuntimeHours: null,
        runtimeBySource: {},
        selectedJob: null,
        datasetHistory: null,
        datasetRequest: 0,
        loading: false,
        jobsRequest: 0,
        pageSize: 100,
        preparingClear: false,
        clearIds: [],
        clearing: false,
        get canClearHistory() {
            return this.jobs.some(job => this.canDelete(job)) || (!this.statusFilter && this.jobs.length === this.pageSize);
        },
        canDelete(job) {
            return ['completed', 'failed', 'cancelled'].includes(job.status);
        },

        // Filters
        typeFilter: 'all',  // 'all', 'local', 'cloud'
        providerFilter: '',  // '', 'replicate', etc.
        statusFilter: '',   // '', 'running', 'pending', 'completed', 'failed'

        // Admin filters
        isAdmin: false,
        adminUserFilter: '',  // User ID to filter by (admin only)

        // Logs modal
        logs: '',
        logsError: '',
        logsJobId: '',
        logsLoading: false,
        logsModal: null,

        // Polling
        pollingInterval: null,

        async init() {
            // Wait for auth before making any API calls
            const canProceed = await window.waitForAuthReady();
            if (!canProceed) {
                return;
            }

            // Load hero CTA dismissed state
            await this.loadHeroCTAState();
            await this.checkAdminStatus();
            await this.loadJobs();
            this.loaded = true;
            this.startPolling();
        },

        async checkAdminStatus() {
            try {
                const response = await fetch('/api/users/me');
                if (response.ok) {
                    const data = await response.json();
                    this.isAdmin = data.is_admin || false;
                }
            } catch (error) {
                console.error('Failed to check admin status:', error);
            }
        },

        startPolling() {
            this.stopPolling();
            // Poll every 10 seconds for job updates
            this.pollingInterval = setInterval(() => {
                this.loadJobs(true);  // silent refresh
            }, 10000);
        },

        stopPolling() {
            if (this.pollingInterval) {
                clearInterval(this.pollingInterval);
                this.pollingInterval = null;
            }
        },

        providerLabel(job) {
            if (job.provider !== 'worker' || !job.worker_providers?.length) return job.provider;
            const names = {vast: 'Vast.ai', replicate: 'Replicate'};
            return [...new Set(job.worker_providers)].map(key => names[key] || key).join(' + ');
        },

        executionTarget(job) {
            if (job.provider === 'worker') return { label: 'GPU worker', icon: 'fa-server' };
            if (job.provider === 'kubeflow') return { label: 'Kubeflow', icon: 'fa-cubes' };
            if (job.job_type === 'cloud') return { label: 'Cloud', icon: 'fa-cloud' };
            return { label: 'Local', icon: 'fa-desktop' };
        },

        setTypeFilter(type) {
            this.typeFilter = type;
            this.providerFilter = '';
            this.loadJobs();
        },

        jobFilters() {
            const params = new URLSearchParams();

            if (this.typeFilter !== 'all') {
                params.set('job_type', this.typeFilter);
            }
            if (this.providerFilter) {
                params.set('provider', this.providerFilter);
            }
            if (this.statusFilter) {
                params.set('status', this.statusFilter);
            }

            if (this.isAdmin && this.adminUserFilter.trim()) {
                params.set('user_id', this.adminUserFilter.trim());
            }
            return params;
        },

        async loadJobs(silent = false) {
            const request = ++this.jobsRequest;
            if (!silent) {
                this.loading = true;
            }

            try {
                const params = this.jobFilters();
                params.set('limit', this.pageSize);
                params.set('runtime_days', this.runtimeDays);
                const response = await fetch(`/api/cloud/jobs?${params}`);
                if (!response.ok) throw new Error('Failed to load filtered jobs');
                const data = await response.json();
                if (request === this.jobsRequest) {
                    this.jobs = data.jobs || [];
                    this.totalRuntimeHours = data.total_runtime_hours;
                    this.runtimeBySource = data.runtime_by_source;

                    // Update selected job if still in list
                    if (this.selectedJob) {
                        this.selectJob(this.jobs.find(j => j.job_id === this.selectedJob.job_id) || null);
                    }
                }
            } catch (error) {
                if (request === this.jobsRequest && !silent) {
                    this.jobs = [];
                    this.totalRuntimeHours = null;
                    this.runtimeBySource = {};
                    this.selectJob(null);
                }
                console.error('Failed to load jobs:', error);
            } finally {
                if (request === this.jobsRequest) this.loading = false;
            }
        },

        selectJob(job) {
            if (this.selectedJob?.job_id !== job?.job_id) {
                ++this.datasetRequest;
                this.datasetHistory = null;
            }
            this.selectedJob = job;
        },

        async toggleDatasetHistory(job) {
            const request = ++this.datasetRequest;
            if (this.datasetHistory?.jobId === job.job_id) {
                this.datasetHistory = null;
                return;
            }
            const jobId = job.job_id;
            this.datasetHistory = { jobId, loading: true, data: null, error: null };
            const isCurrent = () => request === this.datasetRequest && this.selectedJob?.job_id === jobId;
            try {
                const params = new URLSearchParams({ environment: job.config_name, job_id: jobId });
                const response = await fetch(`/api/datasets/remote-config?${params}`);
                const data = await response.json();
                if (!response.ok) throw new Error(data.detail || 'Could not load the dataset configuration.');
                if (isCurrent()) this.datasetHistory.data = data;
            } catch (error) {
                if (isCurrent()) this.datasetHistory.error = error.message;
            } finally {
                if (isCurrent()) this.datasetHistory.loading = false;
            }
        },

        async cancelJob(jobId) {
            if (!confirm('Are you sure you want to cancel this job?')) {
                return;
            }

            try {
                const response = await fetch(`/api/cloud/jobs/${jobId}/cancel`, {
                    method: 'POST'
                });
                if (response.ok) {
                    await this.loadJobs();
                    window.Alpine?.store('trainer')?.refreshManualTargets();
                    if (window.showToast) {
                        window.showToast('Job cancelled', 'success');
                    }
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

        async openClearDialog() {
            if (this.preparingClear || this.clearing) return;
            const filters = this.jobFilters().toString();
            this.preparingClear = true;
            try {
                const response = await fetch('/api/cloud/jobs/clearable-ids?' + filters, {cache: 'no-store'});
                if (!response.ok) throw new Error('Could not load matching jobs.');
                const ids = await response.json();
                if (filters !== this.jobFilters().toString()) return;
                if (!ids.length) {
                    window.showToast?.('No finished jobs to clear for these filters.', 'info');
                    return;
                }
                this.clearIds = ids;
                this.$refs.clearDialog.showModal();
            } catch (error) {
                window.showToast?.(error.message, 'error');
            } finally {
                this.preparingClear = false;
            }
        },

        async clearVisibleJobs() {
            if (this.clearing || !this.clearIds.length) return;
            this.clearing = true;
            const ids = this.clearIds;
            let cleared = 0;
            let firstError;
            const batchSize = 200;
            try {
                for (let offset = 0; offset < ids.length; offset += batchSize) {
                    const response = await fetch('/api/cloud/jobs/clear-history', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify(ids.slice(offset, offset + batchSize)),
                    });
                    if (!response.ok) throw new Error('Could not finish clearing the queue. Refresh and retry.');
                    const result = await response.json();
                    cleared += result.cleared;
                    firstError ||= result.error;
                }
            } catch (error) {
                firstError ||= error.message;
            } finally {
                await this.loadJobs();
                const result = `Cleared ${cleared} of ${ids.length} jobs.`;
                window.showToast?.(firstError ? `${result} ${firstError}` : result, firstError ? 'error' : 'success');
                this.clearing = false;
                this.$refs.clearDialog.close();
            }
        },

        async deleteJob(jobId) {
            if (!confirm('Are you sure you want to delete this job from history?')) return;
            try {
                const response = await fetch('/api/cloud/jobs/' + encodeURIComponent(jobId), {method: 'DELETE'});
                if (!response.ok && response.status !== 404) {
                    const data = await response.json();
                    throw new Error(data.detail || 'Failed to delete job');
                }
                await this.loadJobs();
                window.showToast?.('Job deleted', 'success');
            } catch (error) {
                window.showToast?.(error.message, 'error');
            }
        },

        async viewLogs(jobId) {
            this.logsJobId = jobId;
            this.logs = '';
            this.logsError = '';
            this.logsLoading = true;

            // Show modal
            if (!this.logsModal) {
                const modalEl = this.$refs.logsModal;
                if (modalEl) {
                    this.logsModal = new bootstrap.Modal(modalEl);
                }
            }
            if (this.logsModal) {
                this.logsModal.show();
            }

            try {
                const response = await fetch(`/api/cloud/jobs/${jobId}/logs`);
                if (!response.ok) {
                    throw new Error(response.statusText || String(response.status));
                }
                const data = await response.json();
                if (this.logsJobId === jobId) {
                    this.logs = data.logs || '';
                }
            } catch (error) {
                if (this.logsJobId === jobId) {
                    this.logsError = 'Failed to load logs: ' + error.message;
                }
            } finally {
                if (this.logsJobId === jobId) {
                    this.logsLoading = false;
                }
            }
        },

        async copyLogs() {
            if (this.logsLoading || !this.logs) return;
            try {
                await window.UIHelpers.writeToClipboard(this.logs);
                window.showToast('Job logs copied', 'success');
            } catch {
                window.showToast('Could not copy job logs. Select the text and copy it manually.', 'error');
            }
        },

        displayStatus(status) {
            return status === 'starting' ? 'pending' : status;
        },

        trainingPercent(job) {
            if (job.status === 'completed') return 100;
            if (!['running', 'starting'].includes(job.status)) return 0;
            const run = window.Alpine.store('trainer').trainingRuns.find(run => run.job_id === job.job_id);
            const percent = Math.min(100, Math.max(0, run?.progress.percent ?? 0));
            return Math.round(percent * 100) / 100;
        },

        statusIcon(status) {
            const icons = {
                'pending': 'fa-clock',
                'queued': 'fa-list',
                'uploading': 'fa-upload',
                'running': 'fa-play',
                'completed': 'fa-check',
                'failed': 'fa-times',
                'cancelled': 'fa-ban'
            };
            return icons[this.displayStatus(status)] || 'fa-question';
        },

        // Format relative date - delegates to UIHelpers
        formatDate(dateStr) {
            return window.UIHelpers?.formatRelativeTime(dateStr, { fallback: dateStr }) || dateStr;
        },

        // Format full date/time - delegates to UIHelpers
        formatDateTime(dateStr) {
            return window.UIHelpers?.formatDateTime(dateStr, { fallback: dateStr }) || dateStr;
        },

        get elapsedBeforeStart() {
            const job = this.selectedJob;
            if (job?.provider !== 'replicate' || job.started_at || !job.created_at || !job.completed_at) return null;
            const elapsed = (Date.parse(job.completed_at) - Date.parse(job.created_at)) / 1000;
            return Number.isFinite(elapsed) && elapsed >= 0 ? elapsed : null;
        },

        // Format duration in seconds to human readable
        formatDuration(seconds) {
            if (seconds == null || seconds < 0) return '';

            const hours = Math.floor(seconds / 3600);
            const minutes = Math.floor((seconds % 3600) / 60);
            const secs = Math.floor(seconds % 60);

            if (hours > 0) {
                return `${hours}h ${minutes}m ${secs}s`;
            } else if (minutes > 0) {
                return `${minutes}m ${secs}s`;
            } else {
                return `${secs}s`;
            }
        },

        // Cleanup on destroy
        destroy() {
            this.stopPolling();
        }
    };
};
}
