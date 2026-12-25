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

        ...window.cloudQueueStateFactory(),
        ...window.cloudQueueMethods,

        hasQueuePermission(permission) {
            const auth = this.$store.cloudAuth;
            return auth.shouldShowAdminTab || auth.currentUser?.permissions?.includes(permission);
        },
        get canManage() {
            return this.hasQueuePermission('queue.manage');
        },
        get canApprove() {
            return this.hasQueuePermission('queue.approve');
        },
        canCancelEntry(entry) {
            return this.hasQueuePermission('queue.cancel.all') ||
                (entry.user_id === this.$store.cloudAuth.currentUser?.id && this.hasQueuePermission('queue.cancel.own'));
        },
        get limitsChanged() {
            return Object.keys(this.savedSettings).some(key => this.queueSettings[key] !== this.savedSettings[key]);
        },
        entryType(entry) {
            return ['worker', 'local', 'kubeflow'].includes(entry.provider) ? 'local' : 'cloud';
        },
        visibleEntries(entries) {
            if (!entries.length) return [];
            const all = this.hasQueuePermission('queue.view.all');
            const owner = this.$store.cloudAuth.currentUser?.id;
            return entries.filter(entry => {
                if (!all && entry.user_id !== owner) return false;
                if (this.isAdmin && this.adminUserFilter.trim() && String(entry.user_id) !== this.adminUserFilter.trim()) return false;
                if (this.providerFilter && entry.provider !== this.providerFilter) return false;
                return this.typeFilter === 'all' || this.typeFilter === this.entryType(entry);
            });
        },
        get visiblePendingJobs() {
            return this.visibleEntries(this.queuePendingJobs);
        },
        get visibleBlockedJobs() {
            return this.visibleEntries(this.queueBlockedJobs);
        },

        jobs: [],
        jobSearchQuery: '',
        oldestFirst: false,
        queueView: 'all',
        mobileDetails: false,
        jobsError: false,
        selectedId: null,

        get queueRows() {
            const rows = new Map(this.jobs.map(job => [job.job_id, job]));
            if (!this.statusFilter) {
                for (const entry of [...this.visiblePendingJobs, ...this.visibleBlockedJobs]) {
                    const job = rows.get(entry.job_id);
                    rows.set(entry.job_id, {
                        ...entry, ...job, entry,
                        job_type: job?.job_type ?? this.entryType(entry),
                        status: entry.status === 'blocked' ? 'approval' : 'queued',
                    });
                }
            }
            const query = this.jobSearchQuery.trim().toLowerCase();
            const matches = Array.from(rows.values()).filter(job => !query ||
                [job.job_id, job.config_name, this.jobDisplayName(job), job.status, this.providerLabel(job)]
                    .some(value => value?.toLowerCase().includes(query)));
            return this.oldestFirst ? matches.reverse() : matches;
        },
        jobsForView(view) {
            if (view === 'all') return this.queueRows;
            return this.queueRows.filter(job => job.status === view);
        },
        get filteredJobs() {
            return this.jobsForView(this.queueView);
        },
        get selectedJob() {
            const rows = this.filteredJobs;
            return (this.selectedId && rows.find(job => job.job_id === this.selectedId)) || rows[0] || null;
        },
        get selectedProgress() {
            return this.$store.trainer.trainingRuns.find(run => run.job_id === this.selectedJob?.job_id)?.progress;
        },
        showJobs(view) {
            if (!this.leaveScheduler()) return;
            const runtimeChanged = (this.queueView === 'running') !== (view === 'running');
            this.queueView = view;
            this.selectJob(null);
            if (this.statusFilter || runtimeChanged) {
                this.statusFilter = '';
                this.loadJobs();
            }
            this.$refs.list.scrollTop = 0;
        },
        openJob(job) {
            if (!this.leaveScheduler()) return;
            this.selectJob(job);
            this.mobileDetails = true;
            this.$nextTick(() => {
                this.$refs.details.scrollTop = 0;
                if (!this.$refs.list.offsetWidth) this.$refs.back.focus();
            });
        },
        closeDetails() {
            if (this.showQueuePanel) return this.toggleQueuePanel();
            this.mobileDetails = false;
            this.$nextTick(() => this.$refs.list.querySelector('.selected')?.focus());
        },
        resetFilters() {
            this.typeFilter = 'all';
            this.providerFilter = this.statusFilter = this.jobSearchQuery = this.adminUserFilter = '';
            this.oldestFirst = false;
            this.queueView = 'all';
            this.loadJobs();
        },
        refreshJobs(silent = false) {
            return Promise.all([this.loadJobs(silent), this.refreshQueuePanel()]);
        },
        runtimeDays: 0,
        totalRuntimeHours: null,
        runtimeBySource: {},
        totalGpuHours: null,
        gpuHoursBySource: {},
        gpuHoursIncomplete: false,
        datasetHistory: null,
        datasetRequest: 0,
        loading: false,
        jobsRequest: 0,
        pageSize: 100,
        preparingClear: false,
        clearIds: [],
        clearing: false,
        get canClearHistory() {
            return this.queueView === 'all' && (this.filteredJobs.some(job => this.canDelete(job))
                || (!this.jobSearchQuery.trim() && !this.statusFilter && this.jobs.length >= this.pageSize));
        },
        canDelete(job) {
            return ['completed', 'failed', 'cancelled'].includes(job.status);
        },

        // Filters
        typeFilter: 'all',  // 'all', 'local', 'cloud'
        providerFilter: '',  // '', 'replicate', etc.
        statusFilter: '',   // '', 'running', 'pending', 'completed', 'failed'

        // Admin filters
        get isAdmin() {
            return this.$store.cloudAuth.shouldShowAdminTab;
        },
        adminUserFilter: '',  // User ID to filter by (admin only)

        // Logs modal
        logs: '',
        logsError: '',
        logsJobId: '',
        logsLoading: false,
        logSearch: '',
        logLevel: '',
        logAutoScroll: true,
        logRequest: 0,
        get filteredLogs() {
            const query = this.logSearch.toLowerCase();
            if (!query && !this.logLevel) return this.logs;
            return this.logs.split('\n').filter(line =>
                line.toLowerCase().includes(query) && line.toUpperCase().includes(this.logLevel)
            ).join('\n');
        },

        // Polling
        pollingInterval: null,
        destroyed: false,

        async init() {
            // Wait for auth before making any API calls
            const canProceed = await window.waitForAuthReady();
            if (!canProceed) {
                return;
            }

            // Load hero CTA dismissed state
            await this.loadHeroCTAState();
            await this.refreshJobs();
            if (this.destroyed) return;
            this.loaded = true;
            this.startPolling();
        },

        startPolling() {
            this.stopPolling();
            // Poll every 10 seconds for job updates
            this.pollingInterval = setInterval(() => {
                this.refreshJobs(true);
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

        async fetchJobs(params, includeRuntime) {
            params.set('limit', this.pageSize);
            if (includeRuntime) params.set('runtime_days', this.runtimeDays);
            const response = await fetch(`/api/cloud/jobs?${params}`);
            if (!response.ok) throw new Error('Failed to load filtered jobs');
            return response.json();
        },

        async loadJobs(silent = false) {
            const request = ++this.jobsRequest;
            if (!silent) {
                this.loading = true;
            }

            try {
                const params = this.jobFilters();
                const running = this.queueView === 'running';
                const activeParams = new URLSearchParams(params);
                activeParams.set('status', 'running');
                let [history, active] = await Promise.all([
                    this.fetchJobs(params, !running),
                    running ? this.fetchJobs(activeParams, true) : null,
                ]);
                if (request !== this.jobsRequest) return;

                // Running jobs can be older than the first page of history.
                if (!running && !params.has('status') && history.jobs.length === this.pageSize) {
                    active = await this.fetchJobs(activeParams, false);
                }
                if (request === this.jobsRequest) {
                    this.jobsError = false;
                    let jobs = history.jobs;
                    if (active && jobs.length === this.pageSize) {
                        const loaded = new Set(jobs.map(job => job.job_id));
                        jobs = jobs.concat(active.jobs.filter(job => !loaded.has(job.job_id)));
                    }
                    this.jobs = jobs;
                    const data = running ? active : history;
                    for (const job of this.jobs) {
                        if (job.job_type === 'cloud' && job.status === 'running') this.loadCloudProgress(job);
                    }
                    this.totalRuntimeHours = data.total_runtime_hours;
                    this.runtimeBySource = data.runtime_by_source;
                    this.totalGpuHours = data.total_gpu_hours;
                    this.gpuHoursBySource = data.gpu_hours_by_source;
                    this.gpuHoursIncomplete = data.gpu_hours_incomplete;
                }
            } catch (error) {
                if (request === this.jobsRequest) this.jobsError = true;
                if (request === this.jobsRequest && !silent) {
                    this.jobs = [];
                    this.totalRuntimeHours = null;
                    this.runtimeBySource = {};
                    this.totalGpuHours = null;
                    this.gpuHoursBySource = {};
                    this.gpuHoursIncomplete = false;
                    this.selectJob(null);
                }
                console.error('Failed to load jobs:', error);
            } finally {
                if (request === this.jobsRequest) this.loading = false;
            }
        },

        async loadCloudProgress(job) {
            try {
                const response = await fetch('/api/cloud/jobs/' + encodeURIComponent(job.job_id) + '/inline-progress');
                if (response.ok) job.inlineProgress = await response.json();
            } catch (error) {
                console.error('Failed to load cloud progress:', error);
            }
        },

        selectJob(job) {
            if (this.selectedId !== job?.job_id) {
                ++this.datasetRequest;
                this.datasetHistory = null;
            }
            this.selectedId = job?.job_id;
            if (!job) this.mobileDetails = false;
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
                const response = await fetch(`/api/cloud/jobs/${encodeURIComponent(jobId)}/cancel`, {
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
            if (this.preparingClear || this.clearing || this.queueView !== 'all') return;
            const filters = this.jobFilters().toString();
            const search = this.jobSearchQuery.trim();
            const visible = search && new Set(this.filteredJobs.map(job => job.job_id));
            this.preparingClear = true;
            try {
                const response = await fetch('/api/cloud/jobs/clearable-ids?' + filters, {cache: 'no-store'});
                if (!response.ok) throw new Error('Could not load matching jobs.');
                const eligible = await response.json();
                if (this.queueView !== 'all' || filters !== this.jobFilters().toString() || search !== this.jobSearchQuery.trim()) return;
                const ids = visible ? eligible.filter(id => visible.has(id)) : eligible;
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
            this.logSearch = '';
            this.logLevel = '';
            this.logsJobId = jobId;
            this.logs = '';
            this.logsError = '';
            this.$refs.logsModal.showModal();
            return this.refreshLogs();
        },

        async refreshLogs() {
            const request = ++this.logRequest;
            const jobId = this.logsJobId;
            this.logsLoading = true;
            this.logsError = '';
            try {
                const response = await fetch(`/api/cloud/jobs/${encodeURIComponent(jobId)}/logs`);
                if (!response.ok) {
                    throw new Error(response.statusText || String(response.status));
                }
                const data = await response.json();
                if (request === this.logRequest) {
                    this.logs = data.logs || '';
                }
            } catch (error) {
                if (request === this.logRequest) {
                    this.logs = '';
                    this.logsError = 'Failed to load logs: ' + error.message;
                }
            } finally {
                if (request === this.logRequest) {
                    this.logsLoading = false;
                    if (this.logAutoScroll && this.logs) {
                        this.$nextTick(() => {
                            const viewer = this.$refs.logViewer;
                            if (viewer) viewer.scrollTop = viewer.scrollHeight;
                        });
                    }
                }
            }
        },

        downloadLogs() {
            const logs = this.logs;
            if (!logs) return;

            const blob = new Blob([logs], { type: 'text/plain' });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `logs-${this.logsJobId}.txt`;
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
            URL.revokeObjectURL(url);
        },

        async copySnapshot(commit) {
            try {
                await window.UIHelpers.writeToClipboard(commit);
                window.showToast('Commit hash copied', 'success');
            } catch {
                window.showToast('Could not copy commit hash', 'error');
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
            return window.UIHelpers.progressPercent(run?.progress.percent ?? job.inlineProgress?.progress ?? 0);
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
            this.destroyed = true;
            this.stopPolling();
        }
    };
};
}
