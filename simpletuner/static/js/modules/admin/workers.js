/**
 * Admin Panel - Workers Management Module
 *
 * Handles GPU worker CRUD, status monitoring, and token management.
 */

async function fetchVastWorkerImage(workerId) {
    const url = '/api/cloud/providers/vast/workers/' + encodeURIComponent(workerId) + '/image';
    let response, data;
    try {
        response = await fetch(url, {cache: 'no-store'});
        data = await response.json();
    } catch {
        throw new Error('Could not load Docker image versions. Check your connection and try again.');
    }
    if (!response.ok) {
        throw new Error(window.UIHelpers.extractErrorMessage(data, 'Could not load Docker image versions.'));
    }
    return {
        url, instanceId: data.instance_id, current: data.current, selected: data.current,
        currentVariant: data.current_variant, variant: data.current_variant,
        tags: [...new Set([...data.tags, data.current])],
        missing: !!data.missing, blocked: data.blocked, connectionError: data.connection_error,
    };
}

async function confirmVastImageUpdate(name, image) {
    const repair = !!image.connectionError;
    const body = {current: image.current, tag: image.selected};
    if (image.variant === 'devel' || image.currentVariant === 'devel') {
        Object.assign(body, {variant: image.variant, current_variant: image.currentVariant});
    }
    if (image.missing) {
        body.previous_instance_id = image.instanceId;
    } else {
        const target = (image.variant === 'devel' ? 'Development ' : 'Standard ') + image.selected;
        const action = repair
            ? `Repair ${name} using ${target} and replace its worker token?`
            : `Rebuild ${name} using ${target}?`;
        if (!confirm(`${action} Vast.ai will recreate container #${image.instanceId} and erase files outside attached volumes. Back up your files first.`)) return false;
        Object.assign(body, {repair, recycle_instance_id: image.instanceId});
    }
    let failure;
    try {
        const response = await fetch(image.url, {
            method: image.missing ? 'PATCH' : 'PUT',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(body),
        });
        if (response.ok) return true;
        failure = await response.json();
    } catch {
        throw new Error('Could not confirm the image update. Reload versions before retrying.');
    }
    throw new Error(window.UIHelpers.extractErrorMessage(failure, 'Could not update the Docker image.'));
}

window.vastWorkerVolumes = function(form) {
    const worker = form.worker;
    const path = '/api/cloud/providers/vast/workers/' + encodeURIComponent(worker.worker_id);
    const managed = worker.can_manage_vast_image;

    async function request(endpoint, method = 'GET', body) {
        const response = await fetch(path + endpoint, {
            method, cache: 'no-store', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(body),
        });
        const data = await response.json();
        if (!response.ok) throw new Error(window.UIHelpers.extractErrorMessage(data, 'Could not manage Vast.ai storage.'));
        return data;
    }

    return {
        name: '', size: '60', persist: false, busy: false, message: '', error: '',
        inventory: null, offers: [],

        get valid() {
            return /^[a-zA-Z0-9_]{1,64}$/.test(this.name) && /^[1-9]\d*$/.test(this.size) && Number.isSafeInteger(Number(this.size));
        },

        rate(volume) {
            const hourly = volume.usd_per_hour;
            return '$' + hourly.toFixed(6) + '/hr · ~$' + (hourly * 720).toFixed(2) + ' for 30 days';
        },

        async run(action, writing = false) {
            if (this.busy || form.saving) return;
            this.busy = true;
            if (writing) form.saving = true;
            this.message = this.error = '';
            this.offers = [];
            try {
                await action();
            } catch (error) {
                this.error = error.message;
            } finally {
                if (writing) form.saving = false;
                this.busy = false;
            }
        },

        refresh() {
            return this.run(async () => {
                this.inventory = await request('/volumes');
            });
        },

        search() {
            if (!this.valid) return;
            return this.run(async () => {
                const result = await request('/volume-offers?size_gb=' + this.size);
                this.offers = result.offers;
                if (!this.offers.length) this.message = 'No offers for this size on this machine.';
            });
        },

        schedule(id) {
            return this.run(async () => {
                const result = await request('/volumes', 'PUT', {volume_id: id, volume_data: !!id && this.persist});
                this.inventory.next_volume = result.next_volume;
                this.persist = false;
            }, true);
        },

        rent(offer) {
            if (!this.valid || !this.offers.includes(offer)) return;
            const next = managed ? ' This replaces any pending volume choice for the next rental.' : '';
            if (!confirm(`Rent ${this.size} GB on machine #${worker.labels.vast_machine} for ${this.rate(offer)}? Vast.ai starts billing now and continues until you delete the volume.${next}`)) return;
            return this.run(async () => {
                this.message = 'Check Vast.ai volumes before retrying if the rental cannot be confirmed.';
                const created = await request('/volumes', 'POST', {
                    name: this.name, size_gb: Number(this.size), offer_id: offer.id,
                    max_usd_per_hour: offer.usd_per_hour, volume_data: this.persist,
                });
                this.name = '';
                this.persist = false;
                this.message = `Rented volume #${created.volume_id}. ` + (created.cost_limit_warning || '');
                if (managed && !created.scheduled) {
                    this.message += ' Worker settings changed. Select the volume again to use it on the next rental.';
                }
                this.inventory = await request('/volumes');
            }, true);
        },
    };
};

window.vastRetryDialog = function() {
    return {
        button: null,
        interval: 5,
        limit: 'minutes',
        minutes: 60,
        attempts: 3,
        busy: false,
        error: '',
        open(button) {
            this.button = button;
            this.error = '';
            this.$refs.dialog.showModal();
        },
        async queue() {
            if (this.busy) return;
            this.busy = true;
            this.error = '';
            const notice = this.button.closest('.alert');
            try {
                const response = await ApiClient.fetch('/api/training/vast-retry/' + encodeURIComponent(this.button.dataset.job), {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        interval_minutes: this.interval,
                        limit: this.limit,
                        value: this.limit === 'minutes' ? this.minutes : this.attempts,
                    }),
                }, {forceApi: true});
                if (!response.ok) {
                    this.error = window.UIHelpers.extractErrorMessage(await response.json(), 'Could not queue this launch.');
                    return;
                }
                const html = await response.text();
                this.$refs.dialog.close();
                notice.outerHTML = html;
                this.$store.trainer.refreshManualTargets();
            } catch {
                this.error = 'Could not confirm the retry schedule. Check the Job Queue before retrying.';
            } finally {
                this.busy = false;
            }
        },
    };
};

window.approveVastReplacement = async function(button) {
    if (button.disabled) return;
    const notice = button.closest('.alert');
    const status = button.closest('[data-vast-replacement]').querySelector('[role="status"]');
    button.disabled = true;
    status.textContent = 'Checking rates and starting worker…';
    const url = '/api/training/vast-replacement/' + encodeURIComponent(button.dataset.job) + '/' + encodeURIComponent(button.dataset.quote);
    try {
        const response = await fetch(url, {method: 'POST'});
        if (!response.ok) {
            status.textContent = window.UIHelpers.extractErrorMessage(await response.json(), 'Could not approve this quote.');
            button.disabled = false;
            return;
        }
        notice.outerHTML = await response.text();
        window.Alpine.store('trainer').refreshManualTargets();
    } catch {
        status.textContent = 'Could not confirm the launch. Check the job status before retrying.';
    }
};

window.repairVastWorker = async function(button) {
    if (button.disabled) return;
    const notice = button.closest('.alert');
    const action = button.closest('[data-vast-repair]');
    const status = action.querySelector('[role="status"]');
    button.disabled = true;
    status.textContent = 'Checking worker settings…';
    try {
        const image = await fetchVastWorkerImage(button.dataset.workerId);
        if (!notice.isConnected) return;
        if (image.missing) {
            status.textContent = 'This Vast.ai instance no longer exists. Submit the job again to request a replacement.';
            return;
        }
        if (image.blocked) {
            status.textContent = image.blocked;
            return;
        }
        if (image.connectionError) {
            status.textContent = '';
            const pending = confirmVastImageUpdate(button.dataset.workerName, image);
            status.textContent = 'Repairing worker…';
            if (!await pending) {
                status.textContent = '';
                return;
            }
        }
        notice.classList.replace('alert-danger', 'alert-success');
        notice.querySelector('span').textContent = image.connectionError
            ? 'Vast.ai accepted the rebuild. Submit the job again once the instance is ready.'
            : 'Worker connection settings are already current. Submit the job again when ready.';
        action.remove();
    } catch (error) {
        status.textContent = error.message;
    } finally {
        button.disabled = false;
    }
};

window.adminWorkerMethods = {
    async loadWorkers() {
        this.workersLoading = true;
        try {
            const response = await fetch('/api/admin/workers');
            if (response.ok) {
                const data = await response.json();
                const now = Date.now();
                this.workers = data.workers || [];
                this.workerUptimeLoadedAt = now;
                this.workerUptimeTick = now;
                this.updateWorkerStats();
                await this.loadWorkerCosts();
            } else {
                console.error('Failed to load workers:', response.statusText);
                if (window.showToast) window.showToast('Failed to load workers', 'error');
            }
        } catch (error) {
            console.error('Failed to load workers:', error);
            if (window.showToast) window.showToast('Failed to load workers', 'error');
        } finally {
            this.workersLoading = false;
        }
    },

    updateWorkerStats() {
        this.workerStats = {
            total: this.workers.length,
            idle: this.workers.filter(w => w.status === 'idle').length,
            busy: this.workers.filter(w => w.status === 'busy').length,
            starting: this.workers.filter(w => w.status === 'starting').length,
            offline: this.workers.filter(w => w.status === 'offline').length,
        };
    },

    getWorkerStatusBadgeClass(status) {
        const classes = {
            'idle': 'bg-success',
            'busy': 'bg-info',
            'offline': 'bg-secondary',
            'connecting': 'bg-warning',
            'starting': 'text-bg-warning',
            'stopping': 'text-bg-warning',
            'draining': 'bg-warning',
        };
        return classes[status] || 'bg-secondary';
    },

    getWorkerCodeLabel(worker) {
        if (!worker.connected) {
            if (worker.code_status === 'outdated') return 'Last reported: needs update';
            return worker.worker_code ? `Last reported: ${worker.worker_code}` : 'Code not reported';
        }
        switch (worker.code_status) {
            case 'outdated': return 'Needs update';
            case 'current': return 'Up to date';
            case 'different': return 'Different build';
            default: return 'Code status unknown';
        }
    },

    getWorkerCodeDetails(worker) {
        const details = [];
        if (!worker.connected) {
            details.push('The worker is disconnected. Its current code cannot be checked.');
        }
        details.push(`Worker code: ${worker.worker_code || 'not reported'}. Orchestrator code: ${worker.orchestrator_code || 'unknown'}.`);
        if (worker.code_status === 'outdated') {
            details.push('Update the worker install to match the orchestrator version or revision and restart the worker when idle.');
        }
        return details.join(' ');
    },

    formatWorkerTimeAgo(timestamp) {
        if (!timestamp) return 'Never';
        const date = new Date(timestamp);
        const now = new Date();
        const seconds = Math.floor((now - date) / 1000);

        if (seconds < 60) return 'Just now';
        if (seconds < 3600) return Math.floor(seconds / 60) + 'm ago';
        if (seconds < 86400) return Math.floor(seconds / 3600) + 'h ago';
        return Math.floor(seconds / 86400) + 'd ago';
    },

    formatDurationClock(totalSeconds) {
        const seconds = Number.isFinite(totalSeconds) ? Math.max(0, Math.floor(totalSeconds)) : null;
        if (seconds === null) {
            return '--:--:--';
        }
        const days = Math.floor(seconds / 86400);
        const hours = Math.floor((seconds % 86400) / 3600);
        const minutes = Math.floor((seconds % 3600) / 60);
        const secs = seconds % 60;
        const timePart = [
            String(hours).padStart(2, '0'),
            String(minutes).padStart(2, '0'),
            String(secs).padStart(2, '0'),
        ].join(':');
        return days > 0 ? `${days}d ${timePart}` : timePart;
    },

    formatWorkerUptime(worker, seconds) {
        if (!worker || !worker.connected || !Number.isFinite(seconds)) {
            return '--';
        }
        let deltaSeconds = 0;
        if (Number.isFinite(this.workerUptimeLoadedAt) && Number.isFinite(this.workerUptimeTick)) {
            deltaSeconds = (this.workerUptimeTick - this.workerUptimeLoadedAt) / 1000;
        }
        return this.formatDurationClock(seconds + deltaSeconds);
    },

    parseWorkerLabels(str) {
        if (!str) return {};
        const labels = {};
        str.split(',').forEach(pair => {
            const [key, value] = pair.split('=').map(s => s.trim());
            if (key && value) labels[key] = value;
        });
        return labels;
    },

    showAddWorkerModal() {
        this.workerForm = {
            output: '',
            name: '',
            worker_type: 'persistent',
            transport: 'inherit',
            labels_str: '',
        };
        this.workerFormOpen = true;
    },

    async createWorker() {
        if (!this.workerForm.name) return;

        this.saving = true;
        this.error = null;
        try {
            const response = await fetch('/api/admin/workers', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    name: this.workerForm.name,
                    output_destination: this.workerForm.output || undefined,
                    worker_type: this.workerForm.worker_type,
                    transport: this.workerForm.transport || 'inherit',
                    labels: this.parseWorkerLabels(this.workerForm.labels_str),
                }),
            });

            if (response.ok) {
                const data = await response.json();

                // Show token modal
                this.workerToken = data.token;
                this.workerConnectionCommand = data.connection_command || `# Configure your worker with token: ${data.token}`;
                this.workerFormOpen = false;
                this.workerTokenModalOpen = true;

                if (window.showToast) {
                    window.showToast('Worker created successfully', 'success');
                }

                // Refresh list
                await this.loadWorkers();
            } else {
                const data = await response.json();
                this.error = window.UIHelpers?.extractErrorMessage(data, 'Failed to create worker') || 'Failed to create worker';
                if (window.showToast) window.showToast(this.error, 'error');
            }
        } catch (error) {
            console.error('Failed to create worker:', error);
            this.error = 'Network error';
            if (window.showToast) window.showToast('Failed to create worker', 'error');
        } finally {
            this.saving = false;
        }
    },

    costs: {},
    deletingInstance: null,
    async loadWorkerCosts() {
        const workers = this.workers;
        if (!workers.some(worker => worker.provider)) {
            this.costs = {};
            return;
        }
        let costs = {};
        try {
            const response = await fetch('/api/admin/workers/costs', {cache: 'no-store'});
            if (response.ok) costs = await response.json();
        } catch {
            // Rates refresh independently of worker health.
        }
        if (this.workers === workers) this.costs = costs;
    },

    canDeleteInstance(worker) {
        const cost = this.costs[worker.worker_id];
        return !!cost?.can_delete && !worker.connected && !worker.current_job_id &&
            (!worker.labels?.vast_instance || cost.resource_id === worker.labels.vast_instance);
    },

    async deleteStoppedInstance(worker) {
        const cost = this.costs[worker.worker_id];
        const form = this.workerConfig;
        if (!this.canDeleteInstance(worker) || this.deletingInstance || form?.saving) return;
        if (!confirm(`Delete instance #${cost.resource_id} for ${worker.name}? Its disk and all files on it will be permanently erased. The worker stays registered. Attached volumes are kept and billed separately.`)) return;
        this.deletingInstance = worker.worker_id;
        if (form) form.saving = true;
        let message;
        try {
            const url = '/api/admin/workers/' + encodeURIComponent(worker.worker_id) + '/instances/' + encodeURIComponent(cost.resource_id);
            const response = await fetch(url, {method: 'DELETE'});
            if (response.ok) {
                message = 'Deletion requested. The worker is still registered.';
                if (form) {
                    form.deleted = true;
                    if (worker.can_manage_vast_image) await this.loadVastWorkerImage();
                }
            } else {
                message = window.UIHelpers.extractErrorMessage(await response.json(), 'Could not delete the instance.');
            }
        } catch {
            message = 'Could not confirm deletion. Check the provider status before retrying.';
        } finally {
            if (form) {
                form.rentalMessage = message;
                form.saving = false;
            }
            if (this.expandedWorker === worker.worker_id) this.rentalMessage = message;
            await this.loadWorkerCosts();
            this.deletingInstance = null;
        }
    },

    canConfigureWorker(worker) {
        return worker.worker_type !== 'peer' &&
            !(worker.worker_type === 'ephemeral' && worker.provider === 'kubeflow' && worker.current_job_id);
    },

    showConfigureWorkerModal(worker) {
        this.workerConfig = {
            tabs: ['Network', 'GPUs', 'Monitoring', 'Storage'], tab: 'Network', storage: null, volumes: null,
            worker, address: worker.distributed_address_override || '',
            transport: worker.transport || 'inherit',
            transportMessage: '',
            ids: [...(worker.gpu_ids || [])],
            breakerEnabled: worker.gpu_circuit_breaker_enabled ?? true,
            slowdownPolls: worker.gpu_slowdown_polls ?? 1,
            deleteStopped: worker.delete_stopped, deleted: false, rentalMessage: '',
            image: null, saving: false, error: '',
        };
        this.$nextTick(() => this.$refs.workerConfigDialog.showModal());
    },

    selectWorkerTab(tab) {
        const form = this.workerConfig;
        form.tab = tab;
        if (tab !== 'Storage') return;
        if (form.worker.can_manage_vast_image && !form.image) {
            this.loadVastWorkerImage();
        }
        const worker = form.worker;
        if (!form.volumes && worker.provider === 'vast' && worker.worker_type === 'persistent' &&
            worker.labels?.vast_machine && !worker.labels.worker_pool) {
            form.volumes = window.vastWorkerVolumes(form);
            form.volumes.refresh();
        }
        if (!form.storage) {
            form.storage = window.workerStoragePicker(form.worker.provider, form.worker.worker_id);
            return form.storage.init();
        }
    },

    async loadVastWorkerImage() {
        const form = this.workerConfig;
        form.image = {loading: true, error: '', current: '', selected: '', tags: []};
        const image = form.image;
        try {
            const settings = await fetchVastWorkerImage(form.worker.worker_id);
            if (form.deleted && !settings.missing) {
                image.error = 'Vast.ai has not confirmed deletion yet. Reload versions in a moment.';
                return;
            }
            Object.assign(image, settings);
        } catch (error) {
            image.error = error.message;
        } finally {
            image.loading = false;
        }
    },

    async changeVastImageVariant(variant) {
        const image = this.workerConfig.image;
        image.loading = true;
        image.error = '';
        image.tags = [];
        try {
            const response = await fetch('/api/cloud/providers/vast/images/' + variant, {cache: 'no-store'});
            const data = await response.json();
            if (!response.ok) throw new Error(window.UIHelpers.extractErrorMessage(data, 'Could not load image versions.'));
            const tags = data.tags;
            if (variant === image.currentVariant && !tags.includes(image.current)) tags.push(image.current);
            if (!tags.length) throw new Error('No versions are published for this image.');
            image.tags = tags;
            if (!tags.includes(image.selected)) image.selected = tags[0];
        } catch (error) {
            image.error = error.message;
        } finally {
            image.loading = false;
        }
    },

    async updateVastWorkerImage() {
        const form = this.workerConfig;
        const image = form.image;
        if (form.saving || image.blocked) return;
        form.saving = true;
        image.error = '';
        try {
            image.updated = await confirmVastImageUpdate(form.worker.name, image);
        } catch (error) {
            image.error = error.message;
        } finally {
            form.saving = false;
        }
    },

    workerConfigChanges() {
        const {worker, address, transport, ids, breakerEnabled, slowdownPolls} = this.workerConfig;
        const changes = {};
        if (worker.delete_stopped != null && this.workerConfig.deleteStopped !== worker.delete_stopped) {
            changes.delete_stopped = this.workerConfig.deleteStopped;
        }
        if (address.trim() !== (worker.distributed_address_override || '')) {
            changes.distributed_address_override = address.trim() || null;
        }
        if ((transport || 'inherit') !== (worker.transport || 'inherit')) {
            changes.transport = transport || 'inherit';
        }
        if (JSON.stringify(ids) !== JSON.stringify(worker.gpu_ids || [])) changes.gpu_ids = ids.length ? ids : null;
        if (breakerEnabled !== (worker.gpu_circuit_breaker_enabled ?? true)) {
            changes.gpu_circuit_breaker_enabled = breakerEnabled;
        }
        if (breakerEnabled && slowdownPolls !== (worker.gpu_slowdown_polls ?? 1)) {
            changes.gpu_slowdown_polls = slowdownPolls;
        }
        return changes;
    },

    async migrateWorkerTransport() {
        const form = this.workerConfig;
        if (!form || form.saving) return;
        form.saving = true;
        form.error = '';
        form.transportMessage = '';
        try {
            const path = '/api/admin/workers/' + encodeURIComponent(form.worker.worker_id);
            if (form.transport !== (form.worker.transport || 'inherit')) {
                const saved = await fetch(path, {
                    method: 'PATCH',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ transport: form.transport }),
                });
                if (!saved.ok) {
                    form.error = window.UIHelpers.extractErrorMessage(await saved.json(), 'Could not save transport.');
                    return;
                }
                form.worker.transport = form.transport;
            }
            const response = await fetch(
                path + '/migrate-transport',
                { method: 'POST' },
            );
            const data = await response.json();
            if (!response.ok) {
                form.error = window.UIHelpers.extractErrorMessage(data, 'Could not request transport migration.');
                return;
            }
            form.worker.effective_transport = data.effective_transport;
            if (data.already_matching) {
                form.transportMessage = 'Worker is already connected on ' + data.effective_transport + '.';
            } else if (data.deferred) {
                form.transportMessage = 'Queued: worker will switch to ' + data.effective_transport + ' after its current job completes.';
            } else if (data.pushed) {
                form.transportMessage = 'Switch requested: worker is reconnecting on ' + data.effective_transport + '.';
            } else {
                form.transportMessage = 'Saved: worker will use ' + data.effective_transport + ' on its next connection.';
            }
            await this.loadWorkers();
        } catch (error) {
            form.error = error.message || 'Could not request transport migration.';
        } finally {
            form.saving = false;
        }
    },

    async saveWorkerConfiguration(element) {
        const form = this.workerConfig;
        if (!form || form.saving) return;
        const invalid = element?.querySelector('input:invalid');
        if (invalid) {
            this.selectWorkerTab(invalid.closest('[role="tabpanel"]').dataset.tab);
            await this.$nextTick();
            invalid.reportValidity();
            return;
        }
        form.saving = true;
        form.error = '';
        try {
            const changes = this.workerConfigChanges();
            const saveWorker = Object.keys(changes).length > 0;
            if (saveWorker) {
                const response = await fetch('/api/admin/workers/' + encodeURIComponent(form.worker.worker_id), {
                    method: 'PATCH',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(changes),
                });
                if (!response.ok) {
                    const data = await response.json();
                    form.error = window.UIHelpers.extractErrorMessage(data, 'Could not save worker configuration.');
                    return;
                }
                Object.assign(form.worker, changes);
            }
            if (form.storage?.changed) {
                try {
                    await form.storage.save();
                } catch (error) {
                    form.error = (saveWorker ? 'Worker settings saved. ' : '') + 'Output destination not saved. ' + error.message;
                    return;
                }
            }
            this.$refs.workerConfigDialog.close();
            window.showToast?.('Worker configuration saved', 'success');
            await this.loadWorkers();
        } catch (error) {
            form.error = 'Could not save worker configuration. Check your connection and try again.';
        } finally {
            form.saving = false;
        }
    },

    async drainWorker(worker) {
        const resume = worker.status === 'draining';
        const action = resume ? 'resume' : 'drain';
        const question = resume ? `Return ${worker.name} to scheduling?` :
            `Drain worker ${worker.name}? It will finish its current job and wait until scheduling resumes.`;
        if (!confirm(question)) return;
        try {
            const response = await fetch(`/api/admin/workers/${worker.worker_id}/${action}`, {method: 'POST'});
            if (!response.ok) {
                const data = await response.json();
                throw new Error(data.detail || `Unable to ${action} worker`);
            }
            await this.loadWorkers();
            window.showToast?.(resume ? 'Worker scheduling resumed' : 'Worker drained', 'success');
        } catch (error) {
            window.showToast?.(error.message, 'error');
        }
    },

    async rotateWorkerToken(worker) {
        if (!confirm(`Rotate token for ${worker.name}? The old token will be immediately invalidated.`)) {
            return;
        }

        try {
            const response = await fetch(`/api/admin/workers/${worker.worker_id}/token`, {
                method: 'POST',
            });
            if (response.ok) {
                const data = await response.json();
                this.workerToken = data.token;
                this.workerConnectionCommand = data.connection_command || `# Configure your worker with token: ${data.token}`;
                this.workerTokenModalOpen = true;
                if (window.showToast) window.showToast('Token rotated successfully', 'success');
            } else {
                const data = await response.json();
                if (window.showToast) window.showToast(data.detail || 'Failed to rotate token', 'error');
            }
        } catch (error) {
            console.error('Failed to rotate token:', error);
            if (window.showToast) window.showToast('Failed to rotate token', 'error');
        }
    },

    confirmDeleteWorker(worker) {
        this.workerRemoval = {
            worker,
            impact: null,
            acknowledged: false,
            text: '',
            loading: false,
            saving: false,
            error: '',
        };
        this.$nextTick(() => this.$refs.workerRemovalDialog.showModal());
        return this.checkWorkerRemoval();
    },

    async checkWorkerRemoval(message = '') {
        const removal = this.workerRemoval;
        removal.loading = true;
        removal.impact = null;
        removal.acknowledged = false;
        removal.text = '';
        removal.error = message;
        try {
            const response = await fetch(`/api/admin/workers/${encodeURIComponent(removal.worker.worker_id)}/removal-impact`, {
                cache: 'no-store',
            });
            if (!response.ok) throw new Error('Could not check worker usage.');
            removal.impact = await response.json();
        } catch (error) {
            removal.error = 'Could not check worker usage. Try again.';
        } finally {
            removal.loading = false;
        }
    },

    requiresDeleteText() {
        const impact = this.workerRemoval?.impact;
        return Boolean(impact && (impact.environments.length || impact.active_jobs.length || impact.assigned_job_id));
    },

    canDeleteWorker() {
        const removal = this.workerRemoval;
        return Boolean(removal?.impact && !removal.loading && !removal.saving &&
            (this.requiresDeleteText() ? removal.text === 'DELETE' : removal.acknowledged));
    },

    async deleteWorker() {
        if (!this.canDeleteWorker()) return;
        const removal = this.workerRemoval;
        removal.saving = true;
        removal.error = '';
        try {
            const response = await fetch(`/api/admin/workers/${encodeURIComponent(removal.worker.worker_id)}`, {
                method: 'DELETE',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    impact: removal.impact,
                    confirmation: this.requiresDeleteText() ? removal.text : 'acknowledged',
                }),
            });
            if (response.ok) {
                this.$refs.workerRemovalDialog.close();
                window.showToast?.('Worker removed', 'success');
                await this.loadWorkers();
            } else if (response.status === 409) {
                await this.checkWorkerRemoval('Worker usage changed. Review it again before removing the worker.');
            } else {
                const data = await response.json();
                removal.error = window.UIHelpers.extractErrorMessage(data, 'Failed to remove worker.');
            }
        } catch (error) {
            removal.error = 'Failed to remove worker. Check your connection and try again.';
        } finally {
            removal.saving = false;
        }
    },

    copyWorkerToken() {
        if (this.workerToken) {
            navigator.clipboard.writeText(this.workerToken).then(() => {
                if (window.showToast) window.showToast('Token copied to clipboard', 'success');
            }).catch(err => {
                console.error('Failed to copy token:', err);
            });
        }
    },

    copyWorkerCommand() {
        if (this.workerConnectionCommand) {
            navigator.clipboard.writeText(this.workerConnectionCommand).then(() => {
                if (window.showToast) window.showToast('Command copied to clipboard', 'success');
            }).catch(err => {
                console.error('Failed to copy command:', err);
            });
        }
    },

    startWorkerUptimeTicker() {
        if (this.workerUptimeInterval) {
            return;
        }
        this.workerUptimeTick = Date.now();
        this.workerUptimeInterval = setInterval(() => {
            this.workerUptimeTick = Date.now();
        }, 1000);
    },

    stopWorkerUptimeTicker() {
        if (this.workerUptimeInterval) {
            clearInterval(this.workerUptimeInterval);
            this.workerUptimeInterval = null;
        }
    },

    startWorkerAutoRefresh() {
        // Auto-refresh workers every 30 seconds when on the workers tab
        if (this.workerRefreshInterval) {
            clearInterval(this.workerRefreshInterval);
        }
        this.workerRefreshInterval = setInterval(() => {
            if (this.activeTab === 'workers' || this.$root?.id === 'workers-tab-content') {
                this.loadWorkers();
            }
        }, 30000);
    },

    stopWorkerAutoRefresh() {
        if (this.workerRefreshInterval) {
            clearInterval(this.workerRefreshInterval);
            this.workerRefreshInterval = null;
        }
    },
};

/**
 * Standalone component for the GPU Workers page.
 * Used when workers page is accessed directly (not as admin sub-tab).
 */
window.workersPageComponent = function() {
    return {
        // State
        workers: [],
        workersLoading: false,
        workerStats: { total: 0, idle: 0, busy: 0, offline: 0 },
        saving: false,
        error: null,

        expandedWorker: null,
        rentalMessage: '',
        toggleWorker(worker) {
            this.expandedWorker = this.expandedWorker === worker.worker_id ? null : worker.worker_id;
            this.rentalMessage = '';
        },
        workerFacts(worker) {
            const labels = worker.labels || {};
            const cost = this.costs[worker.worker_id];
            return [
                ['Worker ID', worker.worker_id],
                ['Provider', worker.provider || 'Manual'],
                ['Connection', worker.connected ? 'Connected' : 'Disconnected'],
                ['Worker type', worker.worker_type],
                ['Hardware', cost?.hardware || worker.gpu_info?.name],
                ['Assigned GPUs', worker.gpu_ids?.join(', ')],
                ['Worker build', worker.worker_code],
                ['Last seen', worker.last_heartbeat && new Date(worker.last_heartbeat).toLocaleString()],
                ['Worker pool', labels.worker_pool],
                ['Host', labels.vast_host],
                ['Machine', labels.vast_machine],
                ['Training profile', labels.replicate_profile],
                ['Trainer version', labels.replicate_version],
            ].filter(([,value]) => value);
        },
        billingFacts(cost) {
            if (!cost) return [];
            const dollars = value => value == null ? null : '$' + value.toFixed(4);
            return [
                ['Resource ID', cost.resource_id],
                ['Provider state', cost.state],
                ['Scheduled deletion', cost.delete_at ? new Date(cost.delete_at * 1000).toLocaleString() : null],
                ['Current / hr', dollars(cost.current)],
                ['Compute / hr', dollars(cost.compute)],
                ['Disk / hr', dollars(cost.storage)],
                ['Disk size', cost.disk_gb == null ? null : cost.disk_gb + ' GB'],
                ['Running total / hr', dollars(cost.running)],
                ['Download / TiB', dollars(cost.download_per_tib)],
                ['Upload / TiB', dollars(cost.upload_per_tib)],
            ].filter(([,value]) => value != null);
        },
        get showWorkerCosts() {
            return this.workers.some(worker => this.costs[worker.worker_id]);
        },
        workerRate(cost) {
            if (cost?.current == null) return '—';
            return (cost.estimated ? '≈ ' : '') + '$' + cost.current.toFixed(4);
        },

        // Modal state
        workerConfig: null,
        workerFormOpen: false,
        workerForm: { output: '', name: '', worker_type: 'persistent', transport: 'inherit', labels_str: '' },
        workerTokenModalOpen: false,
        workerToken: '',
        workerConnectionCommand: '',
        workerRemoval: null,

        workerLogs: null,

        async showWorkerLogs(worker) {
            this.workerLogs = {name: worker.name, status: 'Loading logs…', text: ''};
            const view = this.workerLogs;
            this.$refs.workerLogsDialog.showModal();
            try {
                const response = await fetch('/api/admin/workers/' + encodeURIComponent(worker.worker_id) + '/logs', {
                    cache: 'no-store',
                });
                if (!response.ok) throw new Error();
                const {source, logs, job_id, notice} = await response.json();
                const labels = {vast: 'Vast.ai container logs', replicate: 'Replicate prediction logs', kubeflow: 'Kubeflow pod logs'};
                const label = logs && (labels[source] || 'Submitted logs · ' + job_id);
                view.status = [notice, label].filter(Boolean).join(' ') || 'No logs available for this worker.';
                view.text = logs;
            } catch {
                view.status = 'Could not load logs. Close and reopen to try again.';
            }
        },

        // Auto-refresh
        workerRefreshInterval: null,
        workerUptimeTick: Date.now(),
        workerUptimeLoadedAt: null,
        workerUptimeInterval: null,

        async init() {
            await this.loadWorkers();
            this.startWorkerAutoRefresh();
            this.startWorkerUptimeTicker();
        },

        destroy() {
            this.stopWorkerAutoRefresh();
            this.stopWorkerUptimeTicker();
        },

        // Include all worker methods
        ...window.adminWorkerMethods,
    };
};

window.workerNetworkTest = function(kind) {
    return {
        schedule: 'parallel',
        duplex: 'half',
        progress: '',
        request: null,
        candidates: [],
        selected: [],
        picker: false,
        search: '',
        running: false,
        error: '',
        results: null,

        open() {
            if (!this.running) {
                this.candidates = [...this.workers];
                this.selectAll();
                this.error = '';
            }
            this.search = '';
            this.picker = false;
            this.$refs.dialog.showModal();
        },

        selectAll() {
            this.selected = this.candidates.map(worker => worker.worker_id);
            this.results = null;
        },

        get matches() {
            const query = this.search.trim().toLowerCase();
            return this.candidates.filter(worker =>
                [worker.name, worker.worker_id].some(value => value.toLowerCase().includes(query))
            );
        },

        get nodes() {
            return this.candidates.filter(worker => this.selected.includes(worker.worker_id));
        },

        cell(source, target) {
            if (source === target) return '—';
            const value = this.results?.[source]?.[target];
            if (typeof value === 'number') return value.toLocaleString(undefined, {maximumFractionDigits: 3}) + (kind === 'throughput' ? ' Gbit/s' : ' ms');
            return value ?? (this.running ? '…' : '—');
        },

        async measure(ids) {
            const body = {worker_ids: ids};
            if (kind === 'throughput') body.duplex = this.duplex;
            const response = await fetch('/api/admin/workers/' + kind + '-test', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(body),
                signal: this.request.signal,
            });
            const data = await response.json();
            if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Network test failed.');
            for (const [source, row] of Object.entries(data)) {
                this.results[source] = {...this.results[source], ...row};
            }
        },

        async run() {
            if (this.running || this.selected.length < 2) return;
            this.picker = false;
            this.running = true;
            this.results = {};
            this.error = '';
            this.request = new AbortController();
            try {
                const ids = [...this.selected];
                if (kind === 'throughput' && this.schedule === 'sequential') {
                    const pairs = ids.length * (ids.length - 1) / 2;
                    let completed = 0;
                    for (let i = 0; i < ids.length; i++) {
                        for (const target of ids.slice(i + 1)) {
                            this.progress = `Testing pair ${++completed} of ${pairs}…`;
                            await this.measure([ids[i], target]);
                            await this.$nextTick();
                        }
                    }
                } else {
                    this.progress = kind === 'latency' ? 'Pinging peers…' : 'Measuring throughput…';
                    await this.measure(ids);
                }
            } catch (error) {
                this.error = error.message;
            } finally {
                this.request = null;
                this.running = false;
            }
        },

        destroy() {
            this.request?.abort();
        },
    };
};
