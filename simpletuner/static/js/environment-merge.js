window.environmentMerge = function environmentMerge() {
    return {
        preview: null,
        target: '',
        rows: [],
        moveOutputs: false,
        mergeVersions: false,
        loading: false,
        saving: false,
        error: '',
        request: null,

        get hasUnsavedEdits() {
            const trainer = Alpine.store('trainer');
            return this.selectedConfigs.includes(trainer.activeEnvironment) &&
                (trainer.formDirty || trainer.hasUnsavedChanges);
        },

        async post(suffix, payload, signal) {
            const response = await fetch('/api/configs/environments/merge' + suffix, {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(payload),
                signal,
            });
            const data = await response.json();
            if (!response.ok) {
                throw new Error(Array.isArray(data.detail)
                    ? data.detail.map(issue => issue.msg).join(' ')
                    : data.detail || 'Unable to merge environments.');
            }
            return data;
        },

        reset() {
            this.request?.abort();
            this.request = null;
            this.loading = false;
            this.preview = null;
            this.rows = [];
            this.error = '';
            this.moveOutputs = false;
            this.mergeVersions = false;
        },

        async review() {
            this.reset();
            this.$refs.mergeDialog.showModal();
            if (this.hasUnsavedEdits) return;
            const request = new AbortController();
            this.request = request;
            this.loading = true;
            try {
                const data = await this.post('/preview', {names: this.selectedConfigs}, request.signal);
                if (request.signal.aborted) return;
                this.target = data.target;
                this.rows = data.differences.map(diff => ({
                    ...diff,
                    hidden: !!diff.sensitive,
                    source: data.environments[0].name,
                    draft: '',
                    format: '',
                    error: '',
                }));
                this.preview = data;
            } catch (error) {
                if (!request.signal.aborted) this.error = error.message;
            } finally {
                if (!request.signal.aborted) this.loading = false;
            }
        },

        displayValue(row, name) {
            if (!Object.hasOwn(row.values, name)) return 'Not set';
            return row.hidden ? '••••••••' : JSON.stringify(row.values[name]);
        },

        choose(row, source) {
            row.source = source;
            row.error = '';
            if (row.key === 'output_dir') this.moveOutputs = false;
        },

        edit(row) {
            const value = Object.hasOwn(row.values, row.source) ? row.values[row.source] : Object.values(row.values)[0];
            row.format = typeof value === 'string' ? 'text' : 'JSON';
            row.draft = row.format === 'text' ? value : JSON.stringify(value, null, 2);
            this.choose(row, null);
        },

        validate(row) {
            if (row.key === 'output_dir') this.moveOutputs = false;
            row.error = '';
            if (row.format === 'JSON') {
                try {
                    JSON.parse(row.draft);
                } catch {
                    row.error = 'Enter valid JSON or choose a saved value.';
                }
            }
        },

        get versionSources() {
            return this.preview.versioned_environments.filter(name => name !== this.target);
        },

        get outputDirs() {
            return [...new Set(this.preview.environments.map(env => env.output_dir).filter(Boolean))];
        },

        get destination() {
            const output = this.rows.find(row => row.key === 'output_dir');
            if (!output) return this.preview.environments[0].output_dir;
            return output.source === null ? output.draft : output.values[output.source];
        },

        get existingDestination() {
            return this.outputDirs.includes(this.destination);
        },

        get needsDestination() {
            return !this.existingDestination && this.preview.environments.some(env => env.has_metrics);
        },

        async merge() {
            if (this.saving || !this.preview || this.hasUnsavedEdits || this.needsDestination ||
                this.rows.some(row => row.error)) return;

            this.saving = true;
            this.error = '';
            try {
                const choices = Object.fromEntries(this.rows.map(row => [
                    row.key,
                    row.source !== null ? {source: row.source} :
                        {value: row.format === 'text' ? row.draft : JSON.parse(row.draft)},
                ]));
                const result = await this.post('', {
                    names: this.preview.environments.map(env => env.name),
                    target: this.target,
                    revision: this.preview.revision,
                    choices,
                    move_outputs: this.moveOutputs && this.existingDestination,
                    merge_versions: this.mergeVersions && this.versionSources.length > 0,
                });
                this.$refs.mergeDialog.close();
                this.selectedConfigs = [];
                window.showToast('Merged environments into ' + result.target +
                    (result.moved ? ' · ' + result.moved + ' items moved' : ''), 'success');
                this.handleGitResponseWarnings(result);
                await this.refreshAfterMerge(result);
            } catch (error) {
                this.error = error.message;
            } finally {
                this.saving = false;
            }
        },

        async refreshAfterMerge(result) {
            try {
                const trainer = Alpine.store('trainer');
                await this.loadConfigs();
                if (!this.configsError) trainer.environments = this.configs;
                if (result.active) await trainer.loadActivatedEnvironment(result.target);
                await this.announceConfigChange(
                    {source: 'environment-merge', name: result.target}, {skipTrainerRefresh: true}
                );
            } catch (error) {
                window.showToast('Merge saved. Reload the page to refresh the environment. ' + error.message, 'warning');
            }
        },
    };
};
