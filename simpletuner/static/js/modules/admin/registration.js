/** Public registration settings and the unsaved form in Manage Users. */
window.adminRegistrationMethods = {
    registrationSettings: null,
    registrationDraft: null,
    registrationLoading: false,
    registrationSaving: false,
    registrationError: '',

    resetRegistrationDraft() {
        const { enabled, default_level } = this.registrationSettings;
        this.registrationDraft = { enabled, default_level };
        this.registrationError = '';
    },

    registrationChanged() {
        return this.registrationDraft.enabled !== this.registrationSettings.enabled ||
            this.registrationDraft.default_level !== this.registrationSettings.default_level;
    },

    async loadRegistrationSettings() {
        this.registrationLoading = true;
        this.registrationError = '';
        try {
            const response = await fetch('/api/cloud/settings/registration');
            if (!response.ok) throw new Error(response.statusText);
            this.registrationSettings = await response.json();
            this.resetRegistrationDraft();
        } catch {
            this.registrationError = 'Could not load registration settings.';
        } finally {
            this.registrationLoading = false;
        }
    },

    async saveRegistrationSettings() {
        if (this.registrationSaving || !this.registrationChanged()) return;
        this.registrationSaving = true;
        this.registrationError = '';
        try {
            const response = await fetch('/api/cloud/settings/registration', {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(this.registrationDraft),
            });
            const data = await response.json();
            if (!response.ok) {
                this.registrationError = typeof data.detail === 'string' ? data.detail : 'Could not save registration settings.';
                return;
            }
            this.registrationSettings = data;
            this.resetRegistrationDraft();
            window.showToast?.('Registration settings saved', 'success');
        } catch {
            this.registrationError = 'Could not save registration settings. Try again.';
        } finally {
            this.registrationSaving = false;
        }
    },

    configureRegistrationEmail() {
        if (this.registrationChanged() && !confirm('Discard unsaved registration changes and configure email?')) return;
        const url = new URL(window.location.href);
        url.searchParams.set('add-channel', 'email');
        window.history.replaceState(window.history.state, '', url);
        this.$store.trainer.activateTab('notifications');
    },
};
