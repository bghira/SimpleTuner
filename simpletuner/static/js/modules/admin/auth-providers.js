/**
 * Admin Panel - External Auth Providers Module
 *
 * Handles OIDC and LDAP provider configuration.
 */

window.adminAuthProviderMethods = {
    providerListError: '',
    providerFormError: '',
    providerStatus: '',
    providerActionError: '',

    async loadAuthProviders() {
        this.authProvidersLoading = true;
        this.providerListError = '';
        try {
            const response = await fetch('/api/auth/external/providers');
            if (!response.ok) throw new Error(response.statusText);
            this.authProviders = (await response.json()).providers;
        } catch {
            this.providerListError = 'Could not load authentication providers.';
        } finally {
            this.authProvidersLoading = false;
        }
    },

    openProviderForm(type, provider = null) {
        this.editingAuthProvider = provider;
        this.providerFormError = '';
        this.authProviderForm = {
            provider_type: type,
            name: provider?.name ?? '',
            enabled: provider?.enabled ?? true,
            auto_create_users: provider?.auto_create_users ?? true,
            config: provider ? {} : type === 'oidc'
                ? { scopes: 'openid email profile' }
                : { user_search_filter: '(uid={username})' },
        };
        this.authProviderFormOpen = true;
    },

    async saveAuthProvider() {
        if (this.saving) return;
        const { name, provider_type, enabled, auto_create_users, config } = this.authProviderForm;
        const payload = { name, provider_type };
        const provider = this.editingAuthProvider;
        if (enabled !== provider?.enabled) payload.enabled = enabled;
        if (auto_create_users !== provider?.auto_create_users) payload.auto_create_users = auto_create_users;
        const changes = Object.fromEntries(Object.entries(config).filter(([, value]) => value.trim()));
        if (changes.scopes) changes.scopes = changes.scopes.trim().split(/\s+/);
        if (Object.keys(changes).length) payload.config = changes;

        this.saving = true;
        this.providerFormError = '';
        try {
            const endpoint = '/api/auth/external/providers';
            const response = await fetch(provider ? endpoint + '/' + encodeURIComponent(name) : endpoint, {
                method: provider ? 'PATCH' : 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
            });
            if (!response.ok) {
                const data = await response.json();
                this.providerFormError = typeof data.detail === 'string' ? data.detail : 'Could not save provider.';
                return;
            }
            this.authProviderFormOpen = false;
            this.providerActionError = '';
            this.providerStatus = `${name} ${provider ? 'updated' : 'created'}.`;
            await this.loadAuthProviders();
        } catch {
            this.providerFormError = 'Could not save provider. Try again.';
        } finally {
            this.saving = false;
        }
    },

    async deleteAuthProvider(provider) {
        if (!confirm(`Remove "${provider.name}"? Users will lose this sign-in option.`)) return;
        try {
            const response = await fetch(`/api/auth/external/providers/${encodeURIComponent(provider.name)}`, {
                method: 'DELETE',
            });
            if (!response.ok) throw new Error(response.statusText);
            await this.loadAuthProviders();
            this.providerActionError = '';
            this.providerStatus = `${provider.name} removed.`;
        } catch {
            this.providerStatus = '';
            this.providerActionError = `Could not remove ${provider.name}.`;
        }
    },

    async testAuthProvider(provider) {
        this.providerStatus = `Testing ${provider.name}…`;
        this.providerActionError = '';
        try {
            const response = await fetch(`/api/auth/external/providers/${encodeURIComponent(provider.name)}/test`, {
                method: 'POST',
            });
            if (!response.ok) throw new Error(response.statusText);
            const data = await response.json();
            if (!data.success) throw new Error(data.error);
            this.providerStatus = `Connected to ${provider.name} in ${data.latency_ms} ms.`;
        } catch (error) {
            this.providerStatus = '';
            this.providerActionError = `Could not connect to ${provider.name}. ${error.message}`;
        }
    },
};
