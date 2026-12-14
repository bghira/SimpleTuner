/**
 * Tests for cloudProviderMethods.
 *
 * cloudProviderMethods handles provider loading, API key validation,
 * token management, and cost limit configuration.
 */

// Mock fetch
global.fetch = jest.fn();

// Mock confirm
global.confirm = jest.fn();

// Mock console
global.console = {
    ...console,
    error: jest.fn(),
    warn: jest.fn(),
};

// Mock showToast
global.showToast = jest.fn();
window.showToast = global.showToast;

// Load the module
require('../../simpletuner/static/js/modules/cloud/providers.js');

describe('cloudProviderMethods', () => {
    let context;

    beforeEach(() => {
        jest.resetAllMocks();
        fetch.mockReset();
        context = {
            providers: [],
            providersLoading: false,
            activeProvider: 'replicate',
            providerConfig: {},
            webhookUrl: '',
            savedWebhookUrl: '',
            costLimit: {
                loading: false,
                saving: false,
                status: null,
            },
            versions: [],
            versionsLoading: false,
            versionsError: null,
            apiKeyState: {
                requestId: 0,
                loading: false,
                valid: false,
                error: null,
                userInfo: null,
            },
            tokenInput: '',
            tokenSaving: false,
            tokenError: null,
            tokenSuccess: false,
            publishingStatus: {
                loading: false,
            },
            availableConfigs: [],
            pendingApprovals: {
                loading: false,
                count: 0,
                lastLoaded: null,
            },
            getActiveProvider: jest.fn(() => ({ configured: true })),
            loadProviderConfig: jest.fn(),
            loadCostLimitStatus: jest.fn(),
            loadMetrics: jest.fn(),
            loadProviders: jest.fn(),
            validateApiKey: jest.fn(),
        };
    });

    describe('provider tab preference', () => {
        const providers = [
            { id: 'replicate' },
            { id: 'vast', supports_job_submission: false },
            { id: 'upcoming', coming_soon: true },
        ];

        beforeEach(() => {
            context.currentUser = { id: 12 };
            context.selectProviderTab = window.cloudProviderMethods.selectProviderTab;
            fetch.mockResolvedValue({ ok: true, json: async () => ({ providers }) });
        });

        afterEach(() => {
            jest.restoreAllMocks();
            localStorage.clear();
        });

        test('restores the marketplace for its owner without changing the job provider', async () => {
            localStorage.setItem('cloud_provider_tab.12', 'vast');
            await window.cloudProviderMethods.loadProviders.call(context);
            expect(context.workerMarketplace).toBe('vast');
            expect(context.activeProvider).toBe('replicate');
            expect(context.loadMetrics).toHaveBeenCalledTimes(1);

            context.currentUser = { id: 34 };
            context.providers = [];
            context.workerMarketplace = null;
            await window.cloudProviderMethods.loadProviders.call(context);
            expect(context.workerMarketplace).toBeNull();
        });

        test.each(['removed', 'upcoming'])('ignores an unavailable saved provider %s', async id => {
            localStorage.setItem('cloud_provider_tab.12', id);
            await window.cloudProviderMethods.loadProviders.call(context);
            expect(context.activeProvider).toBe('replicate');
            expect(context.workerMarketplace).toBeFalsy();
        });

        test('refreshing credentials keeps the current tab even if another window changed the preference', async () => {
            await window.cloudProviderMethods.loadProviders.call(context);
            context.selectProviderTab('vast');
            expect(localStorage.getItem('cloud_provider_tab.12')).toBe('vast');
            localStorage.setItem('cloud_provider_tab.12', 'replicate');
            await window.cloudProviderMethods.loadProviders.call(context);
            expect(context.workerMarketplace).toBe('vast');
        });

        test('tab switching still works when browser storage is blocked', async () => {
            const blocked = () => { throw new DOMException('Blocked', 'SecurityError'); };
            jest.spyOn(Storage.prototype, 'getItem').mockImplementation(blocked);
            jest.spyOn(Storage.prototype, 'setItem').mockImplementation(blocked);
            await window.cloudProviderMethods.loadProviders.call(context);
            context.selectProviderTab('vast');
            expect(context.workerMarketplace).toBe('vast');
            context.selectProviderTab('replicate');
            expect(context.workerMarketplace).toBeNull();
        });
    });

    describe('loadProviders', () => {
        test('sets providersLoading during fetch', async () => {
            fetch.mockResolvedValueOnce({
                ok: true,
                json: () => Promise.resolve({ providers: [] }),
            });

            const promise = window.cloudProviderMethods.loadProviders.call(context);
            expect(context.providersLoading).toBe(true);

            await promise;
            expect(context.providersLoading).toBe(false);
        });

        test('populates providers from response', async () => {
            const mockProviders = [
                { name: 'replicate', configured: true },
                { name: 'runpod', configured: false },
            ];

            fetch.mockResolvedValueOnce({
                ok: true,
                json: () => Promise.resolve({ providers: mockProviders }),
            });

            await window.cloudProviderMethods.loadProviders.call(context);

            expect(context.providers).toEqual(mockProviders);
        });

        test('loads provider configuration and validates the effective key', async () => {
            fetch.mockResolvedValueOnce({
                ok: true,
                json: () => Promise.resolve({ providers: [] }),
            });

            await window.cloudProviderMethods.loadProviders.call(context);

            expect(context.loadProviderConfig).toHaveBeenCalled();
            expect(context.validateApiKey).toHaveBeenCalled();
        });

        test('handles API error gracefully', async () => {
            fetch.mockRejectedValueOnce(new Error('Network error'));

            await window.cloudProviderMethods.loadProviders.call(context);

            expect(context.providersLoading).toBe(false);
            expect(console.error).toHaveBeenCalled();
        });
    });

    describe('loadProviderConfig', () => {
        test('returns early if no activeProvider', async () => {
            context.activeProvider = null;

            await window.cloudProviderMethods.loadProviderConfig.call(context);

            expect(fetch).not.toHaveBeenCalled();
        });

        test('fetches config for active provider', async () => {
            fetch.mockResolvedValueOnce({
                ok: true,
                json: () => Promise.resolve({
                    webhook_url: 'https://webhook.example.com',
                    version_override: 'v1.0.0',
                }),
            });

            // Use real loadCostLimitStatus for this test
            context.loadCostLimitStatus = jest.fn();

            await window.cloudProviderMethods.loadProviderConfig.call(context);

            expect(fetch).toHaveBeenCalledWith('/api/cloud/providers/replicate/config');
            expect(context.webhookUrl).toBe('https://webhook.example.com');
            expect(context.savedWebhookUrl).toBe('https://webhook.example.com');
        });

        test('loads webhook URL from wrapped provider config response', async () => {
            fetch.mockResolvedValueOnce({
                ok: true,
                json: () => Promise.resolve({
                    provider: 'replicate',
                    config: {
                        webhook_url: 'https://wrapped-webhook.example.com',
                        version_override: 'v2.0.0',
                    },
                }),
            });

            context.loadCostLimitStatus = jest.fn();

            await window.cloudProviderMethods.loadProviderConfig.call(context);

            expect(context.providerConfig.webhook_url).toBe('https://wrapped-webhook.example.com');
            expect(context.webhookUrl).toBe('https://wrapped-webhook.example.com');
            expect(context.savedWebhookUrl).toBe('https://wrapped-webhook.example.com');
        });

        test('calls loadCostLimitStatus after loading config', async () => {
            fetch.mockResolvedValueOnce({
                ok: true,
                json: () => Promise.resolve({}),
            });

            context.loadCostLimitStatus = jest.fn();

            await window.cloudProviderMethods.loadProviderConfig.call(context);

            expect(context.loadCostLimitStatus).toHaveBeenCalled();
        });
    });

    describe('loadCostLimitStatus', () => {
        test('sets loading state during fetch', async () => {
            fetch.mockResolvedValueOnce({
                ok: true,
                json: () => Promise.resolve({ enabled: true }),
            });

            const promise = window.cloudProviderMethods.loadCostLimitStatus.call(context);
            expect(context.costLimit.loading).toBe(true);

            await promise;
            expect(context.costLimit.loading).toBe(false);
        });

        test('stores status from response', async () => {
            const mockStatus = {
                enabled: true,
                limit_amount: 100,
                period: 'monthly',
                current_spend: 45.50,
            };

            fetch.mockResolvedValueOnce({
                ok: true,
                json: () => Promise.resolve(mockStatus),
            });

            await window.cloudProviderMethods.loadCostLimitStatus.call(context);

            expect(context.costLimit.status).toEqual(mockStatus);
        });
    });

    test('late Replicate status cannot replace Vast settings', async () => {
        let resolve;
        fetch.mockReturnValueOnce(new Promise(done => { resolve = done; }));
        const first = window.cloudProviderMethods.loadCostLimitStatus.call(context);
        context.workerMarketplace = 'vast';
        fetch.mockResolvedValueOnce({ ok: true, json: async () => ({ limit_amount: 4 }) });
        await window.cloudProviderMethods.loadCostLimitStatus.call(context);
        expect(fetch).toHaveBeenLastCalledWith('/api/cloud/cost-limit/status?provider=vast');
        resolve({ ok: true, json: async () => ({ limit_amount: 30 }) });
        await first;
        expect(context.costLimit.status.limit_amount).toBe(4);
    });

    test('Vast opt-in does not change Replicate configuration', async () => {
        context.workerMarketplace = 'vast';
        context.providerConfig = { cost_limit_amount: 9 };
        fetch.mockResolvedValueOnce({ ok: true, json: async () => ({ config: { cost_limit_stop_running: true } }) });
        await window.cloudProviderMethods.updateCostLimitSetting.call(context, 'stop_running', true);
        expect(fetch).toHaveBeenCalledWith('/api/cloud/providers/vast/config', expect.objectContaining({
            body: JSON.stringify({ cost_limit_stop_running: true }),
        }));
        expect(context.providerConfig).toEqual({ cost_limit_amount: 9 });
    });

    describe('updateCostLimitSetting', () => {
        test('maps UI field names to config field names', async () => {
            fetch.mockResolvedValueOnce({ ok: true, json: async () => ({ config: {} }) });
            fetch.mockResolvedValueOnce({
                ok: true,
                json: () => Promise.resolve({}),
            });

            context.loadCostLimitStatus = jest.fn();

            await window.cloudProviderMethods.updateCostLimitSetting.call(context, 'enabled', true);

            expect(fetch).toHaveBeenCalledWith('/api/cloud/providers/replicate/config', {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ cost_limit_enabled: true, cost_limit_amount: 50 }),
            });
        });

        test('shows success toast on update', async () => {
            fetch.mockResolvedValueOnce({ ok: true, json: async () => ({ config: {} }) });

            context.loadCostLimitStatus = jest.fn();

            await window.cloudProviderMethods.updateCostLimitSetting.call(context, 'limit_amount', 50);

            expect(window.showToast).toHaveBeenCalledWith('Cost limit settings updated', 'success');
        });

        test('shows error toast on failure', async () => {
            fetch.mockImplementationOnce(() => Promise.resolve({
                ok: false,
                json: () => Promise.resolve({ detail: 'Invalid value' }),
            }));

            await window.cloudProviderMethods.updateCostLimitSetting.call(context, 'limit_amount', -1);

            expect(window.showToast).toHaveBeenCalledWith('Invalid value', 'error');
        });

        test('sets saving flag during operation', async () => {
            fetch.mockResolvedValueOnce({ ok: true, json: async () => ({ config: {} }) });
            context.loadCostLimitStatus = jest.fn();

            const promise = window.cloudProviderMethods.updateCostLimitSetting.call(context, 'enabled', true);
            expect(context.costLimit.saving).toBe(true);

            await promise;
            expect(context.costLimit.saving).toBe(false);
        });
    });

    describe('loadVersions', () => {
        test('sets loading state', async () => {
            fetch.mockResolvedValueOnce({
                ok: true,
                json: () => Promise.resolve({ versions: [] }),
            });

            const promise = window.cloudProviderMethods.loadVersions.call(context);
            expect(context.versionsLoading).toBe(true);

            await promise;
            expect(context.versionsLoading).toBe(false);
        });

        test('populates versions from response', async () => {
            const mockVersions = ['v1.0.0', 'v1.1.0', 'v2.0.0'];

            fetch.mockImplementationOnce(() => Promise.resolve({
                ok: true,
                json: () => Promise.resolve({ versions: mockVersions }),
            }));

            context.versions = [];
            context.versionsLoading = false;
            context.versionsError = null;

            await window.cloudProviderMethods.loadVersions.call(context);

            expect(context.versions).toEqual(mockVersions);
        });

        test('sets error on failure', async () => {
            fetch.mockImplementationOnce(() => Promise.resolve({ ok: false }));

            context.versions = [];
            context.versionsLoading = false;
            context.versionsError = null;

            await window.cloudProviderMethods.loadVersions.call(context);

            expect(context.versionsError).toBe('Failed to load versions');
        });

        test('sets error on network failure', async () => {
            fetch.mockImplementationOnce(() => Promise.reject(new Error('Network error')));

            context.versions = [];
            context.versionsLoading = false;
            context.versionsError = null;

            await window.cloudProviderMethods.loadVersions.call(context);

            expect(context.versionsError).toBe('Network error loading versions');
        });
    });

    describe('saveVersionOverride', () => {
        test('sends version to config endpoint', async () => {
            fetch.mockResolvedValueOnce({ ok: true });
            context.loadProviderConfig = jest.fn();

            await window.cloudProviderMethods.saveVersionOverride.call(context, 'v1.0.0');

            expect(fetch).toHaveBeenCalledWith('/api/cloud/providers/replicate/config', {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ version_override: 'v1.0.0' }),
            });
        });

        test('sends null when clearing version', async () => {
            fetch.mockResolvedValueOnce({ ok: true });
            context.loadProviderConfig = jest.fn();

            await window.cloudProviderMethods.saveVersionOverride.call(context, '');

            expect(fetch).toHaveBeenCalledWith('/api/cloud/providers/replicate/config', {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ version_override: null }),
            });
        });

        test('shows appropriate toast for version or latest', async () => {
            fetch.mockResolvedValueOnce({ ok: true });
            context.loadProviderConfig = jest.fn();

            await window.cloudProviderMethods.saveVersionOverride.call(context, 'v1.0.0');
            expect(window.showToast).toHaveBeenCalledWith('Version override saved', 'success');

            fetch.mockResolvedValueOnce({ ok: true });
            await window.cloudProviderMethods.saveVersionOverride.call(context, '');
            expect(window.showToast).toHaveBeenCalledWith('Using latest version', 'success');
        });
    });

    describe('validateApiKey', () => {
        test('keeps the newest validation result if a credential changes during validation', async () => {
            let resolveOld;
            fetch.mockImplementationOnce(() => new Promise(resolve => { resolveOld = resolve; }));
            const validate = window.cloudProviderMethods.validateApiKey.bind(context);
            const oldRequest = validate();
            expect(context.apiKeyState.loading).toBe(true);

            const userInfo = { username: 'testuser', token_source: 'user', credential_name: 'replacement-key' };
            fetch.mockResolvedValueOnce({ ok: true, json: async () => ({ valid: true, user_info: userInfo }) });
            await validate();
            resolveOld({ ok: true, json: async () => ({ valid: false, error: 'Missing key' }) });
            await oldRequest;

            expect(context.apiKeyState.loading).toBe(false);
            expect(context.apiKeyState.valid).toBe(true);
            expect(context.apiKeyState.userInfo).toEqual(userInfo);
        });

        test('uses the validation response even when the provider list reports unconfigured', async () => {
            context.getActiveProvider = jest.fn(() => ({ configured: false }));
            fetch.mockResolvedValueOnce({
                ok: true,
                json: async () => ({ valid: false, error: 'Save a Replicate credential' }),
            });

            await window.cloudProviderMethods.validateApiKey.call(context);

            expect(fetch).toHaveBeenCalledWith('/api/cloud/providers/replicate/validate', { cache: 'no-store' });
            expect(context.apiKeyState.valid).toBe(false);
            expect(context.apiKeyState.error).toBe('Save a Replicate credential');
        });

        test('validates API key and stores the account details', async () => {
            const userInfo = { username: 'testuser', token_source: 'user', credential_name: 'studio-key' };
            fetch.mockResolvedValueOnce({ ok: true, json: async () => ({ valid: true, user_info: userInfo }) });

            await window.cloudProviderMethods.validateApiKey.call(context);

            expect(context.apiKeyState.valid).toBe(true);
            expect(context.apiKeyState.userInfo).toEqual(userInfo);
        });

        test('sets error on validation failure', async () => {
            fetch.mockResolvedValueOnce({ ok: false });

            await window.cloudProviderMethods.validateApiKey.call(context);

            expect(context.apiKeyState.valid).toBe(false);
            expect(context.apiKeyState.error).toBe('API key validation failed');
        });

        test('handles network error', async () => {
            fetch.mockRejectedValueOnce(new Error('Network error'));

            await window.cloudProviderMethods.validateApiKey.call(context);

            expect(context.apiKeyState.valid).toBe(false);
            expect(context.apiKeyState.error).toBe('Network error');
        });
    });

    describe('saveReplicateToken', () => {
        test('requires non-empty token', async () => {
            context.tokenInput = '   ';

            await window.cloudProviderMethods.saveReplicateToken.call(context);

            expect(context.tokenError).toBe('API token is required');
            expect(fetch).not.toHaveBeenCalled();
        });

        test('sends token to API', async () => {
            context.tokenInput = 'r8_test_token';
            fetch.mockResolvedValueOnce({ ok: true });
            context.loadProviders = jest.fn();
            context.validateApiKey = jest.fn();

            await window.cloudProviderMethods.saveReplicateToken.call(context);

            expect(fetch).toHaveBeenCalledWith('/api/cloud/providers/replicate/token', {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ api_token: 'r8_test_token' }),
            });
        });

        test('clears input and shows success on save', async () => {
            context.tokenInput = 'r8_test_token';
            fetch.mockResolvedValueOnce({ ok: true });
            context.loadProviders = jest.fn();
            context.validateApiKey = jest.fn();

            await window.cloudProviderMethods.saveReplicateToken.call(context);

            expect(context.tokenInput).toBe('');
            expect(context.tokenSuccess).toBe(true);
            expect(window.showToast).toHaveBeenCalledWith('Replicate API token saved successfully', 'success');
        });

        test('sets error from response on failure', async () => {
            context.tokenInput = 'invalid_token';
            context.tokenSaving = false;
            context.tokenError = null;
            context.tokenSuccess = false;

            fetch.mockImplementationOnce(() => Promise.resolve({
                ok: false,
                json: () => Promise.resolve({ detail: 'Invalid token format' }),
            }));

            await window.cloudProviderMethods.saveReplicateToken.call(context);

            expect(context.tokenError).toBe('Invalid token format');
        });
    });

    describe('deleteReplicateToken', () => {
        test('requires confirmation', async () => {
            confirm.mockReturnValueOnce(false);

            await window.cloudProviderMethods.deleteReplicateToken.call(context);

            expect(fetch).not.toHaveBeenCalled();
        });

        test('sends DELETE request', async () => {
            confirm.mockReturnValueOnce(true);
            fetch.mockResolvedValueOnce({ ok: true });
            context.loadProviders = jest.fn();

            await window.cloudProviderMethods.deleteReplicateToken.call(context);

            expect(fetch).toHaveBeenCalledWith('/api/cloud/providers/replicate/token', {
                method: 'DELETE',
            });
        });

        test('clears API key state on success', async () => {
            confirm.mockReturnValueOnce(true);
            fetch.mockResolvedValueOnce({ ok: true });
            context.loadProviders = jest.fn();
            context.apiKeyState.valid = true;
            context.apiKeyState.userInfo = 'testuser';

            await window.cloudProviderMethods.deleteReplicateToken.call(context);

            expect(context.apiKeyState.valid).toBe(false);
            expect(context.apiKeyState.userInfo).toBeNull();
        });
    });

    describe('loadAvailableConfigs', () => {
        test('fetches and stores configs', async () => {
            const mockConfigs = ['config1', 'config2', 'config3'];

            fetch.mockImplementationOnce(() => Promise.resolve({
                ok: true,
                json: () => Promise.resolve({ configs: mockConfigs }),
            }));

            context.availableConfigs = [];

            await window.cloudProviderMethods.loadAvailableConfigs.call(context);

            expect(context.availableConfigs).toEqual(mockConfigs);
        });

        test('handles missing configs field', async () => {
            fetch.mockImplementationOnce(() => Promise.resolve({
                ok: true,
                json: () => Promise.resolve({}),
            }));

            context.availableConfigs = ['old'];

            await window.cloudProviderMethods.loadAvailableConfigs.call(context);

            expect(context.availableConfigs).toEqual([]);
        });
    });

    describe('loadPendingApprovals', () => {
        test('prevents concurrent loads', async () => {
            context.pendingApprovals.loading = true;

            await window.cloudProviderMethods.loadPendingApprovals.call(context);

            expect(fetch).not.toHaveBeenCalled();
        });

        test('counts blocked queue entries', async () => {
            const mockEntries = [
                { id: 1, status: 'blocked', requires_approval: true },
                { id: 2, status: 'running', requires_approval: true },
                { id: 3, status: 'completed', requires_approval: false },
                { id: 4, status: 'blocked', requires_approval: false },
            ];

            fetch.mockImplementationOnce(() => Promise.resolve({
                ok: true,
                json: () => Promise.resolve({ entries: mockEntries }),
            }));

            context.pendingApprovals = {
                loading: false,
                count: 0,
                lastLoaded: null,
            };

            await window.cloudProviderMethods.loadPendingApprovals.call(context);

            expect(context.pendingApprovals.count).toBe(1);
            expect(context.pendingApprovals.lastLoaded).toBeInstanceOf(Date);
        });

        test('sets loading state', async () => {
            fetch.mockResolvedValueOnce({
                ok: true,
                json: () => Promise.resolve({ entries: [] }),
            });

            const promise = window.cloudProviderMethods.loadPendingApprovals.call(context);
            expect(context.pendingApprovals.loading).toBe(true);

            await promise;
            expect(context.pendingApprovals.loading).toBe(false);
        });
    });
});

describe('Vast offer controls', () => {
    test('exclusions clear stale offers and selections without changing the pool', async () => {
        const vast = window.cloudVastMarketplace();
        vast.offers = [{id: 1, host_id: 31, geolocation: 'Shenzhen, cn'}, {id: 2, host_id: 32}];
        vast.checkedOfferIds = [1, 2];
        vast.offerCountry = 'China';
        vast.searchFilters = {pool: 'fast'};
        vast.writeVast = jest.fn().mockResolvedValue({pools: {fast: [31, 32]}, bans: {}, excluded_countries: ['CN']});
        await vast.updateHosts('excluded-countries/CN', 'PUT');
        expect(vast.offers.map(o => o.id)).toEqual([2]);
        expect(vast.checkedOfferIds).toEqual([2]);
        expect(vast.offerCountry).toBe('');
        expect(vast.searchFilters.pool).toBe('fast');
    });

    test('country totals count distinct known hosts with a reported country', () => {
        const vast = window.cloudVastMarketplace();
        vast.preferences.bans = {3: 'Unreliable'};
        vast.preferences.pools = {training: [4]};
        vast.instances = [{host_id: 1, geolocation: 'Oregon, US'}, {host_id: 2}, {host_id: 3, geolocation: 'CN'}];
        vast.offers = [{host_id: 1, geolocation: 'US'}, {host_id: 5, geolocation: 'US'}, {host_id: 6, geolocation: 'DE'}];
        expect(vast.knownHosts).toHaveLength(5);
        expect(vast.hostCountries.map(c => [c.code, c.count])).toEqual([['US', 2], ['DE', 1]]);
        expect(vast.countryFlag('US')).toBe('🇺🇸');
        expect(vast.rentalRate(0)).toBe('$0.0000/hr');
        expect(vast.rentalRate(null)).toBe('—');
        expect(vast.volumeRate(0.01)).toBe('$0.010000/hr · ~$7.20 for 30 days');
    });

    function poolSelection(can_register) {
        const vast = window.cloudVastMarketplace();
        vast.settings = {can_register};
        vast.searchFilters = {pool: 'First', num_gpus: 1, disk_gb: 120, min_hours: 6, min_vram_gb: 24};
        vast.$refs = {poolResultsDialog: {showModal: jest.fn()}};
        vast.offers = [
            {id: 12, host_id: 31, machine_id: 123, usd_per_hour: 0.3, gpu_name: 'RTX 4090'},
            {id: 13, host_id: 31, machine_id: 124, usd_per_hour: 0.5, gpu_name: 'RTX 4090'},
            {id: 14, host_id: 32, machine_id: 125, usd_per_hour: 1.2, gpu_name: 'H100'},
        ];
        vast.checkedOfferIds = [12, 13, 14];
        vast.bulkPoolName = '  Second  ';
        return vast;
    }

    test('page selection affects only matching rows, and bans and new searches discard stale checks', async () => {
        const vast = poolSelection(true);
        vast.offerQuery = '4090';
        vast.checkOfferPage(false);
        expect(vast.checkedOfferIds).toEqual([14]);
        expect(vast.pageSelection).toMatchObject({hidden: 1, partial: false, all: false});
        vast.checkOfferPage(true);
        vast.checkOfferPage(true);
        expect(vast.checkedOfferIds).toEqual([14, 12, 13]);
        vast.vastRequest = jest.fn().mockResolvedValue({pools: {First: [32]}, bans: {31: 'Unavailable'}});
        await vast.updateHosts('hosts/31/ban', 'PUT', {note: 'Unavailable'});
        expect(vast.checkedOfferIds).toEqual([14]);
        vast.workerMarketplace = 'vast';
        vast.vastPanel = 'offers';
        vast.$store = {trainer: {activeEnvironment: 'current'}};
        fetch.mockResolvedValueOnce({ok: true, json: async () => ({offers: vast.offers})});
        await vast.search();
        expect(vast.checkedOfferIds).toEqual([]);
        expect(vast.bulkPoolName).toBe('');
    });

    test('batch registers each machine once with the submitted search, keeping failed offers checked', async () => {
        const vast = poolSelection(true);
        const refreshed = jest.fn();
        window.addEventListener('worker-registered', refreshed);
        const preferences = {pools: {First: [31, 32], Second: [31]}};
        vast.vastRequest = jest.fn()
            .mockResolvedValueOnce({preferences, worker_id: 'new', token: 'one-time'})
            .mockRejectedValueOnce(new Error('Price changed'))
            .mockResolvedValueOnce({preferences: {pools: {...preferences.pools, Second: [31, 32]}}, worker_id: 'existing'});

        await Promise.all([vast.addSelectedToPool(), vast.addSelectedToPool()]);
        window.removeEventListener('worker-registered', refreshed);
        expect(refreshed).toHaveBeenCalledTimes(1);
        expect(vast.$refs.poolResultsDialog.showModal).toHaveBeenCalledTimes(1);
        const ids = new Set();
        expect(vast.vastRequest).toHaveBeenCalledTimes(3);
        vast.vastRequest.mock.calls.forEach(([url, options], i) => {
            const offer = vast.offers[i];
            expect(url).toBe('/api/cloud/providers/vast/workers');
            const body = JSON.parse(options.body);
            expect(body).toEqual({
                ...vast.searchFilters, deployment: 'manual', add_to_pool: 'Second',
                request_id: expect.stringMatching(/^[0-9a-f]{32}$/),
                offer_id: offer.id, host_id: offer.host_id, machine_id: offer.machine_id,
                max_usd_per_hour: offer.usd_per_hour,
            });
            ids.add(body.request_id);
        });
        expect(ids.size).toBe(3);
        expect(vast.preferences.pools.Second).toEqual([31, 32]);
        expect(vast.poolResults).toMatchObject([
            {worker_id: 'new', token: 'one-time'}, {error: 'Price changed'}, {worker_id: 'existing'},
        ]);
        expect(vast.checkedOfferIds).toEqual([13]);
    });

    test('bulk host-only access never requests worker credentials', async () => {
        const vast = poolSelection(false);
        vast.checkedOfferIds = [12, 14];
        vast.vastRequest = jest.fn().mockResolvedValue({pools: {Second: [31, 32]}});
        await vast.addSelectedToPool();
        expect(vast.vastRequest.mock.calls.map(([path, request]) => [path, request.method, JSON.parse(request.body)]))
            .toEqual([31, 32].map(id => ['/api/cloud/providers/vast/hosts/' + id + '/pool', 'PUT', {pool: 'Second'}]));
        expect(vast.checkedOfferIds).toEqual([]);
    });

    test('users without worker management can still save the host without creating credentials', async () => {
        const vast = window.cloudVastMarketplace();
        vast.poolName = '  Training ';
        vast.settings = {can_register: false};
        vast.updateHosts = jest.fn();
        vast.registerVastWorker = jest.fn();
        await vast.addOfferToPool({host_id: 31});
        expect(vast.updateHosts).toHaveBeenCalledWith('hosts/31/pool', 'PUT', {pool: 'Training'});
        expect(vast.registerVastWorker).not.toHaveBeenCalled();
    });

    test('adding to a different pool keeps the initial search constraints and cannot rent', async () => {
        const vast = window.cloudVastMarketplace();
        vast.settings = {can_register: true};
        vast.poolName = 'Second';
        vast.searchFilters = {pool: 'First', num_gpus: 2, disk_gb: 120, min_hours: 6, min_vram_gb: 24};
        vast.$refs = {workerDialog: {showModal: jest.fn()}};
        vast.vastRequest = jest.fn().mockResolvedValue({
            worker_id: 'vast-test', preferences: {pools: {First: [31], Second: [31]}},
        });
        const offer = {id: 12, host_id: 31, machine_id: 123, usd_per_hour: 0.3};
        await Promise.all([vast.addOfferToPool(offer), vast.addOfferToPool(offer)]);
        expect(vast.vastRequest).toHaveBeenCalledTimes(1);
        const [url, options] = vast.vastRequest.mock.calls[0];
        expect(url).toBe('/api/cloud/providers/vast/workers');
        expect(JSON.parse(options.body)).toMatchObject({
            ...vast.searchFilters, deployment: 'manual', pool: 'First', add_to_pool: 'Second',
        });
        expect(vast.preferences.pools.Second).toEqual([31]);
        expect(vast.poolName).toBe('');
    });


    test.each([
        [[1, 2, 4, 8], true, [1, 2, 4, 8]],
        [[50, 100, 250, 500], false, [1, 59, 185, 500]],
    ])('dial angles round-trip values on the %j scale', (stops, discrete, values) => {
        const vast = window.cloudVastMarketplace();
        const currentTarget = {getBoundingClientRect: () => ({left: 10, top: 20, width: 144, height: 144})};
        for (const value of values) {
            const angle = (vast.dialLevel(value, stops) * 270 - 135) * Math.PI / 180;
            const event = {currentTarget, clientX: 82 + 57 * Math.sin(angle), clientY: 92 - 57 * Math.cos(angle)};
            expect(vast.dialValue(event, stops, discrete)).toBe(value);
        }
        expect(vast.dialLevel(1024, stops)).toBe(1);
        expect(vast.dialLevel(null, stops)).toBe(0);
    });

    test('compares rates across pages and omits unavailable transfer estimates', () => {
        const vast = window.cloudVastMarketplace();
        vast.searchFilters = {min_vram_gb: 24};
        vast.offersPerPage = 1;
        vast.offers = [
            {gpu_name: 'A', usd_per_hour: 1, upload_usd_per_tib: 2},
            {gpu_name: 'B', usd_per_hour: 4, upload_usd_per_tib: null},
        ];
        expect(vast.visibleOffers[0].priceShare).toBe(25);
        vast.uploadTiB = 0.5;
        expect(vast.lowestOfferCost).toMatchObject({hourly: '$2.000/hr', baseShare: 50});
        expect(vast.visibleOffers[0].priceShare).toBe(100);
        vast.offerPage = 2;
        expect(vast.visibleOffers[0].priceShare).toBe(0);
        vast.offerQuery = 'unavailable';
        expect(vast.lowestOfferCost).toBeNull();
    });
});

describe('Vast disk estimates', () => {
    test.each([
        [{disk_gb: 32}, 32],
        [{disk_gb: 32, partial: true}, 60],
        [{disk_gb: 80, cache_partial: true}, 80],
        [{error: 'Environment unavailable'}, 60],
    ])('applies automatic sizing from %o', async (result, expected) => {
        const vast = window.cloudVastMarketplace();
        vast.$store = {trainer: {activeEnvironment: 'current'}};
        window.requestDiskEstimate = jest.fn().mockResolvedValue(result);
        await vast.estimateDisk();
        expect(vast.diskGB).toBe(expected);
        expect(vast.disk).toEqual(result);
    });

    test('preserves an edit made while automatic sizing is pending', async () => {
        const vast = window.cloudVastMarketplace();
        vast.$store = {trainer: {activeEnvironment: 'current'}};
        window.requestDiskEstimate = jest.fn().mockResolvedValue({disk_gb: 80});
        const pending = vast.estimateDisk();
        vast.diskGB = 123;
        await pending;
        expect(vast.diskGB).toBe(123);
    });

    test.each(['success', 'error'])('ignores a late %s after switching environments', async outcome => {
        const vast = window.cloudVastMarketplace();
        vast.$store = {trainer: {activeEnvironment: 'first'}};
        window.requestDiskEstimate = jest.fn();
        if (outcome === 'success') window.requestDiskEstimate.mockResolvedValue({environment: 'first'});
        else window.requestDiskEstimate.mockRejectedValue(new Error('Missing configuration'));

        const pending = vast.estimateDisk(document.createElement('form'));
        vast.$store.trainer.activeEnvironment = 'second';
        await pending;

        expect(vast.disk).toBeNull();
        expect(vast.estimatingDisk).toBe(false);
    });
});

describe('Vast worker readiness', () => {
    beforeEach(() => jest.useFakeTimers());
    afterEach(() => jest.useRealTimers());

    test('tracks scheduling status, clears stale readiness on error and stops when closed', async () => {
        const vast = window.cloudVastMarketplace();
        const state = vast.workerConnection({worker_id: 'vast-demo', deployment: 'running'});
        state.vastRequest = jest.fn()
            .mockResolvedValueOnce({connected: true, status: 'busy'})
            .mockResolvedValueOnce({connected: true, status: 'idle'})
            .mockRejectedValueOnce(new Error('Offline'));

        await state.init();
        expect(state.ready).toBe(false);
        expect(state.message).toContain('busy');
        await jest.advanceTimersByTimeAsync(5000);
        expect(state.ready).toBe(true);
        await jest.advanceTimersByTimeAsync(5000);
        expect(state.ready).toBe(false);
        expect(state.message).toContain('Retrying');

        state.destroy();
        await jest.advanceTimersByTimeAsync(5000);
        expect(state.vastRequest).toHaveBeenCalledTimes(3);
        expect(state.vastRequest.mock.calls[0][1].signal.aborted).toBe(true);
    });
});

describe('Vast GPU search preferences', () => {
    test('restores the submitted values for the current user and keeps edits during settings refreshes', () => {
        const vast = window.cloudVastMarketplace();
        vast.currentUser = {id: 41};
        vast.restoreSearch();
        vast.minHours = 36;
        vast.rememberSearch();
        vast.minHours = 72;
        vast.restoreSearch();
        expect(vast.minHours).toBe(72);

        vast.currentUser = {id: 42};
        vast.restoreSearch();
        expect(vast.minHours).toBe(6);
        vast.currentUser = {id: 41};
        vast.restoreSearch();
        expect(vast.minHours).toBe(36);
    });
});
