/**
 * Cloud Dashboard State Composition
 *
 * Composes all state factory modules into a single state object.
 * This file must be loaded after all state modules.
 */

window.cloudStateFactory = function(initialData) {
    const initial = initialData || {};

    // Compose all state modules
    return {
        // First-run setup state
        setupState: window.cloudSetupStateFactory(),

        // Provider configuration state
        ...window.cloudProviderStateFactory(),

        // Metrics and billing state
        ...window.cloudMetricsStateFactory(),

        // Publishing and config state (requires initial data for webhook_url)
        ...window.cloudPublishingStateFactory(initial),

        // System health and status state
        ...window.cloudSystemStatusStateFactory(),

        // Upload and submission state
        ...window.cloudUploadStateFactory(),

        // UI toggles and display settings
        ...window.cloudUIStateFactory(),

        // Modal states
        ...window.cloudModalsStateFactory(),

        // Auth and connection state
        ...window.cloudConnectionStateFactory(),
    };
};
