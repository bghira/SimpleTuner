/**
 * UI State Factory
 *
 * State for UI toggles, onboarding, hints, and display settings.
 */

window.cloudUIStateFactory = function() {
    return {
        showAdvancedSettings: false,
        showWebhookSecuritySettings: false,
        settingsSection: null,
        replicateDetail: '',
        detailTrigger: null,
        hints: {
            git_dismissed: false,
        },
        onboarding: {
            data_understood: false,
            results_understood: false,
            cost_understood: false,
        },
        quickCostLimitEnabled: false,
        quickCostLimitAmount: 50,
        quickCostLimitPeriod: 'monthly',
    };
};
