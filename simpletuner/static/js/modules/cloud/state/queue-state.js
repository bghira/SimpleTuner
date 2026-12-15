/**
 * Queue State Factory
 *
 * State for job queue management and settings.
 */

window.cloudQueueStateFactory = function() {
    return {
        showQueuePanel: false,
        schedulerTab: 'limits',
        queueStats: null,
        queueSettings: {},
        savedSettings: {},
        statsRequest: 0,
        queueRequests: { pending: 0, blocked: 0 },
        queueErrors: { pending: false, blocked: false, stats: false },
        queuePendingJobs: [],
        queueBlockedJobs: [],
        loadingQueueStats: false,
        savingQueueSettings: false,
        processingQueue: false,
        cleaningQueue: false,
        cleanupDays: 30,
        lastCleanupResult: null,
        pollingStatus: { active: false, preference: null, loading: false },
        approvalModal: { action: null, job: null, reason: '', processing: false },
        syncing: false,
    };
};
