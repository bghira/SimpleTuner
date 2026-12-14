/**
 * Connection & Auth State Factory
 *
 * State for user auth, polling intervals, and SSE connection.
 */

window.cloudConnectionStateFactory = function() {
    return {
        pollingInterval: null,
        sseConnection: {
            status: 'unknown',  // 'connected', 'disconnected', 'reconnecting', 'unknown'
            message: '',
            lastUpdated: null,
        },
    };
};
