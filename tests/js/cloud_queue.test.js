require('../../simpletuner/static/js/modules/cloud/state/queue-state.js');
require('../../simpletuner/static/js/modules/cloud/queue.js');
require('../../simpletuner/static/js/modules/job_queue.js');

describe('scheduler and approval operations', () => {
    let context;

    beforeEach(() => {
        window.showToast = jest.fn();
        global.confirm = jest.fn(() => true);
        fetch.mockReset();
        context = window.jobQueueManager();
        context.$store = {cloudAuth: {shouldShowAdminTab: true}};
        context.$refs = {
            approvalDialog: {showModal: jest.fn(), close: jest.fn()},
            cleanup: {close: jest.fn()},
            limits: {focus: jest.fn()},
            queueToggle: {focus: jest.fn()},
        };
        context.$nextTick = fn => fn();
        context.loadJobs = context.refreshQueuePanel = jest.fn();
        context.queueStats = {max_concurrent: 5, user_max_concurrent: 2, team_max_concurrent: 10, enable_fair_share: false};
        context.setLimits(context.queueStats);
    });

    test('closing the scheduler cannot be undone by a late response', async () => {
        let resolve;
        fetch.mockReturnValueOnce(new Promise(done => { resolve = done; }));
        const pending = context.loadQueueEntries('pending');
        context.fetchPollingStatus = jest.fn();
        context.toggleQueuePanel();
        context.toggleQueuePanel();
        resolve({ok: true, json: async () => ({entries: [{job_id: 'mine', position: 1}]})});
        await pending;
        expect(context.showQueuePanel).toBe(false);
        expect(context.visiblePendingJobs[0].position).toBe(1);
    });

    test('paging approval requests includes later pages and excludes non-approval blocks', async () => {
        const row = {status: 'blocked', requires_approval: true};
        fetch.mockResolvedValueOnce({ok: true, json: async () => ({
            entries: Array.from({length: 200}, (_, i) => ({...row, job_id: String(i)}))
        })}).mockResolvedValueOnce({ok: true, json: async () => ({
            entries: [{...row, job_id: 'last'}, {...row, requires_approval: false}, {...row, status: 'running'}]
        })});
        await context.loadQueueEntries('blocked');
        expect(fetch).toHaveBeenLastCalledWith('/api/queue?status=blocked&limit=200&offset=200');
        expect(context.visibleBlockedJobs).toHaveLength(201);
        expect(context.visibleBlockedJobs.at(-1).job_id).toBe('last');
    });

    test('latest queue refresh wins even when earlier requests finish last', async () => {
        let resolve;
        fetch.mockReturnValueOnce(new Promise(done => { resolve = done; }));
        const earlier = context.loadQueueEntries('pending');
        fetch.mockResolvedValueOnce({ok: true, json: async () => ({entries: [{job_id: 'current'}]})});
        await context.loadQueueEntries('pending');
        resolve({ok: true, json: async () => ({entries: [{job_id: 'stale'}]})});
        await earlier;
        expect(context.queuePendingJobs).toEqual([{job_id: 'current'}]);
    });

    test('refresh updates usage while retaining unsaved changes', async () => {
        context.queueSettings.max_concurrent = 8;
        fetch.mockResolvedValueOnce({ok: true, json: async () => ({...context.queueStats, running: 3})});
        await context.refreshQueueStats();
        expect(context.queueSettings.max_concurrent).toBe(8);
        expect(context.queueStats.running).toBe(3);
        expect(context.limitsChanged).toBe(true);
    });

    describe('refreshQueueStats', () => {
        test('fetches queue stats from API', async () => {
            const mockStats = {
                pending: 5,
                running: 2,
                blocked: 1,
                max_concurrent: 10,
                user_max_concurrent: 3,
                team_max_concurrent: 15,
                enable_fair_share: true,
            };

            fetch.mockResolvedValueOnce({
                ok: true,
                json: () => Promise.resolve(mockStats),
            });

            await context.refreshQueueStats();

            expect(fetch).toHaveBeenCalledWith('/api/queue/stats');
            expect(context.queueStats.pending).toBe(5);
            expect(context.queueStats.running).toBe(2);
            expect(context.queueSettings.max_concurrent).toBe(10);
            expect(context.queueSettings.enable_fair_share).toBe(true);
        });

        test('handles API errors gracefully', async () => {
            fetch.mockRejectedValueOnce(new Error('Network error'));

            // Should not throw
            await expect(context.refreshQueueStats()).resolves.not.toThrow();
            expect(context.loadingQueueStats).toBe(false);
        });

    });

    describe('updateConcurrencyLimits', () => {
        beforeEach(() => { context.queueSettings.max_concurrent = 7; });
        test('sends updated settings to API', async () => {
            context.queueSettings = {
                max_concurrent: 8,
                user_max_concurrent: 4,
                team_max_concurrent: 20,
                enable_fair_share: true,
            };

            fetch.mockResolvedValueOnce({
                ok: true,
                json: () => Promise.resolve(context.queueSettings),
            });

            await context.updateConcurrencyLimits();

            expect(fetch).toHaveBeenCalledWith(
                '/api/queue/concurrency',
                expect.objectContaining({
                    method: 'POST',
                    body: JSON.stringify({
                        max_concurrent: 8,
                        user_max_concurrent: 4,
                        team_max_concurrent: 20,
                        enable_fair_share: true,
                    }),
                })
            );
        });

        test('shows success toast on success', async () => {
            window.showToast = jest.fn();

            fetch.mockResolvedValueOnce({
                ok: true,
                json: () => Promise.resolve({ max_concurrent: 10 }),
            });

            await context.updateConcurrencyLimits();

            expect(window.showToast).toHaveBeenCalledWith('Queue settings updated', 'success');
            expect(context.queueStats.max_concurrent).toBe(context.queueSettings.max_concurrent);

            delete window.showToast;
        });

        test('shows error toast on failure', async () => {
            window.showToast = jest.fn();

            fetch.mockResolvedValueOnce({
                ok: false,
                json: () => Promise.resolve({ detail: 'Invalid settings' }),
            });

            await context.updateConcurrencyLimits();

            expect(window.showToast).toHaveBeenCalledWith('Invalid settings', 'error');

            delete window.showToast;
        });
    });

    describe('processQueue', () => {
        test('triggers queue processing', async () => {
            fetch.mockResolvedValueOnce({
                ok: true,
                json: () => Promise.resolve({ dispatched: 3 }),
            });

            window.showToast = jest.fn();

            await context.processQueue();

            expect(fetch).toHaveBeenCalledWith(
                '/api/queue/process',
                expect.objectContaining({ method: 'POST' })
            );
            expect(window.showToast).toHaveBeenCalledWith('Dispatched 3 job(s)', 'success');

            delete window.showToast;
        });

        test('prevents concurrent processing', async () => {
            context.processingQueue = true;

            await context.processQueue();

            expect(fetch).not.toHaveBeenCalled();
        });
    });

    describe('cleanupQueue', () => {
        beforeEach(() => {
            // Mock confirm to return true
            global.confirm = jest.fn(() => true);
        });

        test('sends cleanup request with days parameter', async () => {
            context.cleanupDays = 14;

            fetch.mockResolvedValueOnce({
                ok: true,
                json: () => Promise.resolve({ deleted: 5 }),
            });

            window.showToast = jest.fn();

            await context.cleanupQueue();

            expect(fetch).toHaveBeenCalledWith(
                '/api/queue/cleanup?days=14',
                expect.objectContaining({ method: 'POST' })
            );
            expect(context.lastCleanupResult).toEqual({ deleted: 5 });
            expect(window.showToast).toHaveBeenCalledWith('Cleaned up 5 entries', 'success');

            delete window.showToast;
        });

        test.each([0, 366, 1.5, null])('rejects invalid age %s', async days => {
            context.cleanupDays = days;
            await context.cleanupQueue();

            expect(fetch).not.toHaveBeenCalled();
        });

        test('prevents concurrent cleanup', async () => {
            context.cleaningQueue = true;

            await context.cleanupQueue();

            expect(fetch).not.toHaveBeenCalled();
        });
    });

    describe('cancelQueuedJob', () => {
        beforeEach(() => {
            global.confirm = jest.fn(() => true);
        });

        test('sends cancel request', async () => {
            fetch.mockResolvedValueOnce({
                ok: true,
                json: () => Promise.resolve({}),
            });

            window.showToast = jest.fn();

            await context.cancelQueuedJob('job-123');

            expect(fetch).toHaveBeenCalledWith(
                '/api/queue/job-123/cancel',
                expect.objectContaining({ method: 'POST' })
            );
            expect(window.showToast).toHaveBeenCalledWith('Job cancelled', 'success');

            delete window.showToast;
        });

        test('requires confirmation', async () => {
            global.confirm = jest.fn(() => false);

            await context.cancelQueuedJob('job-123');

            expect(fetch).not.toHaveBeenCalled();
        });
    });

    test.each([
        ['approve', '', '/api/queue/job-1/approve'],
        ['reject', 'Too expensive', '/api/queue/job-1/reject?reason=Too%20expensive'],
    ])('%s closes the review and updates both job lists', async (action, reason, url) => {
        context.refreshQueuePanel = jest.fn();
        fetch.mockResolvedValueOnce({ok: true, json: async () => ({success: true})});
        context.openApprovalModal(action, {job_id: 'job-1'});
        expect(context.$refs.approvalDialog.showModal).toHaveBeenCalled();
        context.approvalModal.reason = reason;
        await context.submitApprovalAction();
        expect(fetch).toHaveBeenCalledWith(url, {method: 'POST'});
        expect(context.$refs.approvalDialog.close).toHaveBeenCalled();
        expect(context.refreshQueuePanel).toHaveBeenCalled();
        expect(context.loadJobs).toHaveBeenCalled();
    });

    test('empty reasons and unsuccessful requests keep the review open', async () => {
        context.openApprovalModal('reject', {job_id: 'job-1'});
        context.approvalModal.reason = ' ';
        await context.submitApprovalAction();
        expect(fetch).not.toHaveBeenCalled();
        context.approvalModal.reason = 'Budget';
        fetch.mockResolvedValueOnce({ok: false, json: async () => ({detail: 'Not allowed'})});
        await context.submitApprovalAction();
        expect(window.showToast).toHaveBeenCalledWith('Not allowed', 'error');
        expect(context.$refs.approvalDialog.close).not.toHaveBeenCalled();
        expect(context.approvalModal.processing).toBe(false);
    });
});
