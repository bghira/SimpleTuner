require('../../simpletuner/static/js/modules/cloud/state/queue-state.js');
require('../../simpletuner/static/js/modules/cloud/queue.js');
require('../../simpletuner/static/js/modules/job_queue.js');

let queue;

beforeEach(() => {
    fetch.mockReset();
    queue = window.jobQueueManager();
    queue.$store = {cloudAuth: {shouldShowAdminTab: true}};
    queue.$refs = {logsModal: {showModal: jest.fn()}};
    queue.$nextTick = callback => callback();
    window.UIHelpers = {writeToClipboard: jest.fn()};
    window.showToast = jest.fn();
});

test('provider labels survive completion without changing worker controls', () => {
    for (const status of ['pending', 'running', 'completed', 'failed']) {
        const job = {provider: 'worker', status, worker_providers: ['vast', 'vast']};
        expect(queue.providerLabel(job)).toBe('Vast.ai');
        expect(queue.executionTarget(job).label).toBe('GPU worker');
        expect(queue.providerLabel({...job, worker_providers: ['vast', 'worker']})).toBe('Vast.ai + worker');
    }
    expect(queue.providerLabel({provider: 'worker'})).toBe('worker');
    expect(queue.providerLabel({provider: 'replicate'})).toBe('replicate');
});

test('a late poll cannot replace runtime for a new execution filter and period', async () => {
    let resolve;
    fetch.mockReturnValueOnce(new Promise(done => { resolve = done; }));
    const poll = queue.loadJobs(true);
    queue.typeFilter = 'local';
    queue.providerFilter = 'worker';
    queue.runtimeDays = 7;
    const result = (source, hours) => ({
        ok: true,
        json: async () => ({
            jobs: [], total_runtime_hours: hours, runtime_by_source: {[source]: hours},
            total_gpu_hours: hours * 4, gpu_hours_by_source: {[source]: hours * 4},
            gpu_hours_incomplete: source === 'local',
        }),
    });
    fetch.mockResolvedValueOnce(result('worker', 2.5));
    await queue.loadJobs();
    const url = new URL(fetch.mock.calls.at(-1)[0], window.location.origin);
    expect(url.searchParams.get('runtime_days')).toBe('7');
    expect(url.searchParams.get('provider')).toBe('worker');
    resolve(result('local', 8));
    await poll;
    expect(queue.totalRuntimeHours).toBe(2.5);
    expect(queue.runtimeBySource).toEqual({worker: 2.5});
    expect(queue.totalGpuHours).toBe(10);
    expect(queue.gpuHoursBySource).toEqual({worker: 10});
    expect(queue.gpuHoursIncomplete).toBe(false);
});

test('Running keeps queue badges live across search, polling and jobs older than the history page', async () => {
    queue.pageSize = 2;
    queue.typeFilter = 'local';
    queue.providerFilter = 'worker';
    queue.adminUserFilter = '7';
    queue.runtimeDays = 30;
    const job = (job_id, status) => ({job_id, status, provider: 'worker', user_id: 7});
    const history = [job('study-done', 'completed'), job('other', 'failed')];
    let active = [job('study-active', 'running')];
    queue.queuePendingJobs = [job('study-next', 'pending')];
    queue.queueBlockedJobs = [job('review', 'blocked')];
    fetch.mockImplementation(async url => {
        const params = new URL(url, window.location.origin).searchParams;
        const running = params.get('status') === 'running';
        return {ok: true, json: async () => ({
            jobs: running ? active : history,
            total_runtime_hours: running ? active.length : 12,
            total_gpu_hours: running ? active.length * 2 : 42,
        })};
    });
    const counts = () => ['all', 'running', 'queued', 'approval'].map(view => queue.jobsForView(view).length);
    await queue.loadJobs();
    expect(counts()).toEqual([5, 1, 1, 1]);
    expect(queue.totalRuntimeHours).toBe(12);
    expect(queue.totalGpuHours).toBe(42);

    queue.queueView = 'running';
    await queue.loadJobs();
    expect(counts()).toEqual([5, 1, 1, 1]);
    expect(queue.filteredJobs).toEqual(active);
    expect(queue.totalRuntimeHours).toBe(1);
    expect(queue.totalGpuHours).toBe(2);
    for (const [url] of fetch.mock.calls) {
        const params = new URL(url, window.location.origin).searchParams;
        expect(Object.fromEntries(params)).toMatchObject({job_type: 'local', provider: 'worker', user_id: '7', limit: '2'});
    }
    queue.jobSearchQuery = 'STUDY';
    expect(counts()).toEqual([3, 1, 1, 0]);
    active = [];
    await queue.loadJobs(true);
    expect(queue.filteredJobs).toEqual([]);
    expect(counts()).toEqual([2, 0, 1, 0]);
    expect(queue.totalRuntimeHours).toBe(0);
    expect(queue.totalGpuHours).toBe(0);
});

test('copy skips loading, empty and failed log responses', async () => {
    queue.logs = 'previous job';
    fetch.mockResolvedValueOnce({ok: true, json: async () => ({logs: ''})});
    const loading = queue.viewLogs('empty');
    await queue.copyLogs();
    await loading;
    await queue.copyLogs();
    fetch.mockResolvedValueOnce({ok: false, status: 503});
    await queue.viewLogs('failed');
    expect(queue.logsError).toContain('Failed to load logs');
    await queue.copyLogs();
    expect(window.UIHelpers.writeToClipboard).not.toHaveBeenCalled();
});

test('a late response cannot replace the selected job’s logs', async () => {
    let resolve;
    fetch.mockReturnValueOnce(new Promise(done => { resolve = done; }));
    const previous = queue.viewLogs('first');
    const logs = 'line one\n  line two\n';
    fetch.mockResolvedValueOnce({ok: true, json: async () => ({logs})});
    await queue.viewLogs('second');
    resolve({ok: true, json: async () => ({logs: 'old logs'})});
    await previous;
    await queue.copyLogs();
    expect(window.UIHelpers.writeToClipboard).toHaveBeenCalledWith(logs);
    expect(window.showToast).toHaveBeenCalledWith('Job logs copied', 'success');
});

test('clipboard denial leaves the logs available for manual copying', async () => {
    queue.logs = 'training output';
    window.UIHelpers.writeToClipboard.mockRejectedValueOnce(new Error('Denied'));
    await queue.copyLogs();
    expect(window.showToast).toHaveBeenCalledWith(expect.stringContaining('manually'), 'error');
    expect(queue.logs).toBe('training output');
});

describe('job project identity', () => {
    test.each([
        [{ tracker_project_name: 'portraits', tracker_run_name: 'run' }, 'portraits / run'],
        [{ runtime_config: { '--tracker_project_name': 'portraits', '--tracker_run_name': 'run' } }, 'portraits / run'],
        [{ runtime_config: { tracker_project_name: 'portraits', tracker_run_name: 'run' } }, 'portraits / run'],
        [{ run_name: 'legacy-run' }, 'legacy-run'],
    ])('uses persisted tracker identity %j', (metadata, expected) => {
        expect(queue.jobDisplayName({ job_id: '123456789', config_name: 'config', metadata })).toBe(expected);
    });
});

test('project name search distinguishes jobs with the same run name', () => {
    const jobs = ['portraits', 'landscapes'].map(project => ({
        job_id: project, config_name: 'config', status: 'failed',
        metadata: { runtime_config: { tracker_project_name: project, tracker_run_name: 'run' } },
    }));
    queue.jobs = jobs;
    queue.jobSearchQuery = 'LANDSCAPES';
    expect(queue.filteredJobs.map(job => job.job_id)).toEqual(['landscapes']);
});

test('clearing a search can never clear unmatched or unloaded history', async () => {
    queue.jobs = [
        {job_id: 'one', config_name: 'Portrait', status: 'completed'},
        {job_id: 'two', config_name: 'Still life', status: 'completed'},
    ];
    queue.jobSearchQuery = 'portrait';
    queue.$refs = {clearDialog: {showModal: jest.fn()}};
    fetch.mockResolvedValueOnce({ok: true, json: async () => ['one', 'two', 'three']});
    await queue.openClearDialog();
    expect(queue.clearIds).toEqual(['one']);
});

test('users see only their own requests and queue positions', () => {
    queue.$store = {cloudAuth: {currentUser: {id: 1}, shouldShowAdminTab: false}};
    queue.queuePendingJobs = queue.queueBlockedJobs = [{user_id: 2, position: 1}, {user_id: 1, position: 2}];
    expect(queue.visibleBlockedJobs).toEqual([{user_id: 1, position: 2}]);
    expect(queue.visiblePendingJobs[0].position).toBe(2);
    queue.$store.cloudAuth.shouldShowAdminTab = true;
    expect(queue.visiblePendingJobs).toHaveLength(2);
    expect(queue.visibleBlockedJobs).toHaveLength(2);
});

test('Replicate sync uses the provider response and reloads the unified list once', async () => {
    queue.loadJobs = jest.fn();
    fetch.mockResolvedValueOnce({ok: true, json: async () => ({message: 'Discovered 2 new jobs from Replicate'})});
    await Promise.all([queue.syncJobs(), queue.syncJobs()]);
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(fetch).toHaveBeenCalledWith('/api/cloud/jobs/sync', {method: 'POST'});
    expect(window.showToast).toHaveBeenCalledWith('Discovered 2 new jobs from Replicate', 'success');
    expect(queue.loadJobs).toHaveBeenCalledTimes(1);
    expect(queue.syncing).toBe(false);
});

test('returning from a poll keeps selected details current and clears a disappeared selection', async () => {
    queue.selectJob({job_id: 'one', status: 'running'});
    fetch.mockResolvedValueOnce({ok: true, json: async () => ({jobs: [{job_id: 'one', status: 'completed'}]})});
    await queue.loadJobs(true);
    expect(queue.selectedJob.status).toBe('completed');
    fetch.mockResolvedValueOnce({ok: true, json: async () => ({jobs: []})});
    await queue.loadJobs(true);
    expect(queue.selectedJob).toBeNull();
});

test.each(['cancel', 'delete'])('%s respects confirmation and updates history', async (action) => {
    window.confirm = jest.fn().mockReturnValueOnce(false).mockReturnValueOnce(true);
    queue.loadJobs = jest.fn();
    fetch.mockResolvedValueOnce({ok: true});
    await queue[action + 'Job']('abc');
    expect(fetch).not.toHaveBeenCalled();
    await queue[action + 'Job']('abc');
    expect(fetch).toHaveBeenCalledWith('/api/cloud/jobs/abc' + (action === 'cancel' ? '/cancel' : ''),
        {method: action === 'cancel' ? 'POST' : 'DELETE'});
    expect(queue.loadJobs).toHaveBeenCalledTimes(1);
});

test('log filters apply together without changing the original copy', async () => {
    queue.logs = 'INFO saving\nWARNING save failed\nERROR failed\n';
    queue.logSearch = 'FAILED';
    queue.logLevel = 'WARN';
    expect(queue.filteredLogs).toBe('WARNING save failed');
    await queue.copyLogs();
    expect(window.UIHelpers.writeToClipboard).toHaveBeenCalledWith(queue.logs);
});

test('only running cloud jobs request inline progress', async () => {
    const jobs = [
        {job_id: 'cloud', job_type: 'cloud', status: 'running'},
        {job_id: 'local', job_type: 'local', status: 'running'},
        {job_id: 'done', job_type: 'cloud', status: 'completed'},
    ];
    fetch.mockResolvedValueOnce({ok: true, json: async () => ({jobs})});
    const progress = jest.spyOn(queue, 'loadCloudProgress').mockResolvedValue();
    await queue.loadJobs();
    expect(progress).toHaveBeenCalledTimes(1);
    expect(progress).toHaveBeenCalledWith(jobs[0]);
});

test('closing the queue before the initial response prevents a background poller', async () => {
    window.waitForAuthReady = jest.fn().mockResolvedValue(true);
    queue.loadHeroCTAState = queue.refreshQueuePanel = jest.fn();
    queue.loadJobs = jest.fn(() => queue.destroy());
    queue.startPolling = jest.fn();
    await queue.init();
    expect(queue.loadJobs).toHaveBeenCalledTimes(1);
    expect(queue.startPolling).not.toHaveBeenCalled();
});

test('a scheduled job appears once and keeps history metadata and queue position', () => {
    queue.jobs = [{job_id: 'one', status: 'pending', hardware_type: 'A100'}];
    queue.queuePendingJobs = [{job_id: 'one', status: 'pending', position: 3}];
    expect(queue.filteredJobs).toHaveLength(1);
    expect(queue.selectedJob).toMatchObject({hardware_type: 'A100', position: 3, status: 'queued'});
    queue.queueView = 'queued';
    expect(queue.canClearHistory).toBe(false);
});

test('scheduler entries keep their execution target before job history arrives', () => {
    queue.queuePendingJobs = ['local', 'worker', 'kubeflow', 'replicate'].map(provider => (
        {job_id: provider, provider, status: 'pending'}
    ));
    queue.typeFilter = 'local';
    expect(queue.filteredJobs.map(job => queue.executionTarget(job).label)).toEqual(['Local', 'GPU worker', 'Kubeflow']);
    queue.typeFilter = 'cloud';
    expect(queue.filteredJobs.map(job => queue.executionTarget(job).label)).toEqual(['Cloud']);
});

test('review permission and scheduling permission are independent', () => {
    queue.$store = {cloudAuth: {currentUser: {permissions: ['queue.approve']}}};
    expect(queue.canApprove).toBe(true);
    expect(queue.canManage).toBe(false);
});
