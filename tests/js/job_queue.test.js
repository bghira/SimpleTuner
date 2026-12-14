require('../../simpletuner/static/js/modules/job_queue.js');

let queue;

beforeEach(() => {
    queue = window.jobQueueManager();
    queue.logsModal = {show: jest.fn()};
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
        json: async () => ({jobs: [], total_runtime_hours: hours, runtime_by_source: {[source]: hours}}),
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
