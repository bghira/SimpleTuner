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
