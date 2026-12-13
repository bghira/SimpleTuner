require('../../simpletuner/static/js/worker-group.js');

describe('Hardware worker selection', () => {
    const first = {id: 'lead', name: 'Studio', gpu: 'H200', multinode_gpus: 8, status: 'busy'};
    const second = {
        id: 'gpu-42', name: 'Training node', provider: 'vast', gpu: 'H200', multinode_gpus: 4,
        status: 'idle', address: 'node.example', output_default: 'Return to orchestrator',
    };

    test('a connected Vast worker qualifies and pair availability tracks the live inventory', () => {
        const group = window.hardwareWorkerGroup();
        expect(group.hasCompatiblePair()).toBe(false);
        group.workers = [first, second];
        expect(group.hasCompatiblePair()).toBe(true);
        group.selected = [first.id];
        expect(group.compatible(second)).toBe(true);
        group.workers = [first, {...second, gpu: 'L40S'}];
        expect(group.hasCompatiblePair()).toBe(false);
        expect(group.selectionIssue(group.workers[1])).toMatch(/mixed GPU/);
        group.allowMixedGpuModels = true;
        expect(group.hasCompatiblePair()).toBe(true);
        group.workers = [first, {...second, lifetime_limited: true}];
        expect(group.hasCompatiblePair()).toBe(false);
        expect(group.selectionIssue(group.workers[1])).toMatch(/lifetime/);
    });

    test.each(['on_demand', 'starting'])('%s rentals can launch alone from Run', status => {
        const worker = {...second, status, multinode_gpus: 0};
        const hardware = window.hardwareWorkerGroup();
        expect(hardware.compatible(worker)).toBe(false);
        expect(hardware.selectionIssue(worker)).toMatch(/connect/);
        const picker = window.workerGroupSelection(true);
        picker.workers = [worker, first];
        expect(picker.compatible(worker)).toBe(true);
        picker.selected = [worker.id];
        expect(picker.compatible(first)).toBe(false);
    });

    test('filter terms match across fields without changing the selected group', () => {
        const group = window.hardwareWorkerGroup();
        group.workers = [first, second];
        group.selected = [first.id, second.id];
        for (const query of ['  VaSt.ai   h200 ', 'gpu-42', 'node.example', 'orchestrator', 'available', 'idle training']) {
            group.workerQuery = query;
            expect(group.filteredWorkers).toEqual([second]);
        }
        group.workerQuery = 'no matches';
        expect(group.filteredWorkers).toEqual([]);
        expect(group.workerListSummary).toBe('No matching workers.');
        expect(group.hasCompatiblePair()).toBe(true);
        expect(group.groupSummary()).toContain('8 GPUs total');
        group.workerQuery = '';
        expect(group.filteredWorkers).toEqual([first, second]);
        expect(group.workerListSummary).toBe('2 workers');
    });
});
