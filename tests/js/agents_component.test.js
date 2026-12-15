require('../../simpletuner/static/js/agents_component.js');

beforeEach(() => {
    window.HintMixin = {createSingleHint: () => ({})};
    window.requestAgents = jest.fn();
});

test('shows nested CLI output as readable events and keeps the raw page', async () => {
    const outcome = {summary: 'First line\nSecond line', last_context: '<script>Handoff</script>'};
    const codex = {type: 'item.completed', item: {type: 'agent_message', text: JSON.stringify(outcome)}};
    const claude = {type: 'result', result: JSON.stringify(JSON.stringify({reply: 'Done\nVerified'}))};
    const tool = {type: 'item.completed', item: {type: 'command_execution', command: 'git status', aggregated_output: 'Clean\n'}};
    const text = [codex, claude, tool].map(data => JSON.stringify(data)).join('\n') + '\nterminal text\n';
    window.requestAgents.mockResolvedValue({text, status: 'completed', cursor: 4});
    const component = window.agentsComponent();

    await component.loadLogPage({id: 'run'}, component.sessionLog, 0);

    expect(component.sessionLog.entries.map(entry => entry.text)).toEqual([
        'First line\nSecond line\n<script>Handoff</script>',
        'Done\nVerified',
        'git status',
        'terminal text\n',
    ]);
    expect(component.sessionLog.entries[0].details).toContain('item.completed');
    expect(component.sessionLog.entries[2]).toMatchObject({type: 'command', output: 'Clean\n', expanded: false});
    expect(component.sessionLog.page.text).toBe(text);
});

test('groups command updates by ID and keeps literal output and failures in saved runs', () => {
    const component = window.agentsComponent();
    const command = {type: 'command_execution', id: 'one', command: 'git diff'};
    const other = {...command, id: 'two'};
    const output = '{"text":"keep the whole object"}\n';
    component.selectedRun = {
        status: 'failed',
        output: [
            {type: 'item.started', item: command},
            {type: 'item.started', item: other},
            {type: 'item.updated', item: {...command, aggregated_output: 'partial'}},
            {type: 'item.completed', item: {...other, exit_code: 0, aggregated_output: ''}},
            {type: 'item.completed', item: {...command, exit_code: 1, aggregated_output: output}},
        ].map(event => JSON.stringify(event)).join('\n'),
    };

    expect(component.savedRunOutput).toMatchObject([
        {type: 'command', text: 'git diff', output, failure: 'Exit 1'},
        {type: 'command', text: 'git diff', output: '', failure: ''},
    ]);
});

test('adds more readable entries without turning the rest of the page into JSONL', async () => {
    const text = Array.from({length: 205}, (_, index) => JSON.stringify({type: 'message', text: 'Event ' + index})).join('\n');
    window.requestAgents.mockResolvedValue({text, status: 'completed', cursor: 8});
    const component = window.agentsComponent();

    await component.loadLogPage({id: 'run'}, component.runLog, 0);

    expect(component.runLog.visibleEntries).toBe(200);
    expect(component.runLog.entries[204]).toMatchObject({type: 'event', text: 'Event 204'});
    component.showMoreLogEntries(component.runLog);
    expect(component.runLog.visibleEntries).toBe(400);
});
