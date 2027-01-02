require('../../simpletuner/static/js/environment-merge.js');

const preview = {
    revision: 'v1',
    target: 'default',
    versioned_environments: ['recent'],
    environments: [
        {name: 'recent', output_dir: 'outputs/recent', has_metrics: true},
        {name: 'default', output_dir: 'outputs/default', has_metrics: false},
    ],
    differences: [
        {key: 'output_dir', values: {recent: 'outputs/recent', default: 'outputs/default'}},
        {key: 'zero', values: {recent: 0, default: 1}},
        {key: 'disabled', values: {recent: false, default: true}},
        {key: 'unset', values: {default: null}},
        {key: 'text', values: {recent: '001', default: '002'}},
        {key: 'token', values: {recent: 'example'}, sensitive: true},
    ],
};

const reply = (body, ok = true) => fetch.mockResolvedValueOnce({ok, json: async () => body});

let dialog, trainer;

beforeEach(() => {
    window.showToast = jest.fn();
    trainer = {activeEnvironment: 'recent', loadActivatedEnvironment: jest.fn()};
    Alpine.store = () => trainer;
    dialog = Object.assign(window.environmentMerge(), {
        selectedConfigs: ['default', 'recent'],
        $refs: {mergeDialog: {showModal: jest.fn(), close: jest.fn()}},
        loadConfigs: jest.fn(),
        handleGitResponseWarnings: jest.fn(),
        announceConfigChange: jest.fn(),
    });
});

test('newest settings win even when default must be kept, distinguishing missing and null', async () => {
    reply(preview);
    await dialog.review();
    expect(dialog.target).toBe('default');
    expect(dialog.rows.every(row => row.source === 'recent')).toBe(true);
    const unset = dialog.rows[3];
    expect(dialog.displayValue(unset, 'recent')).toBe('Not set');
    expect(dialog.displayValue(unset, 'default')).toBe('null');
    const token = dialog.rows[5];
    expect(dialog.displayValue(token, 'recent')).not.toContain('example');
    token.hidden = false;
    expect(dialog.displayValue(token, 'recent')).toContain('example');
    const saved = {target: 'default', active: true, git_error: 'Snapshot failed'};
    reply(saved);
    await dialog.merge();
    expect(dialog.handleGitResponseWarnings).toHaveBeenCalledWith(saved);
    expect(JSON.parse(fetch.mock.calls[1][1].body)).toEqual({
        revision: 'v1', names: ['recent', 'default'], target: 'default', move_outputs: false, merge_versions: false,
        choices: Object.fromEntries(preview.differences.map(({key}) => [key, {source: 'recent'}])),
    });
    expect(trainer.loadActivatedEnvironment).toHaveBeenCalledWith('default');
    expect(dialog.selectedConfigs).toEqual([]);
});

test('preserves custom JSON and text, blocks invalid JSON, and retains edits on stale preview', async () => {
    reply(preview);
    await dialog.review();
    const [, zero, disabled, unset, text] = dialog.rows;
    for (const row of [zero, disabled, text]) dialog.edit(row);
    expect([zero.draft, disabled.draft, text.draft]).toEqual(['0', 'false', '001']);
    dialog.choose(unset, 'default');
    zero.draft = '[';
    dialog.validate(zero);
    await dialog.merge();
    expect(fetch).toHaveBeenCalledTimes(1);
    zero.draft = '[1, null]';
    dialog.validate(zero);
    reply({detail: 'Review the latest values.'}, false);
    await dialog.merge();
    expect(JSON.parse(fetch.mock.calls[1][1].body).choices).toMatchObject({
        zero: {value: [1, null]}, disabled: {value: false}, text: {value: '001'}, unset: {source: 'default'},
    });
    expect(dialog.error).toContain('Review the latest values.');
    expect(dialog.$refs.mergeDialog.close).not.toHaveBeenCalled();
    expect(zero.draft).toBe('[1, null]');
});

test('changing the output destination clears move consent and metrics require an existing destination', async () => {
    reply(preview);
    await dialog.review();
    const output = dialog.rows[0];
    dialog.moveOutputs = true;
    dialog.choose(output, 'default');
    expect(dialog.moveOutputs).toBe(false);
    expect(dialog.destination).toBe('outputs/default');
    dialog.edit(output);
    output.draft = 'custom';
    expect(dialog.needsDestination).toBe(true);
    await dialog.merge();
    expect(fetch).toHaveBeenCalledTimes(1);
});

test('matching environments need no choices and a separate active draft stays intact', async () => {
    trainer.activeEnvironment = 'unrelated';
    trainer.formDirty = true;
    reply({...preview, differences: [], environments: preview.environments.map(env => ({...env, output_dir: 'shared'}))});
    await dialog.review();
    expect(dialog.outputDirs).toEqual(['shared']);
    reply({target: 'default', active: false});
    await dialog.merge();
    expect(JSON.parse(fetch.mock.calls[1][1].body).choices).toEqual({});
    expect(trainer.loadActivatedEnvironment).not.toHaveBeenCalled();
    expect(dialog.announceConfigChange).toHaveBeenCalledWith(expect.anything(), {skipTrainerRefresh: true});
});

test('a selected dirty active environment prevents merging', async () => {
    trainer.formDirty = true;
    await dialog.review();
    expect(fetch).not.toHaveBeenCalled();
    expect(dialog.hasUnsavedEdits).toBe(true);
});

test('dismissed preview cannot replace a reopened dialog', async () => {
    let finish;
    fetch.mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }));
    const pending = dialog.review();
    dialog.reset();
    reply({...preview, revision: 'v2'});
    await dialog.review();
    finish({ok: true, json: async () => preview});
    await pending;
    expect(dialog.preview.revision).toBe('v2');
});

test('version merging is opt-in and excludes the kept environment', async () => {
    reply(preview);
    await dialog.review();
    expect(dialog.versionSources).toEqual(['recent']);
    dialog.mergeVersions = true;
    reply({detail: 'Review again.'}, false);
    await dialog.merge();
    expect(JSON.parse(fetch.mock.calls[1][1].body).merge_versions).toBe(true);
    dialog.target = 'recent';
    expect(dialog.versionSources).toEqual([]);
    reply({target: 'recent'});
    await dialog.merge();
    expect(JSON.parse(fetch.mock.calls[2][1].body).merge_versions).toBe(false);
    dialog.reset();
    expect(dialog.mergeVersions).toBe(false);
});
