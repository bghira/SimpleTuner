require('../../simpletuner/static/js/agent_launcher.js');

let launcher;
let chat;
const handoff = {source: 'training-wizard', message: 'Help me with training.'};

beforeEach(() => {
    chat = {
        storageKey: 'agents.interact.alice',
        pendingWizardHandoff: handoff,
        sendWizardHandoff: jest.fn(),
        cancelWizardHandoff: jest.fn(),
    };
    launcher = window.agentLauncher();
    launcher.$store = {agentChat: chat};
    launcher.scope = chat.storageKey;
    launcher.allowed = true;
    launcher.measure = jest.fn();
    launcher.scheduleMeasure = jest.fn();
    launcher.$nextTick = jest.fn();
    launcher.viewInAgents = jest.fn();
    window.agentBackendLabels = {codex: 'Codex'};
    window.requestAgents = jest.fn();
});

test.each([
    {visible: false, destination: 'floating'},
    {visible: true, destination: 'interact'},
])('opens the floating handoff independently of preferences %j', async preferences => {
    window.requestAgents.mockResolvedValue({backend: 'codex', templates: []});
    launcher.applyState({...preferences, backend_ready: true});
    expect(launcher.opened).toBe(true);
    expect(launcher.handoffWindow).toBe(true);
    expect(launcher.viewInAgents).not.toHaveBeenCalled();
    launcher.finishWizardHandoff();
    expect(chat.sendWizardHandoff).not.toHaveBeenCalled();
    await Promise.resolve();
    launcher.finishWizardHandoff();
    expect(chat.sendWizardHandoff).toHaveBeenCalledWith(false);
});

test('routes to setup once and opens floating chat after the provider is ready', async () => {
    const preferences = {visible: true, destination: 'floating'};
    launcher.applyState({...preferences, backend_ready: false});
    launcher.applyState({...preferences, backend_ready: false});
    expect(launcher.viewInAgents).toHaveBeenCalledTimes(1);
    expect(launcher.viewInAgents).toHaveBeenCalledWith('configuration', true);
    expect(launcher.opened).toBe(false);
    window.requestAgents.mockResolvedValue({backend: 'codex', templates: []});
    launcher.applyState({...preferences, backend_ready: true});
    expect(launcher.opened).toBe(true);
    await Promise.resolve();
    expect(launcher.launcherChatLoaded).toBe(true);
});

test('allows retrying launcher readiness without posting a turn on a read failure', async () => {
    window.requestAgents.mockRejectedValueOnce(new Error('Could not read settings'));
    await launcher.loadLauncherState();
    expect(launcher.launcherStateError).toBe('Could not read settings');
    expect(launcher.opened).toBe(true);
    launcher.finishWizardHandoff();
    expect(chat.sendWizardHandoff).not.toHaveBeenCalled();
    window.requestAgents.mockResolvedValueOnce({visible: false, backend_ready: true, destination: 'interact'});
    window.requestAgents.mockResolvedValueOnce({backend: 'codex', templates: []});
    await launcher.loadLauncherState();
    expect(launcher.launcherStateError).toBe('');
    expect(launcher.launcherChatLoaded).toBe(true);
    launcher.finishWizardHandoff();
    expect(chat.sendWizardHandoff).toHaveBeenCalledWith(false);
});

test('ignores readiness results from a previous account', async () => {
    window.requestAgents.mockResolvedValueOnce({visible: true, backend_ready: true, destination: 'floating'});
    const request = launcher.loadLauncherState();
    chat.storageKey = 'agents.interact.bob';
    await request;
    expect(launcher.opened).toBe(false);
    expect(launcher.launcherStateLoaded).toBe(false);
});
