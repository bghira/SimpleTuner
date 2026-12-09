const {TextDecoder, TextEncoder} = require('node:util');
const {ReadableStream} = require('node:stream/web');

const reply = {session_id: 'session-1', reply: 'Use café settings.'};
const settle = () => new Promise(resolve => setTimeout(resolve, 0));
const responseHeaders = contentType => ({get: () => contentType});
let store;
let auth;
let scopeEffect;

function streamResponse() {
    let controller;
    const body = new ReadableStream({
        start(value) {
            controller = value;
        },
    });
    fetch.mockResolvedValueOnce({ok: true, headers: responseHeaders('application/x-ndjson; charset=utf-8'), body});
    return controller;
}

function emit(controller, event) {
    controller.enqueue(new TextEncoder().encode(JSON.stringify(event) + '\n'));
}

beforeAll(() => {
    global.TextDecoder = TextDecoder;
    require('../../simpletuner/static/js/utils/ui-helpers.js');
    require('../../simpletuner/static/js/agent_interact.js');
});

beforeEach(async () => {
    fetch.mockReset();
    sessionStorage.clear();
    auth = {loaded: true, shouldShowAdminTab: true, currentUser: {id: 'alice'}};
    global.Alpine = {
        store(name, value) {
            if (name === 'agentChat') {
                if (value) store = value;
                return store;
            }
            return name === 'cloudAuth' ? auth : {};
        },
        effect(callback) {
            scopeEffect = callback;
        },
    };
    document.dispatchEvent(new Event('alpine:init'));
    await store.open();
    store.conversation.draft = 'How should I train?';
});

test('reports a clipboard denial without changing the conversation', async () => {
    const write = jest.spyOn(window.UIHelpers, 'writeToClipboard')
        .mockRejectedValueOnce(new DOMException('Permission denied', 'NotAllowedError'));
    window.showToast = jest.fn();
    try {
        await window.agentInteract().copyMessage('A chat reply');
        expect(write).toHaveBeenCalledWith('A chat reply');
        expect(window.showToast).toHaveBeenCalledWith(expect.stringContaining('copy it manually'), 'error');
        expect(store.conversation.chatError).toBe('');
    } finally {
        write.mockRestore();
        delete window.showToast;
    }
});

test('negotiates once, updates only from known statuses, and handles chunked UTF-8 and CRLF', async () => {
    const controller = streamResponse();
    const turn = store.sendMessage();
    expect(store.progressLabel).toBe('Waiting for the agent…');
    await settle();
    expect(store.progressLabel).toBe('Agent is working…');
    await store.sendMessage();
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(fetch.mock.calls[0][1].headers.Accept).toBe('application/x-ndjson');
    emit(controller, {type: 'progress', status: 'tool'});
    emit(controller, {type: 'progress', status: 'private provider data'});
    await settle();
    expect(store.progressLabel).toBe('Agent is using a tool…');
    const bytes = new TextEncoder().encode(JSON.stringify({type: 'result', result: reply}) + '\r\n');
    const split = bytes.indexOf(0xc3) + 1;
    controller.enqueue(bytes.slice(0, split));
    controller.enqueue(bytes.slice(split));
    await turn;
    expect(store.conversation.messages.at(-1).content).toBe(reply.reply);
    expect(store.progressLabel).toBe('');
    expect(store.conversation.busy).toBe(false);
});

test('uses the same POST for a JSON response', async () => {
    let resolveJSON;
    fetch.mockResolvedValueOnce({
        ok: true, headers: responseHeaders('application/json'),
        json: () => new Promise(resolve => { resolveJSON = resolve; }),
    });
    const turn = store.sendMessage();
    await settle();
    expect(store.progressLabel).toBe('Waiting for the agent…');
    resolveJSON(reply);
    await turn;
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(store.conversation.sessionId).toBe(reply.session_id);
    expect(store.progressLabel).toBe('');
});

test.each([
    ['EOF', controller => controller.close(), 'The agent connection closed before a reply was received.'],
    ['an oversized frame', controller => controller.enqueue(new Uint8Array(513 * 1024).fill(32)),
        'The agent returned an invalid progress stream.'],
    ['a terminal error', controller => emit(controller, {type: 'error', status: 504, detail: 'The agent timed out.'}),
        'The agent timed out.'],
])('restores the draft without retrying after %s', async (_name, finish, error) => {
    const controller = streamResponse();
    const turn = store.sendMessage();
    finish(controller);
    await turn;
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(store.conversation.draft).toBe('How should I train?');
    expect(store.conversation.messages).toEqual([]);
    expect(store.conversation.chatError).toBe(error);
    expect(store.progressLabel).toBe('');
});

test('does not persist a reply or progress after the account changes', async () => {
    const controller = streamResponse();
    const turn = store.sendMessage();
    await settle();
    auth.currentUser = {id: 'bob'};
    scopeEffect();
    expect(fetch.mock.calls[0][1].signal.aborted).toBe(true);
    await store.open();
    emit(controller, {type: 'progress', status: 'tool'});
    emit(controller, {type: 'result', result: reply});
    await turn;
    expect(store.progressLabel).toBe('');
    expect(store.conversation.messages).toEqual([]);
    expect(sessionStorage.getItem('agents.interact.alice')).toBeNull();
    expect(sessionStorage.getItem('agents.interact.bob')).toBeNull();
});

test('waits for the browser to switch environments before accepting another turn', async () => {
    const chat = store.conversation;
    chat.provideInfo = false;
    jest.spyOn(store, 'hasVisibleChat').mockReturnValue(true);
    let finishSwitch;
    const complete = new Promise(resolve => { finishSwitch = resolve; });
    const switchEnvironment = jest.fn(event => {
        expect(event.detail.environment).toBe('validation');
        event.detail.completion = complete;
    });
    window.addEventListener('agent-switch-environment', switchEnvironment, {once: true});
    const stream = streamResponse();
    const turn = store.sendMessage();
    emit(stream, {type: 'result', result: {...reply, action: {type: 'switch_environment', environment: 'validation'}}});
    await settle();
    expect(switchEnvironment).toHaveBeenCalledTimes(1);
    expect(chat.busy).toBe(true);
    expect(JSON.parse(fetch.mock.calls[0][1].body)).not.toHaveProperty('environment');
    finishSwitch('cancelled');
    await turn;
    expect(chat.busy).toBe(false);
    const nextTurn = {};
    store.addContext(chat, nextTurn);
    expect(nextTurn.switch_result).toEqual({requested: 'validation', active: null, outcome: 'cancelled'});
});

test('a reply received after hiding chat does not switch the environment', async () => {
    const listener = jest.fn();
    window.addEventListener('agent-switch-environment', listener);
    try {
        await store.acceptReply(store.conversation, {...reply, action: {type: 'switch_environment', environment: 'validation'}});
        expect(listener).not.toHaveBeenCalled();
    } finally {
        window.removeEventListener('agent-switch-environment', listener);
    }
});

const wizardRequest = {source: 'training-wizard', message: 'Help me set up this training run.'};

test('keeps the wizard request in the initiating admin scope across reload and clears it on cancel', async () => {
    expect(store.handoffFromWizard(wizardRequest)).toBe(true);
    expect(store.handoffFromWizard({source: 'onboarding-environment', message: 'Another request'})).toBe(false);
    expect(store.pendingWizardHandoff).toEqual(wizardRequest);

    document.dispatchEvent(new Event('alpine:init'));
    scopeEffect();
    expect(store.pendingWizardHandoff).toEqual(wizardRequest);
    auth.currentUser = {id: 'bob'};
    scopeEffect();
    expect(store.pendingWizardHandoff).toBeNull();
    auth.currentUser = {id: 'alice'};
    auth.shouldShowAdminTab = false;
    scopeEffect();
    expect(store.pendingWizardHandoff).toBeNull();
    expect(store.handoffFromWizard(wizardRequest)).toBe(false);

    auth.shouldShowAdminTab = true;
    scopeEffect();
    store.cancelWizardHandoff();
    expect(store.pendingWizardHandoff).toBeNull();
    expect(sessionStorage.getItem('agents.interact.alice.wizard')).toBeNull();
    expect(fetch).not.toHaveBeenCalled();
});

test('opens a fresh wizard conversation only after permission to replace an existing conversation', async () => {
    const chat = store.conversation;
    chat.sessionId = 'prior-session';
    sessionStorage.setItem(chat.storageKey, chat.sessionId);
    expect(store.handoffFromWizard(wizardRequest)).toBe(true);
    expect(store.sendWizardHandoff()).toBe(false);
    expect(chat.draft).toBe('How should I train?');
    expect(chat.sessionId).toBe('prior-session');
    expect(fetch).not.toHaveBeenCalled();

    const stream = streamResponse();
    expect(store.sendWizardHandoff(true)).toBe(true);
    expect(store.sendWizardHandoff(true)).toBe(false);
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(JSON.parse(fetch.mock.calls[0][1].body)).toEqual({message: wizardRequest.message});
    expect(sessionStorage.getItem(chat.storageKey + '.wizard')).toBeNull();

    emit(stream, {type: 'result', result: reply});
    await settle();
    expect(chat.sessionId).toBe(reply.session_id);
    expect(chat.messages.map(message => message.content)).toEqual([wizardRequest.message, reply.reply]);
});

test('automatically sends from an empty chat but leaves an editable draft on ambiguous failure', async () => {
    store.conversation.draft = '';
    expect(store.handoffFromWizard(wizardRequest)).toBe(true);
    const stream = streamResponse();
    expect(store.sendWizardHandoff()).toBe(true);
    stream.close();
    await settle();
    expect(store.conversation.draft).toBe(wizardRequest.message);
    expect(store.conversation.chatError).toMatch(/connection closed/);
    expect(store.sendWizardHandoff()).toBe(false);
    expect(fetch).toHaveBeenCalledTimes(1);
});

test('does not replace a conversation or send while another turn is running', async () => {
    const stream = streamResponse();
    const turn = store.sendMessage();
    expect(store.handoffFromWizard(wizardRequest)).toBe(true);
    expect(store.sendWizardHandoff(true)).toBe(false);
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(store.pendingWizardHandoff).toEqual(wizardRequest);
    emit(stream, {type: 'result', result: reply});
    await turn;
});

test('history conflicts leave the selected edit and unsent draft available', async () => {
    const chat = store.conversation;
    chat.messages = [{role: 'assistant', content: 'Earlier reply'}];
    chat.revision = 'old';
    chat.sessionId = 'session-1';
    chat.historyChange = {index: 0, operation: 'edit', content: 'New wording'};
    fetch.mockResolvedValueOnce({ok: false, status: 409, json: async () => ({detail: 'Conversation changed.'})});

    await store.saveHistoryChange();

    expect(chat.historyChange.error).toBe('Conversation changed.');
    expect(chat.historyChange.content).toBe('New wording');
    expect(chat.messages[0].content).toBe('Earlier reply');
    expect(chat.draft).toBe('How should I train?');
    expect(chat.busy).toBe(false);
    await store.sendMessage();
    expect(fetch).toHaveBeenCalledTimes(1);
});

test('the editable transcript follows the message range retained by the server', async () => {
    const chat = store.conversation;
    chat.messages = [{role: 'user', content: 'Expired'}, {role: 'assistant', content: 'Old reply'}, {role: 'user', content: 'Latest'}];
    await store.acceptReply(chat, {...reply, revision: 'current', retained_messages: 2});
    expect(chat.revision).toBe('current');
    expect(chat.messages.map(item => item.content)).toEqual(['Latest', reply.reply]);
    const body = {};
    store.addContext(chat, body);
    expect(body.revision).toBe('current');
});

test('restores the draft and first-turn template only in the originating account', async () => {
    store.conversation.templateId = 'job-repair';
    scopeEffect();
    auth.currentUser = {id: 'bob'};
    scopeEffect();
    await store.open();
    expect(store.conversation.draft).toBe('');
    expect(store.conversation.templateId).toBe('');
    auth.currentUser = {id: 'alice'};
    scopeEffect();
    await store.open();
    expect(store.conversation.draft).toBe('How should I train?');
    expect(store.conversation.templateId).toBe('job-repair');
    store.resetChat();
    scopeEffect();
    expect(sessionStorage.getItem(store.storageKey + '.draft')).toBeNull();
    expect(sessionStorage.getItem(store.storageKey + '.template')).toBeNull();
});

test('an unavailable selection leaves the active session and its draft intact', async () => {
    const chat = store.conversation;
    chat.sessionId = 'original';
    sessionStorage.setItem(chat.storageKey, 'original');
    jest.spyOn(window, 'confirm').mockReturnValueOnce(true);
    fetch.mockResolvedValueOnce({ok: false, status: 404, json: async () => ({detail: 'Conversation not found'})});
    expect(await store.loadSession('expired')).toBe(false);
    expect(chat.chatError).toBe('Conversation not found');
    expect(chat.draft).toBe('How should I train?');
    expect(sessionStorage.getItem(chat.storageKey)).toBe('original');
    expect(chat.busy).toBe(false);
    window.confirm.mockRestore();
});

test('a running turn cannot be switched to another session', async () => {
    const chat = store.conversation;
    chat.sessionId = 'current';
    chat.busy = true;
    expect(await store.loadSession('different')).toBe(false);
    expect(await store.loadSession('current')).toBe(true);
    expect(fetch).not.toHaveBeenCalled();
});

test('ignores pending wait polling after a session switch', async () => {
    const chat = store.conversation;
    const wait = {job_id: 'training', event: 'job.completed', deadline: 123};
    Object.assign(chat, {sessionId: 'waiting', revision: 1, wait});
    const visibility = jest.spyOn(document, 'hidden', 'get').mockReturnValue(false);
    const surface = jest.spyOn(store, 'hasVisibleChat').mockReturnValue(true);
    let resolveHistory;
    window.requestAgents = jest.fn(path => {
        if (path === '/interact/waiting') return new Promise(resolve => { resolveHistory = resolve; });
        return Promise.resolve({revision: 1, messages: [{role: 'assistant', content: 'Another chat'}]});
    });
    try {
        const polling = store.refreshWait();
        chat.draft = '';
        expect(await store.loadSession('another')).toBe(true);
        resolveHistory({revision: 2, messages: [{role: 'assistant', content: 'Training is done'}]});
        await polling;
        expect(chat.sessionId).toBe('another');
        expect(chat.messages.at(-1).content).toBe('Another chat');
        expect(chat.wait).toBeNull();
    } finally {
        visibility.mockRestore();
        surface.mockRestore();
        delete window.requestAgents;
    }
});
