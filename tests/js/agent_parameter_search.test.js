const {searchComponent} = require('../../simpletuner/static/js/modules/search.js');

function response(tabs = [], fields = []) {
    return {ok: true, json: async () => ({results: {tabs, fields}})};
}

function sidebar() {
    document.body.innerHTML = '<div class="sidebar-search"><input class="search-input"></div><button class="tab-btn" data-tab="basic"></button>';
    const search = searchComponent();
    search.$el = document.querySelector('.sidebar-search');
    search.$nextTick = () => Promise.resolve();
    return search;
}

beforeEach(() => {
    fetch.mockReset();
    window.matchMedia = jest.fn(() => ({matches: false}));
});

test('a sole tab uses its existing click handler', async () => {
    const search = sidebar();
    const click = jest.fn();
    document.querySelector('.tab-btn').addEventListener('click', click);
    fetch.mockResolvedValue(response([{name: 'basic'}]));
    await expect(search.searchFromAgent('basic')).resolves.toBe('selected');
    expect(click).toHaveBeenCalledTimes(1);
    expect(search.showResults).toBe(false);
});

test('a tab and a field are separate choices on a narrow screen', async () => {
    const search = sidebar();
    const trainer = {sidebarOpen: false};
    window.matchMedia.mockReturnValue({matches: true});
    global.Alpine = {store: () => trainer};
    fetch.mockResolvedValue(response([{name: 'basic'}], [{name: 'model_name'}]));
    await expect(search.searchFromAgent('model')).resolves.toBe('multiple');
    expect(trainer.sidebarOpen).toBe(true);
    expect(document.activeElement).toBe(search.$el.querySelector('input'));
    expect(search.showResults).toBe(true);
});

test('a slow lookup cannot navigate after a newer search', async () => {
    const search = sidebar();
    let resolveOld;
    fetch.mockReturnValueOnce(new Promise(resolve => { resolveOld = resolve; })).mockResolvedValueOnce(response());
    const old = search.searchFromAgent('basic');
    await expect(search.searchFromAgent('nonexistent')).resolves.toBe('none');
    resolveOld(response([{name: 'basic'}]));
    await expect(old).resolves.toBe('interrupted');
    expect(search.totalResults).toBe(0);
    expect(search.showResults).toBe(true);
});

test('an endpoint error is distinguished from an empty list', async () => {
    const search = sidebar();
    fetch.mockResolvedValue({ok: true, json: async () => ({error: 'backend error'})});
    await expect(search.searchFromAgent('field')).resolves.toBe('unavailable');
    expect(search.showResults).toBe(false);
});
