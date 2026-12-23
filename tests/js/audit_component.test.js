require('../../simpletuner/static/js/audit_component.js');

describe('Audit Log downloads', () => {
    let audit;
    let download;

    beforeEach(() => {
        audit = window.auditLogComponent();
        fetch.mockReset();
        window.showToast = jest.fn();
        URL.createObjectURL = jest.fn(() => 'blob:test');
        URL.revokeObjectURL = jest.fn();
        download = jest.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    });

    afterEach(() => jest.restoreAllMocks());

    function page(entries, has_more) {
        return { ok: true, json: async () => ({ entries, has_more }) };
    }

    test('the table and download use the same filters and include the entire end date', async () => {
        audit.securityOnly = true;
        audit.filters = {
            actor: 'alice', target_id: 'A & B', event_type: 'auth.login.failed',
            since: '2026-01-02', until: '2026-01-03',
        };
        audit.limit = 1;
        fetch.mockResolvedValue(page([{ id: 10 }], false));
        await audit.loadEntries();
        expect(audit.hasMore).toBe(false);
        await audit.exportLogs('csv');
        for (const [request] of fetch.mock.calls) {
            const url = new URL(request, window.location.href);
            expect(url.pathname).toBe('/api/audit/security');
            expect(Object.fromEntries(url.searchParams)).toMatchObject({
                actor_username: 'alice', target_id: 'A & B', event_type: 'auth.login.failed',
                since: '2026-01-02', until: '2026-01-03T23:59:59.999999+00:00',
            });
        }
        expect(download).toHaveBeenCalledTimes(1);
    });

    test('pages by descending ID and keeps the original filters during a download', async () => {
        audit.filters.actor = '13';
        fetch.mockImplementationOnce(async () => {
            audit.filters.actor = 'bob';
            audit.securityOnly = true;
            return page([{ id: 20 }, { id: 17 }], true);
        }).mockResolvedValueOnce(page([{ id: 9 }], false));
        await audit.exportLogs('json');
        expect(fetch).toHaveBeenCalledTimes(2);
        const second = new URL(fetch.mock.calls[1][0], window.location.href);
        expect(second.pathname).toBe('/api/audit');
        expect(Object.fromEntries(second.searchParams)).toMatchObject({
            actor_id: '13', before_id: '17', limit: '500',
        });
        expect(window.showToast).toHaveBeenCalledWith('Exported 3 entries', 'success');
        expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:test');
    });

    test('stops at 10,000 entries even when more events exist', async () => {
        let id = 11000;
        fetch.mockImplementation(async () => page(Array.from({ length: 500 }, () => ({ id: id-- })), true));
        await audit.exportLogs('json');
        expect(fetch).toHaveBeenCalledTimes(20);
        expect(window.showToast).toHaveBeenCalledWith('Exported 10000 entries', 'success');
    });

    test('rejects a partial download after a later request fails', async () => {
        fetch.mockResolvedValueOnce(page([{ id: 5 }], true)).mockResolvedValueOnce({ ok: false, status: 503 });
        await audit.exportLogs('json');
        expect(download).not.toHaveBeenCalled();
        expect(window.showToast).toHaveBeenCalledWith('Failed to export logs', 'error');
    });

    test('CSV retains zero IDs and escapes delimiters, quotes and line breaks', () => {
        const csv = audit.entriesToCSV([{ id: 0, actor_id: 0, actor_username: 'a,b', action: 'say "hi"', target_id: 'x\ny' }]);
        expect(csv).toBe(audit.entriesToCSV([]) + '\n0,,,0,"a,b",,"say ""hi""",,"x\ny",{}');
    });
});
