window.remoteAccessSettings = function() {
    return {
        visible: false, status: {}, hostname: '', token: '', zones: [], zone: '', access: {}, remember: false, busy: false, error: '', timer: null,
        init() {
            this.refresh(true);
            this.timer = setInterval(() => {
                if (this.visible && this.$refs.panel.getClientRects().length) this.refresh(false);
            }, 5000);
        },
        destroy() { clearInterval(this.timer); },
        async refresh(initial) {
            if (this.busy) return;
            try {
                const res = await fetch('/api/system/remote-access');
                if (!res.ok) return;
                const status = await res.json();
                if (this.busy) return;
                this.status = status;
                this.visible = true;
                if (initial) {
                    this.hostname = status.hostname;
                    this.remember = status.remembered;
                }
            } catch {
                this.error = 'Unable to read remote access status.';
            }
        },
        installing: false,
        async installConnector() {
            this.installing = true;
            this.busy = true;
            this.error = '';
            try {
                const response = await fetch('/api/system/remote-access/install', {method: 'POST'});
                const result = await response.json();
                if (response.ok) this.status = result;
                else this.error = result.detail;
            } catch {
                this.error = 'Unable to reach the orchestrator.';
            } finally {
                this.installing = false;
                this.busy = false;
            }
        },
        async inspect() {
            this.busy = true;
            this.error = '';
            try {
                const response = await fetch('/api/system/remote-access/inspect', {
                    method: 'POST', headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({token: this.token, zone: this.zone || null}),
                });
                const result = await response.json();
                if (!response.ok) { this.error = result.detail; return; }
                this.zones = result.zones;
                this.access = result.read_access;
                this.zone = result.selected || '';
                if (this.zone && !this.hostname.endsWith('.' + this.zone) && this.hostname !== this.zone) {
                    this.hostname = 'training.' + this.zone;
                }
                if (!this.zones.length) this.error = 'No active DNS zones are visible to this token.';
            } catch {
                this.error = 'Unable to inspect this token.';
            } finally {
                this.busy = false;
            }
        },
        diagnostics: null,
        accessCheck: null,
        async runCheck(endpoint, field) {
            this.busy = true;
            this.error = '';
            this[field] = null;
            try {
                const response = await fetch('/api/system/remote-access/' + endpoint, {
                    method: 'POST', headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({token: this.checkToken || null}),
                });
                const result = await response.json();
                if (response.ok) this[field] = result;
                else this.error = result.detail;
            } catch {
                this.error = 'Unable to reach the orchestrator.';
            } finally {
                this.checkToken = '';
                this.busy = false;
            }
        },
        checkToken: '',
        async apply(enabled) {
            this.busy = true;
            this.error = '';
            try {
                const response = await fetch('/api/system/remote-access', {
                    method: 'PUT', headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({enabled, hostname: this.hostname, zone: this.zone || null, token: this.token || null, remember: this.remember}),
                });
                const result = await response.json();
                if (response.ok) this.status = result;
                else this.error = result.detail;
            } catch {
                this.error = 'Unable to reach the orchestrator.';
            } finally {
                this.token = '';
                this.busy = false;
            }
        },
    };
};
