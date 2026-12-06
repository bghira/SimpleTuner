window.agentLauncher = function () {
    const gap = 12;
    const desktopWidth = 1025;
    const defaultFrame = { width: 420, height: 530 };
    return {
        allowed: false,
        scope: null,
        launcherStateLoaded: false,
        launcherStateError: '',
        explicitWindow: false,
        setupHandoff: null,
        get pendingHandoff() {
            return this.$store.agentChat.pendingWizardHandoff;
        },
        visible: false,
        destination: 'floating',
        backendReady: false,
        opened: false,
        docked: false,
        narrowFloating: false,
        desktop: false,
        geometry: null,
        requestedFrame: { ...defaultFrame },
        gesture: null,
        launcherChatLoaded: false,
        launcherChatLoading: false,
        launcherChatError: '',
        chatBackendLabel: '',
        chatTemplates: [],
        settingsRequest: 0,
        chatRequest: 0,
        pendingMeasure: 0,

        init() {
            this.layout = this.$root.closest('.dashboard-wrapper');
            this.workspace = this.layout.querySelector('.main-content');
            this.topbar = this.workspace.querySelector('.topbar');
            this.events = this.layout.querySelector('.event-dock');
            this.viewport = window.visualViewport;
            this.scheduleMeasure = () => {
                if (this.pendingMeasure) return;
                this.pendingMeasure = requestAnimationFrame(() => {
                    this.pendingMeasure = 0;
                    this.measure();
                });
            };
            this.observer = new ResizeObserver(() => this.measure());
            this.observer.observe(this.topbar);
            this.observer.observe(this.events);
            this.viewport?.addEventListener('resize', this.scheduleMeasure);
            this.viewport?.addEventListener('scroll', this.scheduleMeasure);
            this.$watch('$store.agentChat.storageKey', scope => this.setScope(scope));
            this.$watch('$store.agentChat.pendingWizardHandoff', () => this.routeWizardHandoff());
            this.setScope(this.$store.agentChat.storageKey);
        },

        destroy() {
            this.observer.disconnect();
            this.viewport?.removeEventListener('resize', this.scheduleMeasure);
            this.viewport?.removeEventListener('scroll', this.scheduleMeasure);
            cancelAnimationFrame(this.pendingMeasure);
            this.settingsRequest++;
            this.chatRequest++;
        },

        setScope(scope) {
            if (this.scope === scope) return;
            this.scope = scope;
            this.allowed = !!scope;
            this.settingsRequest++;
            this.chatRequest++;
            this.visible = false;
            this.backendReady = false;
            this.launcherStateLoaded = false;
            this.launcherStateError = '';
            this.launcherChatLoaded = false;
            this.launcherChatLoading = false;
            this.launcherChatError = '';
            this.chatBackendLabel = '';
            this.chatTemplates = [];
            this.setupHandoff = null;
            this.docked = false;
            this.narrowFloating = false;
            this.requestedFrame = { ...defaultFrame };
            this.hideWindow(false);
            if (this.allowed) this.loadLauncherState();
        },

        restoreLayout() {
            const key = this.scope + '.launcher';
            const stored = sessionStorage.getItem(key);
            if (!stored) return;
            let saved;
            try {
                saved = JSON.parse(stored);
            } catch {
                sessionStorage.removeItem(key);
                return;
            }
            if (!saved || typeof saved !== 'object') return;
            this.docked = saved.docked === true;
            this.narrowFloating = saved.narrowFloating === true;
            for (const name of ['x', 'y', 'width', 'height']) {
                if (Number.isFinite(saved.frame?.[name])) this.requestedFrame[name] = saved.frame[name];
            }
            if (saved.opened !== true || this.pendingHandoff) return;
            const explicit = (saved.explicitWindow ?? saved.handoffWindow) === true;
            if (this.backendReady && (explicit || (this.visible && this.destination === 'floating'))) {
                this.explicitWindow = explicit;
                this.openWindow(false);
            } else {
                this.saveLayout();
            }
        },

        saveLayout() {
            if (!this.launcherStateLoaded || !this.scope || this.scope !== this.$store.agentChat.storageKey) return;
            const {x, y, width, height} = this.requestedFrame;
            sessionStorage.setItem(this.scope + '.launcher', JSON.stringify({
                opened: this.opened, docked: this.docked, narrowFloating: this.narrowFloating,
                explicitWindow: this.explicitWindow,
                frame: {x, y, width, height},
            }));
        },

        async loadLauncherState() {
            const request = ++this.settingsRequest;
            const scope = this.scope;
            this.launcherStateError = '';
            try {
                const state = await window.requestAgents('/launcher');
                if (request === this.settingsRequest && scope === this.$store.agentChat.storageKey) this.applyState(state);
            } catch (error) {
                if (request !== this.settingsRequest || scope !== this.$store.agentChat.storageKey) return;
                this.launcherStateError = error.message;
                this.routeWizardHandoff();
            }
        },

        routeWizardHandoff() {
            const handoff = this.pendingHandoff;
            if (!handoff) {
                this.setupHandoff = null;
                return;
            }
            if (!this.allowed || this.scope !== this.$store.agentChat.storageKey) return;
            if (!this.launcherStateLoaded) {
                if (this.launcherStateError) {
                    this.explicitWindow = true;
                    this.openWindow();
                }
                return;
            }
            if (!this.backendReady) {
                if (handoff !== this.setupHandoff) {
                    this.setupHandoff = handoff;
                    this.viewInAgents('configuration', true);
                }
                return;
            }
            this.explicitWindow = true;
            if (!this.opened) this.openWindow();
            else if (!this.launcherChatLoaded && !this.launcherChatLoading) this.loadChat();
        },

        finishWizardHandoff(startNew = false) {
            if (!this.opened || !this.explicitWindow || !this.backendReady ||
                !this.launcherChatLoaded || this.launcherChatLoading || this.launcherChatError) return;
            if (this.$store.agentChat.sendWizardHandoff(startNew)) this.$nextTick(() => this.focusChat(true));
        },

        cancelWizardHandoff() {
            this.$store.agentChat.cancelWizardHandoff();
            if (!this.visible || !this.backendReady || this.destination === 'interact') this.hideWindow();
        },

        applyState(state) {
            if (!this.allowed || this.scope !== this.$store.agentChat.storageKey) return;
            const initial = !this.launcherStateLoaded;
            this.settingsRequest++;
            this.launcherStateLoaded = true;
            this.launcherStateError = '';
            this.visible = state.visible === true;
            this.destination = state.destination;
            this.backendReady = state.backend_ready === true;
            if (initial) this.restoreLayout();
            if (((!this.visible && !this.explicitWindow) || !this.backendReady) && this.opened) this.hideWindow(false);
            this.scheduleMeasure();
            if (this.pendingHandoff) this.routeWizardHandoff();
        },

        async loadChat() {
            const request = ++this.chatRequest;
            const scope = this.scope;
            this.launcherChatError = '';
            this.launcherChatLoading = true;
            try {
                const data = await window.requestAgents('/interact');
                if (request !== this.chatRequest || scope !== this.$store.agentChat.storageKey) return;
                this.chatBackendLabel = window.agentBackendLabels[data.backend];
                this.chatTemplates = data.templates;
                this.launcherChatLoaded = true;
            } catch (error) {
                if (request === this.chatRequest && scope === this.$store.agentChat.storageKey) {
                    this.launcherChatError = error.message;
                }
            } finally {
                if (request === this.chatRequest) this.launcherChatLoading = false;
            }
        },

        async launch() {
            if (!this.visible) return;
            if (!this.backendReady || this.destination === 'interact') {
                this.viewInAgents();
                return;
            }
            await this.openWindow();
        },

        async openFromInteract() {
            const scope = this.scope;
            if (!scope || scope !== this.$store.agentChat.storageKey || this.pendingHandoff) return false;
            if (!this.launcherStateLoaded) await this.loadLauncherState();
            if (!this.backendReady || scope !== this.scope || scope !== this.$store.agentChat.storageKey) return false;
            this.explicitWindow = true;
            if (this.opened) this.focusChat(true);
            else await this.openWindow();
            return true;
        },

        async openWindow(focus = true) {
            if (this.opened) return;
            this.opened = true;
            this.measure();
            if (this.desktop && !this.dockActive && this.requestedFrame.y === undefined) {
                this.requestedFrame.y = this.geometry.y;
            }
            this.saveLayout();
            if (focus) this.$nextTick(() => this.focusChat(true));
            if (this.backendReady && !this.launcherChatLoaded) {
                await this.loadChat();
                this.$nextTick(() => {
                    if (focus && this.opened && document.activeElement === this.$refs.panel) this.focusChat(false);
                });
            }
        },

        focusChat(usePanel) {
            if (!this.opened) return;
            const input = this.$refs.panel.querySelector('[data-agent-chat-input]:not(:disabled)');
            (input || (usePanel ? this.$refs.panel : null))?.focus({ preventScroll: true });
        },

        closeWindow() {
            if (this.explicitWindow) this.$store.agentChat.cancelWizardHandoff();
            this.hideWindow();
        },

        hideWindow(restoreFocus = true) {
            this.explicitWindow = false;
            this.opened = false;
            this.gesture = null;
            this.saveLayout();
            this.measure();
            if (restoreFocus && this.visible) this.$nextTick(() => this.$refs.launcher.focus({ preventScroll: true }));
        },

        viewInAgents(section = this.backendReady ? 'interact' : 'configuration', setup = false) {
            const trainer = this.$store.trainer;
            const panel = document.getElementById('tab-content');
            const link = panel.querySelector('#agents-tab-content nav a[href*="agents=' + section + '"]');
            if (!setup && trainer.activeTab === 'agents' && link) {
                link.click();
            } else {
                const url = new URL(window.location.href);
                url.hash = 'agents';
                url.searchParams.set('agents', section);
                window.history.replaceState(window.history.state, '', url);
                if (trainer.activeTab !== 'agents') trainer.activateTab('agents');
                else if (setup) window.dispatchEvent(new Event('agent-wizard-setup'));
            }
            this.hideWindow(false);
            panel.focus({ preventScroll: true });
        },

        toggleLayout() {
            if (this.desktop) {
                this.docked = !this.docked;
            } else {
                this.narrowFloating = !this.narrowFloating;
                this.docked = false;
            }
            this.saveLayout();
            this.measure();
        },

        get layoutAction() {
            if (this.desktop) return this.dockActive ? 'Undock Agent chat' : 'Dock Agent chat to the right';
            return this.narrowFloating ? 'Expand Agent chat' : 'Float Agent chat';
        },

        get dockActive() {
            return this.opened && this.docked && this.desktop;
        },

        measure() {
            const layoutHeight = document.documentElement.clientHeight;
            const top = this.viewport?.offsetTop ?? 0;
            const left = this.viewport?.offsetLeft ?? 0;
            const bottom = Math.min(layoutHeight, top + (this.viewport?.height ?? layoutHeight));
            const layoutWidth = document.documentElement.clientWidth;
            const right = Math.min(layoutWidth, left + (this.viewport?.width ?? layoutWidth));
            const workspace = this.workspace.getBoundingClientRect();
            const workspaceLeft = Math.max(left, workspace.left);
            this.desktop = layoutWidth >= desktopWidth && right - workspaceLeft >= 640;

            // Limit only the rendered dock while chat needs the space. The saved event height is unchanged.
            const topbarBottom = this.topbar.getBoundingClientRect().bottom;
            const chatTop = Math.max(top + gap, topbarBottom + (this.dockActive ? 0 : gap));
            const room = bottom - chatTop;
            const reservedHeight = Math.min(340, Math.max(100, room * 0.7));
            if (this.opened) {
                const cap = Math.max(56, bottom - chatTop - reservedHeight - gap);
                this.layout.style.setProperty('--agent-events-height-cap', Math.floor(cap) + 'px');
            } else if (this.visible && bottom - top < 560) {
                this.layout.style.setProperty('--agent-events-height-cap', Math.max(56, bottom - top - 44 - gap) + 'px');
            } else {
                this.layout.style.removeProperty('--agent-events-height-cap');
            }

            const dock = this.events.getBoundingClientRect();
            const eventTop = dock.height ? Math.min(dock.top, bottom) : bottom;
            const usableBottom = eventTop - gap;
            const widthAvailable = Math.max(1, right - workspaceLeft - 2 * gap);
            const heightAvailable = Math.max(1, usableBottom - chatTop);
            const launcherRight = layoutWidth - right + gap;
            const launcherTop = Math.max(top, usableBottom - 44);
            const dockWidth = Math.min(400, Math.round((right - workspaceLeft) * 0.45));
            if (this.dockActive) this.layout.style.setProperty('--agent-docked-width', dockWidth + 'px');
            else this.layout.style.removeProperty('--agent-docked-width');

            let width, height, x, y;
            if (this.dockActive) {
                width = dockWidth;
                height = Math.max(1, eventTop - chatTop);
                x = right - width;
                y = chatTop;
            } else if (!this.desktop && this.narrowFloating) {
                width = Math.min(widthAvailable, 360, Math.max(240, Math.round(widthAvailable * 0.85)));
                height = Math.min(heightAvailable, 380, Math.max(240, Math.round(heightAvailable * 0.8)));
                x = right - width - gap;
                y = usableBottom - height;
            } else {
                const requested = this.requestedFrame;
                width = Math.min(widthAvailable, this.desktop ? Math.max(320, requested.width) : widthAvailable);
                height = Math.min(heightAvailable, this.desktop ? Math.max(260, requested.height) : heightAvailable);
                x = Math.max(workspaceLeft + gap, Math.min(right - width - gap, requested.x ?? right));
                y = Math.max(chatTop, Math.min(usableBottom - height, requested.y ?? usableBottom));
            }
            this.geometry = { x, y, width, height, launcherRight, launcherTop, widthAvailable };
        },

        get panelStyle() {
            if (!this.geometry) return {};
            const { x, y, width, height } = this.geometry;
            return { left: x + 'px', top: y + 'px', width: width + 'px', height: height + 'px' };
        },

        get launcherStyle() {
            if (!this.geometry) return {};
            const { launcherRight, launcherTop, widthAvailable } = this.geometry;
            return { right: launcherRight + 'px', top: launcherTop + 'px', maxWidth: widthAvailable + 'px' };
        },

        startGesture(event, kind) {
            if (event.button !== 0 || !this.desktop || this.dockActive || this.gesture) return;
            event.preventDefault();
            event.currentTarget.setPointerCapture(event.pointerId);
            this.gesture = {
                kind, pointerId: event.pointerId, startX: event.clientX, startY: event.clientY,
                frame: { ...this.geometry },
            };
        },

        moveGesture(event) {
            if (event.pointerId !== this.gesture?.pointerId) return;
            const { kind, frame, startX, startY } = this.gesture;
            const dx = event.clientX - startX;
            const dy = event.clientY - startY;
            this.requestedFrame = kind === 'drag'
                ? { ...frame, x: frame.x + dx, y: frame.y + dy }
                : { ...frame, width: frame.width + dx, height: frame.height + dy };
            this.measure();
        },

        endGesture(event) {
            if (event.pointerId !== this.gesture?.pointerId) return;
            this.gesture = null;
            this.saveLayout();
        },
    };
};
