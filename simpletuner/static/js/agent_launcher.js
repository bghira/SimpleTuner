window.agentLauncher = function () {
    const gap = 12;
    const desktopWidth = 1025;
    const defaultFrame = { width: 420, height: 530 };
    return {
        allowed: false,
        visible: false,
        destination: 'floating',
        backendReady: false,
        opened: false,
        docked: false,
        desktop: false,
        geometry: null,
        requestedFrame: { ...defaultFrame },
        gesture: null,
        launcherChatLoaded: false,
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
            this.$watch('$store.cloudAuth.shouldShowAdminTab', value => this.setAllowed(value));
            this.setAllowed(this.$store.cloudAuth.shouldShowAdminTab);
        },

        destroy() {
            this.observer.disconnect();
            this.viewport?.removeEventListener('resize', this.scheduleMeasure);
            this.viewport?.removeEventListener('scroll', this.scheduleMeasure);
            cancelAnimationFrame(this.pendingMeasure);
            this.settingsRequest++;
            this.chatRequest++;
        },

        async setAllowed(value) {
            if (this.allowed === value) return;
            this.allowed = value;
            const request = ++this.settingsRequest;
            if (!value) {
                this.visible = false;
                this.backendReady = false;
                this.closeWindow(false);
                this.chatRequest++;
                this.launcherChatLoaded = false;
                this.chatBackendLabel = '';
                this.chatTemplates = [];
                return;
            }
            try {
                const state = await window.requestAgents('/launcher');
                if (request === this.settingsRequest) this.applyState(state);
            } catch {
                // The launcher stays hidden unless preferences can be read.
            }
        },

        applyState(state) {
            if (!this.allowed) return;
            this.settingsRequest++;
            this.visible = state.visible === true;
            this.destination = state.destination;
            this.backendReady = state.backend_ready === true;
            if ((!this.visible || !this.backendReady) && this.opened) this.closeWindow(false);
            this.scheduleMeasure();
        },

        async loadChat() {
            const request = ++this.chatRequest;
            this.launcherChatError = '';
            try {
                const data = await window.requestAgents('/interact');
                if (request !== this.chatRequest) return;
                this.chatBackendLabel = window.agentBackendLabels[data.backend];
                this.chatTemplates = data.templates;
                this.launcherChatLoaded = true;
            } catch (error) {
                if (request === this.chatRequest) this.launcherChatError = error.message;
            }
        },

        async launch() {
            if (!this.visible) return;
            if (!this.backendReady || this.destination === 'interact') {
                this.viewInAgents();
                return;
            }
            this.opened = true;
            this.measure();
            if (this.desktop && !this.dockActive && this.requestedFrame.y === undefined) {
                this.requestedFrame.y = this.geometry.y;
            }
            this.$nextTick(() => this.focusChat(true));
            if (!this.launcherChatLoaded) {
                await this.loadChat();
                this.$nextTick(() => {
                    if (this.opened && document.activeElement === this.$refs.panel) this.focusChat(false);
                });
            }
        },

        focusChat(usePanel) {
            if (!this.opened) return;
            const input = this.$refs.panel.querySelector('[data-agent-chat-input]:not(:disabled)');
            (input || (usePanel ? this.$refs.panel : null))?.focus({ preventScroll: true });
        },

        closeWindow(restoreFocus = true) {
            this.opened = false;
            this.gesture = null;
            this.measure();
            if (restoreFocus && this.visible) this.$nextTick(() => this.$refs.launcher.focus({ preventScroll: true }));
        },

        viewInAgents() {
            const section = this.backendReady ? 'interact' : 'configuration';
            const trainer = this.$store.trainer;
            const panel = document.getElementById('tab-content');
            const link = panel.querySelector('#agents-tab-content nav a[href*="agents=' + section + '"]');
            if (trainer.activeTab === 'agents' && link) {
                link.click();
            } else {
                const url = new URL(window.location.href);
                url.hash = 'agents';
                url.searchParams.set('agents', section);
                window.history.replaceState(window.history.state, '', url);
                if (trainer.activeTab !== 'agents') trainer.activateTab('agents');
            }
            this.closeWindow(false);
            panel.focus({ preventScroll: true });
        },

        toggleDock() {
            this.docked = !this.docked;
            this.measure();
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
            if (event.pointerId === this.gesture?.pointerId) this.gesture = null;
        },
    };
};
