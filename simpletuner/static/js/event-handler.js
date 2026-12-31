// Event handling system with improved CORS and connection management
const workerLogPrefix = /^(?:(?<rank>\[RANK \d+\])\s+)?(?:(?<timestamp>(?:\d{4}-\d{2}-\d{2}|\d{2}\/\d{2}\/\d{4})[ T]\d{2}:\d{2}:\d{2}(?:[,.]\d+)?)\s+)?(?:\[(?<bracketLevel>[A-Z]+)\]|-\s+(?<dashLevel>[A-Z]+)\s+-)\s*/;

const elasticFailureField = /^ {2}(?:time {2,}: \d{4}-\d{2}-\d{2}_|host {2,}: \S|rank {2,}: \d+ \(local_rank: \d+\)|exitcode {2,}: -?\d+ \(pid: \d+\)|error_file: |traceback :)/;
const elasticFailureTitle = /^\S+ FAILED$/;
const elasticFailureSection = /^-{3,}$/;
const elasticFailureEntry = /^\[\d+\]:$/;
const elasticRootCause = 'Root Cause (first observed failure):';

function elasticTracePhase(content, phase, nextLine) {
    const inReport = phase === 'elastic-heading' || phase === 'elastic-body';
    if (/^(?:torch\.distributed\.elastic\.multiprocessing\.errors\.)?ChildFailedError:/.test(content)) {
        return 'elastic-heading';
    }
    if (content === elasticRootCause || elasticFailureField.test(content) || /^ {4}File ".+", line \d+/.test(content)) {
        return 'elastic-body';
    }
    if (/^={3,}$/.test(content)) {
        if (phase === 'elastic-body') return 'ended';
        return inReport || elasticFailureTitle.test(nextLine) ? 'elastic-heading' : null;
    }

    const section = elasticFailureSection.test(content);
    const failures = content === 'Failures:';
    const entry = elasticFailureEntry.test(content);
    if (inReport && (section || failures || entry || elasticFailureTitle.test(content) || /^\s/.test(content))) {
        return phase;
    }
    // A fresh rolling tail can begin at a report heading or numbered failure.
    if (
        (elasticFailureTitle.test(content) && elasticFailureSection.test(nextLine)) ||
        (section && (nextLine === 'Failures:' || nextLine === elasticRootCause)) ||
        (failures && (elasticFailureEntry.test(nextLine) || nextLine === '  <NO_OTHER_FAILURES>')) ||
        (entry && elasticFailureField.test(nextLine))
    ) {
        return 'elastic-heading';
    }
    return null;
}

class EventHandler {
    constructor() {
        this.lastEventIndex = 0;
        this.eventList = document.getElementById('eventList');
        this.callbackUrl = null; // Will be set after config detection
        this.isConnected = false;
        this.reconnectAttempts = 0;
        this.maxReconnectAttempts = 30; // More attempts with shorter delays
        this.reconnectDelay = 500; // Start with 500ms for faster reconnection
        this.maxReconnectDelay = 5000; // Max 5 seconds
        this.abortController = null;
        this.fastReconnectThreshold = 5; // First 5 attempts are fast
        this.reconnectTimeout = null; // Store timeout for cancellation
        this.pollTimeout = null; // Store poll timeout for cleanup
        this.isReconnecting = false; // Track reconnection state
        this.hasConnectedBefore = false; // Track if we've ever connected
        this.isFetching = false; // Prevent concurrent fetch loops
        this.healthCheckInterval = null;
        this.healthCheckInFlight = false;
        this.websocketReconnectTimeout = null;
        this.isActive = false;
        this.sseRegistered = false;
        this.stateSyncInFlight = null;
        this.processedEventIds = new Set(); // Track processed event IDs for deduplication

        // WebSocket support
        this.websocket = null;
        this.useWebSocket = true; // Enable WebSocket by default

        // Training state tracking
        this.currentStep = 0;
        this.totalSteps = 0;
        this.currentEpoch = 0;
        this.totalEpochs = 0;
        this.currentLoss = 0;
        this.learningRate = 0;
        this.lastKnownJobId = null;
        this.lastReportedStatus = null;

        this.historyLimit = 500;
        this.pendingReplay = [];
        this.eventPageSize = 25;
        this.eventDisplayLimit = this.eventPageSize;
        this.matchingEventItems = [];
        this.activeWorkerFilter = 'all';
        this.historyClearedAt = null;
        this.severityFilter = localStorage.getItem('eventSeverityFilter') || 'all';
        this.includeLowerLevels = localStorage.getItem('eventIncludeLowerLevels') === 'true';
        this.workerPreference = localStorage.getItem('eventWorkerFilter') || 'all';
        this.workerLogTails = new Map();
        this.severityRanks = {
            debug: 0,
            info: 1,
            success: 1,
            warning: 2,
            error: 3
        };
        this.filterControls = {
            select: null,
            includeLower: null,
            worker: null,
            workerField: null
        };
        this.copyButton = null;
        this.copyResetTimeout = null;

        this.setupEventFilters();
        this.setupEventPagination();
        this.setupCopyButton();
        this.init();
    }

    normalizeSeverity(value, fallback = 'info') {
        const normalized = (value ?? '').toString().toLowerCase().trim();
        if (!normalized) {
            return fallback;
        }
        if (['fatal', 'fatal_error', 'critical', 'exception'].includes(normalized)) {
            return 'error';
        }
        if (normalized === 'warn') {
            return 'warning';
        }
        if (normalized === 'success') {
            return 'success';
        }
        if (normalized === 'trace' || normalized === 'verbose') {
            return 'debug';
        }
        if (this.severityRanks.hasOwnProperty(normalized)) {
            return normalized;
        }
        return fallback;
    }

    normalizeFilterValue(value) {
        const normalized = (value ?? '').toString().toLowerCase().trim();
        if (!normalized || normalized === 'all') {
            return 'all';
        }
        if (['fatal', 'fatal_error', 'critical'].includes(normalized)) {
            return 'error';
        }
        if (normalized === 'warn') {
            return 'warning';
        }
        return this.severityRanks.hasOwnProperty(normalized) ? normalized : 'all';
    }

    async init() {
        // Wait for auth before making any API calls
        const canProceed = await window.waitForAuthReady();
        if (!canProceed) {
            // User needs to login - skip API-dependent initialization
            return;
        }

        // Wait for server configuration to be ready
        await window.ServerConfig.waitForReady();

        // Set the callback URL based on detected configuration
        this.callbackUrl = window.ServerConfig.callbackUrl;
        // EventHandler configured with callback URL

        this.startFetching();
        // Clean up on page unload
        window.addEventListener('beforeunload', () => this.cleanup());
    }

    subscribeToSSE() {
        if (this.sseRegistered) {
            return;
        }

        window.sseManager.addEventListener('notification', (payload) => {
            if (!payload) {
                return;
            }

            const message = payload.message || payload.headline || payload.body;
            if (!message) {
                return;
            }

            const severity = String(payload.severity || '').toLowerCase();
            const statusValue = String(payload.status || payload.state || payload.data?.status || '').toLowerCase();
            const isFailureStatus = ['failed', 'error', 'fatal', 'crashed'].includes(statusValue);
            let messageType = 'info';
            if (severity === 'critical' || severity === 'fatal' || (severity === 'error' && isFailureStatus)) {
                messageType = 'fatal_error';
            } else if (severity === 'error') {
                messageType = 'error';
            } else if (severity === 'warning') {
                messageType = 'warning';
            } else if (severity === 'success') {
                messageType = 'success';
            }

            this.updateEventList([
                {
                    id: payload.id || payload.message_id || payload.uuid,
                    timestamp: payload.timestamp || new Date().toISOString(),
                    message_type: messageType,
                    severity: payload.severity,
                    message,
                    worker_id: payload.worker_id,
                    worker_name: payload.worker_name,
                },
            ]);
        });

        window.sseManager.addEventListener('training.worker_logs', (payload) => this.updateWorkerLogs(payload));
        this.sseRegistered = true;
    }

    async checkServerHealth() {
        try {
            const response = await ApiClient.fetch("/health", {
                method: 'GET',
                mode: 'cors',
                credentials: 'same-origin',
                cache: 'no-cache',
                signal: AbortSignal.timeout(2000) // 2 second timeout
            }, { forceApi: true });
            return response.ok;
        } catch (error) {
            return false;
        }
    }

    async fetchBroadcastEvents() {
        if (!this.isActive || this.isFetching) {
            return;
        }
        this.isFetching = true;
        try {
            // Create new abort controller for this request
            this.abortController = new AbortController();

            // Try WebSocket connection first
            if (this.useWebSocket && !this.websocket) {
                this.connectWebSocket();
                return; // Let WebSocket handle events
            }

            // Fall back to polling if WebSocket not available
            const response = await ApiClient.fetch(
                `/api/training/events?since_index=${this.lastEventIndex}`,
                {
                    signal: this.abortController.signal,
                    headers: {
                        'Accept': 'application/json',
                    },
                    credentials: 'include', // Include credentials for CORS
                },
                { forceApi: true }
            );

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const data = await response.json();

            if (!this.isActive) {
                return;
            }

            // Reset reconnect attempts on successful connection
            if (!this.isConnected) {
                this.isReconnecting = false; // Clear reconnecting state
                this.reconnectAttempts = 0;
                this.reconnectDelay = 1000;
                // Connected to event server
                this.handleConnectionStateChange(true);
            } else {
                // Update connection status without message
                this.setConnectionStatus(true, null, false);
            }

            if (data.training_runs) {
                window.dispatchEvent(new CustomEvent('worker-training-runs', { detail: data.training_runs }));
            }
            // Process process keeper events
            if (data.events && data.events.length > 0) {
                this.processProcessKeeperEvents(data.events);
            }
            this.lastEventIndex = data.next_index || this.lastEventIndex + (data.events ? data.events.length : 0);

            // Update connection status (without showing message on every poll)
            this.setConnectionStatus(true, null, false);

            // Continue fetching
            if (this.pollTimeout) {
                clearTimeout(this.pollTimeout);
            }
            this.pollTimeout = setTimeout(() => {
                this.pollTimeout = null;
                if (!this.isActive) {
                    return;
                }
                this.fetchBroadcastEvents();
            }, 1000); // Poll every second
        } catch (error) {
            if (error.name === 'AbortError') {
                // Fetch aborted
                return;
            }

            console.error('Error fetching events:', error);

            if (!this.isActive) {
                return;
            }

            // Handle disconnection
            this.handleConnectionStateChange(false);

            // Start reconnection mode
            if (!this.isReconnecting) {
                this.isReconnecting = true;
                this.startHealthCheckPolling(); // Start polling for server availability
            }

            // Show reconnecting status with attempt info
            const reconnectMsg = this.reconnectAttempts <= this.fastReconnectThreshold ?
                'Reconnecting...' :
                `Reconnecting (attempt ${this.reconnectAttempts})...`;
            this.setConnectionStatus(false, reconnectMsg, false);
            // Implement smart reconnection strategy
            this.reconnectAttempts++;
            if (this.reconnectAttempts <= this.maxReconnectAttempts) {
                let delay;
                if (this.reconnectAttempts <= this.fastReconnectThreshold) {
                    // Fast reconnection for first few attempts (500ms)
                    delay = this.reconnectDelay;
                    // Fast reconnection attempt
                } else {
                    // Slower exponential backoff after fast attempts
                    const backoffAttempt = this.reconnectAttempts - this.fastReconnectThreshold;
                    delay = Math.min(1000 * Math.pow(1.5, backoffAttempt - 1), this.maxReconnectDelay);
                    // Reconnecting with backoff
                }

                // Clear any existing reconnect timeout
                if (this.reconnectTimeout) {
                    clearTimeout(this.reconnectTimeout);
                }

                // Schedule reconnection attempt
                this.reconnectTimeout = setTimeout(() => {
                    this.reconnectTimeout = null;
                    // Only proceed if still in reconnecting state
                    if (this.isReconnecting && this.isActive) {
                        this.fetchBroadcastEvents();
                    }
                }, delay);
            } else {
                console.error('Max reconnection attempts reached');
                this.setConnectionStatus(false, 'Max reconnection attempts reached', false);
                // Reset and try again after a longer delay
                this.reconnectTimeout = setTimeout(() => {
                    this.reconnectTimeout = null;
                    this.reconnectAttempts = 0;
                    if (this.isActive) {
                        this.fetchBroadcastEvents();
                    }
                }, 10000); // Try again after 10 seconds
                this.notifyTrainingState('disconnected', { job_id: this.lastKnownJobId, reason: 'callback-max-retries' }, { force: true });
            }
        } finally {
            this.isFetching = false;
            if (this.abortController) {
                this.abortController = null;
            }
        }
    }

    updateEventList(events) {
        if (!this.eventList) return;

        const items = [];
        events.forEach(event => {
            // Deduplication logic
            let eventId = event.id || event.uuid || event.message_id;
            if (!eventId) {
                // Generate synthetic ID from content
                const contentKey = (event.timestamp || '') + ':' +
                                 (event.message_type || '') + ':' +
                                 (event.message || '');
                let hash = 0;
                for (let i = 0; i < contentKey.length; i++) {
                    const char = contentKey.charCodeAt(i);
                    hash = ((hash << 5) - hash) + char;
                    hash = hash & hash;
                }
                eventId = 'synth:' + hash;
            }

            if (this.processedEventIds.has(eventId)) {
                return;
            }
            this.processedEventIds.add(eventId);

            // Parse structured data for specific event types
            this.parseStructuredData(event);

            if (this.wasCleared(event.timestamp)) return;

            // Skip events without messages (pure data events)
            if (!event.message && !this.shouldDisplayEvent(event)) return;

            const timestamp = event.timestamp ? new Date(event.timestamp) : new Date();
            const severity = this.normalizeSeverity(this.getEventSeverity(event));
            items.push(this.createEventItem(event, timestamp.toLocaleTimeString(), severity));

            // Handle special events
            this.handleSpecialEvents(event);
        });

        // Clean up old IDs if the set gets too large
        if (this.processedEventIds.size > 2000) {
            const it = this.processedEventIds.values();
            for (let i = 0; i < 500; i++) {
                this.processedEventIds.delete(it.next().value);
            }
        }

        this.addEventItems(items);
    }

    createEventItem(event, timestamp, severity) {
        const eventItem = document.createElement('div');
        eventItem.className = 'event-item';

        // Apply specific styles based on event type
        switch (event.message_type) {
            case 'error':
            case 'fatal_error':
            case 'exit':
                eventItem.classList.add('event-item-error');
                break;
            case 'train':
            case 'init_resume_checkpoint':
            case '_train_initial_msg':
                eventItem.classList.add('event-item-train');
                break;
            case 'warning':
                eventItem.classList.add('event-item-warning');
                break;
            case 'info':
                eventItem.classList.add('event-item-info');
                break;
            case 'validation':
            case 'checkpoint':
            case 'success':
                eventItem.classList.add('event-item-success');
                break;
            case 'log':
            case 'notification':
                if (severity === 'error') eventItem.classList.add('event-item-error');
                else if (severity === 'warning') eventItem.classList.add('event-item-warning');
                else if (severity === 'success') eventItem.classList.add('event-item-success');
                else eventItem.classList.add('event-item-info');
                break;
            default:
                eventItem.classList.add('event-item-default');
                break;
        }

        const isLog = event.message_type === 'log';
        const label = this.formatEventType(isLog ? severity : event.message_type);
        const messageContent = isLog ? this.escapeHtml(event.message) : this.formatEnhancedMessage(event);

        eventItem.innerHTML = `
            <div class="event-header">
                ${timestamp ? `<span class="timestamp">[${this.escapeHtml(timestamp)}]</span>` : ''}
                <span class="event-type">${label}</span>
            </div>
            <div class="event-message">${messageContent}</div>
        `;
        eventItem.dataset.severity = severity;
        eventItem.dataset.messageType = event.message_type || '';
        if (event.worker_id) {
            eventItem.dataset.workerId = event.worker_id;
            eventItem.dataset.workerName = event.worker_name || '';
            const source = document.createElement('span');
            source.className = 'text-muted event-source';
            source.textContent = event.worker_name || event.worker_id;
            eventItem.querySelector('.event-header').append(source);
        }

        return eventItem;
    }

    queueReplayedEvent(item) {
        if (!this.pendingReplay.length) {
            requestAnimationFrame(() => this.addEventItems([]));
        }
        // Don't lay out the full gallery before pagination selects the visible rows.
        item.hidden = true;
        this.pendingReplay.push(item);
    }

    removeEventItem(item) {
        for (const media of item.querySelectorAll('[data-preview-src]')) this.previewObserver.unobserve(media);
        item.remove();
    }

    reconcileValidationHistory(retained) {
        const keep = item => !item.dataset.validationId || retained.has(item.dataset.validationId);
        this.pendingReplay = this.pendingReplay.filter(keep);
        let changed = false;
        for (const item of this.eventList.querySelectorAll('[data-validation-id]')) {
            if (keep(item)) continue;
            this.removeEventItem(item);
            changed = true;
        }
        if (changed) this.applyEventFilters();
    }

    addEventItems(items) {
        // Flush older replay rows before any interleaved live events to preserve stream order.
        if (this.pendingReplay.length) {
            items = this.pendingReplay.concat(items);
            this.pendingReplay = [];
        }
        if (!this.eventList || !items.length) return;

        const nearTop = this.eventList.scrollTop <= 5;
        if (!this.eventList.dataset.hydrated) {
            this.eventList.replaceChildren();
            this.eventList.dataset.hydrated = 'true';
        }
        const newest = items.slice().reverse();
        for (const item of newest) {
            for (const media of item.querySelectorAll('[data-preview-src]')) this.previewObserver.observe(media);
        }
        this.eventList.prepend(...newest);
        const isValidation = item => item.classList.contains('event-item-validation-media');
        let validationChanged = newest.some(isValidation);
        // Keep the same separate windows as the server. A burst of logs must not crowd out samples.
        if (this.eventList.childElementCount > this.historyLimit) {
            let events = 0, samples = 0;
            for (const item of Array.from(this.eventList.children)) {
                const position = item.dataset.validationId ? ++samples : ++events;
                if (position <= this.historyLimit) continue;
                validationChanged ||= isValidation(item);
                this.removeEventItem(item);
            }
        }
        this.applyEventFilters({ validationChanged });

        if (nearTop) this.eventList.scrollTop = 0;
    }

    updateWorkerLogs({logs}) {
        const items = [];
        for (const {job_id, worker_id, worker_name, lines} of logs) {
            const key = JSON.stringify([job_id, worker_id]);
            const {lines: previous, tracebacks} = this.workerLogTails.get(key) || {lines: [], tracebacks: new Map()};
            // The heartbeat carries a rolling tail. Match the prior suffix to
            // the new prefix so retries and SSE reconnects skip existing lines.
            let overlap = Math.min(previous.length, lines.length);
            while (overlap && !lines.slice(0, overlap).every((line, index) => line === previous[previous.length - overlap + index])) {
                overlap--;
            }
            this.workerLogTails.delete(key);
            this.workerLogTails.set(key, {lines, tracebacks});
            if (this.workerLogTails.size > this.historyLimit) {
                this.workerLogTails.delete(this.workerLogTails.keys().next().value);
            }

            for (let index = overlap; index < lines.length; index++) {
                const message = lines[index];
                const prefix = message.match(/^\[rank\s*(\d+)\](?:: ?| ?)/i);
                const rank = prefix?.[1] || '';
                const content = prefix ? message.slice(prefix[0].length) : message;
                const header = content === 'Traceback (most recent call last):';
                // The rolling tail can start after the first traceback header.
                const frame = /^ {2}File ".+", line \d+(?:, in .+)?$/.test(content);
                const chain = content === 'During handling of the above exception, another exception occurred:' ||
                    content === 'The above exception was the direct cause of the following exception:';
                const trace = tracebacks.get(rank);
                const elasticPhase = elasticTracePhase(content, trace?.phase, lines[index + 1] || '');
                const exception = /^[a-z_][\w.]*(?::\s.*|:)?$/i.test(content);
                const continues = trace && (
                    chain ||
                    (trace.phase === 'frames' && (/^\s/.test(content) || exception)) ||
                    (trace.phase === 'chained' && header) ||
                    (elasticPhase && trace.phase.startsWith('elastic-'))
                );

                if (header || frame || chain || elasticPhase || continues) {
                    let item = continues ? trace.item : null;
                    if (item && (item.parentElement === this.eventList || items.includes(item))) {
                        item.lastElementChild.append('\n', message);
                    } else {
                        item = this.createWorkerLogItem(worker_id, worker_name, message, 'error');
                        item.classList.add('event-item-traceback');
                        items.push(item);
                    }
                    const phase = elasticPhase || (chain ? 'chained' : exception ? 'ended' : 'frames');
                    tracebacks.set(rank, {item, phase});
                } else {
                    tracebacks.delete(rank);
                    items.push(this.createWorkerLogItem(worker_id, worker_name, message));
                }
            }
        }
        this.addEventItems(items);
    }

    createWorkerLogItem(workerId, workerName, message, severity = 'info') {
        const prefix = workerLogPrefix.exec(message);
        const level = this.normalizeSeverity(prefix?.groups.bracketLevel || prefix?.groups.dashLevel, null);
        let timestamp;
        if (level) {
            const {rank} = prefix.groups;
            timestamp = prefix.groups.timestamp;
            message = message.slice(prefix[0].length);
            if (rank && message !== rank && !message.startsWith(rank + ' ')) {
                message = rank + ' ' + message;
            }
            severity = level;
        }
        return this.createEventItem({
            message,
            message_type: 'log',
            worker_id: workerId,
            worker_name: workerName,
        }, timestamp, severity);
    }

    setupEventFilters() {
        this.filterControls.select = document.getElementById('eventSeverityFilter');
        this.filterControls.includeLower = document.getElementById('eventIncludeLowerLevels');

        this.filterControls.worker = document.getElementById('eventWorkerFilter');
        this.filterControls.workerField = document.getElementById('eventWorkerFilterField');

        if (this.filterControls.select) {
            this.severityFilter = this.normalizeFilterValue(this.severityFilter);
            this.filterControls.select.value = this.severityFilter;
            this.filterControls.select.addEventListener('change', () => {
                this.severityFilter = this.normalizeFilterValue(this.filterControls.select.value);
                localStorage.setItem('eventSeverityFilter', this.severityFilter);
                this.applyEventFilters({ resetPage: true });
            });
        }

        if (this.filterControls.includeLower) {
            this.filterControls.includeLower.checked = this.includeLowerLevels;
            this.filterControls.includeLower.addEventListener('change', () => {
                this.includeLowerLevels = this.filterControls.includeLower.checked;
                localStorage.setItem('eventIncludeLowerLevels', String(this.includeLowerLevels));
                this.applyEventFilters({ resetPage: true });
            });
        }

        this.filterControls.worker?.addEventListener('change', () => {
            this.workerPreference = this.filterControls.worker.value;
            localStorage.setItem('eventWorkerFilter', this.workerPreference);
            this.applyEventFilters({ resetPage: true });
        });
        this.applyEventFilters();
    }

    updateWorkerOptions(items) {
        const {worker, workerField} = this.filterControls;
        if (!worker) return 'all';

        const sources = new Map();
        for (const {dataset} of items) {
            if (dataset.workerId) {
                const key = 'worker:' + dataset.workerId;
                if (!sources.has(key) || sources.get(key) === dataset.workerId) {
                    sources.set(key, dataset.workerName || dataset.workerId);
                }
            }
        }
        const workerOptions = [...sources].sort(([leftId, leftName], [rightId, rightName]) =>
            leftName.localeCompare(rightName) || leftId.localeCompare(rightId));
        const options = [['all', 'All'], ['local', 'Local'], ...workerOptions];
        if (worker.options.length !== options.length || options.some(([id, name], index) => {
            const option = worker.options[index];
            return option.value !== id || option.text !== name;
        })) {
            worker.replaceChildren(...options.map(([id, name]) => new Option(name, id)));
        }

        workerField.hidden = !sources.size;
        worker.value = !workerField.hidden && (this.workerPreference === 'local' || sources.has(this.workerPreference))
            ? this.workerPreference : 'all';
        return worker.value;
    }

    setupCopyButton() {
        this.copyButton = document.getElementById('copyEventLogsBtn');
        if (!this.copyButton || !this.eventList) {
            return;
        }

        const label = this.copyButton.querySelector('.copy-button-label');
        if (label && !label.dataset.originalText) {
            label.dataset.originalText = label.textContent.trim() || 'Copy';
        }

        this.copyButton.addEventListener('click', async () => {
            if (!this.eventList) {
                return;
            }

            const payload = this.buildClipboardPayload();
            if (!payload) {
                this.showCopyFeedback('No events');
                this.scheduleCopyReset();
                return;
            }

            this.copyButton.disabled = true;
            this.copyButton.dataset.copyState = 'copying';

            try {
                await window.UIHelpers.writeToClipboard(payload);
                this.showCopyFeedback('Copied!');
            } catch (error) {
                console.error('[EventHandler] Failed to copy event logs', error);
                this.showCopyFeedback('Copy failed');
            } finally {
                this.copyButton.disabled = false;
                this.scheduleCopyReset();
            }
        });
    }

    showCopyFeedback(message) {
        if (!this.copyButton) {
            return;
        }

        const label = this.copyButton.querySelector('.copy-button-label');
        if (label) {
            if (!label.dataset.originalText) {
                label.dataset.originalText = label.textContent.trim() || 'Copy';
            }
            label.textContent = message;
        }
    }

    scheduleCopyReset() {
        if (!this.copyButton) {
            return;
        }

        if (this.copyResetTimeout) {
            clearTimeout(this.copyResetTimeout);
        this.copyResetTimeout = null;
        }

        this.copyResetTimeout = setTimeout(() => {
            const label = this.copyButton.querySelector('.copy-button-label');
            if (label && label.dataset.originalText) {
                label.textContent = label.dataset.originalText;
            }
            this.copyButton.disabled = false;
            this.copyButton.dataset.copyState = '';
            this.copyResetTimeout = null;
        }, 1600);
    }

    buildClipboardPayload() {
        if (!this.eventList) {
            return '';
        }

        const lines = this.matchingEventItems
            .map((item) => this.serializeEventItem(item))
            .filter((line) => line && line.length);

        if (!lines.length) {
            return '';
        }

        const activeFilter = this.normalizeFilterValue(this.severityFilter);
        if (activeFilter && activeFilter !== 'all') {
            let filterLabel = activeFilter;
            const select = this.filterControls.select;
            if (select && typeof select.selectedIndex === 'number' && select.options && select.options.length) {
                const option = select.options[select.selectedIndex];
                if (option && option.textContent) {
                    filterLabel = option.textContent.trim() || filterLabel;
                }
            }

            const details = [`Filter: ${filterLabel}`];
            if (this.includeLowerLevels) {
                details.push('including lower levels');
            }
            lines.unshift(`# ${details.join(', ')}`);
        }

        return lines.join('\n');
    }

    serializeEventItem(item) {
        if (!item) {
            return '';
        }

        const timestamp = this.normalizeWhitespace(item.querySelector('.timestamp')?.textContent || '');
        const eventType = item.dataset.messageType === 'log' ? 'log' : this.normalizeWhitespace(
            item.querySelector('.event-type')?.textContent || item.dataset.messageType || ''
        );
        const content = item.querySelector('.event-message, .event-headline')?.textContent || item.textContent || '';
        const message = item.classList.contains('event-item-traceback') ? content : this.normalizeWhitespace(content);
        const severity = this.extractSeverityFromItem(item);

        const headerParts = [];
        if (timestamp) {
            headerParts.push(timestamp);
        }
        if (item.dataset.workerName || item.dataset.workerId) {
            headerParts.push(item.dataset.workerName || item.dataset.workerId);
        }
        if (eventType) {
            headerParts.push(eventType);
        }
        if (severity) {
            headerParts.push(`[${severity.toUpperCase()}]`);
        }

        if (!message) {
            return headerParts.join(' ').trim();
        }

        if (!headerParts.length) {
            return message;
        }

        return `${headerParts.join(' ').trim()} ${message}`;
    }

    extractSeverityFromItem(item) {
        if (!item) {
            return '';
        }

        if (item.dataset && item.dataset.severity) {
            return item.dataset.severity;
        }

        const severityClassMap = {
            'event-item-error': 'error',
            'event-item-warning': 'warning',
            'event-item-info': 'info',
            'event-item-train': 'info',
            'event-item-success': 'success',
            'event-item-default': 'info'
        };

        for (const className in severityClassMap) {
            if (
                Object.prototype.hasOwnProperty.call(severityClassMap, className) &&
                item.classList.contains(className)
            ) {
                return severityClassMap[className];
            }
        }

        return '';
    }

    normalizeWhitespace(value) {
        if (typeof value !== 'string') {
            return '';
        }
        return value.replace(/\s+/g, ' ').trim();
    }

    getEventSeverity(event) {
        const typeCandidates = [
            event?.severity,
            event?.level,
            event?.log_level,
            event?.message_type,
            event?.type
        ];

        for (const candidate of typeCandidates) {
            if (!candidate) continue;
            const normalized = String(candidate).toLowerCase();
            if (['fatal_error', 'fatal', 'critical', 'error', 'exception', 'exit'].includes(normalized)) {
                return 'error';
            }
            if (['warn', 'warning'].includes(normalized)) {
                return 'warning';
            }
            if (['debug', 'trace', 'verbose'].includes(normalized)) {
                return 'debug';
            }
        }

        return 'info';
    }

    matchesSeverityFilter(severity) {
        const filterKey = this.normalizeFilterValue(this.severityFilter);
        if (!filterKey || filterKey === 'all') {
            return true;
        }

        const normalizedSeverity = this.normalizeSeverity(severity);
        const filterRank = this.severityRanks[filterKey];
        if (filterRank == null) {
            return true;
        }

        const severityRank = this.severityRanks[normalizedSeverity] ?? this.severityRanks.info;
        if (this.includeLowerLevels) {
            return severityRank <= filterRank;
        }
        return severityRank === filterRank;
    }

    setupEventPagination() {
        const list = this.eventList;
        if (!list) return;

        this.previewObserver = new IntersectionObserver(entries => {
            for (const { target, isIntersecting } of entries) {
                if (!isIntersecting || !target.isConnected) continue;
                this.previewObserver.unobserve(target);
                target.src = target.dataset.previewSrc;
                delete target.dataset.previewSrc;
            }
        }, { root: list });

        list.addEventListener('scroll', () => {
            if (list.clientHeight > 0 && list.scrollTop + list.clientHeight >= list.scrollHeight - 1) {
                this.revealOlderEvents();
                this.fillEventViewport();
            }
        }, { passive: true });

        const observer = new ResizeObserver(() => this.fillEventViewport());
        observer.observe(list);
    }

    revealOlderEvents() {
        const nextPage = this.matchingEventItems.slice(this.eventDisplayLimit, this.eventDisplayLimit + this.eventPageSize);
        for (const item of nextPage) item.hidden = false;
        this.eventDisplayLimit += nextPage.length;
    }

    fillEventViewport() {
        const list = this.eventList;
        // A tall dock can fit a whole page. Reveal enough rows to make it scrollable.
        while (this.eventDisplayLimit < this.matchingEventItems.length && list.clientHeight > 0 &&
               list.scrollHeight <= list.clientHeight) {
            this.revealOlderEvents();
        }
    }

    applyEventFilters({ resetPage = false, validationChanged = true } = {}) {
        const list = this.eventList;
        if (!list) return;

        const items = Array.from(list.querySelectorAll('.event-item'));
        const worker = this.updateWorkerOptions(items);
        const previousEnd = this.matchingEventItems[Math.min(this.matchingEventItems.length, this.eventDisplayLimit) - 1];
        this.matchingEventItems = items.filter((item) => {
            const source = item.dataset.workerId ? 'worker:' + item.dataset.workerId : 'local';
            return (worker === 'all' || source === worker) && this.matchesSeverityFilter(item.dataset.severity);
        });

        const workerChanged = worker !== this.activeWorkerFilter;
        if (resetPage || workerChanged) {
            this.eventDisplayLimit = this.eventPageSize;
            list.scrollTop = 0;
        } else if (this.eventDisplayLimit > this.eventPageSize || list.scrollTop > 5) {
            // Keep already revealed rows visible when live events are prepended.
            this.eventDisplayLimit = Math.max(this.eventDisplayLimit, this.matchingEventItems.indexOf(previousEnd) + 1);
        }
        this.activeWorkerFilter = worker;

        const visible = new Set(this.matchingEventItems.slice(0, this.eventDisplayLimit));
        for (const item of items) {
            const hidden = !visible.has(item);
            if (item.hidden !== hidden) item.hidden = hidden;
        }

        const hasFilter = worker !== 'all' || this.severityFilter !== 'all';
        list.dataset.filtering = String(hasFilter);
        list.dataset.filterEmpty = String(hasFilter && !this.matchingEventItems.length && items.length > 0);
        this.fillEventViewport();
        if (validationChanged || workerChanged) window.eventLightbox?.onValidationChanged();
    }

    formatEventType(type) {
        // Format event type for display
        return type.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
    }

    formatMessage(message) {
        // Add any message formatting logic here
        // For example, highlighting numbers, paths, etc.
        return message;
    }

    parseStructuredData(event) {
        // Parse and store training state from structured events
        switch (event.message_type) {
            case 'configure_webhook':
                // Reset training state when new training starts
                this.resetTrainingState();
                break;

            case 'train':
                if (event.state) {
                    this.currentStep = event.state.global_step || this.currentStep;
                    this.currentEpoch = event.state.current_epoch || this.currentEpoch;
                }
                if (event.loss !== undefined) {
                    this.currentLoss = event.loss;
                }
                if (event.learning_rate !== undefined) {
                    this.learningRate = event.learning_rate;
                }
                if (event.final_epoch !== undefined) {
                    this.totalEpochs = event.final_epoch;
                }
                this.updateProgressDisplay();
                break;

            case 'progress_update':
            case 'lifecycle.stage': {
                const stageInfo = event.stage || event.message;
                if (stageInfo) {
                    const progressInfo = stageInfo.progress || stageInfo;
                    const progressType = stageInfo.progress_type || stageInfo.key || stageInfo.label || 'progress';
                    let currentValue = Number(progressInfo.current ?? progressInfo.current_estimated_index);
                    let totalValue = Number(progressInfo.total ?? progressInfo.total_elements);
                    if (!Number.isFinite(currentValue) || !Number.isFinite(totalValue) || totalValue <= 0) {
                        const percentValue = Number(progressInfo.percent ?? progressInfo.progress ?? 0);
                        currentValue = Number.isFinite(percentValue) ? percentValue : 0;
                        totalValue = 100;
                    }
                    const stageStatus = this.extractLifecycleStatus(stageInfo);

                    // Clear completed lifecycle events when a Running lifecycle event arrives
                    if (stageStatus === 'running') {
                        this.clearCompletedLifecycleEvents();
                    }

                    const progressElement = this.updateProgressBar(
                        String(progressType),
                        currentValue,
                        totalValue,
                        stageInfo.readable_type || stageInfo.label || this.prettifyLabel(progressType)
                    );
                    this.updateLifecycleProgressState(progressElement, stageStatus);
                }
                break;
            }

            case 'training_config':
                if (event.total_num_steps) {
                    this.totalSteps = event.total_num_steps;
                }
                if (event.total_num_epochs) {
                    this.totalEpochs = event.total_num_epochs;
                }
                break;

            case 'training_status':
                const trainingStatus = String(event.status || '').toLowerCase();
                if (['failed', 'error', 'cancelled', 'stopped', 'completed'].includes(trainingStatus)) {
                    this.resetTrainingState();
                }
                break;

            case 'exit':
            case 'fatal_error':
                // Clear progress displays on completion/error
                this.clearProgressDisplays();
                break;
        }
    }

    resetTrainingState() {
        // Reset all training state variables
        this.currentStep = 0;
        this.totalSteps = 0;
        this.currentEpoch = 0;
        this.totalEpochs = 0;
        this.currentLoss = 0;
        this.learningRate = 0;

        // Clear any existing progress displays
        this.clearProgressDisplays();
    }

    clearProgressDisplays() {
        const progressContainer = document.getElementById('trainingProgress');
        if (progressContainer) {
            // Use dynamic removal instead of innerHTML swap to avoid full redraw
            while (progressContainer.firstChild) {
                progressContainer.removeChild(progressContainer.firstChild);
            }
        }

        const progressBars = document.getElementById('progressBars');
        if (progressBars) {
            // Use dynamic removal instead of innerHTML swap to avoid full redraw
            while (progressBars.firstChild) {
                progressBars.removeChild(progressBars.firstChild);
            }
        }
    }

    clearCompletedLifecycleEvents() {
        const progressBars = document.getElementById('progressBars');
        if (!progressBars) {
            return;
        }

        // Find all progress items that are at 100% and remove them
        const progressItems = Array.from(progressBars.querySelectorAll('.progress-item'));
        for (const item of progressItems) {
            const lifecycleStatus = String(item.dataset.lifecycleStatus || '').toLowerCase();
            if (this.isTerminalLifecycleStatus(lifecycleStatus)) {
                item.remove();
                continue;
            }

            const current = Number(item.dataset.current);
            const total = Number(item.dataset.total);

            if (Number.isFinite(current) && Number.isFinite(total) && total > 0) {
                const percent = (current / total) * 100;
                if (percent >= 99.9) {
                    item.remove();
                }
            }
        }
    }

    isTerminalLifecycleStatus(status) {
        if (!status) {
            return false;
        }
        const normalized = String(status).toLowerCase();
        return ['completed', 'complete', 'failed', 'error', 'fatal', 'cancelled', 'canceled', 'stopped', 'terminated'].includes(normalized);
    }

    extractLifecycleStatus(stageInfo) {
        if (!stageInfo || typeof stageInfo !== 'object') {
            return '';
        }

        const candidates = [
            stageInfo.status,
            stageInfo.state,
            stageInfo.progress_status,
            stageInfo.progress?.status,
            stageInfo.stage?.status,
        ];

        for (const candidate of candidates) {
            if (typeof candidate === 'string' && candidate.trim()) {
                return candidate.trim().toLowerCase();
            }
        }
        return '';
    }

    updateLifecycleProgressState(progressElement, status) {
        if (!progressElement) {
            return;
        }
        const normalizedStatus = status ? String(status).toLowerCase() : '';
        if (normalizedStatus) {
            progressElement.dataset.lifecycleStatus = normalizedStatus;
        }

        if (this.isTerminalLifecycleStatus(normalizedStatus)) {
            this.scheduleProgressItemRemoval(progressElement);
        }
    }

    scheduleProgressItemRemoval(progressElement) {
        if (!progressElement || progressElement.dataset.removalScheduled === 'true') {
            return;
        }
        progressElement.dataset.removalScheduled = 'true';
        progressElement.classList.add('progress-complete');
        setTimeout(() => {
            if (!progressElement.parentNode) {
                return;
            }
            progressElement.style.transition = 'opacity 0.5s';
            progressElement.style.opacity = '0';
            setTimeout(() => {
                if (progressElement && progressElement.parentNode) {
                    progressElement.remove();
                }
            }, 500);
        }, 3000);
    }

    shouldDisplayEvent(event) {
        // Determine if an event without a message should still be displayed
        return ['train', 'validation', 'checkpoint'].includes(event.message_type);
    }

    extractJobId(event, data) {
        const candidates = [
            event?.job_id,
            data?.job_id,
            data?.jobID,
            data?.jobId,
            data?.job_id_current,
            this.lastKnownJobId,
        ];

        for (const candidate of candidates) {
            if (typeof candidate === 'string' && candidate.trim()) {
                return candidate.trim();
            }
        }
        return null;
    }

    getTrainerActionsInstance() {
        if (window.TrainerActionsInstance && typeof window.TrainerActionsInstance.updateButtonStates === 'function') {
            return window.TrainerActionsInstance;
        }
        if (window.trainerMain && window.trainerMain.actions && typeof window.trainerMain.actions.updateButtonStates === 'function') {
            return window.trainerMain.actions;
        }
        return null;
    }

    notifyTrainingState(status, data = {}, options = {}) {
        const normalizedStatus = String(status || '').toLowerCase();
        if (!normalizedStatus) {
            return;
        }

        const jobId = this.extractJobId({ job_id: data?.job_id }, data) || this.lastKnownJobId || null;

        if (jobId) {
            this.lastKnownJobId = jobId;
        }

        const terminalStatuses = new Set(['failed', 'error', 'fatal', 'fatal_error', 'cancelled', 'canceled', 'stopped', 'completed', 'terminated']);
        const activeStatuses = new Set(['running', 'starting', 'initializing', 'initialising', 'configuring']);
        const isTraining = options.forceTraining === true || activeStatuses.has(normalizedStatus);
        const shouldResetProgress = options.resetProgress === true || terminalStatuses.has(normalizedStatus);

        // Clear completed lifecycle events when training enters running state
        // Do this before the early return so it happens on every 'running' event
        if (normalizedStatus === 'running') {
            this.clearCompletedLifecycleEvents();
        }

        if (this.lastReportedStatus === normalizedStatus && !options.force && jobId === this.lastKnownJobId && !shouldResetProgress) {
            return;
        }

        this.lastReportedStatus = normalizedStatus;

        const trainerActions = this.getTrainerActionsInstance();
        if (trainerActions) {
            trainerActions.updateButtonStates(isTraining);
        }

        const body = document?.body;
        if (body) {
            body.dataset.trainingActive = isTraining ? 'true' : 'false';
        }

        const jobIdInput = document.getElementById('job_id');
        if (jobIdInput) {
            if (isTraining && jobId) {
                jobIdInput.value = jobId;
            } else if (!isTraining && (!jobId || jobIdInput.value === jobId)) {
                jobIdInput.value = '';
            }
        }

        const trainerStore = window.Alpine && typeof window.Alpine.store === 'function' ? window.Alpine.store('trainer') : null;
        if (trainerStore) {
            trainerStore.isTraining = isTraining;
            if (shouldResetProgress) {
                trainerStore.trainingProgress = {};
            }
        }

        const statusDetail = {
            status: normalizedStatus,
            job_id: jobId,
            source: options.source || 'event-handler',
        };
        if (data && typeof data === 'object') {
            const possibleMessage = data.message || data.error || data.detail;
            if (possibleMessage) {
                statusDetail.message = possibleMessage;
            }
        }
        window.dispatchEvent(new CustomEvent('training-status', { detail: statusDetail }));

        if (shouldResetProgress) {
            window.dispatchEvent(new CustomEvent('training-progress', { detail: { reset: true, job_id: jobId } }));
            this.resetTrainingState();
        }
    }

    transformApiProgressPayload(progress, jobId) {
        if (!progress || typeof progress !== 'object') {
            return null;
        }

        const toNumber = (value) => {
            if (value === null || value === undefined || value === '') {
                return null;
            }
            const parsed = Number(value);
            return Number.isFinite(parsed) ? parsed : null;
        };

        // Extract nested metrics (rate statistics are stored under progress.metrics)
        const metrics = progress.metrics || {};

        const detail = {
            percentage: toNumber(progress.percent ?? progress.percentage) ?? 0,
            percent: toNumber(progress.percent ?? progress.percentage) ?? 0,
            current_step: toNumber(progress.current_step ?? progress.step ?? progress.current) ?? 0,
            total_steps: toNumber(progress.total_steps ?? progress.total ?? progress.max_steps) ?? 0,
            epoch: toNumber(progress.epoch ?? progress.current_epoch) ?? 0,
            total_epochs: toNumber(progress.total_epochs ?? progress.final_epoch ?? progress.total_epoch) ?? 0,
            loss: toNumber(progress.loss ?? metrics.loss),
            learning_rate: toNumber(progress.learning_rate ?? progress.lr ?? metrics.learning_rate ?? metrics.lr),
            step_speed_seconds: toNumber(metrics.step_speed_seconds ?? metrics.seconds_per_step ?? metrics.iteration_step_time_seconds),
            steps_per_second: toNumber(metrics.steps_per_second),
            samples_per_second: toNumber(metrics.samples_per_second),
            effective_batch_size: toNumber(metrics.effective_batch_size ?? metrics.total_batch_size),
            job_id: jobId || this.lastKnownJobId || null,
        };

        return detail;
    }

    async syncTrainingStatusFromApi(options = {}) {
        if (this.stateSyncInFlight) {
            return this.stateSyncInFlight;
        }

        const source = options.source || 'callback-sync';

        this.stateSyncInFlight = (async () => {
            try {
                const response = await ApiClient.fetch(
                    '/api/training/status',
                    {
                        method: 'GET',
                        cache: 'no-store',
                        credentials: 'include',
                        headers: {
                            'Accept': 'application/json',
                        },
                    },
                    { forceApi: true }
                );

                if (!response.ok) {
                    return null;
                }

                const data = await response.json();
                const normalizedStatus = String(data.status || 'idle').toLowerCase();
                const activeStatuses = new Set(['running', 'starting', 'initializing', 'initialising', 'configuring']);
                const shouldReset = !activeStatuses.has(normalizedStatus);

                this.notifyTrainingState(
                    normalizedStatus || 'idle',
                    { ...data, source },
                    { resetProgress: shouldReset, force: true }
                );

                if (!shouldReset && data.progress && typeof data.progress === 'object') {
                    const detail = this.transformApiProgressPayload(data.progress, data.job_id);
                    if (detail) {
                        window.dispatchEvent(new CustomEvent('training-progress', { detail }));
                    }
                }

                return data;
            } catch (error) {
                console.debug('[EventHandler] Failed to sync training status from API', error);
                return null;
            } finally {
                this.stateSyncInFlight = null;
            }
        })();

        return this.stateSyncInFlight;
    }

    formatEnhancedMessage(event) {
        let message = event.message || '';

        // For training events, show structured data even without message
        if (event.message_type === 'train') {
            const parts = [];
            if (event.state && event.state.global_step !== undefined) {
                parts.push(`Step: ${event.state.global_step}${this.totalSteps ? '/' + this.totalSteps : ''}`);
            }
            if (event.loss !== undefined) {
                parts.push(`Loss: ${event.loss.toFixed(4)}`);
            }
            if (event.learning_rate !== undefined) {
                parts.push(`LR: ${event.learning_rate.toExponential(2)}`);
            }
            if (event.epoch !== undefined) {
                parts.push(`Epoch: ${event.epoch}/${event.final_epoch || '?'}`);
            }

            if (parts.length > 0) {
                message = parts.join(' | ');
            }
        }

        // For progress updates, format the progress info
        else if (event.message_type === 'progress_update' || event.message_type === 'lifecycle.stage') {
            const stageInfo = event.stage || event.message || {};
            const progress = stageInfo.progress || stageInfo;
            const label = stageInfo.readable_type || stageInfo.label || stageInfo.progress_type || stageInfo.key;
            let currentVal = Number(progress.current_estimated_index ?? progress.current);
            if (!Number.isFinite(currentVal)) {
                currentVal = NaN;
            }
            let totalVal = Number(progress.total_elements ?? progress.total);
            if (!Number.isFinite(totalVal)) {
                totalVal = NaN;
            }
            let percent = Number(progress.percent ?? progress.progress);
            if (!Number.isFinite(percent)) {
                percent = NaN;
            }
            if (!Number.isFinite(currentVal) || !Number.isFinite(totalVal) || totalVal <= 0) {
                currentVal = Number.isFinite(percent) ? percent : 0;
                totalVal = 100;
            } else if (!Number.isFinite(percent)) {
                percent = (currentVal / totalVal) * 100;
            }
            if (Number.isFinite(percent)) {
                message = `${this.prettifyLabel(label)}: ${currentVal}/${totalVal} (${percent.toFixed(1)}%)`;
            } else {
                message = `${this.prettifyLabel(label)}: ${currentVal}/${totalVal}`;
            }
        }

        const escaped = this.escapeHtml(message || '');
        return escaped.replace(/\n/g, '<br>');
    }

    updateProgressDisplay() {
        // Update any global progress displays
        const progressContainer = document.getElementById('trainingProgress');
        if (progressContainer && this.totalSteps > 0) {
            const progress = (this.currentStep / this.totalSteps) * 100;
            progressContainer.innerHTML = `
                <div class="progress mb-2">
                    <div class="progress-bar" role="progressbar"
                         style="width: ${progress}%"
                         aria-valuenow="${this.currentStep}"
                         aria-valuemin="0"
                         aria-valuemax="${this.totalSteps}">
                        ${this.currentStep}/${this.totalSteps} steps
                    </div>
                </div>
                <div class="training-stats">
                    <span>Epoch: ${this.currentEpoch}/${this.totalEpochs}</span>
                    <span>Loss: ${this.currentLoss.toFixed(4)}</span>
                    <span>LR: ${this.learningRate.toExponential(2)}</span>
                </div>
            `;
        }
    }

    prettifyLabel(value) {
        if (!value) return 'Progress';
        return String(value)
            .replace(/[_-]+/g, ' ')
            .replace(/\b\w/g, function(chr) {
                return chr.toUpperCase();
            });
    }

    updateProgressBar(type, current, total, label) {
        // Update specific progress bars for different operations
        const safeType = type.replace(/[^a-z0-9]/gi, '-').toLowerCase();
        const progressId = `progress-${safeType}`;
        let progressElement = document.getElementById(progressId);

        if (!progressElement) {
            // Create progress element if it doesn't exist
            const progressContainer = document.getElementById('progressBars');
            if (progressContainer) {
                const progressDiv = document.createElement('div');
                progressDiv.id = progressId;
                progressDiv.className = 'progress-item mb-2';
                progressDiv.dataset.type = type; // Store original type
                progressContainer.appendChild(progressDiv);
                progressElement = progressDiv;
            }
        }

        if (progressElement) {
            const safeTotal = Number.isFinite(Number(total)) && Number(total) > 0 ? Number(total) : 100;
            const safeCurrent = Number.isFinite(Number(current)) ? Number(current) : 0;
            const percent = Math.min(100, (safeCurrent / safeTotal) * 100);
            const formattedType = (label || type).replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());

            progressElement.innerHTML = `
                <label class="progress-label">${formattedType}</label>
                <div class="progress">
                    <div class="progress-bar progress-bar-striped progress-bar-animated"
                         role="progressbar"
                         style="width: ${percent}%"
                         aria-valuenow="${current}"
                         aria-valuemin="0"
                         aria-valuemax="${total}">
                        ${current}/${total} (${percent.toFixed(1)}%)
                    </div>
                </div>
            `;

            // Update data attributes for potential future reference
            progressElement.dataset.current = current;
            progressElement.dataset.total = total;

            // Remove completed progress bars after a delay
            if (current >= total && percent >= 99.9) {
                this.scheduleProgressItemRemoval(progressElement);
            }

            return progressElement;
        }

        return null;
    }

    handleSpecialEvents(event) {
        // Handle special event types that might update UI state
        switch (event.message_type) {
            case 'training_complete':
                window.trainerUI?.showToast('Training completed successfully!', 'success');
                break;
            case 'fatal_error':
                window.trainerUI?.showToast(this.formatEnhancedMessage(event) || 'Fatal error occurred during training!', 'error');
                break;
            case 'checkpoint_saved':
                window.trainerUI?.showToast('Checkpoint saved', 'info');
                break;
        }
    }

    handleExit() {
        // Don't reset the event list, just add the exit message
        this.updateEventList([{
            message_type: 'info',
            message: 'Training session ended. Ready for new configuration.',
            timestamp: new Date().toISOString()
        }]);

        // Clear training state but don't reset event index
        this.clearProgressDisplays();

        // Reset status displays
        const statusContainers = ['submitStatus', 'runStatus', 'cancelStatus'];
        statusContainers.forEach(id => {
            const element = document.getElementById(id);
            if (element) element.innerHTML = '';
        });

        // Continue listening for new events (no need to restart from 0)
        // The fetch loop is already running
    }

    wasCleared(timestamp) {
        if (this.historyClearedAt === null) return false;
        const eventTime = typeof timestamp === 'number' ? timestamp * 1000 : Date.parse(timestamp);
        return eventTime < this.historyClearedAt;
    }

    clearEventHistory() {
        this.historyClearedAt = Date.now();
        this.pendingReplay = [];
        this.previewObserver?.disconnect();
        this.eventList?.replaceChildren();
        // Keep the stream cursors and worker log tails so an update extends the cleared history.
        this.applyEventFilters({ resetPage: true });
    }

    resetLocalEvents() {
        this.pendingReplay = this.pendingReplay.filter(item => item.dataset.workerId);
        this.eventList?.querySelectorAll('.event-item:not([data-worker-id])').forEach(item => this.removeEventItem(item));
        this.applyEventFilters();
    }

    setConnectionStatus(connected, message = null, showMessage = false) {
        const eventStatus = document.getElementById('eventStatus');

        const statusText = connected ? 'Connected' : (message || 'Disconnected');
        const statusIcon = connected ? 'fa-circle text-success' : 'fa-circle text-danger';
        const statusContent = `<i class="fas ${statusIcon}"></i> ${statusText}`;

        // Update event display status if element exists
        if (eventStatus) {
            eventStatus.innerHTML = statusContent;
        }

        // Only show message in event list if requested
        if (showMessage) {
            this.updateEventList([{
                message_type: 'info',
                message: connected ? 'Connected to callback server.' : 'Disconnected from callback server.',
                timestamp: new Date().toISOString()
            }]);
        }
    }

    startFetching() {
        // Add initial connection message
        this.isActive = true;
        if (this.pollTimeout) {
            clearTimeout(this.pollTimeout);
            this.pollTimeout = null;
        }
        this.updateEventList([{
            message_type: 'info',
            message: 'Connecting to callback server...',
            timestamp: new Date().toISOString()
        }]);

        this.fetchBroadcastEvents();
    }

    cleanup() {
        this.isActive = false;
        this.isFetching = false;
        // Abort any pending requests
        if (this.abortController) {
            this.abortController.abort();
            this.abortController = null;
        }
        this.isReconnecting = false;
        // Clear reconnect timeout
        if (this.reconnectTimeout) {
            clearTimeout(this.reconnectTimeout);
            this.reconnectTimeout = null;
        }
        if (this.pollTimeout) {
            clearTimeout(this.pollTimeout);
            this.pollTimeout = null;
        }
        // Clear health check interval
        if (this.healthCheckInterval) {
            clearInterval(this.healthCheckInterval);
            this.healthCheckInterval = null;
        }
        this.healthCheckInFlight = false;
        // Close WebSocket if open
        if (this.websocket) {
            this.websocket.close();
            this.websocket = null;
        }
        if (this.websocketReconnectTimeout) {
            clearTimeout(this.websocketReconnectTimeout);
            this.websocketReconnectTimeout = null;
        }
        if (this.copyResetTimeout) {
            clearTimeout(this.copyResetTimeout);
            this.copyResetTimeout = null;
        }
    }

    startHealthCheckPolling() {
        // Poll health endpoint while reconnecting without flooding the server
        if (this.healthCheckInterval) {
            clearInterval(this.healthCheckInterval);
        }

        this.healthCheckInterval = setInterval(async () => {
            if (!this.isReconnecting || !this.isActive) {
                clearInterval(this.healthCheckInterval);
                this.healthCheckInterval = null;
                return;
            }

            if (this.healthCheckInFlight) {
                return;
            }

            this.healthCheckInFlight = true;

            let isHealthy = false;
            try {
                isHealthy = await this.checkServerHealth();
            } finally {
                this.healthCheckInFlight = false;
            }
            if (isHealthy && this.isReconnecting) {
                // Health check passed - server is back online
                clearInterval(this.healthCheckInterval);
                this.healthCheckInterval = null;
                this.isReconnecting = false;
                // Clear any pending reconnect timeout
                if (this.reconnectTimeout) {
                    clearTimeout(this.reconnectTimeout);
                    this.reconnectTimeout = null;
                }
                // Reset attempts and connect immediately
                this.reconnectAttempts = 0;
                this.reconnectDelay = 1000;

                // Mark as connected immediately since health check passed
                this.handleConnectionStateChange(true);
                this.syncTrainingStatusFromApi({ source: 'callback-healthcheck' });
                // Resuming broadcast polling

                // Resume broadcast polling
                this.fetchBroadcastEvents();
            }
        }, 750); // Limit health checks while reconnecting
    }

    escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    connectWebSocket() {
        if (!this.isActive) {
            return;
        }
        try {
            if (this.pollTimeout) {
                clearTimeout(this.pollTimeout);
                this.pollTimeout = null;
            }
            const wsUrl = ApiClient.resolveWebsocket('/api/training/events/stream', { forceApi: true });
            this.websocket = new WebSocket(wsUrl);

            this.websocket.onopen = () => {
                console.log('WebSocket connected for event streaming');
                this.handleConnectionStateChange(true);
                this.setConnectionStatus(true, null, false);
            };

            this.websocket.onmessage = (event) => {
                const data = JSON.parse(event.data);

                if (data.error) {
                    console.error('WebSocket error:', data.error);
                    return;
                }

                if (data.training_runs) {
                    window.dispatchEvent(new CustomEvent('worker-training-runs', { detail: data.training_runs }));
                }
                if (data.event) {
                    // Process single event from WebSocket
                    this.processProcessKeeperEvents([data.event]);
                }
            };

            this.websocket.onerror = (error) => {
                console.error('WebSocket error:', error);
                this.websocket = null;
                this.useWebSocket = false; // Fall back to polling
                this.fetchBroadcastEvents(); // Start polling
            };

            this.websocket.onclose = () => {
                console.log('WebSocket disconnected');
                this.websocket = null;
                if (!this.isActive) {
                    return;
                }

                this.handleConnectionStateChange(false);

                // Try to reconnect after a delay
                if (this.websocketReconnectTimeout) {
                    clearTimeout(this.websocketReconnectTimeout);
                }
                this.websocketReconnectTimeout = setTimeout(() => {
                    this.websocketReconnectTimeout = null;
                    if (this.useWebSocket && !this.websocket && this.isActive) {
                        this.connectWebSocket();
                    }
                }, 2000);
            };
        } catch (error) {
            console.error('Failed to connect WebSocket:', error);
            this.useWebSocket = false;
            this.fetchBroadcastEvents(); // Fall back to polling
        }
    }

    processProcessKeeperEvents(events) {
        // Convert process keeper events to the format expected by updateEventList
        const formattedEvents = events.map(event => {
            const jobId = this.extractJobId(event, event.data);
            const baseEvent = {
                id: event.id || event.uuid || event.message_id || event.data?.id,
                timestamp: event.timestamp || new Date().toISOString(),
                message_type: event.type || 'info'
            };

            // Handle different event types from process keeper
            if (event.type === 'state') {
                const status = event.data?.status;
                baseEvent.message_type = this.mapStatusToEventType(status);
                baseEvent.message = this.formatStateMessage(status, event.data);
                if (status) {
                    this.notifyTrainingState(status, { ...event.data, job_id: jobId }, { resetProgress: ['failed', 'error', 'fatal', 'cancelled', 'stopped', 'terminated', 'completed'].includes(String(status).toLowerCase()) });
                }

                // Update training state if relevant
                if (event.data?.config) {
                    this.parseTrainingConfig(event.data.config);
                }
            } else if (event.type === 'error') {
                baseEvent.message_type = 'error';
                baseEvent.message = event.message || event.data?.message || 'Unknown error';
                this.notifyTrainingState('error', { message: baseEvent.message, ...event.data, job_id: jobId }, { resetProgress: true });
            } else if (event.type === 'webhook') {
                baseEvent.message_type = 'info';
                baseEvent.message = event.data?.message || '';
            } else if (event.type === 'training.status') {
                const statusValue = (event.data?.status || event.status || '').toLowerCase();
                baseEvent.message_type = this.mapStatusToEventType(statusValue);
                baseEvent.message = event.message || `Training status updated: ${statusValue}`;
                if (statusValue) {
                    this.notifyTrainingState(statusValue, { ...event.data, job_id: jobId }, { resetProgress: ['failed', 'error', 'fatal', 'cancelled', 'stopped', 'completed'].includes(statusValue) });
                }
            } else if (event.type === 'notification') {
                const severity = String(event.severity || '').toLowerCase();
                const statusValue = String(event.data?.status || event.data?.state || event.status || '').toLowerCase();
                const isFailureStatus = ['failed', 'error', 'fatal', 'crashed'].includes(statusValue);
                if (severity === 'critical' || severity === 'fatal' || (severity === 'error' && isFailureStatus)) {
                    baseEvent.message_type = 'fatal_error';
                    this.notifyTrainingState('error', { ...event.data, job_id: jobId, message: event.message || event.title }, { resetProgress: true });
                } else if (severity === 'error') {
                    baseEvent.message_type = 'error';
                } else if (severity === 'warning') {
                    baseEvent.message_type = 'warning';
                } else if (severity === 'success') {
                    baseEvent.message_type = 'success';
                } else {
                    baseEvent.message_type = 'info';
                }
                baseEvent.message = event.message || event.title || '';
            } else if (event.type === 'progress') {
                baseEvent.message_type = 'train';
                baseEvent.state = event.data;
                baseEvent.loss = event.data?.loss;
                baseEvent.learning_rate = event.data?.learning_rate;

                // Don't show empty progress events
                if (!event.data || Object.keys(event.data).length === 0) {
                    return null;
                }
            } else if (event.type === 'exit') {
                this.notifyTrainingState('idle', { job_id: jobId }, { resetProgress: true, force: true });
            }

            return baseEvent;
        }).filter(event => event !== null);

        if (formattedEvents.length > 0) {
            this.updateEventList(formattedEvents);
        }
    }

    mapStatusToEventType(status) {
        const statusMap = {
            'starting': 'init_resume_checkpoint',
            'running': '_train_initial_msg',
            'completed': 'training_complete',
            'failed': 'fatal_error',
            'aborted': 'exit',
            'paused': 'info',
            'resumed': 'info',
            'config_updated': 'info'
        };
        return statusMap[status] || 'info';
    }

    formatStateMessage(status, data) {
        const detailRaw = data?.message || data?.detail || data?.error;
        const detail = typeof detailRaw === 'string' ? detailRaw.trim() : detailRaw;
        const messages = {
            'starting': 'Training process starting...',
            'running': 'Training is running',
            'completed': 'Training completed successfully',
            'failed': detail ? `Training failed: ${detail}` : 'Training failed',
            'aborted': detail ? `Training was aborted: ${detail}` : 'Training was aborted',
            'aborting': 'Aborting training...',
            'paused': 'Training paused',
            'resumed': 'Training resumed',
            'config_updated': 'Configuration updated'
        };
        return messages[status] || `Status: ${status}`;
    }

    parseTrainingConfig(config) {
        // Extract training parameters from config
        if (config['--num_train_epochs']) {
            this.totalEpochs = parseInt(config['--num_train_epochs']);
        }
        if (config['--max_train_steps']) {
            this.totalSteps = parseInt(config['--max_train_steps']);
        }
    }

    handleConnectionStateChange(newState) {
        const wasConnected = this.isConnected;
        this.isConnected = newState;

        if (newState && !wasConnected) {
            // We just connected
            if (!this.hasConnectedBefore) {
                // First time connection
                this.hasConnectedBefore = true;
                this.updateEventList([{
                    message_type: 'info',
                    message: 'Connected to server',
                    timestamp: new Date().toISOString()
                }]);
            } else {
                // Reconnection
                this.updateEventList([{
                    message_type: 'info',
                    message: 'Reconnected to server',
                    timestamp: new Date().toISOString()
                }]);
            }
            this.setConnectionStatus(true, null, true);
            const syncSource = this.hasConnectedBefore ? 'callback-reconnected' : 'callback-connected';
            this.syncTrainingStatusFromApi({ source: syncSource });
        } else if (!newState && wasConnected) {
            // We just disconnected
            this.updateEventList([{
                message_type: 'error',
                message: 'Disconnected from server',
                timestamp: new Date().toISOString()
            }]);
            this.setConnectionStatus(false, null, true);
            this.notifyTrainingState('disconnected', { job_id: this.lastKnownJobId, reason: 'callback-disconnected' }, { force: true });
            this.syncTrainingStatusFromApi({ source: 'callback-disconnected' });
        }
    }

    // Public methods for external control
    pause() {
        this.cleanup();
    }

    resume() {
        this.startFetching();
    }
}

// Initialize event handler when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    window.eventHandler = new EventHandler();
});

// Add CSS for connection error animation and progress bars
const style = document.createElement('style');
style.textContent = `
    .connection-error {
        animation: pulse 2s infinite;
    }

    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.5; }
        100% { opacity: 1; }
    }

    .event-header {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        column-gap: 0.5rem;
        align-items: baseline;
        margin-bottom: 0.25rem;
        overflow-wrap: anywhere;
    }

    .event-header .timestamp {
        grid-column: 1;
    }

    .event-type {
        grid-column: 2;
        text-align: center;
        font-weight: 600;
        color: #6c757d;
    }

    .event-header .event-source {
        grid-column: 3;
        text-align: right;
    }

    .event-message {
        padding-left: 1rem;
    }

    .event-item-traceback .event-message {
        white-space: pre-wrap;
        overflow-wrap: anywhere;
    }

    .event-item-success {
        background-color: #d4edda;
        color: #155724;
        border-left: 4px solid #28a745;
    }

    .event-item-warning {
        background-color: rgba(255, 193, 7, 0.15);
        color: #ffcd39;
        border-left: 4px solid #ffc107;
    }

    .event-item-state {
        background-color: #d1ecf1;
        color: #0c5460;
        border-left: 4px solid #17a2b8;
    }

    .event-item-progress {
        background-color: #e7f3ff;
        color: #004085;
        border-left: 4px solid #0066cc;
    }

    .progress-item {
        margin-bottom: 1rem;
        padding: 0.5rem;
        background-color: rgba(0, 0, 0, 0.03);
        border-radius: 0.25rem;
    }

    .progress-label {
        font-weight: 500;
        margin-bottom: 0.25rem;
        display: block;
        color: #495057;
    }

    .progress-complete {
        background-color: rgba(40, 167, 69, 0.1);
    }

    .training-stats {
        display: flex;
        gap: 1rem;
        margin-top: 0.5rem;
        font-size: 0.9em;
        color: #6c757d;
    }

    .training-stats span {
        padding: 0.25rem 0.5rem;
        background-color: rgba(0, 0, 0, 0.05);
        border-radius: 0.25rem;
    }

    .event-display {
        margin-top: 1.5rem;
    }
`;
document.head.appendChild(style);
