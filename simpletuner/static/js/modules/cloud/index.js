/**
 * Cloud Dashboard - Main Component Index
 *
 * Combines all modules into the main cloudDashboardComponent.
 * This file must be loaded after all other cloud modules.
 *
 * Module loading order:
 * State modules (loaded first):
 *   state/setup-state.js
 *   state/provider-state.js
 *   state/metrics-state.js
 *   state/publishing-state.js
 *   state/system-status-state.js
 *   state/upload-state.js
 *   state/ui-state.js
 *   state/modals-state.js
 *   state/connection-state.js
 *   state/index.js
 *
 * Method modules:
 *   providers.js
 *   job-submission.js
 *   metrics.js
 *   system-status.js
 *   admin-modal.js
 *   onboarding.js
 *   utilities.js
 *   job-notifications.js
 *
 * Main component:
 *   index.js (this file)
 */

if (!window.cloudDashboardComponent) {
    window.cloudDashboardComponent = function(initialData) {
        try {
        // Use the composed state factory
        const state = window.cloudStateFactory(initialData);

        // Core methods that stay in the main component
        const coreMethods = {
            /**
             * Load essential data required for initial UI render.
             * These must complete before the dashboard is usable.
             */
            _loadCoreData() {
                this.loadProviders();
                this.loadMetrics();
            },

            /**
             * Load secondary data that enhances the UI but isn't critical.
             * Can run in parallel after core data loads.
             */
            _loadOptionalData() {
                this.loadSystemStatus();
                this.loadPublishingStatus();
                this.loadHints();
                this.loadOnboardingState();
                this.loadAvailableConfigs();
            },

            /**
             * Start background polling and notification handlers.
             */
            _startBackgroundTasks() {
                if (typeof this.initJobNotifications === 'function') {
                    this.initJobNotifications();
                }
                this.startPolling();
                this.startHealthCheckAutoRefresh();
            },

            /**
             * Main initialization sequence.
             * Groups calls into: core data, optional data, background tasks.
             */
            _runCoreInitialization() {
                this.skipHardwarePrompt = localStorage.getItem(this.hardwarePromptKey()) === 'true';
                this._loadCoreData();
                this._loadOptionalData();
                this._startBackgroundTasks();
                this.initSSEConnectionMonitor();
                this.$watch('$store.trainer.activeEnvironment', () => this.loadPublishingStatus());
                this.$watch('activeProvider', () => this.loadProviderConfig());
            },

            async init() {
                // Wait for auth before making any API calls
                // First-run admin setup is handled in the Manage Users tab (admin_tab.html)
                const canProceed = await window.waitForAuthReady();
                if (!canProceed) {
                    return;
                }

                this._runCoreInitialization();
            },

            initSSEConnectionMonitor() {
                // Get initial state from SSEManager if available
                if (window.SSEManager) {
                    try {
                        const state = window.SSEManager.getState();
                        this.sseConnection.status = state.connectionState || 'unknown';
                        this.sseConnection.lastUpdated = new Date();
                    } catch (e) {
                        this.sseConnection.status = 'unknown';
                    }
                }

                // Listen for connection status events
                this._sseEventHandler = (event) => {
                    if (event.detail) {
                        this.sseConnection.status = event.detail.status || 'unknown';
                        this.sseConnection.message = event.detail.message || '';
                        this.sseConnection.lastUpdated = new Date();
                    }
                };
                document.addEventListener('trainer-connection-status', this._sseEventHandler);

                if (!window.__cloudOriginalUpdateConnectionStatus) {
                    window.__cloudOriginalUpdateConnectionStatus = window.updateConnectionStatus;
                }
                const self = this;
                window.updateConnectionStatus = function(status, message) {
                    self.sseConnection.status = status || 'unknown';
                    self.sseConnection.message = message || '';
                    self.sseConnection.lastUpdated = new Date();
                    if (typeof window.__cloudOriginalUpdateConnectionStatus === 'function') {
                        window.__cloudOriginalUpdateConnectionStatus(status, message);
                    }
                };
                window.__cloudUpdateConnectionStatusOwner = this;
            },

            // Note: sseStatusColor, sseStatusIcon getters moved to final return object to avoid spread evaluation issue

            async checkSetupStatus() {
                this.setupState.loading = true;
                const maxRetries = 2;

                for (let attempt = 0; attempt < maxRetries; attempt++) {
                    try {
                        const response = await fetch('/api/auth/setup/status');
                        if (response.ok) {
                            const data = await response.json();
                            this.setupState.needsSetup = data.needs_setup;
                            this.setupState.hasAdmin = data.has_admin;

                            // If setup is complete (users exist), check if we're authenticated
                            if (!data.needs_setup && data.user_count > 0) {
                                await this._checkAuthentication();
                            }

                            this.setupState.loading = false;
                            return;
                        } else if (response.status === 404) {
                            // Endpoint doesn't exist - auth module not loaded, no setup needed
                            this.setupState.needsSetup = false;
                            this.setupState.needsLogin = false;
                            this.setupState.loading = false;
                            return;
                        }
                        // Other HTTP errors (5xx, etc.) - will retry
                    } catch (error) {
                        // Network error - will retry
                        if (attempt < maxRetries - 1) {
                            await new Promise(r => setTimeout(r, 1000)); // Wait 1s before retry
                            continue;
                        }
                    }
                }

                // All retries exhausted - proceed but log warning
                console.warn('Could not determine setup status after retries, proceeding without setup');
                this.setupState.needsSetup = false;
                this.setupState.loading = false;
            },

            async _checkAuthentication() {
                try {
                    const response = await fetch('/api/auth/check');
                    if (response.ok) {
                        const data = await response.json();
                        if (data.authenticated) {
                            this.setupState.needsLogin = false;
                            this.setupState.currentUser = {
                                id: data.user_id,
                                username: data.username,
                                is_admin: data.is_admin,
                            };
                            // Also update the global cloudAuth store
                            if (Alpine.store('cloudAuth')) {
                                Alpine.store('cloudAuth').currentUser = this.setupState.currentUser;
                            }
                        } else {
                            this.setupState.needsLogin = true;
                            this.setupState.currentUser = null;
                        }
                    } else {
                        // Auth endpoint not available or error
                        this.setupState.needsLogin = false;
                    }
                } catch (error) {
                    console.warn('Failed to check authentication:', error);
                    this.setupState.needsLogin = false;
                }
            },

            async submitLogin() {
                if (!this.setupState.loginForm.username || !this.setupState.loginForm.password) {
                    this.setupState.error = 'Username and password are required';
                    return;
                }

                this.setupState.submitting = true;
                this.setupState.error = null;

                try {
                    const response = await fetch('/api/auth/login', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            username: this.setupState.loginForm.username,
                            password: this.setupState.loginForm.password,
                            remember_me: this.setupState.loginForm.rememberMe,
                        }),
                    });

                    if (response.ok) {
                        const data = await response.json();
                        if (data.success) {
                            this.setupState.needsLogin = false;
                            this.setupState.currentUser = data.user;

                            // Update global cloudAuth store
                            if (Alpine.store('cloudAuth')) {
                                Alpine.store('cloudAuth').currentUser = data.user;
                                Alpine.store('cloudAuth').loaded = true;
                            }

                            if (window.showToast) {
                                window.showToast(`Welcome back, ${data.user.username || data.user.display_name}!`, 'success');
                            }

                            // Run full initialization now that we're logged in
                            this._runCoreInitialization();
                        }
                    } else {
                        const data = await response.json().catch(() => ({}));
                        this.setupState.error = window.UIHelpers?.extractErrorMessage(data, 'Invalid username or password') || data.detail || 'Invalid username or password';
                    }
                } catch (error) {
                    console.error('Login failed:', error);
                    this.setupState.error = 'Network error. Please try again.';
                } finally {
                    this.setupState.submitting = false;
                }
            },

            // Note: setupFormValid getter moved to final return object to avoid spread evaluation issue

            async submitFirstRunSetup() {
                if (!this.setupFormValid) return;

                this.setupState.submitting = true;
                this.setupState.error = null;

                try {
                    const response = await fetch('/api/auth/setup/first-admin', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            email: this.setupState.form.email,
                            username: this.setupState.form.username,
                            password: this.setupState.form.password,
                            display_name: this.setupState.form.displayName || null,
                        }),
                    });

                    if (response.ok) {
                        const data = await response.json();
                        if (data.success) {
                            Alpine.store('cloudAuth').completeFirstAdminSetup(data.user);
                            this.setupState.currentUser = data.user;
                            this.setupState.needsSetup = false;
                            if (window.showToast) {
                                window.showToast('Admin account created successfully!', 'success');
                            }
                            // Re-run full initialization
                            this._runCoreInitialization();
                        }
                    } else {
                        const data = await response.json();
                        this.setupState.error = data.detail || 'Failed to create admin account';
                    }
                } catch (error) {
                    this.setupState.error = 'Network error: ' + error.message;
                } finally {
                    this.setupState.submitting = false;
                }
            },

            destroy() {
                this.stopPolling();
                this.stopHealthCheckAutoRefresh();

                // Clean up SSE connection monitor
                if (this._sseEventHandler) {
                    document.removeEventListener('trainer-connection-status', this._sseEventHandler);
                    this._sseEventHandler = null;
                }
                if (window.__cloudUpdateConnectionStatusOwner === this) {
                    window.updateConnectionStatus = window.__cloudOriginalUpdateConnectionStatus;
                    window.__cloudUpdateConnectionStatusOwner = null;
                }
            },

            getActiveProvider() {
                return this.providers.find(p => p.id === this.activeProvider) || null;
            },

            isActiveProviderConfigured() {
                const provider = this.getActiveProvider();
                return provider?.configured || false;
            },

            startPolling() {
                this.stopPolling();
                this.pollingInterval = setInterval(() => {
                    this.loadMetrics();
                    if (!this.workerMarketplace && !this.settingsSection && !this.costLimit.saving && !this.costLimit.loading) {
                        this.loadCostLimitStatus();
                    }
                }, 30000);
            },

            stopPolling() {
                if (this.pollingInterval) {
                    clearInterval(this.pollingInterval);
                    this.pollingInterval = null;
                }
            },

            openReplicateDetail(section, trigger) {
                if (this.replicateDetail === section) {
                    this.closeReplicateDetail();
                    return;
                }
                this.replicateDetail = section;
                this.detailTrigger = trigger;
                this.$nextTick(() => {
                    this.$refs.replicateDetail.focus({preventScroll: true});
                    this.$refs.replicateDetail.scrollIntoView({block: 'nearest'});
                });
            },

            closeReplicateDetail() {
                this.replicateDetail = '';
                this.detailTrigger?.focus();
                this.detailTrigger = null;
            },

            // --- Advanced Configuration Methods ---
            async loadAdvancedConfig() {
                this.advancedConfig.loading = true;
                try {
                    const response = await fetch(`/api/cloud/providers/${this.activeProvider}/advanced`);
                    if (response.ok) {
                        const data = await response.json();
                        this.advancedConfig.ssl_verify = data.ssl_verify !== false;
                        this.advancedConfig.ssl_ca_bundle = data.ssl_ca_bundle || '';
                        this.advancedConfig.proxy_url = data.proxy_url || '';
                        this.advancedConfig.http_timeout = data.http_timeout || 30;
                        this.advancedConfig.webhook_ip_allowlist_enabled = data.webhook_ip_allowlist_enabled || false;
                        this.advancedConfig.webhook_allowed_ips = data.webhook_allowed_ips || [];
                    }
                } catch (error) {
                    console.error('Failed to load advanced config:', error);
                } finally {
                    this.advancedConfig.loading = false;
                }
            },

            async saveAdvancedSetting(key, value) {
                this.advancedConfig.saving = true;
                try {
                    const response = await fetch(`/api/cloud/providers/${this.activeProvider}/advanced`, {
                        method: 'PATCH',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ [key]: value }),
                    });
                    if (response.ok) {
                        if (window.showToast) {
                            window.showToast('Setting saved', 'success');
                        }
                    } else {
                        if (window.showToast) {
                            window.showToast('Failed to save setting', 'error');
                        }
                    }
                } catch (error) {
                    console.error('Failed to save advanced setting:', error);
                    if (window.showToast) {
                        window.showToast('Failed to save setting', 'error');
                    }
                } finally {
                    this.advancedConfig.saving = false;
                }
            },

            async toggleSslVerification() {
                if (this.advancedConfig.ssl_verify) {
                    // Turning off - require acknowledgment
                    if (!this.advancedConfig.sslWarningAcknowledged) {
                        if (!confirm('Disabling SSL verification is insecure and should only be used for development. Continue?')) {
                            return;
                        }
                        this.advancedConfig.sslWarningAcknowledged = true;
                    }
                }
                const newValue = !this.advancedConfig.ssl_verify;
                this.advancedConfig.ssl_verify = newValue;
                await this.saveAdvancedSetting('ssl_verify', newValue);
            },

            async toggleIpAllowlist() {
                const newValue = !this.advancedConfig.webhook_ip_allowlist_enabled;
                this.advancedConfig.webhook_ip_allowlist_enabled = newValue;
                await this.saveAdvancedSetting('webhook_ip_allowlist_enabled', newValue);
            },

            async addIpToAllowlist() {
                const ip = this.advancedConfig.newIpEntry.trim();
                if (!ip) return;

                // Basic validation
                const ipv4Regex = /^(\d{1,3}\.){3}\d{1,3}(\/\d{1,2})?$/;
                const ipv6Regex = /^([0-9a-fA-F:]+)(\/\d{1,3})?$/;
                if (!ipv4Regex.test(ip) && !ipv6Regex.test(ip)) {
                    this.advancedConfig.ipValidationError = 'Invalid IP or CIDR format';
                    return;
                }

                if (this.advancedConfig.webhook_allowed_ips.includes(ip)) {
                    this.advancedConfig.ipValidationError = 'IP already in list';
                    return;
                }

                this.advancedConfig.ipValidationError = null;
                this.advancedConfig.webhook_allowed_ips.push(ip);
                this.advancedConfig.newIpEntry = '';
                await this.saveAdvancedSetting('webhook_allowed_ips', this.advancedConfig.webhook_allowed_ips);
            },

            async removeIpFromAllowlist(ip) {
                this.advancedConfig.webhook_allowed_ips = this.advancedConfig.webhook_allowed_ips.filter(i => i !== ip);
                await this.saveAdvancedSetting('webhook_allowed_ips', this.advancedConfig.webhook_allowed_ips);
            },
        };

        // Merge all modules together
        return {
            ...state,
            ...coreMethods,
            ...(window.cloudProviderMethods || {}),
            ...(window.cloudSubmissionMethods || {}),
            ...(window.cloudMetricsMethods || {}),
            ...(window.cloudSystemMethods || {}),
            ...(window.cloudAdminModalMethods || {}),
            ...(window.cloudOnboardingMethods || {}),
            ...(window.cloudUtilityMethods || {}),
            ...(window.cloudJobNotificationMethods || {}),
            get selectedProviderTab() {
                return this.providers.find(provider => provider.id === (this.workerMarketplace || this.activeProvider));
            },

            get testingConnection() {
                return !!this.testingProviderConnections[this.selectedProviderTab?.id];
            },
            get connectionTestLabel() {
                const provider = this.selectedProviderTab;
                if (!provider) return '';
                return this.testingConnection ? `Testing ${provider.name} API connection…`
                    : `Test ${provider.name} API connection · ${this.sseStatusLabel}`;
            },
            get sseStatusLabel() {
                const status = this.sseConnection?.status || 'unknown';
                const message = this.sseConnection?.message?.trim() || status[0].toUpperCase() + status.slice(1);
                return 'Real-time updates: ' + message;
            },
            get sseStatusColor() {
                if (!this.sseConnection) return 'secondary';
                const statusColors = {
                    'connected': 'success',
                    'disconnected': 'danger',
                    'reconnecting': 'warning',
                    'connecting': 'info',
                };
                return statusColors[this.sseConnection.status] || 'secondary';
            },
            get sseStatusIcon() {
                if (!this.sseConnection) return 'fa-plug';
                const statusIcons = {
                    'connected': 'fa-plug',
                    'disconnected': 'fa-plug-circle-xmark',
                    'reconnecting': 'fa-plug-circle-exclamation',
                    'connecting': 'fa-plug-circle-bolt',
                };
                return statusIcons[this.sseConnection.status] || 'fa-plug';
            },
            get setupFormValid() {
                if (!this.setupState?.form) return false;
                const form = this.setupState.form;
                return (
                    form.email &&
                    form.email.includes('@') &&
                    form.username &&
                    form.username.length >= 3 &&
                    form.password &&
                    form.password.length >= 8 &&
                    form.password === form.confirmPassword
                );
            },
            get replicateProfile() {
                return this.getSelectedReplicateHardwareProfile();
            },
            get replicateCounts() {
                const base = this.getSelectedReplicateBaseHardware();
                return this.getReplicateHardwareProfiles()
                    .filter(profile => profile.id.split('-')[0] === base)
                    .map(profile => profile.num_gpus);
            },
            get replicateCount() {
                return this.replicateProfile?.num_gpus;
            },
            set replicateCount(count) {
                if (this.replicateCount === count) return;
                const base = this.getSelectedReplicateBaseHardware();
                this.saveHardwareProfile(count === 1 ? base : base + '-x' + count);
            },
            get replicateRunSummary() {
                const trainer = this.$store.trainer;
                const sources = trainer.datasets.filter(dataset =>
                    !dataset.disabled && ['image', 'video', 'audio', 'caption'].includes(dataset.dataset_type)
                );
                let issue;
                if (trainer.datasetLoadFailed) {
                    issue = 'Load failed';
                } else if (trainer.datasetJsonError || Object.keys(trainer.datasetValidationErrors).length ||
                           trainer.loadValidationErrors.some(error => error.level === 'error')) {
                    issue = 'Review errors';
                } else if (trainer.hasUnsavedChanges) {
                    issue = 'Unsaved changes';
                } else if (trainer.loadValidationErrors.some(error => error.level === 'warning')) {
                    issue = 'Review warnings';
                } else if (!sources.length) {
                    issue = 'Add training data';
                }
                const local = sources.every(dataset => dataset.type === 'local') ? ' local' : '';
                const count = sources.length + local + (sources.length === 1 ? ' dataset' : ' datasets');
                const output = this.publishingStatus;
                return {
                    configuration: trainer.activeEnvironment || 'Choose configuration',
                    datasets: trainer.datasetsLoading ? 'Loading…' : issue || count,
                    needsData: !trainer.datasetsLoading && Boolean(issue),
                    delivery: output.loading ? 'Checking…' : output.output_destination || 'Status unavailable',
                    needsDelivery: !output.loading && !(output.push_to_hub ? output.hub_model_id :
                        output.s3_configured || output.local_upload_available),
                };
            },
            get onboardingComplete() {
                if (!this.onboarding) return false;
                return this.onboarding.data_understood &&
                       this.onboarding.results_understood &&
                       this.onboarding.cost_understood;
            },
            // From utilities.js - wizard getters
            get wizardRequiresUpload() {
                return this.preSubmitModal?.dataUploadPreview?.requires_upload || false;
            },
            get wizardTotalSteps() {
                return this.wizardRequiresUpload ? 3 : 2;
            },
            get wizardDataConsentBlocked() {
                return this.wizardRequiresUpload &&
                       this.preSubmitModal?.dataConsent === 'ask' &&
                       !this.preSubmitModal?.dataConsentConfirmed;
            },
            get wizardUploadDenied() {
                return this.wizardRequiresUpload && this.preSubmitModal?.dataConsent === 'deny';
            },
            get wizardCanSubmit() {
                if (this.preSubmitModal?.loading || this.submitting) return false;
                if (this.wizardDataConsentBlocked) return false;
                if (this.wizardUploadDenied) return false;
                const wc = this.preSubmitModal?.webhookCheck;
                if (wc && this.savedWebhookUrl && wc.tested && !wc.success && !wc.skipped) return false;
                // Block if any quota with action="block" would be exceeded
                const qi = this.preSubmitModal?.quotaImpact;
                if (qi?.impacts?.some(i => i.would_exceed && i.action === 'block')) return false;
                return true;
            },
            get wizardCostDisplay() {
                const estimate = this.preSubmitModal?.costEstimate;
                if (!estimate?.has_estimate) return 'N/A';
                return '~$' + estimate.estimated_cost_usd.toFixed(2);
            },
            get wizardHardwareCostDisplay() {
                const selected = this.preSubmitModal?.hardwareProfile;
                const profile = this.getReplicateHardwareProfiles?.().find((p) => p.id === selected);
                const label = profile?.label || selected;
                const costPerHour = this.preSubmitModal?.costEstimate?.hardware_cost_per_hour;
                const cost = costPerHour ? ('$' + costPerHour.toFixed(2) + '/hr') : null;
                if (label && cost) return `${label} (${cost})`;
                return label || cost || 'N/A';
            },
            get currentUser() {
                return this.$store.cloudAuth.currentUser;
            },
            get hasAdminAccess() {
                return this.$store.cloudAuth.shouldShowAdminTab;
            },
            // From job-notifications.js - notification settings
            get notificationsEnabled() {
                const stored = localStorage.getItem('cloud_notifications_enabled');
                return stored !== 'false';
            },
            set notificationsEnabled(value) {
                localStorage.setItem('cloud_notifications_enabled', value ? 'true' : 'false');
            },
            get notificationSoundEnabled() {
                const stored = localStorage.getItem('cloud_notification_sound_enabled');
                return stored === 'true';
            },
            set notificationSoundEnabled(value) {
                localStorage.setItem('cloud_notification_sound_enabled', value ? 'true' : 'false');
            },
            // Localhost detection for webhook configuration
            get isLocalhost() {
                return ['localhost', '127.0.0.1', '[::1]'].some(
                    h => window.location.hostname === h || window.location.hostname.endsWith('.localhost')
                );
            },
        };
        } catch (err) {
            console.error('cloudDashboardComponent construction failed:', err);
            // Return minimal fallback to prevent Alpine errors
            return {
                setupState: { loading: false, needsSetup: false, error: 'Component failed to load: ' + err.message, form: {} },
                sseConnection: { status: 'unknown', message: '', lastUpdated: null },
                providers: [],
                init() { console.error('Cloud dashboard failed to initialize'); },
            };
        }
    };
}
