/**
 * Training Configuration Wizard Component
 * Guides users through training configuration step-by-step
 */

const FLUX_FLAVOURS = [
    { value: 'krea', label: 'Krea', description: 'Default FLUX.1-Krea dev model (open weights)' },
    { value: 'dev', label: 'Dev', description: 'Original FLUX.1-Dev (commercial use requires license)' },
    { value: 'schnell', label: 'Schnell', description: 'Fast inference variant' },
    { value: 'kontext', label: 'Kontext', description: 'Context-aware training' },
    { value: 'fluxbooru', label: 'FluxBooru', description: 'De-distilled variant for CFG' },
    { value: 'libreflux', label: 'LibreFlux', description: 'De-distilled Schnell variant' }
];

const SD3_FLAVOURS = [
    { value: 'medium', label: 'Medium', description: 'SD3 Medium model' },
    { value: '3.5-large', label: '3.5 Large', description: 'SD3.5 Large model' },
    { value: '3.5-medium', label: '3.5 Medium', description: 'SD3.5 Medium model' }
];

const OptimizerPresets = (() => {
    if (typeof window !== 'undefined' && window.SimpleTunerOptimizerPresets) {
        return window.SimpleTunerOptimizerPresets;
    }
    if (typeof require !== 'undefined') {
        return require('./optimizer-presets.js');
    }
    throw new Error('SimpleTunerOptimizerPresets must be loaded before training-wizard.js');
})();

function trainingWizardComponent() {
    const handoff = window.SimpleTunerWizardHandoff || require('./wizard-handoff.js');
    return {
        // State
        wizardOpen: false,
        currentStepIndex: 0,
        handoffAnswers: {},
        handoffSteps: {},
        handoffPaused: false,
        handoffEnvironment: null,
        modelsLoading: true,
        modelsError: null,
        modelFlavours: [],
        loggingProviders: [],
        optimizerChoices: [],
        advancedMode: 'preset',
        selectedPreset: null,
        trackerFieldDefaults: {
            project: {
                placeholder: 'simpletuner',
                defaultValue: 'simpletuner'
            },
            run: {
                placeholder: 'simpletuner-testing',
                defaultValue: 'simpletuner-testing'
            }
        },
        trackerDefaultsLoaded: false,
        loraRankOptions: [1, 2, 4, 8, 16, 32, 64, 128, 256],
        quantizationFields: {
            base: null,
            textEncoders: [],
            quantizeVia: null
        },
        quantizationLoading: false,
        modelDetailsCache: {},
        pendingDatasetPlan: null,  // Holds dataset plan from dataset wizard when using deferred commit
        deepspeedBaseConfig: null,

        // Memory optimization state
        memoryPresetsLoading: false,
        memoryPresets: [],              // Model-specific presets from API
        maxSwappableBlocks: null,       // Model's max block swap count
        unsupportedBackends: [],        // Backends this model doesn't support
        systemRamGb: null,
        selectedMemoryTab: 'basic',
        selectedPresets: {},            // Map of backend -> selected level
        customBlockSwapCount: 0,        // For Musubi slider
        memoryQuantLevel: 'int8-torchao', // Quantization level for memory step: 'disabled', 'int8-torchao', 'int8-sdnq', 'nf4-bnb', 'int4-quanto'

        answers: {
            model_family: null,
            model_flavour: null,
            model_type: 'lora',  // Default to LoRA
            full_training_strategy: 'deepspeed',
            training_length_mode: 'epochs',
            num_train_epochs: 1,
            max_train_steps: 0,
            push_to_hub: false,  // Default to keeping files local
            push_checkpoints_to_hub: null,
            push_to_hub_background: false,
            checkpoint_step_interval: 100,  // Default to 100 steps
            checkpoint_epoch_interval: null,
            checkpoints_total_limit: 5,  // Default to keeping 5 checkpoints
            enable_validations: true,
            validation_steps: 100,
            validation_prompt: '',
            validation_lyrics: '',
            validation_preview: false,
            validation_preview_steps: 1,
            report_to: 'none',
            learning_rate: null,
            optimizer: null,
            validation_resolution: '1024x1024',
            validation_num_inference_steps: 20,
            train_batch_size: 2,
            gradient_accumulation_steps: 1,
            tracker_project_name: '',
            tracker_run_name: '',
            custom_tracker: null,
            lora_rank: 16,
            base_model_precision: 'int8-quanto',
            text_encoder_1_precision: 'no_change',
            text_encoder_2_precision: 'no_change',
            text_encoder_3_precision: 'no_change',
            text_encoder_4_precision: 'no_change',
            quantize_via: 'accelerator',
            hub_model_id: '',
            model_card_note: '',
            model_card_safe_for_work: false,
            model_card_private: false,
            offload_param_path: null,
            deepspeed_preset: 'disabled',
            deepspeed_offload_param: 'none',
            deepspeed_offload_optimizer: 'none',
            deepspeed_offload_path: '',
            deepspeed_zero3_init: false,
            deepspeed_config: null,
            ramtorch: false,
            ramtorch_target_modules: '',
            ramtorch_text_encoder: false,
            ramtorch_vae: false,
            ramtorch_controlnet: false,
            fsdp_enable: false,
            fsdp_version: 2,
            fsdp_reshard_after_forward: true,
            fsdp_state_dict_type: 'SHARDED_STATE_DICT',
            fsdp_cpu_ram_efficient_loading: false,
            fsdp_auto_wrap_policy: 'TRANSFORMER_BASED_WRAP',
            fsdp_transformer_layer_cls_to_wrap: '',
            fsdp_limit_all_gathers: true,
            fsdp_cpu_offload: false,
            fsdp_activation_checkpointing: false,
            context_parallel_size: 1,
            createNewDataset: false  // Track whether user chose to create new dataset
        },
        uiOnlyAnswerKeys: [
            'createNewDataset',
            'full_training_strategy',
            'deepspeed_preset',
            'deepspeed_offload_param',
            'deepspeed_offload_optimizer',
            'deepspeed_offload_path',
            'deepspeed_zero3_init',
            'training_length_mode'
        ],
        deepspeedBuilderField: null,
        _deepspeedBuilderHandler: null,
        _handlingDeepSpeedBuilderUpdate: false,

        // Configuration
        modelFamilyOptions: [],
        groupedModelFamilyOptionsList: [],

        // Step definitions
        steps: [
            {
                id: 'model-family',
                label: 'Model',
                title: 'Training Configuration Wizard - Step 1: Model Family',
                required: true,
                validate: function() { return this.answers.model_family !== null; }
            },
            {
                id: 'model-flavour',
                label: 'Variant',
                title: 'Training Configuration Wizard - Step 2: Model Variant',
                required: false,
                condition: function() { return this.needsModelFlavour(); },
                validate: function() { return !this.needsModelFlavour() || this.answers.model_flavour !== null; }
            },
            {
                id: 'training-type',
                label: 'Type',
                title: 'Training Configuration Wizard - Step 3: Training Type',
                required: true,
                validate: function() { return this.answers.model_type !== null; }
            },
            {
                id: 'memory-optimization',
                label: 'Memory',
                title: 'Training Configuration Wizard - Step 4: Memory Optimization',
                required: false,
                validate: function() { return true; }  // Always valid, presets are optional
            },
            {
                id: 'training-duration',
                label: 'Duration',
                title: 'Training Configuration Wizard - Step 5: Training Duration',
                required: true,
                validate: function() {
                    const mode = this.answers.training_length_mode;
                    if (mode === 'epochs') {
                        const epochs = Number(this.answers.num_train_epochs);
                        return Number.isFinite(epochs) && epochs > 0;
                    }
                    if (mode === 'steps') {
                        const steps = Number(this.answers.max_train_steps);
                        return Number.isFinite(steps) && steps > 0;
                    }
                    return false;
                }
            },
            {
                id: 'publishing',
                label: 'Publishing',
                title: 'Training Configuration Wizard - Step 6: Publishing',
                required: false,
                validate: function() {
                    if (this.answers.push_to_hub) {
                        return typeof this.answers.hub_model_id === 'string' && this.answers.hub_model_id.trim().length > 0;
                    }
                    return true;
                }
            },
            {
                id: 'checkpoints',
                label: 'Checkpoints',
                title: 'Training Configuration Wizard - Step 7: Checkpoints',
                required: true,
                validate: function() {
                    const stepRaw = this.answers.checkpoint_step_interval;
                    const epochRaw = this.answers.checkpoint_epoch_interval;

                    const stepValue = typeof stepRaw === 'number' ? stepRaw : parseInt(stepRaw);
                    const epochValue = typeof epochRaw === 'number' ? epochRaw : parseInt(epochRaw);

                    const stepValid = Number.isFinite(stepValue) && stepValue > 0;
                    const epochProvided = epochRaw !== null && epochRaw !== '' && typeof epochRaw !== 'undefined';
                    const epochValid = !epochProvided || (Number.isFinite(epochValue) && epochValue > 0);

                    return epochValid && (stepValid || (epochProvided && epochValid));
                }
            },
            {
                id: 'validations-enable',
                label: 'Validations',
                title: 'Training Configuration Wizard - Step 8: Validations',
                required: true,
                validate: function() {
                    if (this.answers.enable_validations === null) {
                        return false;
                    }
                    if (this.answers.enable_validations) {
                        const stepsValid = typeof this.answers.validation_steps === 'number' && this.answers.validation_steps > 0;
                        const promptValid = this.answers.validation_prompt && this.answers.validation_prompt.trim().length > 0;
                        const resolutionValid = typeof this.answers.validation_resolution === 'string' && this.answers.validation_resolution.trim().length > 0;
                        const inferenceValid =
                            typeof this.answers.validation_num_inference_steps === 'number' &&
                            this.answers.validation_num_inference_steps > 0;
                        return stepsValid && promptValid && resolutionValid && inferenceValid;
                    }
                    return true;
                }
            },
            {
                id: 'logging',
                label: 'Logging',
                title: 'Training Configuration Wizard - Step 9: Logging',
                required: false,
                validate: function() {
                    if (this.answers.report_to === 'custom-tracker') {
                        const name = (this.answers.custom_tracker || '').trim();
                        return /^[A-Za-z_][A-Za-z0-9_]*$/.test(name);
                    }
                    return true;
                }
            },
            {
                id: 'dataset',
                label: 'Dataset',
                title: 'Training Configuration Wizard - Step 10: Dataset',
                required: true,
                validate: function() { return this.hasExistingDataset || this.datasetConfigured; }
            },
            {
                id: 'advanced',
                label: 'Advanced',
                title: 'Training Configuration Wizard - Step 11: Advanced Settings',
                required: false,
                validate: function() {
                    if (this.advancedMode === 'manual') {
                        const lrValid = typeof this.answers.learning_rate === 'number' && this.answers.learning_rate > 0;
                        const optimizerValid = Boolean(this.answers.optimizer);
                        const batchValid = typeof this.answers.train_batch_size === 'number' && this.answers.train_batch_size > 0;
                        const gradValid = typeof this.answers.gradient_accumulation_steps === 'number' && this.answers.gradient_accumulation_steps > 0;
                        return lrValid && optimizerValid && batchValid && gradValid;
                    }
                    return true;
                }
            },
            {
                id: 'review',
                label: 'Review',
                title: 'Training Configuration Wizard - Review Configuration',
                required: true,
                validate: function() { return true; }
            }
        ],

        datasetConfigured: false,
        hasExistingDataset: false,

        // Computed properties
        get currentStep() {
            const visibleSteps = this.visibleSteps;
            const step = visibleSteps[this.currentStepIndex] || visibleSteps[0] || this.steps[0];
            return step;
        },

        get currentStepTitle() {
            const visibleSteps = this.visibleSteps;
            const step = this.currentStep;
            if (!step) {
                return 'Training Configuration Wizard';
            }
            if (step.id === 'review') {
                return step.title || 'Training Configuration Wizard - Review Configuration';
            }
            const visibleIndex = visibleSteps.findIndex(visibleStep => visibleStep.id === step.id);
            const stepNumber = visibleIndex >= 0 ? visibleIndex + 1 : this.currentStepIndex + 1;
            const rawTitle = step.title || step.label || '';
            const titleLabel = rawTitle.includes(':')
                ? rawTitle.slice(rawTitle.indexOf(':') + 1).trim()
                : (step.label || rawTitle);
            return `Training Configuration Wizard - Step ${stepNumber}: ${titleLabel}`;
        },

        get canProceed() {
            const result = this.currentStep && this.currentStep.validate.call(this);
            return result;
        },

        get visibleSteps() {
            const filtered = this.steps.filter(step => {
                try {
                    const shouldShow = !step.condition || step.condition.call(this);
                    return shouldShow;
                } catch (error) {
                    console.error('[TRAINING WIZARD] Error checking step condition for', step.id, error);
                    return true; // Show step if there's an error
                }
            });
            return filtered;
        },

        get validationAlignmentDetails() {
            const checkpointRaw = this.answers.checkpoint_step_interval;
            const validationRaw = this.answers.validation_steps;
            const checkpointingSteps = typeof checkpointRaw === 'number' ? checkpointRaw : parseInt(checkpointRaw);
            const validationSteps = typeof validationRaw === 'number' ? validationRaw : parseInt(validationRaw);

            const checkpointsValid = Number.isFinite(checkpointingSteps) && checkpointingSteps > 0;
            const validationsValid = Number.isFinite(validationSteps) && validationSteps > 0;

            if (!checkpointsValid || !validationsValid) {
                return {
                    hasData: false,
                    checkpointingSteps: checkpointsValid ? checkpointingSteps : null,
                    validationSteps: validationsValid ? validationSteps : null,
                    aligns: false,
                    example: null
                };
            }

            const aligns =
                checkpointingSteps === validationSteps ||
                checkpointingSteps % validationSteps === 0 ||
                validationSteps % checkpointingSteps === 0;

            let example = validationSteps;
            if (!aligns) {
                if (checkpointingSteps > validationSteps) {
                    example = checkpointingSteps;
                } else if (validationSteps > checkpointingSteps) {
                    example = checkpointingSteps;
                } else {
                    example = checkpointingSteps;
                }
            }

            return {
                hasData: true,
                checkpointingSteps,
                validationSteps,
                aligns,
                example
            };
        },

        get loggingEnabled() {
            return this.answers.report_to && this.answers.report_to !== 'none';
        },

        get trackerProjectDisplay() {
            const value = (this.answers.tracker_project_name || '').trim();
            if (value.length > 0) {
                return value;
            }
            return this.trackerFieldDefaults.project.defaultValue || 'simpletuner';
        },

        get trackerRunDisplay() {
            const value = (this.answers.tracker_run_name || '').trim();
            if (value.length > 0) {
                return value;
            }
            return 'Auto-generated';
        },

        get loggingSummary() {
            if (!this.loggingEnabled) {
                return 'Disabled';
            }
            let provider = this.answers.report_to || 'none';
            if (this.answers.report_to === 'custom-tracker') {
                const name = (this.answers.custom_tracker || '').trim();
                provider = name ? `custom-tracker (${name})` : 'custom-tracker';
            }
            return `${provider} (Project: ${this.trackerProjectDisplay}, Run: ${this.trackerRunDisplay})`;
        },

        get currentModelSupportsLyrics() {
            if (!this.answers.model_family) {
                return false;
            }
            const details = this.modelDetailsCache[this.answers.model_family];
            return Boolean(details?.capabilities?.supports_lyrics);
        },

        get currentModelIsAudio() {
            if (!this.answers.model_family) {
                return false;
            }
            const details = this.modelDetailsCache[this.answers.model_family];
            return Boolean(details?.capabilities?.is_audio_model);
        },

        // Initialization
        async init() {
            console.log('[TRAINING WIZARD] Initializing...');

            // Wait for auth before making any API calls
            const canProceed = await window.waitForAuthReady();
            if (!canProceed) {
                // User needs to login - skip API-dependent initialization
                return;
            }

            try {
                // Load current configuration to pre-populate answers
                await this.loadCurrentConfig();

                // Check if dataset exists
                await this.checkDataset();

                if (this.answers.model_type === 'lora') {
                    await this.loadQuantizationOptions();
                }

                console.log('[TRAINING WIZARD] Ready');
            } catch (error) {
                console.error('[TRAINING WIZARD] Init error:', error);
            }
        },

        async loadCurrentConfig() {
            try {
                // Get current config from trainer store
                const trainerStore = Alpine.store('trainer');
                if (trainerStore && trainerStore.configValues) {
                    const config = trainerStore.configValues;

                    // Pre-populate answers from config
                    if (config.model_family) this.answers.model_family = config.model_family;
                    if (config.model_flavour) this.answers.model_flavour = config.model_flavour;
                    if (config.model_type) this.answers.model_type = config.model_type;
                    const rawEpochs = config.num_train_epochs ?? config['--num_train_epochs'];
                    const parsedEpochs = rawEpochs !== undefined && rawEpochs !== null && rawEpochs !== ''
                        ? Number(rawEpochs)
                        : null;
                    if (parsedEpochs !== null && Number.isFinite(parsedEpochs) && parsedEpochs > 0) {
                        this.answers.training_length_mode = 'epochs';
                        this.answers.num_train_epochs = parsedEpochs;
                        this.answers.max_train_steps = 0;
                    }
                    const rawSteps = config.max_train_steps ?? config['--max_train_steps'];
                    const parsedSteps = rawSteps !== undefined && rawSteps !== null && rawSteps !== ''
                        ? Number(rawSteps)
                        : null;
                    if (parsedSteps !== null && Number.isFinite(parsedSteps) && parsedSteps > 0) {
                        this.answers.training_length_mode = 'steps';
                        this.answers.max_train_steps = Math.floor(parsedSteps);
                        this.answers.num_train_epochs = 0;
                    }
                    if (config.push_to_hub !== undefined) {
                        this.answers.push_to_hub = config.push_to_hub === true || config.push_to_hub === 'true';
                    }
                    if (config.push_checkpoints_to_hub !== undefined) {
                        this.answers.push_checkpoints_to_hub = config.push_checkpoints_to_hub === true || config.push_checkpoints_to_hub === 'true';
                    }
                    if (config.push_to_hub_background !== undefined) {
                        this.answers.push_to_hub_background = config.push_to_hub_background === true || config.push_to_hub_background === 'true';
                    }
                    const rawCheckpointSteps = config.checkpoint_step_interval
                        ?? config['--checkpoint_step_interval']
                        ?? config.checkpointing_steps
                        ?? config['--checkpointing_steps'];
                    if (rawCheckpointSteps !== undefined && rawCheckpointSteps !== null && rawCheckpointSteps !== '') {
                        const parsedCheckpointSteps = parseInt(rawCheckpointSteps);
                        if (!Number.isNaN(parsedCheckpointSteps)) {
                            this.answers.checkpoint_step_interval = parsedCheckpointSteps;
                        }
                    }
                    const rawCheckpointEpochs = config.checkpoint_epoch_interval ?? config['--checkpoint_epoch_interval'];
                    if (rawCheckpointEpochs !== undefined && rawCheckpointEpochs !== null && rawCheckpointEpochs !== '') {
                        const parsedCheckpointEpochs = parseInt(rawCheckpointEpochs);
                        if (!Number.isNaN(parsedCheckpointEpochs)) {
                            this.answers.checkpoint_epoch_interval = parsedCheckpointEpochs;
                        }
                    }
                    if (config.validation_steps) this.answers.validation_steps = parseInt(config.validation_steps);
                    if (config.validation_prompt) this.answers.validation_prompt = config.validation_prompt;
                    if (config.validation_lyrics) this.answers.validation_lyrics = config.validation_lyrics;
                    if (config.validation_resolution !== undefined && config.validation_resolution !== null) {
                        this.answers.validation_resolution = String(config.validation_resolution);
                    }
                    if (config.validation_num_inference_steps !== undefined && config.validation_num_inference_steps !== null) {
                        const parsedSteps = parseInt(config.validation_num_inference_steps);
                        if (!Number.isNaN(parsedSteps)) {
                            this.answers.validation_num_inference_steps = parsedSteps;
                        }
                    }
                    if (config.report_to) this.answers.report_to = config.report_to;
                    if (config.disable_validations !== undefined) {
                        this.answers.enable_validations = !(config.disable_validations === true || config.disable_validations === 'true');
                    }
                    if (config.learning_rate !== undefined && config.learning_rate !== null) {
                        const parsedLr = parseFloat(config.learning_rate);
                        if (!Number.isNaN(parsedLr)) {
                            this.answers.learning_rate = parsedLr;
                        }
                    }
                    if (config.optimizer) {
                        this.answers.optimizer = config.optimizer;
                    }
                    if (config.train_batch_size) {
                        const parsedBatch = parseInt(config.train_batch_size);
                        if (!Number.isNaN(parsedBatch)) {
                            this.answers.train_batch_size = parsedBatch;
                        }
                    }
                    const gradValue = config.gradient_accumulation_steps ?? config['--gradient_accumulation_steps'];
                    if (gradValue !== undefined && gradValue !== null) {
                        const parsedGrad = parseInt(gradValue);
                        if (!Number.isNaN(parsedGrad) && parsedGrad > 0) {
                            this.answers.gradient_accumulation_steps = parsedGrad;
                        }
                    }
                    const projectName = config.tracker_project_name || config['--tracker_project_name'];
                    if (projectName) {
                        this.answers.tracker_project_name = projectName;
                    }
                    const runName = config.tracker_run_name || config['--tracker_run_name'];
                    if (runName) {
                        this.answers.tracker_run_name = runName;
                    }
                    const customTracker = config.custom_tracker || config['--custom_tracker'];
                    if (customTracker && typeof customTracker === 'string' && customTracker.trim().length > 0) {
                        this.answers.custom_tracker = customTracker.trim();
                    }
                    const loraRankValue = config.lora_rank || config['--lora_rank'];
                    if (loraRankValue) {
                        const parsedRank = parseInt(loraRankValue);
                        if (!Number.isNaN(parsedRank)) {
                            this.answers.lora_rank = parsedRank;
                        }
                    }
                    if (config.base_model_precision) {
                        this.answers.base_model_precision = config.base_model_precision;
                    }
                    for (let i = 1; i <= 4; i++) {
                        const key = `text_encoder_${i}_precision`;
                        const value = config[key] || config[`--${key}`];
                        if (value) {
                            this.answers[key] = value;
                        }
                    }
                    if (config.quantize_via) {
                        this.answers.quantize_via = config.quantize_via;
                    }
                    const hubModelId = config.hub_model_id || config['--hub_model_id'];
                    if (hubModelId) {
                        this.answers.hub_model_id = hubModelId;
                    }
                    const modelCardNote = config.model_card_note || config['--model_card_note'];
                    if (modelCardNote) {
                        this.answers.model_card_note = modelCardNote;
                    }
                    const safeForWork = config.model_card_safe_for_work ?? config['--model_card_safe_for_work'];
                    if (safeForWork !== undefined) {
                        this.answers.model_card_safe_for_work = safeForWork === true || safeForWork === 'true' || safeForWork === '1';
                    }
                    const modelCardPrivate = config.model_card_private ?? config['--model_card_private'];
                    if (modelCardPrivate !== undefined) {
                        this.answers.model_card_private = modelCardPrivate === true || modelCardPrivate === 'true' || modelCardPrivate === '1';
                    }

                    this.applyAccelerationFromConfig(config);

                    console.log('[TRAINING WIZARD] Loaded current config:', this.answers);
                }
            } catch (error) {
                console.error('[TRAINING WIZARD] Failed to load config:', error);
            }
        },

        async checkDataset() {
            try {
                const response = await ApiClient.fetch('/api/datasets/plan');
                if (response.ok) {
                    const data = await response.json();
                    this.hasExistingDataset = (data.datasets && data.datasets.length > 0);
                }
            } catch (error) {
                console.error('[TRAINING WIZARD] Failed to check dataset:', error);
            }
        },

        // Navigation methods
        async openWizard() {
            console.log('[TRAINING WIZARD] Opening wizard');
            this.wizardOpen = true;
            if (this.handoffPaused && this.handoffEnvironment === Alpine.store('trainer')?.activeEnvironment) {
                this.handoffPaused = false;
                return;
            }
            this.handoffPaused = false;
            this.handoffAnswers = {};
            this.handoffSteps = {};
            this.currentStepIndex = 0;

            // Load model families if not already loaded
            if (this.modelFamilyOptions.length === 0) {
                await this.loadModelFamilies();
            }

            // Load logging providers if not already loaded
            if (this.loggingProviders.length === 0) {
                await this.loadLoggingProviders();
            }

            if (this.optimizerChoices.length === 0) {
                await this.loadOptimizerChoices();
            }

            if (!this.trackerDefaultsLoaded) {
                await this.loadTrackerDefaults();
            }

            this.selectedPreset = null;

            if (
                typeof this.answers.learning_rate === 'number' &&
                this.answers.learning_rate > 0 &&
                this.answers.optimizer &&
                typeof this.answers.train_batch_size === 'number' &&
                this.answers.train_batch_size > 0
            ) {
                this.advancedMode = 'manual';
            } else {
                this.advancedMode = 'preset';
            }

            // Re-check dataset on open
            this.checkDataset();

            this.updateDeepSpeedConfig();
        },

        async loadModelFamilies() {
            console.log('[TRAINING WIZARD] Loading model families from API');
            this.modelsLoading = true;
            this.modelsError = null;

            try {
                const response = await ApiClient.fetch('/api/models/wizard');
                if (!response.ok) {
                    throw new Error(`Failed to load models: ${response.statusText}`);
                }

                const data = await response.json();
                console.log('[TRAINING WIZARD] Loaded models:', data);

                // Transform API response to match the expected format
                this.modelFamilyOptions = data.models.map(model => ({
                    value: model.family,
                    label: model.name,
                    description: model.description,
                    category: (model.category || 'image').toLowerCase()
                }));
                this.groupedModelFamilyOptionsList = this.buildGroupedModelFamilies();

                console.log('[TRAINING WIZARD] Transformed model options:', this.modelFamilyOptions);
            } catch (error) {
                console.error('[TRAINING WIZARD] Error loading models:', error);
                this.modelsError = error.message;
                // Fallback to empty array - user will see error message
                this.modelFamilyOptions = [];
                this.groupedModelFamilyOptionsList = [];
            } finally {
                this.modelsLoading = false;
            }
        },

        buildGroupedModelFamilies() {
            const preferredOrder = ['image', 'video', 'audio', 'other'];
            const labels = {
                image: 'Image models',
                video: 'Video models',
                audio: 'Audio models',
                other: 'Other models'
            };

            const buckets = {};
            this.modelFamilyOptions.forEach((option) => {
                const category = (option.category || 'other').toLowerCase();
                buckets[category] = buckets[category] || [];
                buckets[category].push(option);
            });

            const ordered = preferredOrder
                .filter((category) => Array.isArray(buckets[category]) && buckets[category].length > 0)
                .map((category) => ({
                    category,
                    label: labels[category] || category,
                    options: buckets[category].slice().sort((a, b) => a.label.localeCompare(b.label))
                }));

            const remainingCategories = Object.keys(buckets)
                .filter((category) => !preferredOrder.includes(category))
                .sort();

            remainingCategories.forEach((category) => {
                ordered.push({
                    category,
                    label: labels[category] || category,
                    options: buckets[category].slice().sort((a, b) => a.label.localeCompare(b.label))
                });
            });

            return ordered;
        },

        // Memory optimization preset methods
        async loadMemoryPresets() {
            if (!this.answers.model_family) {
                console.log('[TRAINING WIZARD] No model family selected, skipping memory presets load');
                return;
            }

            console.log('[TRAINING WIZARD] Loading memory presets for', this.answers.model_family);
            this.memoryPresetsLoading = true;

            try {
                const [presetsRes, memoryRes] = await Promise.all([
                    ApiClient.fetch(`/api/models/${this.answers.model_family}/acceleration-presets`),
                    ApiClient.fetch('/api/hardware/memory')
                ]);

                if (presetsRes.ok) {
                    const data = await presetsRes.json();
                    this.memoryPresets = data.presets || [];
                    this.maxSwappableBlocks = data.max_swappable_blocks;
                    this.unsupportedBackends = data.unsupported_backends || [];
                    console.log('[TRAINING WIZARD] Loaded memory presets:', this.memoryPresets.length);
                }

                if (memoryRes.ok) {
                    const memData = await memoryRes.json();
                    this.systemRamGb = memData.total_gb;
                    console.log('[TRAINING WIZARD] System RAM:', this.systemRamGb, 'GB');
                }
            } catch (error) {
                console.error('[TRAINING WIZARD] Error loading memory presets:', error);
            } finally {
                this.memoryPresetsLoading = false;
            }
        },

        get lowSystemRam() {
            return this.systemRamGb !== null && this.systemRamGb < 64;
        },

        get hasRamIntensiveSelection() {
            for (const [backend, level] of Object.entries(this.selectedPresets)) {
                const preset = this.memoryPresets.find(p => p.backend === backend && p.level === level);
                if (preset && preset.requires_min_system_ram_gb >= 64) {
                    return true;
                }
            }
            return this.customBlockSwapCount > 0;
        },

        get showMemoryQuantSelector() {
            // Only show quantization selector if the user didn't set custom quant in the training-type step
            return this.answers.base_model_precision === 'no_change';
        },

        getPresetsForTab(tab) {
            return this.memoryPresets.filter(p => {
                if (p.tab !== tab) return false;
                // DeepSpeed doesn't work with LoRA
                if (this.answers.model_type === 'lora' && p.backend.startsWith('DEEPSPEED')) {
                    return false;
                }
                return true;
            });
        },

        getPresetsGroupedByBackend(tab) {
            const presets = this.getPresetsForTab(tab);
            const groups = {};
            const order = [];

            for (const preset of presets) {
                if (!groups[preset.backend]) {
                    groups[preset.backend] = [];
                    order.push(preset.backend);
                }
                groups[preset.backend].push(preset);
            }

            return order.map(backend => ({
                backend,
                label: this.getBackendLabel(backend),
                presets: groups[backend]
            }));
        },

        getBackendLabel(backend) {
            const labels = {
                'RAMTORCH': 'RamTorch',
                'MUSUBI_BLOCK_SWAP': 'Block Swap',
                'DEEPSPEED_ZERO_1': 'DeepSpeed ZeRO 1',
                'DEEPSPEED_ZERO_2': 'DeepSpeed ZeRO 2',
                'FSDP2': 'FSDP2'
            };
            return labels[backend] || backend;
        },

        isPresetSelected(preset) {
            return this.selectedPresets[preset.backend] === preset.level;
        },

        togglePreset(preset) {
            // Mutually exclusive backends - can only have one of these active
            const exclusiveBackends = ['RAMTORCH', 'MUSUBI_BLOCK_SWAP'];

            if (this.isPresetSelected(preset)) {
                // Deselect
                delete this.selectedPresets[preset.backend];
            } else {
                // If selecting an exclusive backend, deselect the others
                if (exclusiveBackends.includes(preset.backend)) {
                    for (const backend of exclusiveBackends) {
                        if (backend !== preset.backend) {
                            delete this.selectedPresets[backend];
                        }
                    }
                    // RamTorch and block swapping use competing residency managers.
                    if (preset.backend === 'RAMTORCH') {
                        this.customBlockSwapCount = 0;
                    }
                }
                // Select this preset
                this.selectedPresets[preset.backend] = preset.level;
            }
            // Force reactivity
            this.selectedPresets = { ...this.selectedPresets };
        },

        getSelectedMemoryConfig() {
            const mergedConfig = {};

            // Merge all selected presets' configs
            for (const [backend, level] of Object.entries(this.selectedPresets)) {
                const preset = this.memoryPresets.find(p => p.backend === backend && p.level === level);
                if (preset?.config) {
                    Object.assign(mergedConfig, preset.config);
                }
            }

            // Apply custom block swap if set
            if (this.customBlockSwapCount > 0) {
                mergedConfig.musubi_blocks_to_swap = this.customBlockSwapCount;
            }

            // Apply quantization from the memory step selector
            if (this.memoryQuantLevel !== 'disabled') {
                mergedConfig.base_model_precision = this.memoryQuantLevel;
                mergedConfig.quantize_via = 'pipeline';
            }

            return mergedConfig;
        },

        recordHandoffAnswer(key) {
            if (key) this.handoffAnswers[key] = true;
        },

        buildAgentHandoff(environment) {
            const { answers } = this;
            const activeEnvironment = handoff.safeScalar(environment);
            const completed = this.visibleSteps
                .filter(step => this.handoffSteps[step.id] === 'completed')
                .map(step => step.label);
            const skipped = this.visibleSteps
                .filter(step => this.handoffSteps[step.id] === 'skipped')
                .map(step => step.label);
            const coreChoices = [];
            const choices = [];
            const datasetChoices = [];
            const coreKeys = new Set([
                'model_family', 'model_flavour', 'model_type', 'dataset preference', 'training_length_mode',
                'num_train_epochs', 'max_train_steps', 'full_training_strategy', 'DeepSpeed configuration file',
                'DeepSpeed NVMe offload path', 'learning_rate', 'optimizer', 'optimizer preset', 'train_batch_size',
                'gradient_accumulation_steps',
            ]);
            const add = (key, value) => {
                const group = coreKeys.has(key) ? coreChoices : choices;
                group.push(handoff.setting(key, value));
            };

            for (const key of Object.keys(this.handoffAnswers)) {
                if (key === 'model_flavour' && !this.needsModelFlavour()) continue;
                if ((key === 'max_train_steps' && answers.training_length_mode !== 'steps') ||
                    (key === 'num_train_epochs' && answers.training_length_mode !== 'epochs')) continue;
                if (!answers.push_to_hub &&
                    (key.startsWith('push_') && key !== 'push_to_hub' ||
                     key === 'hub_model_id' || key.startsWith('model_card_'))) continue;
                if (!answers.enable_validations && key.startsWith('validation_')) continue;
                if (key === 'validation_preview_steps' && !answers.validation_preview) continue;
                if (!this.loggingEnabled && (key.startsWith('tracker_') || key === 'custom_tracker')) continue;
                if (key === 'custom_tracker' && answers.report_to !== 'custom-tracker') continue;
                if (answers.model_type === 'full' &&
                    (key.endsWith('_precision') || key === 'quantize_via' || key === 'lora_rank')) continue;
                if (answers.model_type !== 'full' &&
                    (key === 'full_training_strategy' || key.startsWith('deepspeed_') ||
                     key.startsWith('fsdp_') || key === 'context_parallel_size')) continue;
                if (key.startsWith('deepspeed_') && answers.full_training_strategy !== 'deepspeed') continue;
                if (key.startsWith('deepspeed_offload_') && answers.deepspeed_preset === 'disabled') continue;
                if (key === 'deepspeed_zero3_init' && answers.deepspeed_preset !== 'stage3') continue;
                if ((key.startsWith('fsdp_') || key === 'context_parallel_size') &&
                    answers.full_training_strategy !== 'fsdp2') continue;

                if (key === 'createNewDataset') {
                    add('dataset preference', answers[key] ? 'create a new dataset configuration' : 'reuse the existing dataset configuration');
                } else if (key === 'deepspeed_config') {
                    const config = this.getDeepSpeedConfigStoreValue(answers[key]);
                    add('DeepSpeed configuration file', handoff.safePath(
                        typeof config === 'string' ? config : config?.deepspeed_config_file
                    ));
                } else if (key === 'deepspeed_offload_path') {
                    if (answers.deepspeed_offload_param === 'nvme' || answers.deepspeed_offload_optimizer === 'nvme') {
                        add('DeepSpeed NVMe offload path', handoff.safePath(answers[key]));
                    }
                } else if (key === 'memoryQuantLevel') {
                    add('memory quantization', this.memoryQuantLevel);
                } else if (key === 'customBlockSwapCount') {
                    add('custom block swap count', this.customBlockSwapCount);
                } else {
                    add(key, answers[key]);
                }
            }
            for (const [backend, level] of Object.entries(this.selectedPresets)) {
                add(`memory preset ${backend}`, level);
            }
            if (this.selectedPreset) add('optimizer preset', this.selectedPreset);
            if (this.advancedMode === 'manual' && this.handoffAnswers.manualOptimizer) {
                add('optimizer configuration preference', 'manual');
            }
            for (const dataset of this.pendingDatasetPlan || []) {
                const metadata = {
                    id: handoff.safeScalar(dataset.id),
                    backend: handoff.safeScalar(dataset.type),
                    type: handoff.safeScalar(dataset.dataset_type),
                    resolution: handoff.safeScalar(dataset.resolution),
                    resolution_type: handoff.safeScalar(dataset.resolution_type),
                    local_folder: dataset.type === 'local' ? handoff.safePath(dataset.instance_data_dir) : undefined,
                };
                const description = Object.entries(metadata)
                    .filter(([, value]) => value !== undefined)
                    .map(([key, value]) => `${key}=${JSON.stringify(value)}`)
                    .join(', ');
                if (description) datasetChoices.push(`- ${description}`);
            }

            return {
                source: 'training-wizard',
                message: handoff.message([
                    'Help me finish configuring a SimpleTuner training run interactively.',
                    typeof activeEnvironment === 'string' && activeEnvironment.length <= 256
                        ? `Environment: ${JSON.stringify(activeEnvironment)}.` : '',
                    `I am at ${this.currentStepTitle}.`,
                    completed.length ? `Steps I continued through: ${completed.join(', ')}.` : '',
                    skipped.length ? `Steps I skipped: ${skipped.join(', ')}.` : '',
                    this.pendingDatasetPlan?.length ? 'The wizard staged a dataset configuration that has not been saved.' : '',
                ], [
                    ['My selections:', coreChoices],
                    ['Staged dataset details:', datasetChoices],
                    ['Other selections:', choices],
                ], 'Inspect the current configuration and ask me about missing or ambiguous choices before making changes. Do not start training yet.'),
            };
        },

        sendToAgent() {
            const environment = Alpine.store('trainer')?.activeEnvironment;
            const chat = Alpine.store('agentChat');
            if (chat.handoffFromWizard(this.buildAgentHandoff(environment))) {
                this.handoffPaused = true;
                this.handoffEnvironment = environment;
                this.wizardOpen = false;
            } else {
                window.showToast?.(chat.pendingWizardHandoff
                    ? 'An agent handoff is already pending.'
                    : 'Could not send wizard selections to the agent.', 'warning');
            }
        },

        closeWizard() {
            if (this.currentStepIndex > 0 && this.currentStepIndex < this.visibleSteps.length - 1) {
                if (!confirm('Exit wizard? Your progress will be lost.')) {
                    return;
                }
            }
            this.wizardOpen = false;
        },

        nextStep(skipped = false) {
            if (!this.canProceed) {
                window.showToast && window.showToast('Please complete this step before continuing', 'warning');
                return;
            }

            this.handoffSteps[this.currentStep.id] = skipped ? 'skipped' : 'completed';

            // Apply current answer to form
            this.applyAnswersToForm();

            // Move to next visible step
            const visibleSteps = this.visibleSteps;
            if (this.currentStepIndex < visibleSteps.length - 1) {
                this.currentStepIndex++;
            }
        },

        previousStep() {
            if (this.currentStepIndex > 0) {
                this.currentStepIndex--;
            }
        },

        skipStep() {
            if (this.currentStep.required) {
                window.showToast && window.showToast('This step is required', 'warning');
                return;
            }
            this.currentStep.skipped = true;
            this.nextStep(true);
        },

        goToStep(index) {
            // Only allow going back to completed steps
            if (index < this.currentStepIndex) {
                this.currentStepIndex = index;
            }
        },

        async finishWizard() {
            console.log('[TRAINING WIZARD] Finishing wizard...');

            // Apply all answers to form
            this.applyAnswersToForm();

            // Debug: Log activeEnvironmentConfig to confirm values are set
            const trainerStore = Alpine.store('trainer');
            if (trainerStore) {
                // Sync values to DOM to ensure FormData captures them if fields are present
                trainerStore.applyStoredValues();

                console.log('[TRAINING WIZARD] activeEnvironmentConfig after applying answers:',
                    JSON.stringify({
                        model_family: trainerStore.activeEnvironmentConfig?.model_family,
                        model_flavour: trainerStore.activeEnvironmentConfig?.model_flavour,
                        model_type: trainerStore.activeEnvironmentConfig?.model_type,
                        checkpoint_step_interval: trainerStore.activeEnvironmentConfig?.checkpoint_step_interval,
                        checkpoint_epoch_interval: trainerStore.activeEnvironmentConfig?.checkpoint_epoch_interval,
                        push_to_hub: trainerStore.activeEnvironmentConfig?.push_to_hub
                    }, null, 2)
                );
            }

            // Save the config to disk (bypass the dialog, use direct save)
            if (trainerStore && typeof trainerStore.doSaveConfig === 'function') {
                console.log('[TRAINING WIZARD] Saving configuration to disk (replace mode)...');
                try {
                    // 1. Capture keys that must be preserved from the current environment
                    // These are system-level settings that the wizard doesn't manage but shouldn't wipe
                    const preserved = {};
                    const keysToKeep = [
                        'data_backend_config', '--data_backend_config',
                        'output_dir', '--output_dir',
                        'job_id', '--job_id',
                        'webhook_config', '--webhook_config'
                    ];

                    const currentConfig = trainerStore.activeEnvironmentConfig || {};
                    console.log('[TRAINING WIZARD] Keys before clean:', Object.keys(currentConfig).length);

                    keysToKeep.forEach(k => {
                        if (currentConfig[k] !== undefined) {
                            preserved[k] = currentConfig[k];
                        }
                    });

                    // 2. Reset the environment state to "clean"
                    // Modify in-place to ensure reactivity/reference stability
                    if (trainerStore.activeEnvironmentConfig) {
                        // Delete all keys first
                        Object.keys(trainerStore.activeEnvironmentConfig).forEach(key => {
                            delete trainerStore.activeEnvironmentConfig[key];
                        });
                        // Restore preserved keys
                        Object.assign(trainerStore.activeEnvironmentConfig, preserved);
                    } else {
                        trainerStore.activeEnvironmentConfig = { ...preserved };
                    }

                    console.log('[TRAINING WIZARD] Keys after clean:', Object.keys(trainerStore.activeEnvironmentConfig).length);

                    // Also reset formValueStore and configValues to reflect the clean slate in the UI
                    trainerStore.formValueStore = {}; // Will be repopulated by applyAnswersToForm
                    trainerStore.configValues = { ...preserved };

                    // 3. Apply wizard answers to the clean state
                    this.applyAnswersToForm();

                    // 4. Save using 'replace' mode to ignore stale DOM inputs
                    const autoPreserve = trainerStore.autoPreserveEnabled ? trainerStore.autoPreserveEnabled() : false;
                    await trainerStore.doSaveConfig({
                        createBackup: false,
                        preserveDefaults: autoPreserve,
                        replace: true
                    });

                    console.log('[TRAINING WIZARD] Configuration saved successfully');
                } catch (error) {
                    console.error('[TRAINING WIZARD] Config save failed:', error);
                    window.showToast && window.showToast('Failed to save configuration', 'error');
                    return; // Don't continue if config save failed
                }
            } else {
                console.warn('[TRAINING WIZARD] doSaveConfig method not available');
            }

            // If we have a pending dataset plan, save it now
            if (this.pendingDatasetPlan && this.pendingDatasetPlan.length > 0) {
                console.log('[TRAINING WIZARD] Committing pending dataset plan:', this.pendingDatasetPlan);

                try {
                    const response = await ApiClient.fetch('/api/datasets/plan', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json'
                        },
                        body: JSON.stringify({
                            datasets: this.pendingDatasetPlan,
                            createBackup: false
                        })
                    });

                    if (!response.ok) {
                        const error = await response.json();
                        let errorMessage = 'Failed to save dataset plan';

                        if (error.detail?.message) {
                            errorMessage = error.detail.message;
                        }

                        console.error('[TRAINING WIZARD] Dataset plan save failed:', errorMessage);
                        window.showToast && window.showToast(`Dataset save failed: ${errorMessage}`, 'error');
                        return; // Don't close wizard if dataset save failed
                    }

                    console.log('[TRAINING WIZARD] Dataset plan saved successfully');

                    // Refresh the dataloader section to show the new datasets
                    const trainer = Alpine.store('trainer');
                    if (trainer && typeof trainer.loadDatasets === 'function') {
                        await trainer.loadDatasets();
                    }
                } catch (error) {
                    console.error('[TRAINING WIZARD] Error saving dataset plan:', error);
                    window.showToast && window.showToast('Failed to save datasets', 'error');
                    return; // Don't close wizard if there was an error
                }
            }

            // Close wizard
            this.wizardOpen = false;

            // Clear pending dataset plan
            this.pendingDatasetPlan = null;

            // Show success message
            window.showToast && window.showToast('Wizard complete! Configuration and datasets saved.', 'success');
        },

        // Answer management
        async selectAnswer(key, value) {
            if (key === 'model_family' && this.answers.model_family !== value) {
                for (const dependentKey of Object.keys(this.handoffAnswers)) {
                    if (dependentKey === 'model_flavour' || dependentKey.endsWith('_precision') ||
                        ['memoryQuantLevel', 'customBlockSwapCount'].includes(dependentKey)) {
                        delete this.handoffAnswers[dependentKey];
                    }
                }
            }
            this.recordHandoffAnswer(key);
            this.answers[key] = value;
            console.log(`[TRAINING WIZARD] Answer set: ${key} = ${value}`);

            // If model family changed, fetch flavours and reset selection
            if (key === 'model_family') {
                this.modelFlavours = [];
                this.answers.model_flavour = null;
                await this.loadModelFlavours(value);
                if (this.answers.model_type === 'lora') {
                    await this.loadQuantizationOptions();
                }
                // Load memory presets for the new model
                await this.loadMemoryPresets();
                // Reset memory preset selections
                this.selectedPresets = {};
                this.customBlockSwapCount = 0;
            }

            if (key === 'model_type') {
                if (value === 'lora') {
                    if (!this.answers.lora_rank || this.answers.lora_rank <= 0) {
                        this.answers.lora_rank = 16;
                    }
                    if (!this.answers.base_model_precision) {
                        this.answers.base_model_precision = 'int8-quanto';
                    }
                    await this.loadQuantizationOptions();
                    this.answers.deepspeed_preset = 'disabled';
                    this.answers.deepspeed_offload_param = 'none';
                    this.answers.deepspeed_offload_optimizer = 'none';
                    this.answers.deepspeed_offload_path = '';
                    this.answers.deepspeed_zero3_init = false;
                    this.answers.deepspeed_config = null;
                    this.answers.offload_param_path = null;
                    this.deepspeedBaseConfig = null;
                    this.resetDeepSpeedState();
                    this.clearFsdpState();
                } else {
                    this.answers.base_model_precision = 'no_change';
                    this.answers.quantize_via = 'accelerator';
                    for (let i = 1; i <= 4; i++) {
                        this.answers[`text_encoder_${i}_precision`] = 'no_change';
                    }
                    await this.loadQuantizationOptions();
                    const previousStrategy = this.answers.full_training_strategy && this.answers.full_training_strategy !== 'none'
                        ? this.answers.full_training_strategy
                        : 'deepspeed';
                    this.selectFullTrainingStrategy(previousStrategy);
                }
            }

            this.updateDeepSpeedConfig();
        },

        async loadLoggingProviders() {
            console.log('[TRAINING WIZARD] Loading logging providers from field registry');

            try {
                const response = await ApiClient.fetch('/api/fields/field/report_to');
                if (!response.ok) {
                    console.warn('[TRAINING WIZARD] Could not load logging providers');
                    // Fallback to hardcoded options
                    this.loggingProviders = [
                        { value: 'none', label: 'None' },
                        { value: 'simpletuner', label: 'SimpleTuner (Local)' },
                        { value: 'wandb', label: 'Weights & Biases' },
                        { value: 'tensorboard', label: 'TensorBoard' },
                        { value: 'comet_ml', label: 'Comet ML' },
                        { value: 'custom-tracker', label: 'Custom Tracker' }
                    ];
                    return;
                }

                const data = await response.json();
                console.log('[TRAINING WIZARD] Loaded field data:', data);

                // Extract choices from field metadata
                if (data.choices && Array.isArray(data.choices)) {
                    this.loggingProviders = data.choices.map(choice => ({
                        value: choice.value,
                        label: choice.label
                    }));
                    console.log('[TRAINING WIZARD] Logging providers:', this.loggingProviders);
                } else {
                    // Fallback
                    this.loggingProviders = [
                        { value: 'none', label: 'None' },
                        { value: 'simpletuner', label: 'SimpleTuner (Local)' },
                        { value: 'wandb', label: 'Weights & Biases' },
                        { value: 'tensorboard', label: 'TensorBoard' },
                        { value: 'comet_ml', label: 'Comet ML' },
                        { value: 'custom-tracker', label: 'Custom Tracker' }
                    ];
                }
            } catch (error) {
                console.error('[TRAINING WIZARD] Error loading logging providers:', error);
                // Fallback to hardcoded options
                this.loggingProviders = [
                    { value: 'none', label: 'None' },
                    { value: 'wandb', label: 'Weights & Biases' },
                    { value: 'tensorboard', label: 'TensorBoard' },
                    { value: 'comet_ml', label: 'Comet ML' },
                    { value: 'custom-tracker', label: 'Custom Tracker' }
                ];
            }
        },

        async loadTrackerDefaults() {
            console.log('[TRAINING WIZARD] Loading tracking field defaults');

            try {
                const [projectResponse, runResponse] = await Promise.all([
                    ApiClient.fetch('/api/fields/field/tracker_project_name'),
                    ApiClient.fetch('/api/fields/field/tracker_run_name')
                ]);

                if (projectResponse.ok) {
                    const projectData = await projectResponse.json();
                    this.trackerFieldDefaults.project.placeholder =
                        projectData.placeholder || projectData.default_value || this.trackerFieldDefaults.project.placeholder;
                    this.trackerFieldDefaults.project.defaultValue =
                        projectData.default_value || this.trackerFieldDefaults.project.defaultValue;
                }

                if (runResponse.ok) {
                    const runData = await runResponse.json();
                    this.trackerFieldDefaults.run.placeholder =
                        runData.placeholder || runData.default_value || this.trackerFieldDefaults.run.placeholder;
                    this.trackerFieldDefaults.run.defaultValue =
                        runData.default_value || this.trackerFieldDefaults.run.defaultValue;
                }
            } catch (error) {
                console.warn('[TRAINING WIZARD] Unable to load tracking defaults:', error);
            } finally {
                this.trackerDefaultsLoaded = true;
            }
        },

        async fetchModelDetails(modelFamily) {
            if (!modelFamily) {
                return null;
            }
            if (this.modelDetailsCache[modelFamily]) {
                return this.modelDetailsCache[modelFamily];
            }

            try {
                const response = await fetch(`/api/models/${modelFamily}`);
                if (!response.ok) {
                    throw new Error(`Failed to load model details for ${modelFamily}`);
                }
                const data = await response.json();
                this.modelDetailsCache[modelFamily] = data;
                return data;
            } catch (error) {
                console.warn('[TRAINING WIZARD] Unable to load model details:', error);
                return null;
            }
        },

        async loadQuantizationOptions() {
            if (this.answers.model_type !== 'lora') {
                this.quantizationFields = { base: null, textEncoders: [], quantizeVia: null };
                return;
            }

            if (this.quantizationLoading) {
                return;
            }

            this.quantizationLoading = true;

            try {
                const params = new URLSearchParams({
                    include_advanced: 'true',
                    importance_level: 'experimental',
                    model_type: 'lora'
                });
                if (this.answers.model_family) {
                    params.set('model_family', this.answers.model_family);
                }

                const [fieldsResponse, modelDetails] = await Promise.all([
                    fetch(`/api/fields/tabs/model?${params.toString()}`),
                    this.fetchModelDetails(this.answers.model_family)
                ]);

                if (!fieldsResponse.ok) {
                    throw new Error(`Failed to load quantization fields: ${fieldsResponse.statusText}`);
                }

                const fieldData = await fieldsResponse.json();
                const sections = fieldData.fields || {};
                const flattened = Object.values(sections).flat();

                const findField = (name) => flattened.find(field => field.name === name);

                const baseField = findField('base_model_precision');
                const quantizeViaField = findField('quantize_via');
                const textEncoderFields = [];
                for (let i = 1; i <= 4; i++) {
                    const field = findField(`text_encoder_${i}_precision`);
                    if (field) {
                        textEncoderFields.push(field);
                    }
                }

                const supportsTextEncoder = Boolean(modelDetails?.attributes?.supports_text_encoder_training);
                const encoderConfigRaw = modelDetails?.attributes?.text_encoder_configuration;
                const encoderConfig = (encoderConfigRaw && typeof encoderConfigRaw === 'object') ? encoderConfigRaw : null;
                let encoderEntries = [];
                if (encoderConfig) {
                    encoderEntries = Object.keys(encoderConfig).map(key => ({
                        key,
                        name: encoderConfig[key]?.name || ''
                    }));
                }
                let resolvedEncoderCount = 0;
                if (encoderEntries.length > 0) {
                    resolvedEncoderCount = encoderEntries.length;
                } else if (supportsTextEncoder && textEncoderFields.length > 0) {
                    resolvedEncoderCount = 1;
                }

                const formatChoices = (choices) => {
                    if (!Array.isArray(choices)) {
                        return [];
                    }
                    return choices.map(choice => ({
                        value: choice.value,
                        label: choice.label || choice.value
                    }));
                };

                const baseInfo = baseField ? {
                    id: baseField.name,
                    label: baseField.ui_label || 'Base Model Precision',
                    choices: formatChoices(baseField.choices),
                    helpText: baseField.help_text || '',
                    tooltip: baseField.tooltip || '',
                    defaultValue: baseField.default_value
                } : null;

                const textEncoderInfo = textEncoderFields
                    .map((field, index) => {
                        const fieldId = field.name;
                        const currentValue = this.answers[fieldId];
                        const hasCustomValue = currentValue && currentValue !== 'no_change';

                        const choices = formatChoices(field.choices);
                        const entry = encoderEntries[index] || null;
                        const rawLabel = (field.ui_label || '').trim();
                        const entryName = entry && entry.name ? entry.name.trim() : '';
                        const isDefaultLabel = /^text encoder \d+ precision$/i.test(rawLabel);
                        const displayName = entryName || (!isDefaultLabel ? rawLabel : '');
                        const withinSupportedRange = index < resolvedEncoderCount;
                        const shouldShow =
                            withinSupportedRange ||
                            displayName.length > 0 ||
                            (!isDefaultLabel && rawLabel.length > 0) ||
                            hasCustomValue;
                        if (!shouldShow) {
                            return null;
                        }

                        const baseLabel = (() => {
                            if (displayName) {
                                return displayName.toLowerCase().includes('precision')
                                    ? displayName
                                    : `${displayName} Precision`;
                            }
                            if (rawLabel) {
                                return rawLabel;
                            }
                            return `Text Encoder ${index + 1} Precision`;
                        })();

                        const shortLabel = displayName || rawLabel || `Encoder ${index + 1}`;
                        const helpText = displayName
                            ? `Set quantisation precision for the ${displayName} text encoder.`
                            : (field.help_text || '');

                        return {
                            id: fieldId,
                            label: baseLabel,
                            shortLabel,
                            choices,
                            helpText: helpText || '',
                            tooltip: field.tooltip || ''
                        };
                    })
                    .filter(Boolean);

                const quantizeViaInfo = quantizeViaField ? {
                    id: quantizeViaField.name,
                    label: quantizeViaField.ui_label || 'Quantization Device',
                    choices: formatChoices(quantizeViaField.choices),
                    helpText: quantizeViaField.help_text || '',
                    tooltip: quantizeViaField.tooltip || '',
                    defaultValue: quantizeViaField.default_value
                } : null;

                this.quantizationFields = {
                    base: baseInfo,
                    textEncoders: textEncoderInfo,
                    quantizeVia: quantizeViaInfo
                };

                if (!baseInfo) {
                    this.answers.base_model_precision = 'no_change';
                }

                if (this.answers.model_type === 'lora' && baseInfo) {
                    const choiceValues = baseInfo.choices.map(choice => choice.value);
                    if (!this.answers.base_model_precision || !choiceValues.includes(this.answers.base_model_precision)) {
                        if (choiceValues.includes('int8-quanto')) {
                            this.answers.base_model_precision = 'int8-quanto';
                        } else if (baseInfo.defaultValue && choiceValues.includes(baseInfo.defaultValue)) {
                            this.answers.base_model_precision = baseInfo.defaultValue;
                        } else if (choiceValues.length > 0) {
                            this.answers.base_model_precision = choiceValues[0];
                        } else {
                            this.answers.base_model_precision = 'no_change';
                        }
                    }
                }

                if (this.answers.model_type === 'lora' && quantizeViaInfo) {
                    const choiceValues = quantizeViaInfo.choices.map(choice => choice.value);
                    if (!choiceValues.includes(this.answers.quantize_via)) {
                        if (choiceValues.includes('accelerator')) {
                            this.answers.quantize_via = 'accelerator';
                        } else if (quantizeViaInfo.defaultValue && choiceValues.includes(quantizeViaInfo.defaultValue)) {
                            this.answers.quantize_via = quantizeViaInfo.defaultValue;
                        } else if (choiceValues.length > 0) {
                            this.answers.quantize_via = choiceValues[0];
                        }
                    }
                }

                // Ensure text encoder defaults exist
                if (textEncoderInfo.length === 0) {
                    for (let i = 1; i <= 4; i++) {
                        this.answers[`text_encoder_${i}_precision`] = 'no_change';
                    }
                } else {
                    textEncoderInfo.forEach(field => {
                        const key = field.id;
                        const choiceValues = field.choices.map(choice => choice.value);
                        if (!choiceValues.includes(this.answers[key])) {
                            this.answers[key] = 'no_change';
                        }
                    });
                }
            } catch (error) {
                console.error('[TRAINING WIZARD] Failed to load quantization options:', error);
                this.quantizationFields = { base: null, textEncoders: [], quantizeVia: null };
            } finally {
                this.quantizationLoading = false;
            }
        },

        async loadOptimizerChoices() {
            console.log('[TRAINING WIZARD] Loading optimizer choices from field registry');

            try {
                const response = await ApiClient.fetch('/api/fields/field/optimizer');
                if (!response.ok) {
                    throw new Error(`Failed to load optimizer field: ${response.statusText}`);
                }

                const data = await response.json();
                if (Array.isArray(data.choices) && data.choices.length > 0) {
                    this.optimizerChoices = data.choices.map(choice => ({
                        value: choice.value,
                        label: choice.label || choice.value
                    }));
                    return;
                }

                console.warn('[TRAINING WIZARD] Optimizer field returned no choices, using fallback list');
                this.optimizerChoices = this.getOptimizerFallbackChoices();
            } catch (error) {
                console.error('[TRAINING WIZARD] Error loading optimizer choices:', error);
                this.optimizerChoices = this.getOptimizerFallbackChoices();
            }
        },

        getOptimizerFallbackChoices() {
            return [
                { value: 'adamw_bf16', label: 'adamw_bf16' },
                { value: 'adamw_schedulefree', label: 'adamw_schedulefree' },
                { value: 'optimi-lion', label: 'optimi-lion' }
            ];
        },

        async loadModelFlavours(modelFamily) {
            if (!modelFamily) {
                this.modelFlavours = [];
                return;
            }

            console.log(`[TRAINING WIZARD] Loading flavours for ${modelFamily}`);

            try {
                // Fetch model details to get default flavour
                const detailsResponse = await fetch(`/api/models/${modelFamily}`);
                let defaultFlavour = null;

                if (detailsResponse.ok) {
                    const details = await detailsResponse.json();
                    defaultFlavour = details.default_flavour;
                    console.log(`[TRAINING WIZARD] Default flavour: ${defaultFlavour}`);
                }

                // Fetch available flavours
                const response = await fetch(`/api/models/${modelFamily}/flavours`);
                if (!response.ok) {
                    console.warn(`[TRAINING WIZARD] No flavours available for ${modelFamily}`);
                    this.modelFlavours = [];
                    return;
                }
                const data = await response.json();
                this.modelFlavours = data.flavours || [];
                console.log(`[TRAINING WIZARD] Loaded ${this.modelFlavours.length} flavours:`, this.modelFlavours);

                // Auto-select default flavour or the only flavour
                if (this.modelFlavours.length === 1) {
                    // Only one flavour, select it automatically
                    this.answers.model_flavour = this.modelFlavours[0];
                    console.log(`[TRAINING WIZARD] Auto-selected only flavour: ${this.modelFlavours[0]}`);
                } else if (defaultFlavour && this.modelFlavours.includes(defaultFlavour)) {
                    // Multiple flavours but we have a default, select it
                    this.answers.model_flavour = defaultFlavour;
                    console.log(`[TRAINING WIZARD] Auto-selected default flavour: ${defaultFlavour}`);
                }
            } catch (error) {
                console.error('[TRAINING WIZARD] Error loading flavours:', error);
                this.modelFlavours = [];
            }
        },

        applyAnswersToForm() {
            const trainerStore = Alpine.store('trainer');
            if (!trainerStore) {
                console.warn('[TRAINING WIZARD] Trainer store not available');
                return;
            }

            console.log('[TRAINING WIZARD] Applying answers to trainer store...', this.answers);

            // Apply memory optimization presets config to answers
            const memoryConfig = this.getSelectedMemoryConfig();
            for (const [key, value] of Object.entries(memoryConfig)) {
                this.answers[key] = value;
            }
            console.log('[TRAINING WIZARD] Applied memory presets:', memoryConfig);

            // Always enable gradient checkpointing - it's sensible for all training types
            this.answers.gradient_checkpointing = true;

            // Apply default for tracker_project_name if empty
            if (!this.answers.tracker_project_name || !this.answers.tracker_project_name.trim()) {
                this.answers.tracker_project_name = this.trackerFieldDefaults.project.defaultValue || 'simpletuner';
            }

            this.syncTrainingDuration();
            this.updateDeepSpeedConfig();
            if (this.answers.report_to !== 'custom-tracker') {
                this.answers.custom_tracker = null;
            } else if (typeof this.answers.custom_tracker === 'string') {
                const trimmedTracker = this.answers.custom_tracker.trim();
                this.answers.custom_tracker = trimmedTracker || null;
            }
            const uiOnlySet = new Set(this.uiOnlyAnswerKeys || []);

            // Update config values, formValueStore, AND activeEnvironmentConfig
            Object.entries(this.answers).forEach(([key, value]) => {
                if (key === 'lora_rank' && this.answers.model_type !== 'lora') {
                    return;
                }
                if (value === null || value === undefined) {
                    const fieldName = `--${key}`;
                    if (trainerStore.configValues) {
                        delete trainerStore.configValues[key];
                        delete trainerStore.configValues[fieldName];
                        if (key === 'checkpoint_step_interval') {
                            delete trainerStore.configValues['checkpointing_steps'];
                            delete trainerStore.configValues['--checkpointing_steps'];
                        }
                    }
                    if (trainerStore.formValueStore) {
                        delete trainerStore.formValueStore[fieldName];
                        if (key === 'checkpoint_step_interval') {
                            delete trainerStore.formValueStore['--checkpointing_steps'];
                        }
                    }
                    if (trainerStore.activeEnvironmentConfig) {
                        delete trainerStore.activeEnvironmentConfig[key];
                        delete trainerStore.activeEnvironmentConfig[fieldName];
                        if (key === 'checkpoint_step_interval') {
                            delete trainerStore.activeEnvironmentConfig['checkpointing_steps'];
                            delete trainerStore.activeEnvironmentConfig['--checkpointing_steps'];
                        }
                    }
                    return;
                }

                const shouldIncludeBooleanInFormData = typeof value === 'boolean';
                if (key !== 'enable_validations' && (!uiOnlySet.has(key) || shouldIncludeBooleanInFormData)) {
                    const fieldName = `--${key}`;
                    const storeValue = key === 'deepspeed_config'
                        ? this.getDeepSpeedConfigStoreValue(value)
                        : value;

                    // 1. Update configValues
                    if (trainerStore.configValues) {
                        trainerStore.configValues[key] = storeValue;
                        trainerStore.configValues[fieldName] = storeValue;
                        if (key === 'checkpoint_step_interval') {
                            trainerStore.configValues['checkpointing_steps'] = storeValue;
                            trainerStore.configValues['--checkpointing_steps'] = storeValue;
                        }
                    }

                    // 2. Update formValueStore (used by ensureCompleteFormData)
                    if (trainerStore.formValueStore) {
                        const descriptor = {
                            value: value,
                            kind: typeof value === 'boolean' ? 'checkbox' : 'text'
                        };

                        // Update both dashed and bare versions to ensure consistency
                        // This prevents stale values in formValueStore from overriding the new config
                        trainerStore.formValueStore[fieldName] = descriptor;
                        trainerStore.formValueStore[key] = descriptor;

                        if (key === 'checkpoint_step_interval') {
                            trainerStore.formValueStore['--checkpointing_steps'] = descriptor;
                            trainerStore.formValueStore['checkpointing_steps'] = descriptor;
                        }
                    }

                    // 3. Update activeEnvironmentConfig (this is what appendConfigValuesToFormData uses!)
                    if (trainerStore.activeEnvironmentConfig) {
                        trainerStore.activeEnvironmentConfig[key] = storeValue;
                        trainerStore.activeEnvironmentConfig[fieldName] = storeValue;
                        if (key === 'checkpoint_step_interval') {
                            trainerStore.activeEnvironmentConfig['checkpointing_steps'] = storeValue;
                            trainerStore.activeEnvironmentConfig['--checkpointing_steps'] = storeValue;
                        }
                    }

                    console.log(`[TRAINING WIZARD] Updated ${fieldName}`, storeValue);
                }
            });

            // Special handling for validations
            const disableValidations = this.answers.enable_validations === false;
            const fieldName = '--disable_validations';

            if (trainerStore.configValues) {
                trainerStore.configValues.disable_validations = disableValidations;
                trainerStore.configValues[fieldName] = disableValidations;
            }

            if (trainerStore.formValueStore) {
                trainerStore.formValueStore[fieldName] = {
                    value: disableValidations,
                    kind: 'checkbox'
                };
            }

            if (trainerStore.activeEnvironmentConfig) {
                trainerStore.activeEnvironmentConfig.disable_validations = disableValidations;
                trainerStore.activeEnvironmentConfig[fieldName] = disableValidations;
            }

            // Mark form as dirty
            if (trainerStore.markFormDirty) {
                trainerStore.markFormDirty();
            }

            console.log('[TRAINING WIZARD] Answers applied to all trainer store locations');
        },

        coerceBoolean(value) {
            if (typeof value === 'boolean') {
                return value;
            }
            if (typeof value === 'number') {
                return value !== 0;
            }
            if (typeof value === 'string') {
                const normalized = value.trim().toLowerCase();
                if (!normalized) {
                    return null;
                }
                if (['true', '1', 'yes', 'on'].includes(normalized)) {
                    return true;
                }
                if (['false', '0', 'no', 'off'].includes(normalized)) {
                    return false;
                }
            }
            return null;
        },

        coerceNumber(value) {
            if (value === undefined || value === null || value === '') {
                return null;
            }
            const parsed = Number(value);
            return Number.isFinite(parsed) ? parsed : null;
        },

        coerceString(value) {
            if (value === undefined || value === null) {
                return null;
            }
            return String(value);
        },

        selectFullTrainingStrategy(strategy) {
            const validStrategies = ['none', 'deepspeed', 'fsdp2'];
            const nextStrategy = validStrategies.includes(strategy) ? strategy : 'none';

            if (this.answers.full_training_strategy === nextStrategy) {
                if (nextStrategy === 'deepspeed') {
                    this.ensureDeepSpeedDefaults();
                } else if (nextStrategy === 'fsdp2') {
                    this.ensureFsdpDefaults();
                }
                this.updateDeepSpeedConfig();
                return;
            }

            this.answers.full_training_strategy = nextStrategy;

            switch (nextStrategy) {
                case 'deepspeed':
                    this.ensureDeepSpeedDefaults();
                    this.clearFsdpState();
                    break;
                case 'fsdp2':
                    this.resetDeepSpeedState();
                    this.ensureFsdpDefaults();
                    break;
                default:
                    this.resetDeepSpeedState();
                    this.clearFsdpState();
                    break;
            }

            this.updateDeepSpeedConfig();
        },

        ensureDeepSpeedDefaults() {
            if (typeof this.answers.deepspeed_preset !== 'string') {
                this.answers.deepspeed_preset = 'disabled';
            }
            if (typeof this.answers.deepspeed_offload_param !== 'string') {
                this.answers.deepspeed_offload_param = 'none';
            }
            if (typeof this.answers.deepspeed_offload_optimizer !== 'string') {
                this.answers.deepspeed_offload_optimizer = 'none';
            }
            if (typeof this.answers.deepspeed_offload_path !== 'string') {
                this.answers.deepspeed_offload_path = '';
            }
            if (typeof this.answers.deepspeed_zero3_init !== 'boolean') {
                this.answers.deepspeed_zero3_init = false;
            }
        },

        resetDeepSpeedState() {
            this.answers.deepspeed_preset = 'disabled';
            this.answers.deepspeed_offload_param = 'none';
            this.answers.deepspeed_offload_optimizer = 'none';
            this.answers.deepspeed_offload_path = '';
            this.answers.deepspeed_zero3_init = false;
            this.answers.deepspeed_config = null;
            this.answers.offload_param_path = null;
            this.deepspeedBaseConfig = null;
            this.syncDeepSpeedBuilderField();
        },

        ensureFsdpDefaults() {
            this.answers.fsdp_enable = true;
            if (!Number.isFinite(this.answers.fsdp_version)) {
                this.answers.fsdp_version = 2;
            }
            if (typeof this.answers.fsdp_reshard_after_forward !== 'boolean') {
                this.answers.fsdp_reshard_after_forward = true;
            }
            if (!this.answers.fsdp_state_dict_type) {
                this.answers.fsdp_state_dict_type = 'SHARDED_STATE_DICT';
            }
            if (typeof this.answers.fsdp_cpu_ram_efficient_loading !== 'boolean') {
                this.answers.fsdp_cpu_ram_efficient_loading = false;
            }
            if (!this.answers.fsdp_auto_wrap_policy) {
                this.answers.fsdp_auto_wrap_policy = 'TRANSFORMER_BASED_WRAP';
            }
            if (typeof this.answers.fsdp_transformer_layer_cls_to_wrap !== 'string') {
                this.answers.fsdp_transformer_layer_cls_to_wrap = '';
            }
            if (typeof this.answers.fsdp_limit_all_gathers !== 'boolean') {
                this.answers.fsdp_limit_all_gathers = true;
            }
            if (typeof this.answers.fsdp_cpu_offload !== 'boolean') {
                this.answers.fsdp_cpu_offload = false;
            }
            if (typeof this.answers.fsdp_activation_checkpointing !== 'boolean') {
                this.answers.fsdp_activation_checkpointing = false;
            }
            if (!Number.isFinite(this.answers.context_parallel_size) || this.answers.context_parallel_size <= 0) {
                this.answers.context_parallel_size = 1;
            }
        },

        clearFsdpState() {
            this.answers.fsdp_enable = false;
            this.answers.fsdp_version = null;
            this.answers.fsdp_reshard_after_forward = false;
            this.answers.fsdp_state_dict_type = null;
            this.answers.fsdp_cpu_ram_efficient_loading = false;
            this.answers.fsdp_auto_wrap_policy = null;
            this.answers.fsdp_transformer_layer_cls_to_wrap = '';
            this.answers.fsdp_limit_all_gathers = true;
            this.answers.fsdp_cpu_offload = false;
            this.answers.fsdp_activation_checkpointing = false;
        },

        applyAccelerationFromConfig(config) {
            const rawDeepSpeedConfig = config.deepspeed_config ?? config['--deepspeed_config'];
            const hasDeepSpeed =
                rawDeepSpeedConfig !== undefined &&
                rawDeepSpeedConfig !== null &&
                (typeof rawDeepSpeedConfig === 'object' ||
                    (typeof rawDeepSpeedConfig === 'string' && rawDeepSpeedConfig.trim().length > 0));

            const ramtorchEnabled = this.coerceBoolean(config.ramtorch ?? config['--ramtorch']) === true;
            const fsdpEnabled = this.coerceBoolean(config.fsdp_enable ?? config['--fsdp_enable']) === true;

            this.answers.ramtorch = ramtorchEnabled;
            if (ramtorchEnabled) {
                const targetModulesValue =
                    config.ramtorch_target_modules ?? config['--ramtorch_target_modules'];
                if (Array.isArray(targetModulesValue)) {
                    this.answers.ramtorch_target_modules = targetModulesValue.join(',');
                } else {
                    const targetModules = this.coerceString(targetModulesValue);
                    if (targetModules !== null) {
                        this.answers.ramtorch_target_modules = targetModules;
                    }
                }

                const ramtorchTextEncoder = this.coerceBoolean(
                    config.ramtorch_text_encoder ?? config['--ramtorch_text_encoder']
                );
                if (ramtorchTextEncoder !== null) {
                    this.answers.ramtorch_text_encoder = ramtorchTextEncoder;
                }

                const ramtorchVae = this.coerceBoolean(config.ramtorch_vae ?? config['--ramtorch_vae']);
                if (ramtorchVae !== null) {
                    this.answers.ramtorch_vae = ramtorchVae;
                }

                const ramtorchControlnet = this.coerceBoolean(
                    config.ramtorch_controlnet ?? config['--ramtorch_controlnet']
                );
                if (ramtorchControlnet !== null) {
                    this.answers.ramtorch_controlnet = ramtorchControlnet;
                }
            } else {
                this.answers.ramtorch_target_modules = '';
                this.answers.ramtorch_text_encoder = false;
                this.answers.ramtorch_vae = false;
                this.answers.ramtorch_controlnet = false;
            }

            if (this.answers.model_type !== 'full') {
                this.resetDeepSpeedState();
                this.clearFsdpState();
                this.answers.context_parallel_size = null;
                this.answers.full_training_strategy = 'none';
                return;
            }

            const contextParallel = this.coerceNumber(
                config.context_parallel_size ?? config['--context_parallel_size']
            );
            if (contextParallel) {
                this.answers.context_parallel_size = contextParallel;
            } else if (!Number.isFinite(this.answers.context_parallel_size) || this.answers.context_parallel_size <= 0) {
                this.answers.context_parallel_size = 1;
            }

            if (fsdpEnabled) {
                this.selectFullTrainingStrategy('fsdp2');
                this.answers.fsdp_enable = true;

                const fsdpVersion = this.coerceNumber(config.fsdp_version ?? config['--fsdp_version']);
                if (fsdpVersion) {
                    this.answers.fsdp_version = fsdpVersion;
                }

                const reshard = this.coerceBoolean(
                    config.fsdp_reshard_after_forward ?? config['--fsdp_reshard_after_forward']
                );
                if (reshard !== null) {
                    this.answers.fsdp_reshard_after_forward = reshard;
                }

                const stateDict = this.coerceString(config.fsdp_state_dict_type ?? config['--fsdp_state_dict_type']);
                if (stateDict) {
                    this.answers.fsdp_state_dict_type = stateDict;
                }

                const cpuEfficient = this.coerceBoolean(
                    config.fsdp_cpu_ram_efficient_loading ?? config['--fsdp_cpu_ram_efficient_loading']
                );
                if (cpuEfficient !== null) {
                    this.answers.fsdp_cpu_ram_efficient_loading = cpuEfficient;
                }

                const limitGathers = this.coerceBoolean(
                    config.fsdp_limit_all_gathers ?? config['--fsdp_limit_all_gathers']
                );
                if (limitGathers !== null) {
                    this.answers.fsdp_limit_all_gathers = limitGathers;
                }

                const cpuOffload = this.coerceBoolean(config.fsdp_cpu_offload ?? config['--fsdp_cpu_offload']);
                if (cpuOffload !== null) {
                    this.answers.fsdp_cpu_offload = cpuOffload;
                }

                const activationCheckpoint = this.coerceBoolean(
                    config.fsdp_activation_checkpointing ?? config['--fsdp_activation_checkpointing']
                );
                if (activationCheckpoint !== null) {
                    this.answers.fsdp_activation_checkpointing = activationCheckpoint;
                }

                const autoWrap = this.coerceString(
                    config.fsdp_auto_wrap_policy ?? config['--fsdp_auto_wrap_policy']
                );
                if (autoWrap) {
                    this.answers.fsdp_auto_wrap_policy = autoWrap;
                }

                const layerClasses = this.coerceString(
                    config.fsdp_transformer_layer_cls_to_wrap ?? config['--fsdp_transformer_layer_cls_to_wrap']
                );
                if (layerClasses !== null) {
                    this.answers.fsdp_transformer_layer_cls_to_wrap = layerClasses;
                }

                return;
            }

            if (hasDeepSpeed) {
                this.selectFullTrainingStrategy('deepspeed');
                this.inferDeepSpeedFromConfig(rawDeepSpeedConfig);

                const offloadPathValue = config.offload_param_path ?? config['--offload_param_path'];
                if (offloadPathValue !== undefined && offloadPathValue !== null && String(offloadPathValue).trim() !== '') {
                    const normalizedPath = String(offloadPathValue).trim();
                    this.answers.offload_param_path = normalizedPath;
                    this.answers.deepspeed_offload_path = normalizedPath;
                }
                return;
            }

            this.selectFullTrainingStrategy('none');
        },

        // Field navigation using existing search mechanism
        wizardNavigateToField(fieldName) {
            console.log(`[TRAINING WIZARD] Navigating to field: ${fieldName}`);

            // Use the existing field navigation from search
            const fieldResult = {
                name: fieldName,
                title: fieldName,
                context: {
                    tab: this.getTabForField(fieldName)
                }
            };

            // Find the search component instance and call selectField
            const searchEl = document.querySelector('[x-data*="searchComponent"]');
            if (searchEl && searchEl.__x && searchEl.__x.$data) {
                searchEl.__x.$data.selectField(fieldResult);
            } else {
                // Fallback: just switch to the tab
                this.wizardNavigateToTab(this.getTabForField(fieldName));
            }
        },

        activateManualAdvanced() {
            this.recordHandoffAnswer('manualOptimizer');
            this.advancedMode = 'manual';
            this.selectedPreset = null;

            const fallback = this.getPresetDefinition('moderate');

            if (!(typeof this.answers.learning_rate === 'number' && this.answers.learning_rate > 0)) {
                this.answers.learning_rate = this.getLearningRateForCurrentModel(fallback);
            }

            if (
                typeof this.answers.train_batch_size !== 'number' ||
                Number.isNaN(this.answers.train_batch_size) ||
                this.answers.train_batch_size <= 0
            ) {
                this.answers.train_batch_size = fallback.batchSize;
            }

            if (
                typeof this.answers.gradient_accumulation_steps !== 'number' ||
                Number.isNaN(this.answers.gradient_accumulation_steps) ||
                this.answers.gradient_accumulation_steps <= 0
            ) {
                this.answers.gradient_accumulation_steps = fallback.gradientAccumulation ?? 1;
            }

            if (!this.answers.optimizer || !this.isOptimizerChoiceAvailable(this.answers.optimizer)) {
                this.answers.optimizer = this.resolveOptimizerSelection(fallback.optimizer);
            }
        },

        applyOptimizerPreset(presetKey) {
            const values = OptimizerPresets.getPresetValues(presetKey, this.answers.model_type);
            if (!values) {
                console.warn('[TRAINING WIZARD] Unknown preset selected:', presetKey);
                return false;
            }

            this.advancedMode = 'preset';
            this.selectedPreset = presetKey;

            this.answers.learning_rate = values.learning_rate;
            this.answers.optimizer = this.resolveOptimizerSelection(values.optimizer);
            this.answers.train_batch_size = values.train_batch_size;
            this.answers.gradient_accumulation_steps = values.gradient_accumulation_steps;

            return true;
        },

        selectOptimizerPreset(presetKey) {
            if (this.applyOptimizerPreset(presetKey)) {
                this.nextStep();
            }
        },

        applyPreset(presetKey) {
            this.selectOptimizerPreset(presetKey);
        },

        resolveOptimizerSelection(preferredValue) {
            return OptimizerPresets.resolveOptimizerSelection(preferredValue, this.optimizerChoices);
        },

        isOptimizerChoiceAvailable(value) {
            return this.optimizerChoices.some(choice => choice.value === value);
        },

        wizardNavigateToTab(tabName) {
            console.log(`[TRAINING WIZARD] Navigating to tab: ${tabName}`);

            const trainerStore = Alpine.store('trainer');
            if (trainerStore && trainerStore.switchTab) {
                trainerStore.switchTab(tabName);
            }
        },

        getTabForField(fieldName) {
            // Map fields to their tabs
            const fieldToTab = {
                'model_family': 'basic',
                'model_flavour': 'basic',
                'model_type': 'basic',
                'push_to_hub': 'publishing',
                'push_checkpoints_to_hub': 'publishing',
                'push_to_hub_background': 'publishing',
                'checkpoint_step_interval': 'checkpoints',
                'checkpoint_epoch_interval': 'checkpoints',
                'validation_step_interval': 'validations',
                'validation_prompt': 'validations',
                'validation_lyrics': 'validations',
                'validation_resolution': 'validations',
                'validation_num_inference_steps': 'validations',
                'disable_validations': 'validations',
                'report_to': 'publishing',
                'custom_tracker': 'publishing',
                'tracker_project_name': 'basic',
                'tracker_run_name': 'basic',
                'hub_model_id': 'publishing',
                'model_card_note': 'publishing',
                'model_card_safe_for_work': 'publishing',
                'model_card_private': 'publishing',
                'learning_rate': 'training',
                'optimizer': 'training',
                'train_batch_size': 'basic',
                'gradient_accumulation_steps': 'training',
                'lora_rank': 'model'
            };

            return fieldToTab[fieldName] || 'basic';
        },

        // Model-specific helpers
        needsModelFlavour() {
            // Check if the current model family has flavours loaded
            return this.modelFlavours && this.modelFlavours.length > 0;
        },

        getModelFlavourOptions() {
            // Return hardcoded options for known model families with descriptions
            if (this.answers.model_family === 'flux') {
                return FLUX_FLAVOURS;
            }
            if (this.answers.model_family === 'sd3') {
                return SD3_FLAVOURS;
            }

            // For other families, use the fetched flavours
            if (this.modelFlavours && this.modelFlavours.length > 0) {
                return this.modelFlavours.map(f => ({
                    value: f,
                    label: f,
                    description: `${f} variant`
                }));
            }

            return [];
        },

        getHelpText(key, value) {
            // Provide contextual help based on quickstart docs
            if (key === 'model_family') {
                if (value === 'flux') {
                    return 'FLUX requires 16-30GB VRAM depending on quantization. Supports LoRA and full fine-tuning.';
                }
                if (value === 'wan') {
                    return 'Wan 2.1 is for video generation. Requires 12GB+ VRAM for 1.3B model.';
                }
                if (value === 'sd3') {
                    return 'Stable Diffusion 3 with improved architecture. Multiple model sizes available.';
                }
                if (value === 'sdxl') {
                    return 'Stable Diffusion XL 1.0 - high quality 1024px images.';
                }
            }
            return '';
        },

        getPresetDefinition(key) {
            return OptimizerPresets.getPresetDefinition(key);
        },

        getAdvancedPresets() {
            return this.getOptimizerPresetCards();
        },

        getOptimizerPresetCards() {
            return OptimizerPresets.getDisplayPresets(this.answers.model_type);
        },

        isOptimizerPresetSelected(presetKey) {
            return this.advancedMode === 'preset' && this.selectedPreset === presetKey;
        },

        getLearningRateForCurrentModel(preset) {
            if (!preset) {
                return typeof this.answers.learning_rate === 'number' && this.answers.learning_rate > 0
                    ? this.answers.learning_rate
                    : 1e-4;
            }
            return OptimizerPresets.getLearningRateForModelType(preset, this.answers.model_type);
        },

        registerDeepSpeedBuilderField(field) {
            if (!field) {
                return;
            }
            this.deepspeedBuilderField = field;
            if (typeof window.ensureDeepSpeedBuilderAssets === 'function') {
                window.ensureDeepSpeedBuilderAssets();
            }
            if (!this._deepspeedBuilderHandler) {
                this._deepspeedBuilderHandler = event => {
                    const value = event?.target?.value ?? '';
                    this.handleDeepSpeedBuilderInput(value);
                };
            }
            field.removeEventListener('input', this._deepspeedBuilderHandler);
            field.removeEventListener('change', this._deepspeedBuilderHandler);
            field.addEventListener('input', this._deepspeedBuilderHandler);
            field.addEventListener('change', this._deepspeedBuilderHandler);
            this.syncDeepSpeedBuilderField();
        },

        syncDeepSpeedBuilderField() {
            if (!this.deepspeedBuilderField) {
                return;
            }
            const current = typeof this.answers.deepspeed_config === 'string'
                ? this.answers.deepspeed_config
                : '';
            if (this.deepspeedBuilderField.value !== current) {
                this.deepspeedBuilderField.value = current;
            }
        },

        getDeepSpeedConfigStoreValue(rawValue) {
            if (rawValue === null || rawValue === undefined || rawValue === '') {
                return null;
            }

            if (typeof rawValue === 'object') {
                try {
                    return JSON.parse(JSON.stringify(rawValue));
                } catch {
                    return rawValue;
                }
            }

            if (typeof rawValue !== 'string') {
                return rawValue;
            }

            const trimmed = rawValue.trim();
            if (!trimmed) {
                return null;
            }

            if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
                try {
                    return JSON.parse(trimmed);
                } catch (error) {
                    console.warn('[TRAINING WIZARD] Failed to parse DeepSpeed JSON for store value:', error);
                    return trimmed;
                }
            }

            return trimmed;
        },

        openDeepSpeedBuilder() {
            if (!this.deepspeedBuilderField) {
                const fallbackField = document.getElementById('training-wizard-deepspeed-config');
                if (fallbackField) {
                    this.registerDeepSpeedBuilderField(fallbackField);
                }
            }

            if (!this.deepspeedBuilderField) {
                console.warn('[TRAINING WIZARD] DeepSpeed builder field not available.');
                window.showToast?.('DeepSpeed builder input not ready yet.', 'warning');
                return;
            }

            this.syncDeepSpeedBuilderField();

            const target = this.deepspeedBuilderField.id || this.deepspeedBuilderField;
            if (typeof window.launchDeepSpeedBuilder === 'function') {
                window.launchDeepSpeedBuilder(target);
            } else if (typeof window.openDeepSpeedBuilder === 'function') {
                window.openDeepSpeedBuilder(target);
            } else if (typeof window.openDeepSpeedBuilderFromButton === 'function') {
                window.openDeepSpeedBuilderFromButton(this.deepspeedBuilderField);
            } else {
                console.warn('[TRAINING WIZARD] DeepSpeed builder script not yet loaded.');
                window.showToast?.('DeepSpeed builder is still loading. Please try again in a moment.', 'warning');
            }
        },

        handleDeepSpeedBuilderInput(rawValue) {
            if (this._handlingDeepSpeedBuilderUpdate) {
                return;
            }
            this._handlingDeepSpeedBuilderUpdate = true;
            this.recordHandoffAnswer('deepspeed_config');
            try {
                if (rawValue === null || rawValue === undefined) {
                    this.inferDeepSpeedFromConfig(null);
                    return;
                }
                if (typeof rawValue === 'string' && !rawValue.trim()) {
                    this.inferDeepSpeedFromConfig(null);
                    return;
                }
                if (this.answers.full_training_strategy !== 'deepspeed') {
                    this.selectFullTrainingStrategy('deepspeed');
                }
                this.inferDeepSpeedFromConfig(rawValue);
            } finally {
                this._handlingDeepSpeedBuilderUpdate = false;
                this.syncDeepSpeedBuilderField();
            }
        },

        selectDeepSpeedPreset(preset) {
            if (this.answers.full_training_strategy !== 'deepspeed') {
                this.selectFullTrainingStrategy('deepspeed');
            }
            this.answers.deepspeed_preset = preset;

            if (preset === 'disabled') {
                this.answers.deepspeed_offload_param = 'none';
                this.answers.deepspeed_offload_optimizer = 'none';
                this.answers.deepspeed_offload_path = '';
                this.answers.deepspeed_zero3_init = false;
                this.deepspeedBaseConfig = null;
                this.updateDeepSpeedConfig();
                return;
            }

            if (preset === 'stage1') {
                if (this.answers.deepspeed_offload_param !== 'nvme') {
                    this.answers.deepspeed_offload_param = 'none';
                }
                if (this.answers.deepspeed_offload_optimizer !== 'nvme') {
                    this.answers.deepspeed_offload_optimizer = 'none';
                }
                this.answers.deepspeed_zero3_init = false;
            } else if (preset === 'stage2') {
                if (this.answers.deepspeed_offload_param === 'none') {
                    this.answers.deepspeed_offload_param = 'cpu';
                }
            } else if (preset === 'stage3') {
                if (this.answers.deepspeed_offload_param === 'none') {
                    this.answers.deepspeed_offload_param = 'cpu';
                }
            }

            if (preset !== 'stage3') {
                this.answers.deepspeed_zero3_init = false;
            }

            this.updateDeepSpeedConfig();
        },

        updateDeepSpeedConfig() {
            if (this.answers.model_type !== 'full' || this.answers.full_training_strategy !== 'deepspeed') {
                this.answers.deepspeed_config = null;
                this.answers.offload_param_path = null;
                this.syncDeepSpeedBuilderField();
                return;
            }

            const stageMap = { stage1: 1, stage2: 2, stage3: 3 };
            const preset = this.answers.deepspeed_preset || 'disabled';
            const stage = stageMap[preset] || null;

            if (
                preset === 'disabled' &&
                typeof this.answers.deepspeed_config === 'string' &&
                this.answers.deepspeed_config.trim() &&
                !this.answers.deepspeed_config.trim().startsWith('{') &&
                !this.answers.deepspeed_config.trim().startsWith('[')
            ) {
                this.syncDeepSpeedBuilderField();
                return;
            }

            if (!stage) {
                this.answers.deepspeed_config = null;
                this.answers.offload_param_path = null;
                this.syncDeepSpeedBuilderField();
                return;
            }

            const baseConfig = this.deepspeedBaseConfig
                ? JSON.parse(JSON.stringify(this.deepspeedBaseConfig))
                : {};

            const zeroConfig = { ...(baseConfig.zero_optimization || {}) };
            zeroConfig.stage = stage;

            const offloadParam = (this.answers.deepspeed_offload_param || 'none').toLowerCase();
            const offloadOptimizer = (this.answers.deepspeed_offload_optimizer || 'none').toLowerCase();
            const offloadPath = (this.answers.deepspeed_offload_path || '').trim();

            if (offloadParam !== 'none') {
                zeroConfig.offload_param = {
                    ...(zeroConfig.offload_param || {}),
                    device: offloadParam,
                    pin_memory: true
                };
                if (offloadParam === 'nvme') {
                    zeroConfig.offload_param.nvme_path = offloadPath || 'none';
                } else {
                    delete zeroConfig.offload_param.nvme_path;
                }
            } else {
                delete zeroConfig.offload_param;
            }

            if (offloadOptimizer !== 'none') {
                zeroConfig.offload_optimizer = {
                    ...(zeroConfig.offload_optimizer || {}),
                    device: offloadOptimizer
                };
                if (offloadOptimizer === 'nvme') {
                    zeroConfig.offload_optimizer.nvme_path = offloadPath || 'none';
                } else {
                    delete zeroConfig.offload_optimizer.nvme_path;
                }
            } else {
                delete zeroConfig.offload_optimizer;
            }

            baseConfig.zero_optimization = zeroConfig;

            const microBatch = Number(this.answers.train_batch_size);
            if (Number.isFinite(microBatch) && microBatch > 0) {
                baseConfig.train_micro_batch_size_per_gpu = microBatch;
            }

            const gradAccum = Number(this.answers.gradient_accumulation_steps);
            if (Number.isFinite(gradAccum) && gradAccum > 0) {
                baseConfig.gradient_accumulation_steps = gradAccum;
            }

            if (stage === 3) {
                baseConfig.zero3_init_flag = !!this.answers.deepspeed_zero3_init;
            } else {
                delete baseConfig.zero3_init_flag;
                this.answers.deepspeed_zero3_init = false;
            }

            this.deepspeedBaseConfig = baseConfig;
            this.answers.deepspeed_config = JSON.stringify(baseConfig, null, 2);
            this.answers.offload_param_path =
                offloadParam === 'nvme' || offloadOptimizer === 'nvme'
                    ? (offloadPath ? offloadPath : null)
                    : null;
            this.syncDeepSpeedBuilderField();
        },

        syncTrainingDuration() {
            const mode = this.answers.training_length_mode === 'steps' ? 'steps' : 'epochs';
            this.answers.training_length_mode = mode;

            const parseEpochs = (value) => {
                if (typeof value === 'number') {
                    return Number.isFinite(value) && value > 0 ? value : 0;
                }
                const parsed = Number(value);
                return Number.isFinite(parsed) && parsed > 0 ? parsed : 0;
            };

            const parseSteps = (value) => {
                if (typeof value === 'number') {
                    return Number.isFinite(value) && value > 0 ? Math.floor(value) : 0;
                }
                const parsed = parseInt(value, 10);
                return Number.isFinite(parsed) && parsed > 0 ? parsed : 0;
            };

            if (mode === 'epochs') {
                const epochs = parseEpochs(this.answers.num_train_epochs);
                this.answers.num_train_epochs = epochs;
                this.answers.max_train_steps = 0;
            } else {
                const steps = parseSteps(this.answers.max_train_steps);
                this.answers.max_train_steps = steps;
                this.answers.num_train_epochs = 0;
            }
        },

        inferDeepSpeedFromConfig(rawValue) {
            if (rawValue === null || rawValue === undefined || rawValue === '') {
                this.deepspeedBaseConfig = null;
                this.answers.deepspeed_preset = 'disabled';
                this.answers.deepspeed_offload_param = 'none';
                this.answers.deepspeed_offload_optimizer = 'none';
                this.answers.deepspeed_offload_path = '';
                this.answers.deepspeed_zero3_init = false;
                this.answers.offload_param_path = null;
                this.answers.deepspeed_config = null;
                this.syncDeepSpeedBuilderField();
                return;
            }

            let parsedConfig = null;
            if (typeof rawValue === 'string') {
                const trimmed = rawValue.trim();
                if (!trimmed) {
                    this.inferDeepSpeedFromConfig(null);
                    return;
                }
                try {
                    parsedConfig = JSON.parse(trimmed);
                } catch (error) {
                    console.warn('[TRAINING WIZARD] Could not parse DeepSpeed config JSON:', error);
                    this.deepspeedBaseConfig = null;
                    this.answers.deepspeed_config = trimmed;
                    this.answers.deepspeed_preset = 'disabled';
                    this.answers.deepspeed_offload_param = 'none';
                    this.answers.deepspeed_offload_optimizer = 'none';
                    this.answers.deepspeed_offload_path = '';
                    this.answers.deepspeed_zero3_init = false;
                    this.answers.offload_param_path = null;
                    this.syncDeepSpeedBuilderField();
                    return;
                }
            } else if (typeof rawValue === 'object') {
                try {
                    parsedConfig = JSON.parse(JSON.stringify(rawValue));
                } catch {
                    parsedConfig = rawValue;
                }
            }

            if (!parsedConfig || typeof parsedConfig !== 'object') {
                this.deepspeedBaseConfig = null;
                this.answers.deepspeed_config = null;
                this.answers.deepspeed_preset = 'disabled';
                this.answers.deepspeed_offload_param = 'none';
                this.answers.deepspeed_offload_optimizer = 'none';
                this.answers.deepspeed_offload_path = '';
                this.answers.deepspeed_zero3_init = false;
                this.answers.offload_param_path = null;
                this.syncDeepSpeedBuilderField();
                return;
            }

            this.deepspeedBaseConfig = parsedConfig;

            const zeroConfig = typeof parsedConfig.zero_optimization === 'object' && parsedConfig.zero_optimization
                ? parsedConfig.zero_optimization
                : {};
            const stageValue = zeroConfig.stage ?? parsedConfig.zero_stage;
            let preset = 'disabled';
            const numericStage = Number(stageValue);
            if (Number.isInteger(numericStage)) {
                if (numericStage >= 3) {
                    preset = 'stage3';
                } else if (numericStage === 2) {
                    preset = 'stage2';
                } else if (numericStage === 1) {
                    preset = 'stage1';
                }
            }
            this.answers.deepspeed_preset = preset;

            const paramDevice = typeof zeroConfig.offload_param?.device === 'string'
                ? zeroConfig.offload_param.device.toLowerCase()
                : 'none';
            const optimizerDevice = typeof zeroConfig.offload_optimizer?.device === 'string'
                ? zeroConfig.offload_optimizer.device.toLowerCase()
                : 'none';

            this.answers.deepspeed_offload_param = paramDevice || 'none';
            this.answers.deepspeed_offload_optimizer = optimizerDevice || 'none';

            const pathCandidates = [
                zeroConfig.offload_param?.nvme_path,
                zeroConfig.offload_optimizer?.nvme_path,
                parsedConfig.offload_param_path,
            ];
            const resolvedPath = pathCandidates.find(
                entry => typeof entry === 'string' && entry.trim() && entry.trim().toLowerCase() !== 'none'
            ) || '';

            this.answers.deepspeed_offload_path = resolvedPath;
            this.answers.offload_param_path = resolvedPath || null;
            this.answers.deepspeed_zero3_init = Boolean(parsedConfig.zero3_init_flag);
            this.answers.deepspeed_config = JSON.stringify(parsedConfig, null, 2);

            this.updateDeepSpeedConfig();
        },

        getLoraRankIndex() {
            const current = parseInt(this.answers.lora_rank);
            const idx = this.loraRankOptions.indexOf(current);
            if (idx >= 0) {
                return idx;
            }
            const defaultIdx = this.loraRankOptions.indexOf(16);
            return defaultIdx >= 0 ? defaultIdx : 0;
        },

        setLoraRankFromIndex(index) {
            const idx = Math.min(Math.max(parseInt(index), 0), this.loraRankOptions.length - 1);
            const value = this.loraRankOptions[idx] || 16;
            this.answers.lora_rank = value;
        },

        getTrainingDurationSummary() {
            const mode = this.answers.training_length_mode === 'steps' ? 'steps' : 'epochs';
            if (mode === 'steps') {
                const steps = Number(this.answers.max_train_steps);
                if (Number.isFinite(steps) && steps > 0) {
                    return `${steps} steps (epochs auto-calculated)`;
                }
                return 'Steps not set';
            }
            const epochs = Number(this.answers.num_train_epochs);
            if (!Number.isFinite(epochs) || epochs <= 0) {
                return 'Epochs not set';
            }
            const display = Number.isInteger(epochs) ? epochs.toString() : epochs.toFixed(2).replace(/\.?0+$/, '');
            return `${display} epochs (steps auto-calculated)`;
        },

        formatLearningRate(value) {
            return OptimizerPresets.formatLearningRate(value);
        },

        getBaseQuantizationSummary() {
            if (this.answers.model_type !== 'lora') {
                return 'N/A';
            }
            if (!this.quantizationFields.base) {
                return 'Defaults';
            }
            const base = this.answers.base_model_precision || 'no_change';
            const via = this.answers.quantize_via || 'accelerator';
            return `${base} via ${via}`;
        },

        getTextEncoderPrecisionSummary() {
            if (this.answers.model_type !== 'lora') {
                return 'N/A';
            }
            if (!Array.isArray(this.quantizationFields.textEncoders) || this.quantizationFields.textEncoders.length === 0) {
                return 'Defaults';
            }
            const overrides = this.quantizationFields.textEncoders
                .map(field => {
                    const value = this.answers[field.id];
                    if (!value || value === 'no_change') {
                        return null;
                    }
                    const label = field.shortLabel || field.label || field.id;
                    return `${label}: ${value}`;
                })
                .filter(Boolean);
            return overrides.length > 0 ? overrides.join(', ') : 'Defaults';
        },

        hasAnyPrecisionChanged() {
            if (this.answers.base_model_precision && this.answers.base_model_precision !== 'no_change') {
                return true;
            }
            for (let i = 1; i <= 4; i++) {
                const value = this.answers[`text_encoder_${i}_precision`];
                if (value && value !== 'no_change') {
                    return true;
                }
            }
            return false;
        },

        // Dataset wizard integration
        async openDatasetWizard(createStandalone = false) {
            console.log('[TRAINING WIZARD] openDatasetWizard called, createStandalone:', createStandalone);

            // Save current step index and answers BEFORE closing the wizard
            const savedStepIndex = this.currentStepIndex;
            const savedAnswers = { ...this.answers };

            // Close training wizard
            this.wizardOpen = false;

            // First, navigate to the datasets tab and wait for HTMX to load the content
            const trainerStore = Alpine.store('trainer');
            console.log('[TRAINING WIZARD] trainerStore found:', !!trainerStore);

            if (trainerStore && typeof trainerStore.activateTab === 'function') {
                console.log('[TRAINING WIZARD] Activating datasets tab...');

                // Wait for HTMX to swap in the tab content
                const htmxSwapPromise = new Promise((resolve) => {
                    const handleSwap = (evt) => {
                        if (evt.detail && evt.detail.target && evt.detail.target.id === 'tab-content') {
                            document.body.removeEventListener('htmx:afterSwap', handleSwap);
                            console.log('[TRAINING WIZARD] HTMX swap completed for tab-content');
                            resolve();
                        }
                    };
                    document.body.addEventListener('htmx:afterSwap', handleSwap);

                    // Also set a timeout in case HTMX swap doesn't happen (tab already loaded)
                    setTimeout(() => {
                        document.body.removeEventListener('htmx:afterSwap', handleSwap);
                        console.log('[TRAINING WIZARD] HTMX swap timeout - tab may already be loaded');
                        resolve();
                    }, 500);
                });

                trainerStore.activateTab('datasets');
                await htmxSwapPromise;
                console.log('[TRAINING WIZARD] Datasets tab activated');
            }

            // Wait for the dataset wizard component to be initialized by Alpine
            const maxAttempts = 30; // 3 seconds max (increased from 2)
            let attempts = 0;
            let datasetWizardEl = null;

            console.log('[TRAINING WIZARD] Starting to poll for dataset wizard component...');

            while (attempts < maxAttempts) {
                datasetWizardEl = document.querySelector('[x-data*="datasetWizardComponent"]');

                // Try to get Alpine component using Alpine's $data utility
                let alpineData = null;
                if (datasetWizardEl) {
                    try {
                        alpineData = Alpine.$data(datasetWizardEl);
                    } catch (e) {
                        // Alpine not initialized yet
                    }
                }

                console.log(`[TRAINING WIZARD] Attempt ${attempts + 1}: element found:`, !!datasetWizardEl, ', has Alpine data:', !!alpineData, ', has openWizard method:', !!(alpineData && typeof alpineData.openWizard === 'function'));

                if (datasetWizardEl && alpineData && typeof alpineData.openWizard === 'function') {
                    // Found and initialized!
                    console.log('[TRAINING WIZARD] Dataset wizard component found and initialized!');
                    break;
                }

                // Wait 100ms before trying again
                await new Promise(resolve => setTimeout(resolve, 100));
                attempts++;
            }

            // Now try to open the dataset wizard
            datasetWizardEl = document.querySelector('[x-data*="datasetWizardComponent"]');
            const datasetWizard = datasetWizardEl ? Alpine.$data(datasetWizardEl) : null;

            if (datasetWizard && typeof datasetWizard.openWizard === 'function') {
                // Set standalone config flag if needed
                if (createStandalone) {
                    datasetWizard.createNewConfig = true;
                }

                // Enable deferred commit mode - dataset wizard will prepare plan but not save
                datasetWizard.deferCommit = true;
                console.log('[TRAINING WIZARD] Enabled defer commit mode in dataset wizard');

                // Open dataset wizard FIRST
                console.log('[TRAINING WIZARD] Opening dataset wizard');
                datasetWizard.openWizard();

                // Wait a tick to ensure wizardOpen is set to true
                await new Promise(resolve => setTimeout(resolve, 50));

                // Verify the wizard actually opened
                if (!datasetWizard.wizardOpen) {
                    console.warn('[TRAINING WIZARD] Dataset wizard failed to open, restoring training wizard');
                    this.currentStepIndex = savedStepIndex;
                    Object.assign(this.answers, savedAnswers);
                    this.wizardOpen = true;
                    window.showToast && window.showToast('Failed to open dataset wizard', 'warning');
                    return;
                }

                // Now set up the watcher - wizard is confirmed open
                const checkWizardClosed = setInterval(() => {
                    if (!datasetWizard.wizardOpen) {
                        clearInterval(checkWizardClosed);
                        console.log('[TRAINING WIZARD] Dataset wizard closed, reopening training wizard');

                        // Capture the dataset plan from the dataset wizard
                        if (datasetWizard.pendingDatasetPlan) {
                            this.pendingDatasetPlan = datasetWizard.pendingDatasetPlan;
                            console.log('[TRAINING WIZARD] Captured dataset plan:', this.pendingDatasetPlan);
                        }

                        // Mark dataset as configured
                        this.datasetConfigured = true;

                        // Reopen training wizard after a short delay, preserving state
                        setTimeout(() => {
                            // Restore answers (in case they were cleared)
                            Object.assign(this.answers, savedAnswers);
                            // Restore step index
                            this.currentStepIndex = savedStepIndex;
                            // Reopen wizard
                            this.wizardOpen = true;

                            console.log('[TRAINING WIZARD] Reopened at step', this.currentStepIndex, 'with preserved answers');
                        }, 300);
                    }
                }, 200);
            } else {
                console.warn('[TRAINING WIZARD] Dataset wizard component not found after', attempts, 'attempts');
                console.warn('[TRAINING WIZARD] datasetWizardEl:', datasetWizardEl);
                console.warn('[TRAINING WIZARD] datasetWizard:', datasetWizard);

                // Restore training wizard since dataset wizard failed to load
                this.currentStepIndex = savedStepIndex;
                Object.assign(this.answers, savedAnswers);
                this.wizardOpen = true;
                window.showToast && window.showToast('Dataset wizard not available', 'warning');
            }
        }
    };
}

// Export to window
window.trainingWizardComponent = trainingWizardComponent;

// Export for module systems
if (typeof module !== 'undefined' && module.exports) {
    module.exports = { trainingWizardComponent };
}

console.log('[TRAINING WIZARD] Component loaded');
