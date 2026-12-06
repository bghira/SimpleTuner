/**
 * Tests for the training configuration wizard component.
 */

const { trainingWizardComponent } = require('../../simpletuner/static/js/training-wizard.js');
const OptimizerPresets = require('../../simpletuner/static/js/optimizer-presets.js');

describe('trainingWizardComponent step titles', () => {
    let component;

    beforeEach(() => {
        component = trainingWizardComponent();
    });

    test('numbered static step titles are unique and sequential', () => {
        const numberedTitles = component.steps
            .map((step) => step.title.match(/Step (\d+):/))
            .filter(Boolean)
            .map((match) => Number(match[1]));

        expect(numberedTitles).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    });

    test('currentStepTitle follows visible step order when optional variant step is hidden', () => {
        component.answers.model_family = 'sdxl';
        component.answers.model_flavour = null;

        const visibleIds = component.visibleSteps.map((step) => step.id);
        expect(visibleIds).not.toContain('model-flavour');

        component.currentStepIndex = visibleIds.indexOf('publishing');

        expect(component.currentStepTitle).toBe('Training Configuration Wizard - Step 5: Publishing');
    });

    test('currentStepTitle follows visible step order when optional variant step is visible', () => {
        component.answers.model_family = 'flux';
        component.answers.model_flavour = 'dev';
        component.modelFlavours = ['dev', 'schnell'];

        const visibleIds = component.visibleSteps.map((step) => step.id);
        expect(visibleIds).toContain('model-flavour');

        component.currentStepIndex = visibleIds.indexOf('publishing');

        expect(component.currentStepTitle).toBe('Training Configuration Wizard - Step 6: Publishing');
    });
});

describe('trainingWizardComponent optimizer presets', () => {
    let component;

    beforeEach(() => {
        component = trainingWizardComponent();
        component.optimizerChoices = [
            { value: 'adamw_bf16', label: 'adamw_bf16' },
            { value: 'optimi-lion', label: 'optimi-lion' },
        ];
    });

    test('uses shared optimizer preset display values', () => {
        component.answers.model_type = 'lora';

        expect(component.getOptimizerPresetCards()).toEqual(OptimizerPresets.getDisplayPresets('lora'));
    });

    test('applies shared optimizer preset values without advancing by itself', () => {
        component.answers.model_type = 'full';

        const applied = component.applyOptimizerPreset('aggressive');

        expect(applied).toBe(true);
        expect(component.selectedPreset).toBe('aggressive');
        expect(component.answers.learning_rate).toBe(1e-5);
        expect(component.answers.optimizer).toBe('optimi-lion');
        expect(component.answers.train_batch_size).toBe(2);
        expect(component.answers.gradient_accumulation_steps).toBe(1);
    });
});

describe('training wizard agent handoff', () => {
    test('a fresh handoff says where I am without including default answers', () => {
        const { source, message } = trainingWizardComponent().buildAgentHandoff();
        expect(source).toBe('training-wizard');
        expect(message).toContain('Step 1: Model Family');
        expect(message).not.toMatch(/My selections|lora|checkpoint_step_interval|int8/);
    });

    test('includes only explicitly chosen settings and step progress', async () => {
        const wizard = trainingWizardComponent();
        wizard.loadModelFlavours = jest.fn();
        wizard.loadQuantizationOptions = jest.fn();
        wizard.loadMemoryPresets = jest.fn();
        wizard.updateDeepSpeedConfig = jest.fn();
        await wizard.selectAnswer('model_family', 'sdxl');
        await wizard.selectAnswer('push_to_hub', false);
        wizard.answers.hub_model_id = 'unused/repository';
        wizard.recordHandoffAnswer('hub_model_id');
        wizard.answers.max_train_steps = '250';
        wizard.answers.training_length_mode = 'steps';
        wizard.recordHandoffAnswer('max_train_steps');
        wizard.answers.deepspeed_offload_path = '/private/local/path';
        wizard.handoffSteps = { 'model-family': 'completed', 'memory-optimization': 'skipped' };

        const { message } = wizard.buildAgentHandoff('my-project');
        expect(message).toContain('Environment: "my-project"');
        expect(message).toContain('Steps I continued through: Model');
        expect(message).toContain('Steps I skipped: Memory');
        expect(message).toContain('model_family: "sdxl"');
        expect(message).toContain('push_to_hub: false');
        expect(message).toContain('max_train_steps: "250"');
        expect(message).not.toMatch(/unused\/repository|num_train_epochs|private\/local\/path/);
    });

    test('only pauses after handoff succeeds and resumes at the same step', async () => {
        const wizard = trainingWizardComponent();
        wizard.currentStepIndex = 2;
        wizard.wizardOpen = true;
        const handoffFromWizard = jest.fn().mockReturnValueOnce(false).mockReturnValueOnce(true);
        const previousStore = Alpine.store;
        Alpine.store = name =>
            name === 'agentChat' ? { handoffFromWizard } : { activeEnvironment: 'training' };

        try {
            wizard.sendToAgent();
            expect(wizard.wizardOpen).toBe(true);

            wizard.sendToAgent();
            expect(wizard.wizardOpen).toBe(false);

            await wizard.openWizard();
            expect(wizard.wizardOpen).toBe(true);
            expect(wizard.currentStepIndex).toBe(2);
        } finally {
            Alpine.store = previousStore;
        }
    });
});

describe('training wizard handoff data limits', () => {
    test('transfers only safe path metadata for staged datasets and DeepSpeed', () => {
        const wizard = trainingWizardComponent();
        Object.assign(wizard.answers, {
            model_type: 'full',
            full_training_strategy: 'deepspeed',
            deepspeed_preset: 'stage3',
            deepspeed_offload_param: 'nvme',
            deepspeed_offload_path: '/mnt/nvme/work',
            deepspeed_config: JSON.stringify({ deepspeed_config_file: 'configs/deepspeed.json', secret: 'never-share' }),
        });
        wizard.recordHandoffAnswer('deepspeed_offload_path');
        wizard.recordHandoffAnswer('deepspeed_config');
        wizard.pendingDatasetPlan = [
            { id: 'train', type: 'local', dataset_type: 'image', resolution: 1024, instance_data_dir: '~/training/cats' },
            { id: 'remote', type: 'aws', instance_data_dir: 'bucket/folder', aws_access_key_id: 'never-share' },
            { id: 'external', type: 'local', instance_data_dir: 'https://host/test?X-Amz-Signature=never-share' },
        ];

        const { message } = wizard.buildAgentHandoff('cats');
        expect(message).toContain('id="train", backend="local", type="image", resolution=1024, local_folder="~/training/cats"');
        expect(message).toContain('id="remote", backend="aws"');
        expect(message).toContain('DeepSpeed configuration file: "configs/deepspeed.json"');
        expect(message).toContain('DeepSpeed NVMe offload path: "/mnt/nvme/work"');
        expect(message).not.toMatch(/never-share|bucket\/folder|X-Amz-Signature/);
    });

    test('large handoffs preserve core choices and the request to confirm missing details', () => {
        const wizard = trainingWizardComponent();
        wizard.answers.model_family = 'flux';
        wizard.recordHandoffAnswer('model_family');
        wizard.pendingDatasetPlan = Array.from({ length: 90 }, (_, index) => ({
            id: `train-${index}`,
            type: 'local',
            dataset_type: 'image',
            resolution: 1024,
            instance_data_dir: '/mnt/data/somewhere/with/an/unusually/long/directory/name',
        }));

        const { message } = wizard.buildAgentHandoff('cats');
        expect(message.length).toBeLessThanOrEqual(4000);
        expect(message).toContain('model_family: "flux"');
        expect(message).toContain('id="train-0"');
        expect(message).toContain('selection(s) did not fit');
        expect(message).toContain('Ask me to confirm any missing details.');
        expect(message).toMatch(/Do not start training yet\.$/);
    });
});
