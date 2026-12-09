require('../../simpletuner/static/js/create-environment-form.js');

describe('onboarding environment handoff', () => {
    test('does not treat automatic selections as user choices', () => {
        const form = window.createEnvironmentFormComponent();
        form.newEnvironment.model_family = 'automatically-selected-model';
        const { source, message } = form.buildOnboardingAgentHandoff([
            { title: 'Choose output location', is_complete: true, value: '/private/output' },
            { title: 'Create Environment', is_complete: false },
        ]);
        expect(source).toBe('onboarding-environment');
        expect(message).toContain('I have not created it yet');
        expect(message).toContain('Choose output location');
        expect(message).not.toMatch(/automatically-selected-model|lora|private\/output|dataset preference/);
    });

    test('shares explicit choices and a selected existing dataset file', () => {
        const form = window.createEnvironmentFormComponent();
        Object.assign(form.newEnvironment, {
            name: 'my-first-run',
            model_family: 'flux',
            description: 'Practice on a small dataset',
            dataloader_path: '/private/configs/dataset.json',
        });
        form.dataloaderConfigs = [{ name: 'my dataset', path: form.newEnvironment.dataloader_path }];
        form.createNewDataloader = false;
        form.selectedDataloaderPath = form.newEnvironment.dataloader_path;
        for (const key of ['model_family', 'example', 'description', 'dataset_config']) {
            form.recordEnvironmentHandoffChoice(key);
        }

        const { message } = form.buildOnboardingAgentHandoff([]);
        expect(message).toContain('environment name: "my-first-run"');
        expect(message).toContain('model family: "flux"');
        expect(message).toContain('bootstrap from example: "start fresh"');
        expect(message).toContain('existing dataset configuration: "my dataset"');
        expect(message).toContain('description: "Practice on a small dataset"');
        expect(message).toContain('existing dataloader configuration file: "/private/configs/dataset.json"');
    });
});

test('includes explicit paths and omits defaults, credentials, and signed URLs', () => {
    const form = window.createEnvironmentFormComponent();
    form.newEnvironment.dataloader_path = 'configs/my-project/dataset.json';
    form.recordEnvironmentHandoffChoice('dataloader_path');
    form.newEnvironment.description = 'Bearer example-private-secret';
    form.recordEnvironmentHandoffChoice('description');
    const steps = [
        { id: 'configs', input_type: 'directory', title: 'Configs directory', value: './configs', is_complete: true },
        { id: 'output', input_type: 'directory', title: 'Output directory', value: '/default/output', is_complete: true },
        { id: 'datasets', input_type: 'directory', title: 'Datasets directory', value: 'https://host/test?X-Amz-Signature=secret', is_complete: true },
    ];

    const { message } = form.buildOnboardingAgentHandoff(steps, { configs: true, datasets: true });
    expect(message).toContain('Configs directory: "./configs"');
    expect(message).toContain('new dataloader configuration file: "configs/my-project/dataset.json"');
    expect(message).not.toMatch(/default\/output|Signature|example-private-secret/);
});
