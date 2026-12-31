require('../../simpletuner/static/js/dataloader-section-component.js');


describe('Dataloader train batch size eligibility', () => {
    let component;

    beforeEach(() => {
        component = window.dataloaderSectionComponent();
        component.markAsUnsaved = jest.fn();
    });

    test.each(['image', 'video', 'audio', 'caption', 'text', 'decision'])(
        'allows independently sampled %s datasets',
        (datasetType) => {
            expect(component.supportsTrainBatchSize({ dataset_type: datasetType })).toBe(true);
        }
    );

    test.each(['conditioning', 'eval', 'text_embeds', 'image_embeds'])(
        'rejects %s datasets',
        (datasetType) => {
            expect(component.supportsTrainBatchSize({ dataset_type: datasetType })).toBe(false);
        }
    );

    test('removes an existing override when the dataset type becomes unsupported', () => {
        const dataset = { dataset_type: 'conditioning', train_batch_size: 4 };

        component.onDatasetTypeChange(dataset);

        expect(dataset).not.toHaveProperty('train_batch_size');
        expect(component.markAsUnsaved).toHaveBeenCalledTimes(1);
    });

    test('preserves an existing override when the dataset type remains supported', () => {
        const dataset = { dataset_type: 'caption', train_batch_size: 4 };

        component.onDatasetTypeChange(dataset);

        expect(dataset.train_batch_size).toBe(4);
        expect(component.markAsUnsaved).toHaveBeenCalledTimes(1);
    });

    test.each(['image', 'video'])('round trips per-resolution batch sizes for %s', (dataset_type) => {
        const dataset = { dataset_type, resolution: [512, 1024], train_batch_size: ['8', 2] };
        const { batchSize } = component;
        batchSize.normalize(dataset);
        expect(dataset.train_batch_size).toEqual([8, 2]);
        expect(batchSize.error(dataset)).toBe('');
        expect(batchSize.hint(dataset)).toBe('512 → 8 · 1024 → 2');
        batchSize.edit(dataset, '4, 1');
        expect(dataset.train_batch_size).toEqual([4, 1]);
        batchSize.edit(dataset, '3');
        expect(dataset.train_batch_size).toBe(3);
        expect(batchSize.error(dataset)).toBe('');
        batchSize.edit(dataset, '');
        expect(dataset).not.toHaveProperty('train_batch_size');
    });

    test.each(['0, 2', '4, ', '2.5, 1', '8, 02', '4, x', '4, 2, 1'])(
        'keeps invalid input editable and blocks saving %s', (input) => {
            const dataset = { dataset_type: 'image', resolution: [512, 1024] };
            component.batchSize.edit(dataset, input);
            expect(Array.isArray(dataset.train_batch_size)).toBe(true);
            expect(component.batchSize.error(dataset)).toBeTruthy();
        }
    );

    test('rechecks the batch list after resolution and dataset type changes', () => {
        const dataset = { dataset_type: 'image', resolution: [512, 768], train_batch_size: [8, 4] };
        dataset.resolution = [512, '512'];
        expect(component.batchSize.error(dataset)).toMatch(/same batch size/);
        dataset.resolution = [512, 768, 1024];
        expect(component.batchSize.error(dataset)).toMatch(/3 sizes for 512, 768, 1024/);
        dataset.resolution = 512;
        expect(component.batchSize.error(dataset)).toMatch(/one batch size/);
        dataset.resolution = [512, 768];
        dataset.dataset_type = 'audio';
        expect(component.batchSize.error(dataset)).toMatch(/one batch size/);
    });
});
