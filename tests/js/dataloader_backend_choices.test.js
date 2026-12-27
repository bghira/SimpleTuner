require('../../simpletuner/static/js/dataloader-section-component.js');

describe('Dataset backend changes', () => {
    let editor;

    beforeEach(() => {
        editor = window.dataloaderSectionComponent();
        editor.markAsUnsaved = jest.fn();
    });

    test('isolates settings by backend and restores unsaved Parquet settings on return', () => {
        const row = {
            dataset_type: 'image', type: 'local', _backend: 'webshart',
            caption_strategy: 'webshart', metadata_backend: 'webshart',
            source: 's3://images/data', webshart: {format: 'parquet', shard_cache_gb: 0},
            aws_session_token: 'draft-token', _connectionStatus: 'success', _connectionRevision: 1,
        };

        editor.reconcileDatasetChoices(row);
        expect(row).toMatchObject({
            caption_strategy: 'textfile', metadata_backend: 'discovery',
            _connectionRevision: 2, _connectionStatus: null,
        });
        for (const key of ['source', 'webshart', 'aws_session_token']) {
            expect(row).not.toHaveProperty(key);
        }

        row.type = 'huggingface';
        editor.reconcileDatasetChoices(row);
        expect(row).toMatchObject({ caption_strategy: 'huggingface', metadata_backend: 'huggingface' });
        row.type = 'webshart';
        editor.reconcileDatasetChoices(row);
        expect(row).toMatchObject({
            caption_strategy: 'webshart', metadata_backend: 'webshart',
            source: 's3://images/data', webshart: {format: 'parquet', shard_cache_gb: 0},
            aws_session_token: 'draft-token',
        });
    });

    test('text previews describe referenced inputs without exposing paths', () => {
        expect(editor.recordInputs({images: 0, videos: 0})).toBe('Text only');
        expect(editor.recordInputs({images: 2, videos: 1, tool_calls: 1})).toBe('2 images · 1 video · 1 tool call');
        expect(editor.recordInputs({images: 0, videos: 2})).toBe('2 videos');
    });

    test.each(['text', 'decision'])('%s records only expose local storage, sampling and scheduling', kind => {
        const row = {dataset_type: kind, type: 'aws', _backend: 'aws', aws_bucket_name: 'images'};
        editor.onDatasetTypeChange(row);
        expect(row.type).toBe('local');
        expect(row).not.toHaveProperty('aws_bucket_name');
        expect(editor.availableDatasetSections(row).map(section => section.id)).toEqual(['storage', 'sampling', 'scheduling']);
    });

    test('switching to video leaves WebShart and keeps a compatible instance prompt', () => {
        const row = {
            dataset_type: 'video', type: 'webshart', _backend: 'webshart',
            caption_strategy: 'instanceprompt', metadata_backend: 'webshart',
        };
        editor.onDatasetTypeChange(row);
        expect(row).toMatchObject({type: 'local', caption_strategy: 'instanceprompt', metadata_backend: 'discovery'});
        expect(editor.markAsUnsaved).toHaveBeenCalledTimes(1);
    });
});
