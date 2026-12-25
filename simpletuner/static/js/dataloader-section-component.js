// Alpine component logic for the datasets builder (extracted from trainer_dataloader_section.html)
(() => {
if (window.dataloaderSectionComponent) {
    return;
}
window.r2BucketPicker = () => ({
    jurisdiction: 'default', result: null, busy: false, error: '',
    async load() {
        this.busy = true;
        this.result = null;
        this.error = '';
        const input = this.$refs.r2Token;
        try {
            const response = await fetch('/api/system/remote-access/r2-buckets?jurisdiction=' + this.jurisdiction, {
                method: 'POST', headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({token: input.value || null}),
            });
            const data = await response.json();
            if (response.ok) this.result = data;
            else this.error = data.detail;
        } catch {
            this.error = 'Unable to load R2 buckets.';
        } finally {
            input.value = '';
            this.busy = false;
        }
    },
    choose(dataset, bucket) {
        if (!this.result?.buckets.includes(bucket) || this.datasetConfigReadOnly) return;
        if (dataset.type === 'webshart') {
            const source = dataset.source || dataset.webshart?.source || '';
            const match = source.match(/^s3:\/\/+[^/]+(\/.*)?$/);
            dataset.source = 's3://' + bucket + (match?.[1] || '');
        } else {
            dataset.aws_bucket_name = bucket;
        }
        dataset.aws_endpoint_url = this.result.endpoint;
        dataset.aws_region_name = 'auto';
        this.touchConnectionField(dataset);
    },
});
const CONDITIONING_GENERATOR_TYPES = [
    { value: 'canny', label: 'Canny Edges', description: 'Detect edge maps using the Canny operator.' },
    { value: 'edges', label: 'Edges (OpenCV)', description: 'Generic edge detector (alias for Canny).' },
    { value: 'hed', label: 'HED Edge Detector', description: 'Holistically-Nested Edge Detection network.' },
    { value: 'lineart', label: 'Line Art', description: 'Line art extraction tuned for anime/illustrations.' },
    { value: 'lineart_coarse', label: 'Line Art (Coarse)', description: 'Coarse line art extraction variant.' },
    { value: 'scribble', label: 'Scribble', description: 'Generates scribble-style outlines.' },
    { value: 'depth', label: 'Depth (Automatic)', description: 'Depth map using default depth estimator (alias for MiDaS).' },
    { value: 'depth_midas', label: 'Depth (MiDaS)', description: 'Depth estimation using MiDaS.' },
    { value: 'depth_leres', label: 'Depth (LeReS)', description: 'Depth estimation tuned for outdoor scenes.' },
    { value: 'normal_map', label: 'Normal Map', description: 'Surface normals derived from depth.' },
    { value: 'random_masks', label: 'Random Masks', description: 'Randomly generated masks for inpainting.' },
    { value: 'binary_mask', label: 'Binary Mask', description: 'Binary mask generation for inpainting workflows.' },
    { value: 'inpainting', label: 'Inpainting Mask', description: 'Alias for random mask based generators.' },
    { value: 'jpeg_artifacts', label: 'JPEG Artifacts', description: 'Generates degraded JPEG control inputs.' },
    { value: 'superresolution', label: 'Super Resolution', description: 'Reconstructs high-res conditioning frames.' },
    { value: 'sdr', label: 'SDR Reference', description: 'Generates Rec.709 SDR/reference conditioning images.' },
    { value: 'content_shuffle', label: 'Content Shuffle', description: 'Shuffles image content for texture variations.' },
    { value: 'tile', label: 'Tile / Texture', description: 'Tile-friendly control inputs for seamless textures.' },
    { value: 'rembg', label: 'Foreground Mask (Rembg)', description: 'Foreground/background segmentation using Rembg.' },
    { value: '__custom__', label: 'Other (enter manually)', description: 'Specify a custom generator id.' },
];

const SKIP_DISCOVERY_OPTIONS = [
    {
        value: 'text',
        label: 'Skip text embeds',
        hint: 'Skips discovering new captions or generating updated text embeddings.'
    },
    {
        value: 'vae',
        label: 'Skip VAE cache',
        hint: 'Prevents VAE cache refreshes for new or updated images.'
    },
    {
        value: 'aspect',
        label: 'Skip aspect buckets',
        hint: 'Avoids recalculating aspect buckets; only safe when image dimensions are unchanged.'
    },
    {
        value: 'metadata',
        label: 'Skip metadata discovery',
        hint: 'Disables general file discovery. Use only when the dataset contents are frozen.'
    }
];

const TRAIN_BATCH_SIZE_DATASET_TYPES = new Set(['image', 'video', 'audio', 'caption', 'text', 'decision']);

const batchSize = {
    supported(dataset) {
        return typeof dataset?.dataset_type === 'string' && TRAIN_BATCH_SIZE_DATASET_TYPES.has(dataset.dataset_type.toLowerCase());
    },
    perResolution(dataset) {
        return ['image', 'video'].includes(dataset.dataset_type) && Array.isArray(dataset.resolution);
    },
    normalize(dataset) {
        const raw = dataset.train_batch_size;
        if (!this.supported(dataset) || raw == null || raw === '') {
            delete dataset.train_batch_size;
            return;
        }
        const integer = value => typeof value === 'string' && /^[1-9]\d*$/.test(value) ? Number(value) : value;
        dataset.train_batch_size = Array.isArray(raw) ? raw.map(integer) : integer(raw);
    },
    edit(dataset, text) {
        const values = text.split(',').map(value => value.trim());
        dataset.train_batch_size = values.length === 1 ? values[0] : values;
        this.normalize(dataset);
    },
    error(dataset) {
        const sizes = dataset.train_batch_size;
        if (sizes == null || dataset.disabled || dataset.disable) return '';
        const values = Array.isArray(sizes) ? sizes : [sizes];
        if (!values.length || values.some(n => !Number.isSafeInteger(n) || n < 1)) {
            return 'Enter positive whole numbers for batch size.';
        }
        if (!Array.isArray(sizes)) return '';
        if (!this.perResolution(dataset)) return 'Use one batch size for this dataset or clear the field.';
        if (sizes.length !== dataset.resolution.length) {
            return `Enter one shared batch size or ${dataset.resolution.length} sizes for ${dataset.resolution.join(', ')}.`;
        }
        const seen = new Map();
        for (const [i, resolution] of dataset.resolution.entries()) {
            const key = Number(resolution);
            if (seen.has(key) && seen.get(key) !== sizes[i]) return `Use the same batch size for each occurrence of ${resolution}.`;
            seen.set(key, sizes[i]);
        }
        return '';
    },
    hint(dataset) {
        if (!this.perResolution(dataset)) return 'Leave blank to use the global batch size.';
        const sizes = dataset.train_batch_size;
        if (Array.isArray(sizes) && sizes.length === dataset.resolution.length) {
            return dataset.resolution.map((resolution, i) => resolution + ' → ' + sizes[i]).join(' · ');
        }
        return 'Use one size for all or enter comma-separated sizes for ' + dataset.resolution.join(', ') + ' in order.';
    },
};
window.datasetBatchSize = batchSize;

window.CONDITIONING_GENERATOR_TYPES = window.CONDITIONING_GENERATOR_TYPES || CONDITIONING_GENERATOR_TYPES;

const DATASET_COLLAPSE_SECTION_MAP = {
    card: '_collapsed',
    basic: '_showBasicSection',
    sizing: '_showSizing',
    cropping: '_showCropping',
    storage: '_showStorage',
    captions: '_showCaptions',
    video: '_showVideoSettings',
    conditioning: '_showConditioning',
    grounding: '_showGrounding',
    advanced: '_showAdvanced'
};

const COLLAPSED_SECTIONS_ENDPOINT = '/api/webui/ui-state/collapsed-sections/datasets';

let _datasetKeyCounter = 0;

function dataloaderSectionComponent() {
    return {
    storeReady: false,
    _storeReadyHandled: false,
    dangerMode: false,
    _trainerCache: null,
    _captionFilterCache: null,
    _captionFilterCacheTime: 0,
    _collapsedState: {},
    _collapseStateLoaded: false,
    _collapseStateLoading: false,
    _collapseSaveTimeout: null,

    // View mode: 'list' or 'cards'
    viewMode: (() => {
        try {
            return localStorage.getItem('datasetBuilderViewMode') || 'list';
        } catch (e) {
            return 'list';
        }
    })(),

    // Dataset search
    datasetSearchQuery: '',

    // Modal state for card view
    editingDataset: null,


    init() {
        window.dataloaderSectionComponentInstance = this;
        if (window.__pendingGeneratorSync) {
            this.syncGeneratorSelectionsForAll();
            delete window.__pendingGeneratorSync;
        }
        this.dangerMode = this.computeDangerModeEnabled();

        if (!this._dangerModeHandler) {
            this._dangerModeHandler = (event) => {
                if (event && typeof event.detail?.enabled !== 'undefined') {
                    this.dangerMode = !!event.detail.enabled;
                } else {
                    this.dangerMode = this.computeDangerModeEnabled();
                }
            };
            window.addEventListener('trainer-danger-mode-changed', this._dangerModeHandler);
        }

        if (Alpine.store('trainer')) {
            this.onStoreReady();
        }
    },

    onStoreReady() {
        if (this._storeReadyHandled) {
            return;
        }
        this._storeReadyHandled = true;
        this.storeReady = true;
        if (Array.isArray(this.datasets)) {
            this.datasets.forEach((dataset) => this.ensureDatasetRuntimeState(dataset));
        }
        this.ensureCaptionFiltersLoaded();
        this.syncCaptionFilterSelections();
        this.syncGeneratorSelectionsForAll();
        this.dangerMode = this.computeDangerModeEnabled();
        if (!this._collapseStateLoaded && !this._collapseStateLoading) {
            this.loadCollapsedState();
        } else if (this._collapseStateLoaded) {
            this.applyCollapsedStateAll();
        }
    },

    get showDocLinks() {
        return window.webuiDefaults?.show_documentation_links !== false;
    },

    get trainer() {
        if (!this._trainerCache) {
            this._trainerCache = Alpine.store('trainer') || {};
        }
        return this._trainerCache;
    },
    get dataLoaderMode() {
        return this.datasetConfigReadOnly ? 'builder' : (this.trainer.dataLoaderMode || 'builder');
    },
    get datasets() {
        return this.trainer.datasets || [];
    },
    resolutionSummary(dataset) {
        const value = dataset.resolution;
        if (Array.isArray(value) && value.length > 2) return value.length + ' resolutions';
        const unit = dataset.resolution_type === 'area' ? 'MP' : dataset.resolution_type === 'pixel_area' ? 'area' : 'px';
        return (Array.isArray(value) ? value.join(', ') : value || '—') + ' ' + unit;
    },
    datasetStorage(dataset) {
        if (dataset.dataset_type === 'text_embeds' && this.normalizeBoolean(dataset.text_cache_encode_only)) {
            return {
                icon: 'fa-bolt',
                label: 'Online encoding',
                title: 'Text embeddings are encoded for each batch without using the cache',
            };
        }
        if (dataset.type === 'webshart') {
            const source = dataset.source ?? dataset.webshart?.source ?? '';
            return { icon: 'fa-folder-open', label: source, title: source };
        }
        const embeds = ['text_embeds', 'image_embeds'].includes(dataset.dataset_type);
        const path = (embeds ? dataset.cache_dir : dataset.type === 'aws' ? dataset.aws_bucket_name
            : dataset.type === 'huggingface' ? dataset.dataset_name : dataset.type === 'csv' ? dataset.csv_file
            : dataset.instance_data_dir) || '';
        return { icon: embeds ? 'fa-database' : 'fa-folder-open', label: path.split('/').slice(-2).join('/'), title: path };
    },
    get datasetConfigReadOnly() {
        return this.trainer.datasetConfigReadOnly || false;
    },
    get datasetsLoading() {
        return this.trainer.datasetsLoading || false;
    },
    get dataLoaderJson() {
        return this.trainer.dataLoaderJson || '';
    },
    set dataLoaderJson(value) {
        const trainer = Alpine.store('trainer');
        if (trainer) {
            trainer.dataLoaderJson = value;
            trainer.datasetJsonError = '';
            this.markAsUnsaved();
        }
    },
    get hasUnsavedChanges() {
        return this.trainer.hasUnsavedChanges || false;
    },
    get loadValidationErrors() {
        return (this.trainer.loadValidationErrors || []).filter(issue => {
            if (!issue.field.endsWith('.train_batch_size')) return true;
            const dataset = this.datasetForIssue(issue.field);
            return dataset && batchSize.error(dataset);
        });
    },
    get modelContext() {
        const trainer = Alpine.store('trainer');
        if (!trainer) {
            return {};
        }
        return trainer.modelContext || (typeof trainer.defaultModelContext === 'function' ? trainer.defaultModelContext() : {});
    },
    get conditioningFeaturesActive() {
        const context = this.modelContext || {};
        return Boolean(
            context.controlnetEnabled
            || context.requiresConditioningDataset
            || context.supportsConditioningDataset
            || context.supportsConditioningGenerators
        );
    },
    get conditioningSupported() {
        return this.conditioningFeaturesActive;
    },
    get conditioningRequired() {
        return Boolean(this.modelContext.requiresConditioningDataset);
    },
    get isVideoModel() {
        const context = this.modelContext || {};
        return this.normalizeBoolean(context.isVideoModel) || this.normalizeBoolean(context.supportsVideo);
    },
    isRecordDataset(dataset) {
        return ['text', 'decision'].includes(dataset.dataset_type);
    },
    recordInputs({images, videos, tool_calls}) {
        const parts = [];
        if (images) parts.push(images + (images === 1 ? ' image' : ' images'));
        if (videos) parts.push(videos + (videos === 1 ? ' video' : ' videos'));
        if (tool_calls) parts.push(tool_calls + (tool_calls === 1 ? ' tool call' : ' tool calls'));
        return parts.join(' · ') || 'Text only';
    },
    async previewRecord(dataset) {
        const path = dataset.instance_data_dir;
        const kind = dataset.dataset_type;
        const file = dataset.record_file || '';
        const current = () => dataset.instance_data_dir === path && dataset.dataset_type === kind && (dataset.record_file || '') === file;
        dataset._preview = null;
        dataset._previewError = '';
        dataset._previewPending = true;
        try {
            const response = await fetch('/api/datasets/record-preview?' + new URLSearchParams({path, kind, record_file: file}));
            const result = await response.json();
            if (!response.ok) throw new Error(result.detail || 'Could not read the first record.');
            if (current()) dataset._preview = result;
        } catch (error) {
            if (current()) dataset._previewError = error.message;
        } finally {
            dataset._previewPending = false;
        }
    },
    get isAudioModel() {
        const trainer = Alpine.store('trainer');
        if (!trainer) return false;
        // Try modelContext first
        if (trainer.modelContext && trainer.modelContext.isAudioModel) {
            return true;
        }
        // Fallback to config values similar to the wizard logic
        const config = trainer.configValues || {};
        const family = (
            config['model_family'] ||
            config['--model_family'] ||
            ''
        ).toString().toLowerCase();
        return family === 'ace_step';
    },
    get supportsAudioInputs() {
        // Check if the model supports audio inputs (for video models that can use audio conditioning)
        const context = this.modelContext || {};
        const capabilities = context.capabilities || {};
        return this.normalizeBoolean(capabilities.supports_audio_inputs) ||
               this.normalizeBoolean(context.supportsAudioInputs);
    },
    get requiresS2VDatasets() {
        // Check if the model requires S2V (sound-to-video) datasets
        const context = this.modelContext || {};
        const capabilities = context.capabilities || {};
        return this.normalizeBoolean(capabilities.requires_s2v_datasets) ||
               this.normalizeBoolean(context.requiresS2VDatasets);
    },
    get requiresStrictI2VDatasets() {
        const context = this.modelContext || {};
        const active = this.normalizeBoolean(context.strictI2VActive);
        if (active) {
            console.debug('[DatasetBuilder] strict I2V active for current model flavour', context);
        }
        return active;
    },
    get requiresConditioningImageEmbeds() {
        const context = this.modelContext || {};
        // Check if model capabilities indicate conditioning image embeds are needed
        // This is true for Wan I2V models and Qwen Edit models
        const capabilities = context.capabilities || {};
        return this.normalizeBoolean(capabilities.requires_conditioning_image_embeds) ||
               this.normalizeBoolean(context.requiresConditioningImageEmbeds) ||
               this.normalizeBoolean(context.strictI2VActive);
    },
    get imageDatasetCount() {
        if (!Array.isArray(this.datasets)) {
            return 0;
        }
        return this.datasets.filter((dataset) => {
            if (!dataset || typeof dataset !== 'object') {
                return false;
            }
            const type = typeof dataset.dataset_type === 'string' ? dataset.dataset_type.toLowerCase() : '';
            if (type !== 'image') {
                return false;
            }
            return !dataset.disabled;
        }).length;
    },
    get videoDatasetCount() {
        if (!Array.isArray(this.datasets)) {
            return 0;
        }
        return this.datasets.filter((dataset) => {
            if (!dataset || typeof dataset !== 'object') {
                return false;
            }
            const type = typeof dataset.dataset_type === 'string' ? dataset.dataset_type.toLowerCase() : '';
            if (type !== 'video') {
                return false;
            }
            return !dataset.disabled;
        }).length;
    },
    get conditioningDatasetType() {
        return this.modelContext.conditioningDatasetType || 'conditioning';
    },
    get availableGeneratorTypes() {
        return CONDITIONING_GENERATOR_TYPES;
    },
    get captionFilterOptions() {
        const now = Date.now();
        if (this._captionFilterCache && (now - this._captionFilterCacheTime) < 1000) {
            return this._captionFilterCache;
        }

        const trainer = Alpine.store('trainer');
        if (!trainer || !Array.isArray(trainer.captionFilters)) {
            this._captionFilterCache = [];
            this._captionFilterCacheTime = now;
            return [];
        }

        this._captionFilterCache = trainer.captionFilters.map((filter) => {
            if (!filter) {
                return { value: '', label: '', description: '' };
            }
            const value = filter.path || filter.name || '';
            return {
                value,
                name: filter.name || value,
                label: filter.label || filter.name || value,
                description: filter.description || ''
            };
        }).filter((option) => option.value);
        this._captionFilterCacheTime = now;
        return this._captionFilterCache;
    },

    // Filtered datasets for search
    get filteredDatasets() {
        if (Array.isArray(this.datasets)) {
            this.datasets.forEach((dataset) => this.ensureDatasetRuntimeState(dataset));
        }
        if (!this.datasetSearchQuery.trim()) {
            return this.datasets;
        }
        const query = this.datasetSearchQuery.toLowerCase();
        return this.datasets.filter(dataset => {
            if (!dataset || typeof dataset !== 'object') {
                return false;
            }
            return (
                (dataset.id && dataset.id.toLowerCase().includes(query)) ||
                [this.datasetStorage(dataset).title, dataset.cache_dir_vae, dataset.webshart?.cache_dir,
                    dataset.webshart?.metadata_cache_dir, dataset.webshart?.shard_cache_dir]
                    .some(path => path?.toLowerCase().includes(query)) ||
                (dataset.dataset_type && dataset.dataset_type.toLowerCase().includes(query)) ||
                (dataset.type && dataset.type.toLowerCase().includes(query))
            );
        });
    },

    // View mode methods
    setViewMode(mode) {
        this.viewMode = mode;
        try {
            localStorage.setItem('datasetBuilderViewMode', mode);
        } catch (e) {
            console.warn('[DatasetBuilder] Unable to save view mode preference');
        }
    },

    // Search methods
    clearDatasetSearch() {
        this.datasetSearchQuery = '';
    },

    batchSize,
    supportsTrainBatchSize: batchSize.supported,
    isEmbed(dataset) {
        return ['text_embeds', 'image_embeds'].includes(dataset.dataset_type);
    },
    fixedMetadata(dataset) {
        return ['huggingface', 'webshart'].includes(dataset.type);
    },
    shardSampling(dataset) {
        return ['shard_local', 'rank_shard_local'].includes(dataset.webshart?.sampling_policy);
    },
    isS3Source(dataset) {
        return [dataset.source, dataset.metadata].some(path => path?.startsWith('s3://'));
    },
    canRepack(dataset) {
        const source = dataset.source || '';
        return /^[^/:]+\/[^/]+$/.test(source) && dataset.webshart?.shard_cache_gb !== 0;
    },
    duplicateId(dataset) {
        const id = dataset.id?.trim();
        return id && this.datasets.some(other => other._uiKey !== dataset._uiKey && other.id?.trim() === id);
    },
    onDatasetTypeChange(dataset) {
        dataset._editedSections ||= {};
        if (!this.supportsTrainBatchSize(dataset)) delete dataset.train_batch_size;
        if (dataset.dataset_type !== 'audio') delete dataset.data_transforms;
        if (this.isRecordDataset(dataset)) dataset.type = 'local';
        if ((dataset.type === 'webshart' && dataset.dataset_type !== 'image') ||
            (dataset.type === 'memory' && !this.isEmbed(dataset)) ||
            (dataset.type === 'huggingface' && this.isEmbed(dataset)) ||
            (dataset.type === 'csv' && !['image', 'video'].includes(dataset.dataset_type))) {
            dataset.type = 'local';
        }
        this.reconcileDatasetChoices(dataset);
    },
    reconcileDatasetChoices(dataset) {
        const previous = dataset._backend;
        if (previous !== dataset.type) {
            const drafts = dataset._backendDrafts ||= {};
            const keys = ['caption_strategy', 'metadata_backend', 'aws_region_name', 'aws_endpoint_url',
                'aws_access_key_id', 'aws_secret_access_key', 'aws_session_token', 'aws_max_pool_connections',
                'aws_bucket_name', 'aws_data_prefix', 'auth_token', 'huggingface', 'webshart', 'source', 'metadata'];
            drafts[previous] = Object.fromEntries(keys.filter(key => key in dataset).map(key => [key, dataset[key]]));
            const restore = drafts[dataset.type];
            const strategy = dataset.caption_strategy;
            const metadata = dataset.metadata_backend;
            for (const key of keys) delete dataset[key];
            if (restore) Object.assign(dataset, restore);
            else if (!this.isEmbed(dataset)) {
                const fixed = this.fixedMetadata(dataset);
                const common = ['filename', 'textfile', 'jsonl', 'parquet', 'instanceprompt'];
                const useDefault = !common.includes(strategy) || (dataset.type === 'csv' && strategy === 'textfile');
                dataset.caption_strategy = useDefault ? 'textfile' : strategy;
                dataset.metadata_backend = ['json', 'discovery', 'parquet'].includes(metadata) ? metadata : 'discovery';
                if (fixed || dataset.type === 'csv') {
                    if (strategy !== 'instanceprompt') dataset.caption_strategy = dataset.type;
                    dataset.metadata_backend = fixed ? dataset.type : 'discovery';
                }
            }
            dataset._backend = dataset.type;
            dataset._listTab = 'storage';
        }
        if (dataset.type === 'webshart') this.initWebshart(dataset);
        this.touchConnectionField(dataset);
    },
    initWebshart(dataset) {
        dataset.webshart ||= {};
        dataset.webshart.columns ||= {};
        dataset.webshart.format ||= 'tar';
    },
    openDatasetModal(dataset) {
        this.editingDataset = dataset;
    },
    closeDatasetModal() {
        document.querySelector('dialog.dataset-modal[open]')?.close();
        this.editingDataset = null;
    },
    availableDatasetSections(dataset) {
        const type = dataset.dataset_type;
        const web = dataset.type === 'webshart';
        const shard = dataset.webshart || {};
        const sections = [];
        const add = (id, label, icon, summary = '') => sections.push({ id, label, icon, summary });
        add('storage', web ? 'Source & format' : 'Storage', 'database',
            web ? 'WebShart · ' + (shard.format === 'parquet' ? 'Parquet' : 'Tar') : dataset.type);
        if (this.isEmbed(dataset)) return sections;
        if (!this.isRecordDataset(dataset) && type !== 'audio') add('basic', 'Basic', 'sliders-h', [dataset.resolution, dataset.crop ? 'Crop' : 'No crop'].join(' · '));
        if (!this.isRecordDataset(dataset) && type !== 'conditioning') add('captions', web ? 'Captions & mapping' : 'Captions & Metadata', 'comment-alt', dataset.caption_strategy);
        add('sampling', 'Sampling', 'random', 'Batch ' + (dataset.train_batch_size || 'inherited') + ' · ' + (dataset.repeats || 0) + ' repeats');
        if (web) add('filters', 'Filters', 'filter', Object.keys(dataset.filter_func || {}).length + ' limits');
        if (type === 'video') add('video', 'Video', 'film');
        if (['audio', 'video'].includes(type)) add('audio', 'Audio', 'music');
        if (['image', 'video', 'conditioning'].includes(type) && this.shouldShowConditioningSection(dataset)) add('conditioning', 'Conditioning', 'project-diagram', dataset.conditioning_type);
        if (['image', 'video'].includes(type)) add('grounding', 'Grounding', 'crosshairs', dataset.grounding?.enabled ? 'Enabled' : 'Off');
        if (!this.isRecordDataset(dataset)) add('advanced', web ? 'Cache & downloads' : 'Caching', 'database', web
            ? (shard.shard_cache_gb === 0 ? 'Range reads' : (shard.shard_cache_gb ?? 'Default') + ' GiB') + ' · ' + (shard.parallel_downloads ?? 4) + ' parallel' : '');
        add('scheduling', 'Scheduling', 'clock', dataset.start_step ? 'Step ' + dataset.start_step : 'Epoch ' + (dataset.start_epoch || 1));
        return sections;
    },
    getListTab(dataset) {
        const sections = this.availableDatasetSections(dataset);
        return sections.some(section => section.id === dataset._listTab) ? dataset._listTab : sections[0].id;
    },
    setListTab(dataset, tab) {
        dataset._listTab = tab;
    },
    stepEditorTab(event) {
        const buttons = [...event.currentTarget.querySelectorAll('button')];
        const index = buttons.indexOf(event.target);
        const next = {ArrowUp: index - 1, ArrowDown: index + 1, Home: 0, End: buttons.length - 1}[event.key];
        if (next == null) return;
        event.preventDefault();
        const target = buttons[(next + buttons.length) % buttons.length];
        target.click();
        target.focus();
    },
    findDatasetSettings(root, dataset, query) {
        const normalize = value => value.toLowerCase().replace(/[_.-]+/g, ' ').trim();
        const needle = normalize(query);
        if (!needle) return [];
        const sections = this.availableDatasetSections(dataset);
        const results = [];
        for (const control of root.querySelectorAll('[data-section] input, [data-section] select, [data-section] textarea')) {
            const panel = control.closest('[data-section]');
            const section = sections.find(option => option.id === panel.dataset.section);
            if (!section) continue;
            const group = control.closest('[data-setting]');
            const model = control.getAttributeNames().find(attr => attr.startsWith('x-model'));
            const key = group?.dataset.setting || control.getAttribute(model)?.replace(/^editingDataset\./, '') || '';
            const label = (control.labels?.[0]?.firstChild?.textContent?.trim() ||
                control.getAttribute('aria-label') || control.labels?.[0]?.textContent || key).trim().replace(/\s+/g, ' ');
            if (!normalize(label).includes(needle) && !normalize(key).includes(needle)) continue;
            const formatGroup = control.closest('[data-format]');
            const format = formatGroup?.dataset.format;
            const unavailable = format && format !== dataset.webshart?.format;
            let hidden = false;
            for (let node = control; node !== panel; node = node.parentElement) {
                if (node.style.display === 'none' && !(node === formatGroup && unavailable)) hidden = true;
            }
            if (hidden) continue;
            results.push({ label, key, section, control, requires: unavailable ? format : '' });
        }
        return results;
    },
    revealDatasetSetting(root, dataset, match) {
        if (!match) return;
        const target = match.requires ? root.querySelector('.webshart-format') : match.control;
        this.setListTab(dataset, match.requires ? 'storage' : match.section.id);
        requestAnimationFrame(() => {
            if (!target.isConnected) return;
            for (let node = target.parentElement; node && node !== root; node = node.parentElement) {
                if (node.tagName === 'DETAILS') node.open = true;
            }
            target.focus({ preventScroll: true });
            target.scrollIntoView({ block: 'center' });
        });
    },
    labelEditorFields(root, dataset) {
        let index = 0;
        for (const input of root.querySelectorAll('[data-section] input, [data-section] textarea, [data-section] select')) {
            if (input.labels?.length) continue;
            const label = input.closest('.input-group')?.previousElementSibling || input.previousElementSibling;
            if (label?.tagName === 'LABEL' && !label.htmlFor) {
                input.id ||= dataset._uiKey + '-field-' + index++;
                label.htmlFor = input.id;
            }
        }
    },

    ensureCaptionFiltersLoaded() {
        const trainer = Alpine.store('trainer');
        if (trainer && typeof trainer.loadCaptionFilters === 'function') {
            trainer.loadCaptionFilters();
        }
    },
    ensureDatasetRuntimeState(dataset) {
        if (!dataset || typeof dataset !== 'object') {
            return;
        }
        if (!dataset._uiKey) {
            // Always generate a stable unique key independent of dataset.id
            // This prevents key changes when the user edits the dataset ID field
            dataset._uiKey = `ds-${Date.now()}-${_datasetKeyCounter++}`;
        }
        dataset._backend ||= dataset.type;
        if (dataset.type === 'webshart') this.initWebshart(dataset);
        if (dataset._connectionStatus === undefined) {
            dataset._connectionStatus = null;
        }
        if (dataset._connectionMessage === undefined) {
            dataset._connectionMessage = '';
        }
        if (dataset._connectionDetails === undefined) {
            dataset._connectionDetails = null;
        }
        if (dataset._connectionTesting === undefined) {
            dataset._connectionTesting = false;
        }
        if (dataset._awsEndpointVisible === undefined) {
            dataset._awsEndpointVisible = false;
        }
        if (dataset._awsAccessVisible === undefined) {
            dataset._awsAccessVisible = false;
        }
        if (dataset._awsSecretVisible === undefined) {
            dataset._awsSecretVisible = false;
        }
        if (!Array.isArray(dataset._skipDiscovery)) {
            dataset._skipDiscovery = this.parseSkipDiscovery(dataset.skip_file_discovery);
        }
        // Initialize text_embeds and image_embeds to empty string if undefined or null
        // This ensures x-model bindings work correctly in select dropdowns
        if (dataset.text_embeds === undefined || dataset.text_embeds === null) {
            dataset.text_embeds = '';
        }
        if (dataset.image_embeds === undefined || dataset.image_embeds === null) {
            dataset.image_embeds = '';
        }
        if (!Array.isArray(dataset.conditioning)) {
            if (dataset.conditioning && typeof dataset.conditioning === 'object') {
                dataset.conditioning = [dataset.conditioning];
            } else {
                dataset.conditioning = [];
            }
        }
        if (dataset.dataset_type === 'audio' && !Array.isArray(dataset.data_transforms)) {
            if (dataset.data_transforms && typeof dataset.data_transforms === 'object') {
                dataset.data_transforms = [dataset.data_transforms];
            } else {
                dataset.data_transforms = [];
            }
        }
        if (!dataset.grounding || typeof dataset.grounding !== 'object') {
            dataset.grounding = { enabled: false };
        }
        if (!dataset.grounding.auto_detect || typeof dataset.grounding.auto_detect !== 'object') {
            dataset.grounding.auto_detect = { enabled: false, model: 'florence-community/Florence-2-large', labels: '', batch_size: 4 };
        }
        if (dataset._showAdvanced === undefined) {
            dataset._showAdvanced = false;
        }
        if (dataset._showConditioning === undefined) {
            dataset._showConditioning = true;
        }
        if (dataset._collapsed === undefined) {
            dataset._collapsed = !dataset._new && (this.datasets.filter(d => !this.isEmbed(d)).length > 1 ||
                (this.datasets.length > 1 && this.isEmbed(dataset)));
        }
        if (dataset._showBasicSection === undefined) {
            dataset._showBasicSection = true;
        }
        if (dataset._showSizing === undefined) {
            dataset._showSizing = true;
        }
        if (dataset._showCropping === undefined) {
            dataset._showCropping = true;
        }
        if (dataset._showStorage === undefined) {
            dataset._showStorage = true;
        }
        if (dataset._showCaptions === undefined) {
            dataset._showCaptions = true;
        }
        if (dataset._showVideoSettings === undefined) {
            dataset._showVideoSettings = true;
        }
        if (dataset._showGrounding === undefined) {
            dataset._showGrounding = true;
        }
        // Initialize schedule mode based on start_epoch and start_step values
        if (dataset._scheduleMode === undefined) {
            if (dataset.start_step > 0) {
                dataset._scheduleMode = dataset.start_epoch >= 1 ? 'both' : 'step';
            } else if (dataset.start_epoch !== undefined && dataset.start_epoch !== null && dataset.start_epoch > 1) {
                dataset._scheduleMode = 'epoch';
            } else {
                dataset._scheduleMode = 'none';
            }
        }
        // Initialize end schedule mode based on end_epoch and end_step values
        if (dataset._endScheduleMode === undefined) {
            if (dataset.end_step > 0) {
                dataset._endScheduleMode = dataset.end_epoch > 0 ? 'both' : 'step';
            } else if (dataset.end_epoch !== undefined && dataset.end_epoch !== null && dataset.end_epoch > 0) {
                dataset._endScheduleMode = 'epoch';
            } else {
                dataset._endScheduleMode = 'none';
            }
        }
        if (this._collapseStateLoaded) {
            this.applyCollapsedStateToDataset(dataset);
        }
    },
    syncCaptionFilterSelections() {
        if (!Array.isArray(this.datasets)) {
            return;
        }
        const trainer = Alpine.store('trainer');
        const filters = trainer && Array.isArray(trainer.captionFilters) ? trainer.captionFilters : [];
        const canonicalMap = new Map();
        filters.forEach((filter) => {
            if (!filter) {
                return;
            }
            const canonical = filter.path || filter.name || '';
            if (!canonical) {
                return;
            }
            canonicalMap.set(canonical, canonical);
            if (filter.name && filter.name !== canonical) {
                canonicalMap.set(filter.name, canonical);
            }
        });
        this.datasets.forEach((dataset) => {
            if (!dataset) {
                return;
            }
            this.ensureDatasetRuntimeState(dataset);
            if (dataset.dataset_type === 'text_embeds') {
                const current = typeof dataset.caption_filter_list === 'string' ? dataset.caption_filter_list.trim() : '';
                if (!current) {
                    dataset._selectedCaptionFilter = '';
                    return;
                }
                const resolved = trainer && typeof trainer.resolveCaptionFilterValue === 'function'
                    ? trainer.resolveCaptionFilterValue(current)
                    : current;
                const canonical = canonicalMap.get(resolved) || canonicalMap.get(current);
                if (canonical) {
                    dataset.caption_filter_list = canonical;
                    dataset._selectedCaptionFilter = canonical;
                } else {
                    dataset._selectedCaptionFilter = '__custom__';
                }
            } else {
                dataset._selectedCaptionFilter = '';
            }
        });
    },
    syncGeneratorSelectionsForAll() {
        if (!Array.isArray(this.datasets)) {
            return;
        }
        this.datasets.forEach((dataset) => {
            this.ensureDatasetRuntimeState(dataset);
            this.syncGeneratorSelections(dataset);
        });
    },
    supportsConnectionTest(dataset) {
        if (!dataset) return false;
        if (dataset.type === 'webshart') {
            const source = dataset.source || dataset.webshart?.source;
            return typeof source === 'string' && Boolean(source.trim());
        }
        return ['aws', 'csv', 'huggingface'].includes(dataset.type);
    },
    setHuggingFaceMediaColumn(dataset, field, value) {
        if (value) {
            dataset[field] = value;
        } else {
            delete dataset[field];
            if (dataset.huggingface) delete dataset.huggingface[field];
        }
        this.touchConnectionField(dataset);
    },
    datasetForIssue(field) {
        return this.datasets.filter(row => field === row.id || field.startsWith(row.id + '.'))
            .sort((a, b) => b.id.length - a.id.length)[0];
    },
    matchDatasetIssue(editor, dataset, field) {
        const key = field.slice(dataset.id.length + 1);
        return this.findDatasetSettings(editor, dataset, key).find(result => result.key === key);
    },
    groupDatasetIssues(editor, dataset, issues) {
        const grouped = {};
        for (const issue of issues) {
            if (this.datasetForIssue(issue.field) !== dataset) continue;
            const match = this.matchDatasetIssue(editor, dataset, issue.field);
            if (match) (grouped[match.section.id] ||= []).push(issue);
        }
        return grouped;
    },
    locateDatasetIssue(field) {
        const dataset = this.datasetForIssue(field);
        if (!dataset) return;
        this.clearDatasetSearch();
        if (this.viewMode === 'cards') this.openDatasetModal(dataset);
        else this.expandSectionIfCollapsed(dataset, 'card');
        this.$nextTick(() => {
            const editor = document.querySelector('[data-editor-key="' + dataset._uiKey + '"]');
            if (!editor) return;
            const match = this.matchDatasetIssue(editor, dataset, field);
            if (match) this.revealDatasetSetting(editor, dataset, match);
            else editor.scrollIntoView({ block: 'center' });
        });
    },
    touchConnectionField(dataset) {
        if (!dataset) {
            return;
        }
        dataset._connectionRevision = (dataset._connectionRevision || 0) + 1;
        dataset._connectionStatus = null;
        dataset._connectionMessage = '';
        dataset._connectionDetails = null;
        this.markAsUnsaved();
    },
    identityTransferTransform(dataset) {
        if (!dataset || dataset.dataset_type !== 'audio') {
            return null;
        }
        if (!Array.isArray(dataset.data_transforms)) {
            dataset.data_transforms = [];
        }
        let transform = dataset.data_transforms.find((entry) => entry && entry.task === 'identity_transfer');
        if (!transform) {
            transform = {
                task: 'identity_transfer',
                method: 'rvc',
                id: `${dataset.id || 'audio'}_identity_transfer`,
                model: {
                    train_if_missing: true,
                    build_index: true,
                    reuse_from_hub: true,
                    push_to_hub: false,
                    public: false,
                    force_retrain: false,
                    asset_hub_model_id: 'lj1995/VoiceConversionWebUI',
                    model_name: `${dataset.id || 'audio'} RVC voice`,
                    sample_rate: 48000,
                    identity_audio_mode: 'separate',
                    separation_method: 'demucs',
                    training_steps: 1000,
                    batch_size: 4,
                    learning_rate: 0.0001
                },
                conversion: {
                    audio_mode: 'separate_convert_remix',
                    separation_method: 'demucs',
                    timbre_strength: 1.0,
                    retrieval_strength: 0.75
                },
                target: {}
            };
            dataset.data_transforms.push(transform);
        }
        transform.method = transform.method || 'rvc';
        transform.model = transform.model && typeof transform.model === 'object' ? transform.model : {};
        transform.conversion = transform.conversion && typeof transform.conversion === 'object' ? transform.conversion : {};
        transform.target = transform.target && typeof transform.target === 'object' ? transform.target : {};
        if (transform.model.train_if_missing === undefined) transform.model.train_if_missing = true;
        if (transform.model.build_index === undefined) transform.model.build_index = true;
        if (transform.model.reuse_from_hub === undefined) transform.model.reuse_from_hub = true;
        if (transform.model.push_to_hub === undefined) transform.model.push_to_hub = false;
        if (transform.model.public === undefined) transform.model.public = false;
        if (transform.model.force_retrain === undefined) transform.model.force_retrain = false;
        transform.model.asset_hub_model_id = transform.model.asset_hub_model_id || 'lj1995/VoiceConversionWebUI';
        transform.model.model_name = transform.model.model_name || `${dataset.id || 'audio'} RVC voice`;
        if (transform.model.sample_rate === undefined) transform.model.sample_rate = 48000;
        transform.model.identity_audio_mode = transform.model.identity_audio_mode || 'separate';
        if (transform.model.training_steps === undefined) transform.model.training_steps = 1000;
        if (transform.model.batch_size === undefined) transform.model.batch_size = 4;
        if (transform.model.learning_rate === undefined) transform.model.learning_rate = 0.0001;
        transform.conversion.audio_mode = transform.conversion.audio_mode || 'separate_convert_remix';
        transform.conversion.separation_method = transform.conversion.separation_method || 'demucs';
        transform.model.separation_method = transform.model.separation_method || transform.conversion.separation_method;
        if (transform.conversion.timbre_strength === undefined) transform.conversion.timbre_strength = 1.0;
        if (transform.conversion.retrieval_strength === undefined) transform.conversion.retrieval_strength = 0.75;
        return transform;
    },
    identityTransferEnabled(dataset) {
        return !!(
            dataset
            && Array.isArray(dataset.data_transforms)
            && dataset.data_transforms.some((entry) => entry && entry.task === 'identity_transfer')
        );
    },
    setIdentityTransferEnabled(dataset, enabled) {
        if (!dataset) {
            return;
        }
        if (enabled) {
            this.identityTransferTransform(dataset);
        } else if (Array.isArray(dataset.data_transforms)) {
            dataset.data_transforms = dataset.data_transforms.filter((entry) => !(entry && entry.task === 'identity_transfer'));
        }
        this.markAsUnsaved();
    },
    async testDatasetConnection(dataset) {
        const trainer = Alpine.store('trainer');
        if (!dataset || !trainer || typeof trainer.prepareDatasetsForSave !== 'function') {
            window.showToast('Dataset builder not ready for connection test.', 'error');
            return;
        }

        this.ensureDatasetRuntimeState(dataset);
        dataset._connectionTesting = true;
        dataset._connectionRevision = (dataset._connectionRevision || 0) + 1;
        dataset._connectionStatus = null;
        dataset._connectionMessage = '';
        dataset._connectionDetails = null;

        const revision = dataset._connectionRevision;
        try {
            const sanitized = trainer.prepareDatasetsForSave([dataset]);
            if (!Array.isArray(sanitized) || !sanitized[0]) {
                throw new Error('Unable to prepare dataset payload.');
            }
            const payload = {
                dataset: sanitized[0],
                configs_dir: trainer.defaults?.configs_dir || null,
            };
            const response = await fetch('/api/datasets/test-connection', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(payload)
            });
            if (!response.ok) {
                const error = await response.json().catch(() => ({}));
                const message = error?.detail?.message || error?.detail || response.statusText || 'Connection test failed.';
                throw new Error(message);
            }
            const result = await response.json();
            if (dataset._connectionRevision !== revision) return;
            dataset._connectionStatus = 'success';
            dataset._connectionMessage = result.message || 'Connection successful.';
            dataset._connectionDetails = result.details || null;
            window.showToast(dataset._connectionMessage, 'success');
        } catch (error) {
            if (dataset._connectionRevision !== revision) return;
            console.error('Dataset connection test failed:', error);
            dataset._connectionStatus = 'error';
            dataset._connectionMessage = error?.message || 'Connection test failed.';
            dataset._connectionDetails = null;
            window.showToast(dataset._connectionMessage, 'error');
        } finally {
            dataset._connectionTesting = false;
        }
    },
    syncGeneratorSelections(dataset) {
        if (!dataset) {
            return;
        }
        this.ensureDatasetRuntimeState(dataset);
        if (!Array.isArray(dataset.conditioning)) {
            dataset.conditioning = [];
        }
        dataset.conditioning.forEach((generator, index) => {
            if (!generator) {
                dataset.conditioning[index] = {};
                generator = dataset.conditioning[index];
            }
            const type = typeof generator.type === 'string' ? generator.type.trim() : '';
            if (this.isKnownGeneratorType(type)) {
                generator._selectedType = type;
                generator._customType = '';
            } else if (type) {
                generator._selectedType = '__custom__';
                generator._customType = type;
            } else {
                generator._selectedType = '';
                generator._customType = '';
            }
        });
    },
    datasetOptionsForType(dataset, type) {
        const trainer = Alpine.store('trainer');
        if (!trainer || !Array.isArray(trainer.datasets)) {
            return [];
        }
        return trainer.datasets
            .filter((entry) => entry && entry.id && entry.dataset_type === type && entry.id !== dataset?.id)
            .map((entry) => ({
                id: entry.id,
                label: `${entry.id}${entry.dataset_type ? ` (${entry.dataset_type})` : ''}`
            }));
    },
    sourceDatasetOptions(dataset) {
        // For conditioning datasets, list available image/video datasets as potential sources
        const trainer = Alpine.store('trainer');
        if (!trainer || !Array.isArray(trainer.datasets)) {
            return [];
        }
        return trainer.datasets
            .filter((entry) => entry && entry.id && ['image', 'video'].includes(entry.dataset_type) && entry.id !== dataset?.id)
            .map((entry) => ({
                id: entry.id,
                label: `${entry.id} (${entry.dataset_type})`
            }));
    },
    renderDatasetOptions(dataset, type, emptyLabel) {
        const options = this.datasetOptionsForType(dataset, type);
        let html = `<option value="">${emptyLabel}</option>`;
        options.forEach(option => {
            html += `<option value="${this.escapeHtml(option.id)}">${this.escapeHtml(option.label)}</option>`;
        });
        return html;
    },
    shortenPath(path) {
        if (!path) return '';
        return path.split('/').slice(-2).join('/');
    },
    escapeHtml(text) {
        const map = {
            '&': '&amp;',
            '<': '&lt;',
            '>': '&gt;',
            '"': '&quot;',
            "'": '&#039;'
        };
        return String(text).replace(/[&<>"']/g, m => map[m]);
    },
    getGeneratorOption(value) {
        return CONDITIONING_GENERATOR_TYPES.find((option) => option.value === value) || null;
    },
    getGeneratorDescription(value) {
        const option = this.getGeneratorOption(value);
        return option ? option.description || '' : '';
    },
    isKnownGeneratorType(value) {
        if (!value) {
            return false;
        }
        return CONDITIONING_GENERATOR_TYPES.some((option) => option.value === value && option.value !== '__custom__');
    },
    onGeneratorTypeSelect(generator) {
        if (!generator) {
            return;
        }
        const trainer = Alpine.store('trainer');
        if (generator._selectedType === '__custom__') {
            if (!generator._customType) {
                generator.type = '';
            } else {
                generator.type = generator._customType.trim();
            }
        } else {
            generator.type = generator._selectedType || '';
            generator._customType = '';
        }
        if (trainer && typeof trainer.markDatasetsDirty === 'function') {
            trainer.markDatasetsDirty();
        }
    },
    onGeneratorTypeManual(generator) {
        if (!generator) {
            return;
        }
        const trainer = Alpine.store('trainer');
        const value = generator._customType ? generator._customType.trim() : '';
        generator._customType = value;
        generator.type = value;
        generator._selectedType = '__custom__';
        if (trainer && typeof trainer.markDatasetsDirty === 'function') {
            trainer.markDatasetsDirty();
        }
    },
    conditioningOptions(dataset) {
        const trainer = Alpine.store('trainer');
        if (!trainer || !dataset) {
            return [];
        }
        const options = trainer.getConditioningDatasetIds ? trainer.getConditioningDatasetIds(dataset.id) : [];
        const current = Array.isArray(dataset.conditioning_data) ? dataset.conditioning_data : [];
        if (!this.conditioningSupported && dataset.dataset_type !== 'conditioning') {
            return [...new Set(current)];
        }
        return [...new Set([...options, ...current])];
    },
    datasetSafeId(dataset) {
        if (!dataset || !dataset.id) {
            return 'dataset';
        }
        return dataset.id.toString().replace(/[^a-zA-Z0-9_-]/g, '-');
    },
    normalizeBoolean(value) {
        if (value === null || value === undefined) {
            return false;
        }
        if (typeof value === 'boolean') {
            return value;
        }
        if (typeof value === 'number') {
            return value !== 0;
        }
        if (typeof value === 'string') {
            const normalized = value.trim().toLowerCase();
            if (!normalized) {
                return false;
            }
            if (['true', '1', 'yes', 'on'].includes(normalized)) {
                return true;
            }
            if (['false', '0', 'no', 'off'].includes(normalized)) {
                return false;
            }
        }
        return Boolean(value);
    },
    shouldShowConditioningSection(dataset) {
        if (!dataset) {
            return false;
        }
        const type = dataset.dataset_type;
        const hasLinks = Array.isArray(dataset.conditioning_data) && dataset.conditioning_data.length > 0;
        const hasGenerators = Array.isArray(dataset.conditioning) && dataset.conditioning.length > 0;
        const featuresActive = this.conditioningSupported;

        if (!featuresActive && type !== 'conditioning' && !hasLinks && !hasGenerators) {
            return false;
        }

        if (type === 'conditioning') {
            return true;
        }

        if (type === 'image' || type === 'video') {
            return featuresActive || hasLinks || hasGenerators;
        }

        return hasLinks || hasGenerators;
    },
    collapseSectionKey(dataset, section) {
        if (!dataset || !dataset.id) {
            return null;
        }
        return `${dataset.id}::${section}`;
    },
    sectionAvailable(dataset, section) {
        if (!dataset) {
            return false;
        }
        switch (section) {
            case 'sizing':
            case 'cropping':
                return dataset.dataset_type !== 'text_embeds' && dataset.dataset_type !== 'image_embeds';
            case 'captions':
                return !['text_embeds', 'image_embeds'].includes(dataset.dataset_type);
            case 'video':
                return dataset.dataset_type === 'video';
            case 'conditioning':
                return this.shouldShowConditioningSection(dataset);
            default:
                return true;
        }
    },
    sectionIsCollapsed(dataset, section) {
        if (!dataset) {
            return false;
        }
        if (section === 'card') {
            return !!dataset._collapsed;
        }
        const prop = DATASET_COLLAPSE_SECTION_MAP[section];
        if (!prop) {
            return false;
        }
        const value = dataset[prop];
        if (prop.startsWith('_show')) {
            if (typeof value === 'boolean') {
                return !value;
            }
            return false;
        }
        return !value;
    },
    sectionIsExpanded(dataset, section) {
        return !this.sectionIsCollapsed(dataset, section);
    },
    setSectionCollapsed(dataset, section, collapsed, options = {}) {
        if (!dataset) {
            return;
        }
        const prop = DATASET_COLLAPSE_SECTION_MAP[section];
        if (!prop) {
            return;
        }
        const shouldCollapse = !!collapsed;
        if (section === 'card') {
            dataset._collapsed = shouldCollapse;
        } else if (prop.startsWith('_show')) {
            dataset[prop] = !shouldCollapse;
        } else {
            dataset[prop] = !shouldCollapse;
        }

        if (!this._collapsedState) {
            this._collapsedState = {};
        }

        const key = this.collapseSectionKey(dataset, section);
        if (key) {
            if (this.sectionAvailable(dataset, section)) {
                this._collapsedState[key] = shouldCollapse;
            } else {
                delete this._collapsedState[key];
            }
        }

        if (!options.silent && this._collapseStateLoaded) {
            this.queueCollapsedStateSave();
        }
    },
    toggleSectionCollapsed(dataset, section) {
        const collapsed = this.sectionIsCollapsed(dataset, section);
        this.setSectionCollapsed(dataset, section, !collapsed);
    },
    expandSectionIfCollapsed(dataset, section) {
        // Expand a section if it's currently collapsed (useful for clickable error links)
        if (this.sectionIsCollapsed(dataset, section)) {
            this.setSectionCollapsed(dataset, section, false);
        }
    },
    collectCollapsedState() {
        const state = {};
        if (!Array.isArray(this.datasets)) {
            return state;
        }
        this.datasets.forEach((dataset) => {
            if (!dataset || !dataset.id) {
                return;
            }
            Object.keys(DATASET_COLLAPSE_SECTION_MAP).forEach((section) => {
                if (!this.sectionAvailable(dataset, section)) {
                    return;
                }
                const key = this.collapseSectionKey(dataset, section);
                if (key) {
                    state[key] = this.sectionIsCollapsed(dataset, section);
                }
            });
        });
        return state;
    },
    queueCollapsedStateSave() {
        if (!this._collapseStateLoaded) {
            return;
        }
        if (this._collapseSaveTimeout) {
            clearTimeout(this._collapseSaveTimeout);
        }
        this._collapseSaveTimeout = setTimeout(() => {
            this.saveCollapsedState();
        }, 200);
    },
    async saveCollapsedState() {
        if (!this._collapseStateLoaded) {
            return;
        }
        const sections = this.collectCollapsedState();
        try {
            await fetch(COLLAPSED_SECTIONS_ENDPOINT, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ sections })
            });
            this._collapsedState = { ...sections };
        } catch (error) {
            console.warn('[DatasetBuilder] Failed to save collapsed state', error);
        }
        if (this._collapseSaveTimeout) {
            clearTimeout(this._collapseSaveTimeout);
            this._collapseSaveTimeout = null;
        }
    },
    async loadCollapsedState() {
        if (this._collapseStateLoading) {
            return;
        }
        this._collapseStateLoading = true;
        try {
            const response = await fetch(COLLAPSED_SECTIONS_ENDPOINT);
            if (response.ok) {
                const data = await response.json();
                if (data && typeof data === 'object') {
                    this._collapsedState = data;
                } else {
                    this._collapsedState = {};
                }
            } else {
                this._collapsedState = {};
            }
        } catch (error) {
            console.warn('[DatasetBuilder] Failed to load collapsed state', error);
            this._collapsedState = {};
        }
        this._collapseStateLoading = false;
        this._collapseStateLoaded = true;
        this.applyCollapsedStateAll();
    },
    applyCollapsedStateAll() {
        if (!Array.isArray(this.datasets)) {
            return;
        }
        this.datasets.forEach((dataset) => this.applyCollapsedStateToDataset(dataset));
    },
    applyCollapsedStateToDataset(dataset) {
        if (!dataset || !dataset.id || !this._collapsedState) {
            return;
        }
        Object.keys(DATASET_COLLAPSE_SECTION_MAP).forEach((section) => {
            if (!this.sectionAvailable(dataset, section)) {
                return;
            }
            const key = this.collapseSectionKey(dataset, section);
            if (!key || !(key in this._collapsedState)) {
                return;
            }
            this.setSectionCollapsed(dataset, section, !!this._collapsedState[key], { silent: true });
        });
    },
    onConditioningDataChange(dataset, event) {
        const trainer = Alpine.store('trainer');
        if (event && event.target && event.target.options) {
            const selected = Array.from(event.target.options)
                .filter((option) => option.selected)
                .map((option) => option.value)
                .filter((value) => typeof value === 'string' && value.trim() !== '')
                .map((value) => value.trim());
            dataset.conditioning_data = selected;
        }
        if (trainer && typeof trainer.markDatasetsDirty === 'function') {
            trainer.markDatasetsDirty();
        }
    },
    addConditioningGenerator(dataset) {
        const trainer = Alpine.store('trainer');
        if (!trainer || typeof trainer.addConditioningGenerator !== 'function') {
            window.showToast('Conditioning tools not ready. Please wait and try again.', 'error');
            return;
        }
        trainer.addConditioningGenerator(dataset);
        this.syncGeneratorSelections(dataset);
    },
    removeConditioningGenerator(dataset, generator) {
        const trainer = Alpine.store('trainer');
        if (!trainer || typeof trainer.removeConditioningGenerator !== 'function') {
            window.showToast('Conditioning tools not ready. Please wait and try again.', 'error');
            return;
        }
        const key = generator?._uiKey || generator?.id;
        trainer.removeConditioningGenerator(dataset, key);
    },
    onGeneratorTypeChange(generator) {
        const trainer = Alpine.store('trainer');
        if (trainer && typeof trainer.markDatasetsDirty === 'function') {
            trainer.markDatasetsDirty();
        }
    },
    onGeneratorParamsBlur(generator) {
        const trainer = Alpine.store('trainer');
        if (trainer && typeof trainer.updateConditioningParams === 'function') {
            trainer.updateConditioningParams(generator, generator._paramsText || '{}');
        }
    },
    onGeneratorCaptionsModeChange(generator) {
        const trainer = Alpine.store('trainer');
        if (trainer && typeof trainer.setConditioningCaptionsMode === 'function') {
            trainer.setConditioningCaptionsMode(generator, generator._captionsMode || 'inherit');
        }
    },
    onGeneratorCaptionsInput(generator) {
        const trainer = Alpine.store('trainer');
        if (trainer && typeof trainer.updateConditioningCaptionsValue === 'function') {
            trainer.updateConditioningCaptionsValue(generator, generator._captionsValue || '');
        }
    },

    // Direct method calls with error handling
    saveDatasets() {
        return this.trainer.saveDatasets({ skipConfirmation: true });
    },

    async addManualDataset(type) {
        if (this.datasetConfigReadOnly || this.datasetsLoading || this.dataLoaderMode !== 'builder') return;
        if (type === 'video' && !this.isVideoModel &&
            !window.confirm('This model is not marked as video-capable. Add a video dataset anyway?')) return;
        if (await this.trainer.addDataset(type)) this.finishBuilderSetup();
    },

    async applyDatasetPreset(preset, name) {
        if (this.datasetConfigReadOnly || this.datasetsLoading || this.dataLoaderMode !== 'builder') return;
        if (await this.trainer.loadPreset(preset, name)) this.finishBuilderSetup();
    },

    finishBuilderSetup() {
        this.clearDatasetSearch();
        this.closeWizard();
    },

    removeDataset(dataset) {
        if (this.trainer.removeDataset(dataset._uiKey) && this.editingDataset === dataset) this.closeDatasetModal();
    },

    duplicateDataset(dataset) {
        return this.trainer.duplicateDataset(dataset._uiKey);
    },

    switchDataLoaderMode(mode) {
        const trainer = Alpine.store('trainer');
        if (!trainer || !trainer.switchDataLoaderMode) {
            window.showToast('Cannot switch mode. Please wait and try again.', 'error');
            return;
        }
        trainer.switchDataLoaderMode(mode);
    },

    hasFieldError(datasetId, fieldName) {
        const trainer = Alpine.store('trainer');
        return trainer && trainer.hasFieldError ? trainer.hasFieldError(datasetId, fieldName) : false;
    },

    getFieldError(datasetId, fieldName) {
        const trainer = Alpine.store('trainer');
        return trainer && trainer.getFieldError ? trainer.getFieldError(datasetId, fieldName) : '';
    },

    getDatasetTypeIcon(type) {
        const trainer = Alpine.store('trainer');
        return trainer && trainer.getDatasetTypeIcon ? trainer.getDatasetTypeIcon(type) : '';
    },

    onCaptionFilterSelect(dataset) {
        if (!dataset) {
            return;
        }
        const trainer = Alpine.store('trainer');
        if (dataset._selectedCaptionFilter === '__custom__') {
            // Leave existing path/value as-is for manual entry
        } else if (!dataset._selectedCaptionFilter) {
            dataset.caption_filter_list = '';
        } else {
            dataset.caption_filter_list = dataset._selectedCaptionFilter;
        }
        if (trainer && typeof trainer.markDatasetsDirty === 'function') {
            trainer.markDatasetsDirty();
        }
    },
    setWebshartFilter(dataset, key, value) {
        if (Array.isArray(value) ? value.length : Number.isFinite(value)) {
            dataset.filter_func ||= {};
            dataset.filter_func[key] = value;
        } else if (dataset.filter_func) {
            delete dataset.filter_func[key];
            if (!Object.keys(dataset.filter_func).length) delete dataset.filter_func;
        }
        this.markAsUnsaved();
    },
    setWebshartCaptionKeys(dataset, value) {
        const keys = value.split('\n').map(key => key.trim()).filter(Boolean);
        if (keys.length) {
            dataset.webshart = dataset.webshart || {};
            dataset.webshart.caption_key = keys.length === 1 ? keys[0] : keys;
        } else if (dataset.webshart) {
            delete dataset.webshart.caption_key;
        }
        this.markAsUnsaved();
    },
    openDatasetPathBrowser(dataset, fieldId) {
        if (!dataset || !fieldId) {
            return;
        }
        const wizard = window.datasetWizardComponentInstance;
        if (!wizard || typeof wizard.openFileBrowser !== 'function') {
            if (window.showToast) {
                window.showToast('File browser is not ready yet. Try again in a moment.', 'warning');
            } else {
                console.warn('Dataset file browser unavailable');
            }
            return;
        }
        const maybePromise = wizard.openFileBrowser(fieldId, {
            dataset,
            context: 'manual',
            initialPath: dataset[fieldId] || null,
            onConfirm: () => {
                this.markAsUnsaved();
            }
        });
        if (maybePromise && typeof maybePromise.catch === 'function') {
            maybePromise.catch((error) => {
                console.error('Failed to open dataset file browser', error);
                if (window.showToast) {
                    window.showToast('Unable to open file browser. Check console for details.', 'error');
                }
            });
        }
    },
    computeDangerModeEnabled() {
        const toggle = document.getElementById('i_know_what_i_am_doing');
        if (toggle) {
            return toggle.checked;
        }
        const trainer = Alpine.store('trainer');
        if (trainer && typeof trainer.isDangerModeEnabled === 'function') {
            try {
                return !!trainer.isDangerModeEnabled();
            } catch (error) {
                console.debug('Danger mode probe failed', error);
            }
        }
        return false;
    },
    skipDiscoveryOptions() {
        return SKIP_DISCOVERY_OPTIONS;
    },
    hasSkipDiscovery(dataset, option) {
        if (!dataset || !option) {
            return false;
        }
        const tokens = Array.isArray(dataset._skipDiscovery)
            ? dataset._skipDiscovery
            : this.parseSkipDiscovery(dataset.skip_file_discovery);
        return tokens.includes(option);
    },
    setSkipDiscovery(dataset, option, enabled) {
        if (!dataset || !option) {
            return;
        }
        const normalized = option.trim();
        let tokens = Array.isArray(dataset._skipDiscovery)
            ? [...dataset._skipDiscovery]
            : this.parseSkipDiscovery(dataset.skip_file_discovery);
        tokens = tokens.filter((token) => token !== normalized);
        if (enabled) {
            tokens.push(normalized);
        }
        dataset._skipDiscovery = tokens;
        this.updateSkipDiscoveryString(dataset);
        this.markAsUnsaved();
    },
    updateSkipDiscoveryString(dataset) {
        if (!dataset) {
            return;
        }
        const tokens = Array.isArray(dataset._skipDiscovery)
            ? dataset._skipDiscovery
            : this.parseSkipDiscovery(dataset.skip_file_discovery);
        const unique = Array.from(new Set(tokens.map((token) => token.trim()).filter((token) => token.length > 0)));
        dataset._skipDiscovery = unique;
        dataset.skip_file_discovery = unique.join(' ');
    },
    parseSkipDiscovery(value) {
        if (Array.isArray(value)) {
            return value.map((token) => (typeof token === 'string' ? token.trim() : String(token || '')).trim())
                .filter((token) => token.length > 0);
        }
        if (typeof value !== 'string') {
            return [];
        }
        return value.split(/[,\s]+/)
            .map((token) => token.trim())
            .filter((token) => token.length > 0);
    },
    dangerModeEnabled() {
        return !!this.dangerMode;
    },

    markAsUnsaved() {
        this.trainer.markDatasetsDirty({ refresh: false });
    }
    }
}
window.dataloaderSectionComponent = dataloaderSectionComponent;
})();
