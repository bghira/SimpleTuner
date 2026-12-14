# Keep configuration discoverable and editable

Trace the setting from the runtime to the editor and back. For trainer options, start with the [field registry](../../../../simpletuner/simpletuner_sdk/server/services/field_registry/) and its sections. Dataset keys have their own path. A setting accepted in JSON can still be impossible to find or edit in the WebUI.

## Check each changed dataset capability

1. **Identify the runtime behavior.** Inspect [backend config](../../../../simpletuner/helpers/data_backend/config/), validators, and the [builder](../../../../simpletuner/helpers/data_backend/builders/) that consumes the value. Identify its saved key, types, units, allowed combinations, and meaning when omitted. Distinguish user choices from derived fields, aliases, credentials, and internal state.
2. **Check [dataset blueprints](../../../../simpletuner/simpletuner_sdk/server/data/dataset_blueprints.py)** for applicable backends and dataset types. Reuse field metadata for labels, constraints, defaults, options, help, and search where possible. The [creation wizard](../../../../simpletuner/templates/partials/dataset_wizard_modal.html) uses required blueprint fields. Adding a blueprint alone does not create an editor control.
3. **Update the relevant [section body](../../../../simpletuner/templates/components/dataloader/sections/)** shared by the expanded list and card modal. Follow both callers. Check parent visibility and [matchesParamFilter](../../../../simpletuner/static/js/dataloader-section-component.js) with the visible label and setting key. A missing parent keyword can hide a matching child such as WebShart's Parallel Downloads.
4. **Trace persistence** through `normalizeDataset`, `prepareDatasetsForSave`, and `saveDatasets` in [trainer_htmx.html](../../../../simpletuner/templates/trainer_htmx.html). Verify edits enable Save. Compare saved JSON and effective runtime values after reload. Preserve valid zero, false, and inherited values. Test changing backend or type against the intended rules for retaining or clearing dependent settings.
5. **Test coverage** for applicable and inapplicable cases. Compare effective defaults and explicit overrides as in [test_dataset_blueprints.py](../../../../tests/test_dataset_blueprints.py). Exercise search, edit, save, and reload in the browser. Update [DATALOADER.md](../../../../documentation/DATALOADER.md) and translations per repository guidance. Record the reason for any intentionally unavailable user setting.

For example, a WebShart buffer setting crosses several names. Follow `webshart.buffer_size` in saved JSON to `webshart_buffer_size` in [ImageBackendConfig](../../../../simpletuner/helpers/data_backend/config/image.py) and `buffer_size` in the [WebShart builder](../../../../simpletuner/helpers/data_backend/builders/webshart.py). Check that a user starting with a blank dataset can set it in the editor. A round trip of a prefilled JSON fixture alone would miss an absent control.

## Reconsider the group when adding a field

Choose techniques that fit the decisions users make. Keep the common path short and make advanced options discoverable.

- Pair related bounds with units and combined validation. Show the effective inherited value and a way to clear an override.
- Reveal dependent controls near their trigger. Explain unavailable choices when the user can satisfy a prerequisite.
- Offer editable presets for repeated combinations. Summarise collapsed sections with active overrides, errors, and the values most useful for comparison.
- Let search reveal the relevant section and matching field. Consider a changed-only filter for dense editors. Keep validation failures reachable even inside collapsed groups.
- For WebShart, consider grouping source and format, column mapping, sampling, cache budgets, and transfer tuning. Check both tar and Parquet with realistic values. Show the dataset source before optional tuning.

Reuse field renderers for common controls. Keep specialized interactions such as column mapping local to the relevant section. Prefer extending an existing definition over maintaining separate lists for rendering, filtering, and saving.
