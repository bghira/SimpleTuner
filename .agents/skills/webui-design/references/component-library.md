# Find a shared implementation

Search for a visible label or binding in `simpletuner/templates/`. Follow Jinja imports and includes to **all callers**, then trace the Alpine state, HTMX swaps, and matching CSS. Check how the same task works elsewhere before writing new markup.

| Need | Starting point | Contract to preserve |
| --- | --- | --- |
| Tabs | [page_tabs.html](../../../../simpletuner/templates/macros/page_tabs.html) | Match tab and panel IDs, active state, keyboard navigation, and focus. |
| Plain fields | [form_fields.html](../../../../simpletuner/templates/macros/form_fields.html) | These macros render simple named controls. Check reactive bindings and unique IDs before reuse in a loop. |
| Trainer fields | [form_field_htmx.html](../../../../simpletuner/templates/partials/form_field_htmx.html) | Follow the field registry's dependencies, validation, and save behavior. |
| Repeated data entry | [worker_storage_picker.html](../../../../simpletuner/templates/components/worker_storage_picker.html) | The enclosing workflow owns the selected value. The picker renders options, status, and contextual help. |
| Launch dialogs | [training_launch_picker.html](../../../../simpletuner/templates/components/training_launch_picker.html) and [cloud_pre_submit_modal.html](../../../../simpletuner/templates/partials/cloud_pre_submit_modal.html) | Preserve destination-specific actions, keyboard dismissal, and the shared visual hierarchy across steps. |

## Extract at the point of reuse

Share the smallest useful unit. Use a Jinja macro for repeated markup with explicit inputs, an include for a coherent section, and shared Alpine logic for behavior that must stay synchronized. Keep provider requests and launch decisions with the workflow that owns them.

When consolidating, migrate the affected callers and remove superseded markup and styles. Exercise each caller, including repeated instances. Check label associations, duplicate IDs, stale references after swaps, and events firing twice. If a control needs a distinct interaction, explain why the nearest component cannot express it and reuse its surrounding field layout.
