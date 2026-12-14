# Design for the decision

Choose the smallest surface that lets someone finish the task with enough context.

- Use an inline group for settings users compare or change together. Align labels, values, units, and validation messages so users can scan down a column.
- Use a compact dialog for a focused decision. Give it a clear title, the relevant object or destination, a consequence, and a predictable way back. Keep actions reachable while the body scrolls.
- Use a wizard when an earlier choice materially changes later decisions. Show progress, allow revision, and summarise the effective configuration before applying it. Keep routine edits available directly.

## Make priority visible

Give peer choices equal prominence, including icon size, padding, label hierarchy, and hit area. Distinguish what happens next with verbs. In the [Run picker](../../../../simpletuner/templates/components/training_launch_picker.html), Local can start immediately while Replicate continues to review. An extra line about an output destination should not make one look preferred.

Use a heading for the task, a short explanation for unfamiliar consequences, and nearby help for individual controls. Give warnings a specific consequence and a way to avoid it. Reserve strong visual emphasis for consequential choices. Separate destructive actions from the ordinary path.

## Make space useful

Size groups to their contents. Give paths and column mappings room, pair related bounds, and let short controls share a row. Reflow based on the width available inside the editor, including sidebars and dialogs. Check with long labels and real help text.

In the expanded dataset view, a sparse aspect ratio group beside a tall sampling group can leave half a screen empty while inputs truncate. Inspect the group layout and inner field widths together in [dataloader-builder.css](../../../../simpletuner/static/css/dataloader-builder.css). Prefer top-aligned groups, flexible columns, and intentional wrapping over stretching every panel or reducing the font size.
