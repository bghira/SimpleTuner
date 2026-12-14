# Preserve the active theme

[trainer_htmx.html](../../../../simpletuner/templates/trainer_htmx.html) loads [tokens.css](../../../../simpletuner/static/css/tokens.css) before the [Tron](../../../../simpletuner/static/css/themes/tron.css) and [Light](../../../../simpletuner/static/css/themes/light.css) overrides. [applyTheme](../../../../simpletuner/templates/base_htmx.html) sets theme attributes on the document and body and loads custom theme styles. Tron and custom themes also receive the dark base class. A `.dark-theme` selector can therefore affect more than Dark.

- Start with existing component classes and semantic tokens such as `--card-bg`, `--field-bg`, `--field-border`, `--text-primary`, `--text-secondary`, and `--focus-ring-color`. Follow local spacing, typography, and radius tokens. Check how an alias resolves on the rendered element before introducing another token.
- Keep layout and behavior shared. Preserve the distinctive surfaces of Light and the accents of Tron. Inspect computed styles for broad Bootstrap overrides, inherited colors, and disabled opacity. Fix the narrowest responsible rule.
- Check the actual location of dialogs, menus, and tooltips. An Alpine element teleported to `body` can lose styles scoped to a tab. Inspect the backdrop, header, fields, close button, and footer together.
- Give selection, errors, and status a visible cue beyond color. Inspect text, icons, field edges, and focus rings against their immediate backgrounds, including hover and keyboard focus.

Exercise a custom theme when available. Otherwise inspect token inheritance and report the limit. See [UI themes](../../../../documentation/webui/UI_THEMES.md) for the supported extension mechanism.
