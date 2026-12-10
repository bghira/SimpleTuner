"""Unit tests for Jinja2 template rendering using unittest."""

import json
import re
import unittest
from html import unescape
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from jinja2 import Environment, FileSystemLoader, select_autoescape


class TemplateRenderingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        template_dir = Path(__file__).parent.parent / "simpletuner" / "templates"
        cls.env = Environment(
            loader=FileSystemLoader([template_dir, template_dir / "partials"]),
            autoescape=select_autoescape(["html", "xml"]),
        )

    def render_field(self, field_payload):
        template = self.env.get_template("form_field.html")
        return template.render(field=field_payload)

    def render_field_htmx(self, field_payload):
        template = self.env.get_template("partials/form_field_htmx.html")
        return template.render(field=field_payload)

    def render_form_tab(self, **overrides):
        template = self.env.get_template("form_tab.html")
        base_context = {
            "tab_name": "validation",
            "danger_mode_enabled": False,
            "tab_config": {
                "id": "validation",
                "title": "Validation",
                "icon": "fas fa-check",
                "description": "",
            },
            "fields": [],
            "sections": [],
            "config_values": {},
        }
        base_context.update(overrides)
        return template.render(**base_context)

    def test_text_field_has_basic_attributes_and_no_x_model(self):
        rendered = self.render_field(
            {
                "id": "test_field",
                "name": "test_name",
                "type": "text",
                "label": "Test Field",
                "value": "test_value",
                "placeholder": "Enter test value",
            }
        )

        self.assertIn('id="test_field"', rendered)
        self.assertIn('name="test_name"', rendered)
        self.assertIn('value="test_value"', rendered)
        self.assertIn('placeholder="Enter test value"', rendered)
        self.assertNotIn("x-model=", rendered)
        self.assertIn('class="form-control"', rendered)

    def test_number_field_limits_are_rendered(self):
        rendered = self.render_field(
            {
                "id": "num_field",
                "name": "num_name",
                "type": "number",
                "label": "Number Field",
                "value": "42",
                "min": 0,
                "max": 100,
                "step": 1,
            }
        )

        self.assertIn('type="number"', rendered)
        self.assertIn('min="0"', rendered)
        self.assertIn('max="100"', rendered)
        self.assertIn('step="1"', rendered)
        self.assertNotIn("x-model=", rendered)

    def test_select_field_renders_options_without_binding(self):
        rendered = self.render_field(
            {
                "id": "select_field",
                "name": "select_name",
                "type": "select",
                "label": "Select Field",
                "value": "option2",
                "options": [
                    {"value": "option1", "label": "Option 1"},
                    {"value": "option2", "label": "Option 2"},
                    {"value": "option3", "label": "Option 3"},
                ],
            }
        )

        self.assertIn("<select", rendered)
        self.assertNotIn("x-model=", rendered)
        selected_option = re.search(r"<option[^>]*value=\"option2\"[^>]*>", rendered)
        self.assertIsNotNone(selected_option, "Selected option was not rendered")
        self.assertIn("selected", selected_option.group(0))

    def test_textarea_contents_render(self):
        rendered = self.render_field(
            {
                "id": "textarea_field",
                "name": "textarea_name",
                "type": "textarea",
                "label": "Textarea Field",
                "value": "Multi\nline\ntext",
                "placeholder": "Enter text...",
            }
        )

        self.assertIn("<textarea", rendered)
        self.assertNotIn("x-model=", rendered)
        self.assertIn("Multi\nline\ntext</textarea>", rendered)

    def test_checkbox_field_checked_state(self):
        rendered = self.render_field(
            {
                "id": "checkbox_field",
                "name": "checkbox_name",
                "type": "checkbox",
                "label": "Checkbox Field",
                "value": True,
            }
        )

        self.assertIn('type="checkbox"', rendered)
        self.assertNotIn("x-model=", rendered)
        self.assertIn("checked", rendered)

    def test_unique_ids_across_multiple_fields(self):
        fields = [
            {"id": "field1", "name": "name1", "type": "text", "label": "Field 1"},
            {"id": "field2", "name": "name2", "type": "text", "label": "Field 2"},
            {"id": "field3", "name": "name3", "type": "text", "label": "Field 3"},
        ]

        rendered_fields = [self.render_field(field) for field in fields]

        for field, rendered in zip(fields, rendered_fields):
            self.assertIn(f'id="{field["id"]}"', rendered)
            self.assertIn(f'name="{field["name"]}"', rendered)

        for idx, field in enumerate(fields):
            target_id = f'id="{field["id"]}"'
            for jdx, other in enumerate(rendered_fields):
                if idx == jdx:
                    continue
                self.assertNotIn(target_id, other)

    def test_required_fields_show_indicator(self):
        rendered = self.render_field(
            {
                "id": "required_field",
                "name": "required_name",
                "type": "text",
                "label": "Required Field",
                "required": True,
            }
        )

        self.assertIn('<span class="text-danger">*</span>', rendered)
        self.assertIn("required", rendered.lower())

    def test_field_description_renders(self):
        rendered = self.render_field(
            {
                "id": "desc_field",
                "name": "desc_name",
                "type": "text",
                "label": "Field with Description",
                "description": "This is a helpful description",
            }
        )

        self.assertIn("This is a helpful description", rendered)

    def test_prompt_library_component_renders_dropdown_and_script(self):
        rendered = self.render_field_htmx(
            {
                "id": "user_prompt_library",
                "name": "user_prompt_library",
                "type": "text",
                "label": "Custom Prompt Library Path",
                "value": "",
                "custom_component": "prompt_library_path",
            }
        )

        self.assertIn('class="prompt-library-selector"', rendered)
        self.assertIn('data-prompt-library-field="user_prompt_library"', rendered)
        self.assertIn('class="prompt-library-dropdown dropdown flex-grow-1"', rendered)
        self.assertIn("prompt-library-custom-toggle", rendered)
        self.assertIn("Use custom path", rendered)
        self.assertIn("window.promptLibrarySelector", rendered)
        self.assertIn("lib?.absolute_path", rendered)

    def test_form_tab_embeds_prompt_library_script_when_context_provided(self):
        rendered = self.render_form_tab(
            prompt_libraries=[
                {
                    "filename": "user_prompt_library-alpha.json",
                    "relative_path": "validation_prompt_libraries/user_prompt_library-alpha.json",
                    "display_name": "alpha",
                    "library_name": "alpha",
                    "absolute_path": "/tmp/user_prompt_library-alpha.json",
                    "prompt_count": 1,
                    "updated_at": "2024-06-24T00:00:00Z",
                }
            ]
        )

        self.assertIn("window.__promptLibraries =", rendered)
        self.assertIn("user_prompt_library-alpha.json", rendered)

    def test_training_tab_renders_optimizer_preset_selector(self):
        rendered = self.render_form_tab(
            tab_name="training",
            tab_config={
                "id": "training",
                "title": "Training",
                "icon": "fas fa-play",
                "description": "",
            },
        )

        self.assertIn("optimizer-preset-options", rendered)
        self.assertIn("selectOptimizerPreset", rendered)

    def test_training_wizard_renders_optimizer_preset_selector(self):
        template = self.env.get_template("partials/training_wizard_modal.html")
        rendered = template.render()

        self.assertIn("optimizer-preset-options", rendered)
        self.assertIn("isOptimizerPresetSelected", rendered)

    def test_optimizer_presets_modal_renders_shared_selector(self):
        template = self.env.get_template("partials/optimizer_presets_modal.html")
        rendered = template.render()

        self.assertIn('x-data="optimizerPresetsComponent()"', rendered)
        self.assertIn("optimizer-preset-options", rendered)
        self.assertIn("applySelectedPreset", rendered)

    def test_cloudflare_scoped_token_presets_provisioning_and_diagnostic_permissions(self):
        rendered = self.env.get_template("components/remote_access.html").render()
        link = re.search(r'<a href="([^"]+)"[^>]*>Create a scoped token</a>', rendered)
        self.assertIsNotNone(link)
        url = urlsplit(unescape(link[1]))
        params = parse_qs(url.query)
        self.assertEqual((url.scheme, url.netloc), ("https", "dash.cloudflare.com"))
        self.assertEqual(params["to"], ["/:account/api-tokens"])
        self.assertCountEqual(
            json.loads(params["permissionGroupKeys"][0]),
            [
                {"key": "c07321b023e944ff818fec44d8203567", "type": "edit"},  # Cloudflare Tunnel
                {"key": "4755a26eedb94da69e1066d98aa820be", "type": "edit"},  # DNS
                {"key": "dc1beb502339482da2515d6e146ca1ac", "type": "read"},  # R2 metadata
                {"key": "2dd44e425a914fb98f8d1ddbbcd66915", "type": "read"},  # Access apps
                {"key": "a7a233f9604845c787d4c8c39ac09c21", "type": "read"},  # Account SSL / mTLS
                {"key": "7cf72faf220841aabcfdfab81c43c4f6", "type": "read"},  # Billing
                {"key": "96163bd1b0784f62b3e44ed8c2ab1eb6", "type": "edit"},  # Account Logs
            ],
        )
        self.assertIn("Cloudflare requires Logs Edit even to list Logpush jobs.", rendered)

    def test_dataloader_caption_strategy_lists_filename_option(self):
        template_dir = Path(__file__).parent.parent / "simpletuner" / "templates"
        relative_paths = [
            "components/dataloader/sections/captions.html",
            "components/dataloader/sections/captions_body.html",
        ]

        for relative_path in relative_paths:
            with self.subTest(template=relative_path):
                contents = (template_dir / relative_path).read_text(encoding="utf-8")
                self.assertIn('<option value="filename">Filename</option>', contents)


if __name__ == "__main__":
    unittest.main()
