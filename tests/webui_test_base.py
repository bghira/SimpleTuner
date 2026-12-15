"""Common unittest helpers for WebUI Selenium flows."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from tests.selenium_support import SeleniumTestCase


class WebUITestCase(SeleniumTestCase):
    """Base selenium test case that provisions state/config directories."""

    def setUp(self) -> None:
        super().setUp()
        self.state_dir = self.home_path / ".simpletuner" / "webui"
        self.config_dir = self.home_path / "configs"
        if self.state_dir.exists():
            shutil.rmtree(self.state_dir)
        if self.config_dir.exists():
            shutil.rmtree(self.config_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.config_dir.mkdir()
        (self.state_dir / "onboarding.json").write_text(json.dumps({"steps": {}}), encoding="utf-8")
        self._seed_default_environment()

    def seed_defaults(
        self,
        *,
        configs_dir: Path | None = None,
        output_dir: str = "/tmp/output",
        active_config: str | None = "default",
        datasets_dir: Path | None = None,
    ) -> None:
        defaults = {
            "configs_dir": str(configs_dir or self.config_dir),
            "output_dir": output_dir,
        }
        if active_config:
            defaults["active_config"] = active_config
        if datasets_dir:
            defaults["datasets_dir"] = str(datasets_dir)
        (self.state_dir / "defaults.json").write_text(json.dumps(defaults), encoding="utf-8")

    def write_config(self, name: str, payload: dict) -> Path:
        config_path = self.config_dir / f"{name}.json"
        config_path.write_text(json.dumps(payload), encoding="utf-8")
        return config_path

    def with_sample_environment(self) -> None:
        env_dir = self.config_dir / "test-config"
        env_dir.mkdir(parents=True, exist_ok=True)
        config_payload = {
            "--model_family": "flux",
            "--model_type": "lora",
            "--model_flavour": "libreflux",
            "--pretrained_model_name_or_path": "jimmycarter/LibreFlux-SimpleTuner",
            "--output_dir": "/test/output",
            "--data_backend_config": str(env_dir / "multidatabackend.json"),
            "--job_id": "test-model",
            "--report_to": "none",
        }
        (env_dir / "config.json").write_text(json.dumps(config_payload), encoding="utf-8")
        (env_dir / "multidatabackend.json").write_text("[]", encoding="utf-8")
        self.seed_defaults(active_config="test-config")

    def _seed_default_environment(self) -> None:
        default_env_dir = self.config_dir / "default"
        default_env_dir.mkdir(parents=True, exist_ok=True)
        default_config = {
            "--model_family": "flux",
            "--model_type": "lora",
            "--model_flavour": "libreflux",
            "--pretrained_model_name_or_path": "jimmycarter/LibreFlux-SimpleTuner",
            "--output_dir": "/tmp/output",
            "--data_backend_config": str(default_env_dir / "multidatabackend.json"),
            "--job_id": "autogen-default",
            "--report_to": "none",
        }
        (default_env_dir / "config.json").write_text(json.dumps(default_config), encoding="utf-8")
        (default_env_dir / "multidatabackend.json").write_text("[]", encoding="utf-8")

    def assert_theme_styles(
        self, driver, root, checks: dict[str, dict[str, str]], *, themes: tuple[str, ...] = ("dark", "light", "tron")
    ) -> None:
        """Compare computed CSS properties with theme values for every matching element."""
        results = driver.execute_script(
            """
            const [root, checks, themes] = arguments;
            const initial = document.body.dataset.theme;
            const sample = document.createElement('span');
            sample.hidden = true;
            root.append(sample);
            try {
                return themes.flatMap(theme => {
                    window.applyTheme(theme);
                    return Object.entries(checks).map(([selector, styles]) => {
                        sample.style.cssText = '';
                        Object.assign(sample.style, styles);
                        const palette = element => {
                            element.getAnimations().filter(a => a instanceof CSSTransition).forEach(a => a.finish());
                            const style = getComputedStyle(element);
                            return Object.keys(styles).map(key => style[key]);
                        };
                        return [theme, selector, palette(sample), Array.from(root.querySelectorAll(selector), palette)];
                    });
                });
            } finally {
                sample.remove();
                window.applyTheme(initial);
            }
            """,
            root,
            checks,
            themes,
        )
        for theme, selector, expected, rendered in results:
            with self.subTest(theme=theme, selector=selector):
                self.assertTrue(rendered, "No elements matched")
                for actual in rendered:
                    self.assertEqual(actual, expected)

    @staticmethod
    def dismiss_onboarding(driver) -> None:
        """Hide the onboarding overlay if it is currently visible."""

        driver.execute_script(
            """
            if (window.Alpine && Alpine.store && Alpine.store('trainer')) {
                const store = Alpine.store('trainer');
                store.overlayVisible = false;
                store.activeOnboardingStep = null;
                store.onboardingSteps = [];
            }
            const overlay = document.querySelector('.onboarding-overlay');
            if (overlay) {
                overlay.style.display = 'none';
            }
            """
        )
