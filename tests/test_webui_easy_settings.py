"""Round trips through the Easy Mode and Full Form controls."""

import json

import requests
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import Select, WebDriverWait

from tests.pages.trainer_page import TrainerPage
from tests.webui_test_base import WebUITestCase


class EasySettingsTestCase(WebUITestCase):
    MAX_BROWSERS = 1
    SAVE = (By.CSS_SELECTOR, 'button[aria-label="Save configuration"]')

    def _open(self, driver, tab, **settings):
        self.with_sample_environment()
        self.config = self.config_dir / "test-config" / "config.json"
        values = json.loads(self.config.read_text())
        values.update({f"--{key}": value for key, value in settings.items()})
        self.config.write_text(json.dumps(values))
        requests.post(f"{self.base_url}/api/configs/test-config/activate", timeout=5).raise_for_status()
        self.wait = WebDriverWait(driver, 10)
        self.page = TrainerPage(driver, base_url=self.base_url)
        driver.get(f"{self.base_url}/web/trainer#{tab}")
        self._ready(tab)
        self.dismiss_onboarding(driver)
        self.assertEqual(
            driver.execute_script(
                """
                const fields = document.querySelectorAll('.ez-mode-form input:not([type=hidden]), .ez-mode-form select, .ez-mode-form textarea');
                return Array.from(fields)
                    .filter(field => !field.labels.length && !field.hasAttribute('aria-labelledby') && !field.hasAttribute('aria-label'))
                    .map(field => field.id || field.name || field.type);
            """
            ),
            [],
        )

    def _ready(self, tab):
        self.page.wait_for_tab(tab)
        self.wait.until(
            lambda d: d.execute_script(
                "const s = Alpine.store('trainer');"
                "return s?.activeEnvironment === 'test-config' && s.activeEnvironmentConfig?.['--model_family'] "
                "&& s.modelDetails?.family === s.activeEnvironmentConfig['--model_family'] && !s._suppressDirtyTracking"
            )
        )

    def _field(self, name):
        return self.wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, f".ez-mode-form #{name}")))

    def _save(self, driver):
        self.dismiss_onboarding(driver)
        self.wait.until(EC.element_to_be_clickable(self.SAVE)).click()
        self.wait.until(EC.element_to_be_clickable((By.ID, "confirmSaveConfigButton"))).click()
        self.wait.until(lambda d: not d.find_element(*self.SAVE).is_enabled())
        self.wait.until(EC.invisibility_of_element_located((By.ID, "confirmSaveConfigButton")))
        return json.loads(self.config.read_text())

    def test_model_flavour_source_and_rank_survive_reload(self):
        def scenario(driver, _browser):
            self._open(driver, "model", lora_rank=24, ramtorch=True, ramtorch_target_modules="single_transformer_blocks.*")
            self.assertEqual(len(driver.find_elements(By.NAME, "model_type")), 1)
            lora, full = driver.find_elements(By.CSS_SELECTOR, ".ez-compact-choice")
            full.send_keys(Keys.ENTER)
            self.wait.until(lambda _: full.get_attribute("aria-pressed") == "true")
            lora.send_keys(Keys.ENTER)
            self.wait.until(lambda _: lora.get_attribute("aria-pressed") == "true")
            rank = self._field("lora_rank")
            self.assertEqual(rank.get_property("value"), "24")
            rank.clear()
            rank.send_keys("33", Keys.TAB)
            driver.find_element(By.CSS_SELECTOR, ".ez-mode-form details summary").send_keys(Keys.ENTER)
            self.assertEqual(self._field("ez_ramtorch").get_property("value"), "custom")
            Select(self._field("model_family")).select_by_value("sdxl")
            flavour = self._field("model_flavour")
            self.wait.until(lambda _: flavour.is_enabled() and "refiner-1.0" in flavour.text)
            Select(flavour).select_by_value("refiner-1.0")
            source = self._field("pretrained_model_name_or_path")
            self.assertEqual(source.get_property("value"), "")
            self.assertIn("xl-refiner", source.get_property("placeholder"))
            self.page.switch_to_basic_tab()
            self.page.switch_to_model_tab()
            self.wait.until(lambda _: self._field("model_flavour").get_property("value") == "refiner-1.0")
            saved = self._save(driver)
            self.assertEqual(saved["model_family"], "sdxl")
            self.assertEqual(saved["model_flavour"], "refiner-1.0")
            self.assertFalse(saved.get("pretrained_model_name_or_path"))
            self.assertEqual(int(saved["lora_rank"]), 33)
            driver.refresh()
            self._ready("model")
            self.assertEqual(self._field("model_flavour").get_property("value"), "refiner-1.0")
            self.assertEqual(self._field("lora_rank").get_property("value"), "33")
            self.assertIn("xl-refiner", self._field("pretrained_model_name_or_path").get_property("placeholder"))

        self.for_each_browser("test_model_flavour_source_and_rank_survive_reload", scenario)

    def test_rapid_family_changes_keep_the_last_default_and_offer_path_recovery(self):
        def scenario(driver, _browser):
            self._open(driver, "model", pretrained_model_name_or_path="example/custom-model")
            family = Select(self._field("model_family"))
            driver.execute_script(
                """
                const original = window.trainer.fetchModelDetails.bind(window.trainer);
                window.trainer.fetchModelDetails = family => family === 'sd3'
                    ? new Promise(resolve => window.releaseModel = () => resolve(original(family)))
                    : original(family);
                """
            )
            family.select_by_value("sd3")
            family.select_by_value("sdxl")
            self.wait.until(lambda _: "refiner-1.0" in self._field("model_flavour").text)
            driver.execute_script("window.releaseModel()")
            self.wait.until(lambda d: d.execute_script("return !!window.trainer.modelDetails.sd3"))
            self.assertEqual(self._field("model_flavour").get_property("value"), "")
            self.assertIn("xl-base", self._field("pretrained_model_name_or_path").get_property("placeholder"))
            self._field("restore-model-path").send_keys(Keys.ENTER)
            path = self._field("pretrained_model_name_or_path")
            self.assertEqual(path.get_property("value"), "example/custom-model")
            path.clear()
            path.send_keys(Keys.TAB)
            saved = self._save(driver)
            self.assertEqual(saved["model_family"], "sdxl")
            self.assertFalse(saved.get("model_flavour"))
            self.assertFalse(saved.get("pretrained_model_name_or_path"))
            driver.refresh()
            self._ready("model")
            self.assertIn("xl-base", self._field("pretrained_model_name_or_path").get_property("placeholder"))

        self.for_each_browser("test_rapid_family_changes_keep_the_last_default_and_offer_path_recovery", scenario)

    def test_tracking_choices_reset_and_save(self):
        def scenario(driver, _browser):
            self._open(driver, "basic", report_to="simpletuner,wandb")
            logging = Select(self._field("report_to"))
            self.assertIn("simpletuner,wandb", logging.first_selected_option.text)
            self.assertIn("SimpleTuner (Local)", [option.text for option in logging.options])
            driver.find_element(By.CSS_SELECTOR, ".ez-mode-footer button").send_keys(Keys.ENTER)
            self.assertEqual(logging.first_selected_option.get_property("value"), "none")
            logging.select_by_value("simpletuner")
            self._field("tracker_run_name").send_keys("-local", Keys.TAB)
            self.assertEqual(self._save(driver)["report_to"], "simpletuner")
            driver.refresh()
            self._ready("basic")
            self.assertEqual(Select(self._field("report_to")).first_selected_option.text, "SimpleTuner (Local)")
            self.assertTrue(self._field("tracker_run_name").get_property("value").endswith("-local"))

        self.for_each_browser("test_tracking_choices_reset_and_save", scenario)

    def test_disabled_validation_keeps_prompts_and_can_be_enabled(self):
        def scenario(driver, _browser):
            self._open(
                driver,
                "validation",
                validation_disable=True,
                validation_seed=0,
                validation_randomize=False,
                validation_using_datasets=False,
            )
            self.assertTrue(self._field("validation_disable").is_selected())
            self.assertEqual(self._field("validation_seed").get_property("value"), "0")
            self.assertFalse(driver.find_element(By.ID, "validation_using_datasets").is_displayed())
            self._field("validation_prompt").send_keys("sample portrait", Keys.TAB)
            resolution = self._field("validation_resolution")
            resolution.clear()
            resolution.send_keys("768", Keys.TAB)
            saved = self._save(driver)
            self.assertTrue(saved["validation_disable"])
            self.assertEqual(str(saved["validation_resolution"]), "768")
            self._field("validation_disable").send_keys(Keys.SPACE)
            self.wait.until(EC.element_to_be_clickable(self.SAVE))
            self.assertFalse(self._save(driver).get("validation_disable", False))
            driver.refresh()
            self._ready("validation")
            self.assertFalse(self._field("validation_disable").is_selected())
            self.assertEqual(self._field("validation_prompt").get_property("value"), "sample portrait")
            self.assertEqual(self._field("validation_resolution").get_property("value"), "768")

        self.for_each_browser("test_disabled_validation_keeps_prompts_and_can_be_enabled", scenario)

    def test_dataset_validation_and_prompt_library_use_one_form(self):
        def scenario(driver, _browser):
            self._open(
                driver,
                "validation",
                model_family="sdxl",
                model_flavour="base-1.0",
                validation_using_datasets=False,
                pretrained_model_name_or_path="stabilityai/stable-diffusion-xl-base-1.0",
            )
            dataset = self._field("validation_using_datasets")
            # Reproduce loading the saved value before the field registry arrives.
            driver.execute_script(
                "const s = Alpine.store('trainer');"
                "s.formValueStore['--validation_using_datasets'] = {kind:'single', value:'false'};"
                "s.applyStoredValues()"
            )
            self.assertFalse(dataset.is_selected())
            self.assertEqual(dataset.get_property("value"), "true")
            dataset.send_keys(Keys.SPACE)
            self.wait.until(EC.text_to_be_present_in_element((By.CLASS_NAME, "ez-mode-form"), "samples and captions"))
            self._field("prompt-library-button-user_prompt_library").send_keys(Keys.ENTER)
            self.wait.until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, "#promptLibraryModal .prompt-library-prompt"))
            )
            driver.switch_to.active_element.send_keys(Keys.ESCAPE)
            self.wait.until(EC.invisibility_of_element_located((By.ID, "promptLibraryModal")))
            driver.find_element(By.CSS_SELECTOR, ".ez-mode-footer button:last-child").send_keys(Keys.ENTER)
            self.wait.until(
                EC.presence_of_element_located((By.CSS_SELECTOR, "[data-search-full-form] #validation_using_datasets"))
            )
            self.assertEqual(driver.find_elements(By.NAME, "validation_using_datasets"), [dataset])
            self.assertTrue(dataset.is_selected())
            self.assertTrue(self._save(driver)["validation_using_datasets"])
            driver.refresh()
            self._ready("validation")
            self.assertTrue(driver.find_element(By.ID, "validation_using_datasets").is_selected())

        self.for_each_browser("test_dataset_validation_and_prompt_library_use_one_form", scenario)
