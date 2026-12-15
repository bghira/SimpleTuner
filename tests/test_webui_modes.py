import json

from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from tests.webui_test_base import WebUITestCase


class FormModeTestCase(WebUITestCase):
    def setUp(self):
        super().setUp()
        self.with_sample_environment()
        self.config = self.config_dir / "test-config" / "config.json"

    def open_tab(self, driver, tab):
        driver.get(f"{self.base_url}/web/trainer#{tab}")
        return self.wait_for_form(driver, tab)

    def wait_for_form(self, driver, tab):
        wait = WebDriverWait(driver, 15)
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, f"#{tab}-tab-content .form-mode-selector")))
        wait.until(
            lambda d: d.execute_script(
                "const t = Alpine.store('trainer');"
                "return t.activeEnvironment === 'test-config' && t.activeEnvironmentConfig && !t._suppressDirtyTracking"
            )
        )
        self.dismiss_onboarding(driver)
        return wait

    def test_mode_buttons_keep_keyboard_focus_and_persist_per_tab(self):
        def scenario(driver, _browser):
            for tab in ("basic", "hardware", "model", "training", "validation", "publishing"):
                with self.subTest(tab=tab):
                    wait = self.open_tab(driver, tab)
                    easy, full = driver.find_elements(By.CSS_SELECTOR, ".form-mode-selector button")
                    self.assertEqual([easy.text, full.text], ["Easy Mode", "Full Form"])
                    self.assertEqual(easy.get_attribute("aria-pressed"), "true")
                    full.send_keys(Keys.SPACE)
                    wait.until(lambda _: full.get_attribute("aria-pressed") == "true")
                    self.assertEqual(driver.switch_to.active_element, full)
                    self.assertEqual(easy.get_attribute("aria-pressed"), "false")
                    self.assertFalse(driver.execute_script("return Alpine.store('trainer').formDirty"))
            driver.refresh()
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "[data-mode=full][aria-pressed=true]")))
            self.dismiss_onboarding(driver)
            easy = driver.find_element(By.CSS_SELECTOR, "[data-mode=easy]")
            easy.send_keys(Keys.ENTER)
            wait.until(lambda _: easy.get_attribute("aria-pressed") == "true")
            self.assertEqual(driver.switch_to.active_element, easy)

        self.for_each_browser("form_mode_keyboard", scenario)

    def search_for_field(self, driver, wait, query, target):
        search = driver.find_element(By.ID, "sidebar-search")
        search.clear()
        search.send_keys(query)
        result = f"//div[contains(@class,'search-result-title') and contains(.,'{query}')]"
        wait.until(EC.element_to_be_clickable((By.XPATH, result))).click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, f"#{target}.search-highlighted-field-primary")))
        wait.until(lambda d: d.switch_to.active_element.get_attribute("id") == target)

    def test_search_keeps_training_edits_and_focus_above_expanded_event_dock(self):
        def scenario(driver, _browser):
            driver.set_window_size(1280, 800)
            driver.get(f"{self.base_url}/health")
            driver.execute_script("localStorage.setItem('eventDockHeight', '420')")
            wait = self.open_tab(driver, "basic")
            batch = driver.find_element(By.ID, "train_batch_size")
            batch.clear()
            batch.send_keys("7", Keys.TAB)
            for query, target in (("Max Gradient Norm", "max_grad_norm"), ("Training Batch Size", "train_batch_size")):
                with self.subTest(query=query):
                    self.search_for_field(driver, wait, query, target)
                    wait.until(
                        lambda d: d.execute_script(
                            """
                            const field = document.activeElement;
                            const rect = field.getBoundingClientRect();
                            const top = document.querySelector('.topbar').getBoundingClientRect().bottom;
                            const bottom = document.querySelector('.event-dock').getBoundingClientRect().top;
                            return field.id === arguments[0] && rect.top >= top && rect.bottom <= bottom
                                && document.elementFromPoint(rect.x + rect.width / 2, rect.y + rect.height / 2) === field;
                            """,
                            target,
                        ),
                        f"{query} must be visible between the topbar and the event dock",
                    )
            self.assertEqual(driver.find_element(By.ID, "train_batch_size").get_property("value"), "7")
            self.assertTrue(driver.execute_script("return Alpine.store('trainer').formDirty"))

        self.for_each_browser("form_mode_search_dock", scenario)

    def test_search_reveals_collapsed_advanced_and_composite_fields_without_saving_mode(self):
        def scenario(driver, _browser):
            wait = self.open_tab(driver, "basic")
            for query, target in (
                ("Training GPUs", "use-global-gpu-defaults"),
                ("Repository ID", "repo-name-input"),
                ("Extra Accelerate Flags", "accelerate_extra_args"),
                ("Max Gradient Norm", "max_grad_norm"),
            ):
                with self.subTest(query=query):
                    self.search_for_field(driver, wait, query, target)
                    self.assertFalse(driver.execute_script("return Alpine.store('trainer').formDirty"))
                    driver.find_element(By.CSS_SELECTOR, ".tab-btn[data-tab='basic']").click()
                    wait.until(EC.visibility_of_element_located((By.ID, "basic-tab-content")))
            for tab in ("hardware", "publishing", "training"):
                self.open_tab(driver, tab)
                self.assertEqual(
                    driver.find_element(By.CSS_SELECTOR, "[data-mode=easy]").get_attribute("aria-pressed"), "true"
                )

        self.for_each_browser("form_mode_search", scenario)

    def test_publishing_selection_survives_modes_save_and_reload(self):
        self.config.write_text(json.dumps({**json.loads(self.config.read_text()), "--post_upload_script": "example.sh"}))

        def scenario(driver, _browser):
            wait = self.open_tab(driver, "publishing")
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".form-mode-overrides"), "Post-upload Script"))
            upload = driver.find_element(By.ID, "push_to_hub")
            self.assertFalse(upload.is_selected())
            repo = driver.find_element(By.ID, "repo-name-input")
            self.assertFalse(repo.is_displayed())
            save = driver.find_element(By.CSS_SELECTOR, "button[aria-label='Save configuration']")
            upload.click()
            wait.until(lambda _: save.is_enabled() and repo.is_displayed())
            driver.execute_script("arguments[0].scrollIntoView({block:'center'})", repo)
            repo.send_keys("team/example")
            full = driver.find_element(By.CSS_SELECTOR, "[data-mode=full]")
            driver.execute_script("arguments[0].scrollIntoView({block:'center'})", full)
            full.click()
            self.assertEqual(repo, driver.find_element(By.ID, "repo-name-input"))
            self.assertEqual(driver.find_element(By.ID, "hub_model_id").get_property("value"), "team/example")
            driver.find_element(By.CSS_SELECTOR, "[data-mode=easy]").click()
            self.assertEqual(upload, driver.find_element(By.ID, "push_to_hub"))
            driver.find_element(By.CSS_SELECTOR, ".tab-btn[data-tab='hardware']").click()
            wait.until(EC.visibility_of_element_located((By.ID, "use-global-gpu-defaults")))
            driver.find_element(By.CSS_SELECTOR, ".tab-btn[data-tab='publishing']").click()
            repo = wait.until(EC.visibility_of_element_located((By.ID, "repo-name-input")))
            self.assertEqual(repo.get_property("value"), "example")
            wait.until(EC.element_to_be_clickable((By.ID, "push_checkpoints_to_hub")))
            wait.until(EC.element_to_be_clickable((By.ID, "model_card_private")))
            save.click()
            wait.until(EC.element_to_be_clickable((By.ID, "confirmSaveConfigButton"))).click()
            wait.until(lambda _: not save.is_enabled())
            saved = json.loads(self.config.read_text())
            self.assertEqual(saved["hub_model_id"], "team/example")
            self.assertEqual(saved["post_upload_script"], "example.sh")
            driver.refresh()
            self.wait_for_form(driver, "publishing")
            repo = wait.until(EC.visibility_of_element_located((By.ID, "repo-name-input")))
            self.assertEqual(repo.get_property("value"), "example")
            upload = driver.find_element(By.ID, "push_to_hub")
            self.assertTrue(upload.is_selected())
            upload.click()
            wait.until(EC.invisibility_of_element(repo))
            save = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "button[aria-label='Save configuration']")))
            save.click()
            wait.until(EC.element_to_be_clickable((By.ID, "confirmSaveConfigButton"))).click()
            wait.until(lambda _: not save.is_enabled())
            self.assertIn(json.loads(self.config.read_text()).get("push_to_hub", False), (False, "false"))

        self.for_each_browser("form_mode_publishing", scenario)

    def test_connecting_a_hub_account_keeps_upload_opt_in(self):
        def scenario(driver, _browser):
            wait = self.open_tab(driver, "publishing")
            connect = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "#section-authentication .btn-primary")))
            connect.click()
            token = wait.until(EC.visibility_of_element_located((By.ID, "hf-token-input")))
            self.assertEqual(driver.switch_to.active_element, token)
            token.send_keys("fixture", Keys.ESCAPE)
            wait.until(EC.invisibility_of_element(token))
            self.assertEqual(driver.switch_to.active_element, connect)
            wait.until(lambda _: token.get_property("value") == "")
            driver.execute_script(
                """
                const fetch = ApiClient.fetch.bind(ApiClient);
                ApiClient.fetch = (url, ...args) => {
                    if (url === '/api/publishing/token/save') return Promise.resolve(Response.json({valid:true, username:'demo'}));
                    if (url === '/api/publishing/namespaces') return Promise.resolve(Response.json({namespaces:['demo']}));
                    return fetch(url, ...args);
                };
                """
            )
            connect.click()
            wait.until(EC.visibility_of(token)).send_keys("fixture", Keys.ENTER)
            wait.until(EC.text_to_be_present_in_element((By.ID, "section-authentication"), "Connected as demo"))
            self.assertFalse(driver.find_element(By.ID, "push_to_hub").is_selected())
            self.assertFalse(driver.find_element(By.ID, "repo-name-input").is_displayed())
            self.assertFalse(driver.execute_script("return Alpine.store('trainer').formDirty"))

        self.for_each_browser("form_mode_hub_consent", scenario)
