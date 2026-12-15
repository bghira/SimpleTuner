"""Browser checks for the trainer workspaces and event dock."""

from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from tests.webui_test_base import WebUITestCase


class WorkspaceTestCase(WebUITestCase):
    MAX_BROWSERS = 1

    def open_tab(self, driver, tab, selector):
        driver.get(f"{self.base_url}/web/trainer#{tab}")
        wait = WebDriverWait(driver, 15)
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, selector)))
        self.dismiss_onboarding(driver)
        return wait

    def narrow_screen(self, driver, browser):
        if browser == "chrome":
            driver.execute_cdp_cmd(
                "Emulation.setDeviceMetricsOverride",
                {"width": 320, "height": 640, "deviceScaleFactor": 1, "mobile": False},
            )
            self.addCleanup(driver.execute_cdp_cmd, "Emulation.clearDeviceMetricsOverride", {})
        else:
            size = driver.get_window_size()
            self.addCleanup(driver.set_window_size, size["width"], size["height"])
            driver.set_window_size(320, 820)

    def test_narrow_dataset_tools_fit_and_dock_respects_saved_choice(self):
        self.with_sample_environment()

        def scenario(driver, browser):
            self.narrow_screen(driver, browser)
            wait = self.open_tab(driver, "datasets", "#open-dataset-builder")
            dock = driver.find_element(By.CLASS_NAME, "event-dock")
            self.assertIn("collapsed", dock.get_attribute("class").split())
            tabs = driver.find_element(By.CSS_SELECTOR, "#datasets-tab-content [role=tablist]")
            self.assertLessEqual(tabs.get_property("scrollWidth"), tabs.get_property("clientWidth"))
            dock.find_element(By.CSS_SELECTOR, '[aria-label="Toggle events panel"]').click()
            wait.until(lambda _: "collapsed" not in dock.get_attribute("class").split())
            driver.refresh()
            wait.until(EC.visibility_of_element_located((By.ID, "open-dataset-builder")))
            self.assertNotIn("collapsed", driver.find_element(By.CLASS_NAME, "event-dock").get_attribute("class").split())

        self.for_each_browser("narrow_dataset_tools", scenario)

    def test_worker_registration_and_dock_actions_do_not_overlap(self):
        def scenario(driver, browser):
            self.narrow_screen(driver, browser)
            wait = self.open_tab(driver, "workers", ".worker-empty button")
            launcher = wait.until(EC.element_to_be_clickable((By.ID, "agent-launcher-button")))
            add = driver.find_element(By.CSS_SELECTOR, ".worker-empty button")
            dock = driver.find_element(By.CLASS_NAME, "event-dock")
            self.assertFalse(driver.find_element(By.CLASS_NAME, "worker-counts").is_displayed())
            if "collapsed" in dock.get_attribute("class").split():
                dock.find_element(By.CSS_SELECTOR, '[aria-label="Toggle events panel"]').click()
            for theme in ("dark", "light", "tron"):
                with self.subTest(theme=theme):
                    driver.execute_script("window.applyTheme(arguments[0])", theme)
                    wait.until(
                        lambda d: d.execute_script(
                            """
                            const [add, launcher, dock] = arguments;
                            const rect = add.getBoundingClientRect(), bar = dock.getBoundingClientRect();
                            const point = document.elementFromPoint(rect.right - 6, rect.top + rect.height / 2);
                            return bar.height > 100 && rect.bottom < bar.top && add.contains(point) &&
                                launcher.closest('.event-dock-actions') && launcher.getBoundingClientRect().top >= bar.top;
                            """,
                            add,
                            launcher,
                            dock,
                        )
                    )
            add.click()
            name = wait.until(EC.visibility_of_element_located((By.ID, "worker-name")))
            self.assertEqual(driver.switch_to.active_element, name)
            name.send_keys(Keys.ESCAPE)
            wait.until(lambda d: d.switch_to.active_element == add)
            more = driver.find_element(By.CSS_SELECTOR, '[aria-controls="worker-diagnostics"]')
            more.click()
            diagnostic = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "#worker-diagnostics button")))
            diagnostic.send_keys(Keys.ESCAPE)
            wait.until(lambda d: d.switch_to.active_element == more)
            wait.until(EC.invisibility_of_element(diagnostic))

        self.for_each_browser("worker_registration", scenario)

    def test_theme_preview_ends_on_discard_or_navigation(self):
        self.with_sample_environment()

        def scenario(driver, _browser):
            wait = self.open_tab(driver, "ui_settings", ".theme-tile")
            save = driver.find_element(By.CSS_SELECTOR, ".preference-actions .btn-primary")

            def select(label):
                tile = (By.XPATH, f"//button[contains(@class,'theme-tile')][.//span[text()='{label}']]")
                wait.until(EC.element_to_be_clickable(tile)).send_keys(Keys.ENTER)
                wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".preference-actions .btn-primary")))

            def check_theme(label):
                wait.until(
                    EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".theme-tile[aria-pressed=true] .theme-title"), label)
                )
                self.assertEqual(driver.execute_script("return document.body.dataset.theme"), label.lower())
                self.assertEqual(driver.execute_script("return document.documentElement.dataset.theme"), label.lower())

            check_theme("Dark")
            select("Light")
            check_theme("Light")
            driver.find_element(By.CSS_SELECTOR, ".preference-actions .btn-outline-secondary").send_keys(Keys.ENTER)
            check_theme("Dark")
            self.assertFalse(save.is_enabled())

            select("Tron")
            save.send_keys(Keys.ENTER)
            wait.until(lambda _: not save.is_enabled() and save.text == "Save Preferences")
            driver.refresh()
            wait.until(EC.visibility_of_element_located((By.CLASS_NAME, "theme-tile")))
            self.dismiss_onboarding(driver)
            check_theme("Tron")

            select("Light")
            driver.find_element(By.CSS_SELECTOR, ".tab-btn[data-tab=basic]").click()
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "[data-tab-name=basic]")))
            self.assertEqual(driver.execute_script("return document.body.dataset.theme"), "tron")
            driver.find_element(By.CSS_SELECTOR, ".tab-btn[data-tab=ui_settings]").click()
            check_theme("Tron")

        self.for_each_browser("theme_preview", scenario)

    def test_preferences_title_and_footer_fit_above_the_dock(self):
        def scenario(driver, browser):
            self.narrow_screen(driver, browser)
            wait = self.open_tab(driver, "ui_settings", "#ui-settings-tab-content .theme-tile")
            heading = driver.find_element(By.CSS_SELECTOR, "#ui-settings-tab-content .workspace-header h2")
            self.assertEqual(heading.text, "UI Settings")
            for theme in ("dark", "light", "tron"):
                with self.subTest(theme=theme):
                    driver.execute_script(
                        """
                        window.applyTheme(arguments[0]);
                        window.scrollTo({top: document.documentElement.scrollHeight, behavior: 'instant'});
                        """,
                        theme,
                    )
                    wait.until(
                        lambda d: d.execute_script(
                            """
                            const actions = document.querySelectorAll('.preference-actions button');
                            const dock = document.querySelector('.event-dock').getBoundingClientRect();
                            return actions.length === 2 && [...actions].every(button => {
                                const rect = button.getBoundingClientRect();
                                return rect.left >= 0 && rect.right <= innerWidth && rect.bottom <= dock.top &&
                                    rect.top > 0 && button.scrollWidth <= button.clientWidth + 1;
                            });
                            """
                        )
                    )

        self.for_each_browser("preferences_layout", scenario)

    def test_quota_help_and_cancel_return_to_inventory(self):
        def scenario(driver, browser):
            self.narrow_screen(driver, browser)
            wait = self.open_tab(driver, "quotas", "#quotas-tab-content .workspace-actions")
            help_button = driver.find_element(By.CSS_SELECTOR, '[aria-controls="quota-help"]')
            self.assertFalse(driver.find_element(By.ID, "quota-help").is_displayed())
            help_button.click()
            wait.until(EC.visibility_of_element_located((By.ID, "quota-help")))
            help_button.click()
            add = driver.find_element(By.CSS_SELECTOR, "#quotas-tab-content .workspace-actions .btn-primary")
            add.click()
            cancel = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".admin-editor[open] .btn-secondary")))
            cancel.click()
            wait.until(lambda d: d.switch_to.active_element == add)

        self.for_each_browser("quota_setup", scenario)

    def test_notification_channel_choice_preselects_the_editor(self):
        def scenario(driver, browser):
            self.narrow_screen(driver, browser)
            wait = self.open_tab(driver, "notifications", "#notifications-tab-content .card-body button")
            for channel in ("Email", "Slack", "Webhook"):
                with self.subTest(channel=channel):
                    choice = (By.XPATH, f"//*[@id='notifications-tab-content']//button[normalize-space()='{channel}']")
                    wait.until(EC.element_to_be_clickable(choice)).click()
                    wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, "#channelModal .active"), channel))
                    driver.find_element(By.CSS_SELECTOR, "#channelModal .btn-close").click()
                    wait.until(EC.invisibility_of_element_located((By.ID, "channelModal")))

        self.for_each_browser("notification_setup", scenario)

    def test_audit_export_settings_open_from_header(self):
        def scenario(driver, browser):
            self.narrow_screen(driver, browser)
            wait = self.open_tab(driver, "audit", "#audit-tab-content .audit-dashboard")
            driver.find_element(By.CSS_SELECTOR, "#audit-tab-content [aria-label='Export']").click()
            settings = (By.XPATH, "//button[normalize-space()='Configure SIEM Export']")
            wait.until(EC.element_to_be_clickable(settings)).click()
            cancel = (By.CSS_SELECTOR, "#auditExportOptionsModal .btn-secondary")
            wait.until(EC.element_to_be_clickable(cancel)).click()
            wait.until(EC.invisibility_of_element_located((By.ID, "auditExportOptionsModal")))

        self.for_each_browser("audit_export", scenario)
