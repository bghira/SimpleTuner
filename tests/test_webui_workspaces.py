"""Browser checks for the trainer workspaces and event dock."""

from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import Select, WebDriverWait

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
            wait = self.open_tab(driver, "ui_settings", "#settings-tab-appearance")
            driver.find_element(By.ID, "settings-tab-appearance").click()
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
            wait.until(EC.element_to_be_clickable((By.ID, "settings-tab-appearance"))).click()
            check_theme("Tron")

        self.for_each_browser("theme_preview", scenario)

    def test_validation_history_setting_persists_and_rejects_invalid_steps(self):
        self.with_sample_environment()

        def scenario(driver, browser):
            wait = self.open_tab(driver, "ui_settings", "#settings-tab-configuration")
            field = (By.ID, "ui-validation-history-steps")
            save = (By.CSS_SELECTOR, ".preference-actions .btn-primary")
            driver.find_element(By.CSS_SELECTOR, "[data-mode=easy]").send_keys(Keys.ENTER)
            steps = wait.until(EC.visibility_of_element_located(field))
            self.assertEqual(steps.get_property("value"), "32")
            self.assertFalse(driver.find_element(*save).is_enabled())
            steps.clear()
            steps.send_keys("0")
            driver.find_element(By.ID, "settings-tab-appearance").send_keys(Keys.ENTER)
            wait.until(EC.element_to_be_clickable(save)).send_keys(Keys.ENTER)
            wait.until(lambda d: d.switch_to.active_element == steps)
            steps.clear()
            steps.send_keys("20")
            wait.until(EC.element_to_be_clickable(save)).send_keys(Keys.ENTER)
            wait.until(lambda d: not d.find_element(*save).is_enabled())
            driver.refresh()
            steps = wait.until(EC.visibility_of_element_located(field))
            self.assertEqual(steps.get_property("value"), "20")
            self.dismiss_onboarding(driver)
            driver.find_element(By.CSS_SELECTOR, "[data-mode=full]").send_keys(Keys.ENTER)
            steps.clear()
            steps.send_keys("32")
            self.narrow_screen(driver, browser)
            button = wait.until(EC.element_to_be_clickable(save))
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'})", button)
            button.click()
            wait.until(lambda d: not d.find_element(*save).is_enabled())

        self.for_each_browser("validation_history_setting", scenario)

    def test_settings_navigation_modes_and_saved_draft(self):
        self.with_sample_environment()

        def scenario(driver, _browser):
            wait = self.open_tab(driver, "ui_settings", "#settings-tab-configuration")

            def find(selector):
                return driver.find_element(By.CSS_SELECTOR, selector)

            def press(selector):
                wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector))).send_keys(Keys.ENTER)

            sidebar = find(".nav-section-bottom")
            self.assertEqual(sidebar.find_element(By.CLASS_NAME, "nav-section-title").text.lower(), "administration")
            self.assertEqual(sidebar.find_elements(By.CLASS_NAME, "tab-btn")[-1].text, "Settings")
            self.assertEqual(len(driver.find_elements(By.CSS_SELECTOR, ".tab-btn[data-tab=ui_settings]")), 1)
            root = find("#ui-settings-tab-content")
            tabs = root.find_elements(By.CSS_SELECTOR, "[role=tab]")
            self.assertEqual([t.text for t in tabs], ["Configuration", "Appearance", "Backups", "GPU Workers"])
            for tab in tabs:
                panel = driver.find_element(By.ID, tab.get_attribute("aria-controls"))
                self.assertEqual(panel.get_attribute("aria-labelledby"), tab.get_attribute("id"))

            press("[data-mode=easy]")
            wait.until(EC.invisibility_of_element_located((By.ID, "ui-event-interval")))
            jobs = find("#ui-progress-visible-jobs")
            jobs.clear()
            jobs.send_keys("0")
            tabs[0].send_keys(Keys.ARROW_RIGHT)
            wait.until(lambda d: d.switch_to.active_element == tabs[1] and find("#settings-panel-appearance").is_displayed())
            press(".preference-actions .btn-primary")
            wait.until(lambda d: d.switch_to.active_element == jobs)
            jobs.clear()
            jobs.send_keys("7")
            press("[data-mode=full]")
            wait.until(EC.visibility_of_element_located((By.ID, "ui-event-interval")))
            find("#ui-admin-tab-enabled").send_keys(Keys.SPACE)
            press("#settings-tab-backups")
            wait.until(EC.visibility_of_element_located((By.ID, "ui-git-branch"))).send_keys("release")
            tabs[2].send_keys(Keys.END)
            wait.until(lambda d: d.switch_to.active_element == tabs[3] and find("#ui-cloud-webhook-url").is_displayed())
            Select(find("#ui-cloud-data-consent")).select_by_value("deny")
            press("[data-mode=easy]")
            wait.until(EC.invisibility_of_element_located((By.ID, "ui-cloud-webhook-url")))
            press(".preference-actions .btn-primary")
            wait.until(lambda _: not find(".preference-actions .btn-primary").is_enabled())
            driver.refresh()
            wait.until(EC.visibility_of_element_located((By.ID, "ui-cloud-data-consent")))
            self.dismiss_onboarding(driver)
            self.assertEqual(find("#ui-cloud-data-consent").get_property("value"), "deny")
            self.assertTrue(find(".tab-btn[data-tab=ui_settings]").is_displayed())
            self.assertFalse(find(".tab-btn[data-tab=workers]").is_displayed())
            press("#settings-tab-backups")
            self.assertFalse(find("#ui-git-branch").is_displayed())
            press("[data-mode=full]")
            branch = wait.until(EC.visibility_of_element_located((By.ID, "ui-git-branch")))
            self.assertEqual(branch.get_property("value"), "release")
            press("#settings-tab-configuration")
            self.assertEqual(find("#ui-progress-visible-jobs").get_property("value"), "7")
            find("#ui-admin-tab-enabled").send_keys(Keys.SPACE)
            press(".preference-actions .btn-primary")
            press("#settings-tab-workers")
            workers = wait.until(EC.visibility_of_element_located((By.ID, "settings-panel-workers")))
            self.assertNotIn("Manage GPU Workers", workers.text)
            press(".tab-btn[data-tab=workers]")
            wait.until(EC.visibility_of_element_located((By.ID, "workers-tab-content")))

        self.for_each_browser("settings_sections", scenario)

    def test_settings_remains_available_to_non_admins(self):
        self.with_sample_environment()

        def scenario(driver, _browser):
            wait = self.open_tab(driver, "basic", "#basic-tab-content")
            driver.execute_script(
                """
                const auth = Alpine.store('cloudAuth');
                auth.currentUser = {...auth.currentUser, is_admin: false};
                auth.authStatus.inUse = true;
                """
            )
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".tab-btn[data-tab=users]")))
            driver.find_element(By.CSS_SELECTOR, ".tab-btn[data-tab=ui_settings]").click()
            wait.until(EC.element_to_be_clickable((By.ID, "settings-tab-appearance"))).click()
            wait.until(EC.visibility_of_element_located((By.CLASS_NAME, "theme-tile")))
            self.assertFalse(driver.find_element(By.CSS_SELECTOR, ".tab-btn[data-tab=workers]").is_displayed())

        self.for_each_browser("settings_non_admin", scenario)

    def test_hardware_link_opens_shared_gpu_selection(self):
        self.with_sample_environment()

        def scenario(driver, _browser):
            link = '#hardware-tab-content a[href="?settings=workers#ui_settings"]'
            wait = self.open_tab(driver, "hardware", link)
            wait.until(lambda d: d.execute_script("return !Alpine.store('trainer').gpuInventory.loading"))
            driver.execute_script(
                """
                Alpine.store('trainer').gpuInventory.devices = [
                    {index: 0, name: 'First accelerator', memory_gb: 24},
                    {index: 1, name: 'Second accelerator', memory_gb: 48}
                ];
                """
            )
            driver.find_element(By.CSS_SELECTOR, link).send_keys(Keys.ENTER)
            manual = wait.until(EC.element_to_be_clickable((By.ID, "ui-accelerate-mode-manual")))
            self.assertFalse(driver.execute_script("return Alpine.store('trainer').formDirty"))
            manual.send_keys(Keys.SPACE)
            choices = (By.CSS_SELECTOR, "#settings-panel-workers .gpu-id-options input")
            wait.until(EC.element_to_be_clickable(choices))
            first, second = driver.find_elements(*choices)
            self.assertFalse(first.is_selected())
            second.send_keys(Keys.SPACE)
            self.assertFalse(driver.execute_script("return Alpine.store('trainer').formDirty"))
            self.assertFalse(
                driver.execute_script(
                    """
                    const trainer = Alpine.store('trainer');
                    trainer.captureFormValues();
                    const data = new FormData(document.getElementById('trainer-form'));
                    trainer.ensureCompleteFormData(data);
                    return data.has('ui-accelerate-mode') || data.has('--ui-accelerate-mode');
                    """
                )
            )
            button = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".preference-actions .btn-primary")))
            button.send_keys(Keys.ENTER)
            wait.until(lambda _: not button.is_enabled() and second.is_selected())
            wait.until(
                lambda d: d.execute_script(
                    "return Alpine.store('trainer').defaults.accelerate_overrides?.device_ids?.join(',') === '1'"
                )
            )
            driver.refresh()
            wait.until(EC.element_to_be_clickable(choices))
            self.dismiss_onboarding(driver)
            self.assertTrue(driver.find_element(By.ID, "ui-accelerate-mode-manual").is_selected())
            self.assertIn("GPU 1", driver.find_element(By.CSS_SELECTOR, "#settings-panel-workers .gpu-id-options").text)
            self.assertTrue(any(device.is_selected() for device in driver.find_elements(*choices)))

        self.for_each_browser("settings_gpu_defaults", scenario)

    def test_preferences_title_and_footer_fit_above_the_dock(self):
        def scenario(driver, browser):
            self.narrow_screen(driver, browser)
            wait = self.open_tab(driver, "ui_settings", "#settings-tab-configuration")
            heading = driver.find_element(By.CSS_SELECTOR, "#ui-settings-tab-content .workspace-header h2")
            self.assertEqual(heading.text, "Settings")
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
                            const root = document.getElementById('ui-settings-tab-content');
                            const tabs = root.querySelector('[role=tablist]');
                            if (root.scrollWidth > root.clientWidth || tabs.scrollWidth > tabs.clientWidth) return false;
                            const actions = root.querySelectorAll('.preference-actions button');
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

    def test_audit_downloads_use_the_filtered_audit_api(self):
        def scenario(driver, browser):
            wait = self.open_tab(driver, "audit", "#audit-tab-content .audit-dashboard")
            driver.execute_script(
                """
                window.exportsSeen = [];
                window.auditRequests = [];
                const fetch = window.fetch.bind(window);
                window.fetch = async (input, options) => {
                    const response = await fetch(input, options);
                    const url = new URL(response.url);
                    if (url.pathname.startsWith('/api/audit')) {
                        window.auditRequests.push([url.pathname, response.status, url.searchParams.get('target_id')]);
                    }
                    return response;
                };
                const createURL = URL.createObjectURL.bind(URL);
                URL.createObjectURL = blob => {
                    blob.text().then(text => window.exportsSeen.push([blob.type, text]));
                    return createURL(blob);
                };
                document.addEventListener('click', e => {
                    if (e.target.matches('a[download]')) e.preventDefault();
                }, true);
                """
            )
            target = driver.find_element(By.CSS_SELECTOR, '#audit-tab-content [aria-label="Target ID"]')
            target.send_keys("fixture-no-matches")
            wait.until(lambda d: d.execute_script("return window.auditRequests.some(r => r[2] === 'fixture-no-matches')"))
            for index, label in enumerate(("JSON", "CSV"), start=1):
                if label == "CSV":
                    driver.find_element(
                        By.CSS_SELECTOR, '#audit-tab-content [aria-label="Show security events only"]'
                    ).click()
                    wait.until(lambda d: d.execute_script("return window.auditRequests.at(-1)[0] === '/api/audit/security'"))
                driver.execute_script("window.auditRequests = []")
                driver.find_element(By.CSS_SELECTOR, "#audit-tab-content [aria-label='Export']").click()
                choice = (By.XPATH, f"//button[normalize-space()='Export {label}']")
                wait.until(EC.element_to_be_clickable(choice)).click()
                requests = wait.until(
                    lambda d: d.execute_script("return window.auditRequests.length && window.auditRequests")
                )
                self.assertEqual(requests[-1][1:], [200, "fixture-no-matches"])
                wait.until(lambda d: d.execute_script("return window.exportsSeen.length") == index)
            downloads = driver.execute_script("return window.exportsSeen")
            self.assertEqual(downloads[0], ["application/json", "[]"])
            self.assertEqual(downloads[1][0], "text/csv")
            self.assertTrue(downloads[1][1].startswith("id,timestamp,event_type,"))

        self.for_each_browser("audit_downloads", scenario)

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
