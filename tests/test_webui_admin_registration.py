from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import Select, WebDriverWait

from tests.webui_test_base import WebUITestCase


class AdminRegistrationTestCase(WebUITestCase):
    def open_registration(self, driver, fail_load=False):
        driver.get(f"{self.base_url}/web/trainer#basic")
        wait = WebDriverWait(driver, 15)
        wait.until(EC.visibility_of_element_located((By.ID, "basic-tab-content")))
        self.dismiss_onboarding(driver)
        driver.execute_script(
            """
            localStorage.setItem('admin_enterprise_onboarding', JSON.stringify({all_skipped:true}));
            window.registrationWrites = [];
            let failLoad = arguments[0];
            const original = window.fetch.bind(window);
            window.fetch = async (url, options={}) => {
                if (url === '/api/auth/setup/status') return Response.json({needs_setup:false, has_admin:true});
                if (url === '/api/cloud/settings/registration') {
                    if (failLoad) {
                        failLoad = false;
                        return Response.json({}, {status:503});
                    }
                    if (options.method === 'PUT') {
                        registrationWrites.push(JSON.parse(options.body));
                        if (registrationWrites.length === 1) {
                            return Response.json({detail:'Administrator access required.'}, {status:403});
                        }
                    }
                }
                if (url === '/api/cloud/notifications/channels' && options.method === 'POST') {
                    registrationWrites.push('channel');
                    return Response.json({}, {status:403});
                }
                return original(url, options);
            };
            """,
            fail_load,
        )
        driver.find_element(By.CSS_SELECTOR, '.tab-btn[data-tab="users"]').click()
        self.open_admin_tab(wait, "Registration")
        return wait

    @staticmethod
    def click(driver, button):
        driver.execute_script("arguments[0].scrollIntoView({block:'center', behavior:'instant'})", button)
        button.click()

    def open_admin_tab(self, wait, label):
        selector = f"//*[contains(@class,'admin-tabs')]//button[starts-with(normalize-space(), '{label}')]"
        wait.until(EC.element_to_be_clickable((By.XPATH, selector))).click()

    def test_failed_load_and_save_keep_the_confirmed_status_and_retryable_draft(self):
        def scenario(driver, _browser):
            wait = self.open_registration(driver, fail_load=True)
            panel = driver.find_element(By.ID, "registration-panel")
            retry = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "#registration-panel .alert button")))
            self.assertFalse(panel.find_elements(By.ID, "registrationEnabled"))
            retry.click()
            access = Select(wait.until(EC.visibility_of_element_located((By.ID, "registrationEnabled"))))
            level = Select(panel.find_element(By.ID, "registration-level"))
            status = panel.find_element(By.ID, "registration-status")
            save = panel.find_element(By.CSS_SELECTOR, "[type=submit]")
            self.assertIn("closed", status.text)
            self.assertFalse(panel.find_element(By.ID, "registration-level").is_enabled())
            self.assertFalse(save.is_enabled())
            access.select_by_value("true")
            level.select_by_value("viewer")
            self.assertEqual(driver.execute_script("return registrationWrites"), [])
            self.click(driver, save)
            error = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "#registration-panel form [role=alert]")))
            self.assertIn("Administrator access required", error.text)
            self.assertIn("closed", status.text)
            self.open_admin_tab(wait, "Users")
            self.open_admin_tab(wait, "Registration")
            self.assertEqual(access.first_selected_option.get_attribute("value"), "true")
            self.assertEqual(level.first_selected_option.text, "viewer")
            self.click(driver, save)
            wait.until(lambda _: "open" in status.text and "viewer" in status.text)
            self.assertEqual(
                driver.execute_script("return registrationWrites"), [{"enabled": True, "default_level": "viewer"}] * 2
            )
            self.assertFalse(save.is_enabled())
            self.assertFalse(error.is_displayed())
            driver.find_element(By.CSS_SELECTOR, '.tab-btn[data-tab="users"]').click()
            wait.until(EC.staleness_of(panel))
            self.open_admin_tab(wait, "Registration")
            wait.until(EC.text_to_be_present_in_element((By.ID, "registration-status"), "viewer"))

        self.for_each_browser("admin_registration_save", scenario)

    def test_configure_email_opens_notifications_once_without_writing(self):
        def scenario(driver, _browser):
            wait = self.open_registration(driver)
            access = Select(wait.until(EC.visibility_of_element_located((By.ID, "registrationEnabled"))))
            access.select_by_value("true")
            email = driver.find_element(By.ID, "registration-email")
            self.click(driver, email)
            wait.until(EC.alert_is_present()).dismiss()
            self.assertEqual(access.first_selected_option.get_attribute("value"), "true")
            self.click(driver, driver.find_element(By.XPATH, "//button[normalize-space()='Discard changes']"))
            self.assertEqual(access.first_selected_option.get_attribute("value"), "false")
            email.send_keys(Keys.ENTER)
            modal = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "#channelModal.show")))
            self.assertEqual(modal.accessible_name, "Add Notification Channel")
            self.assertEqual(modal.find_element(By.CSS_SELECTOR, ".channel-type-btn.active").text, "Email (SMTP)")
            self.assertTrue(modal.find_element(By.CSS_SELECTOR, "[x-model='channelForm.smtp_host']").is_displayed())
            self.assertTrue(driver.current_url.endswith("#notifications"))
            self.assertNotIn("add-channel", driver.current_url)
            modal.send_keys(Keys.ESCAPE)
            wait.until(EC.invisibility_of_element(modal))
            self.assertEqual(driver.execute_script("return registrationWrites"), [])
            driver.refresh()
            wait.until(EC.visibility_of_element_located((By.ID, "notifications-tab-content")))
            wait.until(
                lambda d: d.execute_script(
                    "return !!Alpine.$data(document.querySelector('#notifications-tab-content')).channelModal"
                )
            )
            self.assertFalse(driver.find_element(By.ID, "channelModal").is_displayed())

        self.for_each_browser("admin_registration_email", scenario)
