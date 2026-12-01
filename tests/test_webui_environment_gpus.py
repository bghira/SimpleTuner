from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from tests.webui_test_base import WebUITestCase


class EnvironmentGPUSelectionTest(WebUITestCase):
    MAX_BROWSERS = 1

    def test_hardware_inherits_and_saves_environment_gpu_selection(self):
        self.with_sample_environment()

        def scenario(driver, _browser):
            wait = WebDriverWait(driver, 12)
            driver.get(f"{self.base_url}/web/trainer#hardware")
            self.dismiss_onboarding(driver)

            def open_hardware():
                wait.until(EC.presence_of_element_located((By.ID, "hardware-tab-content")))
                field = wait.until(EC.presence_of_element_located((By.ID, "use-global-gpu-defaults")))
                section = driver.execute_script("return arguments[0].closest('.collapse')", field)
                header = driver.find_element(
                    By.CSS_SELECTOR, f"#hardware-tab-content button[data-bs-target='#{section.get_attribute('id')}']"
                )
                dismiss = driver.find_element(By.CSS_SELECTOR, "#hardware-tab-content .hero-dismiss-btn")
                wait.until(lambda d: dismiss.is_displayed() or header.is_displayed())
                if dismiss.is_displayed():
                    driver.execute_script("arguments[0].scrollIntoView({block:'center'})", dismiss)
                    self.dismiss_onboarding(driver)
                    driver.execute_script("arguments[0].click()", dismiss)
                wait.until(lambda d: header.is_displayed())
                if header.get_attribute("aria-expanded") == "false":
                    driver.execute_script("arguments[0].scrollIntoView({block:'center'})", header)
                    driver.execute_script("arguments[0].click()", header)
                return wait.until(EC.visibility_of_element_located((By.ID, "use-global-gpu-defaults")))

            toggle = open_hardware()
            count = driver.find_element(By.ID, "num_processes")
            self.assertTrue(toggle.is_selected())
            self.assertFalse(count.is_enabled())
            driver.execute_script("arguments[0].scrollIntoView({block:'center'})", toggle)
            self.dismiss_onboarding(driver)
            toggle.click()
            self.assertTrue(count.is_enabled())
            count.clear()
            count.send_keys("3")
            wait.until(lambda d: d.execute_script("return Alpine.store('trainer').formDirty"))
            driver.execute_async_script(
                """
                const done=arguments[0];
                Alpine.store('trainer').doSaveConfig({preserveDefaults:true,createBackup:false}).then(done);
            """
            )
            driver.refresh()
            toggle = open_hardware()
            self.assertFalse(toggle.is_selected())
            self.assertEqual(driver.find_element(By.ID, "num_processes").get_property("value"), "3")
            driver.execute_script("Alpine.store('trainer').gpuInventory.devices = [{index: 2, name: 'Fixture GPU'}]")
            device = wait.until(
                EC.element_to_be_clickable((By.XPATH, "//fieldset//label[contains(., 'Fixture GPU')]/input"))
            )
            self.dismiss_onboarding(driver)
            driver.execute_script("arguments[0].scrollIntoView({block:'center'})", device)
            device.click()
            self.assertEqual(driver.find_element(By.ID, "num_processes").get_property("value"), "1")
            driver.execute_async_script(
                "Alpine.store('trainer').doSaveConfig({preserveDefaults:true,createBackup:false}).then(arguments[0]);"
            )
            driver.refresh()
            toggle = open_hardware()
            selected = wait.until(
                EC.presence_of_element_located((By.XPATH, "//fieldset//label[contains(., 'GPU 2')]/input"))
            )
            self.assertTrue(selected.is_selected())

            driver.execute_script("arguments[0].scrollIntoView({block:'center'})", toggle)
            self.dismiss_onboarding(driver)
            toggle.click()
            self.assertFalse(driver.find_element(By.ID, "num_processes").is_enabled())
            driver.execute_async_script(
                "Alpine.store('trainer').doSaveConfig({preserveDefaults:true,createBackup:false}).then(arguments[0]);"
            )
            driver.refresh()
            self.assertTrue(open_hardware().is_selected())

        self.for_each_browser("environment_gpu_selection", scenario)
