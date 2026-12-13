from itertools import pairwise

from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from tests.webui_test_base import WebUITestCase


class AccessCheckBrowserTest(WebUITestCase):
    MAX_BROWSERS = 1

    def test_access_and_worker_results(self):
        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#workers")
            wait = WebDriverWait(driver, 10)
            trigger = (By.CSS_SELECTOR, "#workers-tab-content button[aria-controls='worker-remote-access']")
            button = wait.until(EC.element_to_be_clickable(trigger))
            dialog = driver.find_element(By.ID, "worker-remote-access")
            self.assertFalse(dialog.is_displayed())
            toolbar = driver.find_elements(By.CSS_SELECTOR, "#workers-tab-content .admin-header button")
            labels = [b.text for b in toolbar if b.is_displayed()]
            self.assertIn(("Remote access", "Add Worker"), list(pairwise(labels)))
            self.dismiss_onboarding(driver)
            button.click()
            self.assertTrue(driver.execute_script("return arguments[0].matches(':modal')", dialog))
            self.assertTrue(dialog.find_element(By.ID, "remote-access-hostname").is_displayed())
            driver.switch_to.active_element.send_keys(Keys.ESCAPE)
            wait.until(EC.invisibility_of_element(dialog))
            self.assertEqual(driver.switch_to.active_element, button)
            button.click()
            dialog.find_element(By.CSS_SELECTOR, "[aria-label='Close remote access']").click()
            wait.until(EC.invisibility_of_element(dialog))
            button.click()
            dialog.find_element(By.LINK_TEXT, "Manage Users").click()
            wait.until(EC.presence_of_element_located((By.ID, "admin-tab-content")))
            driver.back()
            wait.until(EC.element_to_be_clickable(trigger)).click()
            driver.execute_script(
                """
                const original=window.fetch.bind(window);
                window.fetch=(url,opts)=>{
                    if (url === '/api/system/remote-access') return Promise.resolve(Response.json({enabled:true,hostname:'training.example.org',remembered:true,installed:true}));
                    if (url === '/api/users/meta/auth-status') return Promise.resolve(Response.json({in_use:true}));
                    if (url === '/api/system/remote-access/diagnostics') return Promise.resolve(Response.json({
                        'Local connector':'Ready','Cloudflare connections':'Disconnected','DNS route':'DNS record missing','Logpush':'Permission denied'}));
                    if (url === '/api/system/remote-access/access-check') return Promise.resolve(Response.json({
                        hostname:'training.example.org',coverage:'Matching destinations',applications:[{application:'Trainer',destination:'training.example.org/web'}],
                        browser:'Cloudflare Access sign-in required',worker:'Reached SimpleTuner'}));
                    return original(url,opts);
                };
            """
            )
            driver.execute_async_script("Alpine.store('cloudAuth').loadAuthStatus().then(arguments[0])")
            details = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "#worker-remote-access details")))
            for selector in ("summary", "button"):
                elem = details.find_element(By.CSS_SELECTOR, selector)
                driver.execute_script("arguments[0].scrollIntoView({block:'center'})", elem)
                elem.click()
            wait.until(lambda d: "Trainer — training.example.org/web" in details.text)
            self.assertIn("WebUI login · Cloudflare Access sign-in required", details.text)
            self.assertIn("Worker stream authentication · Reached SimpleTuner", details.text)
            button = details.find_element(By.XPATH, ".//button[contains(., 'Run connector diagnostics')]")
            driver.execute_script("arguments[0].scrollIntoView({block:'center'})", button)
            button.click()
            wait.until(lambda d: "DNS record missing" in details.text)
            self.assertIn("Permission denied", details.text)
            self.assertIn("Disconnected", details.text)

        self.for_each_browser("cloudflare_access", scenario)
