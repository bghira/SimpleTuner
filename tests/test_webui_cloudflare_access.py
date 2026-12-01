from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from tests.webui_test_base import WebUITestCase


class AccessCheckBrowserTest(WebUITestCase):
    MAX_BROWSERS = 1

    def test_access_and_worker_results(self):
        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#workers")
            wait = WebDriverWait(driver, 10)
            toggle = wait.until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, "#workers-tab-content #remote-access-settings > summary"))
            )
            self.dismiss_onboarding(driver)
            toggle.click()
            self.assertTrue(driver.find_element(By.ID, "remote-access-hostname").is_displayed())
            driver.find_element(By.LINK_TEXT, "Manage Users").click()
            wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "#admin-tab-content")))
            driver.back()
            toggle = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "#remote-access-settings > summary")))
            if not driver.find_element(By.ID, "remote-access-settings").get_property("open"):
                toggle.click()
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
            details = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "#remote-access-settings details")))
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
