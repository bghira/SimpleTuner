from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import Select, WebDriverWait

from tests.webui_test_base import WebUITestCase


class AdminProvidersTestCase(WebUITestCase):
    def test_provider_summaries_and_name_based_actions(self):
        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#basic")
            wait = WebDriverWait(driver, 15)
            wait.until(EC.visibility_of_element_located((By.ID, "basic-tab-content")))
            self.dismiss_onboarding(driver)
            driver.execute_script(
                """
                localStorage.setItem('admin_enterprise_onboarding', JSON.stringify({all_skipped:true}));
                const providers = [
                    {name:'Studio SSO', type:'oidc', enabled:true, auto_create_users:false},
                    {name:'Directory & Staff', type:'ldap', enabled:true, auto_create_users:true},
                    {name:'Research', type:'oidc', enabled:false, auto_create_users:true},
                ];
                window.providerCalls = [];
                const original = window.fetch.bind(window);
                window.fetch = async (url, options={}) => {
                    if (url === '/api/auth/setup/status') return Response.json({needs_setup:false, has_admin:true});
                    if (typeof url !== 'string' || !url.startsWith('/api/auth/external/')) return original(url, options);
                    if (!options.method || options.method === 'GET') return Response.json({providers});
                    const body = options.body ? JSON.parse(options.body) : null;
                    providerCalls.push([options.method,url,body]);
                    if (options.method === 'PATCH') {
                        if (providerCalls.length === 1) return Response.json({detail:'Try again'}, {status:409});
                        providers[0].enabled = body.enabled;
                    }
                    if (options.method === 'DELETE') providers.splice(1,1);
                    return Response.json({success:true, latency_ms:15});
                };
                """
            )

            def field(selector):
                return wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, selector)))

            def click(selector):
                element = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))
                if not selector.startswith("#auth-provider-editor"):
                    driver.execute_script("arguments[0].scrollIntoView({block:'center', behavior:'instant'})", element)
                element.click()

            def call(count):
                wait.until(lambda d: d.execute_script("return providerCalls.length") == count)
                return driver.execute_script("return providerCalls.at(-1)")

            click('.tab-btn[data-tab="users"]')
            tab = "//*[contains(@class,'admin-tabs')]//button[starts-with(normalize-space(),'Auth Providers')]"
            wait.until(EC.element_to_be_clickable((By.XPATH, tab))).click()
            field("#auth-providers li:nth-of-type(3)")
            rows = driver.find_elements(By.CSS_SELECTOR, "#auth-providers li")
            self.assertEqual(
                [r.find_element(By.TAG_NAME, "strong").text for r in rows], ["Studio SSO", "Directory & Staff", "Research"]
            )
            self.assertEqual([r.find_element(By.CLASS_NAME, "badge").text for r in rows], ["OIDC", "LDAP", "OIDC"])
            endpoint = "/api/auth/external/providers"
            submit = "#auth-provider-editor [type=submit]"
            click('#auth-providers button[title="Edit"]')
            self.assertEqual(field("#provider-client_secret").get_property("value"), "")
            self.assertEqual(field("#provider-create-users").get_property("value"), "false")
            Select(field("#auth-provider-enabled")).select_by_value("false")
            click(submit)
            self.assertEqual(field("#provider-form [role=alert]").text, "Try again")
            click(submit)
            self.assertEqual(
                call(2),
                ["PATCH", endpoint + "/Studio%20SSO", {"name": "Studio SSO", "provider_type": "oidc", "enabled": False}],
            )
            wait.until(lambda _: "Disabled" in field("#auth-providers li").text)
            click('#auth-providers li:nth-of-type(2) button[title="Edit"]')
            field("#provider-bind_dn").send_keys(Keys.ESCAPE)
            wait.until(EC.invisibility_of_element_located((By.ID, "auth-provider-editor")))
            click('#auth-providers li:nth-of-type(2) button[title="Test connection"]')
            status = (By.CSS_SELECTOR, "#auth-providers p[x-text=providerStatus]")
            wait.until(EC.text_to_be_present_in_element(status, "Connected to Directory & Staff in 15 ms"))
            self.assertEqual(call(3), ["POST", endpoint + "/Directory%20%26%20Staff/test", None])
            click('#auth-providers li:nth-of-type(2) button[title="Delete"]')
            wait.until(EC.alert_is_present()).accept()
            self.assertEqual(call(4), ["DELETE", endpoint + "/Directory%20%26%20Staff", None])
            wait.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, "#auth-providers li")) == 2)
            click("#add-oidc")
            name = field("#provider-name")
            name.send_keys("Studio/Project")
            self.assertTrue(driver.execute_script("return arguments[0].validity.patternMismatch", name))
            name.clear()
            name.send_keys("Project")
            field("#provider-issuer").send_keys("https://login.example.org")
            field("#provider-client_id").send_keys("project")
            click(submit)
            method, path, body = call(5)
            self.assertEqual((method, path), ("POST", endpoint))
            self.assertEqual(
                body["config"],
                {"issuer": "https://login.example.org", "client_id": "project", "scopes": ["openid", "email", "profile"]},
            )
            self.assertTrue(body["auto_create_users"])
            click("#add-ldap")
            field("#provider-name").send_keys("Staff")
            field("#provider-server").send_keys("ldaps://ldap.example.org")
            field("#provider-base_dn").send_keys("dc=example,dc=org")
            Select(field("#provider-create-users")).select_by_value("false")
            click(submit)
            method, path, body = call(6)
            self.assertEqual((method, path), ("POST", endpoint))
            self.assertFalse(body["auto_create_users"])
            self.assertEqual(
                body["config"],
                {
                    "server": "ldaps://ldap.example.org",
                    "base_dn": "dc=example,dc=org",
                    "user_search_filter": "(uid={username})",
                },
            )

        self.for_each_browser("admin_providers", scenario)
