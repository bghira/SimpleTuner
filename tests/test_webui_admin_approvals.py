"""Browser coverage for pending requests in Manage Users."""

from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from tests.webui_test_base import WebUITestCase


class AdminApprovalsTestCase(WebUITestCase):
    MAX_BROWSERS = 1

    def open_approvals(self, driver):
        self.with_sample_environment()
        driver.get(f"{self.base_url}/web/trainer#basic")
        self.driver = driver
        self.wait = WebDriverWait(driver, 15)
        self.wait.until(lambda d: d.execute_script("return window.Alpine?.store('trainer')?.onboardingSteps.length > 0"))
        self.dismiss_onboarding(driver)
        self.wait.until(EC.invisibility_of_element_located((By.CLASS_NAME, "onboarding-overlay")))
        driver.execute_script(
            """
            localStorage.setItem('admin_enterprise_onboarding', JSON.stringify({all_skipped:true}));
            Alpine.$data(document.querySelector('.dashboard-wrapper')).eventDockCollapsed = true;
            const original = window.fetch.bind(window);
            window.actions = [];
            window.pending = ['Winter portraits', 'December studio', 'Material samples'].map((config_name,i) => ({
                id:i+1, job_id:'job-'+i, config_name, reason:'Estimated cost exceeds $10',
                user_id:7, estimated_cost:12.50+i, provider:'replicate', hardware_type:'H100'
            }));
            window.fetch = async (url, opts={}) => {
                if (url === '/api/auth/setup/status') return Response.json({needs_setup:false, has_admin:true});
                if (url === '/api/users/') return Response.json([{id:7, username:'riley', levels:[]}]);
                if (url === '/api/approvals/requests?pending_only=true') {
                    if (window.failList) return Response.json({detail:'Unable to list requests'}, {status:503});
                    return Response.json({requests:pending,pending_count:pending.length});
                }
                if (String(url).startsWith('/api/approvals/requests/') && opts.method === 'POST') {
                    const payload = JSON.parse(opts.body);
                    actions.push([url, payload]);
                    if (window.failReview) return Response.json({detail:'Review failed'}, {status:409});
                    const ids = payload.request_ids || [Number(url.split('/')[4])];
                    pending = pending.filter(req => !ids.includes(req.id));
                    return Response.json({success:true,total:ids.length,succeeded:ids.length,failed:0,results:[]});
                }
                return original(url,opts);
            };
            """
        )
        self.click(".tab-btn[data-tab=users]")
        self.click(".admin-tabs button:has(.fa-check-double)")
        self.element(".pending-approvals-section input")

    def element(self, selector):
        return self.wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, selector)))

    def click(self, selector):
        button = self.wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))
        self.driver.execute_script("arguments[0].scrollIntoView({block:'center',behavior:'instant'})", button)
        button.click()
        return button

    def test_cancel_and_refresh_never_review_hidden_requests(self):
        def scenario(driver, _browser):
            self.open_approvals(driver)
            select = ".pending-approvals-section input"
            self.click(select)
            trigger = self.click(".pending-approvals-section button.btn-success")
            dialog = self.element("dialog[open]")
            self.assertIn("$40.50", dialog.text)
            self.assertIn("Winter portraits", dialog.text)
            self.assertIn("riley", dialog.text)
            self.assertIn("Material samples", dialog.text)
            self.assertEqual(driver.switch_to.active_element.text, "Cancel")
            driver.switch_to.active_element.send_keys(Keys.ENTER)
            self.wait.until(lambda d: d.switch_to.active_element == trigger)
            self.assertEqual(driver.execute_script("return actions"), [])
            self.click(select)
            self.click(".approval-request input")
            driver.execute_script("pending.shift()")
            self.click("#refresh-approvals")
            self.wait.until(lambda d: len(d.find_elements(By.CLASS_NAME, "approval-request")) == 2)
            self.assertFalse(driver.find_elements(By.CSS_SELECTOR, ".approval-bulk"))
            self.assertFalse(self.element(select).is_selected())
            self.assertEqual(driver.execute_script("return actions"), [])
            self.click("#select-approvals-label")
            self.click(".approval-bulk .btn-outline-danger")
            self.element("dialog[open] .btn-secondary").send_keys(Keys.ESCAPE)
            self.wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, "dialog[open]")))
            self.assertEqual(driver.execute_script("return actions"), [])
            self.click(".approval-bulk .btn-success")
            self.element("#review-notes").send_keys("  Budget checked  ")
            self.click("dialog[open] .btn-success")
            self.element("#approvals-empty")
            self.assertEqual(
                driver.execute_script("return actions"),
                [["/api/approvals/requests/bulk-approve", {"request_ids": [2, 3], "notes": "Budget checked"}]],
            )
            self.assertFalse(driver.execute_script("return Alpine.store('trainer').formDirty"))

        self.for_each_browser("admin_cancel_and_refresh", scenario)

    def test_review_requires_confirmation_and_keeps_input_on_error(self):
        def scenario(driver, _browser):
            self.open_approvals(driver)
            reject = "dialog[open] .btn-danger"
            self.click(".approval-request [title=Reject]")
            notes = self.element("#review-notes")
            notes.send_keys("   ")
            self.assertFalse(self.element(reject).is_enabled())
            notes.send_keys("Quota exceeded ")
            driver.execute_script("window.failReview=true")
            self.click(reject)
            self.assertIn("Review failed", self.element("dialog[open] [role=alert]").text)
            self.assertIn("Quota exceeded", notes.get_property("value"))
            driver.execute_script("window.failReview=false")
            self.click(reject)
            self.wait.until(lambda d: len(d.find_elements(By.CLASS_NAME, "approval-request")) == 2)
            self.click(".approval-request [title=Approve]")
            self.assertEqual(len(driver.execute_script("return actions")), 2)
            self.click("dialog[open] .btn-success")
            self.wait.until(lambda d: len(d.find_elements(By.CLASS_NAME, "approval-request")) == 1)
            self.assertEqual(
                driver.execute_script("return actions"),
                [["/api/approvals/requests/1/reject", {"reason": "Quota exceeded"}]] * 2
                + [["/api/approvals/requests/2/approve", {"notes": ""}]],
            )
            driver.execute_script("window.failList=true")
            self.click("#refresh-approvals")
            self.element(".pending-approvals-section [role=alert]")
            self.assertFalse(driver.find_elements(By.CLASS_NAME, "approval-request"))
            driver.execute_script("window.failList=false")
            self.click("#refresh-approvals")
            self.element(".approval-request")
            self.assertFalse(driver.execute_script("return Alpine.store('trainer').formDirty"))
            self.click("#select-approvals-label")
            self.click(".approval-bulk .btn-outline-danger")
            self.element("#review-notes").send_keys("   ")
            self.assertFalse(self.element(reject).is_enabled())
            self.element("#review-notes").send_keys(" Hold ")
            self.click(reject)
            self.element("#approvals-empty")
            self.assertEqual(
                driver.execute_script("return actions.at(-1)"),
                ["/api/approvals/requests/bulk-reject", {"request_ids": [3], "reason": "Hold"}],
            )

        self.for_each_browser("admin_review_retry", scenario)

    def test_keyboard_tabs_and_narrow_approval_controls(self):
        def scenario(driver, _browser):
            self.open_approvals(driver)
            self.element("#admin-tab-approvals").send_keys(Keys.ARROW_LEFT)
            self.element("#admin-tab-rules[aria-selected=true]").send_keys(Keys.ARROW_RIGHT)
            self.assertEqual(driver.switch_to.active_element, self.element("#admin-tab-approvals[aria-selected=true]"))
            self.click("[aria-controls=admin-help]")
            self.element("#admin-help")
            self.click("[aria-controls=admin-help]")
            self.click("#select-approvals-label")
            self.element(".approval-bulk")
            if not hasattr(driver, "execute_cdp_cmd"):
                return
            try:
                driver.execute_cdp_cmd(
                    "Emulation.setDeviceMetricsOverride",
                    {"width": 320, "height": 640, "deviceScaleFactor": 1, "mobile": False},
                )
                self.wait.until(lambda d: d.execute_script("return innerWidth === 320"))
                layout = driver.execute_script(
                    """
                    const tabs = [...document.querySelectorAll('.admin-tabs [role=tab]')];
                    const controls = document.querySelectorAll('.approval-actions button, .approval-request, .admin-tabs nav');
                    return [tabs.length, new Set(tabs.map(tab => tab.offsetTop)).size,
                        [...controls].filter(el => el.scrollWidth > el.clientWidth + 1).map(el => el.innerText)];
                    """
                )
                self.assertEqual(layout[0], 7)
                self.assertLessEqual(layout[1], 3)
                self.assertEqual(layout[2], [])
            finally:
                driver.execute_cdp_cmd("Emulation.clearDeviceMetricsOverride", {})

        self.for_each_browser("admin_keyboard_and_mobile", scenario)
