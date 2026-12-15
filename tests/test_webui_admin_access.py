"""Manage Users against the access and organization API response formats."""

from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import Select, WebDriverWait

from tests.webui_test_base import WebUITestCase


class AdminAccessTestCase(WebUITestCase):
    MAX_BROWSERS = 1

    def open_admin(self, driver):
        driver.get(f"{self.base_url}/web/trainer#basic")
        wait = WebDriverWait(driver, 15)
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "[data-tab-name=basic]")))
        self.dismiss_onboarding(driver)
        driver.execute_script(
            """
            localStorage.setItem('admin_enterprise_onboarding', JSON.stringify({all_skipped:true}));
            const levels = ['viewer', 'researcher', 'lead'].map((name, i) => ({
                id: i+1, name, priority:i, permissions:['jobs.view'], is_system:false
            }));
            const members = ['lead', 'member', 'admin'].map((role, i) => ({
                id:i+11, username:'patel'+i, email:'patel'+i+'@example.org', display_name:'Robin Patel', role
            }));
            const user = {...members[0], is_admin:false, is_active:true, levels:[levels[0],levels[2]]};
            const fixtures = {
                '/api/auth/setup/status':{needs_setup:false,has_admin:true},
                '/api/users/':[user],
                '/api/users/meta/levels':levels,
                '/api/users/meta/permissions':[{name:'jobs.view'},{name:'jobs.submit'}],
                '/api/users/resource-rules':[{id:91,name:'Lab GPUs',levels:[levels[0]],resource_type:'hardware',action:'allow'},
                                             {id:94,name:'Other GPUs',levels:[],resource_type:'hardware',action:'allow'}],
                '/api/orgs':{organizations:Array.from({length:15}, (_,i)=>({id:i+1,name:'Lab '+(i+1),is_active:true}))},
                '/api/orgs/1/teams':{teams:[{id:7,name:'Training',is_active:true}]},
                '/api/orgs/1/members':{members},
                '/api/orgs/1/teams/7/members':{members:members.slice(0,2)}
            };
            window.accessWrites=[];
            window.invalidFields=0;
            document.addEventListener('invalid', () => window.invalidFields++, true);
            const original=window.fetch.bind(window);
            window.fetch = async (url, options={}) => {
                if (options.method && options.method !== 'GET' && (url.startsWith('/api/users') || url.startsWith('/api/orgs/'))) {
                    accessWrites.push([url,options.method,options.body && JSON.parse(options.body)]);
                    return Response.json({success:true});
                }
                if (url in fixtures) return Response.json(fixtures[url]);
                return original(url,options);
            };
            """
        )
        driver.find_element(By.CSS_SELECTOR, ".tab-btn[data-tab=users]").click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".admin-tabs")))
        return wait

    @staticmethod
    def choose_tab(wait, name):
        selector = f"//*[contains(@class,'admin-tabs')]//button[contains(normalize-space(.), '{name}')]"
        wait.until(EC.element_to_be_clickable((By.XPATH, selector))).click()

    def test_level_assignments_keep_existing_permissions_and_rule_ids(self):
        self.with_sample_environment()

        def scenario(driver, browser):
            wait = self.open_admin(driver)
            self.choose_tab(wait, "Levels")

            def click(selector):
                wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector))).click()

            click('[title="Manage Permissions"]')
            self.assertTrue(driver.find_element(By.ID, "perm-jobs.view").is_selected())
            click('[id="perm-jobs.submit"]')
            click(".admin-editor[open] .btn-primary")
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".admin-editor[open]")))
            click('[title="Manage Resource Rules"]')
            self.assertTrue(driver.find_element(By.ID, "level-rule-91").is_selected())
            click("#level-rule-94")
            click(".admin-editor[open] .btn-primary")
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".admin-editor[open]")))
            self.assertEqual(
                driver.execute_script("return accessWrites"),
                [
                    ["/api/users/levels/1/permissions", "PUT", {"permission_names": ["jobs.view", "jobs.submit"]}],
                    ["/api/users/levels/1/rules", "PUT", {"rule_ids": [91, 94]}],
                ],
            )
            click('[title="Manage Permissions"] ~ [title="Edit"]')
            click(".modal.show .btn-primary")
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".modal.show")))
            self.assertNotIn("permission_names", driver.execute_script("return accessWrites.at(-1)[2]"))
            self.assertEqual(driver.execute_script("return invalidFields"), 0)

        self.for_each_browser("admin_level_assignments", scenario)

    def test_filter_and_create_user_validate_before_submitting(self):
        self.with_sample_environment()

        def scenario(driver, browser):
            wait = self.open_admin(driver)
            search = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".admin-search")))
            user = (By.CSS_SELECTOR, ".admin-users [title=Edit]")
            wait.until(EC.visibility_of_element_located(user))
            search.send_keys("absent")
            wait.until(EC.invisibility_of_element_located(user))
            search.send_keys(Keys.ESCAPE)
            wait.until(EC.visibility_of_element_located(user))
            driver.find_element(By.CSS_SELECTOR, "#admin-panel .admin-toolbar .btn-primary").click()
            email = wait.until(EC.visibility_of_element_located((By.ID, "admin-email")))
            submit = driver.find_element(By.CSS_SELECTOR, "button[form=admin-user-form]")
            submit.click()
            self.assertEqual(driver.execute_script("return accessWrites"), [])
            self.assertEqual(driver.switch_to.active_element, email)
            email.send_keys("new@example.org")
            driver.find_element(By.ID, "admin-username").send_keys("new_user")
            driver.find_element(By.ID, "admin-password").send_keys("example-for-test")
            driver.find_element(By.ID, "user-level-1").click()
            submit.click()
            wait.until(EC.invisibility_of_element_located((By.ID, "admin-user-form")))
            (create,) = driver.execute_script("return accessWrites")
            self.assertEqual(create[:2], ["/api/users", "POST"])
            self.assertEqual(create[2]["level_names"], ["viewer"])
            self.assertFalse(driver.execute_script("return Alpine.store('trainer').formDirty"))

        self.for_each_browser("admin_create_user", scenario)

    def test_user_levels_change_only_the_selected_memberships(self):
        self.with_sample_environment()

        def scenario(driver, browser):
            wait = self.open_admin(driver)
            edit = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, '[title="Edit"]')))
            edit.click()
            wait.until(EC.visibility_of_element_located((By.ID, "user-level-1")))
            fields = driver.find_elements(By.CSS_SELECTOR, '[id^="user-level-"]')
            self.assertEqual([f.is_selected() for f in fields], [True, False, True])
            fields[0].click()
            fields[1].click()
            driver.find_element(By.CSS_SELECTOR, ".admin-editor[open] .btn-primary").click()
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".admin-editor[open]")))
            patch, add, remove = driver.execute_script("return accessWrites")
            self.assertEqual(patch[:2], ["/api/users/11", "PATCH"])
            self.assertNotIn("level_names", patch[2])
            self.assertEqual(add, ["/api/users/11/levels", "POST", {"level_name": "researcher"}])
            self.assertEqual(remove[:2], ["/api/users/11/levels/viewer", "DELETE"])
            driver.find_element(By.CSS_SELECTOR, '[title="Permission Overrides"]').click()
            Select(wait.until(EC.visibility_of_element_located((By.ID, "user-permission")))).select_by_value("jobs.view")
            Select(driver.find_element(By.ID, "user-permission-action")).select_by_value("deny")
            driver.find_element(By.CSS_SELECTOR, ".admin-editor[open] .btn-primary").click()
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".admin-editor[open]")))
            self.assertEqual(
                driver.execute_script("return accessWrites.at(-1)"),
                ["/api/users/11/permissions", "POST", {"permission_name": "jobs.view", "granted": False}],
            )
            driver.find_element(By.CSS_SELECTOR, '[title="Permission Overrides"]').click()
            Select(wait.until(EC.visibility_of_element_located((By.ID, "user-permission")))).select_by_value("jobs.view")
            Select(driver.find_element(By.ID, "user-permission-action")).select_by_value("remove")
            driver.find_element(By.CSS_SELECTOR, ".admin-editor[open] .btn-primary").click()
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".admin-editor[open]")))
            self.assertEqual(
                driver.execute_script("return accessWrites.at(-1).slice(0,2)"),
                ["/api/users/11/permissions/jobs.view", "DELETE"],
            )
            self.assertEqual(driver.execute_script("return invalidFields"), 0)

        self.for_each_browser("admin_edit_user", scenario)

    def test_teams_are_revealed_and_duplicate_display_names_are_distinguishable(self):
        self.with_sample_environment()

        def scenario(driver, browser):
            wait = self.open_admin(driver)
            self.choose_tab(wait, "Orgs")
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, '[title="Manage Teams"]'))).click()
            heading = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".teams-section h6")))
            wait.until(lambda d: d.switch_to.active_element == heading)
            wait.until(
                lambda d: d.execute_script("return arguments[0].getBoundingClientRect().bottom < innerHeight", heading)
            )
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, '[title="Manage Members"]'))).click()
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".team-members-list tbody tr")))
            rows = driver.find_elements(By.CSS_SELECTOR, ".team-members-list tbody tr")
            for i, role in enumerate(["lead", "member"]):
                self.assertIn(f"patel{i}@example.org", rows[i].text)
                self.assertIn(role, rows[i].text.lower())
            choices = Select(driver.find_element(By.CSS_SELECTOR, ".admin-editor[open] select")).options
            self.assertEqual(len(choices), 2)
            self.assertIn("patel2@example.org", choices[1].text)
            self.assertEqual(driver.execute_script("return invalidFields"), 0)
            self.assertEqual(driver.execute_script("return accessWrites"), [])
            Select(driver.find_element(By.ID, "team-add-member")).select_by_value("13")
            driver.find_element(By.CSS_SELECTOR, ".admin-editor[open] .btn-primary").click()
            wait.until(lambda d: d.execute_script("return accessWrites.length === 1"))
            self.assertEqual(
                driver.execute_script("return accessWrites[0]"),
                ["/api/orgs/1/teams/7/members", "POST", {"user_id": 13, "role": "member"}],
            )
            ActionChains(driver).send_keys(Keys.ESCAPE).perform()
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".admin-editor[open]")))

        self.for_each_browser("admin_team_members", scenario)
