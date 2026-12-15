"""End-to-end tests for WebUI critical user flows (unittest edition)."""

from __future__ import annotations

import base64
import json
import time
import unittest
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image
from selenium.common.exceptions import StaleElementReferenceException, TimeoutException
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.color import Color
from selenium.webdriver.support.ui import Select, WebDriverWait

from simpletuner.simpletuner_sdk.server import ServerMode
from tests.pages.trainer_page import BasicConfigTab, DatasetsTab, ModelConfigTab, TrainerPage, TrainingConfigTab
from tests.webui_test_base import WebUITestCase


class _TrainerPageMixin:
    def _trainer_page(self, driver):
        return TrainerPage(driver, base_url=self.base_url)

    def _wait_for_cloud_toolbar_row(self, driver, toolbar, width):
        WebDriverWait(driver, 5).until(
            lambda d: d.execute_script(
                """
                const rects = [...arguments[0].querySelectorAll('button, a')]
                    .map(el => el.getBoundingClientRect()).filter(r => r.width && r.height);
                return Math.max(...rects.map(r => r.top)) < Math.min(...rects.map(r => r.bottom));
                """,
                toolbar,
            ),
            f"Cloud toolbar wrapped at {width}px",
        )

    def _show_configured_cloud_dashboard(self, driver) -> None:
        WebDriverWait(driver, 10).until(
            lambda d: d.execute_script(
                "const el = document.querySelector('#cloud-tab-content');"
                "return !!(el && window.Alpine && window.Alpine.$data && window.Alpine.$data(el));"
            )
        )
        WebDriverWait(driver, 10).until(
            lambda d: d.execute_script(
                "const comp = window.Alpine.$data(document.querySelector('#cloud-tab-content'));"
                "return comp && comp.providersLoading === false;"
            )
        )
        driver.execute_script(
            """
            const comp = window.Alpine.$data(document.querySelector('#cloud-tab-content'));
            comp.providers = comp.providers.map(provider =>
                provider.id === 'replicate' ? { ...provider, configured: true } : provider
            );
            comp.activeProvider = 'replicate';
            comp.onboarding = {
                data_understood: true,
                results_understood: true,
                cost_understood: true,
            };
            comp.hints.git_dismissed = true;
            comp.webhookUrl = '';
            comp.savedWebhookUrl = '';
            comp.publishingStatus = {
                loading: false,
                hf_configured: false,
                hf_token_valid: false,
                hf_username: null,
                hub_model_id: null,
                push_to_hub: false,
                s3_configured: false,
                local_upload_available: false,
                local_upload_dir: null,
                message: null,
            };
            """,
        )

        WebDriverWait(driver, 15).until(
            lambda d: d.execute_script(
                "const el = document.querySelector('.cloud-dashboard');" "return el && el.offsetParent !== null;"
            )
        )


class _TrainingWorkerFixture:

    def register_job(
        self,
        job_id,
        worker_name,
        gpu,
        *,
        error_message=None,
        gpu_info=None,
        group=None,
        config_name="large-batch",
        status="running",
    ):
        import asyncio
        from unittest.mock import patch

        from simpletuner.simpletuner_sdk.server.models.worker import Worker, WorkerStatus, WorkerType
        from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository
        from simpletuner.simpletuner_sdk.server.services.worker_credentials import hash_token
        from simpletuner.simpletuner_sdk.server.services.worker_repository import WorkerRepository

        cloud_dir = self.home_path / ".simpletuner" / "cloud"
        worker = Worker(
            worker_id=f"worker-{job_id}",
            name=worker_name,
            worker_type=WorkerType.PERSISTENT,
            status=WorkerStatus.BUSY,
            token_hash=hash_token(job_id + "-token"),
            user_id=1,
            gpu_info={"name": gpu, **(gpu_info or {})},
            current_job_id=job_id,
        )
        with patch.dict(WorkerRepository._instances, clear=True):
            workers = WorkerRepository(cloud_dir / "workers.db")
            asyncio.run(workers.create_worker(worker))
        self.addCleanup(lambda: asyncio.run(workers.delete_worker(worker.worker_id)))
        job = UnifiedJob(
            job_id=job_id,
            job_type=JobType.LOCAL,
            provider="worker",
            status=status,
            config_name=config_name,
            created_at=datetime.now(timezone.utc).isoformat(),
            completed_at=datetime.now(timezone.utc).isoformat() if error_message else None,
            error_message=error_message,
            metadata={"worker_id": worker.worker_id, **(group or {})},
        )
        with patch.dict(JobRepository._instances, clear=True):
            jobs = JobRepository(cloud_dir / "jobs.db")
            asyncio.run(jobs.add(job))
        self.addCleanup(lambda: asyncio.run(jobs.delete(job_id)))


class ServerConfigTestCase(WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    BROWSERS = ("chrome",)

    def test_health_check_waits_for_the_session_on_direct_load(self):
        def scenario(driver, _browser):
            script = driver.execute_cdp_cmd(
                "Page.addScriptToEvaluateOnNewDocument",
                {
                    "source": """
                    const originalFetch = window.fetch.bind(window);
                    const session = new Promise(resolve => { window.releaseSession = resolve; });
                    window.healthChecks = [];
                    window.fetch = async (input, options) => {
                        const url = new URL(input.url || input, location.href);
                        if (url.pathname === '/api/users/meta/auth-status') {
                            return Response.json({in_use: true, user_count: 1});
                        }
                        if (url.pathname === '/api/users/me') {
                            await session;
                        }
                        if (url.pathname === '/health') {
                            healthChecks.push(new Request(input, options).credentials);
                        }
                        return originalFetch(input, options);
                    };
                    """
                },
            )
            self.addCleanup(driver.execute_cdp_cmd, "Page.removeScriptToEvaluateOnNewDocument", script)
            driver.get(f"{self.base_url}/web/trainer")
            wait = WebDriverWait(driver, 10)
            wait.until(lambda d: d.execute_script("return Alpine.store('cloudAuth').authStatus.inUse"))
            self.assertFalse(driver.execute_script("return Alpine.store('cloudAuth').isReady"))
            self.assertEqual(driver.execute_script("return healthChecks"), [])
            driver.execute_script("releaseSession()")
            wait.until(lambda d: d.execute_script("return ServerConfig.isReady && window.eventHandler?.isConnected"))
            self.assertEqual(driver.execute_script("return ServerConfig.mode"), "unified")
            self.assertEqual(driver.execute_script("return healthChecks"), ["same-origin"])
            self.assertTrue(driver.execute_async_script("eventHandler.checkServerHealth().then(arguments[0])"))
            self.assertEqual(driver.execute_script("return healthChecks"), ["same-origin", "same-origin"])

        self.for_each_browser("session_health_check", scenario)


class ApiKeysModalTestCase(WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED

    def _open_keys_modal(self, driver):
        driver.get(f"{self.base_url}/web")
        wait = WebDriverWait(driver, 15)
        wait.until(lambda d: d.execute_script("return !!window.Alpine?.store('cloudAuth')?.isReady"))
        driver.execute_script("bootstrap.Modal.getOrCreateInstance(document.getElementById('apiKeysModal')).show()")
        return wait.until(EC.visibility_of_element_located((By.ID, "apiKeysModal")))

    def test_key_pagination(self):
        import asyncio
        from unittest.mock import patch

        from simpletuner.simpletuner_sdk.server.services.cloud.auth.stores.api_key_store import APIKeyStore

        user = requests.get(f"{self.base_url}/api/auth/me", timeout=10)
        user.raise_for_status()
        owner = user.json()["id"]
        with patch.dict(APIKeyStore._instances, clear=True):
            store = APIKeyStore(self.home_path / ".simpletuner" / "cloud" / "jobs.db")

        def scenario(driver, browser):
            async def seed_keys():
                for i in range(11):
                    key, _ = await store.create(owner, f"{browser} key {i}")
                    await store.revoke(key.id, owner)

            asyncio.run(seed_keys())
            modal = self._open_keys_modal(driver)
            wait = WebDriverWait(driver, 15)
            nav = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "#apiKeysModal nav")))
            self.dismiss_onboarding(driver)
            previous, following = nav.find_elements(By.TAG_NAME, "button")

            def names():
                return driver.execute_script(
                    "return Array.from(arguments[0].querySelectorAll('tbody tr td:first-child'), cell => cell.textContent)",
                    modal,
                )

            self.assertEqual(names(), [f"{browser} key {i}" for i in range(10, 0, -1)])
            self.assertFalse(previous.is_enabled())
            following.click()
            self.assertEqual(names(), [f"{browser} key 0"])
            self.assertIn("Page 2 of 2", nav.text)
            self.assertFalse(following.is_enabled())
            previous.click()
            self.assertIn("Page 1 of 2", nav.text)
            following.click()

            new_name = f"{browser} new key"
            modal.find_element(By.CSS_SELECTOR, "form input").send_keys(new_name)
            modal.find_element(By.CSS_SELECTOR, "button[type=submit]").click()
            wait.until(lambda _: new_name in names())
            self.assertIn("Page 1 of 2", nav.text)
            following.click()
            modal.find_element(By.XPATH, ".//button[normalize-space()='Clear revoked keys']").click()
            wait.until(EC.alert_is_present()).accept()
            wait.until(lambda _: names() == [new_name])
            self.assertFalse(nav.is_displayed())
            key = next(k for k in asyncio.run(store.list_for_user(owner)) if k.name == new_name)
            asyncio.run(store.delete(key.id, owner))

        self.for_each_browser("api_key_pagination", scenario)

    def test_clear_revoked_keys(self):
        def scenario(driver, browser):
            keys_url = f"{self.base_url}/api/auth/api-keys"
            name = f"Retired {browser} key"
            response = requests.post(keys_url, json={"name": name}, timeout=10)
            response.raise_for_status()
            key_id = response.json()["key_info"]["id"]
            requests.delete(f"{keys_url}/{key_id}", timeout=10).raise_for_status()

            modal = self._open_keys_modal(driver)
            wait = WebDriverWait(driver, 15)
            wait.until(lambda _: name in modal.text)
            self.dismiss_onboarding(driver)
            clear = modal.find_element(By.XPATH, ".//button[normalize-space()='Clear revoked keys']")
            clear.click()
            wait.until(EC.alert_is_present()).dismiss()
            self.assertIn(name, modal.text)
            clear.click()
            wait.until(EC.alert_is_present()).accept()
            wait.until(EC.invisibility_of_element(clear))
            wait.until(lambda _: name not in modal.text and modal.find_element(By.TAG_NAME, "table").is_displayed())
            response = requests.get(keys_url, timeout=10)
            response.raise_for_status()
            self.assertNotIn(key_id, [key["id"] for key in response.json()])

        self.for_each_browser("clear_revoked_keys", scenario)


class ConfigureWorkerTestCase(WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED

    def test_worker_costs_appear_only_for_managed_hosts(self):
        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#workers")
            wait = WebDriverWait(driver, 15)
            table = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "#workers-tab-content table")))
            self.dismiss_onboarding(driver)
            if "collapsed" not in driver.find_element(By.CSS_SELECTOR, ".event-dock").get_attribute("class").split():
                driver.find_element(By.CSS_SELECTOR, '[aria-label="Toggle events panel"]').click()

            def click(element):
                driver.execute_script("arguments[0].scrollIntoView({block:'center',behavior:'instant'})", element)
                element.click()

            driver.execute_script(
                """
                const fetch = window.fetch;
                window.workerRows = [{worker_id:'manual',name:'Manual GPU',status:'idle'}];
                window.vastCost = {resource_id:'42',state:'loading',current:0.2778};
                window.fetch = (...args) => {
                    if (args[0] === '/api/admin/workers') return Promise.resolve(Response.json({workers:window.workerRows}));
                    if (args[0] === '/api/admin/workers/rental/instances/42') {
                        window.deleted = args[1].method;
                        return Promise.resolve(Response.json({success:true}));
                    }
                    if (args[0] === '/api/admin/workers/costs') return Promise.resolve(Response.json({
                        rental:window.vastCost,
                        cog:{resource_id:'prediction',state:'processing',estimated:true,current:14.4}
                    }));
                    return fetch(...args);
                };
                """
            )
            refresh = driver.find_element(By.CSS_SELECTOR, '#workers-tab-content button[title="Refresh workers"]')
            click(refresh)
            wait.until(lambda _: "Manual GPU" in table.text)
            self.assertNotIn("COST/HR", table.text)
            driver.execute_script(
                """
                window.workerRows.push({worker_id:'rental',name:'Vast GPU',status:'starting',provider:'vast'},
                                     {worker_id:'cog',name:'Cog GPU',status:'busy',provider:'replicate'});
            """
            )
            click(refresh)
            wait.until(lambda _: "loading" in table.text)
            rental = table.find_element(By.XPATH, ".//tr[td/div[normalize-space()='Vast GPU']]")
            self.assertIn("starting", rental.text)
            self.assertIn("$0.2778", rental.text)
            driver.execute_script("workerRows[1].status = 'stopping'; vastCost.state = 'stopping'")
            click(refresh)
            wait.until(lambda _: rental.text.count("stopping") == 2)
            self.assertFalse(rental.find_element(By.CSS_SELECTOR, "button.btn-outline-warning").is_displayed())
            driver.execute_script(
                """
                workerRows[1].status = 'offline';
                window.vastCost = {resource_id:'42',state:'stopped',can_delete:true,delete_at:2000000000,
                                   compute:0,current:0.0111,running:0.2778,storage:0.0111,disk_gb:60};
                """
            )
            click(refresh)
            wait.until(lambda _: "$0.0111" in table.text)
            self.assertIn("COST/HR", table.text)
            self.assertIn("≈ $14.4000", table.text)
            self.assertIn("—", table.find_element(By.XPATH, ".//tr[td/div[normalize-space()='Manual GPU']]").text)
            manual = table.find_element(By.XPATH, ".//tr[td/div[normalize-space()='Manual GPU']]")
            click(manual)
            wait.until(lambda _: "Worker ID" in table.text)
            self.assertNotIn("Instance charges", table.text)
            cog = table.find_element(By.CSS_SELECTOR, "button[aria-label='Details for Cog GPU']")
            cog.send_keys(Keys.ENTER)
            wait.until(lambda _: "live prediction status" in table.text)
            self.assertNotIn("Delete stopped instance", table.text)
            click(rental)
            wait.until(lambda _: "60 GB" in table.text)
            self.assert_theme_styles(
                driver,
                table,
                {
                    ".worker-detail-panel": {
                        "backgroundColor": "var(--panel-bg)",
                        "borderInlineStartColor": "var(--accent-purple)",
                    },
                    ".worker-facts dt": {"color": "var(--text-secondary)"},
                    ".worker-detail-panel :is(dd, h6, small, p)": {"color": "var(--text-primary)"},
                    ".worker-billing": {"borderTopColor": "var(--border-soft)"},
                },
            )
            self.assertIn("Scheduled deletion", table.text)
            self.assertIn("$0.0000", table.text)
            self.assertIn("$0.2778", table.text)
            remove = table.find_element(By.CSS_SELECTOR, ".worker-detail .btn-outline-danger")
            click(remove)
            confirmation = wait.until(EC.alert_is_present())
            self.assertIn("permanently erased", confirmation.text)
            confirmation.dismiss()
            self.assertIsNone(driver.execute_script("return window.deleted"))
            click(remove)
            wait.until(EC.alert_is_present()).accept()
            wait.until(lambda _: "still registered" in table.text)
            self.assertEqual(driver.execute_script("return window.deleted"), "DELETE")
            self.assertIn("Vast GPU", table.text)
            click(rental)
            wait.until(lambda _: "Instance charges" not in table.text)
            driver.execute_script("window.workerRows.length=1")
            click(refresh)
            wait.until(lambda _: "COST/HR" not in table.text)

        self.for_each_browser("worker_costs", scenario)

    def test_worker_rows_fit_narrow_panels(self):
        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#workers")
            wait = WebDriverWait(driver, 15)
            inventory = wait.until(EC.visibility_of_element_located((By.CLASS_NAME, "worker-inventory")))
            wait.until(lambda _: "No workers registered" in inventory.text)
            self.dismiss_onboarding(driver)
            driver.execute_script(
                """
                const page = Alpine.$data(document.getElementById('workers-tab-content'));
                page.stopWorkerAutoRefresh();
                page.workers = [
                    {worker_id:'vast-1-0123456789abcdef123456789abc', name:'Vast #123456 · RTX 3090',
                     status:'busy', connected:true, current_job_id:'wjob-123', gpu_info:{name:'NVIDIA GeForce RTX 3090', vram_gb:25.3},
                     connection_uptime_seconds:90, worker_uptime_seconds:94},
                    {worker_id:'peer', name:'training'.repeat(10), status:'connecting', worker_type:'peer'}
                ];
                page.costs = {[page.workers[0].worker_id]: {current:0.2778, state:'running'}};
                """
            )
            wait.until(lambda _: "$0.2778" in inventory.text)
            row = inventory.find_element(By.CLASS_NAME, "worker-summary")
            for width in (937, 710, 320):
                driver.execute_script("arguments[0].style.width = arguments[1] + 'px'", inventory, width)
                self.assertLessEqual(inventory.get_property("scrollWidth"), width)
                actions = row.find_elements(By.CSS_SELECTOR, ".worker-actions button")
                self.assertEqual(len([button for button in actions if button.is_displayed()]), 5)
                if width == 937:
                    model = row.find_element(By.CSS_SELECTOR, ".worker-gpu > div")
                    line_height = float(model.value_of_css_property("line-height").removesuffix("px"))
                    self.assertLessEqual(model.size["height"], 2 * line_height + 1)
                else:
                    self.assertIn("Connection uptime", row.text)
                    self.assertIn("Worker uptime", row.text)
                    self.assertIn("Cost/hr", row.text)

            row.find_element(By.CLASS_NAME, "worker-disclosure").send_keys(Keys.ENTER)
            wait.until(lambda _: "Instance charges" in inventory.text)
            self.assertIn("vast-1-0123456789abcdef123456789abc", inventory.text)
            self.assertTrue(
                inventory.find_element(By.CSS_SELECTOR, ".worker-detail a[href='/jobs/wjob-123']").is_displayed()
            )
            self.assertLessEqual(inventory.get_property("scrollWidth"), inventory.get_property("clientWidth"))

        self.for_each_browser("worker_panel_widths", scenario)

    def test_worker_table_stays_visible_during_refresh(self):
        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#workers")
            wait = WebDriverWait(driver, 15)
            table = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "#workers-tab-content table")))
            wait.until(lambda _: "No workers registered" in table.text)
            self.dismiss_onboarding(driver)
            refresh = driver.find_element(By.CSS_SELECTOR, '#workers-tab-content button[title="Refresh workers"]')
            driver.execute_script(
                """
                const fetch = window.fetch;
                window.fetch = (...args) => args[0] === '/api/admin/workers' ? new Promise(resolve => {
                    window.finishWorkerPoll = workers => resolve(Response.json({workers}));
                }) : fetch(...args);
                """
            )
            for previous, workers in [
                ("No workers registered", [{"name": "First GPU", "worker_id": "worker-1", "status": "idle"}]),
                ("First GPU", []),
            ]:
                refresh.click()
                wait.until(lambda _: not refresh.is_enabled())
                self.assertIn(previous, table.text)
                self.assertNotIn("Loading workers", table.text)
                driver.execute_script("window.finishWorkerPoll(arguments[0])", workers)
                wait.until(lambda _: refresh.is_enabled())
            wait.until(lambda _: "No workers registered" in table.text)

        self.for_each_browser("worker_list_refresh", scenario)

    def test_worker_code_indicator_updates_on_refresh(self):
        def worker(worker_id, name, code_status, worker_code, connected=True):
            return {
                "worker_id": worker_id,
                "name": name,
                "status": "idle" if connected else "offline",
                "connected": connected,
                "code_status": code_status,
                "worker_code": worker_code,
                "orchestrator_code": "2.1.0",
            }

        workers = [
            worker("older", "Older GPU", "outdated", "2.0.0"),
            worker("same", "Matching GPU", "current", "2.1.0"),
            worker("different", "Different GPU", "different", "abc1234"),
            worker("unknown", "Unknown GPU", "unknown", None),
            worker("offline", "Offline GPU", "outdated", "2.0.0", connected=False),
            worker("new-token", "New GPU token", "unknown", None, connected=False),
            {**worker("vast", "Vast GPU", "unknown", None, connected=False), "status": "starting"},
        ]

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#workers")
            wait = WebDriverWait(driver, 15)
            table = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "#workers-tab-content table")))
            wait.until(lambda _: "No workers registered" in table.text)
            self.dismiss_onboarding(driver)
            driver.execute_script(
                """
                const fetch = window.fetch;
                window.workerRows = arguments[0];
                window.fetch = (...args) => args[0] === '/api/admin/workers'
                    ? Promise.resolve(Response.json({workers: window.workerRows}))
                    : fetch(...args);
                """,
                workers,
            )
            refresh = driver.find_element(By.CSS_SELECTOR, '#workers-tab-content button[title="Refresh workers"]')
            refresh.click()
            wait.until(lambda _: "New GPU token" in table.text)

            vast_row = table.find_element(By.XPATH, ".//tr[td/div[normalize-space()='Vast GPU']]")
            self.assertIn("starting", vast_row.text.lower())
            self.assertNotIn("offline", vast_row.text.lower())
            self.assertIn("1 starting", driver.find_element(By.ID, "workers-tab-content").text)
            driver.execute_script("window.workerRows.at(-1).status = 'busy'; window.workerRows.at(-1).connected = true;")
            refresh.click()
            wait.until(lambda _: "busy" in vast_row.text.lower())
            self.assertNotIn("starting", vast_row.text.lower())

            def indicator_for(name):
                row = table.find_element(By.XPATH, f".//tr[td/div[normalize-space()='{name}']]")
                return row.find_element(By.CLASS_NAME, "worker-code-status")

            def visible_label(indicator):
                return indicator.find_element(By.CSS_SELECTOR, "span:not(.visually-hidden)").text

            for name, label in [
                ("Older GPU", "Needs update"),
                ("Matching GPU", "Up to date"),
                ("Different GPU", "Different build"),
                ("Unknown GPU", "Code status unknown"),
                ("Offline GPU", "Last reported: needs update"),
                ("New GPU token", "Code not reported"),
            ]:
                indicator = indicator_for(name)
                self.assertEqual(visible_label(indicator), label)
                self.assertEqual("text-warning" in indicator.get_dom_attribute("class").split(), name == "Older GPU")
            older = indicator_for("Older GPU")
            self.assertIn("Worker code: 2.0.0. Orchestrator code: 2.1.0.", older.get_dom_attribute("title"))
            self.assertIn("restart the worker when idle", older.get_dom_attribute("title"))
            self.assertIn("The worker is disconnected.", indicator_for("Offline GPU").get_dom_attribute("title"))

            driver.execute_script("window.workerRows[0] = arguments[0]", worker("older", "Older GPU", "current", "2.1.0"))
            refresh.click()
            wait.until(lambda _: visible_label(older) == "Up to date")
            self.assertNotIn("text-warning", older.get_dom_attribute("class").split())

        self.for_each_browser("worker_code_indicator", scenario)

    def test_drain_and_resume_across_heartbeat(self):
        workers_url = f"{self.base_url}/api/admin/workers"
        response = requests.post(workers_url, json={"name": "Scheduling GPU"}, timeout=10)
        response.raise_for_status()
        worker = response.json()
        self.addCleanup(requests.delete, f"{workers_url}/{worker['worker_id']}", timeout=10)

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#workers")
            wait = WebDriverWait(driver, 15)

            def button(label):
                locator = (By.CSS_SELECTOR, f'#workers-tab-content [aria-label="{label} Scheduling GPU"]')
                element = wait.until(EC.element_to_be_clickable(locator))
                self.dismiss_onboarding(driver)
                wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".onboarding-overlay")))
                return element

            button("Drain").click()
            wait.until(EC.alert_is_present()).accept()
            button("Resume scheduling on")
            requests.post(
                f"{self.base_url}/api/workers/heartbeat",
                headers={"X-Worker-Token": worker["token"]},
                json={"worker_id": worker["worker_id"], "status": "idle"},
                timeout=5,
            ).raise_for_status()
            driver.refresh()
            button("Resume scheduling on").click()
            wait.until(EC.alert_is_present()).accept()
            button("Drain")

        self.for_each_browser("worker_drain_resume", scenario)

    def select_config_tab(self, driver, name):
        wait = WebDriverWait(driver, 10)
        tab = wait.until(EC.element_to_be_clickable((By.XPATH, f"//dialog[@open]//button[@role='tab' and .='{name}']")))
        tab.click()
        panel = wait.until(EC.visibility_of_element_located((By.ID, tab.get_attribute("aria-controls"))))
        self.assertEqual(panel.get_attribute("aria-labelledby"), tab.get_attribute("id"))
        self.assertEqual(tab.get_attribute("aria-selected"), "true")
        self.assertEqual(len(driver.find_elements(By.CSS_SELECTOR, 'dialog[open] [role="tabpanel"]:not([hidden])')), 1)
        return tab

    def test_configure_vast_cleanup_and_delete_stopped_instance(self):
        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#workers")
            wait = WebDriverWait(driver, 15)
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "#workers-tab-content table")))
            self.dismiss_onboarding(driver)
            driver.execute_script(
                """
                const fetch = window.fetch;
                const worker = {worker_id:'rental', name:'Cleanup GPU', worker_type:'persistent', status:'draining',
                    provider:'vast', labels:{vast_instance:'42'}, delete_stopped:false, can_manage_vast_image:true};
                window.cleanupRequests = [];
                window.fetch = async (url, opts = {}) => {
                    if (url === '/api/admin/workers') return Response.json({workers:[worker]});
                    if (url === '/api/admin/workers/costs') return Response.json({
                        rental:{resource_id:'42', state:'stopped', can_delete:true, delete_at:worker.delete_stopped ? 2000000000 : null}
                    });
                    if (url === '/api/cloud/providers/vast/workers/rental/image') {
                        if (!window.cleanupRequests.includes('DELETE')) return Response.json({}, {status:502});
                        return Response.json({missing:true, instance_id:42, current:'5.1.1-cu132-vast.1',
                                              tags:['5.2.0-cu132-vast.1', '5.1.1-cu132-vast.1']});
                    }
                    if (url === '/api/admin/workers/rental' && opts.method === 'PATCH') {
                        const changes = JSON.parse(opts.body);
                        window.cleanupRequests.push(changes);
                        Object.assign(worker, changes);
                        return Response.json(changes);
                    }
                    if (url === '/api/admin/workers/rental/instances/42') {
                        window.cleanupRequests.push(opts.method);
                        return Response.json({success:true});
                    }
                    return fetch(url, opts);
                };
                """
            )
            driver.find_element(By.CSS_SELECTOR, '#workers-tab-content button[title="Refresh workers"]').click()
            configure = (By.CSS_SELECTOR, 'button[aria-label="Configure Cleanup GPU"]')
            dialog = (By.CSS_SELECTOR, 'dialog[open][aria-label="Configure Worker"]')
            toggle = (By.CSS_SELECTOR, 'dialog[open] input[name="delete_stopped"]')
            save = (By.CSS_SELECTOR, 'dialog[open] button[type="submit"]')
            wait.until(EC.element_to_be_clickable(configure)).click()
            self.select_config_tab(driver, "Storage")
            switch = wait.until(EC.element_to_be_clickable(toggle))
            self.assertFalse(switch.is_selected())
            self.assertFalse(driver.find_element(*save).is_enabled())
            wait.until(EC.text_to_be_present_in_element(dialog, "Reload versions"))
            switch.click()
            wait.until(EC.text_to_be_present_in_element(dialog, "Saving starts the timer"))
            wait.until(EC.element_to_be_clickable(save)).click()
            wait.until(EC.invisibility_of_element_located(dialog))
            self.assertEqual(driver.execute_script("return window.cleanupRequests"), [{"delete_stopped": True}])
            wait.until(EC.element_to_be_clickable(configure)).click()
            self.select_config_tab(driver, "Storage")
            wait.until(EC.text_to_be_present_in_element(dialog, "Scheduled deletion"))
            self.assertTrue(driver.find_element(*toggle).is_selected())
            remove = wait.until(EC.element_to_be_clickable((By.XPATH, "//dialog//button[.='Delete stopped instance']")))
            remove.click()
            confirmation = wait.until(EC.alert_is_present())
            self.assertIn("Delete instance #42", confirmation.text)
            confirmation.dismiss()
            self.assertEqual(driver.execute_script("return window.cleanupRequests.length"), 1)
            remove.click()
            wait.until(EC.alert_is_present()).accept()
            wait.until(EC.text_to_be_present_in_element(dialog, "still registered"))
            self.assertEqual(driver.execute_script("return window.cleanupRequests[1]"), "DELETE")
            self.assertFalse(remove.is_displayed())
            wait.until(EC.text_to_be_present_in_element(dialog, "next rental"))
            self.assertTrue(driver.find_element(By.NAME, "vast_image_tag").is_enabled())
            self.assertNotIn("Rebuild container", driver.find_element(*dialog).text)

        self.for_each_browser("configure_vast_cleanup", scenario)

    def test_worker_volume_confirmation_and_next_rental(self):
        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#workers")
            wait = WebDriverWait(driver, 15)
            table = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "#workers-tab-content table")))
            self.dismiss_onboarding(driver)
            driver.execute_script(
                """
                const fetch = window.fetch;
                const base = '/api/cloud/providers/vast/workers/pinned/';
                const worker = {worker_id: 'pinned', name: 'Volume fixture', worker_type: 'persistent', status: 'offline',
                                provider: 'vast', labels: {vast_machine:'99', vast_host:'13'}, can_manage_vast_image:true};
                window.writes = [];
                let selection = null;
                window.fetch = async (url, options = {}) => {
                    if (url === '/api/admin/workers') return Response.json({workers:[worker]});
                    if (url === base + 'image') return Response.json({current:'5.1.1-cu132-vast.1', tags:[]});
                    if (url === base + 'volume-offers?size_gb=60') return Response.json({offers:[
                        {id:33, machine_id:99, available_gb:80, usd_per_hour:0.01}
                    ]});
                    if (url === base + 'volumes') {
                        if (options.method === 'POST') {
                            const body = JSON.parse(options.body);
                            window.writes.push(body);
                            selection = {volume_id:12, volume_data:body.volume_data};
                            return Response.json({success:true, volume_id:12, scheduled:true}, {status:201});
                        }
                        if (options.method === 'PUT') {
                            const body = JSON.parse(options.body);
                            window.writes.push(body);
                            selection = body.volume_id ? body : null;
                        }
                        return Response.json({volumes:[], next_volume:selection});
                    }
                    return fetch(url, options);
                };
                """
            )

            def click(selector):
                button = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))
                driver.execute_script("arguments[0].scrollIntoView({block:'center'});", button)
                button.click()

            click('#workers-tab-content button[title="Refresh workers"]')
            wait.until(lambda _: "Volume fixture" in table.text)
            click('#workers-tab-content button[title="Configure Worker"]')
            driver.find_element(By.CSS_SELECTOR, 'dialog[open] [role="tab"][aria-selected="true"]').send_keys(Keys.END)
            panel = 'dialog[open] fieldset:has([x-model="disk.name"]) '
            click(panel + "summary")
            name = driver.find_element(By.CSS_SELECTOR, panel + '[x-model="disk.name"]')
            name.send_keys("training", Keys.ENTER)
            click(panel + "details .btn-outline-primary")
            click(panel + "details .btn-primary")
            alert = wait.until(EC.alert_is_present())
            self.assertIn("machine #99", alert.text)
            self.assertIn("$7.20 for 30 days", alert.text)
            alert.dismiss()
            self.assertFalse(driver.execute_script("return window.writes"))
            click(panel + '[x-model="disk.persist"]')
            click(panel + "details .btn-primary")
            wait.until(EC.alert_is_present()).accept()
            selection = (By.CSS_SELECTOR, panel + ".worker-address")
            wait.until(EC.text_to_be_present_in_element(selection, "Next rental · #12"))
            self.assertIn("Datasets and caches", driver.find_element(*selection).text)
            self.assertEqual(
                driver.execute_script("return window.writes"),
                [
                    {"offer_id": 33, "size_gb": 60, "name": "training", "max_usd_per_hour": 0.01, "volume_data": True},
                ],
            )
            click(panel + ".worker-address button")
            wait.until(EC.invisibility_of_element_located(selection))
            self.assertIsNone(driver.execute_script("return window.writes[1].volume_id"))

        self.for_each_browser("configure_vast_volume", scenario)

    def test_change_vast_worker_image(self):
        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#workers")
            wait = WebDriverWait(driver, 15)
            table = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "#workers-tab-content table")))
            self.dismiss_onboarding(driver)
            driver.execute_script(
                """
                const fetch = window.fetch;
                const worker = {worker_id: 'vast-7-test', name: 'Image update fixture', worker_type: 'persistent',
                                status: 'offline', provider: 'vast', can_manage_vast_image: true, delete_stopped:true};
                window.imageUpdates = [];
                window.imageLoads = 0;
                window.fetch = async (url, options) => {
                    if (url === '/api/admin/workers') return Response.json({workers: [worker]});
                    if (url === '/api/cloud/providers/vast/workers/vast-7-test/image') {
                        if (options.method === 'PUT') {
                            window.imageUpdates.push(JSON.parse(options.body));
                            return Response.json({success: true});
                        }
                        window.imageLoads++;
                        if (window.missing) {
                            if (options.method === 'PATCH') {
                                window.savedImage = JSON.parse(options.body);
                                return Response.json({success:true});
                            }
                            return Response.json({instance_id:42, missing:true,
                                current:window.savedImage?.tag || '5.1.1-cu132-vast.1',
                                tags:['5.2.0-cu132-vast.1', '5.1.1-cu132-vast.1', '5.1.0-cu132-vast.1']});
                        }
                        return Response.json({instance_id: 42, current: '5.1.0-cu132-vast.1', connection_error: window.connectionIssue, blocked: window.blocked,
                                              tags: window.connectionIssue ? [] : ['5.1.1-cu132-vast.1']});
                    }
                    return fetch(url, options);
                };
                """
            )
            wait.until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, '#workers-tab-content button[title="Refresh workers"]'))
            ).click()
            wait.until(lambda _: "Image update fixture" in table.text)
            wait.until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, '#workers-tab-content button[title="Configure Worker"]'))
            ).click()
            self.assertEqual(driver.execute_script("return window.imageLoads"), 0)
            network = driver.find_element(By.CSS_SELECTOR, 'dialog[open] [role="tab"][aria-selected="true"]')
            position = network.rect["y"]
            network.send_keys(Keys.END)
            versions = Select(wait.until(EC.element_to_be_clickable((By.NAME, "vast_image_tag"))))
            self.assertAlmostEqual(network.rect["y"], position, delta=1)
            self.assertEqual(
                [option.text for option in versions.options],
                ["5.1.1-cu132-vast.1", "5.1.0-cu132-vast.1 (configured)"],
            )
            self.assertEqual(versions.first_selected_option.text, "5.1.0-cu132-vast.1 (configured)")
            action = driver.find_element(By.XPATH, "//dialog//button[normalize-space()='Rebuild container']")
            for width in (390, 1280):
                driver.set_window_size(width, 950)
                self.assertTrue(
                    driver.execute_script(
                        """
                        const button = arguments[0], dialog = button.closest("dialog");
                        const panel = button.closest('[role="tabpanel"]');
                        return panel.scrollWidth <= panel.clientWidth && button.scrollWidth <= button.clientWidth &&
                            dialog.scrollWidth <= dialog.clientWidth &&
                            button.getBoundingClientRect().right <= dialog.getBoundingClientRect().right;
                        """,
                        action,
                    )
                )
            action.click()
            confirmation = wait.until(EC.alert_is_present())
            self.assertIn("recreate container #42", confirmation.text)
            self.assertIn("erase files outside attached volumes", confirmation.text)
            self.assertNotIn("replace its worker token", confirmation.text)
            confirmation.dismiss()
            self.assertEqual(driver.execute_script("return window.imageUpdates"), [])
            versions.select_by_value("5.1.1-cu132-vast.1")
            wait.until(lambda _: action.text == "Change image")
            self.select_config_tab(driver, "Network")
            self.select_config_tab(driver, "Storage")
            self.assertEqual(driver.execute_script("return window.imageLoads"), 1)
            self.assertEqual(versions.first_selected_option.text, "5.1.1-cu132-vast.1")
            self.assertFalse(driver.find_element(By.CSS_SELECTOR, 'dialog[open] button[type="submit"]').is_enabled())
            action.click()
            wait.until(EC.alert_is_present()).dismiss()
            self.assertEqual(driver.execute_script("return window.imageUpdates"), [])
            action.click()
            wait.until(EC.alert_is_present()).accept()
            wait.until(lambda d: "Vast.ai accepted" in d.find_element(By.CSS_SELECTOR, "dialog[open]").text)
            self.assertEqual(
                driver.execute_script("return window.imageUpdates"),
                [{"current": "5.1.0-cu132-vast.1", "tag": "5.1.1-cu132-vast.1", "repair": False, "recycle_instance_id": 42}],
            )
            driver.find_element(By.CSS_SELECTOR, "dialog[open] button.btn-secondary").click()
            driver.execute_script(
                "window.connectionIssue = 'Missing settings'; window.blocked = 'Wait for the current job.'"
            )
            wait.until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, '#workers-tab-content button[title="Configure Worker"]'))
            ).click()
            self.select_config_tab(driver, "Storage")
            repair = (By.XPATH, "//dialog//button[normalize-space()='Repair worker']")
            self.assertFalse(wait.until(EC.visibility_of_element_located(repair)).is_enabled())
            self.assertFalse(driver.find_element(By.NAME, "vast_image_tag").is_enabled())
            driver.execute_script("window.blocked = null")
            driver.find_element(By.XPATH, "//dialog//button[normalize-space()='Reload versions']").click()
            wait.until(EC.element_to_be_clickable(repair)).click()
            confirmation = wait.until(EC.alert_is_present())
            self.assertIn("replace its worker token", confirmation.text)
            confirmation.accept()
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, "dialog[open]"), "Vast.ai accepted the rebuild"))
            self.assertEqual(
                driver.execute_script("return window.imageUpdates[1]"),
                {"current": "5.1.0-cu132-vast.1", "tag": "5.1.0-cu132-vast.1", "repair": True, "recycle_instance_id": 42},
            )

            driver.find_element(By.CSS_SELECTOR, "dialog[open] button.btn-secondary").click()
            driver.execute_script("window.missing = true")
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, 'button[title="Configure Worker"]'))).click()
            self.select_config_tab(driver, "Storage")
            dialog = driver.find_element(By.CSS_SELECTOR, "dialog[open]")
            wait.until(lambda _: "no longer exists" in dialog.text)
            self.assertNotIn("Reload versions", dialog.text)
            self.assertNotIn("Delete stopped instance", dialog.text)
            self.assertNotIn("erases files", dialog.text)
            save = dialog.find_element(By.XPATH, ".//button[normalize-space()='Save image']")
            self.assertFalse(save.is_enabled())
            versions = Select(dialog.find_element(By.NAME, "vast_image_tag"))
            self.assertEqual(
                [option.text for option in versions.options],
                ["5.2.0-cu132-vast.1", "5.1.1-cu132-vast.1 (configured)", "5.1.0-cu132-vast.1"],
            )
            self.assertEqual(versions.first_selected_option.get_attribute("value"), "5.1.1-cu132-vast.1")
            versions.select_by_value("5.2.0-cu132-vast.1")
            wait.until(lambda _: save.is_enabled())
            save.click()
            wait.until(lambda _: "Saved 5.2.0-cu132-vast.1 for the next rental" in dialog.text)
            self.assertEqual(
                driver.execute_script("return window.savedImage"),
                {"current": "5.1.1-cu132-vast.1", "tag": "5.2.0-cu132-vast.1", "previous_instance_id": 42},
            )
            self.assertEqual(driver.execute_script("return window.imageUpdates.length"), 2)
            dialog.find_element(By.CSS_SELECTOR, "button.btn-secondary").click()
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, 'button[title="Configure Worker"]'))).click()
            self.select_config_tab(driver, "Storage")
            versions = Select(wait.until(EC.element_to_be_clickable((By.NAME, "vast_image_tag"))))
            self.assertEqual(versions.first_selected_option.text, "5.2.0-cu132-vast.1 (configured)")
            self.assertEqual(versions.options[0].text, versions.first_selected_option.text)

        self.for_each_browser("configure_vast_image", scenario)

    def test_save_and_reopen_worker_launch_settings(self):
        name = "Rendezvous test worker"
        reported = "agent.internal"
        override = "training.internal"
        worker_url = f"{self.base_url}/api/admin/workers"
        response = requests.post(worker_url, json={"name": name}, timeout=10)
        response.raise_for_status()
        worker = response.json()
        self.addCleanup(requests.delete, f"{worker_url}/{worker['worker_id']}", timeout=10)
        requests.post(
            f"{self.base_url}/api/workers/register",
            headers={"X-Worker-Token": worker["token"]},
            json={
                "name": name,
                "persistent": True,
                "gpu_info": {
                    "name": "H200",
                    "count": 8,
                    "accelerator": "cuda",
                    "distributed_address": reported,
                    "devices": [{"index": i, "name": "H200"} for i in range(8)],
                },
            },
            timeout=10,
        ).raise_for_status()

        def launch_address():
            response = requests.get(f"{self.base_url}/api/training/launch-workers?include_offline=true", timeout=10)
            response.raise_for_status()
            return next(host["address"] for host in response.json() if host["id"] == worker["worker_id"])

        def scenario(driver, _):
            wait = WebDriverWait(driver, 15)
            dialog_locator = (By.CSS_SELECTOR, 'dialog[aria-label="Configure Worker"]')
            gear = (By.XPATH, f"//tr[td/div[text()='{name}']]//button[@title='Configure Worker']")

            def open_settings():
                button = wait.until(EC.element_to_be_clickable(gear))
                self.dismiss_onboarding(driver)
                button.click()
                dialog = wait.until(EC.visibility_of_element_located(dialog_locator))
                self.assertIn(reported, dialog.text)
                self.assertEqual(
                    [tab.text for tab in dialog.find_elements(By.CSS_SELECTOR, '[role="tab"]')],
                    ["Network", "GPUs", "Monitoring", "Storage"],
                )
                return dialog, dialog.find_element(By.NAME, "distributed_address_override")

            driver.get(f"{self.base_url}/web/trainer#workers")
            dialog, address = open_settings()
            self.assertEqual(address.get_property("value"), "")
            self.assert_theme_styles(
                driver,
                dialog,
                {
                    '[role="tab"][aria-selected="true"]': {
                        "color": "var(--text-primary)",
                        "borderBottomColor": "var(--accent-purple)",
                    },
                    ".worker-hint": {"color": "var(--text-secondary)"},
                },
            )
            gpu = ".gpu-id-options label:nth-of-type(4) input"
            address.send_keys(override)
            network = dialog.find_element(By.CSS_SELECTOR, '[role="tab"][aria-selected="true"]')
            network.send_keys(Keys.ARROW_RIGHT)
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, gpu))).click()
            self.select_config_tab(driver, "Monitoring")
            threshold = dialog.find_element(By.NAME, "gpu_slowdown_polls")
            self.assertEqual(threshold.get_property("value"), "1")
            threshold.send_keys(Keys.END, Keys.BACKSPACE, "0")
            self.select_config_tab(driver, "Storage")
            output = (By.CSS_SELECTOR, "dialog[open] select.worker-storage")
            picker = Select(wait.until(EC.element_to_be_clickable(output)))
            self.assertIn("Inherit", picker.first_selected_option.text)
            picker.select_by_value("@return")
            self.assertIn("completed output directory", dialog.text)
            self.select_config_tab(driver, "Network")
            dialog.find_element(By.CSS_SELECTOR, 'button[type="submit"]').click()
            wait.until(EC.visibility_of(threshold))
            self.assertFalse(driver.execute_script("return arguments[0].validity.valid", threshold))
            threshold.send_keys(Keys.END, Keys.BACKSPACE, "3")
            dialog.find_element(By.CSS_SELECTOR, 'button[type="submit"]').click()
            wait.until(EC.invisibility_of_element_located(dialog_locator))
            self.assertEqual(launch_address(), override)

            saved = requests.get(worker_url, timeout=5).json()["workers"][0]
            self.assertEqual(saved["gpu_ids"], [3])
            self.assertEqual(saved["gpu_slowdown_polls"], 3)
            driver.refresh()
            dialog, address = open_settings()
            self.select_config_tab(driver, "GPUs")
            self.assertTrue(dialog.find_element(By.CSS_SELECTOR, gpu).is_selected())
            self.select_config_tab(driver, "Storage")
            picker = Select(wait.until(EC.element_to_be_clickable(output)))
            self.assertEqual(picker.first_selected_option.get_attribute("value"), "@return")
            picker.select_by_value("")
            dialog.find_element(By.CSS_SELECTOR, 'button[type="submit"]').click()
            wait.until(EC.invisibility_of_element_located(dialog_locator))
            settings = requests.get(f"{self.base_url}/api/storage", timeout=5).json()["settings"]
            self.assertNotIn(worker["worker_id"], settings["workers"])
            dialog, address = open_settings()
            self.select_config_tab(driver, "Network")
            self.assertEqual(address.get_property("value"), override)
            address.send_keys(Keys.END, Keys.BACKSPACE * len(override))
            dialog.find_element(By.XPATH, ".//button[normalize-space()='Cancel']").click()
            wait.until(EC.invisibility_of_element_located(dialog_locator))
            self.assertEqual(launch_address(), override)

            dialog, address = open_settings()
            self.assertEqual(address.get_property("value"), override)
            address.send_keys(Keys.END, Keys.BACKSPACE * len(override))
            self.select_config_tab(driver, "Monitoring")
            dialog.find_element(By.NAME, "gpu_circuit_breaker_enabled").click()
            self.assertFalse(dialog.find_element(By.NAME, "gpu_slowdown_polls").is_enabled())
            dialog.find_element(By.CSS_SELECTOR, 'button[type="submit"]').click()
            wait.until(EC.invisibility_of_element_located(dialog_locator))
            self.assertEqual(launch_address(), reported)

            driver.refresh()
            dialog, _ = open_settings()
            self.select_config_tab(driver, "Monitoring")
            enabled = dialog.find_element(By.NAME, "gpu_circuit_breaker_enabled")
            self.assertFalse(enabled.is_selected())
            enabled.click()
            threshold = dialog.find_element(By.NAME, "gpu_slowdown_polls")
            self.assertTrue(threshold.is_enabled())
            self.assertEqual(threshold.get_property("value"), "3")
            dialog.find_element(By.CSS_SELECTOR, 'button[type="submit"]').click()
            wait.until(EC.invisibility_of_element_located(dialog_locator))
            self.assertTrue(requests.get(worker_url, timeout=5).json()["workers"][0]["gpu_circuit_breaker_enabled"])

        self.for_each_browser("configure_worker", scenario)


class WorkerLogsTestCase(_TrainingWorkerFixture, WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    MAX_BROWSERS = 1

    def test_open_logs_for_reporting_and_offline_workers(self):
        self.seed_defaults()
        state = requests.get(f"{self.base_url}/api/webui/state", timeout=10)
        state.raise_for_status()
        steps = {step["id"]: {"completed_version": step["version"]} for step in state.json()["onboarding"]["steps"]}
        (self.state_dir / "onboarding.json").write_text(json.dumps({"steps": steps}), encoding="utf-8")
        job_id = "worker-log-view"
        self.register_job(job_id, "Reporting GPU", "H200")
        logs = "Starting trainer\n<sample>ready</sample>"
        requests.post(
            f"{self.base_url}/api/workers/heartbeat",
            json={"worker_id": f"worker-{job_id}", "current_job_id": job_id, "status": "busy", "log_tail": logs},
            headers={"X-Worker-Token": job_id + "-token"},
            timeout=10,
        ).raise_for_status()
        created = requests.post(f"{self.base_url}/api/admin/workers", json={"name": "Offline GPU"}, timeout=10)
        created.raise_for_status()

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#workers")
            wait = WebDriverWait(driver, 15)
            for name, status, text in (
                ("Reporting GPU", f"Submitted logs · {job_id}", logs),
                ("Offline GPU", "No logs available for this worker.", ""),
            ):
                wait.until(
                    EC.element_to_be_clickable((By.CSS_SELECTOR, f'button[aria-label="View logs for {name}"]'))
                ).click()
                dialog = wait.until(EC.visibility_of_element_located((By.ID, "worker-logs-dialog")))
                wait.until(lambda _: dialog.find_element(By.CSS_SELECTOR, '[role="status"]').text == status)
                wait.until(lambda _: dialog.find_element(By.TAG_NAME, "pre").text == text)
                self.assertEqual(dialog.find_element(By.TAG_NAME, "h5").text, f"Logs for {name}")
                dialog.find_element(By.TAG_NAME, "button").click()
                wait.until(EC.invisibility_of_element_located((By.ID, "worker-logs-dialog")))

            driver.execute_script(
                """
                const original = window.fetch.bind(window);
                window.fetch = (url, ...args) => {
                    if (String(url).endsWith('/logs')) {
                        return Response.json({
                            notice: 'Vast.ai instance #123 is stopped. No container logs are available.',
                            source: 'submitted', logs: 'saved output', job_id: 'last'
                        });
                    }
                    return original(url, ...args);
                };
                """
            )
            wait.until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, 'button[aria-label="View logs for Offline GPU"]'))
            ).click()
            dialog = wait.until(EC.visibility_of_element_located((By.ID, "worker-logs-dialog")))
            wait.until(lambda _: "Submitted logs · last" in dialog.text)
            self.assertIn("instance #123 is stopped", dialog.text)
            wait.until(lambda _: dialog.find_element(By.TAG_NAME, "pre").text == "saved output")

        self.for_each_browser("worker_logs", scenario)


class RemoveWorkerTestCase(_TrainingWorkerFixture, WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    MAX_BROWSERS = 1

    def test_review_and_confirm_worker_removal(self):
        from simpletuner.simpletuner_sdk.server.services.config_store import ConfigStore

        url = f"{self.base_url}/api/admin/workers"
        self.seed_defaults()
        state = requests.get(f"{self.base_url}/api/webui/state", timeout=10)
        state.raise_for_status()
        steps = {step["id"]: {"completed_version": step["version"]} for step in state.json()["onboarding"]["steps"]}
        (self.state_dir / "onboarding.json").write_text(json.dumps({"steps": steps}), encoding="utf-8")
        idle_name = "Unassigned removal test worker"
        busy_name = "Assigned removal test worker"
        result = requests.post(url, json={"name": idle_name}, timeout=10)
        result.raise_for_status()
        idle_id = result.json()["worker_id"]
        self.addCleanup(requests.delete, f"{url}/{idle_id}", timeout=10)
        job_id = "active-removal-test-job"
        self.register_job(job_id, busy_name, "H200", config_name="default")
        busy_id = f"worker-{job_id}"
        self.addCleanup(requests.delete, f"{url}/{busy_id}", params={"force": "true"}, timeout=10)
        ConfigStore(config_dir=self.config_dir).save_worker_defaults("default", [busy_id])

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#workers")
            wait = WebDriverWait(driver, 15)
            locator = (By.CSS_SELECTOR, '#workers-tab-content dialog[aria-label="Remove Worker"]')

            def open_removal(name):
                button = wait.until(
                    EC.element_to_be_clickable((By.XPATH, f"//tr[td/div[text()='{name}']]//button[@title='Remove worker']"))
                )
                button.click()
                return wait.until(EC.visibility_of_element_located(locator))

            def remove_button(dialog):
                return dialog.find_element(By.CSS_SELECTOR, 'button[type="submit"]')

            dialog = open_removal(idle_name)
            checkbox = wait.until(lambda _: dialog.find_element(By.CSS_SELECTOR, "input[type=checkbox]"))
            self.assertFalse(remove_button(dialog).is_enabled())
            checkbox.click()
            self.assertFalse(checkbox.get_dom_attribute("name"))
            wait.until(lambda _: remove_button(dialog).is_enabled())
            dialog.find_element(By.XPATH, ".//button[normalize-space()='Cancel']").click()
            wait.until(EC.invisibility_of_element_located(locator))

            dialog = open_removal(idle_name)
            checkbox = wait.until(lambda _: dialog.find_element(By.CSS_SELECTOR, "input[type=checkbox]"))
            self.assertFalse(checkbox.is_selected())
            checkbox.click()
            wait.until(EC.element_to_be_clickable(remove_button(dialog))).click()
            wait.until(EC.invisibility_of_element_located(locator))

            dialog = open_removal(busy_name)
            confirmation = wait.until(lambda _: dialog.find_element(By.CSS_SELECTOR, "input[type=text]"))
            self.assertIn("Saved environments that use this worker", dialog.text)
            self.assertIn("default", dialog.text)
            self.assertIn("Active training jobs", dialog.text)
            self.assertIn(job_id, dialog.text)
            self.assertFalse(confirmation.get_dom_attribute("name"))
            confirmation.send_keys("delete")
            self.assertFalse(remove_button(dialog).is_enabled())
            confirmation.clear()
            confirmation.send_keys("DELETE")
            wait.until(EC.element_to_be_clickable(remove_button(dialog))).click()
            wait.until(EC.invisibility_of_element_located(locator))

        self.for_each_browser("remove_worker", scenario)
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        remaining = {worker["worker_id"] for worker in response.json()["workers"]}
        self.assertTrue({idle_id, busy_id}.isdisjoint(remaining))


class WorkerUptimeTestCase(WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED

    def test_worker_process_outlives_its_connection(self):
        url = f"{self.base_url}/api/admin/workers"
        creation = requests.post(url, json={"name": "Clock test GPU"}, timeout=5)
        creation.raise_for_status()
        worker = creation.json()
        self.addCleanup(requests.delete, f"{url}/{worker['worker_id']}", timeout=5)
        with requests.get(
            f"{self.base_url}/api/workers/stream",
            headers={"X-Worker-Token": worker["token"]},
            params={"worker_id": worker["worker_id"], "worker_uptime_seconds": 7200},
            stream=True,
            timeout=5,
        ) as stream:
            stream.raise_for_status()

            def scenario(driver, _):
                driver.get(f"{self.base_url}/web/trainer#workers")
                wait = WebDriverWait(driver, 15)
                table = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "#workers-tab-content table")))
                self.dismiss_onboarding(driver)
                headers = [th.get_property("textContent").strip() for th in table.find_elements(By.TAG_NAME, "th")]
                row = wait.until(EC.visibility_of_element_located((By.XPATH, "//tr[td/div[text()='Clock test GPU']]")))
                cells = row.find_elements(By.XPATH, "./td")
                connection = cells[headers.index("Connection uptime")]
                agent = cells[headers.index("Worker uptime")]
                wait.until(lambda _: connection.text.startswith("00:00:") and agent.text.startswith("02:00:"))
                first = connection.text, agent.text
                wait.until(lambda _: connection.text != first[0] and agent.text != first[1])

            self.for_each_browser("worker_uptime", scenario)


class RemoteWorkerJobQueueTestCase(_TrainingWorkerFixture, WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    MAX_BROWSERS = 1

    def test_vast_launch_notice_follows_its_job_without_reloading(self):
        import asyncio

        from simpletuner.simpletuner_sdk.server.routes.training import _vast_launch_notice
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository

        job_id = "wjob-vast-launch"
        self.register_job(job_id, "Vast GPU", "RTX 3090", status="pending")
        failed_id = "wjob-fast-failure"
        self.register_job(failed_id, "Other GPU", "A100", status="failed", error_message="Invalid <config>")
        repo = JobRepository(self.home_path / ".simpletuner" / "cloud" / "jobs.db")

        def assert_alert_controls(driver, container):
            self.assert_theme_styles(
                driver,
                container,
                {
                    ".alert-link": {"color": "var(--text-primary)", "textDecorationLine": "underline"},
                    ".btn-close": {"color": "var(--text-primary)", "opacity": "1", "backgroundImage": "none"},
                },
            )

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#cloud")
            wait = WebDriverWait(driver, 20)
            vast = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[data-provider-tab='vast']")))
            self.dismiss_onboarding(driver)
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".onboarding-overlay")))
            vast.click()
            cloud, status = driver.execute_script(
                """
                const target = document.getElementById('training-status');
                target.replaceChildren(document.createElement('div'), document.createElement('div'));
                return [...target.children];
                """
            )
            driver.execute_script(
                "arguments[0].innerHTML = arguments[1]", cloud, _vast_launch_notice(failed_id, "Other GPU", "worker-other")
            )
            driver.execute_script(
                "arguments[0].innerHTML = arguments[1]", status, _vast_launch_notice(job_id, "Vast GPU", "worker-vast")
            )
            driver.execute_script("Alpine.store('trainer').refreshManualTargets()")
            wait.until(lambda _: "Invalid <config>" in cloud.text)
            self.assertNotIn("is starting", cloud.text)
            self.assertNotIn("Repair worker", cloud.text)
            assert_alert_controls(driver, status)
            assert_alert_controls(driver, cloud)
            asyncio.run(
                repo.update(
                    failed_id,
                    {"metadata": {"vast_quote_id": "updated", "vast_quote_details": {"Running rate": "$0.3/hr"}}},
                )
            )
            driver.execute_script(
                "arguments[0].innerHTML = arguments[1]", cloud, _vast_launch_notice(failed_id, "Other GPU", "worker-other")
            )
            driver.execute_script("Alpine.store('trainer').refreshManualTargets()")
            wait.until(lambda _: "Recreate and run" in cloud.text)
            self.assertIn("Review replacement for Other GPU", cloud.text)
            assert_alert_controls(driver, cloud)
            self.assertEqual(cloud.find_element(By.TAG_NAME, "dd").text, "$0.3/hr")
            self.assertNotIn("is starting", cloud.text)
            self.assertEqual(cloud.find_element(By.CSS_SELECTOR, "[data-quote]").get_attribute("data-quote"), "updated")
            self.assertIn("is starting on Vast.ai", status.text)
            self.assertNotIn("Repair worker", status.text)
            asyncio.run(repo.update(job_id, {"status": "running"}))
            wait.until(lambda _: not status.text)
            asyncio.run(
                repo.update(
                    job_id,
                    {
                        "status": "failed",
                        "error_message": "Missing worker settings",
                        "metadata": {"vast_repair_required": True},
                    },
                )
            )
            driver.execute_script(
                "window.dispatchEvent(new CustomEvent('training-status', {detail: {job_id: arguments[0], status: 'failed'}}))",
                job_id,
            )
            wait.until(lambda _: "Missing worker settings" in status.text)
            wait.until(lambda _: "Repair worker" in status.text)
            self.assertEqual(
                status.find_element(By.CSS_SELECTOR, "[data-vast-repair] button").get_attribute("data-worker-id"),
                "worker-vast",
            )
            self.assertNotIn("is starting", status.text)
            self.assertIn(job_id, status.text)
            assert_alert_controls(driver, status)
            link = status.find_element(By.LINK_TEXT, "Job Queue")
            self.assertTrue(link.get_attribute("href").endswith("#job_queue"))
            link.send_keys(Keys.TAB)
            dismiss = status.find_element(By.CSS_SELECTOR, "[aria-label='Dismiss']")
            self.assertEqual(driver.switch_to.active_element, dismiss)
            self.assertEqual(dismiss.value_of_css_property("outline-style"), "solid")
            dismiss.click()
            wait.until(lambda _: not status.text)

        self.for_each_browser("vast_launch_notice", scenario)

    def test_job_details_link_to_the_received_worker_outputs(self):
        import asyncio
        from uuid import uuid4

        from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository

        job_id = "returned-worker-output"
        config_name = "Worker archive browser test"
        self.register_job(job_id, "Archive worker", "L40S", config_name=config_name)
        repo = JobRepository(self.home_path / ".simpletuner" / "cloud" / "jobs.db")
        asyncio.run(repo.update(job_id, {"metadata": {"config": {"return_worker_outputs": True}}}))
        upload = f"{self.base_url}/api/workers/job/{job_id}/output-archive/{uuid4().hex}"
        headers = {"X-Worker-Token": f"{job_id}-token"}
        artifact = b"worker archive test payload"
        requests.put(upload, headers=headers, params={"offset": 0}, data=artifact, timeout=10).raise_for_status()
        requests.post(upload, headers=headers, json={"size": len(artifact)}, timeout=10).raise_for_status()

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#job_queue")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 15)
            row = wait.until(
                EC.element_to_be_clickable(
                    (By.XPATH, f"//div[contains(@class, 'job-queue-item')][.//div[text()='{config_name}']]")
                )
            )
            self.dismiss_onboarding(driver)
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".onboarding-overlay")))
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", row)
            row.click()
            link = wait.until(EC.visibility_of_element_located((By.LINK_TEXT, "Download worker outputs")))
            download = f"{self.base_url}/api/cloud/jobs/{job_id}/output-archive"
            self.assertEqual(link.get_attribute("href"), download)
            self.assertEqual(requests.get(download, timeout=10).content, artifact)

        self.for_each_browser("remote_worker_output_download", scenario)

    def test_running_worker_shows_remote_logs_and_clears_local_pid_error(self):
        job_id = "remote-log-queue"
        worker_name = "Remote test worker"
        progress = "Epoch 1/4, Steps:   1%|          | 42/4000 [00:42<1:05:58, step_loss=0.0198]"
        redraw = progress.replace("0.0198", "0.0516")
        raw_log = f"\x1b[0m\r{redraw}\x1b[0m\r{progress}\x1b[0m\r{progress}\x1b[0m\rStep 42 entered validation"
        log_text = f"{progress}\nStep 42 entered validation"
        self.register_job(job_id, worker_name, "L40S", error_message="Job orphaned (no PID tracked)")

        heartbeat_url = f"{self.base_url}/api/workers/heartbeat"
        heartbeat = {"worker_id": f"worker-{job_id}", "status": "busy", "current_job_id": job_id}
        headers = {"X-Worker-Token": f"{job_id}-token"}
        # An agent already running an older build still clears the stale error.
        requests.post(heartbeat_url, json=heartbeat, headers=headers, timeout=10).raise_for_status()
        requests.post(
            f"{self.base_url}/api/workers/job/{job_id}/status",
            json={"status": "training"},
            headers=headers,
            timeout=10,
        ).raise_for_status()
        job = requests.get(f"{self.base_url}/api/cloud/jobs/{job_id}", timeout=10).json()["job"]
        self.assertIsNone(job["error_message"])
        self.assertIsNone(job["completed_at"])
        self.assertEqual(job["status"], "running")

        requests.post(heartbeat_url, json={**heartbeat, "log_tail": raw_log}, headers=headers, timeout=10).raise_for_status()

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#job_queue")
            wait = WebDriverWait(driver, 20)
            wait.until(EC.presence_of_element_located((By.ID, "job-queue-tab-content")))
            self.dismiss_onboarding(driver)
            driver.execute_script("Alpine.$data(document.querySelector('.dashboard-wrapper')).eventDockCollapsed = true;")
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".filter-running"))).click()
            row = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".job-queue-item.job-running")))
            self.assertEqual(row.find_element(By.CSS_SELECTOR, ".status-badge").text.lower(), "running")
            self.assertTrue(row.find_element(By.CSS_SELECTOR, '[aria-label="Stop training run"]').is_enabled())
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", row)
            row.click()
            button = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".job-details-card .job-actions button")))
            detail_status = driver.find_element(By.CSS_SELECTOR, ".job-details-card .status-badge")
            self.assertEqual(detail_status.text.lower(), "running")
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", button)
            self.assertEqual(button.text, "View Logs")
            self.assertFalse(driver.find_elements(By.CSS_SELECTOR, ".error-section"))
            button.click()
            log = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "#jobLogsModal .logs-content")))
            self.assertEqual(log.get_property("textContent"), log_text)
            copy = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "#jobLogsModal [aria-label='Copy job logs']")))
            self.assertEqual(copy.text, "Copy")
            search = driver.find_element(By.CSS_SELECTOR, "#jobLogsModal [aria-label='Search logs']")
            search.send_keys("validation")
            wait.until(lambda _: log.get_property("textContent") == "Step 42 entered validation")
            driver.execute_script(
                """
                Object.defineProperty(navigator, 'clipboard', {
                    configurable: true,
                    value: {writeText: async text => { window.copiedJobLogs = text; }}
                });
                """
            )
            copy.click()
            wait.until(lambda d: d.execute_script("return window.copiedJobLogs") == log_text)
            self.assertTrue(log.is_displayed())
            size = driver.get_window_size()
            self.addCleanup(driver.set_window_size, size["width"], size["height"])
            driver.set_window_size(390, 800)
            wait.until(lambda _: not copy.text)
            self.assertTrue(copy.find_element(By.CSS_SELECTOR, ".fa-copy").is_displayed())
            self.assertEqual(copy.accessible_name, "Copy job logs")

        self.for_each_browser("remote_worker_job_logs", scenario)

        final_log = log_text + "\nTraining finished"
        requests.post(
            f"{self.base_url}/api/workers/job/{job_id}/status",
            json={"status": "completed", "log_tail": raw_log + "\nTraining finished"},
            headers=headers,
            timeout=10,
        ).raise_for_status()
        requests.post(heartbeat_url, json={**heartbeat, "log_tail": raw_log}, headers=headers, timeout=10).raise_for_status()
        logs = requests.get(f"{self.base_url}/api/cloud/jobs/{job_id}/logs", timeout=10).json()["logs"]
        self.assertEqual(logs, final_log)

    def test_starting_worker_shows_pending_badges_and_remains_stoppable(self):
        job_id = "starting-worker-queue"
        config_name = "Starting worker run"
        self.register_job(job_id, "Starting test worker", "L40S", config_name=config_name, status="starting")

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#job_queue")
            wait = WebDriverWait(driver, 20)
            queue = wait.until(EC.visibility_of_element_located((By.ID, "job-queue-tab-content")))
            self.dismiss_onboarding(driver)
            driver.execute_script("Alpine.$data(document.querySelector('.dashboard-wrapper')).eventDockCollapsed = true;")
            row = wait.until(
                EC.element_to_be_clickable(
                    (By.XPATH, f"//div[contains(@class, 'job-queue-item')][.//div[text()='{config_name}']]")
                )
            )
            row_badge = row.find_element(By.CSS_SELECTOR, ".status-badge.status-pending")
            self.assertEqual(row_badge.text, "Pending")
            self.assertTrue(row.find_element(By.CSS_SELECTOR, ".job-indicator i.fa-clock").is_displayed())
            self.assertTrue(row.find_element(By.CSS_SELECTOR, '[aria-label="Stop training run"]').is_enabled())
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", row)
            row.click()
            detail_badge = wait.until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, ".job-details-card .status-badge.status-pending"))
            )
            self.assertEqual(detail_badge.text, "Pending")
            self.assertFalse(driver.find_elements(By.CLASS_NAME, "queue-dial"))
            self.assertTrue(queue.find_element(By.XPATH, ".//button[normalize-space()='Cancel']").is_enabled())

            requests.post(
                f"{self.base_url}/api/workers/job/{job_id}/status",
                json={"status": "training"},
                headers={"X-Worker-Token": job_id + "-token"},
                timeout=10,
            ).raise_for_status()
            driver.execute_async_script("Alpine.$data(arguments[0]).loadJobs(true).then(arguments[1])", queue)
            detail_badge = wait.until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, ".job-details-card .status-badge.status-running"))
            )
            for badge in row.find_element(By.CSS_SELECTOR, ".status-badge.status-running"), detail_badge:
                self.assertEqual(badge.text, "Running")
            self.assertTrue(driver.find_element(By.CLASS_NAME, "queue-dial").is_displayed())

        self.for_each_browser("starting_worker_job_badge", scenario)


class WorkerLatencyTestCase(WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED

    def test_choose_workers_and_measure_both_directions(self):
        from concurrent.futures import ThreadPoolExecutor
        from contextlib import ExitStack

        url = f"{self.base_url}/api/admin/workers"
        workers = []
        for name in ("North GPU", "South GPU", "West GPU"):
            response = requests.post(url, json={"name": name}, timeout=5)
            response.raise_for_status()
            worker = response.json()
            self.addCleanup(requests.delete, f"{url}/{worker['worker_id']}", timeout=5)
            requests.patch(
                f"{url}/{worker['worker_id']}", json={"distributed_address_override": "localhost"}, timeout=5
            ).raise_for_status()
            workers.append(worker)

        def reply(stream, token, target_id, rtt):
            event = next(line for line in stream.iter_lines(chunk_size=1) if line.startswith(b"data: "))
            command = json.loads(event[6:])
            self.assertEqual(command["targets"], {target_id: "localhost"})
            requests.post(
                f"{self.base_url}/api/workers/latency-result",
                headers={"X-Worker-Token": token},
                json={"request_id": command["request_id"], "results": {target_id: rtt}},
                timeout=5,
            ).raise_for_status()

        def scenario(driver, _):
            with ExitStack() as stack:
                streams = []
                for worker in workers[:2]:
                    stream = stack.enter_context(
                        requests.get(
                            f"{self.base_url}/api/workers/stream",
                            params={"worker_id": worker["worker_id"], "latency_test": True},
                            headers={"X-Worker-Token": worker["token"]},
                            stream=True,
                            timeout=25,
                        )
                    )
                    stream.raise_for_status()
                    streams.append(stream)
                driver.get(f"{self.base_url}/web/trainer#workers")
                wait = WebDriverWait(driver, 15)
                wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, "#workers-tab-content tbody"), "North GPU"))
                self.dismiss_onboarding(driver)
                driver.find_element(By.XPATH, "//button[normalize-space()='Latency test']").click()
                dialog = wait.until(
                    EC.visibility_of_element_located((By.CSS_SELECTOR, 'dialog[aria-label="Worker latency test"]'))
                )
                toggle = dialog.find_element(By.CSS_SELECTOR, "button[aria-expanded]")
                run = dialog.find_element(By.XPATH, ".//button[normalize-space()='Run test']")
                toggle.click()
                dialog.find_element(By.XPATH, ".//button[normalize-space()='Select none']").click()
                self.assertFalse(run.is_enabled())
                search = dialog.find_element(By.CSS_SELECTOR, "input[type=search]")
                search.send_keys("west")
                checkbox = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "dialog[open] input[type=checkbox]")))
                self.assertEqual(checkbox.find_element(By.XPATH, "..").text.splitlines()[0], "West GPU")
                dialog.find_element(By.XPATH, ".//button[normalize-space()='Select all']").click()
                wait.until(lambda _: checkbox.is_selected())
                checkbox.click()
                toggle.click()
                table = dialog.find_element(By.TAG_NAME, "table")
                self.assertNotIn("West GPU", table.text)
                with ThreadPoolExecutor(2) as pool:
                    replies = [
                        pool.submit(reply, streams[i], workers[i]["token"], workers[1 - i]["worker_id"], rtt)
                        for i, rtt in enumerate([1.25, 3.5])
                    ]
                    run.click()
                    for future in replies:
                        future.result(timeout=20)
                for name, rtt in [("North GPU", "1.25 ms"), ("South GPU", "3.5 ms")]:
                    row = table.find_element(By.XPATH, f".//tbody/tr[th='{name}']")
                    wait.until(lambda _: rtt in row.text)
                dialog.find_element(By.CSS_SELECTOR, 'button[aria-label="Close"]').click()
                wait.until(lambda _: not dialog.is_displayed())

        self.for_each_browser("worker_latency_matrix", scenario)


class WorkerThroughputTestCase(WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED

    def test_measure_selected_workers_in_every_schedule_and_duplex_mode(self):
        import asyncio
        import threading
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import patch

        from simpletuner.worker_agent import WorkerAgent, WorkerConfig

        admin = f"{self.base_url}/api/admin/workers"
        agents = []
        for name in ("Benchmark A", "Benchmark B", "Benchmark C"):
            created = requests.post(admin, json={"name": name}, timeout=5)
            created.raise_for_status()
            worker = created.json()
            self.addCleanup(requests.delete, f"{admin}/{worker['worker_id']}", timeout=5)
            requests.post(
                f"{self.base_url}/api/workers/register",
                headers={"X-Worker-Token": worker["token"]},
                json={"name": name, "persistent": True, "gpu_info": {"distributed_address": "127.0.0.1"}},
                timeout=5,
            ).raise_for_status()
            agent = WorkerAgent(WorkerConfig(self.base_url, worker["token"], name, persistent=True))
            agent.worker_id = worker["worker_id"]
            agents.append(agent)

        stop = threading.Event()

        async def serve():
            tasks = [asyncio.create_task(agent._run_event_loop()) for agent in agents]
            try:
                await asyncio.to_thread(stop.wait)
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

        def scenario(driver, _):
            wait = WebDriverWait(driver, 20)
            driver.get(f"{self.base_url}/web/trainer#workers")
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, "#workers-tab-content tbody"), "Benchmark C"))
            self.dismiss_onboarding(driver)
            latency = driver.find_element(By.XPATH, "//button[normalize-space()='Latency test']")
            button = driver.find_element(By.XPATH, "//button[normalize-space()='Throughput test']")
            self.assertLessEqual(latency.rect["x"] + latency.rect["width"], button.rect["x"] + 1)
            button.click()
            dialog = wait.until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, 'dialog[aria-label="Worker throughput test"]'))
            )
            schedule, duplex = [Select(el) for el in dialog.find_elements(By.TAG_NAME, "select")]
            run = dialog.find_element(By.XPATH, ".//button[normalize-space()='Run test']")
            driver.execute_script(
                """
                window.throughputCalls = [];
                const fetch = window.fetch;
                window.fetch = (...args) => {
                    if (args[0] === '/api/admin/workers/throughput-test') {
                        window.throughputCalls.push(JSON.parse(args[1].body));
                        if (window.throughputCalls.length === 2) {
                            const table = document.querySelector('dialog[open] tbody');
                            window.partialThroughput = [...table.querySelectorAll('td')].filter(td => td.textContent.includes('Gbit/s')).length;
                        }
                    }
                    return fetch(...args);
                };
            """
            )
            for mode in ("parallel", "sequential"):
                for direction in ("half", "full"):
                    schedule.select_by_value(mode)
                    duplex.select_by_value(direction)
                    driver.execute_script("window.throughputCalls = []")
                    run.click()
                    wait.until(
                        lambda _: driver.execute_script("return window.throughputCalls.length > 0") and run.is_enabled()
                    )
                    if mode == "sequential":
                        self.assertEqual(driver.execute_script("return window.partialThroughput"), 2)
                    values = [cell.text for cell in dialog.find_elements(By.CSS_SELECTOR, "tbody td")]
                    self.assertEqual(values.count("—"), 3)
                    measured = [v for v in values if v != "—"]
                    self.assertEqual(len(measured), 6)
                    self.assertTrue(
                        all(v.endswith(" Gbit/s") and float(v.split()[0].replace(",", "")) > 0 for v in measured), values
                    )
                    calls = driver.execute_script("return window.throughputCalls")
                    self.assertEqual([call["duplex"] for call in calls], [direction] * (1 if mode == "parallel" else 3))
                    self.assertEqual([len(call["worker_ids"]) for call in calls], [3] if mode == "parallel" else [2, 2, 2])

        with patch("simpletuner.worker_throughput.TRANSFER_SECONDS", 0.1), ThreadPoolExecutor(1) as pool:
            server = pool.submit(asyncio.run, serve())
            try:
                selected = {agent.worker_id for agent in agents}

                def all_connected(_):
                    workers = requests.get(admin, timeout=5).json()["workers"]
                    return selected <= {w["worker_id"] for w in workers if w["connected"]}

                WebDriverWait(None, 10).until(all_connected)
                self.for_each_browser("worker_throughput_matrix", scenario)
            finally:
                stop.set()
                server.result(timeout=10)


class TrainingEventsWorkerFilterTestCase(_TrainingWorkerFixture, WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    MAX_BROWSERS = 1

    def test_filters_live_worker_logs_and_validation_and_restores_on_refresh(self):
        image = BytesIO()
        Image.new("RGB", (2, 2), "red").save(image, format="PNG")
        encoded_image = base64.b64encode(image.getvalue()).decode("ascii")

        def report_log(job_id, log_tail):
            requests.post(
                f"{self.base_url}/api/workers/heartbeat",
                headers={"X-Worker-Token": job_id + "-token"},
                json={"worker_id": f"worker-{job_id}", "status": "busy", "current_job_id": job_id, "log_tail": log_tail},
                timeout=10,
            ).raise_for_status()

        def report_validation(job_id, message):
            requests.post(
                f"{self.base_url}/api/workers/job/{job_id}/validation",
                headers={"X-Worker-Token": job_id + "-token"},
                json={"message": message, "timestamp": datetime.now(timezone.utc).isoformat(), "images": [encoded_image]},
                timeout=10,
            ).raise_for_status()

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer")
            wait = WebDriverWait(driver, 25)
            wait.until(
                lambda d: d.execute_script(
                    "return window.eventHandler?.sseRegistered && !!window.Alpine?.store('trainer')?.defaults"
                )
            )
            self.dismiss_onboarding(driver)
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".onboarding-overlay")))

            def visible_events():
                return driver.find_elements(By.CSS_SELECTOR, "#eventList .event-item:not([hidden])")

            def visible_text():
                return " ".join(event.get_property("textContent") for event in visible_events())

            def select(element_id):
                return Select(driver.find_element(By.ID, element_id))

            worker_filter = "eventWorkerFilter"
            severity = "eventSeverityFilter"

            requests.post(
                f"{self.base_url}/callback",
                json={"type": "notification", "message": "Dock local message"},
                timeout=10,
            ).raise_for_status()
            wait.until(lambda _: "Dock local message" in visible_text())
            self.assertFalse(driver.find_element(By.ID, worker_filter).is_displayed())

            self.register_job("dock-a", "Worker A", "L40S", group={"worker_ids": ["worker-dock-a", "worker-dock-peer"]})
            self.register_job("dock-b", "Worker B", "H200")
            self.register_job("dock-peer", "Silent worker", "L40S")
            self.register_job("dock-c", "Validation worker", "H200")
            plain_message = "Plain output with <em> and [ERROR] in its message." + " More log output." * 8
            a_log = (
                "[RANK 3] [INFO] Dock A info\n"
                "[RANK 2] [INFO] [RANK 5] Peer status\n"
                "[RANK 0] 2026-11-29 14:16:01,921 [WARNING] [RANK 0] Dock A warning\n"
                "11/29/2026 14:16:02 - CRITICAL - Dock A error\n"
                f"{plain_message}\n"
            )
            report_log("dock-a", a_log)
            report_log("dock-b", "[WARNING] Dock B warning\n")
            report_validation("dock-a", "Dock A validation")
            report_validation("dock-b", "Dock B validation")
            report_validation("dock-c", "Dock C validation")

            wait.until(lambda _: driver.find_element(By.ID, worker_filter).is_displayed())
            self.assertEqual(select(worker_filter).first_selected_option.text, "All")
            wait.until(
                lambda _: all(text in visible_text() for text in ("Dock A warning", "Dock B warning", "Dock C validation"))
            )
            self.assertCountEqual(
                [option.text for option in select(worker_filter).options],
                ["All", "Local", "Worker A", "Worker B", "Validation worker"],
            )
            worker_rows = '#eventList .event-item[data-worker-id="worker-dock-a"]'
            messages = [item.text for item in driver.find_elements(By.CSS_SELECTOR, f"{worker_rows} .event-message")]
            self.assertIn("[RANK 3] Dock A info", messages)
            self.assertIn("[RANK 2] [RANK 5] Peer status", messages)
            warning = driver.find_element(By.CSS_SELECTOR, f"{worker_rows}.event-item-warning")
            error = driver.find_element(By.CSS_SELECTOR, f"{worker_rows}.event-item-error")
            for row, level, timestamp, message in (
                (warning, "Warning", "[2026-11-29 14:16:01,921]", "[RANK 0] Dock A warning"),
                (error, "Error", "[11/29/2026 14:16:02]", "Dock A error"),
            ):
                self.assertEqual(row.find_element(By.CSS_SELECTOR, ".timestamp").text, timestamp)
                self.assertEqual(row.find_element(By.CSS_SELECTOR, ".event-type").text, level)
                self.assertEqual(row.find_element(By.CSS_SELECTOR, ".event-message").text, message)
                self.assertNotEqual(row.value_of_css_property("border-left-color"), "rgba(0, 0, 0, 0)")

            plain = driver.find_element(By.XPATH, "//div[@class='event-message' and starts-with(text(), 'Plain output')]")
            self.assertEqual(plain.text, plain_message)
            self.assertEqual(plain.find_elements(By.CSS_SELECTOR, "em"), [])
            plain_row = plain.find_element(By.XPATH, "..")
            self.assertEqual(plain_row.get_dom_attribute("data-severity"), "info")
            self.assertEqual(plain_row.find_elements(By.CSS_SELECTOR, ".timestamp"), [])
            local_row = driver.find_element(
                By.XPATH, "//div[@class='event-message' and text()='Dock local message']/parent::div"
            )

            driver.find_element(By.CSS_SELECTOR, ".sidebar [data-tab='notifications']").click()
            wait.until(EC.visibility_of_element_located((By.ID, "notifications-tab-content")))
            wait.until(lambda d: d.execute_script("return !!document.getElementById('css-notifications')?.sheet"))

            def assert_header_alignment():
                positions = driver.execute_script(
                    """
                    return Array.from(arguments, row => {
                        const range = document.createRange();
                        range.selectNodeContents(row.querySelector('.event-type'));
                        const label = range.getBoundingClientRect();
                        const header = row.querySelector('.event-header').getBoundingClientRect();
                        const message = row.querySelector('.event-message').getBoundingClientRect();
                        return [label.x + label.width / 2, header.bottom, message.top];
                    });
                    """,
                    local_row,
                    warning,
                    error,
                    plain_row,
                )
                centres = [centre for centre, _, _ in positions]
                for _, header_bottom, message_top in positions:
                    self.assertGreaterEqual(message_top, header_bottom, "Log message overlaps the metadata row")
                self.assertLessEqual(max(centres) - min(centres), 1)

            assert_header_alignment()
            previous_size = driver.get_window_size()
            try:
                driver.set_window_size(420, 800)
                assert_header_alignment()
            finally:
                driver.set_window_size(previous_size["width"], previous_size["height"])

            self.assertIn(
                "[2026-11-29 14:16:01,921] Worker A log [WARNING] [RANK 0] Dock A warning",
                driver.execute_script("return eventHandler.buildClipboardPayload()"),
            )

            select(worker_filter).select_by_visible_text("Worker A")
            wait.until(lambda _: "Dock A validation" in visible_text())
            self.assertNotIn("Dock B", visible_text())
            self.assertNotIn("Dock local message", visible_text())
            images = driver.find_elements(By.CSS_SELECTOR, "#eventList .event-item:not([hidden]) img.event-image")
            self.assertEqual(len(images), 1)
            self.assertIn("Dock A validation", images[0].get_attribute("alt"))

            select(severity).select_by_value("warning")
            report_log("dock-a", a_log + "[WARNING] Dock A next warning\n")
            report_validation("dock-a", "Dock A next validation")
            wait.until(lambda _: "Dock A next warning" in visible_text())
            self.assertEqual(visible_text().count("Dock A warning"), 1)
            self.assertNotIn("Dock A info", visible_text())
            self.assertNotIn("validation", visible_text())

            driver.refresh()
            wait.until(lambda _: "Dock A next warning" in visible_text())
            self.assertEqual(select(worker_filter).first_selected_option.text, "Worker A")
            self.assertEqual(select(severity).first_selected_option.get_attribute("value"), "warning")
            self.assertNotIn("Dock B", visible_text())
            self.assertNotIn("validation", visible_text())

            select(severity).select_by_value("all")
            select(worker_filter).select_by_visible_text("Local")
            wait.until(lambda _: "Dock local message" in visible_text())
            self.assertNotIn("Dock A", visible_text())
            self.assertNotIn("Dock B", visible_text())

        self.for_each_browser("training_events_worker_filter", scenario)


class TrainingEventsWorkerTracebackTestCase(_TrainingWorkerFixture, WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    MAX_BROWSERS = 1

    def register_traceback_worker(self, job_id):
        import asyncio

        from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository
        from simpletuner.simpletuner_sdk.server.services.worker_repository import WorkerRepository

        self.register_job(job_id, "Traceback worker", "H200")
        cloud_dir = self.home_path / ".simpletuner" / "cloud"

        def remove_fixture():
            asyncio.run(JobRepository(cloud_dir / "jobs.db").delete(job_id))
            asyncio.run(WorkerRepository(cloud_dir / "workers.db").delete_worker(f"worker-{job_id}"))

        self.addCleanup(remove_fixture)

    def report_worker_log(self, job_id, lines):
        requests.post(
            f"{self.base_url}/api/workers/heartbeat",
            headers={"X-Worker-Token": job_id + "-token"},
            json={
                "worker_id": f"worker-{job_id}",
                "status": "busy",
                "current_job_id": job_id,
                "log_tail": "\n".join(lines) + "\n",
            },
            timeout=10,
        ).raise_for_status()

    def test_traceback_stays_in_one_error_event_across_heartbeats(self):
        job_id = "dock-traceback"
        self.register_traceback_worker(job_id)
        header = "Traceback (most recent call last):"
        rank11 = [
            f"[rank11]: {header}",
            '[rank11]:   File "batch_fetcher.py", line 126, in _dequeue',
            "[rank11]:     item = self.queue.get(timeout=0.1)",
            "[rank11]: _queue.Empty",
            "[rank11]: During handling of the above exception, another exception occurred:",
            f"[rank11]: {header}",
            '[rank11]:   File "trainer.py", line 20, in run',
            "[rank11]:     fetch_batch()",
            "[rank11]: RuntimeError: Batch fetch failed",
        ]
        rank7 = [
            f"[rank7]: {header}",
            '[rank7]:   File "trainer.py", line 33, in run',
            "[rank7]: ValueError: Invalid batch",
        ]
        progress = "Epoch 1/4 Steps:   0%|          | 6/4000 [00:05<1:00:00, step_loss=0.0198]"
        first_tail = [progress + rank11[0], rank11[1], rank7[0], rank11[2]]
        warning = "Worker cleanup complete"

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 25)
            selector = f'#eventList .event-item[data-worker-id="worker-{job_id}"]:not([hidden]) .event-message'

            def messages():
                return [element.get_property("textContent") for element in driver.find_elements(By.CSS_SELECTOR, selector)]

            self.report_worker_log(job_id, first_tail)
            partial = "\n".join(rank11[:3])
            wait.until(lambda _: any(rank11[2] in message for message in messages()))
            self.assertCountEqual(messages(), [partial, rank7[0]])

            Select(driver.find_element(By.ID, "eventSeverityFilter")).select_by_value("error")
            self.assertCountEqual(messages(), [partial, rank7[0]])

            # The rolling snapshot repeats some of the first heartbeat and adds frames for both ranks.
            self.report_worker_log(
                job_id, first_tail[1:] + [rank7[1], rank11[3], rank7[2], *rank11[4:], f"[WARNING] {warning}"]
            )
            complete = "\n".join(rank11)
            wait.until(lambda _: any(rank11[-1] in message for message in messages()))
            self.assertCountEqual(messages(), [complete, "\n".join(rank7)])

            bodies = driver.find_elements(By.CSS_SELECTOR, selector)
            self.assertTrue(all(body.value_of_css_property("white-space") == "pre-wrap" for body in bodies))
            self.assertTrue(
                all("event-item-error" in body.find_element(By.XPATH, "..").get_attribute("class") for body in bodies)
            )
            self.assertIn(complete, driver.execute_script("return eventHandler.buildClipboardPayload()"))
            Select(driver.find_element(By.ID, "eventSeverityFilter")).select_by_value("all")
            self.assertCountEqual(messages(), [complete, "\n".join(rank7), warning])

            # Reopening the dock can start inside a traceback, with no earlier heartbeat in memory.
            Select(driver.find_element(By.ID, "eventSeverityFilter")).select_by_value("error")
            for first_visible_line in (1, 4):
                with self.subTest(first_visible_line=first_visible_line):
                    trailing_logs = [
                        f"[INFO] Worker exit log {index}" for index in range(50 + first_visible_line - len(rank11))
                    ]
                    self.report_worker_log(job_id, rank11 + trailing_logs)
                    driver.refresh()
                    clipped_trace = "\n".join(rank11[first_visible_line:])
                    wait.until(lambda _: any(rank11[-1] in message for message in messages()))
                    self.assertEqual(messages(), [clipped_trace])

                    worker_rows = driver.find_elements(By.CSS_SELECTOR, f'#eventList [data-worker-id="worker-{job_id}"]')
                    self.assertEqual(len(worker_rows), len(trailing_logs) + 1)
            Select(driver.find_element(By.ID, "eventSeverityFilter")).select_by_value("all")

        self.for_each_browser("training_events_worker_traceback", scenario)

    def test_torchelastic_report_stays_in_one_error_row_after_refresh_and_tail_clipping(self):
        job_id = "dock-elastic"
        self.register_traceback_worker(job_id)
        border = "=" * 60
        section = "-" * 60
        root = [
            "[0]:",
            "  time      : 2026-12-02_05:50:21",
            "  host      : gpu-peer.example",
            "  rank      : 26 (local_rank: 2)",
            "  exitcode  : 1 (pid: 1842)",
            "  error_file: <N/A>",
            "  traceback : To enable traceback see: https://pytorch.org/docs/stable/elastic/errors.html",
            border,
        ]
        report = [
            "Traceback (most recent call last):",
            '  File "launch.py", line 12, in main',
            "    run()",
            "torch.distributed.elastic.multiprocessing.errors.ChildFailedError:",
            border,
            "simpletuner.train FAILED",
            section,
            "Failures:",
            "[1]:",
            "  time      : 2026-12-02_05:50:22",
            "  host      : gpu-peer.example",
            "  rank      : 27 (local_rank: 3)",
            "  exitcode  : 1 (pid: 1843)",
            "  error_file: worker-error.json",
            "  traceback : Traceback (most recent call last):",
            '    File "trainer.py", line 20, in train',
            "      run_step()",
            "  ValueError: Invalid batch",
            section,
            "Root Cause (first observed failure):",
            *root,
        ]
        cutoff = report.index(root[3]) + 1
        ordinary = "  host: cleanup finished"

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 25)
            selector = f'#eventList .event-item[data-worker-id="worker-{job_id}"]:not([hidden])'

            def rows():
                return [
                    (
                        row.get_dom_attribute("data-severity"),
                        row.find_element(By.CLASS_NAME, "event-message").get_property("textContent"),
                    )
                    for row in driver.find_elements(By.CSS_SELECTOR, selector)
                ]

            first = "\n".join(report[:cutoff])
            self.report_worker_log(job_id, report[:cutoff])
            wait.until(lambda _: rows() == [("error", first)])

            complete = "\n".join(report)
            self.report_worker_log(job_id, [*report[2:], ordinary])
            wait.until(lambda _: rows() == [("info", ordinary), ("error", complete)])

            Select(driver.find_element(By.ID, "eventSeverityFilter")).select_by_value("error")
            self.assertEqual(rows(), [("error", complete)])
            self.assertIn(complete, driver.execute_script("return eventHandler.buildClipboardPayload()"))

            first_field = report.index(root[2], report.index("Root Cause (first observed failure):"))
            clipped = "\n".join(report[first_field:])
            trailing_logs = [f"[INFO] Cleanup message {i}" for i in range(50 - len(report[first_field:]))]
            self.report_worker_log(job_id, report + trailing_logs)
            driver.refresh()
            wait.until(lambda _: rows() == [("error", clipped)])
            Select(driver.find_element(By.ID, "eventSeverityFilter")).select_by_value("all")
            all_rows = driver.find_elements(By.CSS_SELECTOR, f'#eventList .event-item[data-worker-id="worker-{job_id}"]')
            self.assertEqual(len(all_rows), len(trailing_logs) + 1)

        self.for_each_browser("training_events_elastic_report", scenario)


class TrainingEventsClearTestCase(WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    MAX_BROWSERS = 1

    def test_clear_removes_filtered_events_and_skips_late_history(self):
        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer")
            wait = WebDriverWait(driver, 20)
            wait.until(
                lambda d: d.execute_script(
                    "return window.eventHandler?.sseRegistered && !!window.Alpine?.store('trainer')?.defaults"
                )
            )
            self.dismiss_onboarding(driver)
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".onboarding-overlay")))

            dock = (By.CSS_SELECTOR, ".event-dock-body")
            clear = (By.CSS_SELECTOR, '[aria-label="Clear events"]')
            toggle = (By.CSS_SELECTOR, '[aria-label="Toggle events panel"]')
            severity = Select(driver.find_element(By.ID, "eventSeverityFilter"))
            worker = Select(driver.find_element(By.ID, "eventWorkerFilter"))

            def event_text(visible_only=False):
                return driver.execute_script(
                    r"""
                    const selector = '#eventList .event-item' + (arguments[0] ? ':not([hidden])' : '');
                    return Array.from(document.querySelectorAll(selector), row => row.textContent).join('\n');
                    """,
                    visible_only,
                )

            def report_worker_log(lines):
                driver.execute_script(
                    """
                    eventHandler.updateWorkerLogs({
                        logs: [{
                            job_id: 'clear-job', worker_id: 'clear-worker',
                            worker_name: 'Clear worker', lines: arguments[0],
                        }],
                    });
                    """,
                    lines,
                )

            before_clear = datetime.now(timezone.utc)
            driver.execute_script(
                """
                eventHandler.processProcessKeeperEvents(Array.from({length: 24}, (_, index) => ({
                    type: 'notification', severity: 'info', message: 'Old local event ' + index, timestamp: arguments[0],
                })));
                """,
                before_clear.timestamp(),
            )
            old_lines = ["[INFO] Old worker info", "[WARNING] Old worker warning"]
            report_worker_log(old_lines)
            worker.select_by_visible_text("Clear worker")
            severity.select_by_value("warning")
            self.assertIn("Old worker warning", event_text(visible_only=True))
            self.assertNotIn("Old worker info", event_text(visible_only=True))
            self.assertIn("Old local event 0", event_text())

            wait.until(EC.element_to_be_clickable(clear)).click()
            self.assertEqual(event_text(), "")
            driver.find_element(*toggle).click()
            wait.until(EC.invisibility_of_element_located(dock))

            # These events were generated before Clear but reached the dock afterward.
            driver.execute_script(
                """
                eventHandler.processProcessKeeperEvents([{
                    type: 'notification', message: 'Late local history', timestamp: arguments[0],
                }]);
                """,
                before_clear.timestamp(),
            )
            for event in (
                {"type": "notification", "message": "Late callback history", "timestamp": before_clear.isoformat()},
                {
                    "type": "training.validation",
                    "message": "Late validation history",
                    "timestamp": before_clear.isoformat(),
                },
                {"type": "notification", "message": "New local event"},
            ):
                requests.post(f"{self.base_url}/callback", json=event, timeout=10).raise_for_status()
            wait.until(lambda _: "New local event" in event_text())
            report_worker_log(old_lines + ["[WARNING] New worker warning"])

            driver.find_element(*toggle).click()
            wait.until(EC.visibility_of_element_located(dock))
            self.assertEqual(worker.first_selected_option.text, "Clear worker")
            self.assertEqual(severity.first_selected_option.get_attribute("value"), "warning")
            self.assertIn("New worker warning", event_text(visible_only=True))
            worker.select_by_visible_text("All")
            severity.select_by_value("all")
            self.assertIn("New local event", event_text(visible_only=True))
            self.assertNotIn("Old ", event_text())
            self.assertNotIn("Late ", event_text())

            driver.find_element(*toggle).click()
            wait.until(EC.invisibility_of_element_located(dock))
            driver.find_element(*clear).click()
            driver.find_element(*toggle).click()
            wait.until(EC.visibility_of_element_located(dock))
            self.assertEqual(event_text(), "")

        self.for_each_browser("clear_training_event_history", scenario)


class TrainingEventsScrollTestCase(WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    MAX_BROWSERS = 1

    def test_scrolling_reveals_older_matching_events_and_clear_discards_unloaded_rows(self):
        from selenium.webdriver.common.action_chains import ActionChains
        from selenium.webdriver.common.actions.wheel_input import ScrollOrigin

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer")
            wait = WebDriverWait(driver, 20)
            wait.until(
                lambda d: d.execute_script(
                    "return window.eventHandler?.sseRegistered && !!window.Alpine?.store('trainer')?.defaults"
                )
            )
            self.dismiss_onboarding(driver)
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".onboarding-overlay")))
            event_list = driver.find_element(By.ID, "eventList")
            worker = Select(driver.find_element(By.ID, "eventWorkerFilter"))
            severity = Select(driver.find_element(By.ID, "eventSeverityFilter"))

            def messages():
                return driver.execute_script(
                    """
                    return Array.from(arguments[0].querySelectorAll('.event-item:not([hidden]) .event-message'),
                                      message => message.textContent);
                    """,
                    event_list,
                )

            def scroll(delta):
                ActionChains(driver).scroll_from_origin(ScrollOrigin.from_element(event_list), 0, delta).perform()

            expected = [f"Paged worker A warning {index}" for index in reversed(range(67))]
            driver.execute_script(
                """
                const timestamp = new Date().toISOString();
                EventRenderer.renderEvent('validation', {
                    timestamp, workerId: 'Paged worker A', workerName: 'Paged worker A', severity: 'warning',
                    message: 'Earlier validation', images: [document.createElement('canvas').toDataURL()],
                });
                const sources = [['Paged worker A', 'warning'], ['Paged worker A', 'info'], ['Paged worker B', 'warning']];
                eventHandler.updateEventList(Array.from({length: 67}, (_, index) => sources.map(([worker, level]) => ({
                    id: 'dock-page-' + worker + level + index, timestamp, message_type: level,
                    worker_id: worker, worker_name: worker, message: worker + ' ' + level + ' ' + index,
                }))).flat());
                """
            )
            worker.select_by_visible_text("Paged worker A")
            severity.select_by_value("warning")
            self.assertEqual(messages(), expected[:25])
            copied = driver.execute_script("return eventHandler.buildClipboardPayload()")
            self.assertIn("Paged worker A warning 0", copied)
            self.assertNotIn("Paged worker B", copied)
            self.assertNotIn("Paged worker A info", copied)
            preview = event_list.find_element(
                By.CSS_SELECTOR, '.event-validation-preview[data-lightbox-label="Earlier validation"]'
            )
            self.assertFalse(preview.is_displayed())
            log_row = event_list.find_element(By.CSS_SELECTOR, ".event-item:not([hidden])")
            original_width = log_row.rect["width"]
            self.assertLessEqual(event_list.get_property("scrollWidth"), event_list.get_property("clientWidth"))

            scroll(100)
            wait.until(lambda _: event_list.get_property("scrollTop") > 0)
            self.assertEqual(messages(), expected[:25])

            scroll(100_000)
            wait.until(lambda _: messages() == expected[:50])
            anchor = driver.execute_script(
                """
                const list = arguments[0];
                const top = list.getBoundingClientRect().top;
                return Array.from(list.querySelectorAll('.event-item:not([hidden])'))
                    .find(row => row.getBoundingClientRect().bottom > top);
                """,
                event_list,
            )
            anchor_y = anchor.rect["y"]
            driver.execute_script(
                """
                eventHandler.updateEventList([{
                    id: 'dock-page-live', timestamp: new Date().toISOString(), message_type: 'warning',
                    worker_id: 'Paged worker A', worker_name: 'Paged worker A', message: 'New worker warning',
                }]);
                """
            )
            expected.insert(0, "New worker warning")
            self.assertEqual(messages(), expected[:51])
            wait.until(lambda _: abs(anchor.rect["y"] - anchor_y) <= 2)

            scroll(100_000)
            wait.until(lambda _: messages() == expected)
            scroll(100_000)
            self.assertEqual(messages(), expected)
            self.assertTrue(preview.is_displayed())
            self.assertAlmostEqual(log_row.rect["width"], original_width, delta=1)
            self.assertLessEqual(event_list.get_property("scrollWidth"), event_list.get_property("clientWidth"))

            severity.select_by_value("info")
            self.assertEqual(event_list.get_property("scrollTop"), 0)
            self.assertEqual(messages(), [f"Paged worker A info {index}" for index in range(66, 41, -1)])

            driver.find_element(By.CSS_SELECTOR, '[aria-label="Clear events"]').click()
            severity.select_by_value("all")
            self.assertFalse(event_list.find_elements(By.CSS_SELECTOR, ".event-item"))
            scroll(100_000)
            self.assertEqual(messages(), [])

        self.for_each_browser("training_events_infinite_scroll", scenario)


class ShutdownOptionsTestCase(WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    MAX_BROWSERS = 1

    def test_shutdown_submits_independent_job_options(self):
        self.with_sample_environment()

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web")
            wait = WebDriverWait(driver, 15)
            driver.execute_script(
                """
                window.shutdownRequests = [];
                const fetch = window.fetch;
                window.fetch = (url, options) => {
                    if (url !== '/api/system/shutdown') return fetch(url, options);
                    window.shutdownRequests.push(JSON.parse(options.body));
                    return Promise.resolve(new Response('{}', {status: 503}));
                };
                """
            )
            trigger = (By.ID, "shutdownBtn")
            modal = (By.ID, "shutdownConfirmModal")
            confirm = (By.ID, "confirmShutdownBtn")
            worker = (By.ID, "shutdownStopWorkerJobs")
            local = (By.ID, "shutdownStopLocalJobs")

            for index, override in enumerate((False, True), 1):
                button = wait.until(EC.element_to_be_clickable(trigger))
                self.dismiss_onboarding(driver)
                wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".onboarding-overlay")))
                button.click()
                opened = wait.until(EC.visibility_of_element_located(modal))
                self.assertFalse(opened.find_element(*worker).is_selected())
                self.assertTrue(opened.find_element(*local).is_selected())
                if override:
                    opened.find_element(*worker).click()
                    opened.find_element(*local).click()
                wait.until(EC.element_to_be_clickable(confirm)).click()
                wait.until(lambda d: d.execute_script("return window.shutdownRequests.length") == index)
                wait.until(EC.element_to_be_clickable(confirm))
                if not override:
                    opened.find_element(By.CSS_SELECTOR, ".modal-footer [data-bs-dismiss='modal']").click()
                    wait.until(EC.invisibility_of_element_located(modal))

            self.assertEqual(
                driver.execute_script("return window.shutdownRequests"),
                [
                    {"stop_worker_jobs": False, "stop_local_jobs": True},
                    {"stop_worker_jobs": True, "stop_local_jobs": False},
                ],
            )

        self.for_each_browser("shutdown_job_options", scenario)


class TrainingProgressRestoreTestCase(_TrainingWorkerFixture, WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    MAX_BROWSERS = 1

    def test_job_queue_aligns_progress_and_keeps_stop_inside_the_running_circle(self):
        for status in ("completed", "cancelled", "failed", "running", "pending"):
            self.register_job(
                "circle-" + status,
                "Queue worker",
                "L40S",
                status=status,
                config_name=status + "-run",
                group={"worker_providers": ["vast"]} if status == "completed" else None,
            )

        def report(step):
            requests.post(
                f"{self.base_url}/api/workers/job/circle-running/status",
                json={"progress": {"current": step, "total": 200}},
                headers={"X-Worker-Token": "circle-running-token"},
                timeout=10,
            ).raise_for_status()

        report(50)

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#job_queue")
            wait = WebDriverWait(driver, 15)
            meter = (By.CSS_SELECTOR, '.job-running [role="progressbar"]')
            wait.until(EC.visibility_of_element_located(meter))
            self.dismiss_onboarding(driver)
            wait.until(EC.text_to_be_present_in_element_attribute(meter, "aria-valuenow", "25"))
            report(125)
            wait.until(EC.text_to_be_present_in_element_attribute(meter, "aria-valuenow", "62.5"))
            panel = driver.find_element(By.CSS_SELECTOR, "#job-queue-tab-content > .card")
            self.assertTrue(panel.find_element(By.CLASS_NAME, "job-queue-filters").is_displayed())
            queue = panel.find_element(By.CLASS_NAME, "job-queue-list")
            driver.execute_script("Alpine.$data(arguments[0]).jobSearchQuery = 'circle-'", panel)
            wait.until(lambda _: len(queue.find_elements(By.CLASS_NAME, "job-circle")) == 5)
            circles = queue.find_elements(By.CLASS_NAME, "job-circle")
            self.assertEqual(len(circles), 5)
            self.assertEqual(len(queue.find_elements(By.CLASS_NAME, "job-interrupted")), 2)
            self.assertCountEqual(
                [bar.get_attribute("aria-valuenow") for bar in queue.find_elements(By.CSS_SELECTOR, '[role="progressbar"]')],
                ["0", "62.5", "100"],
            )
            (stop,) = queue.find_elements(By.CSS_SELECTOR, 'button[aria-label="Stop training run"]')
            for width in (1280, 390):
                driver.set_window_size(width, 950)
                self.assertEqual(len({circle.rect["x"] for circle in circles}), 1)
                ring = driver.find_element(*meter).rect
                button = stop.rect
                for axis, size in (("x", "width"), ("y", "height")):
                    self.assertAlmostEqual(button[axis] + button[size] / 2, ring[axis] + ring[size] / 2, delta=1)
            driver.execute_script("arguments[0].scrollIntoView({block:'center'});", stop)
            stop.click()
            wait.until(EC.alert_is_present()).dismiss()
            self.assertFalse(driver.execute_script("return Alpine.$data(arguments[0]).mobileDetails", panel))

            driver.set_window_size(1280, 950)
            provider = (
                By.XPATH,
                "//div[contains(@class,'job-queue-item')][.//div[text()='completed-run']]//span[@class='job-provider']",
            )
            vast = wait.until(EC.presence_of_element_located(provider))
            driver.execute_script("arguments[0].scrollIntoView({block:'center'});", vast)
            wait.until(EC.text_to_be_present_in_element(provider, "Vast.ai"))
            vast.click()
            details = (By.CSS_SELECTOR, ".job-details-body")
            wait.until(EC.text_to_be_present_in_element(details, "Vast.ai"))
            self.assertIn("GPU worker", driver.find_element(*details).text)
            driver.refresh()
            wait.until(EC.text_to_be_present_in_element(provider, "Vast.ai"))

        self.for_each_browser("job_queue_circles", scenario)

    def test_restores_each_dismissed_worker_from_job_queue(self):
        job_ids = ("first-restore", "second-restore")
        for job_id, worker in zip(job_ids, ("First worker", "Second worker")):
            self.register_job(job_id, worker, "L40S")
            requests.post(
                f"{self.base_url}/api/workers/job/{job_id}/status",
                json={"progress": {"current": 25, "total": 100, "metrics": {"loss": 0.15}}},
                headers={"X-Worker-Token": f"{job_id}-token"},
                timeout=10,
            ).raise_for_status()

        def scenario(driver, _):
            wait = WebDriverWait(driver, 20)

            def click(locator):
                element = wait.until(EC.element_to_be_clickable(locator))
                driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", element)
                element.click()

            def wait_for_queue():
                wait.until(EC.presence_of_element_located((By.ID, "job-queue-tab-content")))
                self.dismiss_onboarding(driver)
                driver.execute_script(
                    "Alpine.$data(document.querySelector('.dashboard-wrapper')).eventDockCollapsed = true;"
                )

            def card(job_id):
                return By.CSS_SELECTOR, f'.training-run[aria-label="{job_id}"]'

            def restore(job_id):
                click(
                    (
                        By.XPATH,
                        f"//div[contains(@class, 'job-queue-item')][.//span[@class='job-id' and text()='{job_id[:8]}']]",
                    )
                )
                click((By.CSS_SELECTOR, "[data-testid='restore-training-progress']"))
                wait.until(EC.visibility_of_element_located(card(job_id)))
                wait.until(lambda d: d.switch_to.active_element.get_attribute("aria-label") == job_id)

            driver.get(f"{self.base_url}/web/trainer#job_queue")
            wait_for_queue()
            for job_id in job_ids:
                click((By.CSS_SELECTOR, f'.training-run[aria-label="{job_id}"] .training-run-dismiss'))
                wait.until(EC.invisibility_of_element_located(card(job_id)))

            driver.refresh()
            wait_for_queue()
            for job_id in job_ids:
                wait.until(EC.invisibility_of_element_located(card(job_id)))

            restore(job_ids[0])
            self.assertFalse(driver.find_elements(*card(job_ids[1])))
            filter_field = driver.find_element(By.CSS_SELECTOR, ".training-progress-header input")
            filter_field.send_keys("First worker")
            toggle = driver.find_element(By.CLASS_NAME, "training-progress-toggle")
            toggle.send_keys(Keys.ENTER)
            wait.until(lambda _: not filter_field.is_displayed())
            restore(job_ids[1])
            self.assertEqual(toggle.get_attribute("aria-expanded"), "true")
            self.assertEqual(filter_field.get_property("value"), "")

            driver.refresh()
            wait_for_queue()
            for job_id in job_ids:
                wait.until(EC.visibility_of_element_located(card(job_id)))

        self.for_each_browser("restore_training_progress", scenario)


class TrainingRunStatsTestCase(_TrainingWorkerFixture, WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED

    def finish_worker_job(self, job_id):
        requests.post(
            f"{self.base_url}/api/workers/job/{job_id}/status",
            headers={"X-Worker-Token": job_id + "-token"},
            json={"status": "failed"},
            timeout=5,
        ).raise_for_status()

    def finish_progress_report(self, job_id):
        requests.post(
            f"{self.base_url}/callback",
            json={"type": "training.status", "job_id": job_id, "data": {"status": "completed"}},
            timeout=5,
        ).raise_for_status()

    def assert_worker_row_uses_theme(self, driver, row):
        colors = driver.execute_script(
            """
            const row = arguments[0];
            const initialTheme = document.body.dataset.theme;
            const sample = document.createElement('span');
            sample.style.backgroundColor = 'var(--field-bg)';
            sample.style.color = 'var(--text-secondary)';
            sample.style.borderColor = 'var(--field-border)';
            row.append(sample);
            const properties = ['backgroundColor', 'color', 'borderTopColor'];
            const palette = element => properties.map(name => getComputedStyle(element)[name]);
            try {
                return ['dark', 'light'].map(theme => {
                    window.applyTheme(theme);
                    return [theme, palette(row), palette(sample)];
                });
            } finally {
                sample.remove();
                window.applyTheme(initialTheme);
            }
            """,
            row,
        )
        for theme, row_colors, theme_colors in colors:
            self.assertEqual(row_colors, theme_colors, f"Worker row colors in the {theme} theme")

    def choose_worker_disk(self, wait):
        dialog = wait.until(EC.visibility_of_element_located((By.ID, "worker-output-dialog")))
        self.assertIn("Dataset transfer · 0 B", dialog.text)
        summary = dialog.find_element(By.CSS_SELECTOR, "details summary")
        self.assertIn("per worker", summary.text)
        summary.click()
        self.assertTrue(dialog.find_element(By.CSS_SELECTOR, ".disk-preview__ring").is_displayed())
        details = dialog.find_element(By.CSS_SELECTOR, ".disk-preview__details summary")
        details.click()
        self.assertIn("rolling checkpoints", dialog.text)
        details.click()
        summary.click()
        choice = Select(wait.until(EC.element_to_be_clickable((By.ID, "worker-output-choice"))))
        self.assertEqual(choice.first_selected_option.get_attribute("value"), "@return")
        choice.select_by_value("@environment")
        Select(dialog.find_element(By.ID, "worker-resume-source")).select_by_value("")
        wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "#worker-output-dialog button[type=submit]"))).click()
        wait.until(EC.invisibility_of_element(dialog))

    def test_run_chooses_a_busy_worker_and_waits_for_its_idle_heartbeat(self):
        from contextlib import ExitStack

        self.with_sample_environment()

        def scenario(driver, browser):
            with ExitStack() as connections:
                jobs = [f"launch-{browser}-{name}" for name in ("L40S", "H200-a", "H200-b")]
                streams = []
                for job in jobs:
                    name = job.removeprefix(f"launch-{browser}-")
                    gpu = name.split("-")[0]
                    self.register_job(
                        job,
                        name,
                        gpu,
                        gpu_info={
                            "accelerator": "cuda",
                            "distributed_address": name,
                            "count": 4 if name == "H200-a" else 8,
                            **({"devices": [{"index": i, "name": gpu} for i in range(8)]} if name == "H200-b" else {}),
                        },
                    )
                    if name == "H200-b":
                        requests.patch(
                            f"{self.base_url}/api/admin/workers/worker-{job}", json={"gpu_ids": [7, 3, 5, 1, 6]}, timeout=5
                        ).raise_for_status()
                    response = connections.enter_context(
                        requests.get(
                            f"{self.base_url}/api/workers/stream",
                            params={"worker_id": f"worker-{job}"},
                            headers={"X-Worker-Token": job + "-token"},
                            stream=True,
                            timeout=15,
                        )
                    )
                    response.raise_for_status()
                    streams.append(response)

                driver.get(f"{self.base_url}/web/trainer#basic")
                self.dismiss_onboarding(driver)
                wait = WebDriverWait(driver, 15)
                wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "input[name='tracker_project_name']")))
                BasicConfigTab(driver, base_url=self.base_url).set_model_name("edited-project")
                run = wait.until(
                    lambda d: next(
                        (el for el in d.find_elements(By.ID, "runBtn") if el.is_displayed() and el.is_enabled()), False
                    )
                )
                wait.until(
                    lambda d: (self.dismiss_onboarding(d) or True)
                    and d.execute_script(
                        "const r = arguments[0].getBoundingClientRect(); return arguments[0].contains(document.elementFromPoint(r.x + r.width/2, r.y + r.height/2));",
                        run,
                    )
                )
                run.click()
                picker = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "dialog[open]")))
                local = picker.find_element(By.CLASS_NAME, "training-launch-local")
                self.assertIn("Run here", local.accessible_name)
                self.assertIn("This machine", local.accessible_name)
                self.assertNotEqual(driver.switch_to.active_element, local)
                mixed = picker.find_element(By.CLASS_NAME, "worker-mixed-models")
                self.assertLessEqual(local.rect["y"] + local.rect["height"], mixed.rect["y"])
                self.assertEqual(picker.text.count("Busy"), 3)
                self.assert_worker_row_uses_theme(driver, picker.find_element(By.CSS_SELECTOR, "label.list-group-item"))
                picker.find_element(By.XPATH, ".//button[normalize-space()='Cancel']").click()
                self.assertFalse(picker.is_displayed())
                run.click()
                wait.until(EC.visibility_of(picker))
                boxes = picker.find_elements(By.CSS_SELECTOR, "input[type=checkbox]")
                boxes = {box.get_attribute("value"): box for box in boxes}
                first, second = [boxes["worker-" + job] for job in jobs[1:]]
                other_model = boxes["worker-" + jobs[0]]
                other_model.click()
                self.assertEqual(picker.text.count("GPU differs from rank 0"), 1)
                self.assertNotIn("GPU differs", picker.find_element(By.CLASS_NAME, "worker-group-list").text)
                other_model.click()
                self.assertNotIn("GPU differs", picker.text)
                first.click()
                second.click()
                first.click()
                first.click()
                self.assertFalse(other_model.is_enabled())
                wait.until(lambda _: "Rank 0" in second.find_element(By.XPATH, "..").text)
                wait.until(lambda _: "Rank 1" in first.find_element(By.XPATH, "..").text)
                self.assertIn("8 GPUs total", picker.text)
                picker.find_element(By.XPATH, ".//button[normalize-space()='Review worker launch']").click()
                self.choose_worker_disk(wait)
                wait.until(EC.text_to_be_present_in_element((By.ID, "training-status"), "queued for"))
                status = wait.until(lambda d: d.find_element(By.ID, "training-status").get_attribute("textContent").strip())
                self.assertIn("queued for H200-b, H200-a", status)
                new_id = status.split("Job ID: ")[-1].strip()
                for idx, job in enumerate(jobs):
                    auth = {"X-Worker-Token": job + "-token"}
                    requests.post(
                        f"{self.base_url}/api/workers/job/{job}/status",
                        headers=auth,
                        json={"status": "completed"},
                        timeout=5,
                    ).raise_for_status()
                    requests.post(
                        f"{self.base_url}/api/workers/heartbeat",
                        headers=auth,
                        json={"worker_id": "worker-" + job, "status": "idle"},
                        timeout=5,
                    ).raise_for_status()
                    if idx < 2:
                        queued = requests.get(f"{self.base_url}/api/cloud/jobs/{new_id}", timeout=5)
                        queued.raise_for_status()
                        self.assertEqual(queued.json()["job"]["status"], "pending")
                line = next(line for line in streams[1].iter_lines(chunk_size=1) if line.startswith(b"data: "))
                event = json.loads(line[6:])
                self.assertEqual(
                    event["distributed"],
                    {
                        "nnodes": 2,
                        "nproc_per_node": 4,
                        "master_addr": "H200-b",
                        "master_port": 29500,
                        "node_rank": 1,
                    },
                )
                leader = json.loads(
                    next(line[6:] for line in streams[2].iter_lines(chunk_size=1) if line.startswith(b"data: "))
                )
                self.assertEqual(leader["distributed"], {**event["distributed"], "node_rank": 0})
                self.assertEqual(leader["gpu_ids"], [7, 3, 5, 1])
                self.assertNotIn("gpu_ids", event)
                self.assertEqual(leader["job_id"], new_id)
                requests.post(
                    f"{self.base_url}/api/workers/job/{new_id}/status",
                    headers={"X-Worker-Token": jobs[2] + "-token"},
                    json={"progress": {"current": 1, "total": 10}},
                    timeout=5,
                ).raise_for_status()
                card = wait.until(
                    EC.visibility_of_element_located((By.CSS_SELECTOR, f'.training-run[aria-label="{new_id}"]'))
                )
                self.assertEqual(card.find_element(By.CSS_SELECTOR, ".training-run-worker dd").text, "2")
                self.assertEqual(card.find_element(By.CSS_SELECTOR, ".training-run-env dd").text, "test-config")
                for idx in (2, 1):
                    requests.post(
                        f"{self.base_url}/api/workers/job/{new_id}/status",
                        headers={"X-Worker-Token": jobs[idx] + "-token"},
                        json={"status": "completed"},
                        timeout=5,
                    ).raise_for_status()
                    reported = requests.get(f"{self.base_url}/api/cloud/jobs/{new_id}", timeout=5).json()["job"]
                    self.assertEqual(reported["status"], "running" if idx == 2 else "completed")
                self.assertEqual(event["job_id"], new_id)
                self.assertEqual(event["config"]["model_family"], "flux")
                self.assertEqual(event["config"]["tracker_project_name"], "edited-project")
                self.assertEqual(event["dataloader"], [])
                wait.until(lambda _: run.is_enabled())

                # Observe local submissions without launching a GPU process in the browser suite.
                driver.execute_script(
                    """
                    document.body.addEventListener('htmx:beforeRequest', event => {
                        if (event.detail.elt.id !== 'runBtn') return;
                        event.preventDefault();
                        window.localLaunchTarget = event.detail.requestConfig.headers['X-Training-Destination'];
                    });
                """
                )
                run.click()
                wait.until(EC.visibility_of(picker))
                driver.switch_to.active_element.send_keys(Keys.TAB)
                self.assertEqual(driver.switch_to.active_element, local)
                local.send_keys(Keys.ENTER)
                wait.until(lambda d: d.execute_script("return window.localLaunchTarget === 'local'"))
            wait.until(lambda _: requests.get(f"{self.base_url}/api/training/launch-workers", timeout=5).json() == [])
            run.click()
            wait.until(lambda d: d.execute_script("return window.localLaunchTarget === 'local-only'"))
            self.assertFalse(picker.is_displayed())

        self.for_each_browser("run_on_selected_worker", scenario)

    def test_hardware_defaults_are_scoped_and_run_in_saved_order(self):
        from contextlib import ExitStack

        self.with_sample_environment()
        self.write_config("other-env", {"--model_family": "flux"})

        def scenario(driver, browser):
            wait = WebDriverWait(driver, 18)
            hosts = [f"hardware-{browser}-{i}" for i in range(2)]
            ids = ["worker-" + host for host in hosts]
            with ExitStack() as streams:
                for name, gpu_model in zip(hosts, ("H200", "H100")):
                    self.register_job(
                        name,
                        name,
                        gpu_model,
                        gpu_info={
                            "count": 8,
                            "accelerator": "cuda",
                            "distributed_address": name,
                        },
                    )
                    self.addCleanup(self.finish_worker_job, name)
                    stream = streams.enter_context(
                        requests.get(
                            f"{self.base_url}/api/workers/stream",
                            params={"worker_id": "worker-" + name},
                            headers={"X-Worker-Token": name + "-token"},
                            stream=True,
                            timeout=15,
                        )
                    )
                    stream.raise_for_status()
                driver.get(f"{self.base_url}/web/trainer#hardware")
                self.dismiss_onboarding(driver)
                section = "section[aria-label='Worker selection & multi-node setup']"
                hero = (By.CSS_SELECTOR, "#hardware-tab-content .hero-cta")
                dismiss = "#hardware-tab-content .hero-dismiss-btn"

                def click(selector):
                    el = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))
                    driver.execute_script("arguments[0].scrollIntoView({block:'center'})", el)
                    wait.until(
                        lambda d: (self.dismiss_onboarding(d) or True)
                        and d.execute_script(
                            "const r=arguments[0].getBoundingClientRect(); return arguments[0].contains(document.elementFromPoint(r.x+r.width/2,r.y+r.height/2));",
                            el,
                        )
                    )
                    el.click()

                wait.until(EC.visibility_of_element_located(hero))
                self.assertFalse(driver.find_element(By.CSS_SELECTOR, section).is_displayed())
                click(dismiss)
                wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, section)))
                panel = (By.CSS_SELECTOR, f"#hardware-tab-content .tab-fields #content-multi_node_setup {section}")
                self.assertTrue(driver.find_element(*panel).is_displayed())
                toggle = "#section-multi_node_setup button[data-bs-target='#content-multi_node_setup']"
                click(toggle)
                wait.until(EC.invisibility_of_element_located(panel))
                click(toggle)
                wait.until(EC.visibility_of_element_located(panel))

                row = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, f"{section} label.list-group-item")))
                self.assert_worker_row_uses_theme(driver, row)
                search = driver.find_element(By.CSS_SELECTOR, f"{section} input[aria-label='Filter workers']")
                rows = (By.CSS_SELECTOR, f"{section} .worker-group-list input")
                search.send_keys("h200 BUSY", Keys.ENTER)
                wait.until(lambda d: [box.get_attribute("value") for box in d.find_elements(*rows)] == ids[:1])
                self.assertFalse(driver.execute_script("return Alpine.store('trainer').formDirty"))
                search.send_keys(" missing")
                wait.until(EC.text_to_be_present_in_element(panel, "No matching workers"))
                click(f"{section} .worker-selection-summary button")
                wait.until(lambda d: d.find_element(By.CSS_SELECTOR, f"{section} input[value='{ids[1]}']"))
                self.assertEqual(driver.switch_to.active_element, search)
                local = driver.find_element(By.ID, "use-global-gpu-defaults")
                collapse = driver.execute_script("return arguments[0].closest('.collapse').id", local)
                header = f"#hardware-tab-content button[data-bs-target='#{collapse}']"
                if driver.find_element(By.CSS_SELECTOR, header).get_attribute("aria-expanded") == "false":
                    click(header)
                wait.until(EC.visibility_of(local))
                self.assertTrue(local.is_enabled())
                for worker in ids:
                    if worker == ids[1]:
                        self.assertFalse(
                            driver.find_element(By.CSS_SELECTOR, f"{section} input[value='{worker}']").is_enabled()
                        )
                        click(f"{section} .worker-mixed-models input")
                        wait.until_not(EC.text_to_be_present_in_element(panel, "Enable mixed GPU models to group"))
                    click(f"{section} input[value='{worker}']")
                    wait.until(lambda _: not local.is_enabled())
                    wait.until(
                        EC.visibility_of_element_located(
                            (By.CSS_SELECTOR, "[data-field-name='num_processes'] a[href='#workers']")
                        )
                    )

                search.send_keys(ids[1])
                wait.until(lambda d: [box.get_attribute("value") for box in d.find_elements(*rows)] == ids[1:])
                self.assertIn("2 selected", driver.find_element(*panel).text)
                self.assertIn(hosts[0], driver.find_element(By.CSS_SELECTOR, f"{section} ol").text)
                click(f"{section} ol li:last-child button:first-of-type")
                wait.until(lambda d: "Rank 0" in d.find_element(By.CSS_SELECTOR, f"{section} label.list-group-item").text)
                wait.until(lambda d: "16 GPUs total" in d.find_element(By.CSS_SELECTOR, section).text)
                click(
                    ".header-actions button[title='Save configuration'], .header-actions button[aria-label='Save configuration'], button.save-config-btn"
                )
                click("#confirmSaveConfigButton")

                def saved():
                    return requests.get(f"{self.base_url}/api/configs/test-config", timeout=5).json()["metadata"][
                        "default_worker_ids"
                    ]

                wait.until(lambda _: saved() == ids[::-1])
                driver.refresh()
                wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, section)))
                self.assertFalse(driver.find_element(*hero).is_displayed())
                click("#hardware-tab-content button[aria-label='Show introduction']")
                wait.until(EC.visibility_of_element_located(hero))
                self.assertFalse(driver.find_element(By.CSS_SELECTOR, section).is_displayed())
                click(dismiss)
                for environment, count in [("other-env", 0), ("test-config", 2)]:
                    wait.until(lambda d: d.execute_script("return !!window.Alpine?.store('trainer')?.activeEnvironment"))
                    driver.execute_async_script(
                        "Alpine.store('trainer').switchEnvironment(arguments[0]).then(arguments[1])", environment
                    )
                    wait.until(
                        lambda d: len(d.find_elements(By.CSS_SELECTOR, section + " .worker-group-list input:checked"))
                        == count
                    )
                    wait.until(lambda d: d.find_element(By.ID, "use-global-gpu-defaults").is_enabled() == (count == 0))

                def show_run_picker():
                    click("#runBtn")
                    return wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "dialog[open]")))

                def checked_workers(dialog):
                    return [
                        box.get_attribute("value")
                        for box in dialog.find_elements(By.CSS_SELECTOR, ".worker-group-list input:checked")
                    ]

                stop_and_shutdown = [driver.find_element(By.ID, button) for button in ("cancelBtn", "shutdownBtn")]
                size = driver.get_window_size()
                self.addCleanup(driver.set_window_size, size["width"], size["height"])
                for width in (1120, 1024, 760, 390):
                    driver.set_window_size(width, 900)
                    wait.until(
                        lambda d: d.execute_script(
                            """
                            return arguments[0].every(button => {
                                const rect = button.getBoundingClientRect();
                                return rect.width > 0 && rect.left >= 0 &&
                                    rect.right <= document.documentElement.clientWidth;
                            });
                            """,
                            stop_and_shutdown,
                        ),
                        f"Stop and Shutdown fit at {width}px",
                    )

                dialog = show_run_picker()
                self.assertEqual(checked_workers(dialog), ids[::-1])
                workers = dialog.find_element(By.CLASS_NAME, "worker-group-list")
                local = dialog.find_element(By.CLASS_NAME, "training-launch-local")
                driver.execute_script("arguments[0].style.maxHeight = '26rem'", dialog)
                self.assertGreater(workers.get_property("scrollHeight"), workers.get_property("clientHeight"))
                driver.execute_script("arguments[0].scrollTop = arguments[0].scrollHeight", workers)
                self.assertGreater(workers.get_property("scrollTop"), 0)
                self.assertGreaterEqual(local.rect["y"], dialog.rect["y"])
                self.assertEqual(dialog.get_property("scrollHeight"), dialog.get_property("clientHeight"))
                driver.execute_script("arguments[0].style.removeProperty('max-height')", dialog)
                mixed = dialog.find_element(By.CSS_SELECTOR, ".worker-mixed-models input")
                self.assertTrue(mixed.is_selected())
                mixed.click()
                self.assertEqual(checked_workers(dialog), [ids[1]])
                peer = dialog.find_element(By.CSS_SELECTOR, f"input[value='{ids[0]}']")
                self.assertFalse(peer.is_enabled())
                mixed.click()
                peer.click()
                self.assertFalse(driver.find_element(By.ID, "training-status").text.strip())
                run_selected = (By.XPATH, ".//button[normalize-space()='Review worker launch']")
                dialog.find_element(*run_selected).click()
                self.choose_worker_disk(wait)
                wait.until(EC.text_to_be_present_in_element((By.ID, "training-status"), "queued for"))
                status = wait.until(lambda d: d.find_element(By.ID, "training-status").get_attribute("textContent").strip())
                self.assertIn("queued for " + ", ".join(hosts[::-1]), status)

                dialog = show_run_picker()
                dialog.find_element(By.CSS_SELECTOR, f"input[value='{ids[1]}']").click()
                dialog.find_element(By.XPATH, ".//button[normalize-space()='Cancel']").click()
                dialog = show_run_picker()
                self.assertEqual(checked_workers(dialog), ids[::-1])
                dialog.find_element(By.CSS_SELECTOR, f"input[value='{ids[1]}']").click()
                dialog.find_element(*run_selected).click()
                self.choose_worker_disk(wait)
                wait.until(lambda d: "queued for " + hosts[0] in d.find_element(By.ID, "training-status").text)
                self.assertEqual(saved(), ids[::-1])
            wait.until(lambda _: requests.get(f"{self.base_url}/api/training/launch-workers", timeout=5).json() == [])
            dialog = show_run_picker()
            self.assertEqual(checked_workers(dialog), ids[::-1])
            self.assertFalse(dialog.find_element(*run_selected).is_enabled())
            self.assertTrue(dialog.find_element(By.XPATH, ".//button[starts-with(normalize-space(), 'Local')]").is_enabled())
            dialog.find_element(By.XPATH, ".//button[normalize-space()='Cancel']").click()

        self.for_each_browser("hardware_worker_defaults", scenario)

    def test_hardware_dataset_preflight_checks_selected_ranks_and_saved_bundle(self):
        from contextlib import ExitStack

        from simpletuner.worker_dataset_preflight import Check

        self.with_sample_environment()
        bundle = [{"id": "photos", "type": "local", "instance_data_dir": "/worker/datasets/photos"}]
        (self.config_dir / "test-config" / "multidatabackend.json").write_text(json.dumps(bundle), encoding="utf-8")

        def scenario(driver, browser):
            wait = WebDriverWait(driver, 20)
            hosts = [f"dataset-preflight-{browser}-{rank}" for rank in range(2)]

            def click(element):
                driver.execute_script("arguments[0].scrollIntoView({block:'center'})", element)
                wait.until(
                    lambda d: (self.dismiss_onboarding(d) or True)
                    and element.is_enabled()
                    and d.execute_script(
                        "const r=arguments[0].getBoundingClientRect(); "
                        "return arguments[0].contains(document.elementFromPoint(r.x+r.width/2,r.y+r.height/2));",
                        element,
                    )
                )
                element.click()

            with ExitStack() as context:
                streams = []
                for rank, host in enumerate(hosts):
                    self.register_job(
                        host, host, "H100", gpu_info={"count": 1, "accelerator": "cuda", "distributed_address": host}
                    )
                    self.addCleanup(self.finish_worker_job, host)
                    response = context.enter_context(
                        requests.get(
                            f"{self.base_url}/api/workers/stream",
                            params={"worker_id": f"worker-{host}", "dataset_preflight": rank == 1},
                            headers={"X-Worker-Token": host + "-token"},
                            stream=True,
                            timeout=20,
                        )
                    )
                    response.raise_for_status()
                    streams.append(response)

                driver.get(f"{self.base_url}/web/trainer#hardware")
                self.dismiss_onboarding(driver)
                dismiss = (By.CSS_SELECTOR, "#hardware-tab-content .hero-dismiss-btn")
                panel_visible = EC.visibility_of_element_located(
                    (By.CSS_SELECTOR, "[aria-label='Worker selection & multi-node setup']")
                )
                wait.until(EC.any_of(panel_visible, EC.element_to_be_clickable(dismiss)))
                if not panel_visible(driver):
                    click(driver.find_element(*dismiss))
                panel = wait.until(panel_visible)
                button = panel.find_element(By.XPATH, ".//button[normalize-space()='Test datasets']")
                self.assertFalse(button.is_enabled())

                for host in hosts:
                    box = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, f"input[value='worker-{host}']")))
                    click(box)
                # Record the outgoing call while allowing the real HTTP request to run.
                driver.execute_script(
                    """
                    window.datasetPreflightRequests = [];
                    const original = ApiClient.fetch;
                    ApiClient.fetch = function (path, options) {
                        if (path === '/api/datasets/worker-preflight') {
                            window.datasetPreflightRequests.push(JSON.parse(options.body));
                        }
                        return original.apply(this, arguments);
                    };
                    """
                )
                click(button)
                request = wait.until(lambda d: d.execute_script("return window.datasetPreflightRequests[0] || null"))
                self.assertEqual(request, {"environment": "test-config", "worker_ids": [f"worker-{host}" for host in hosts]})
                lines = streams[1].iter_lines(chunk_size=1)
                event = json.loads(next(line[6:] for line in lines if line.startswith(b"data: ")))
                self.assertEqual(event["type"], "dataset_preflight")
                self.assertEqual(event["dataloader"], bundle)
                reply = requests.post(
                    f"{self.base_url}/api/workers/dataset-preflight-result",
                    headers={"X-Worker-Token": hosts[1] + "-token"},
                    json={
                        "request_id": event["request_id"],
                        "result": {
                            "source": "managed",
                            "datasets": [
                                {
                                    "id": "photos",
                                    "backend": "local",
                                    "input": Check.ACCESSIBLE.value,
                                    "caches": [{"key": "cache_dir_vae", "check": Check.CACHE_ACCESSIBLE.value}],
                                },
                            ],
                        },
                    },
                    timeout=5,
                )
                self.assertEqual(reply.status_code, 200, reply.text)
                results = (By.CSS_SELECTOR, "[aria-label='Dataset preflight results']")
                wait.until(EC.text_to_be_present_in_element(results, "cache_dir_vae · ok"))
                text = driver.find_element(*results).text
                self.assertIn(f"Rank 0 · {hosts[0]} · unavailable", text)
                self.assertIn("Update the worker agent", text)
                self.assertIn(f"Rank 1 · {hosts[1]} · ok", text)
                self.assertIn("photos (local)", text)

                # A phone-sized panel must leave every action label visible on both ranks.
                driver.execute_script("arguments[0].style.maxWidth = '350px'", panel)
                buttons = panel.find_elements(By.CSS_SELECTOR, "ol[aria-label='Machine ranks'] button")
                self.assertEqual([b.text for b in buttons], ["Move up", "Move down", "Remove"] * 2)
                for action in buttons:
                    self.assertTrue(
                        driver.execute_script(
                            """
                        const [button, panel] = arguments;
                        const range = document.createRange();
                        range.selectNodeContents(button);
                        const text = range.getBoundingClientRect();
                        const box = button.getBoundingClientRect();
                        const parent = panel.getBoundingClientRect();
                        return parent.left <= box.left && box.right <= parent.right + 1 &&
                               box.left <= text.left && text.right <= box.right + 1;
                        """,
                            action,
                            panel,
                        ),
                        action.text,
                    )
                remove = panel.find_element(By.XPATH, ".//ol/li[1]//button[normalize-space()='Remove']")
                click(remove)
                self.assertTrue(button.is_enabled())
                wait.until_not(EC.text_to_be_present_in_element(results, "Rank 1"))

        self.for_each_browser("hardware_dataset_preflight", scenario)

    def test_hardware_group_check_displays_both_worker_results(self):
        from contextlib import ExitStack

        self.with_sample_environment()

        def scenario(driver, browser):
            wait = WebDriverWait(driver, 20)
            hosts = [f"check-{browser}-{rank}" for rank in range(2)]
            with ExitStack() as context:
                streams = []
                for host, gpu_model in zip(hosts, ("H200", "H100")):
                    worker_id = "worker-" + host
                    headers = {"X-Worker-Token": host + "-token"}
                    self.register_job(
                        host,
                        host,
                        gpu_model,
                        gpu_info={
                            "count": 1,
                            "accelerator": "cuda",
                            "distributed_address": host,
                            "nccl_group_check": True,
                        },
                    )
                    streams.append(
                        context.enter_context(
                            requests.get(
                                f"{self.base_url}/api/workers/stream",
                                params={"worker_id": worker_id},
                                headers=headers,
                                stream=True,
                                timeout=20,
                            )
                        )
                    )
                    streams[-1].raise_for_status()
                body = {"worker_ids": ["worker-" + host for host in hosts], "port": 29500}
                override = "2001:db8::1"
                requests.patch(
                    f"{self.base_url}/api/admin/workers/{body['worker_ids'][0]}",
                    json={"distributed_address_override": override},
                    timeout=5,
                ).raise_for_status()
                response = requests.post(f"{self.base_url}/api/training/worker-group-checks", json=body, timeout=5)
                self.assertEqual(response.status_code, 422)
                body["allow_mixed_gpu_models"] = True
                response = requests.post(f"{self.base_url}/api/training/worker-group-checks", json=body, timeout=5)
                self.assertEqual(response.status_code, 409)
                for host in hosts:
                    headers = {"X-Worker-Token": host + "-token"}
                    requests.post(
                        f"{self.base_url}/api/workers/job/{host}/status",
                        headers=headers,
                        json={"status": "completed"},
                        timeout=5,
                    ).raise_for_status()
                    requests.post(
                        f"{self.base_url}/api/workers/heartbeat",
                        headers=headers,
                        json={"worker_id": "worker-" + host, "status": "idle"},
                        timeout=5,
                    ).raise_for_status()
                driver.get(f"{self.base_url}/web/trainer#hardware")
                dismiss = (By.CSS_SELECTOR, "#hardware-tab-content .hero-dismiss-btn")
                panel_visible = EC.visibility_of_element_located(
                    (By.CSS_SELECTOR, "[aria-label='Worker selection & multi-node setup']")
                )
                wait.until(EC.any_of(panel_visible, EC.element_to_be_clickable(dismiss)))
                self.dismiss_onboarding(driver)
                if not panel_visible(driver):
                    driver.find_element(*dismiss).click()
                panel = wait.until(panel_visible)
                mixed = panel.find_element(By.CSS_SELECTOR, ".worker-mixed-models input")
                driver.execute_script("arguments[0].scrollIntoView({block:'center'})", mixed)
                mixed.click()
                for host in hosts:
                    box = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, f"input[value='worker-{host}']")))
                    wait.until(
                        lambda d: (self.dismiss_onboarding(d) or True)
                        and d.execute_script(
                            "arguments[0].scrollIntoView({block:'center'}); const r=arguments[0].getBoundingClientRect(); return arguments[0].contains(document.elementFromPoint(r.x+r.width/2,r.y+r.height/2));",
                            box,
                        )
                    )
                    box.click()
                check_button = panel.find_element(By.XPATH, ".//button[normalize-space()='Test group']")
                wait.until(
                    EC.text_to_be_present_in_element(
                        (By.XPATH, "//dt[normalize-space()='Rank 0 rendezvous']/following-sibling::dd[1]"),
                        f"[{override}]:29500",
                    )
                )
                wait.until(
                    lambda d: d.execute_script(
                        "const el=arguments[0]; el.scrollIntoView({block:'center', behavior:'instant'}); "
                        "const r=el.getBoundingClientRect(); return el.contains(document.elementFromPoint(r.x+r.width/2,r.y+r.height/2));",
                        check_button,
                    )
                )
                check_button.click()
                for rank, (host, stream) in enumerate(zip(hosts, streams)):
                    event = json.loads(
                        next(line[6:] for line in stream.iter_lines(chunk_size=1) if line.startswith(b"data: "))
                    )
                    self.assertTrue(event["group_check"])
                    self.assertEqual(event["distributed"]["node_rank"], rank)
                    self.assertEqual(event["distributed"]["master_addr"], override)
                    requests.post(
                        f"{self.base_url}/api/workers/job/{event['job_id']}/status",
                        headers={"X-Worker-Token": host + "-token"},
                        json={"status": "completed"},
                        timeout=5,
                    ).raise_for_status()
                wait.until(lambda _: "NCCL check · completed" in panel.text)
                for rank, host in enumerate(hosts):
                    self.assertIn(f"Rank {rank} · {host} · completed", panel.text)

        self.for_each_browser("hardware_nccl_check", scenario)

    def test_progress_list_filters_dismisses_and_scrolls_at_saved_limit(self):
        self.with_sample_environment()

        def scenario(driver, browser):
            wait = WebDriverWait(driver, 15)
            jobs = [
                {
                    "job_id": f"progress-{browser}-{i}",
                    "worker": f"node-{i}",
                    "config_name": f"experiment-{i}",
                    "gpu": "H200" if i < 2 else "L40S",
                    "status": "running",
                    "progress": {"step": 1, "total_steps": 10, "percent": 10},
                }
                for i in range(6)
            ]

            def settings_field():
                field = wait.until(EC.visibility_of_element_located((By.ID, "ui-progress-visible-jobs")))
                self.dismiss_onboarding(driver)
                # Keep the test server's initial SSE snapshots from replacing this six-job fixture.
                driver.execute_script(
                    """
                    for (const name of ['training-runs', 'worker-training-runs']) {
                        window.addEventListener(name, event => event.stopImmediatePropagation(), true);
                    }
                    Alpine.store('trainer').updateTrainingRuns('worker', []);
                """
                )
                return field

            def feed():
                driver.execute_script("Alpine.store('trainer').updateTrainingRuns('callback', arguments[0])", jobs)

            def assert_view(count, limit):
                # offsetTop is relative to the scrolling list, even after a job scrolls into view.
                wait.until(
                    lambda d: d.execute_script(
                        """
                    const list = document.querySelector('.training-run-list');
                    const rows = list.querySelectorAll('article');
                    if (rows.length !== arguments[0]) return false;
                    const next = rows[arguments[1]];
                    return next ? Math.abs(list.clientHeight - next.offsetTop) <= 1 && list.scrollHeight > list.clientHeight
                                : list.scrollHeight === list.clientHeight;
                """,
                        count,
                        limit,
                    )
                )

            driver.get(f"{self.base_url}/web/#ui_settings")
            number = settings_field()
            self.assertEqual(number.get_attribute("value"), "4")
            feed()
            assert_view(6, 4)
            number.clear()
            number.send_keys("2")
            save = driver.find_element(By.CSS_SELECTOR, "#ui-settings-tab-content .card-footer .btn-primary")
            save.send_keys(Keys.ENTER)
            assert_view(6, 2)

            search = driver.find_element(By.CSS_SELECTOR, ".training-progress-header input")
            for query, count in [("missing", 0), ("NODE-2", 1), ("experiment-3", 1), ("h200", 2)]:
                search.clear()
                search.send_keys(query)
                assert_view(count, 2)
                if not count:
                    wait.until(
                        EC.visibility_of_element_located((By.CSS_SELECTOR, ".training-progress-section [role=status]"))
                    )

            toggle = driver.find_element(By.CLASS_NAME, "training-progress-toggle")
            run_list = driver.find_element(By.ID, "training-progress-runs")
            self.assertEqual(toggle.get_attribute("aria-expanded"), "true")
            toggle.send_keys(Keys.ENTER)
            wait.until(lambda _: not run_list.is_displayed())
            self.assertFalse(search.is_displayed())
            self.assertTrue(toggle.is_displayed())
            self.assertEqual(toggle.get_attribute("aria-expanded"), "false")
            jobs[1]["progress"].update(step=7, percent=70)
            feed()
            toggle.send_keys(Keys.SPACE)
            assert_view(2, 2)
            self.assertEqual(search.get_property("value"), "h200")
            wait.until(lambda _: "70%" in run_list.text)

            dismiss = driver.find_element(By.CSS_SELECTOR, ".training-run-dismiss")
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'})", dismiss)
            wait.until(
                lambda d: d.execute_script(
                    """
                const button = arguments[0], rect = button.getBoundingClientRect();
                return button.contains(document.elementFromPoint(rect.x + rect.width / 2, rect.y + rect.height / 2));
            """,
                    dismiss,
                )
            )
            dismiss.click()
            jobs[0]["progress"]["step"] += 1
            feed()
            assert_view(1, 2)
            remaining = driver.find_element(By.CSS_SELECTOR, ".training-run")
            self.assertEqual(remaining.get_attribute("aria-label"), jobs[1]["job_id"])
            toggle.send_keys(Keys.ENTER)
            wait.until(lambda _: not run_list.is_displayed())
            driver.refresh()
            number = settings_field()
            self.assertEqual(number.get_attribute("value"), "2")
            feed()
            toggle = wait.until(EC.visibility_of_element_located((By.CLASS_NAME, "training-progress-toggle")))
            self.assertEqual(toggle.get_attribute("aria-expanded"), "false")
            self.assertFalse(driver.find_element(By.ID, "training-progress-runs").is_displayed())
            toggle.click()
            assert_view(5, 2)
            self.assertFalse(driver.find_elements(By.CSS_SELECTOR, f'.training-run[aria-label="{jobs[0]["job_id"]}"]'))
            size = driver.get_window_size()
            self.addCleanup(driver.set_window_size, size["width"], size["height"])
            driver.set_window_size(650, 900)
            assert_view(5, 2)
            last = driver.find_elements(By.CSS_SELECTOR, ".training-run-dismiss")[-1]
            driver.execute_script("arguments[0].focus()", last)
            self.assertGreater(driver.execute_script("return document.querySelector('.training-run-list').scrollTop"), 0)

            jobs[:] = jobs[:1]
            feed()
            assert_view(0, 2)
            card = (By.CSS_SELECTOR, ".training-progress-section")
            wait.until(EC.invisibility_of_element_located(card))
            jobs[0]["job_id"] += "-next"
            feed()
            assert_view(1, 2)
            wait.until(EC.visibility_of_element_located(card))

        self.for_each_browser("training_progress_list", scenario)

    def test_only_active_jobs_are_shown_across_both_feeds(self):
        def scenario(driver, _):
            driver.get(f"{self.base_url}/web")
            wait = WebDriverWait(driver, 15)
            section = (By.CSS_SELECTOR, ".training-progress-section")
            wait.until(EC.presence_of_element_located(section))
            driver.execute_script(
                """
                for (const name of ['training-runs', 'worker-training-runs']) {
                    window.addEventListener(name, event => event.stopImmediatePropagation(), true);
                }
                Alpine.store('trainer').updateTrainingRuns('worker', []);
                """
            )

            def run(job, status, timestamp, *, local=True, worker="Local"):
                return {
                    "job_id": job,
                    "worker": worker,
                    "is_local": local,
                    "status": status,
                    "terminal": status in {"completed", "failed", "cancelled"},
                    "updated_at": timestamp,
                    "progress": {
                        "step": 0 if status == "starting" else 1,
                        "total_steps": 0 if status == "starting" else 10,
                        "percent": 0 if status == "starting" else 10,
                    },
                }

            def feed(source, runs):
                driver.execute_script("Alpine.store('trainer').updateTrainingRuns(arguments[0], arguments[1])", source, runs)

            def rows(expected):
                wait.until(
                    lambda d: {
                        r.get_attribute("aria-label")
                        for r in d.find_elements(By.CSS_SELECTOR, ".training-progress-section article.training-run")
                    }
                    == set(expected)
                )

            completed = run("completed", "completed", 1)
            failed = run("failed", "failed", 2, local=False)
            feed("callback", [completed, failed])
            rows([])
            wait.until(EC.invisibility_of_element_located(section))
            startup = run("startup", "starting", 3)
            feed("worker", [startup])
            rows(["startup"])
            starting = driver.find_element(By.CSS_SELECTOR, '.training-progress-section article[aria-label="startup"]')
            wait.until(lambda _: "Starting…" in starting.text)
            self.assertIsNone(starting.find_element(By.TAG_NAME, "progress").get_dom_attribute("value"))
            self.assertNotIn("Step", starting.text)
            self.assertNotIn("%", starting.text)
            live = run("concurrent", "running", 4)
            feed("callback", [completed, failed, live])
            rows(["startup", "concurrent"])
            # A delayed callback with more metrics cannot revive an orphaned job.
            stale = run("startup", "running", 6)
            stale["progress"]["step"] = 4
            feed("worker", [run("startup", "orphaned", 5)])
            feed("callback", [completed, failed, live, stale])
            rows(["concurrent"])
            feed("callback", [completed, failed, run("concurrent", "cancelled", 7), stale])
            rows([])
            wait.until(EC.invisibility_of_element_located(section))

        self.for_each_browser("active_training_runs", scenario)

    def test_job_queue_failure_removes_a_run_without_a_final_callback(self):
        import asyncio
        from unittest.mock import patch

        from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository

        job_id = "orphaned-training"
        self.register_job(job_id, "Remote worker", "L40S")
        requests.post(
            f"{self.base_url}/api/workers/job/{job_id}/status",
            headers={"X-Worker-Token": f"{job_id}-token"},
            json={"progress": {"current": 42, "total": 100}},
            timeout=5,
        ).raise_for_status()

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web")
            wait = WebDriverWait(driver, 15)
            row = (By.CSS_SELECTOR, f'.training-run[aria-label="{job_id}"]')
            section = (By.CSS_SELECTOR, ".training-progress-section")
            wait.until(EC.visibility_of_element_located(row))

            with patch.dict(JobRepository._instances, clear=True):
                repo = JobRepository(self.home_path / ".simpletuner" / "cloud" / "jobs.db")
                asyncio.run(repo.mark_failed(job_id, "Job orphaned (no PID tracked)"))
            wait.until(EC.invisibility_of_element_located(row))
            wait.until(EC.invisibility_of_element_located(section))

            driver.refresh()
            status = driver.execute_async_script(
                """
                const [jobId, done] = arguments;
                const events = new EventSource('/api/events');
                events.onmessage = ({data}) => {
                    const event = JSON.parse(data);
                    if (event.type === 'training.runs') {
                        events.close();
                        done(event.runs.find(run => run.job_id === jobId)?.status);
                    }
                };
                """,
                job_id,
            )
            self.assertEqual(status, "failed")
            self.assertFalse(driver.find_elements(*row))

        self.for_each_browser("orphaned_training_run", scenario)

    def test_local_stop_tracks_the_local_job_through_remote_updates(self):
        def scenario(driver, browser):
            remote = f"remote-{browser}"

            def report_remote(step):
                requests.post(
                    f"{self.base_url}/callback",
                    json={
                        "type": "training.status",
                        "job_id": remote,
                        "data": {"status": "running", "worker": "L40S"},
                        "progress": {"current": step, "total": 10},
                    },
                    timeout=5,
                ).raise_for_status()

            self.addCleanup(self.finish_progress_report, remote)
            report_remote(1)
            driver.get(f"{self.base_url}/web")
            wait = WebDriverWait(driver, 20)

            def wait_for_remote(step):
                wait.until(
                    lambda d: f"Step {step} / 10"
                    in d.find_element(By.CSS_SELECTOR, f'.training-run[aria-label="{remote}"]').text
                )

            def controls(local_active):
                return driver.execute_script(
                    """
                    const stop = [...document.querySelectorAll('#cancelBtn')];
                    const run = [...document.querySelectorAll('[hx-post="/api/training/start"]')];
                    return stop.length && run.length && stop.every(b => b.disabled !== arguments[0]) &&
                        run.every(b => !b.disabled);
                """,
                    local_active,
                )

            wait_for_remote(1)
            wait.until(lambda _: controls(False))
            # Supply a local process snapshot without starting a training subprocess.
            driver.execute_script(
                """
                const fetch = ApiClient.fetch.bind(ApiClient);
                window.localAlive = true;
                ApiClient.fetch = (path, ...args) => {
                    if (path === '/api/training/cancel') {
                        window.stopTarget = args[0].body.get('job_id');
                        return Promise.resolve(new Response('<div data-local-training-cancelled>Stopped</div>'));
                    }
                    if (path !== '/api/training/control-targets') return fetch(path, ...args);
                    const targets = [{job_id: arguments[0], worker_id: 'worker-1'}];
                    if (window.localAlive) targets.push({job_id: 'local-stop-test', worker_id: null, name: 'Local', can_stop: true});
                    return Promise.resolve(Response.json(targets));
                };
                Alpine.store('trainer').refreshManualTargets();
            """,
                remote,
            )
            wait.until(lambda _: controls(True))
            report_remote(2)
            wait_for_remote(2)
            self.assertTrue(controls(True))

            driver.execute_script(
                """
                window.confirm = () => true;
                document.getElementById('cancelBtn').click();
            """
            )
            choice = (By.CSS_SELECTOR, "#training-stop-picker-header .list-group-item")
            wait.until(EC.element_to_be_clickable(choice)).click()
            self.assertEqual(driver.execute_script("return window.stopTarget"), "local-stop-test")
            wait.until(EC.invisibility_of_element_located((By.ID, "training-stop-picker-header")))
            wait.until(lambda _: controls(True))

            # Completion prompts a fresh target lookup, even between periodic polls.
            driver.execute_script(
                """
                window.localAlive = false;
                window.dispatchEvent(new CustomEvent('training-status', {
                    detail: {status: 'completed', job_id: 'local-stop-test'}
                }));
            """
            )
            wait.until(lambda _: controls(False))
            report_remote(3)
            wait_for_remote(3)
            self.assertTrue(controls(False))
            driver.refresh()
            wait_for_remote(3)
            wait.until(lambda _: controls(False))

        self.for_each_browser("local_stop_remote_progress", scenario)

    def test_remote_runs_can_stop_from_the_toolbar_and_queue(self):
        from contextlib import ExitStack

        environment = "stop-toolbar-env"
        env_dir = self.config_dir / environment
        env_dir.mkdir()
        (env_dir / "config.json").write_bytes((self.config_dir / "default" / "config.json").read_bytes())
        self.seed_defaults(active_config=environment)
        self.addCleanup(self.seed_defaults)

        def scenario(driver, _):
            first, second = "multinode-stop", "other-stop"
            worker_ids = [f"worker-{job_id}" for job_id in (first, second)]
            self.register_job(
                first,
                "Lead GPU",
                "H200",
                config_name=environment,
                group={"worker_ids": worker_ids, "worker_names": ["Lead GPU", "Other GPU"]},
            )
            self.register_job(second, "Other GPU", "L40S", config_name="other-env")
            with ExitStack() as connections:
                streams = []
                for job_id, worker_id in zip((first, second), worker_ids):
                    connection = connections.enter_context(
                        requests.get(
                            f"{self.base_url}/api/workers/stream",
                            params={"worker_id": worker_id},
                            headers={"X-Worker-Token": f"{job_id}-token"},
                            stream=True,
                            timeout=20,
                        )
                    )
                    connection.raise_for_status()
                    streams.append(connection.iter_lines(chunk_size=1))

                def assert_stop_message(stream, job_id):
                    message = next(line for line in stream if line.startswith(b"data: "))
                    self.assertEqual(json.loads(message[6:]), {"type": "job_cancel", "job_id": job_id})

                driver.get(f"{self.base_url}/web/trainer#job_queue")
                wait = WebDriverWait(driver, 20)
                wait.until(EC.visibility_of_element_located((By.CLASS_NAME, "job-queue-item")))
                self.dismiss_onboarding(driver)
                wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".onboarding-overlay")))
                driver.execute_script("window.confirm = () => true")
                start = (By.CSS_SELECTOR, '[hx-post="/api/training/start"]')
                wait.until(lambda d: not d.find_element(*start).is_enabled())
                wait.until(EC.element_to_be_clickable((By.ID, "cancelBtn"))).click()
                picker = wait.until(EC.visibility_of_element_located((By.ID, "training-stop-picker-header")))
                choices = picker.find_elements(By.CSS_SELECTOR, ".list-group-item")
                self.assertTrue(any(second in choice.text for choice in choices))
                next(choice for choice in choices if first in choice.text).click()
                for stream in streams:
                    assert_stop_message(stream, first)
                wait.until(EC.invisibility_of_element_located((By.ID, "training-stop-picker-header")))
                wait.until(EC.element_to_be_clickable(start))
                self.assertTrue(driver.find_element(By.ID, "cancelBtn").is_enabled())

                driver.find_element(*start).click()
                launch = wait.until(EC.visibility_of_element_located((By.ID, "training-launch-picker-header")))
                self.assertIn("Run training on", launch.text)
                self.assertEqual(
                    driver.execute_script(
                        """
                        const context = document.createElement('canvas').getContext('2d');
                        context.fillStyle = getComputedStyle(arguments[0]).backgroundColor;
                        context.fillRect(0, 0, 1, 1);
                        return context.getImageData(0, 0, 1, 1).data[3];
                        """,
                        launch,
                    ),
                    255,
                )
                launch.find_element(By.XPATH, './/button[normalize-space()="Cancel"]').click()

                row_button = (
                    By.XPATH,
                    '//div[contains(@class, "job-queue-item")][.//div[text()="other-env"]]//button[@aria-label="Stop training run"]',
                )
                button = wait.until(EC.element_to_be_clickable(row_button))
                driver.execute_script("arguments[0].scrollIntoView({block: 'center'})", button)
                button.click()
                assert_stop_message(streams[1], second)
                wait.until(
                    lambda d: d.execute_script(
                        "return !Alpine.store('trainer').stoppableRuns.some(run => run.job_id === arguments[0])",
                        second,
                    )
                )

        self.for_each_browser("stop_remote_training", scenario)

    def test_dock_actions_address_only_the_selected_connected_worker(self):
        from contextlib import ExitStack

        def scenario(driver, browser):
            with ExitStack() as connections:
                names = ("L40S", "H200", "Legacy")
                environments = ("distributed-env", "single-env", "legacy-env")
                jobs = [f"action-{browser}-{name}" for name in names]
                streams = []
                for index, (job, name, environment) in enumerate(zip(jobs, names, environments)):
                    group = None
                    if index == 0:
                        group = {"worker_ids": [f"worker-{job}", "peer-worker"], "worker_names": [name, "Peer worker"]}
                    self.register_job(job, name, "Test GPU", config_name=environment, group=group)
                    self.addCleanup(self.finish_worker_job, job)
                    requests.post(
                        f"{self.base_url}/api/workers/job/{job}/status",
                        headers={"X-Worker-Token": job + "-token"},
                        json={"progress": {"current": 1, "total": 10}},
                        timeout=5,
                    ).raise_for_status()
                    stream = connections.enter_context(
                        requests.get(
                            f"{self.base_url}/api/workers/stream",
                            params={
                                "worker_id": f"worker-{job}",
                                "manual_controls": str(not job.endswith("Legacy")).lower(),
                            },
                            headers={"X-Worker-Token": job + "-token"},
                            stream=True,
                            timeout=20,
                        )
                    )
                    stream.raise_for_status()
                    streams.append(stream.iter_lines(chunk_size=1))
                size = driver.get_window_size()
                self.addCleanup(driver.set_window_size, size["width"], size["height"])
                driver.set_window_size(720, 900)
                driver.get(f"{self.base_url}/web")
                self.dismiss_onboarding(driver)
                wait = WebDriverWait(driver, 15)
                for job, count, environment in zip(jobs, ("2", "1", "1"), environments):
                    heading = (By.CSS_SELECTOR, f'.training-run[aria-label="{job}"] .training-run-heading')
                    row = wait.until(EC.visibility_of_element_located(heading))
                    self.assertEqual(
                        [element.text for element in row.find_elements(By.TAG_NAME, "dd") if element.is_displayed()],
                        [count, environment, "10%"],
                    )
                for action, idx in (("checkpoint", 1), ("validation", 0)):
                    button = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, f'[aria-controls="{action}-targets"]')))
                    self.dismiss_onboarding(driver)
                    if action == "validation":
                        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".toast.show")))
                        driver.set_window_size(390, 800)
                        if browser == "chrome":
                            driver.execute_cdp_cmd(
                                "Emulation.setDeviceMetricsOverride",
                                {"width": 390, "height": 800, "deviceScaleFactor": 1, "mobile": False},
                            )
                    toolbar = driver.find_element(By.CLASS_NAME, "event-dock-toolbar")
                    self.assertLessEqual(toolbar.get_property("scrollWidth"), toolbar.get_property("clientWidth"))
                    self.assertEqual(button.text, "Checkpoint" if action == "checkpoint" else "Generate")
                    button.click()
                    menu = wait.until(EC.visibility_of_element_located((By.ID, action + "-targets")))
                    choices = menu.find_elements(By.TAG_NAME, "button")
                    self.assertEqual(len(choices), 3)
                    self.assertGreaterEqual(menu.rect["x"], 0)
                    self.assertLessEqual(menu.rect["x"] + menu.rect["width"], driver.execute_script("return innerWidth"))
                    by_environment = {item.find_element(By.TAG_NAME, "small").text: item for item in choices}
                    for environment, label in zip(environments, ("2 workers", "1 worker", "1 worker")):
                        choice = by_environment[environment]
                        self.assertEqual(choice.find_element(By.TAG_NAME, "strong").text, label)
                        self.assertNotIn("Test GPU", choice.text)
                        self.assertNotIn("Peer worker", choice.text)
                    self.assertFalse(by_environment["legacy-env"].is_enabled())
                    by_environment[environments[idx]].click()
                    message = next(line for line in streams[idx] if line.startswith(b"data: "))
                    self.assertEqual(
                        json.loads(message[6:]), {"type": "job_manual_action", "job_id": jobs[idx], "action": action}
                    )
                    wait.until(EC.invisibility_of_element(menu))

                if browser == "chrome":
                    driver.execute_cdp_cmd("Emulation.clearDeviceMetricsOverride", {})
                mismatch = requests.post(
                    f"{self.base_url}/api/training/validation/run",
                    params={"job_id": jobs[0], "worker_id": f"worker-{jobs[1]}"},
                    timeout=5,
                )
                self.assertEqual(mismatch.status_code, 409)

        self.for_each_browser("manual_training_target", scenario)

    def test_interleaved_workers_survive_reload_and_terminal_status(self):
        from datetime import datetime, timezone

        def report(job, status, progress, **data):
            response = requests.post(
                f"{self.base_url}/callback",
                json={"type": "training.status", "job_id": job, "data": {"status": status, **data}, "progress": progress},
                timeout=5,
            )
            response.raise_for_status()

        def scenario(driver, browser):
            first, second = f"l40s-{browser}", f"h200-{browser}"
            self.addCleanup(self.finish_progress_report, first)
            environment = "large-batch-with-a-long-environment-name-for-responsive-layout"
            self.register_job(second, "large-batch", "H200", config_name=environment)
            worker_url = f"{self.base_url}/api/workers/job/{second}/status"
            headers = {"X-Worker-Token": second + "-token"}

            def callback(kind, **payload):
                requests.post(
                    f"{self.base_url}/callback", json={"job_id": first, "type": kind, **payload}, timeout=5
                ).raise_for_status()

            callback(
                "lifecycle.stage", stage={"key": "init_text_encoder", "label": "Loading text encoder", "status": "running"}
            )
            stage = {
                "key": "init_text_embed_cache",
                "label": "Caching text embeddings",
                "status": "running",
                "progress": {"current": 3, "total": 12},
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            requests.post(worker_url, headers=headers, json={"stage": stage}, timeout=5).raise_for_status()
            size = driver.get_window_size()
            self.addCleanup(driver.set_window_size, size["width"], size["height"])
            driver.set_window_size(1000, 900)
            driver.get(f"{self.base_url}/web")
            wait = WebDriverWait(driver, 20)

            def row(job):
                return driver.find_element(By.CSS_SELECTOR, f'.training-run[aria-label="{job}"]')

            def check_preparation():
                wait.until(lambda _: "Loading text encoder" in row(first).text)
                self.assertIsNone(row(first).find_element(By.TAG_NAME, "progress").get_dom_attribute("value"))
                wait.until(lambda _: "Caching text embeddings" in row(second).text)
                self.assertIn("3 / 12", row(second).text)
                self.assertIn("25%", row(second).text)
                self.assertNotIn("Step", row(second).text)
                self.assertFalse(
                    driver.find_elements(By.CSS_SELECTOR, ".startup-progress-alert, #training-status .alert-info")
                )

            check_preparation()
            driver.refresh()
            check_preparation()
            card = row(first)
            bar = card.find_element(By.TAG_NAME, "progress")
            for percent in (12.5, 50):
                callback(
                    "lifecycle.stage",
                    stage={
                        "key": "init_text_encoder",
                        "label": "Loading text encoder",
                        "status": "running",
                        "progress": {"percent": percent},
                    },
                )
                wait.until(lambda _: bar.get_dom_attribute("value") == str(percent))
                self.assertIn(f"{percent}%", card.text)
            callback(
                "lifecycle.stage", stage={"key": "init_text_encoder", "label": "Loading text encoder", "status": "running"}
            )
            wait.until(lambda _: bar.get_dom_attribute("value") is None)
            callback(
                "lifecycle.stage",
                stage={
                    "key": "init_vae_cache",
                    "label": "Caching VAE latents",
                    "status": "running",
                    "progress": {"current": 2, "total": 5},
                },
            )
            wait.until(lambda _: "Caching VAE latents" in card.text)
            self.assertIn("2 / 5", card.text)
            self.assertIn("40%", card.text)
            self.assertNotIn("Loading text encoder", card.text)
            self.assertFalse(driver.find_elements(By.CSS_SELECTOR, ".startup-progress-alert, #training-status .alert-info"))
            report(
                first,
                "running",
                {"current": 7, "total": 10, "metrics": {"loss": 1.125, "step_speed_seconds": 2, "effective_batch_size": 16}},
                worker="L40S",
            )
            wait.until(lambda _: "8 samples/s" in row(first).text)
            self.assertEqual(row(first), card)
            self.assertNotIn("Caching VAE latents", card.text)
            requests.post(
                worker_url, headers=headers, json={"progress": {"current": 0, "total": 200, "learning_rate": 0}}, timeout=5
            ).raise_for_status()
            wait.until(lambda _: "Step 0 / 200" in row(second).text)

            self.assertNotIn("Caching text embeddings", row(second).text)
            callback("lifecycle.stage", stage={"key": "validation", "status": "running"})
            wait.until(lambda _: "Running validation…" in row(first).text)
            self.assertIsNone(row(first).find_element(By.TAG_NAME, "progress").get_dom_attribute("value"))
            self.assertNotIn("Loss", row(first).text)
            callback("validation.image", data={"step": 3, "step_label": "3/10"})
            wait.until(lambda _: "Validation step 3 / 10" in row(first).text)
            self.assertIn("30%", row(first).text)
            driver.refresh()
            wait.until(lambda _: "Validation step 3 / 10" in row(first).text)
            self.assertIn("Step 0 / 200", row(second).text)

            def worker_validation(status, **progress):
                requests.post(
                    worker_url,
                    headers=headers,
                    json={
                        "validation": {
                            "status": status,
                            "progress": progress,
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        }
                    },
                    timeout=5,
                ).raise_for_status()

            worker_validation("running", current=2, total=4)
            wait.until(lambda _: "Validation step 2 / 4" in row(second).text)
            callback("lifecycle.stage", stage={"key": "validation", "status": "completed"})
            wait.until(lambda _: "Step 7 / 10" in row(first).text)
            self.assertIn("50%", row(second).text)
            worker_validation("cancelled")
            wait.until(lambda _: "Step 0 / 200" in row(second).text)
            report(first, "running", {"current": 8, "total": 10})
            wait.until(lambda _: "80%" in row(first).text)
            driver.refresh()
            wait.until(lambda _: "Loss 1.1250" in row(first).text)
            self.assertIn("Loss —", row(second).text)
            self.assertIn("LR 0.00e+0", row(second).text)
            fields = {
                field.find_element(By.TAG_NAME, "dt").text: field.find_element(By.TAG_NAME, "dd").text
                for field in row(second).find_elements(By.CSS_SELECTOR, ".training-run-heading > div")
            }
            self.assertEqual(fields["Workers"], "1")
            self.assertEqual(fields["Environment"], environment)
            self.assertNotIn("GPU", fields)
            report(first, "running", {"current": 9_999, "total": 10_000})
            requests.post(
                worker_url,
                headers=headers,
                json={"progress": {"current": 200, "total": 200}},
                timeout=5,
            ).raise_for_status()
            wait.until(lambda _: "99.99%" in row(first).text and "100%" in row(second).text)
            self.assertIn("8 samples/s", row(first).text)
            self.assertFalse(driver.execute_script("return Alpine.store('trainer').showTrainingProgress"))
            for width in (1440, 720, 390, 320):
                driver.set_window_size(width, 900)
                if browser == "chrome":
                    driver.execute_cdp_cmd(
                        "Emulation.setDeviceMetricsOverride",
                        {"width": width, "height": 900, "deviceScaleFactor": 1, "mobile": False},
                    )
                for job in (first, second):
                    article = row(job)
                    self.assertTrue(
                        driver.execute_script(
                            """
                            const row = arguments[0].querySelector('.training-run-progress dd');
                            const bar = row.querySelector('progress').getBoundingClientRect();
                            const value = row.querySelector('b');
                            const text = document.createRange();
                            text.selectNodeContents(value);
                            const label = value.getBoundingClientRect();
                            return text.getClientRects().length === 1 && bar.width > 0 && bar.width < 100
                                && bar.right <= label.left
                                && Math.abs((bar.top + bar.bottom) - (label.top + label.bottom)) <= 2;
                            """,
                            article,
                        ),
                        f"Progress percentage wraps at {width}px for {job}",
                    )
                    self.assertTrue(
                        driver.execute_script(
                            """
                        const run = arguments[0], bounds = run.getBoundingClientRect();
                        return [...run.querySelectorAll('dd, .training-run-metrics > span')].every(field => {
                            if (!field.getClientRects().length) return true;
                            const r = field.getBoundingClientRect();
                            return r.left >= bounds.left && r.right <= bounds.right && field.scrollWidth <= field.clientWidth + 1;
                        });
                    """,
                            article,
                        ),
                        f"Field overflow at {width}px for {job}",
                    )
            if browser == "chrome":
                driver.execute_cdp_cmd("Emulation.clearDeviceMetricsOverride", {})
            requests.post(worker_url, headers=headers, json={"status": "failed"}, timeout=5).raise_for_status()
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, f'.training-run[aria-label="{second}"]')))
            self.assertIn("99.99%", row(first).text)

        self.for_each_browser("interleaved_training_runs", scenario)


class TrainingRunUpdateAgeTestCase(_TrainingWorkerFixture, WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    MAX_BROWSERS = 1

    def test_update_age_ticks_per_run_and_resets_for_a_new_worker_report(self):
        local_job = "update-age-local"
        remote_job = "update-age-remote"
        self.register_job(remote_job, "Age test worker", "H200")

        def update_local(payload):
            requests.post(
                f"{self.base_url}/callback",
                json={"job_id": local_job, **payload},
                timeout=5,
            ).raise_for_status()

        update_local(
            {
                "type": "training.progress",
                "timestamp": "2020-01-01T12:00:00Z",
                "data": {"worker": "Local"},
                "progress": {"current": 1, "total": 20},
            }
        )
        self.addCleanup(update_local, {"type": "training.status", "data": {"status": "completed"}})

        def update_remote(payload):
            requests.post(
                f"{self.base_url}/api/workers/job/{remote_job}/status",
                headers={"X-Worker-Token": remote_job + "-token"},
                json=payload,
                timeout=5,
            ).raise_for_status()

        update_remote({"progress": {"current": 1, "total": 20}})
        self.addCleanup(update_remote, {"status": "completed"})

        def scenario(driver, _):
            from re import fullmatch

            driver.get(f"{self.base_url}/web")
            wait = WebDriverWait(driver, 20)

            def timestamp(job):
                return wait.until(
                    EC.visibility_of_element_located(
                        (By.CSS_SELECTOR, f'.training-run[aria-label="{job}"] time.training-run-update-age')
                    )
                )

            def seconds(element):
                match = fullmatch(r"Updated (\d+)s ago", element.text)
                return int(match[1]) if match else -1

            local = timestamp(local_job)
            remote = timestamp(remote_job)
            local_receipt = local.get_dom_attribute("datetime")
            first_remote_receipt = remote.get_dom_attribute("datetime")
            initial_age = seconds(remote)
            self.assertGreaterEqual(seconds(local), 0)
            self.assertGreaterEqual(initial_age, 0)
            wait.until(lambda _: seconds(remote) >= max(initial_age + 1, 4))
            aged = seconds(remote)

            update_remote(
                {
                    "validation": {
                        "status": "running",
                        "progress": {"current": 1, "total": 2},
                        "timestamp": "2020-01-01T12:00:00Z",
                    }
                }
            )
            wait.until(lambda _: remote.get_dom_attribute("datetime") > first_remote_receipt)
            wait.until(lambda _: 0 <= seconds(remote) < aged)
            self.assertEqual(local.get_dom_attribute("datetime"), local_receipt)
            refreshed_receipt = remote.get_dom_attribute("datetime")

            driver.refresh()
            remote = timestamp(remote_job)
            self.assertEqual(remote.get_dom_attribute("datetime"), refreshed_receipt)
            previous_size = driver.get_window_size()
            driver.set_window_size(650, 900)
            try:
                wait.until(
                    lambda d: d.execute_script(
                        """
                        const label = arguments[0];
                        const footer = label.closest('.training-run-footer').getBoundingClientRect();
                        const bounds = label.getBoundingClientRect();
                        return Math.abs(footer.right - bounds.right) <= 1
                            && Math.abs(footer.bottom - bounds.bottom) <= 1;
                        """,
                        remote,
                    )
                )
            finally:
                driver.set_window_size(previous_size["width"], previous_size["height"])

        self.for_each_browser("training_progress_update_age", scenario)


class SplitWorkerStatsTestCase(_TrainingWorkerFixture, WebUITestCase):
    def test_worker_heartbeat_on_trainer_server_reaches_card(self):
        def scenario(driver, browser):
            job_id = f"heartbeat-{browser}"
            self.register_job(job_id, "training-worker", "L40S")
            response = requests.post(
                f"{self.base_url}/api/workers/heartbeat",
                headers={"X-Worker-Token": job_id + "-token"},
                json={
                    "worker_id": f"worker-{job_id}",
                    "status": "busy",
                    "current_job_id": job_id,
                    "job_progress": {"step": 4, "total_steps": 20, "metrics": {"loss": 0.75}},
                },
                timeout=5,
            )
            response.raise_for_status()
            driver.get(f"{self.base_url}/web")
            row = WebDriverWait(driver, 20).until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, f'.training-run[aria-label="{job_id}"]'))
            )
            self.assertIn("Loss 0.7500", row.text)
            self.assertIn("20%", row.text)
            self.assertEqual(row.find_element(By.CSS_SELECTOR, ".training-run-worker dd").text, "1")
            self.assertEqual(row.find_element(By.CSS_SELECTOR, ".training-run-env dd").text, "large-batch")

        self.for_each_browser("split_worker_heartbeat", scenario)


class ResponsiveTrainerLayoutTestCase(WebUITestCase):

    def test_dataset_toolbar_compacts_before_the_sidebar_collapses(self):
        def scenario(driver, _browser):
            driver.set_window_size(1148, 900)
            driver.get(f"{self.base_url}/web/trainer#datasets")
            wait = WebDriverWait(driver, 15)
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, '[aria-label="Save dataset configuration"]')))
            wait.until(lambda d: d.execute_script("return window.Alpine?.store('cloudAuth')?.loaded"))
            self.dismiss_onboarding(driver)
            driver.execute_script(
                """
                const auth = Alpine.store('cloudAuth');
                auth.currentUser = {display_name: 'Test operator'};
                auth.authStatus.inUse = true;
                Alpine.$data(document.querySelector('.config-selector')).hasChanges = true;
                """
            )
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".user-profile-dropdown")))
            name = driver.find_element(By.CSS_SELECTOR, ".config-selector__toggle-wrapper .text-truncate")
            labels = driver.find_elements(
                By.CSS_SELECTOR, ".btn-view-json .btn-text, .header-actions .trainer-action-btn .btn-text"
            )
            self.assertEqual(len(labels), 6)
            for width in (1148, 1025, 1024, 1400, 1401):
                with self.subTest(width=width):
                    driver.set_window_size(width, 900)
                    self.assertEqual([label.is_displayed() for label in labels], [width > 1400] * len(labels))
                    self.assertGreater(name.rect["width"], 0)
                    self.assertTrue(driver.find_element(By.CSS_SELECTOR, ".btn-view-json i").is_displayed())

        self.for_each_browser("compact_dataset_toolbar", scenario)

    def test_profile_modal_covers_desktop_sidebar(self):
        def scenario(driver, _browser):
            driver.set_window_size(1128, 900)
            driver.get(f"{self.base_url}/web")
            wait = WebDriverWait(driver, 15)
            wait.until(lambda d: d.execute_script("return window.Alpine?.store('cloudAuth')?.loaded"))
            self.dismiss_onboarding(driver)
            driver.execute_script(
                """
                const auth = Alpine.store('cloudAuth');
                auth.currentUser = {display_name: 'Test operator'};
                auth.authStatus.inUse = true;
                """
            )
            wait.until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, '.user-profile-dropdown [title="Account menu"]'))
            ).click()
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, '[data-bs-target="#userProfileModal"]'))).click()
            header = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "#userProfileModal.show .modal-header")))
            sidebar = driver.find_element(By.CSS_SELECTOR, ".sidebar")
            self.assertLess(header.rect["x"] + 8, sidebar.rect["width"])
            self.assertTrue(
                driver.execute_script(
                    """
                    const header = arguments[0], rect = header.getBoundingClientRect();
                    return header.contains(document.elementFromPoint(rect.left + 8, rect.top + rect.height / 2));
                    """,
                    header,
                ),
                "The sidebar covers the left edge of the Profile dialog",
            )
            header.find_element(By.CLASS_NAME, "btn-close").click()
            wait.until(EC.invisibility_of_element(header))

        self.for_each_browser("profile_modal_over_sidebar", scenario)

    def test_config_menu_opens_beside_desktop_sidebar(self):
        def scenario(driver, _browser):
            driver.set_window_size(1440, 900)
            driver.get(f"{self.base_url}/web")
            wait = WebDriverWait(driver, 15)
            toggle = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".config-selector__toggle-wrapper button")))
            self.dismiss_onboarding(driver)
            toggle.click()
            menu = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".config-selector__menu")))
            sidebar = driver.find_element(By.CSS_SELECTOR, ".sidebar")
            self.assertGreater(sidebar.rect["x"] + sidebar.rect["width"], 0)
            self.assertGreaterEqual(menu.rect["x"], sidebar.rect["x"] + sidebar.rect["width"])

            manage = menu.find_element(By.CSS_SELECTOR, 'a[href="#environments"]')
            wait.until(
                lambda d: (self.dismiss_onboarding(d) or True)
                and d.execute_script(
                    "const item = arguments[0], r = item.getBoundingClientRect();"
                    "return item.contains(document.elementFromPoint(r.left + 2, r.top + r.height / 2));",
                    manage,
                )
            )
            manage.click()
            wait.until(EC.invisibility_of_element(menu))
            wait.until(EC.url_contains("#environments"))

        self.for_each_browser("config_menu_beside_sidebar", scenario)

    def test_event_dock_labels_fit_beside_the_sidebar(self):
        def scenario(driver, _browser):
            driver.set_window_size(1024, 900)
            driver.get(f"{self.base_url}/web")
            wait = WebDriverWait(driver, 15)
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".sysstat-item .value")))
            wait.until(lambda d: d.execute_script("return !!window.sseManager"))
            driver.execute_script(
                """
                window.sseManager.disconnect();
                const system = {
                    load_avg_5min: 1.25, memory_percent: 62,
                    gpus: [{index: 0, name: 'Test GPU', utilization_percent: 90, memory_percent: 75}]
                };
                const fetch = window.fetch;
                window.fetch = (url, options) => {
                    const path = new URL(url, location.href).pathname;
                    if (path === '/api/system/status') return Promise.resolve(Response.json(system));
                    if (path === '/api/training/control-targets') {
                        return Promise.resolve(Response.json([{job_id: 'active-job', show_manual_actions: true}]));
                    }
                    return fetch(url, options);
                };
                """
            )
            wait.until(lambda d: d.execute_script("return !Alpine.store('trainer').systemStatusLoading"))
            driver.execute_script("return Alpine.store('trainer').refreshSystemStatus()")
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".manual-action > button")))
            dock = driver.find_element(By.CLASS_NAME, "event-dock")
            background = Color.from_string(dock.value_of_css_property("background-color"))
            self.assertEqual(background.alpha, "1")
            toolbar = dock.find_element(By.CLASS_NAME, "event-dock-toolbar")
            actions = toolbar.find_elements(By.CSS_SELECTOR, ".manual-action > button")
            stats = toolbar.find_elements(By.CLASS_NAME, "sysstat-item")
            title = toolbar.find_element(By.XPATH, ".//span[text()='Training Events']")
            for width, compact in ((600, True), (1024, True), (1025, True), (1040, True), (1280, True), (1600, False)):
                with self.subTest(width=width):
                    driver.set_window_size(width, 900)
                    self.assertLessEqual(toolbar.get_property("scrollWidth"), toolbar.get_property("clientWidth"))
                    if width >= 1024:
                        readings = [item.rect for item in stats]
                        self.assertLess(max(r["y"] for r in readings) - min(r["y"] for r in readings), 3)
                        self.assertLessEqual(max(r["x"] + r["width"] for r in readings), actions[0].rect["x"])
                    self.assertEqual(title.is_displayed(), not compact)
                    labels = ["Checkpoint", "Generate"] if compact else ["Trigger Checkpoint", "Trigger Validation"]
                    self.assertEqual([button.text for button in actions], labels)
                    self.assertEqual([button.accessible_name for button in actions], labels)
                    self.assertEqual(
                        [item.find_element(By.CLASS_NAME, "value").text for item in stats], ["1.25", "62%", "90% · 75% mem"]
                    )
                    for item, label, selector in zip(
                        stats, ("Load 5m", "Mem", "Test GPU"), (".fa-computer", ".fa-microchip", "svg")
                    ):
                        icon = item.find_element(By.CSS_SELECTOR, selector)
                        self.assertEqual(icon.is_displayed(), compact)
                        if compact:
                            self.assertEqual(item.find_element(By.CSS_SELECTOR, "[role=img]").accessible_name, label)
                            icon_y, value_y = driver.execute_script(
                                """
                                return [...arguments].map(element => {
                                    const rect = element.getBoundingClientRect();
                                    return rect.y + rect.height / 2;
                                });
                                """,
                                icon,
                                item.find_element(By.CLASS_NAME, "value"),
                            )
                            self.assertAlmostEqual(icon_y, value_y, delta=1, msg=label)
                        else:
                            self.assertIn(label.upper(), item.text.upper())

                    for state, icon in (
                        ("connected", "fa-link"),
                        ("disconnected", "fa-link-slash"),
                        ("reconnecting", "fa-arrows-rotate"),
                    ):
                        driver.execute_script("updateConnectionStatus(arguments[0])", state)
                        badge = toolbar.find_element(By.CLASS_NAME, "connection-status-badge")
                        glyph = badge.find_element(By.CLASS_NAME, icon)
                        self.assertEqual(glyph.is_displayed(), compact)
                        if compact:
                            self.assertEqual(glyph.accessible_name, state.capitalize())
                            self.assertNotIn(state.capitalize(), badge.text)
                        else:
                            self.assertIn(state.capitalize(), badge.text)

        self.for_each_browser("event_dock_labels", scenario)

    def test_event_filters_fit_with_a_long_worker_name(self):
        def scenario(driver, _browser):
            driver.set_window_size(1025, 900)
            driver.get(f"{self.base_url}/web")
            wait = WebDriverWait(driver, 15)
            wait.until(
                lambda d: d.execute_script(
                    "return window.eventHandler?.sseRegistered && !!window.Alpine?.store('trainer')?.defaults"
                )
            )
            driver.execute_script(
                """
                Alpine.$data(document.querySelector('.dashboard-wrapper')).eventDockCollapsed = false;
                eventHandler.updateWorkerLogs({
                    logs: [{
                        job_id: 'job-1', worker_id: 'worker-1', worker_name: 'Worker with a long display name',
                        lines: ['[INFO] Training started'],
                    }],
                });
                """
            )
            worker = wait.until(EC.visibility_of_element_located((By.ID, "eventWorkerFilter")))
            controls = driver.find_element(By.ID, "eventFilterControls")
            copy = driver.find_element(By.ID, "copyEventLogsBtn")
            checkbox = driver.find_element(By.ID, "eventIncludeLowerLevels")
            label = controls.find_element(By.CSS_SELECTOR, "label[for=eventIncludeLowerLevels]")
            self.assertEqual(copy.accessible_name, "Copy events to clipboard")
            for width in (1025, 600, 769, 1280, 1600):
                with self.subTest(width=width):
                    driver.set_window_size(width, 900)
                    wait.until(
                        lambda d: d.execute_script("return !arguments[0].getAnimations({subtree: true}).length", controls)
                    )
                    self.assertTrue(copy.find_element(By.CLASS_NAME, "fa-copy").is_displayed())
                    self.assertEqual(copy.text, "Copy" if width == 1600 else "")
                    self.assertLessEqual(controls.get_property("scrollWidth"), controls.get_property("clientWidth"))
                    self.assertLess(abs(worker.rect["y"] - checkbox.rect["y"]), checkbox.rect["height"])
                    gap = label.rect["x"] - checkbox.rect["x"] - checkbox.rect["width"]
                    self.assertGreater(gap, 0)
                    self.assertLessEqual(gap, 10)
            self.dismiss_onboarding(driver)
            checked = checkbox.is_selected()
            label.click()
            self.assertNotEqual(checkbox.is_selected(), checked)

        self.for_each_browser("event_filters", scenario)

    def test_sidebar_space_on_window_resize(self):
        def scenario(driver, _browser):
            driver.set_window_size(1200, 900)
            driver.get(f"{self.base_url}/web")
            sidebar = WebDriverWait(driver, 15).until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".sidebar")))
            for width in (1200, 1024, 1000, 768, 1025):
                with self.subTest(width=width):
                    driver.set_window_size(width, 900)
                    sidebar_visible = width > 1024
                    WebDriverWait(driver, 5).until(
                        lambda d: d.execute_script(
                            "const r = arguments[0].getBoundingClientRect();"
                            "return arguments[1] ? r.left === 0 : r.right <= 0;",
                            sidebar,
                            sidebar_visible,
                        )
                    )
                    left = sidebar.rect["width"] if sidebar_visible else 0
                    right = driver.execute_script("return document.documentElement.clientWidth")
                    for selector in (".content-wrapper", ".topbar", ".event-dock-shell"):
                        rect = driver.find_element(By.CSS_SELECTOR, selector).rect
                        self.assertAlmostEqual(rect["x"], left, delta=1, msg=selector)
                        self.assertAlmostEqual(rect["x"] + rect["width"], right, delta=1, msg=selector)

        self.for_each_browser("sidebar_space_on_resize", scenario)


class SplitServerRoutingTestCase(_TrainerPageMixin, WebUITestCase):
    BROWSERS = ("chrome",)

    def test_discovery_and_training_requests_use_the_correct_server(self):
        def scenario(driver, _browser):
            self._trainer_page(driver).navigate_to_trainer()
            self.dismiss_onboarding(driver)
            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script("return !!window.eventHandler && window.ServerConfig.isReady;")
            )
            result = driver.execute_async_script(
                """
                const done = arguments[0];
                const originalFetch = window.fetch;
                const config = window.ServerConfig;
                const handler = window.eventHandler;
                handler.cleanup();
                const probes = [];
                let readyEvents = 0;
                const onReady = () => { readyEvents++; };
                window.addEventListener('serverConfigReady', onReady);
                window.fetch = (url, options) => {
                    if (url === `${location.protocol}//${location.hostname}:8002/health`) {
                        probes.push(8002);
                        return Promise.reject(new TypeError('Connection refused'));
                    }
                    if (url === `${location.protocol}//${location.hostname}:8001/health`) {
                        probes.push(8001);
                        return Promise.resolve(new Response(JSON.stringify({mode: 'callback'})));
                    }
                    return originalFetch(url, options);
                };
                (async () => {
                    try {
                        config.apiBaseUrl = location.origin;
                        config.isReady = false;
                        await config.init();
                        const discoveredCallback = config.callbackUrl;
                        config.callbackUrl = `${location.protocol}//${location.hostname}:1`;
                        const models = await ApiClient.fetch('/api/models/wizard');
                        const modelData = await models.json();
                        handler.isActive = true;
                        handler.useWebSocket = false;
                        const pollUrls = [];
                        window.fetch = (url, options) => {
                            pollUrls.push(url);
                            return originalFetch(url, options);
                        };
                        await handler.fetchBroadcastEvents();
                        handler.connectWebSocket();
                        const socket = handler.websocket;
                        await new Promise((resolve, reject) => {
                            socket.addEventListener('open', resolve, {once: true});
                            socket.addEventListener('error', () => reject(new Error('WebSocket failed')), {once: true});
                        });
                        done({probes, readyEvents, discoveredCallback, modelsStatus: models.status,
                              modelData, pollUrls, websocketUrl: socket.url});
                    } catch (error) {
                        done({error: String(error)});
                    } finally {
                        handler.cleanup();
                        window.fetch = originalFetch;
                        window.removeEventListener('serverConfigReady', onReady);
                        config.callbackUrl = location.origin;
                    }
                })();
                """
            )
            self.assertNotIn("error", result)
            self.assertEqual(result["probes"], [8002, 8001])
            self.assertEqual(result["readyEvents"], 1)
            self.assertTrue(result["discoveredCallback"].endswith(":8001"))
            self.assertEqual(result["modelsStatus"], 200)
            self.assertTrue(result["modelData"])
            self.assertIn(f"{self.base_url}/api/training/events?since_index=0", result["pollUrls"])
            self.assertEqual(
                result["websocketUrl"], self.base_url.replace("http://", "ws://") + "/api/training/events/stream"
            )

        self.for_each_browser("test_split_server_routing", scenario)


class _ImagesEnabledBrowserMixin:
    BROWSERS = ("chrome",)

    def _ensure_browser(self, browser):
        # The shared browser defaults block images; this flow must load real pixels.
        from selenium import webdriver

        from tests.selenium_support import _chrome_options

        if browser not in self._driver_cache:
            options = _chrome_options()
            options.add_experimental_option("prefs", {"profile.managed_default_content_settings.images": 1})
            self._driver_cache[browser] = webdriver.Chrome(options=options)
        return self._driver_cache[browser]


class ValidationEventReplayFlowTestCase(
    _ImagesEnabledBrowserMixin, _TrainingWorkerFixture, _TrainerPageMixin, WebUITestCase
):
    SERVER_MODE = ServerMode.UNIFIED

    def test_local_video_model_still_image_appears_in_the_dock(self):
        from unittest.mock import patch

        from simpletuner.helpers.training import validation_video
        from simpletuner.helpers.webhooks.handler import WebhookHandler

        image = Image.new("RGB", (12, 8), "blue")
        handler = WebhookHandler(
            None,
            "test",
            webhook_config={"webhook_type": "raw", "callback_url": f"{self.base_url}/callback"},
            send_video=True,
        )

        def scenario(driver, browser):
            shortname = f"cosmos-still-{browser}"
            self._trainer_page(driver).navigate_to_trainer()
            wait = WebDriverWait(driver, 15)
            wait.until(lambda d: d.execute_script("return window.sseManager?.getState().connectionState === 'connected'"))
            with (
                patch.object(validation_video.StateTracker, "get_webhook_handler", return_value=handler),
                patch.object(validation_video.StateTracker, "get_job_id", return_value="local-cosmos-validation"),
            ):
                validation_video.log_videos_to_webhook({shortname: [image]}, {shortname: []}, shortname, "Blue", {})
            selector = f'#eventList img.event-image[alt="Validation: {shortname}"]'
            for reload in (False, True):
                if reload:
                    driver.refresh()
                wait.until(
                    lambda d: d.execute_script(
                        "const img = document.querySelector(arguments[0]); return img?.naturalWidth === 12 && img.naturalHeight === 8;",
                        selector,
                    )
                )

        self.for_each_browser("local_video_model_still", scenario)

    def test_worker_validation_image_survives_retry_and_refresh(self) -> None:
        import base64
        from os import environ
        from unittest.mock import patch

        from simpletuner.helpers.webhooks.handler import WebhookHandler

        buffer = BytesIO()
        Image.new("RGB", (8, 8), color="red").save(buffer, format="PNG")
        image = base64.b64encode(buffer.getvalue()).decode("ascii")
        headline = "Completed validation replay check"
        job_id = "validation-replay-test"
        self.register_job(job_id, "Remote validation worker", "GPU")
        requests.post(
            f"{self.base_url}/callback",
            json={
                "type": "validation.image",
                "job_id": job_id,
                "message": "Sampling preview for replay check",
                "images": [image],
            },
            timeout=10,
        ).raise_for_status()

        env = {
            "SIMPLETUNER_WORKER_STATUS_URL": f"{self.base_url}/api/workers/job/{job_id}/status",
            "SIMPLETUNER_WORKER_TOKEN": f"{job_id}-token",
        }

        def send_validation():
            post = requests.Session.post
            deliveries = []

            def lose_first_response(session, url, **kwargs):
                response = post(session, url, **kwargs)
                if url.endswith("/validation"):
                    deliveries.append(response.status_code)
                    if len(deliveries) == 1 and response.ok:
                        raise requests.ConnectionError("Lost validation response")
                return response

            with (
                patch.dict(environ, env),
                patch.object(requests.Session, "post", new=lose_first_response),
                patch("simpletuner.helpers.webhooks.worker_telemetry._RETRY_INTERVAL", 0.01),
            ):
                handler = WebhookHandler(
                    None, "test", webhook_config={"webhook_type": "raw", "callback_url": f"{self.base_url}/callback"}
                )
                handler.send_raw(
                    {"message": headline}, message_type="training.validation", images=[Image.new("RGB", (8, 8), "red")]
                )
                handler.close_worker_telemetry()
            self.assertEqual(deliveries, [200, 200])

        def scenario(driver, _browser):
            self._trainer_page(driver).navigate_to_trainer()
            wait = WebDriverWait(driver, 15)
            wait.until(lambda d: d.execute_script("return window.sseManager?.getState().connectionState === 'connected'"))
            send_validation()
            result = (By.CSS_SELECTOR, f'#eventList img.event-image[alt="{headline}"]')
            wait.until(EC.presence_of_element_located(result))
            self.assertEqual(len(driver.find_elements(*result)), 1)
            driver.refresh()
            wait.until(EC.presence_of_element_located(result))
            self.assertEqual(len(driver.find_elements(*result)), 1)
            self.assertEqual(
                driver.find_elements(By.CSS_SELECTOR, '#eventList img[alt*="Sampling preview for replay check"]'), []
            )

        self.for_each_browser("test_worker_validation_image_survives_retry_and_refresh", scenario)


class TrainingEventsValidationGalleryTestCase(_ImagesEnabledBrowserMixin, WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    MAX_BROWSERS = 1

    def test_validation_gallery_wraps_and_opens_mixed_media_in_lightbox(self):
        buffer = BytesIO()
        Image.new("RGB", (768, 1024), "orange").save(buffer, format="PNG")
        image = base64.b64encode(buffer.getvalue()).decode("ascii")
        clip = Path(__file__).with_name("fixtures") / "validation-preview.webm"
        video = "data:video/webm;base64," + base64.b64encode(clip.read_bytes()).decode("ascii")
        mixed_label = 'Validation "mixed" prompt'
        second_label = "Validation second prompt"

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer")
            wait = WebDriverWait(driver, 20)
            wait.until(
                lambda d: d.execute_script(
                    "return !!window.eventLightbox && window.eventHandler?.sseRegistered"
                    " && !!window.Alpine?.store('trainer')?.defaults"
                )
            )
            self.dismiss_onboarding(driver)
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".onboarding-overlay")))
            clear = (By.CSS_SELECTOR, '[aria-label="Clear events"]')
            wait.until(EC.element_to_be_clickable(clear)).click()

            for event in (
                {"message": mixed_label, "images": [image] * 4, "videos": [{"src": video, "mime_type": "video/webm"}]},
                {"message": second_label, "images": [image] * 2},
            ):
                requests.post(
                    f"{self.base_url}/callback",
                    json={"type": "training.validation", **event},
                    timeout=10,
                ).raise_for_status()

            def rows():
                positions = driver.execute_script(
                    """
                    const list = document.getElementById('eventList');
                    return Array.from(list.querySelectorAll('.event-validation-preview'))
                        .filter(tile => arguments[0].includes(tile.dataset.lightboxLabel))
                        .map(tile => Math.round(tile.getBoundingClientRect().top));
                    """,
                    [mixed_label, second_label],
                )
                return [positions.count(position) for position in sorted(set(positions))]

            wait.until(lambda _: rows() == [5, 2])
            image_thumb = driver.find_element(
                By.CSS_SELECTOR, f'#eventList button[data-lightbox-label="{second_label}"] .event-validation-thumbnail'
            )

            def assert_gallery_image_visible():
                x, y, width, height = wait.until(
                    lambda d: d.execute_script(
                        """
                        const frame = arguments[0];
                        const image = frame.querySelector('img');
                        const bounds = frame.getBoundingClientRect();
                        const imageBounds = image.getBoundingClientRect();
                        const x = bounds.x + bounds.width / 2;
                        const y = bounds.y + bounds.height / 2;
                        if (image.complete && image.naturalWidth === 768 && bounds.height >= 48
                            && Math.abs(bounds.height - imageBounds.height) <= 1
                            && Math.abs(bounds.width - imageBounds.width) <= 1
                            && frame.contains(document.elementFromPoint(x, y))) {
                            return [x, y, window.innerWidth, window.innerHeight];
                        }
                        return null;
                        """,
                        image_thumb,
                    )
                )
                screenshot = Image.open(BytesIO(driver.get_screenshot_as_png())).convert("RGB")
                red, green, blue = screenshot.getpixel(
                    (int(screenshot.width * x / width), int(screenshot.height * y / height))
                )
                self.assertGreaterEqual(red, 230)
                self.assertGreaterEqual(green, 125)
                self.assertLessEqual(blue, 30)

            assert_gallery_image_visible()
            video_thumb = (By.CSS_SELECTOR, '#eventList button[data-lightbox="event-videos"]')
            video_preview = (By.CSS_SELECTOR, "#event-lightbox .event-lightbox-video.loaded")
            counter = (By.CSS_SELECTOR, "#event-lightbox .event-lightbox-counter")
            thumbnail = wait.until(EC.element_to_be_clickable(video_thumb))
            thumbnail.click()
            preview = wait.until(EC.visibility_of_element_located(video_preview))
            self.assertEqual(preview.get_property("videoWidth"), 16)
            self.assertTrue(preview.get_property("controls"))
            self.assertEqual(driver.find_element(*counter).text, "7 / 7")
            self.assertEqual(driver.find_element(By.ID, "event-lightbox-title").text, mixed_label)
            driver.find_element(By.CSS_SELECTOR, ".event-lightbox-next").click()
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "#event-lightbox .event-lightbox-image.loaded")))
            self.assertEqual(driver.find_element(*counter).text, "1 / 7")
            self.assertEqual(driver.find_element(By.ID, "event-lightbox-title").text, second_label)
            driver.find_element(By.CSS_SELECTOR, ".event-lightbox-close").send_keys(Keys.ARROW_LEFT)
            preview = wait.until(EC.visibility_of_element_located(video_preview))
            driver.execute_script(
                """
                const video = arguments[0];
                window.playingValidationPreview = video;
                video.muted = true;
                return video.play();
                """,
                preview,
            )
            driver.find_element(By.CSS_SELECTOR, ".event-lightbox-close").send_keys(Keys.ESCAPE)
            wait.until(EC.invisibility_of_element_located((By.ID, "event-lightbox")))
            self.assertEqual(driver.switch_to.active_element, thumbnail)
            self.assertTrue(
                driver.execute_script(
                    "const video = window.playingValidationPreview; return video.paused && !video.hasAttribute('src')"
                )
            )

            driver.execute_cdp_cmd(
                "Emulation.setDeviceMetricsOverride",
                {"width": 420, "height": 800, "deviceScaleFactor": 1, "mobile": False},
            )
            try:
                wait.until(lambda _: rows() == [2, 2, 2, 1])
                driver.execute_script("arguments[0].scrollIntoView({block: 'nearest'})", image_thumb)
                assert_gallery_image_visible()
                thumbnail.send_keys(Keys.ENTER)
                preview = wait.until(EC.visibility_of_element_located(video_preview))
                self.assertTrue(
                    driver.execute_script(
                        """
                        const video = arguments[0];
                        return parseFloat(getComputedStyle(video).maxHeight) <=
                            parseFloat(getComputedStyle(video.parentElement).maxHeight);
                        """,
                        preview,
                    )
                )
                driver.find_element(By.CSS_SELECTOR, ".event-lightbox-close").click()
            finally:
                driver.execute_cdp_cmd("Emulation.clearDeviceMetricsOverride", {})

        self.for_each_browser("validation_media_gallery", scenario)

    def test_navigation_includes_previews_beyond_the_first_page_for_the_selected_worker(self):
        buffer = BytesIO()
        Image.new("RGB", (32, 32), "orange").save(buffer, format="PNG")
        image = base64.b64encode(buffer.getvalue()).decode("ascii")

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer")
            wait = WebDriverWait(driver, 20)
            wait.until(
                lambda d: d.execute_script(
                    "return !!window.eventLightbox && window.eventHandler?.sseRegistered"
                    " && !!window.Alpine?.store('trainer')?.defaults"
                )
            )
            self.dismiss_onboarding(driver)
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".onboarding-overlay")))
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, '[aria-label="Clear events"]'))).click()
            driver.execute_script(
                """
                const render = (message, workerId, workerName) => EventRenderer.renderEvent('validation', {
                    message, workerId, workerName, images: [arguments[0]], timestamp: new Date().toISOString(),
                });
                for (let index = 0; index < 27; index++) {
                    render('Gallery preview ' + index, 'gallery-worker', 'Gallery worker');
                }
                render('Other worker preview', 'other-gallery-worker', 'Other gallery worker');
                """,
                image,
            )
            worker = Select(driver.find_element(By.ID, "eventWorkerFilter"))
            worker.select_by_visible_text("Gallery worker")
            oldest = driver.find_element(By.CSS_SELECTOR, '#eventList button[data-lightbox-label="Gallery preview 0"]')
            self.assertFalse(oldest.is_displayed())
            newest = (By.CSS_SELECTOR, '#eventList button[data-lightbox-label="Gallery preview 26"]')
            wait.until(EC.element_to_be_clickable(newest)).click()
            counter = driver.find_element(By.CSS_SELECTOR, ".event-lightbox-counter")
            self.assertEqual(counter.text, "1 / 27")
            close = driver.find_element(By.CSS_SELECTOR, ".event-lightbox-close")
            close.send_keys(Keys.ARROW_LEFT)
            self.assertEqual(counter.text, "27 / 27")
            self.assertEqual(driver.find_element(By.ID, "event-lightbox-title").text, "Gallery preview 0")
            driver.find_element(By.CSS_SELECTOR, ".event-lightbox-next").click()
            self.assertEqual(counter.text, "1 / 27")
            self.assertEqual(driver.find_element(By.ID, "event-lightbox-title").text, "Gallery preview 26")
            close.click()
            worker.select_by_visible_text("All")

        self.for_each_browser("validation_gallery_worker_navigation", scenario)


class EventLightboxFlowTestCase(_ImagesEnabledBrowserMixin, _TrainerPageMixin, WebUITestCase):
    def test_event_images_open_navigate_and_close(self) -> None:
        import base64

        from selenium.webdriver.common.action_chains import ActionChains

        from simpletuner.simpletuner_sdk.server.services.callback_events import CallbackEvent, EventType
        from simpletuner.simpletuner_sdk.server.services.callback_presenter import CallbackPresenter

        sources = []
        for color in ("red", "green", "blue"):
            buffer = BytesIO()
            Image.new("RGB", (64, 64), color=color).save(buffer, format="PNG")
            sources.append("data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"))
        headline = 'Validation "preview" [step]'
        older_images = [None, sources[0], sources[1]]
        tiles = [
            CallbackPresenter.to_htmx_tile(CallbackEvent(type=EventType.VALIDATION, title=headline, images=images))
            for images in ([sources[2]], older_images)
        ]

        def scenario(driver, _browser):
            self._trainer_page(driver).navigate_to_trainer()
            self.dismiss_onboarding(driver)
            WebDriverWait(driver, 10).until(lambda d: d.execute_script("return !!window.eventLightbox"))
            dock = driver.find_element(By.CSS_SELECTOR, ".event-dock")
            if "collapsed" in dock.get_attribute("class").split():
                driver.find_element(By.CSS_SELECTOR, '[aria-label="Toggle events panel"]').click()

            def assert_image(source, counter):
                WebDriverWait(driver, 10).until(
                    lambda d: d.execute_script(
                        """
                        const box = document.getElementById('event-lightbox');
                        const image = box.querySelector('.event-lightbox-image');
                        return getComputedStyle(box).display === 'flex'
                            && getComputedStyle(box).opacity === '1'
                            && getComputedStyle(image).opacity === '1'
                            && image.complete && image.naturalWidth === 64
                            && image.src === arguments[0];
                        """,
                        source,
                    )
                )
                self.assertEqual(driver.find_element(By.CSS_SELECTOR, ".event-lightbox-counter").text, counter)

            def assert_closed():
                WebDriverWait(driver, 5).until(EC.invisibility_of_element_located((By.ID, "event-lightbox")))
                self.assertEqual(driver.execute_script("return document.body.style.overflow"), "")

            for renderer in ("javascript", "presenter"):
                with self.subTest(renderer=renderer):
                    driver.execute_script("document.getElementById('eventList').innerHTML = '';")
                    if renderer == "javascript":
                        driver.execute_script(
                            """
                            EventRenderer.renderEvent('validation', {message: arguments[0], images: arguments[1]});
                            EventRenderer.renderEvent('validation', {message: arguments[0], images: [arguments[2]]});
                            """,
                            headline,
                            older_images,
                            sources[2],
                        )
                    else:
                        driver.execute_script(
                            "document.getElementById('eventList').innerHTML = arguments[0];", "".join(tiles)
                        )
                    images = driver.find_elements(By.CSS_SELECTOR, '#eventList [data-lightbox="event-images"]')
                    images[2].click()
                    last_image = "3 / 3" if renderer == "javascript" else "2 / 2"
                    assert_image(sources[1], last_image)
                    driver.find_element(By.CSS_SELECTOR, ".event-lightbox-next").click()
                    if renderer == "javascript":
                        assert_image(sources[2], "1 / 3")
                    else:
                        assert_image(sources[0], "1 / 2")
                    driver.find_element(By.TAG_NAME, "body").send_keys(Keys.ARROW_LEFT)
                    assert_image(sources[1], last_image)
                    driver.find_element(By.TAG_NAME, "body").send_keys(Keys.ESCAPE)
                    assert_closed()

                    images[0].click()
                    assert_image(sources[2], "1 / 3" if renderer == "javascript" else "1 / 1")
                    for direction in ("next", "prev"):
                        button = driver.find_element(By.CSS_SELECTOR, f".event-lightbox-{direction}")
                        self.assertEqual(button.is_enabled(), renderer == "javascript")
                    backdrop = driver.find_element(By.CSS_SELECTOR, ".event-lightbox-backdrop")
                    ActionChains(driver).move_to_element_with_offset(
                        backdrop, -backdrop.size["width"] // 2 + 5, -backdrop.size["height"] // 2 + 5
                    ).click().perform()
                    assert_closed()
                    images[1].click()
                    assert_image(sources[0], "2 / 3" if renderer == "javascript" else "1 / 2")
                    driver.find_element(By.CSS_SELECTOR, ".event-lightbox-close").click()
                    assert_closed()
                    driver.find_element(By.CSS_SELECTOR, '[aria-label="Clear events"]').click()
                    self.assertEqual(driver.find_elements(By.CSS_SELECTOR, "#eventList .event-image"), [])

        self.for_each_browser("test_event_images_open_navigate_and_close", scenario)


class BasicConfigurationFlowTestCase(_TrainerPageMixin, WebUITestCase):
    """Test basic configuration and save flow."""

    MAX_BROWSERS = 1

    def test_z_image_environment_model_selection(self) -> None:
        env_dir = self.config_dir / "z-image-turbo"
        env_dir.mkdir()
        (env_dir / "config.json").write_text(
            json.dumps({"model_family": "z-image", "model_flavour": "turbo-ostris-v2", "model_type": "lora"}),
            encoding="utf-8",
        )
        self.seed_defaults(active_config=env_dir.name)

        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#model")
            self.dismiss_onboarding(driver)
            self._trainer_page(driver).wait_for_tab("model")
            for field, expected in (("model_family", "z_image"), ("model_flavour", "turbo-ostris-v2")):
                for selector in (f"#{field}", f".ez-mode-form select[x-model='{field}']"):
                    WebDriverWait(driver, 10).until(
                        lambda d: d.find_element(By.CSS_SELECTOR, selector).get_property("value") == expected,
                        f"{selector} should select {expected}",
                    )

        self.for_each_browser("test_z_image_environment_model_selection", scenario)

    def test_ez_mode_resume_checkpoint_options(self) -> None:
        output_dir = self.home_path / "ez-output"
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "checkpoint-100").mkdir()
        (output_dir / "checkpoint-200").mkdir()

        env_dir = self.config_dir / "resume-env"
        env_dir.mkdir(parents=True, exist_ok=True)
        config_payload = {
            "--model_family": "flux",
            "--model_type": "lora",
            "--model_flavour": "libreflux",
            "--pretrained_model_name_or_path": "jimmycarter/LibreFlux-SimpleTuner",
            "--output_dir": str(output_dir),
            "--data_backend_config": str(env_dir / "multidatabackend.json"),
            "--job_id": "resume-test",
            "--report_to": "none",
        }
        (env_dir / "config.json").write_text(json.dumps(config_payload), encoding="utf-8")
        (env_dir / "multidatabackend.json").write_text("[]", encoding="utf-8")
        self.seed_defaults(active_config="resume-env", output_dir=str(output_dir))

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.wait_for_tab("basic")

            select_locator = (By.CSS_SELECTOR, ".ez-mode-form select[x-model='resume_from_checkpoint']")

            WebDriverWait(driver, 10).until(
                EC.presence_of_element_located(select_locator),
                message="EZ mode resume_from_checkpoint select not found",
            )

            def has_checkpoint_options(_driver):
                select = _driver.find_element(*select_locator)
                options = select.find_elements(By.TAG_NAME, "option")
                values = {opt.get_attribute("value") for opt in options}
                return "checkpoint-200" in values and "checkpoint-100" in values

            WebDriverWait(driver, 10).until(
                has_checkpoint_options,
                message="EZ mode resume_from_checkpoint options did not include checkpoints",
            )

            select = driver.find_element(*select_locator)
            self.assertEqual(select.get_attribute("value"), "latest")
            checkpoint_options = select.find_elements(By.CSS_SELECTOR, 'option[value^="checkpoint-"]')
            self.assertEqual(
                [option.get_property("value") for option in checkpoint_options], ["checkpoint-200", "checkpoint-100"]
            )

            def reload_choices():
                driver.execute_script(
                    """
                    const output = document.querySelector('.ez-mode-form input[x-model="output_dir"]');
                    output.dispatchEvent(new Event('input', { bubbles: true }));
                """
                )

            (output_dir / "checkpoint-300").mkdir()
            reload_choices()
            wait = WebDriverWait(driver, 10)
            wait.until(lambda d: d.find_element(*select_locator).find_elements(By.CSS_SELECTOR, '[value="checkpoint-300"]'))

            unavailable = output_dir.with_name("unavailable-output")
            output_dir.rename(unavailable)
            output_dir.touch()
            try:
                reload_choices()
                status = (By.CSS_SELECTOR, '[data-testid="easy-resume-checkpoint"] + [role="status"]')
                wait.until(EC.text_to_be_present_in_element(status, "Failed to read checkpoints"))
            finally:
                output_dir.unlink()
                unavailable.rename(output_dir)

            (output_dir / "checkpoint-400").mkdir()
            reload_choices()
            wait.until(lambda d: d.find_element(*select_locator).find_elements(By.CSS_SELECTOR, '[value="checkpoint-400"]'))
            wait.until(EC.invisibility_of_element_located(status))
            self.assertEqual(driver.find_element(*select_locator).get_property("value"), "latest")

        self.for_each_browser("test_ez_mode_resume_checkpoint_options", scenario)

    def test_save_basic_configuration(self) -> None:
        self.with_sample_environment()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            basic_tab = BasicConfigTab(driver, base_url=self.base_url)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.wait_for_tab("basic")

            basic_tab.set_configs_dir(str(self.config_dir))
            basic_tab.set_model_name("test-model")
            basic_tab.set_output_dir("/test/output")
            trainer_page.switch_to_model_tab()
            trainer_page.wait_for_tab("model")
            basic_tab.set_base_model("jimmycarter/LibreFlux-SimpleTuner")

            basic_tab.save_changes()
            toast_message = trainer_page.get_toast_message()
            self.assertIsNotNone(toast_message)
            self.assertTrue("saved" in toast_message.lower() or "success" in toast_message.lower())

            trainer_page.wait_for_htmx()

            active_env = (
                driver.execute_script(
                    "const store = window.Alpine && Alpine.store ? Alpine.store('trainer') : null;"
                    "return store && store.activeEnvironment ? store.activeEnvironment : 'default';"
                )
                or "default"
            )

            config_response = requests.get(f"{self.base_url}/api/configs/{active_env}", timeout=5)
            config_response.raise_for_status()
            config_payload = config_response.json()
            config_body = config_payload.get("config") if isinstance(config_payload, dict) else {}
            self.assertEqual(config_body.get("--output_dir"), "/test/output")

            state_response = requests.get(f"{self.base_url}/api/webui/state", timeout=5)
            state_response.raise_for_status()
            state_payload = state_response.json()
            defaults = state_payload.get("defaults") if isinstance(state_payload, dict) else {}
            self.assertEqual(defaults.get("configs_dir"), str(self.config_dir))
            self.assertEqual(defaults.get("output_dir"), "/test/output")

            self.assertEqual(basic_tab.get_configs_dir(), str(self.config_dir))
            self.assertEqual(basic_tab.get_output_dir(), "/test/output")

        self.for_each_browser("test_save_basic_configuration", scenario)

    def test_configuration_validation(self) -> None:
        self.with_sample_environment()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            basic_tab = BasicConfigTab(driver, base_url=self.base_url)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.wait_for_tab("basic")
            basic_tab.set_model_name("")
            basic_tab.set_output_dir("")
            trainer_page.start_training()

            self.assertFalse(trainer_page.is_config_valid())
            toast_message = trainer_page.get_toast_message()
            self.assertIsNotNone(toast_message)
            self.assertTrue("invalid" in toast_message.lower() or "required" in toast_message.lower())

        self.for_each_browser("test_configuration_validation", scenario)

    def test_form_fields_maintain_independent_values(self) -> None:
        """Test that form fields maintain their values when switching tabs.

        NOTE: This test is currently failing due to a WebUI bug where form values
        are cleared when switching tabs. This is a real issue that needs to be
        fixed in the WebUI implementation, not a test problem.
        """
        self.with_sample_environment()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            basic_tab = BasicConfigTab(driver, base_url=self.base_url)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.wait_for_tab("basic")

            # Clear initial values
            basic_tab.set_model_name("")
            basic_tab.set_output_dir("")

            test_values = {
                "model_name": "unique-model-name",
                "output_dir": "/unique/output/path",
            }

            # Set initial values in basic tab
            basic_tab.set_model_name(test_values["model_name"])
            basic_tab.set_output_dir(test_values["output_dir"])

            # Wait for the model_name field to have the expected value
            WebDriverWait(driver, 5).until(
                lambda d: basic_tab.get_model_name() == test_values["model_name"],
                message=f"Model name field did not update to {test_values['model_name']}",
            )

            # Switch to a different tab
            trainer_page.switch_to_model_tab()
            trainer_page.wait_for_tab("model")

            # Switch back to basic tab to check values
            trainer_page.switch_to_basic_tab()
            trainer_page.wait_for_tab("basic")

            # Wait for HTMX to finish loading the tab content
            trainer_page.wait_for_htmx()

            # Wait for the form elements to be present after tab switch
            WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, "input[name='tracker_project_name']")),
                message="Model name input field not found after switching back to basic tab",
            )

            # Give the JavaScript time to restore form values
            import time

            time.sleep(0.5)

            # Verify values were preserved after tab switch
            self.assertEqual(basic_tab.get_model_name(), test_values["model_name"])
            self.assertEqual(basic_tab.get_output_dir(), test_values["output_dir"])

            # Now modify the values
            basic_tab.set_output_dir("/reverse/output")
            basic_tab.set_model_name("reverse-model")

            # Wait for model_name to update
            WebDriverWait(driver, 5).until(
                lambda d: basic_tab.get_model_name() == "reverse-model",
                message="Model name field did not update to reverse-model",
            )

            # Switch to another tab and back to test preservation
            trainer_page.switch_to_datasets_tab()
            trainer_page.wait_for_tab("datasets")

            trainer_page.switch_to_basic_tab()
            trainer_page.wait_for_tab("basic")

            # Wait for form to be present
            WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, "input[name='tracker_project_name']")),
                message="Model name field not found after final tab switch",
            )

            # Give time for value restoration
            time.sleep(0.5)

            # Verify the modified values were preserved
            self.assertEqual(basic_tab.get_model_name(), "reverse-model")
            self.assertEqual(basic_tab.get_output_dir(), "/reverse/output")

        self.for_each_browser("test_form_fields_maintain_independent_values", scenario)

    def test_json_deletions_survive_reopen_and_save(self):
        self.with_sample_environment()
        path = self.config_dir / "test-config" / "config.json"
        config = json.loads(path.read_text())
        config.update(
            {
                "--lora_type": "standard",
                "--lycoris_config": str(path.with_name("lycoris_config.json")),
                "--validation_negative_prompt": "remove this prompt",
            }
        )
        path.write_text(json.dumps(config))

        def scenario(driver, _browser):
            page = self._trainer_page(driver)
            page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            page.wait_for_tab("basic")
            page.open_config_json_modal()
            draft = json.loads(page.get_config_json_text())
            del draft["lycoris_config"]
            del draft["validation_negative_prompt"]
            draft["lora_rank"] = 32
            driver.execute_script(
                "const el = arguments[0]; el.value = arguments[1]; el.dispatchEvent(new Event('input', {bubbles: true}));",
                driver.find_element(*page.CONFIG_JSON_TEXTAREA),
                json.dumps(draft),
            )
            driver.find_element(By.CSS_SELECTOR, ".config-json-modal button.btn-primary").click()
            wait = WebDriverWait(driver, 10)
            wait.until(EC.invisibility_of_element_located(page.CONFIG_JSON_MODAL))
            self.assertEqual(json.loads(path.read_text()), config)
            page.open_config_json_modal()
            self.assertEqual(json.loads(page.get_config_json_text()), draft)
            page.close_config_json_modal()

            page.switch_to_model_tab()
            page.wait_for_tab("model")
            rank = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".ez-mode-form input[type=range]")))
            wait.until(lambda _: rank.get_property("value") == "4")  # rank 32
            wait.until(lambda d: not d.execute_script("return Alpine.store('trainer')._suppressDirtyTracking"))
            rank.send_keys(Keys.ARROW_RIGHT)  # rank 64
            wait.until(lambda _: rank.get_property("value") == "5")
            save = (By.CSS_SELECTOR, 'button[aria-label="Save configuration"]')
            wait.until(EC.element_to_be_clickable(save)).click()
            wait.until(EC.element_to_be_clickable((By.ID, "confirmSaveConfigButton"))).click()
            wait.until(lambda d: not d.find_element(*save).is_enabled())
            page.open_config_json_modal()
            saved = json.loads(page.get_config_json_text())
            self.assertNotIn("lycoris_config", saved)
            self.assertNotIn("validation_negative_prompt", saved)
            self.assertEqual(int(saved["lora_rank"]), 64)
            self.assertEqual(saved["model_family"], draft["model_family"])
            for key in json.loads(path.read_text()):
                self.assertNotIn(key.removeprefix("--"), {"lycoris_config", "validation_negative_prompt"})

        self.for_each_browser("test_json_deletions_survive_reopen_and_save", scenario)

    def test_config_json_modal_reflects_blank_fields(self) -> None:
        """Ensure the Config JSON modal reflects cleared text fields after saving."""

        self.with_sample_environment()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            basic_tab = BasicConfigTab(driver, base_url=self.base_url)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.wait_for_tab("basic")

            def refresh_active_config() -> bool:
                return driver.execute_async_script(
                    "const done = arguments[0];"
                    "const store = window.Alpine && Alpine.store ? Alpine.store('trainer') : null;"
                    "if (!store || typeof store.fetchActiveEnvironmentConfig !== 'function') { done(false); return; }"
                    "try {"
                    "  const result = store.fetchActiveEnvironmentConfig();"
                    "  if (result && typeof result.then === 'function') {"
                    "    result.then(() => done(true)).catch(() => done(false));"
                    "  } else {"
                    "    done(true);"
                    "  }"
                    "} catch (err) {"
                    "  console.error('refresh_active_config failed', err);"
                    "  done(false);"
                    "}"
                )

            config_path = self.config_dir / "test-config" / "config.json"
            disk_payload_initial = json.loads(config_path.read_text(encoding="utf-8"))

            trainer_page.open_config_json_modal()
            try:
                driver.execute_script(
                    "const store = window.Alpine && Alpine.store ? Alpine.store('trainer') : null;"
                    "if (store && typeof store.resetConfigJsonDraft === 'function') {"
                    "  store.resetConfigJsonDraft();"
                    "}"
                )
                time.sleep(0.05)
                modal_initial = json.loads(trainer_page.get_config_json_text() or "{}")
            finally:
                trainer_page.close_config_json_modal()

            self.assertTrue(
                "pretrained_model_name_or_path" in disk_payload_initial
                or "--pretrained_model_name_or_path" in disk_payload_initial
            )
            self.assertIn("pretrained_model_name_or_path", modal_initial)

            def read_modal_payload():
                trainer_page.open_config_json_modal()
                try:
                    driver.execute_script(
                        "const store = window.Alpine && Alpine.store ? Alpine.store('trainer') : null;"
                        "if (store && typeof store.resetConfigJsonDraft === 'function') {"
                        "  store.resetConfigJsonDraft();"
                        "}"
                    )
                    time.sleep(0.05)
                    text = trainer_page.get_config_json_text()
                finally:
                    trainer_page.close_config_json_modal()
                return json.loads(text or "{}")

            first_payload = read_modal_payload()
            self.assertIn("pretrained_model_name_or_path", first_payload)

            basic_tab.set_base_model("")
            basic_tab.save_changes()
            trainer_page.wait_for_htmx()
            self.assertTrue(refresh_active_config(), "Failed to refresh active environment config after clearing field")

            disk_payload = {}
            for _ in range(12):
                disk_payload = json.loads(config_path.read_text(encoding="utf-8"))
                if (
                    "pretrained_model_name_or_path" not in disk_payload
                    and "--pretrained_model_name_or_path" not in disk_payload
                ):
                    break
                time.sleep(0.5)
            self.assertFalse(
                "pretrained_model_name_or_path" in disk_payload or "--pretrained_model_name_or_path" in disk_payload,
            )

            second_payload = {}
            for _ in range(12):
                second_payload = read_modal_payload()
                if "pretrained_model_name_or_path" not in second_payload:
                    break
                time.sleep(0.5)

            self.assertNotIn("pretrained_model_name_or_path", second_payload)

        self.for_each_browser("test_config_json_modal_reflects_blank_fields", scenario)


class RemoteWorkerCheckpointsTestCase(_TrainingWorkerFixture, WebUITestCase):
    MAX_BROWSERS = 1

    def test_browse_and_refresh_rank_zero_checkpoints_from_direct_tab_load(self):
        import asyncio
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from unittest.mock import patch

        from simpletuner.worker_agent import WorkerAgent, WorkerConfig

        job_id = "remote-checkpoints-group"
        worker_id = f"worker-{job_id}"
        token = f"{job_id}-token"
        self.register_job(
            job_id,
            "Checkpoint Lead",
            "Test GPU",
            config_name="remote-training",
            group={"worker_ids": [worker_id, "unused-rank-1"]},
        )
        local_output = self.home_path / "local-checkpoint-output"
        (local_output / "checkpoint-10").mkdir(parents=True)
        env = self.config_dir / "default" / "config.json"
        config = json.loads(env.read_text())
        config["--output_dir"] = str(local_output)
        env.write_text(json.dumps(config))
        remote_env = self.config_dir / "remote-training"
        remote_env.mkdir()
        (remote_env / "config.json").write_text(json.dumps(config))
        self.seed_defaults(active_config="remote-training", output_dir=str(local_output))

        worker_root = self.home_path / "worker-files"
        worker_output = worker_root / "output"
        checkpoint = worker_output / "checkpoint-20"
        (checkpoint / "assets").mkdir(parents=True)
        (checkpoint / "adapter_model.safetensors").write_bytes(b"adapter")
        (checkpoint / "training_state.json").write_text('{"global_step": 20}')
        (checkpoint / "README.md").write_text("Rank zero checkpoint notes")
        for index in range(6):
            Image.new("RGB", (2, 2)).save(checkpoint / "assets" / f"sample-{index}.png")
        config_dir = worker_root / "node-0"
        config_dir.mkdir()
        (config_dir / "config.json").write_text(json.dumps({"output_dir": str(worker_output)}))
        agent = WorkerAgent(WorkerConfig(self.base_url, token, "Checkpoint Lead", persistent=True))

        async def respond(line):
            await agent._handle_sse_line(line)
            await asyncio.gather(*agent._response_tasks)

        def serve(stream, finish=None):
            handled = 0
            for line in stream.iter_lines(decode_unicode=True):
                if not line.startswith("data: "):
                    continue
                event_type = json.loads(line[6:]).get("type")
                if event_type not in {"job_checkpoints", "job_checkpoint_gallery"}:
                    continue
                asyncio.run(respond(line))
                if event_type == "job_checkpoints":
                    handled += 1
                if (finish is None and handled == 2) or (finish is not None and finish.is_set()):
                    return

        def scenario(driver, _browser):
            wait = WebDriverWait(driver, 15)
            grid = (By.CSS_SELECTOR, "#checkpoints-tab-content .checkpoint-grid")
            card = (By.CSS_SELECTOR, "#checkpoints-tab-content .checkpoint-card")
            refresh = (By.CSS_SELECTOR, "#checkpoints-tab-content button.btn-outline-primary")
            params = {"worker_id": worker_id, "checkpoint_browsing": "true", "checkpoint_gallery": "true"}
            headers = {"X-Worker-Token": token}
            with (
                patch.object(agent, "_job_directory", return_value=config_dir) as job_directory,
                requests.get(
                    f"{self.base_url}/api/workers/stream", params=params, headers=headers, stream=True, timeout=(5, 20)
                ) as stream,
                ThreadPoolExecutor(max_workers=1) as executor,
            ):
                stream.raise_for_status()
                server = executor.submit(serve, stream)
                driver.get(f"{self.base_url}/web/trainer#checkpoints")
                wait.until(EC.presence_of_element_located((By.ID, "checkpoints-tab-content")))
                self.dismiss_onboarding(driver)
                wait.until(
                    EC.element_to_be_clickable((By.CSS_SELECTOR, "#checkpoints-tab-content .hero-dismiss-btn"))
                ).click()
                remote_card = wait.until(EC.element_to_be_clickable(card))
                wait.until(EC.text_to_be_present_in_element(grid, "Step 20"))
                self.assertNotIn("Step 10", driver.find_element(*grid).text)
                self.assertEqual(driver.find_elements(By.ID, "worker-checkpoints"), [])
                self.assertIn("VALID", remote_card.text.upper())
                image = remote_card.find_element(By.CSS_SELECTOR, ".checkpoint-preview-image img")
                self.assertTrue(image.get_dom_attribute("src").startswith("data:image/png;base64,"))
                remote_card.find_element(By.CSS_SELECTOR, ".checkpoint-title").click()
                details = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".checkpoint-details")))
                self.assertIn("adapter_model.safetensors", details.text)
                notes = details.find_element(By.CSS_SELECTOR, "#checkpointNotesCollapse .readme-content")
                self.assertIn("Rank zero checkpoint notes", notes.get_property("textContent"))
                driver.find_element(By.ID, "checkpoint-tab-inference").click()
                wait.until(
                    EC.text_to_be_present_in_element(
                        (By.ID, "checkpoint-panel-inference"), "requires checkpoints on this server"
                    )
                )
                self.assertFalse(driver.find_element(By.ID, "inference-steps").is_displayed())
                driver.find_element(By.ID, "checkpoint-tab-checkpoints").click()
                media = (By.CSS_SELECTOR, ".checkpoint-gallery .gallery-item")
                more = (By.CSS_SELECTOR, '[data-testid="checkpoint-load-more-media"]')
                wait.until(lambda d: len(d.find_elements(*media)) == 4)
                more_button = wait.until(EC.element_to_be_clickable(more))
                driver.execute_script("arguments[0].scrollIntoView({ block: 'center' });", more_button)
                more_button.click()
                wait.until(lambda d: len(d.find_elements(*media)) == 6)
                self.assertIn("sample-5.png", details.text)
                self.assertFalse(driver.find_element(*more).is_displayed())

                (worker_output / "checkpoint-40").mkdir()
                refresh_button = wait.until(EC.element_to_be_clickable(refresh))
                driver.execute_script("arguments[0].scrollIntoView({ block: 'center' });", refresh_button)
                refresh_button.click()
                wait.until(EC.text_to_be_present_in_element(grid, "Step 40"))
                server.result(timeout=5)
                self.assertTrue(all(call.args == (job_id, 0) for call in job_directory.call_args_list))

            wait.until(EC.element_to_be_clickable(refresh)).click()
            alert = (By.CSS_SELECTOR, "#checkpoints-tab-content .alert-warning[role='alert']")
            wait.until(EC.text_to_be_present_in_element(alert, "disconnected"))
            self.assertFalse(driver.find_element(*grid).is_displayed())

            driver.execute_async_script(
                "const done = arguments[0]; Alpine.store('trainer').switchEnvironment('default').then(done);"
            )
            wait.until(EC.text_to_be_present_in_element(grid, "Step 10"))
            driver.find_element(By.ID, "checkpoint-tab-inference").click()
            wait.until(EC.visibility_of_element_located((By.ID, "inference-steps")))

            finish = Event()
            with (
                patch.object(agent, "_job_directory", return_value=config_dir),
                requests.get(
                    f"{self.base_url}/api/workers/stream", params=params, headers=headers, stream=True, timeout=(5, 20)
                ) as stream,
                ThreadPoolExecutor(max_workers=1) as executor,
            ):
                stream.raise_for_status()
                server = executor.submit(serve, stream, finish)
                try:
                    self.assertTrue(
                        driver.execute_async_script(
                            "const done = arguments[0]; Alpine.store('trainer').switchEnvironment('remote-training').then(done);"
                        )
                    )
                    driver.get(f"{self.base_url}/web/trainer#basic")
                    self.dismiss_onboarding(driver)
                    easy = (By.CSS_SELECTOR, '[data-testid="easy-resume-checkpoint"]')
                    full = (By.ID, "resume_from_checkpoint")
                    for locator in (easy, full):
                        wait.until(
                            lambda d: d.find_element(*locator).find_elements(By.CSS_SELECTOR, '[value="checkpoint-40"]')
                        )
                        self.assertEqual(
                            driver.find_element(*locator).find_elements(By.CSS_SELECTOR, '[value="checkpoint-10"]'), []
                        )
                    wait.until(EC.element_to_be_clickable(easy))
                    driver.execute_script(
                        """
                        const select = arguments[0];
                        select.value = 'checkpoint-40';
                        select.dispatchEvent(new Event('change', { bubbles: true }));
                        """,
                        driver.find_element(*easy),
                    )
                    wait.until(lambda d: d.find_element(*full).get_property("value") == "checkpoint-40")
                    self.assertTrue(driver.execute_script("return Alpine.store('trainer').formDirty"))
                finally:
                    finish.set()
                    requests.get(
                        f"{self.base_url}/api/checkpoints/for-resume", params={"environment": "remote-training"}, timeout=12
                    ).raise_for_status()
                    server.result(timeout=5)

            driver.refresh()
            self.dismiss_onboarding(driver)
            status = (By.CSS_SELECTOR, '[data-testid="easy-resume-checkpoint"] + [role="status"]')
            wait.until(EC.text_to_be_present_in_element(status, "disconnected"))
            full_status = (By.CSS_SELECTOR, "[data-checkpoint-list-status]")
            self.assertIn("disconnected", driver.find_element(*full_status).get_property("textContent"))
            self.assertEqual(driver.find_element(*easy).find_elements(By.CSS_SELECTOR, '[value="checkpoint-10"]'), [])

        self.for_each_browser("remote-worker-checkpoints", scenario)


class LocalCheckpointGalleryTestCase(WebUITestCase):
    MAX_BROWSERS = 1

    def test_pages_validation_images_and_ignores_a_previous_checkpoint_response(self):
        output = self.home_path / "gallery-output"
        first = output / "checkpoint-10" / "assets"
        first.mkdir(parents=True)
        (output / "checkpoint-20").mkdir()
        for index in range(6):
            Image.new("RGB", (2, 2)).save(first / f"sample-{index}.png")
        env = self.config_dir / "gallery" / "config.json"
        env.parent.mkdir()
        config = json.loads((self.config_dir / "default" / "config.json").read_text())
        config["--output_dir"] = str(output)
        env.write_text(json.dumps(config))
        self.seed_defaults(active_config="gallery", output_dir=str(output))

        def scenario(driver, _browser):
            wait = WebDriverWait(driver, 15)
            driver.get(f"{self.base_url}/web/trainer#checkpoints")
            self.dismiss_onboarding(driver)
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "#checkpoints-tab-content .hero-dismiss-btn"))).click()
            titles = (By.CSS_SELECTOR, ".checkpoint-title")

            def select_step(step):
                title = wait.until(
                    lambda d: next((el for el in d.find_elements(*titles) if el.text == f"Step {step}"), None)
                )
                driver.execute_script("arguments[0].scrollIntoView({ block: 'center' });", title)
                title.click()

            driver.execute_script(
                """
                const fetch = ApiClient.fetch.bind(ApiClient);
                ApiClient.fetch = (url, opts) => {
                    if (url.startsWith('/api/checkpoints/checkpoint-10/assets?')) {
                        return new Promise(resolve => {
                            window.releaseGalleryResponse = () => {
                                ApiClient.fetch = fetch;
                                return fetch(url).then(resolve);
                            };
                        });
                    }
                    return fetch(url, opts);
                };
                """
            )
            preview = wait.until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, '[aria-label="Open validation gallery for step 10"]'))
            )
            driver.execute_script("arguments[0].scrollIntoView({ block: 'center' });", preview)
            preview.click()
            wait.until(lambda d: d.execute_script("return !!window.releaseGalleryResponse"))
            gallery = (By.CSS_SELECTOR, '[aria-labelledby="checkpoint-gallery-heading"]')
            wait.until(EC.text_to_be_present_in_element(gallery, "Loading validation media"))
            select_step(20)
            wait.until(EC.text_to_be_present_in_element(gallery, "No validation media"))
            driver.execute_async_script("window.releaseGalleryResponse().then(arguments[0]);")
            media = (By.CSS_SELECTOR, ".checkpoint-gallery .gallery-item")
            self.assertEqual(driver.find_elements(*media), [])
            self.assertIn("No validation media", driver.find_element(*gallery).text)

            driver.execute_script(
                """
                const fetch = ApiClient.fetch.bind(ApiClient);
                ApiClient.fetch = (url, opts) => {
                    if (url.startsWith('/api/checkpoints/checkpoint-10/assets?')) {
                        ApiClient.fetch = fetch;
                        return Promise.resolve(new Response(
                            JSON.stringify({detail: 'Update the lead worker agent to open the full checkpoint gallery.'}),
                            {status: 409}
                        ));
                    }
                    return fetch(url, opts);
                };
                """
            )
            select_step(10)
            wait.until(EC.text_to_be_present_in_element(gallery, "Showing available previews."))
            self.assertEqual(len(driver.find_elements(*media)), 4)
            more = (By.CSS_SELECTOR, '[data-testid="checkpoint-load-more-media"]')
            retry = wait.until(EC.element_to_be_clickable(more))
            self.assertEqual(retry.text, "Retry")
            driver.execute_script("arguments[0].scrollIntoView({ block: 'center' });", retry)
            retry.click()
            wait.until(EC.text_to_be_present_in_element(more, "Load more validation media"))
            self.assertEqual(len(driver.find_elements(*media)), 4)
            fourth = driver.find_element(By.CSS_SELECTOR, '[aria-label="Open sample-3.png"]')
            driver.execute_script("arguments[0].scrollIntoView({ block: 'center' });", fourth)
            fourth.click()
            counter = (By.CSS_SELECTOR, "#checkpoint-lightbox .lightbox-counter")
            wait.until(EC.text_to_be_present_in_element(counter, "4 / 4+"))
            next_media = (By.CSS_SELECTOR, '[aria-label="Next media"]')
            wait.until(EC.element_to_be_clickable(next_media)).click()
            wait.until(EC.text_to_be_present_in_element(counter, "5 / 6"))
            wait.until(EC.element_to_be_clickable(next_media)).click()
            wait.until(EC.text_to_be_present_in_element(counter, "6 / 6"))
            self.assertEqual(len(driver.find_elements(*media)), 6)
            image = driver.find_element(By.CSS_SELECTOR, "#checkpoint-lightbox img")
            self.assertEqual(image.get_dom_attribute("alt"), "sample-5.png")
            width = driver.execute_async_script(
                """
                const [image, done] = arguments;
                fetch(image.src)
                    .then(response => response.blob())
                    .then(createImageBitmap)
                    .then(bitmap => done(bitmap.width))
                    .catch(error => done(String(error)));
                """,
                image,
            )
            self.assertEqual(width, 2)
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, '[aria-label="Close gallery viewer"]'))).click()
            wait.until(EC.invisibility_of_element_located((By.ID, "checkpoint-lightbox")))

        self.for_each_browser("local-checkpoint-validation-gallery", scenario)


class PageTabsTestCase(WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    MAX_BROWSERS = 1

    def test_page_tabs_match_checkpoints_and_navigate_enabled_panels(self):
        self.with_sample_environment()

        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/health")
            driver.execute_script(
                """
                localStorage.setItem('storage_hero_dismissed', 'true');
                localStorage.setItem('st_environments_hints', JSON.stringify({hero_dismissed: true}));
                """
            )
            wait = WebDriverWait(driver, 15)
            reference = {}
            for page in ("checkpoints", "datasets", "environments", "cloud", "agents", "storage", "metrics"):
                driver.set_window_size(1440, 1000)
                driver.get(f"{self.base_url}/web/trainer#{page}")
                selector = f'#{page}-tab-content [role="tablist"]'
                active = (By.CSS_SELECTOR, f'{selector} [role="tab"][aria-selected="true"]')
                selected = wait.until(EC.visibility_of_element_located(active))
                self.dismiss_onboarding(driver)
                row = driver.find_element(By.CSS_SELECTOR, selector)
                tabs = row.find_elements(By.CSS_SELECTOR, '[role="tab"]:not(:disabled, [aria-disabled="true"])')
                self.assertGreaterEqual(len(tabs), 2, page)
                self.assertEqual([tab for tab in tabs if tab.get_attribute("tabindex") == "0"], [selected], page)
                for width in (1440, 390):
                    driver.set_window_size(width, 900)
                    self.assertTrue(
                        driver.execute_script("return arguments[0].getBoundingClientRect().right <= window.innerWidth", row),
                        (page, width),
                    )
                    styles = driver.execute_script(
                        """
                        const [row, tab] = arguments;
                        const initial = document.body.dataset.theme;
                        const styles = ['dark', 'light', 'tron'].map(theme => {
                            window.applyTheme(theme);
                            row.getAnimations({subtree: true}).forEach(animation => animation.finish());
                            const style = getComputedStyle(tab);
                            const bar = getComputedStyle(tab, '::after');
                            return [style.color, style.backgroundColor, style.padding, style.font, style.borderRadius,
                                    style.borderTop, style.boxShadow, bar.backgroundColor, bar.height, getComputedStyle(row).borderBottom];
                        });
                        window.applyTheme(initial);
                        return styles;
                        """,
                        row,
                        selected,
                    )
                    if page == "checkpoints":
                        reference[width] = styles
                    self.assertEqual(styles, reference[width], (page, width))

                selected.send_keys(Keys.END)
                wait.until(lambda d: d.find_element(*active) == tabs[-1])
                self.assertEqual(driver.switch_to.active_element, tabs[-1], page)
                panel = wait.until(EC.visibility_of_element_located((By.ID, tabs[-1].get_attribute("aria-controls"))))
                self.assertEqual(panel.get_attribute("aria-labelledby"), tabs[-1].get_attribute("id"), page)
                tabs[-1].send_keys(Keys.ARROW_RIGHT)
                wait.until(lambda d: d.find_element(*active) == tabs[0])
                self.assertEqual(driver.switch_to.active_element, tabs[0], page)
                if page == "environments":
                    tabs[0].send_keys(Keys.ARROW_RIGHT)
                    new_filter = (By.CSS_SELECTOR, '#environment-panel-filters [title="New Filter"]')
                    wait.until(EC.element_to_be_clickable(new_filter)).click()
                    name = (By.CSS_SELECTOR, '[x-model="filterEditor.name"]')
                    wait.until(EC.visibility_of_element_located(name)).send_keys(Keys.ESCAPE)
                    wait.until(EC.invisibility_of_element_located(name))

        self.for_each_browser("page-tabs", scenario)


class CheckpointToolsTestCase(WebUITestCase):
    MAX_BROWSERS = 1

    def test_browse_outputs_and_calculate_usage_for_the_active_environment(self):
        self.with_sample_environment()
        output = self.home_path / "training-output"
        (output / "checkpoint-42").mkdir(parents=True)
        config = self.config_dir / "test-config" / "config.json"
        config.write_text(json.dumps({**json.loads(config.read_text()), "--output_dir": str(output)}))
        bucket = self.home_path / "checkpoint-tool-uploads" / "returned job"
        bucket.mkdir(parents=True)
        defaults = self.state_dir / "defaults.json"
        defaults.write_text(json.dumps({**json.loads(defaults.read_text()), "cloud_outputs_dir": str(bucket.parent)}))
        (bucket / "adapter.safetensors").write_bytes(b"adapter")

        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#checkpoints")
            wait = WebDriverWait(driver, 15)
            inventory = wait.until(EC.visibility_of_element_located((By.ID, "checkpoint-panel-checkpoints")))
            wait.until(lambda d: d.execute_script("return Alpine.store('trainer').onboardingSteps.length > 0"))
            self.dismiss_onboarding(driver)
            tabs = driver.find_elements(By.CSS_SELECTOR, "[aria-label='Checkpoint tools'] [role='tab']")
            self.assertEqual([tab.text for tab in tabs], ["Checkpoints", "Cleanup", "Usage calculator", "Inference"])
            wait.until(lambda _: "Step 42" in inventory.text and bucket.name in inventory.text)
            self.assertTrue(inventory.find_element(By.LINK_TEXT, "Browse").get_attribute("href").endswith("/returned%20job"))
            (bucket / "sample.png").write_bytes(b"sample")
            refresh = inventory.find_element(By.XPATH, ".//button[normalize-space()='Refresh']")
            driver.execute_script("arguments[0].scrollIntoView({block:'center'});", refresh)
            refresh.click()
            wait.until(lambda _: "2 files" in inventory.text)

            tabs[0].send_keys(Keys.ARROW_RIGHT)
            wait.until(EC.visibility_of_element_located((By.ID, "retention-limit")))
            self.assertFalse(inventory.is_displayed())
            tabs[1].send_keys(Keys.ARROW_RIGHT)
            usage = wait.until(EC.visibility_of_element_located((By.ID, "checkpoint-panel-usage")))
            self.assertEqual(tabs[2].get_attribute("aria-selected"), "true")
            chart = (By.CSS_SELECTOR, "#checkpoint-panel-usage .disk-preview")
            wait.until(EC.text_to_be_present_in_element(chart, "test-config"))
            for key, value in (("model_gb", "12"), ("trainable_millions", "10"), ("extra_gb", "3")):
                usage.find_element(By.ID, f"checkpoint-disk-{key}").send_keys(value)
            self.assertFalse(driver.find_elements(*chart))
            usage.find_element(By.CSS_SELECTOR, "button[type=submit]").click()
            wait.until(EC.text_to_be_present_in_element(chart, "12 GB"))
            breakdown = usage.find_element(By.CSS_SELECTOR, ".disk-preview__legend").text
            self.assertIn("Extra disk", breakdown)
            self.assertIn("3 GB", breakdown)
            self.assertNotIn("Container image", breakdown)
            self.assertTrue(usage.find_element(By.ID, "checkpoint-disk-model_gb").is_enabled())
            self.assertFalse(driver.execute_script("return Alpine.store('trainer').formDirty"))
            self.assertEqual(
                driver.execute_script(
                    "const trainer = Alpine.store('trainer'); trainer.captureFormValues();"
                    "return Object.keys(trainer.formValueStore).filter(k => /^(--)?(model_gb|trainable_millions|extra_gb)$/.test(k));"
                ),
                [],
            )
            tabs[2].send_keys(Keys.END)
            wait.until(EC.visibility_of_element_located((By.ID, "checkpoint-panel-inference")))
            tabs[3].send_keys(Keys.HOME)
            wait.until(EC.visibility_of(inventory))
            tabs[2].click()
            self.assertEqual(usage.find_element(By.ID, "checkpoint-disk-extra_gb").get_property("value"), "3")

        self.for_each_browser("checkpoint-tools", scenario)


class CheckpointInferenceFlowTestCase(_TrainerPageMixin, WebUITestCase):
    MAX_BROWSERS = 1

    def test_run_inference_and_manage_history(self) -> None:
        output_dir = self.home_path / "inference-output"
        (output_dir / "checkpoint-100").mkdir(parents=True)
        history_media = output_dir / "inference" / "session-one" / "checkpoint-100" / "sample.png"
        history_media.parent.mkdir(parents=True)
        history_media.write_bytes(b"generated image")
        history_sidecar = history_media.with_suffix(".png.json")
        history_sidecar.write_text(
            json.dumps(
                {
                    "session_id": "session-one",
                    "checkpoint": "checkpoint-100",
                    "filename": "sample.png",
                    "prompt": "history prompt",
                    "seed": 42,
                    "media_type": "image",
                    "created_at": "2026-01-01T00:00:00+00:00",
                }
            ),
            encoding="utf-8",
        )
        env_dir = self.config_dir / "inference-env"
        env_dir.mkdir(parents=True, exist_ok=True)
        (env_dir / "config.json").write_text(
            json.dumps(
                {
                    "--model_family": "flux",
                    "--model_type": "lora",
                    "--model_flavour": "libreflux",
                    "--pretrained_model_name_or_path": "jimmycarter/LibreFlux-SimpleTuner",
                    "--output_dir": str(output_dir),
                    "--data_backend_config": str(env_dir / "multidatabackend.json"),
                    "--validation_prompt": "a configured validation prompt",
                    "--validation_num_inference_steps": 18,
                    "--validation_guidance": 3.5,
                    "--validation_resolution": "512,768x512",
                    "--validation_multigpu": "batch-parallel",
                    "--context_parallel_size": 2,
                    "--report_to": "none",
                }
            ),
            encoding="utf-8",
        )
        (env_dir / "multidatabackend.json").write_text("[]", encoding="utf-8")
        self.seed_defaults(active_config="inference-env", output_dir=str(output_dir))

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            driver.find_element(By.CSS_SELECTOR, ".tab-btn[data-tab='checkpoints']").click()

            WebDriverWait(driver, 15).until(EC.presence_of_element_located((By.ID, "checkpoints-tab-content")))
            inference_tab = driver.find_element(By.ID, "checkpoint-tab-inference")
            inference_tab.click()
            checkbox = WebDriverWait(driver, 15).until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, ".inference-checkpoint-row input"))
            )
            checkbox.click()
            driver.find_element(By.ID, "checkpoint-tab-checkpoints").click()
            inference_tab.click()
            self.assertTrue(checkbox.is_selected())

            state = driver.execute_script(
                "const comp = Alpine.$data(document.getElementById('checkpoints-tab-content'));"
                "return { selection: comp.inferenceSelection.slice(), selected: comp.selectedCheckpoint };"
            )
            self.assertEqual(state["selection"], ["checkpoint-100"])
            self.assertIsNone(state["selected"])

            panel = driver.find_element(By.ID, "checkpoint-panel-inference")
            self.assertIn("checkpoint-100", panel.text)
            keep_loaded = panel.find_element(By.ID, "inference-keep-loaded")
            self.assertTrue(keep_loaded.is_enabled())
            streaming_preview = panel.find_element(By.ID, "inference-streaming-preview")
            self.assertGreater(streaming_preview.rect["y"], keep_loaded.rect["y"])
            streaming_preview.click()
            self.assertTrue(streaming_preview.is_selected())
            WebDriverWait(driver, 5).until(
                lambda _driver: requests.get(
                    f"{self.base_url}/api/webui/ui-state/checkpoint-inference",
                    timeout=5,
                ).json()["streaming_preview"]
            )
            streaming_preview.click()
            self.assertFalse(streaming_preview.is_selected())
            WebDriverWait(driver, 5).until(
                lambda _driver: not requests.get(
                    f"{self.base_url}/api/webui/ui-state/checkpoint-inference",
                    timeout=5,
                ).json()["streaming_preview"]
            )
            keep_loaded.click()
            self.assertTrue(keep_loaded.is_selected())
            WebDriverWait(driver, 5).until(
                lambda _driver: requests.get(
                    f"{self.base_url}/api/webui/ui-state/checkpoint-inference",
                    timeout=5,
                ).json()["keep_loaded"]
            )
            streaming_preview.click()
            WebDriverWait(driver, 5).until(
                lambda _driver: all(
                    requests.get(
                        f"{self.base_url}/api/webui/ui-state/checkpoint-inference",
                        timeout=5,
                    ).json()[setting]
                    for setting in ("keep_loaded", "streaming_preview")
                )
            )
            configured_prompt = panel.find_element(By.ID, "inference-configured-prompt")
            WebDriverWait(driver, 10).until(lambda _driver: configured_prompt.is_selected())
            configured_label = panel.find_element(By.CSS_SELECTOR, "label[for='inference-configured-prompt']")
            configured_preview = panel.find_element(By.CSS_SELECTOR, ".inference-source-preview")
            self.assertEqual(configured_preview.tag_name, "pre")
            self.assertEqual(configured_preview.text, "a configured validation prompt")
            self.assertGreater(configured_preview.rect["y"], configured_label.rect["y"])
            WebDriverWait(driver, 5).until(
                lambda _driver: panel.find_element(By.ID, "inference-steps").get_attribute("value") == "18"
            )
            self.assertEqual(panel.find_element(By.ID, "inference-guidance").get_attribute("value"), "3.5")
            self.assertEqual(
                panel.find_element(By.ID, "inference-resolution").get_attribute("value"),
                "512,768x512",
            )
            multigpu_warning = WebDriverWait(driver, 5).until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, ".inference-multigpu-warning"))
            )
            self.assertIn("batch parallel and context parallel validation modes", multigpu_warning.text)
            panel_body = panel.find_element(By.CSS_SELECTOR, ".card-body")
            self.assertGreaterEqual(multigpu_warning.rect["y"], panel_body.rect["y"] + panel_body.rect["height"] - 1)
            filename_format = Select(panel.find_element(By.ID, "inference-filename-style"))
            self.assertEqual(filename_format.first_selected_option.get_attribute("value"), "descriptive")
            filename_format.select_by_value("prompt")
            WebDriverWait(driver, 5).until(
                lambda _driver: requests.get(
                    f"{self.base_url}/api/webui/ui-state/checkpoint-inference",
                    timeout=5,
                ).json()["filename_style"]
                == "prompt"
            )
            driver.execute_script(
                """
                const fetch = window.fetch;
                window.trainingBusy = true;
                window.fetch = (url, ...args) => {
                    if (String(url).includes('/inference/active?')) {
                        return Promise.resolve(Response.json({session: null,
                            workers: [{worker_id: 'gpu-one', name: 'Spare GPU'}],
                            local_start_blocker: window.trainingBusy ? 'Local training is using the accelerator.' : null}));
                    }
                    if (String(url).includes('/inference/worker-check?')) {
                        return Promise.resolve(Response.json({repo: 'test/model', access: 'cached', gbps: 0.5}));
                    }
                    if (String(url).endsWith('/inference/start')) {
                        window.inferenceRequest = JSON.parse(args[0].body);
                        return Promise.resolve(Response.json({detail: 'Conflicting session'}, {status: 409}));
                    }
                    return fetch(url, ...args);
                };
                window.dispatchEvent(new CustomEvent('training-status', {detail: {status: 'running'}}));
                """
            )
            wait = WebDriverWait(driver, 5)
            run = panel.find_element(By.CSS_SELECTOR, ".card-footer .btn-primary")
            notice = panel.find_element(By.ID, "inference-notice")
            wait.until(lambda _: "Local training" in notice.text)
            self.assertFalse(run.is_enabled())
            destination = Select(panel.find_element(By.ID, "inference-destination"))
            destination.select_by_value("gpu-one")
            wait.until(lambda _: "500.0 Mbps" in panel.text)
            self.assertFalse(keep_loaded.is_displayed())
            wait.until(EC.element_to_be_clickable(run))
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", run)
            run.click()
            wait.until(lambda _: "Conflicting session" in notice.text)
            payload = driver.execute_script("return window.inferenceRequest")
            self.assertEqual(payload["worker_id"], "gpu-one")
            self.assertFalse(payload["keep_loaded"] or payload["streaming_preview"])
            destination.select_by_value("")
            wait.until(lambda _: "Local training" in notice.text)
            self.assertTrue(keep_loaded.is_selected() and streaming_preview.is_selected())
            driver.execute_script(
                "window.trainingBusy = false;"
                "window.dispatchEvent(new CustomEvent('training-status', {detail: {status: 'completed'}}));"
            )
            wait.until(EC.element_to_be_clickable(run))
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", run)
            run.click()
            wait.until(lambda _: "Conflicting session" in notice.text)
            self.assertTrue(run.is_enabled())
            driver.execute_script(
                "const comp = Alpine.$data(document.getElementById('checkpoints-tab-content'));"
                "comp.inference.error = null;"
                "comp.inference.session = {"
                "  session_id: 'session-one', status: 'running', streaming_preview: false,"
                "  completed_prompts: 1, total_prompts: 2,"
                "  latest_output: {"
                "    media_type: 'image', streaming: false, checkpoint: 'checkpoint-100',"
                "    prompt: 'latest completed prompt', created_at: '2026-01-01T00:00:00Z',"
                "    media_url: 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw=='"
                "  }"
                "};"
            )
            current_output = WebDriverWait(driver, 5).until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, ".inference-current-output"))
            )
            self.assertIn("latest completed prompt", current_output.text)

            for width, height in (
                (1440, 1000),
                (390, 844),
            ):
                driver.set_window_size(width, height)
                WebDriverWait(driver, 5).until(lambda _driver: panel.is_displayed())
                bounds = driver.execute_script(
                    "const rect = arguments[0].getBoundingClientRect();"
                    "return {left: rect.left, right: rect.right, viewport: window.innerWidth};",
                    panel,
                )
                self.assertGreaterEqual(bounds["left"], -1)
                self.assertLessEqual(bounds["right"], bounds["viewport"] + 1)
                output_bounds = driver.execute_script(
                    "const root = document.querySelector('.inference-current-output').getBoundingClientRect();"
                    "const media = document.querySelector('.inference-current-output-media').getBoundingClientRect();"
                    "const details = document.querySelector('.inference-current-output-details').getBoundingClientRect();"
                    "return {"
                    "  rootLeft: root.left, rootRight: root.right, mediaLeft: media.left, mediaRight: media.right,"
                    "  mediaBottom: media.bottom, detailsLeft: details.left, detailsRight: details.right,"
                    "  detailsTop: details.top, width: window.innerWidth"
                    "};"
                )
                self.assertGreaterEqual(output_bounds["mediaLeft"], output_bounds["rootLeft"] - 1)
                self.assertLessEqual(output_bounds["detailsRight"], output_bounds["rootRight"] + 1)
                if width <= 991:
                    self.assertGreaterEqual(output_bounds["detailsTop"], output_bounds["mediaBottom"] - 1)
                else:
                    self.assertGreaterEqual(output_bounds["detailsLeft"], output_bounds["mediaRight"] - 1)

            driver.set_window_size(1440, 1000)
            trainer_page.navigate_to_trainer()
            WebDriverWait(driver, 15).until(
                lambda _driver: driver.execute_script(
                    "const store = window.Alpine?.store?.('trainer');"
                    "return Array.isArray(store?.onboardingSteps) && store.onboardingSteps.length > 0;"
                )
            )
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_basic_tab()
            driver.find_element(By.CSS_SELECTOR, ".tab-btn[data-tab='checkpoints']").click()
            trainer_page.wait_for_tab("checkpoints")
            driver.find_element(By.ID, "checkpoint-tab-inference").click()
            restored_format = WebDriverWait(driver, 15).until(
                EC.presence_of_element_located((By.ID, "inference-filename-style"))
            )
            WebDriverWait(driver, 5).until(
                lambda _driver: Select(restored_format).first_selected_option.get_attribute("value") == "prompt"
                and driver.find_element(By.ID, "inference-keep-loaded").is_selected()
                and driver.find_element(By.ID, "inference-streaming-preview").is_selected()
            )

            history_button = driver.find_element(By.XPATH, "//button[normalize-space()='Inference history']")
            driver.execute_script("arguments[0].scrollIntoView({ block: 'center' });", history_button)
            history_button.click()
            history_checkbox = WebDriverWait(driver, 10).until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, ".inference-history-select input"))
            )
            history_checkbox.click()
            delete_control = (By.CSS_SELECTOR, "button[title='Delete selected generations']")
            WebDriverWait(driver, 5).until(EC.text_to_be_present_in_element(delete_control, "Delete (1)"))
            delete_button = WebDriverWait(driver, 5).until(EC.element_to_be_clickable(delete_control))
            driver.execute_script("window.confirm = () => true;")
            delete_button.click()
            WebDriverWait(driver, 10).until(lambda _driver: not history_media.exists())
            self.assertFalse(history_sidecar.exists())
            WebDriverWait(driver, 5).until(
                lambda _driver: driver.execute_script(
                    "const comp = Alpine.$data(document.getElementById('checkpoints-tab-content'));"
                    "return comp.inference.historyTotal === 0 && comp.inference.historySelection.length === 0;"
                )
            )

        self.for_each_browser("test_run_inference_and_manage_history", scenario)


class RemoteWorkerSystemMetricsTestCase(_TrainingWorkerFixture, WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    MAX_BROWSERS = 1

    def test_switching_gpus_redraws_both_canvases(self):
        job_id = "gpu-chart-switching"
        self.register_job(job_id, "Multi-GPU worker", "L40S")
        readings = {}
        for index, vram_percent in enumerate((35, 82, 95)):
            readings.update(
                {
                    f"system/gpu/{index}/memory_percent": vram_percent,
                    f"system/gpu/{index}/temperature_celsius": 49 + index,
                    f"system/gpu/{index}/fan_speed_percent": 25 + index * 5,
                }
            )
        requests.post(
            f"{self.base_url}/api/workers/heartbeat",
            headers={"X-Worker-Token": f"{job_id}-token"},
            json={
                "worker_id": f"worker-{job_id}",
                "current_job_id": job_id,
                "status": "busy",
                "system_metrics": readings,
            },
            timeout=10,
        ).raise_for_status()

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#metrics")
            wait = WebDriverWait(driver, 20)
            root = "#metrics-tab-content"
            wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, root)))
            self.dismiss_onboarding(driver)
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[data-testid='system-metrics-tab']"))).click()
            driver.execute_script("Alpine.$data(document.querySelector('.dashboard-wrapper')).eventDockCollapsed = true;")
            machine = wait.until(EC.element_to_be_clickable((By.ID, "gpu-metrics-source")))
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", machine)
            Select(machine).select_by_value(f"worker-{job_id}")
            tabs = (By.CSS_SELECTOR, f"{root} .gpu-tab")
            wait.until(lambda d: len(d.find_elements(*tabs)) == 3)

            vram_colors = [(16, 185, 129), (245, 158, 11), (239, 68, 68)]
            for index in (0, 1, 0, 2, 1, 2, 0):
                button = driver.find_elements(*tabs)[index]
                driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", button)
                button.click()
                wait.until(
                    lambda d: d.execute_script(
                        """
                        const card = document.querySelector('#metrics-tab-content .gpu-card');
                        if (card?.querySelector('.gpu-id-badge')?.textContent.trim() !== 'GPU ' + arguments[0]) {
                            return false;
                        }
                        function hasColor(selector, color) {
                            const canvas = card.querySelector(selector);
                            const pixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
                            for (let offset = 0; offset < pixels.length; offset += 4) {
                                if (pixels[offset] === color[0] && pixels[offset + 1] === color[1]
                                    && pixels[offset + 2] === color[2] && pixels[offset + 3] > 240) return true;
                            }
                            return false;
                        }
                        return hasColor('.vram-pie-wrapper canvas', arguments[1])
                            && hasColor('.history-chart-container canvas', [239, 68, 68])
                            && hasColor('.history-chart-container canvas', [6, 182, 212]);
                        """,
                        index,
                        vram_colors[index],
                    ),
                    f"GPU {index} did not draw its VRAM ring and history lines",
                )

        self.for_each_browser("gpu_switching_charts", scenario)

    def test_workers_with_gpu_zero_keep_separate_history(self):
        workers = (("gpu-first", "First GPU worker", 47), ("gpu-second", "Second GPU worker", 71))
        for job_id, worker, temperature in workers:
            self.register_job(job_id, worker, "L40S")
            requests.post(
                f"{self.base_url}/api/workers/heartbeat",
                headers={"X-Worker-Token": f"{job_id}-token"},
                json={
                    "worker_id": f"worker-{job_id}",
                    "current_job_id": job_id,
                    "status": "busy",
                    "system_metrics": {"system/cpu_percent": 25, "system/gpu/0/temperature_celsius": temperature},
                },
                timeout=10,
            ).raise_for_status()

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#metrics")
            wait = WebDriverWait(driver, 20)
            wait.until(EC.presence_of_element_located((By.ID, "metrics-tab-content")))
            self.dismiss_onboarding(driver)
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[data-testid='system-metrics-tab']"))).click()
            driver.execute_script("Alpine.$data(document.querySelector('.dashboard-wrapper')).eventDockCollapsed = true;")
            source = (By.ID, "gpu-metrics-source")
            for job_id, _, temperature in (*workers, workers[0]):
                select = wait.until(EC.element_to_be_clickable(source))
                driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", select)
                worker_id = f"worker-{job_id}"
                Select(select).select_by_value(worker_id)
                wait.until(
                    lambda d: d.execute_script(
                        "const comp = Alpine.$data(document.getElementById('metrics-tab-content'));"
                        "return comp.gpuHealthWorkerId === arguments[0] && "
                        "comp.gpuHealth[0]?.temperature_celsius === arguments[1];",
                        worker_id,
                        temperature,
                    )
                )
                self.assertIn(f"{temperature}°C", driver.find_element(By.CSS_SELECTOR, ".temp-display").text)
            history = driver.execute_script(
                "return Alpine.$data(document.getElementById('metrics-tab-content')).gpuHistory;"
            )
            self.assertEqual([point["temperature"] for point in history["worker-gpu-first:0"]], [47])
            self.assertEqual([point["temperature"] for point in history["worker-gpu-second:0"]], [71])

        self.for_each_browser("worker_system_metrics", scenario)


class MetricsGpuHealthDashboardTestCase(_TrainerPageMixin, WebUITestCase):
    """Test GPU health dashboard toggles."""

    MAX_BROWSERS = 1

    def test_gpu_history_toggle_series(self) -> None:
        self.with_sample_environment()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_metrics_tab()
            trainer_page.wait_for_tab("metrics")

            system_tab = WebDriverWait(driver, 10).until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, "[data-testid='system-metrics-tab']"))
            )
            system_tab.click()
            driver.execute_script(
                "const comp = Alpine.$data(document.getElementById('metrics-tab-content')); comp.heroDismissed = true;"
                "const root = Alpine.$data(document.querySelector('.dashboard-wrapper')); root.eventDockCollapsed = true;"
            )

            WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, "#metrics-tab-content .gpu-dashboard"))
            )

            temp_toggle = WebDriverWait(driver, 10).until(
                EC.element_to_be_clickable(
                    (By.CSS_SELECTOR, "#metrics-tab-content input[data-testid='gpu-history-temp-toggle']")
                )
            )
            fan_toggle = WebDriverWait(driver, 10).until(
                EC.element_to_be_clickable(
                    (By.CSS_SELECTOR, "#metrics-tab-content input[data-testid='gpu-history-fan-toggle']")
                )
            )
            history_container = driver.find_element(By.CSS_SELECTOR, "#metrics-tab-content .history-chart-container")

            self.assertEqual(history_container.get_attribute("data-history-series"), "Temp+Fan")

            temp_toggle.click()
            WebDriverWait(driver, 5).until(lambda d: history_container.get_attribute("data-history-series") == "Fan")

            fan_toggle.click()
            WebDriverWait(driver, 5).until(lambda d: history_container.get_attribute("data-history-series") == "None")

            temp_toggle.click()
            WebDriverWait(driver, 5).until(lambda d: history_container.get_attribute("data-history-series") == "Temp")

        self.for_each_browser("test_gpu_history_toggle_series", scenario)


class RemoteWorkerTrainingMetricsTestCase(_TrainingWorkerFixture, WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    MAX_BROWSERS = 1

    def assert_timing_panels_use_theme(self, driver):
        panel = {
            "backgroundColor": "var(--panel-bg)",
            "color": "var(--text-primary)",
            "borderTopColor": "var(--panel-border)",
        }
        field = {
            "backgroundColor": "var(--field-bg)",
            "color": "var(--text-primary)",
            "borderTopColor": "var(--field-border)",
        }
        self.assert_theme_styles(
            driver,
            driver.find_element(By.ID, "metrics-tab-content"),
            {
                '[data-testid="training-timings"]': panel,
                '[data-testid="dataset-runtime"]': panel,
                ".training-timings-grid > div": field,
                ".training-dataset-details": field,
                ".training-dataset-table :is(caption, thead th)": {
                    **field,
                    "backgroundColor": "var(--panel-bg)",
                    "color": "var(--text-heading)",
                },
                ".training-dataset-table tbody :is(th, td)": {**field, "backgroundColor": "transparent"},
            },
        )

    def _complete_run(self, job_id):
        requests.post(
            f"{self.base_url}/api/workers/job/{job_id}/status",
            json={"status": "completed"},
            headers={"X-Worker-Token": f"{job_id}-token"},
            timeout=10,
        ).raise_for_status()

    def test_group_member_opens_its_own_gpu_metrics(self):
        self.with_sample_environment()
        job_id = "group-metrics"
        host = requests.post(
            f"{self.base_url}/api/admin/workers", json={"name": "Second H200", "worker_type": "persistent"}, timeout=10
        ).json()
        ids = [f"worker-{job_id}", host["worker_id"]]
        self.register_job(
            job_id, "First H200", "H200", group={"worker_ids": ids, "worker_names": ["First H200", "Second H200"]}
        )
        requests.post(
            f"{self.base_url}/api/workers/heartbeat",
            headers={"X-Worker-Token": host["token"]},
            json={
                "worker_id": ids[1],
                "status": "busy",
                "current_job_id": job_id,
                "system_metrics": {"system/gpu/0/utilization_percent": 97},
            },
            timeout=10,
        ).raise_for_status()
        requests.post(
            f"{self.base_url}/api/workers/job/{job_id}/status",
            headers={"X-Worker-Token": job_id + "-token"},
            json={
                "progress": {"current": 25, "metrics": {"loss": 0.2, "step_speed_seconds": 2.5}},
                "dataset_runtime": [
                    {
                        "dataset_id": "images",
                        "shard_cache": {
                            "by_reason": {
                                "carry_over": {
                                    "hits": 0,
                                    "misses": 1,
                                    "failures": 0,
                                    "downloads": {"count": 1, "bytes": 1024, "seconds": 0.5},
                                }
                            },
                            "evictions": 2,
                            "evicted_bytes": 2048,
                            "recent": [
                                {
                                    "name": "shard-1.parquet",
                                    "reason": "carry_over",
                                    "bytes": 1024,
                                    "seconds": 0.5,
                                    "count": 2,
                                    "by_reason": {"prefill": 1, "carry_over": 1},
                                }
                            ],
                        },
                    }
                ],
            },
            timeout=10,
        ).raise_for_status()

        def scenario(driver, _):
            wait = WebDriverWait(driver, 20)
            driver.get(f"{self.base_url}/web/trainer#metrics")
            self.dismiss_onboarding(driver)
            selector = wait.until(EC.element_to_be_clickable((By.ID, "training-run-select")))
            Select(selector).select_by_value("worker:" + job_id)
            timings = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "[data-testid='training-timings']")))
            wait.until(lambda d: "2.5 s" in timings.text)
            self.assertIn("Reported by rank 0 on First H200", timings.text)
            runtime = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "[data-testid='dataset-runtime']")))
            summary = runtime.find_element(By.TAG_NAME, "summary")
            driver.execute_script("arguments[0].click()", summary)
            wait.until(lambda _driver: "shard-1.parquet" in runtime.text and "carry over ×1" in runtime.text)
            self.assertIn("2 evictions", runtime.text)
            self.assert_timing_panels_use_theme(driver)
            link = wait.until(EC.element_to_be_clickable((By.XPATH, "//button[normalize-space()='Second H200']")))
            driver.execute_script("arguments[0].scrollIntoView({block:'center'})", link)
            wait.until(
                lambda d: (self.dismiss_onboarding(d) or True)
                and d.execute_script(
                    "const r=arguments[0].getBoundingClientRect(); "
                    "return arguments[0].contains(document.elementFromPoint(r.x+r.width/2, r.y+r.height/2));",
                    link,
                )
            )
            link.click()
            wait.until(
                lambda d: Select(d.find_element(By.ID, "gpu-metrics-source")).first_selected_option.get_attribute("value")
                == ids[1]
            )
            wait.until(
                lambda d: d.execute_script(
                    "return Alpine.$data(document.querySelector('#metrics-tab-content')).gpuHealth[0]?.gpu_utilization_percent === 97"
                )
            )

        self.for_each_browser("group_member_metrics", scenario)

    def test_shared_environment_workers_have_separate_training_runs(self):
        runs = (("progress-first", "First worker", 0.1, 0.75), ("progress-second", "Second worker", 0.2, 1.5))
        for job_id, worker, loss, duration in runs:
            self.register_job(job_id, worker, "L40S")
            requests.post(
                f"{self.base_url}/api/workers/job/{job_id}/status",
                json={
                    "progress": {
                        "current": 25,
                        "eta_seconds": 1800,
                        "metrics": {"loss": loss, "step_speed_seconds": duration, "iterations_per_minute_15m": 90},
                    }
                },
                headers={"X-Worker-Token": f"{job_id}-token"},
                timeout=10,
            ).raise_for_status()

        self._complete_run(runs[0][0])
        self.addCleanup(self._complete_run, runs[1][0])
        requests.post(
            f"{self.base_url}/api/webui/ui-state/training-metrics",
            json={"environments": {"large-batch": {"charts": [{"name": "Loss", "metrics": ["loss"]}]}}},
            timeout=10,
        ).raise_for_status()

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#metrics")
            wait = WebDriverWait(driver, 20)
            wait.until(EC.presence_of_element_located((By.ID, "metrics-tab-content")))
            self.dismiss_onboarding(driver)
            selector = (By.ID, "training-run-select")
            for job_id, worker, loss, duration in (*runs, runs[0]):
                select = wait.until(EC.element_to_be_clickable(selector))
                driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", select)
                Select(select).select_by_value(f"worker:{job_id}")
                wait.until(
                    lambda d: d.execute_script(
                        "const data = Alpine.$data(document.getElementById('metrics-tab-content')).trainingRunData;"
                        "return data?.run.worker === arguments[0] && data.records[0].metrics.loss === arguments[1];",
                        worker,
                        loss,
                    )
                )
                summary = driver.find_element(By.CSS_SELECTOR, ".training-run-summary").text
                self.assertIn(worker, summary)
                self.assertIn("completed" if job_id == runs[0][0] else "running", summary)
                timings = (By.CSS_SELECTOR, "[data-testid='training-timings']")
                wait.until(EC.text_to_be_present_in_element(timings, f"{duration} s"))
                panel = driver.find_element(*timings).text
                self.assertIn(f"Reported by rank 0 on {worker}", panel)
                self.assertIn("90 steps/min", panel)
                self.assertIn("30m", panel)
                wait.until(
                    lambda d: d.execute_script(
                        """
                        const canvas = document.querySelector('[data-testid="training-metrics-canvas"]');
                        if (!canvas) return false;
                        const {left, top} = canvas.getBoundingClientRect();
                        canvas.dispatchEvent(new PointerEvent('pointermove', {clientX: left + 80, clientY: top + 30}));
                        const state = Alpine.$data(document.getElementById('metrics-tab-content'));
                        return state.trainingChartHover[canvas.dataset.trainingChartId]?.record.metrics.loss === arguments[0];
                        """,
                        loss,
                    ),
                    f"The visible chart for {worker} did not display its loss sample",
                )

        self.for_each_browser("worker_training_metrics", scenario)


class JpegXlMetricsTestCase(_ImagesEnabledBrowserMixin, _TrainerPageMixin, WebUITestCase):
    def test_jpeg_xl_displays_in_metrics_and_local_report(self):
        from types import SimpleNamespace

        from simpletuner.helpers.training.local_metrics import MANIFEST_FILENAME, render_static_report
        from simpletuner.helpers.training.validation_images import require_jxl_encoder, save_validation_image

        try:
            require_jxl_encoder()
        except ValueError as error:
            self.skipTest(str(error))

        self.with_sample_environment()
        output = self.home_path / "jpeg-xl-output"
        validation_dir = output / "validation_images"
        validation_dir.mkdir(parents=True)
        config_path = self.config_dir / "test-config" / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config.update({"--output_dir": str(output), "--report_to": "simpletuner", "--validation_image_format": "jxl"})
        config_path.write_text(json.dumps(config), encoding="utf-8")
        self.seed_defaults(active_config="test-config", output_dir=str(output))
        (output / MANIFEST_FILENAME).write_text(json.dumps({"run_name": "JPEG XL run"}), encoding="utf-8")
        save_validation_image(
            Image.new("RGB", (16, 12), "red"),
            validation_dir,
            "sample",
            SimpleNamespace(output_dir=output, report_to="simpletuner", validation_image_format="jxl"),
            label="sample",
            index=0,
            resolution="16x12",
        )
        report = render_static_report(output)

        def check_pixels(driver, selector):
            img = WebDriverWait(driver, 15).until(EC.presence_of_element_located((By.CSS_SELECTOR, selector)))
            driver.execute_script("arguments[0].scrollIntoView();", img)
            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script("return arguments[0].complete && arguments[0].naturalWidth === 16;", img)
            )
            self.assertEqual(img.get_property("naturalHeight"), 12)

        def scenario(driver, _browser):
            page = self._trainer_page(driver)
            page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            page.switch_to_metrics_tab()
            page.wait_for_tab("metrics")
            check_pixels(driver, ".training-media-gallery img[src$='.jxl']")
            driver.get(report.as_uri())
            check_pixels(driver, "#media-grid img[src$='.jxl']")

        self.for_each_browser("jpeg_xl_metrics", scenario)


class TrainingMetricsDashboardTestCase(_TrainerPageMixin, WebUITestCase):
    """Test local training run charts and validation media wiring."""

    MAX_BROWSERS = 1

    def test_training_run_metrics_and_validation_media(self) -> None:
        self.with_sample_environment()
        output_dir = self.home_path / "training-output"
        validation_dir = output_dir / "validation_images"
        validation_dir.mkdir(parents=True)

        config_path = self.config_dir / "test-config" / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["--output_dir"] = str(output_dir)
        config["--report_to"] = "simpletuner"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        self.seed_defaults(active_config="test-config", output_dir=str(output_dir))

        manifest = {
            "schema_version": 1,
            "run_name": "Anima local metrics",
            "project_name": "metrics-e2e",
            "status": "completed",
            "last_step": 20,
            "record_count": 3,
            "metric_names": ["learning_rate", "train_loss", "iteration_step_time_seconds", "iterations_per_minute_5m"],
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        (output_dir / "training_metrics.json").write_text(json.dumps(manifest), encoding="utf-8")
        records = [
            {
                "step": step,
                "metrics": {
                    "train_loss": loss,
                    "learning_rate": step / 100000,
                    "iteration_step_time_seconds": 1.25,
                    "iterations_per_minute_5m": 48,
                },
            }
            for step, loss in ((0, 1.0), (10, 0.7), (20, 0.4))
        ]
        (output_dir / "training_metrics.jsonl").write_text(
            "".join(f"{json.dumps(record)}\n" for record in records),
            encoding="utf-8",
        )
        timestep_records = [
            {"step": 10, "timesteps": [100.0, 300.0, 700.0]},
            {"step": 20, "timesteps": [120.0, 340.0, 760.0]},
        ]
        (output_dir / "timestep_distribution.jsonl").write_text(
            "".join(f"{json.dumps(record)}\n" for record in timestep_records),
            encoding="utf-8",
        )
        first_step_image_path = validation_dir / "step_10_prompt_0_64x64.png"
        Image.new("RGB", (64, 64), color=(16, 96, 180)).save(first_step_image_path, format="PNG")
        latest_step_image_paths = []
        for index in range(10):
            image_path = validation_dir / f"step_20_prompt_{index}_64x64.png"
            color = ((32 + index * 17) % 255, (160 + index * 11) % 255, (120 + index * 23) % 255)
            Image.new("RGB", (64, 64), color=color).save(image_path, format="PNG")
            latest_step_image_paths.append(image_path)
        media_records = [
            {
                "step": 10,
                "type": "image",
                "label": "A green square",
                "index": 0,
                "resolution": "64x64",
                "path": first_step_image_path.relative_to(output_dir).as_posix(),
            },
        ]
        for index, image_path in enumerate(latest_step_image_paths):
            media_records.append(
                {
                    "step": 20,
                    "type": "image",
                    "label": "A green square" if index == 0 else f"Validation prompt {index + 1:02d}",
                    "index": 0,
                    "resolution": "64x64",
                    "path": image_path.relative_to(output_dir).as_posix(),
                }
            )
        (output_dir / "validation_media.jsonl").write_text(
            "".join(f"{json.dumps(media)}\n" for media in media_records),
            encoding="utf-8",
        )
        (output_dir / "training_report.html").write_text("<html>report</html>", encoding="utf-8")

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_metrics_tab()
            trainer_page.wait_for_tab("metrics")

            run_select = WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, "[data-testid='training-run-select']"))
            )
            WebDriverWait(driver, 10).until(
                lambda _driver: Select(run_select).first_selected_option.text.startswith("Anima")
            )
            timings = (By.CSS_SELECTOR, "[data-testid='training-timings']")
            WebDriverWait(driver, 10).until(EC.text_to_be_present_in_element(timings, "1.25 s"))
            panel = driver.find_element(*timings).text
            self.assertIn("Reported by the local trainer", panel)
            self.assertIn("48 steps/min", panel)
            canvas = WebDriverWait(driver, 10).until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, "[data-testid='training-metrics-canvas']"))
            )
            self.assertGreater(canvas.size["width"], 300)
            self.assertGreater(canvas.size["height"], 200)
            legend_text = driver.find_element(By.CSS_SELECTOR, ".training-chart-legend").text
            self.assertIn("train_loss", legend_text)
            before_hover_top = driver.execute_script(
                "return arguments[0].getBoundingClientRect().top;",
                canvas,
            )
            driver.execute_script(
                """
                const canvas = arguments[0];
                const rect = canvas.getBoundingClientRect();
                const EventClass = window.PointerEvent || window.MouseEvent;
                canvas.dispatchEvent(new EventClass('pointermove', {
                    bubbles: true,
                    clientX: rect.left + rect.width / 2,
                    clientY: rect.top + rect.height / 2
                }));
                """,
                canvas,
            )
            hover_result = WebDriverWait(driver, 5).until(
                lambda _driver: driver.execute_script(
                    """
                    const canvas = arguments[0];
                    const wrapper = canvas.closest('.training-chart-canvas-wrap');
                    const tooltip = wrapper.querySelector('.training-chart-tooltip');
                    const hoverRows = Array.from(wrapper.querySelectorAll('.training-chart-tooltip-row'));
                    const labels = hoverRows.map((row) => row.textContent.trim()).filter(Boolean);
                    if (!labels.length || !tooltip) return null;
                    const tooltipRect = tooltip.getBoundingClientRect();
                    const wrapperRect = wrapper.getBoundingClientRect();
                    return {
                        top: canvas.getBoundingClientRect().top,
                        labels,
                        tooltipInsideChart:
                            tooltipRect.left >= wrapperRect.left
                            && tooltipRect.right <= wrapperRect.right
                            && tooltipRect.top >= wrapperRect.top
                            && tooltipRect.bottom <= wrapperRect.bottom
                    };
                    """,
                    canvas,
                )
            )
            self.assertAlmostEqual(before_hover_top, hover_result["top"], delta=1)
            self.assertTrue(any("train_loss" in label for label in hover_result["labels"]), hover_result)
            self.assertTrue(hover_result["tooltipInsideChart"], hover_result)

            driver.set_window_size(1280, 900)
            images = WebDriverWait(driver, 10).until(
                lambda _driver: (
                    driver.find_elements(By.CSS_SELECTOR, ".training-media-grid figure img")
                    if len(driver.find_elements(By.CSS_SELECTOR, ".training-media-grid figure img")) == 10
                    else False
                )
            )
            layout_sizing = driver.execute_script(
                """
                const chartWorkspace = document.querySelector('.training-chart-workspace').getBoundingClientRect();
                const mediaPanel = document.querySelector('.training-media-tool').getBoundingClientRect();
                return {
                    chartHeight: chartWorkspace.height,
                    mediaHeight: mediaPanel.height,
                };
                """
            )
            self.assertLess(layout_sizing["chartHeight"], layout_sizing["mediaHeight"] - 100, layout_sizing)
            media_step_slider = driver.find_element(By.CSS_SELECTOR, "input[aria-label='Validation checkpoint step']")
            self.assertEqual(media_step_slider.get_attribute("max"), "1")
            self.assertEqual(media_step_slider.get_attribute("value"), "1")
            driver.execute_script(
                """
                arguments[0].value = '0';
                arguments[0].dispatchEvent(new Event('input', { bubbles: true }));
                """,
                media_step_slider,
            )
            WebDriverWait(driver, 5).until(
                lambda _driver: len(driver.find_elements(By.CSS_SELECTOR, ".training-media-grid figure img")) == 1
            )
            driver.execute_script(
                """
                arguments[0].value = '1';
                arguments[0].dispatchEvent(new Event('input', { bubbles: true }));
                """,
                media_step_slider,
            )
            images = WebDriverWait(driver, 5).until(
                lambda _driver: (
                    driver.find_elements(By.CSS_SELECTOR, ".training-media-grid figure img")
                    if len(driver.find_elements(By.CSS_SELECTOR, ".training-media-grid figure img")) == 10
                    else False
                )
            )
            image = images[0]
            media_response = requests.get(image.get_attribute("src"), timeout=5)
            self.assertEqual(media_response.status_code, 200, media_response.text)
            self.assertEqual(media_response.headers["content-type"], "image/png")
            self.assertEqual(Image.open(BytesIO(media_response.content)).size, (64, 64))
            driver.execute_script("arguments[0].closest('.training-media-image-button').click();", image)
            lightbox = WebDriverWait(driver, 10).until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, ".training-media-lightbox"))
            )
            self.assertTrue(lightbox.is_displayed())
            actual_size_button = lightbox.find_element(
                By.CSS_SELECTOR, ".training-media-lightbox-toolbar button[title='Show at 1:1 size']"
            )
            actual_size_button.click()
            lightbox_image = driver.find_element(By.CSS_SELECTOR, ".training-media-lightbox-body img")
            self.assertIn("actual-size", lightbox_image.get_attribute("class"))
            lightbox_step_slider = lightbox.find_element(
                By.CSS_SELECTOR, "input[aria-label='Validation lightbox checkpoint step']"
            )
            self.assertEqual(lightbox_step_slider.get_attribute("max"), "1")
            driver.execute_script(
                """
                arguments[0].value = '0';
                arguments[0].dispatchEvent(new Event('input', { bubbles: true }));
                """,
                lightbox_step_slider,
            )
            WebDriverWait(driver, 5).until(lambda _driver: "step 10" in lightbox.text)
            background_media_state = driver.execute_script(
                """
                const stepSlider = document.querySelector("input[aria-label='Validation checkpoint step']");
                return {
                    imageCount: document.querySelectorAll(".training-media-grid figure img").length,
                    stepSliderValue: stepSlider ? stepSlider.value : null,
                };
                """
            )
            self.assertEqual(background_media_state["imageCount"], 10, background_media_state)
            self.assertEqual(background_media_state["stepSliderValue"], "1", background_media_state)
            lightbox.find_element(By.CSS_SELECTOR, ".training-media-lightbox-toolbar button[title='Close image']").click()
            WebDriverWait(driver, 5).until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".training-media-lightbox")))

            metric_selector_button = driver.find_element(
                By.CSS_SELECTOR,
                ".training-chart-actions button[title='Select metrics']",
            )
            driver.execute_script("arguments[0].click();", metric_selector_button)
            smoothing_slider = WebDriverWait(driver, 5).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, "input[aria-label='Chart smoothing']"))
            )
            driver.execute_script(
                """
                arguments[0].value = '0.5';
                arguments[0].dispatchEvent(new Event('input', { bubbles: true }));
                """,
                smoothing_slider,
            )
            WebDriverWait(driver, 5).until(
                lambda _driver: driver.execute_script(
                    "return Alpine.$data(document.getElementById('metrics-tab-content')).trainingCharts[0].smoothing;"
                )
                == 0.5
            )
            loss_toggle = driver.find_element(
                By.XPATH,
                "//div[contains(@class, 'training-metric-picker')]//label[span[text()='train_loss']]/input",
            )
            driver.execute_script("arguments[0].click();", loss_toggle)
            WebDriverWait(driver, 5).until(lambda _driver: not loss_toggle.is_selected())

            timestep_toggle = driver.find_element(
                By.XPATH,
                "//section[contains(@class, 'training-timestep-panel')]//button[.//span[text()='Show']]",
            )
            driver.execute_script("arguments[0].click();", timestep_toggle)
            WebDriverWait(driver, 5).until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, "[data-testid='training-timestep-distribution-canvas']"))
            )
            WebDriverWait(driver, 5).until(
                lambda _driver: requests.get(
                    f"{self.base_url}/api/webui/ui-state/training-metrics",
                    timeout=5,
                ).json()[
                    "environments"
                ]["test-config"]["showTimestepChart"]
            )
            trainer_page.switch_to_basic_tab()
            trainer_page.switch_to_metrics_tab()
            WebDriverWait(driver, 10).until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, "[data-testid='training-timestep-distribution-canvas']"))
            )

            driver.set_window_size(1280, 900)
            canvas = WebDriverWait(driver, 10).until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, "[data-testid='training-metrics-canvas']"))
            )
            chart_width_before_collapse = driver.execute_script(
                "return arguments[0].getBoundingClientRect().width;",
                canvas,
            )
            collapse_button = driver.find_element(By.CSS_SELECTOR, "button[title='Collapse validation media']")
            driver.execute_script("arguments[0].click();", collapse_button)
            WebDriverWait(driver, 5).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, ".training-metrics-layout.validation-collapsed"))
            )
            WebDriverWait(driver, 5).until(
                lambda _driver: driver.execute_script(
                    "return arguments[0].getBoundingClientRect().width;",
                    driver.find_element(By.CSS_SELECTOR, "[data-testid='training-metrics-canvas']"),
                )
                > chart_width_before_collapse
            )
            self.assertFalse(driver.find_element(By.CSS_SELECTOR, ".training-media-panel-body").is_displayed())
            WebDriverWait(driver, 5).until(
                lambda _driver: requests.get(
                    f"{self.base_url}/api/webui/ui-state/training-metrics",
                    timeout=5,
                ).json()[
                    "environments"
                ]["test-config"]["mediaPanelCollapsed"]
            )
            trainer_page.switch_to_basic_tab()
            trainer_page.switch_to_metrics_tab()
            layout = WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, ".training-metrics-layout.validation-collapsed"))
            )
            self.assertIn("validation-collapsed", layout.get_attribute("class"))

            driver.set_window_size(430, 900)
            workspace = driver.find_element(By.CSS_SELECTOR, ".training-metrics-workspace")
            WebDriverWait(driver, 5).until(lambda _driver: workspace.size["width"] > 0)
            overflow = driver.execute_script(
                "return arguments[0].scrollWidth - arguments[0].clientWidth;",
                workspace,
            )
            self.assertLessEqual(overflow, 1)

        self.for_each_browser("test_training_run_metrics_and_validation_media", scenario)


class EventDockUptimeTestCase(_TrainerPageMixin, WebUITestCase):
    """Test connection uptime tooltip updates."""

    MAX_BROWSERS = 1

    def test_connection_uptime_tooltip_updates(self) -> None:
        self.with_sample_environment()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.wait_for_tab("basic")

            driver.execute_script(
                "const store = window.Alpine && Alpine.store ? Alpine.store('trainer') : null;"
                "if (store) {"
                "  store.connectionStatus = 'connected';"
                "  store.serverUptimeSeconds = 5;"
                "  store.serverUptimeCapturedAt = Date.now();"
                "  store.serverUptimeTick = Date.now();"
                "}"
            )

            def get_tooltip_text(active_driver):
                return active_driver.execute_script(
                    "const el = document.querySelector('.connection-uptime-tooltip');"
                    "return el ? el.textContent.trim() : '';"
                )

            WebDriverWait(driver, 5).until(lambda d: "Server uptime:" in get_tooltip_text(d))
            initial_text = get_tooltip_text(driver)

            driver.execute_script(
                "const store = window.Alpine && Alpine.store ? Alpine.store('trainer') : null;"
                "if (store && store.serverUptimeCapturedAt) {"
                "  store.serverUptimeTick = store.serverUptimeCapturedAt + 3000;"
                "}"
            )

            WebDriverWait(driver, 5).until(lambda d: get_tooltip_text(d) != initial_text)

        self.for_each_browser("test_connection_uptime_tooltip_updates", scenario)


class PublishingCheckpointFlowTestCase(_TrainerPageMixin, WebUITestCase):
    MAX_BROWSERS = 1

    def test_return_worker_outputs_saves_and_reloads(self):
        self.with_sample_environment()
        config_path = self.config_dir / "test-config" / "config.json"

        def scenario(driver, _browser):
            wait = WebDriverWait(driver, 15)
            page = self._trainer_page(driver)
            checkbox = (By.CSS_SELECTOR, '#publishing-tab-content input[name="return_worker_outputs"]')
            save_button = (By.CSS_SELECTOR, "button[aria-label='Save configuration']")

            def click(locator):
                element = wait.until(EC.element_to_be_clickable(locator))
                driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", element)
                element.click()

            driver.get(f"{self.base_url}/web/trainer#publishing")
            page.wait_for_tab("publishing")
            self.dismiss_onboarding(driver)
            click((By.CSS_SELECTOR, "#publishing-tab-content .hero-dismiss-btn"))
            self.assertFalse(wait.until(EC.visibility_of_element_located(checkbox)).is_selected())
            for expected in (True, False):
                click(checkbox)
                click(save_button)
                click((By.ID, "confirmSaveConfigButton"))
                wait.until(
                    lambda _: str(json.loads(config_path.read_text()).get("return_worker_outputs", False)).lower()
                    == str(expected).lower()
                )
                wait.until(lambda d: not d.find_element(*save_button).is_enabled())
                driver.refresh()
                page.wait_for_tab("publishing")
                self.dismiss_onboarding(driver)
                wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".onboarding-overlay")))
                self.assertEqual(wait.until(EC.visibility_of_element_located(checkbox)).is_selected(), expected)

        self.for_each_browser("return_worker_outputs", scenario)

    def test_root_only_checkpoint_setting_survives_save_and_reload(self) -> None:
        self.with_sample_environment()
        config_path = self.config_dir / "test-config" / "config.json"

        def scenario(driver, _browser):
            wait = WebDriverWait(driver, 10)
            trainer_page = self._trainer_page(driver)
            save_button = (By.CSS_SELECTOR, "button[aria-label='Save configuration']")

            def checkbox(name):
                return (By.CSS_SELECTOR, f'#publishing-tab-content input[name="{name}"]')

            def click(locator):
                element = wait.until(EC.element_to_be_clickable(locator))
                driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", element)
                element.click()

            def load_publishing_tab(*, refresh=False):
                if refresh:
                    driver.refresh()
                else:
                    driver.get(f"{self.base_url}/web/trainer#publishing")
                trainer_page.wait_for_tab("publishing")
                self.dismiss_onboarding(driver)

            def save():
                click(save_button)
                click((By.ID, "confirmSaveConfigButton"))

            def saved_value():
                return json.loads(config_path.read_text(encoding="utf-8")).get("hub_checkpoint_root_only", False)

            root_only = checkbox("hub_checkpoint_root_only")
            load_publishing_tab()
            click((By.CSS_SELECTOR, "#publishing-tab-content .hero-dismiss-btn"))
            wait.until(EC.invisibility_of_element_located(root_only))

            click(checkbox("push_to_hub"))
            wait.until(EC.visibility_of_element_located(checkbox("push_checkpoints_to_hub")))
            wait.until(EC.invisibility_of_element_located(root_only))
            click(checkbox("push_checkpoints_to_hub"))
            self.assertFalse(wait.until(EC.visibility_of_element_located(root_only)).is_selected())
            click(root_only)
            save()
            wait.until(lambda _: saved_value() in (True, "true"))
            wait.until(lambda d: not d.find_element(*save_button).is_enabled())

            load_publishing_tab(refresh=True)
            self.assertTrue(wait.until(EC.visibility_of_element_located(root_only)).is_selected())
            click(root_only)
            save()
            wait.until(lambda _: saved_value() in (False, "false"))
            wait.until(lambda d: not d.find_element(*save_button).is_enabled())

            load_publishing_tab(refresh=True)
            self.assertFalse(wait.until(EC.visibility_of_element_located(root_only)).is_selected())
            click(checkbox("push_to_hub"))
            wait.until(EC.invisibility_of_element_located(root_only))

        self.for_each_browser("test_root_only_checkpoint_setting_survives_save_and_reload", scenario)


class FormDirtyStateFlowTestCase(_TrainerPageMixin, WebUITestCase):
    """Test form dirty state transitions across Easy Mode and full form tabs."""

    MAX_BROWSERS = 1

    def test_save_button_dirty_state(self) -> None:
        self.with_sample_environment()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            basic_tab = BasicConfigTab(driver, base_url=self.base_url)
            training_tab = TrainingConfigTab(driver, base_url=self.base_url)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.wait_for_tab("basic")

            def wait_for_save_state(expected_dirty: bool) -> None:
                WebDriverWait(driver, 10).until(
                    lambda d: d.execute_script(
                        "const store = window.Alpine && Alpine.store ? Alpine.store('trainer') : null;"
                        "const btn = document.querySelector(\"button[aria-label='Save configuration']\");"
                        "if (!store || !btn) { return false; }"
                        "return Boolean(store.formDirty) === arguments[0]"
                        "  && btn.disabled === !arguments[0]"
                        "  && btn.classList.contains('is-active') === arguments[0];",
                        expected_dirty,
                    )
                )

            def save_via_ui() -> None:
                result = driver.execute_async_script(
                    "const done = arguments[0];"
                    "const store = window.Alpine && Alpine.store ? Alpine.store('trainer') : null;"
                    "if (!store || typeof store.doSaveConfig !== 'function') { done(false); return; }"
                    "const maybePromise = store.doSaveConfig({ preserveDefaults: false, createBackup: false });"
                    "if (maybePromise && typeof maybePromise.then === 'function') {"
                    "  maybePromise.then(() => done(true)).catch((err) => { console.error('doSaveConfig failed', err); done(false); });"
                    "} else { done(true); }"
                )
                self.assertTrue(result)

            def wait_for_clean_after_debounce() -> None:
                """Wait for clean state, then wait out debounce window and verify still clean."""
                import time

                wait_for_save_state(False)
                # Wait out the debounce window (default 500ms + buffer)
                time.sleep(0.7)
                # Re-verify still clean - catches delayed dirty flips from validation
                wait_for_save_state(False)

            wait_for_save_state(False)

            # Easy Mode change enables Save
            basic_tab.set_output_dir(str(self.home_path.parent / "dirty-easy-mode"))
            wait_for_save_state(True)

            save_via_ui()
            wait_for_clean_after_debounce()

            # Full form change enables Save
            trainer_page.switch_to_training_tab()
            training_tab.set_num_epochs(5)  # num_train_epochs is on training tab
            wait_for_save_state(True)

            save_via_ui()
            wait_for_clean_after_debounce()

            # Tab switch + edit still enables Save
            trainer_page.switch_to_model_tab()
            trainer_page.switch_to_training_tab()
            training_tab.set_learning_rate(0.0005)
            wait_for_save_state(True)

            save_via_ui()
            wait_for_clean_after_debounce()

            # Save clears, new edits re-enable
            trainer_page.switch_to_basic_tab()
            basic_tab.set_output_dir(str(self.home_path.parent / "dirty-easy-mode-2"))
            wait_for_save_state(True)

        self.for_each_browser("test_save_button_dirty_state", scenario)


class TrainingEpochsStepsValidationTestCase(_TrainerPageMixin, WebUITestCase):
    """Test cross-field validation for epochs and max steps stays in sync."""

    MAX_BROWSERS = 1

    def test_epochs_steps_cross_validation(self) -> None:
        self.with_sample_environment()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            training_tab = TrainingConfigTab(driver, base_url=self.base_url)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_training_tab()
            trainer_page.wait_for_tab("training")
            trainer_page.wait_for_htmx()

            training_tab.set_max_train_steps(2000)
            training_tab.set_num_epochs(1)

            def feedback_text(active_driver):
                return active_driver.execute_script(
                    "const el = document.getElementById('field-feedback-max_train_steps');"
                    "return el ? el.textContent.trim() : '';"
                )

            WebDriverWait(driver, 10).until(lambda d: "cannot both be set" in feedback_text(d))

            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script(
                    "const btn = document.querySelector(\"button[aria-label='Save configuration']\");"
                    "return btn ? btn.disabled : null;"
                )
            )

            training_tab.set_num_epochs(0)

            WebDriverWait(driver, 10).until(lambda d: feedback_text(d) == "")

            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script(
                    "const btn = document.querySelector(\"button[aria-label='Save configuration']\");"
                    "return btn ? !btn.disabled : null;"
                )
            )

        self.for_each_browser("test_epochs_steps_cross_validation", scenario)


class ValidationPromptLibraryLayoutTestCase(_TrainerPageMixin, WebUITestCase):
    """Test full-mode Validation prompt library modal layout."""

    MAX_BROWSERS = 1

    def test_full_mode_prompt_library_modal_contains_prompt_row(self) -> None:
        self.with_sample_environment()

        def scenario(driver, _browser):
            driver.set_window_size(1280, 900)
            trainer_page = self._trainer_page(driver)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            driver.execute_script("localStorage.setItem('st_validation_hints', JSON.stringify({ ez_mode: false }));")
            trainer_page.wait_for_tab("validation")
            trainer_page.wait_for_htmx()

            trigger_selector = "#prompt-library-button-user_prompt_library"
            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script(
                    "const button = document.querySelector(arguments[0]);"
                    "return Boolean(button && button.offsetParent !== null && button.dataset.promptLibraryInit === 'true');",
                    trigger_selector,
                ),
                message="Prompt library trigger was not visible and initialised in Validation full mode",
            )

            driver.execute_script(
                "const button = document.querySelector(arguments[0]);"
                "button.scrollIntoView({ block: 'center', inline: 'nearest' });"
                "button.click();",
                trigger_selector,
            )

            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script(
                    "const modal = document.querySelector('#promptLibraryModal');"
                    "const prompt = modal && modal.querySelector('.prompt-library-prompt');"
                    "return Boolean(modal && prompt && getComputedStyle(modal).display !== 'none');"
                ),
                message="Prompt library modal did not open with an editable prompt row",
            )

            metrics = driver.execute_script(
                """
                const rect = (element) => {
                    const r = element.getBoundingClientRect();
                    return {
                        left: r.left,
                        right: r.right,
                        top: r.top,
                        bottom: r.bottom,
                        width: r.width,
                        height: r.height
                    };
                };
                const modal = document.querySelector('#promptLibraryModal');
                const dialog = modal.querySelector('.modal-dialog');
                const body = modal.querySelector('.modal-body');
                const rows = modal.querySelector('#prompt-library-rows');
                const row = modal.querySelector('.prompt-library-row');
                const prompt = modal.querySelector('.prompt-library-prompt');
                const modalStyle = getComputedStyle(modal);
                return {
                    modalDisplay: modalStyle.display,
                    modalPosition: modalStyle.position,
                    dialog: rect(dialog),
                    body: rect(body),
                    rows: rect(rows),
                    row: rect(row),
                    prompt: rect(prompt),
                    rowsClientWidth: rows.clientWidth,
                    rowsScrollWidth: rows.scrollWidth
                };
                """
            )

            tolerance = 1.5
            self.assertEqual(metrics["modalDisplay"], "flex")
            self.assertEqual(metrics["modalPosition"], "fixed")
            self.assertLessEqual(metrics["rowsScrollWidth"], metrics["rowsClientWidth"] + tolerance, metrics)
            self.assertGreaterEqual(metrics["row"]["left"], metrics["body"]["left"] - tolerance, metrics)
            self.assertLessEqual(metrics["row"]["right"], metrics["body"]["right"] + tolerance, metrics)
            self.assertGreaterEqual(metrics["prompt"]["left"], metrics["body"]["left"] - tolerance, metrics)
            self.assertLessEqual(metrics["prompt"]["right"], metrics["body"]["right"] + tolerance, metrics)

        self.for_each_browser("test_full_mode_prompt_library_modal_contains_prompt_row", scenario)


class TrainingWorkflowTestCase(_TrainerPageMixin, WebUITestCase):
    """Test configuring and starting training."""

    MAX_BROWSERS = 1

    def test_ideogram_46_restores_the_saved_assistant_opt_out(self):
        self.with_sample_environment()
        config_path = self.config_dir / "test-config" / "config.json"
        config = json.loads(config_path.read_text())
        config.update(
            {
                "--model_family": "ideogram",
                "--model_flavour": "4.6",
                "--pretrained_model_name_or_path": "ideogram-ai/Ideogram-4.6-dev",
                "--disable_assistant_lora": True,
            }
        )
        config_path.write_text(json.dumps(config))

        def scenario(driver, _browser):
            page = self._trainer_page(driver)
            page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            page.switch_to_model_tab()
            page.wait_for_tab("model")
            opt_out = (By.CSS_SELECTOR, "#model-tab-content input#disable_assistant_lora")
            WebDriverWait(driver, 15).until(EC.element_located_to_be_selected(opt_out))

        self.for_each_browser("ideogram_assistant_opt_out", scenario)

    def test_configure_and_start_training(self) -> None:
        self.with_sample_environment()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            basic_tab = BasicConfigTab(driver, base_url=self.base_url)
            model_tab = ModelConfigTab(driver, base_url=self.base_url)
            training_tab = TrainingConfigTab(driver, base_url=self.base_url)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.wait_for_tab("basic")
            basic_tab.set_model_name("flux-test-model")
            basic_tab.set_output_dir(str(self.home_path.parent / "test-output"))
            trainer_page.switch_to_model_tab()
            trainer_page.wait_for_tab("model")
            basic_tab.set_base_model("jimmycarter/LibreFlux-SimpleTuner")
            model_tab.select_model_family("flux")

            trainer_page.switch_to_training_tab()
            trainer_page.wait_for_tab("training")
            training_tab.set_learning_rate("0.0001")
            training_tab.set_num_epochs("10")
            training_tab.select_mixed_precision("bf16")

            trainer_page.save_configuration()
            self.assertTrue(trainer_page.is_config_valid())

            trainer_page.start_training()
            status = trainer_page.get_training_status()
            self.assertIn(status, ["running", "idle", "training", "validation", None])

            if status in ["running", "training"]:
                trainer_page.stop_training()

        self.for_each_browser("test_configure_and_start_training", scenario)

    def test_training_failure_updates_ui_state(self) -> None:
        self.with_sample_environment()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            basic_tab = BasicConfigTab(driver, base_url=self.base_url)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.wait_for_tab("basic")

            basic_tab.set_model_name("failure-job")
            basic_tab.set_output_dir(str(self.home_path.parent / "failure-output"))

            trainer_page.start_training()

            trainer_page.wait_for_training_active(timeout=10)

            WebDriverWait(driver, 5).until(
                lambda d: bool(d.execute_script("return !!window.__simpletunerTestCallbackHook;"))
            )

            dispatch_script = (
                "window.dispatchEvent(new CustomEvent('simpletuner:test:callback',"
                " { detail: { category: 'status', payload: arguments[0] } }));"
            )

            WebDriverWait(driver, 5).until(
                lambda d: d.execute_script(
                    "return !!(window.eventHandler && typeof window.eventHandler.notifyTrainingState === 'function');"
                )
            )

            with self.subTest("running_status_clears_completed_lifecycle_progress"):
                lifecycle_check = driver.execute_script(
                    """
                    return (function() {
                        const handler = window.eventHandler;
                        if (!handler || typeof handler.notifyTrainingState !== 'function') {
                            return { hasHandler: false };
                        }

                        let container = document.getElementById('progressBars');
                        const hadContainer = !!container;
                        let previousChildren = [];

                        if (!container) {
                            container = document.createElement('div');
                            container.id = 'progressBars';
                            const dock = document.querySelector('.event-dock-body') || document.body;
                            dock.appendChild(container);
                        } else {
                            previousChildren = Array.from(container.children).map(child => child.cloneNode(true));
                        }

                        container.innerHTML = '';

                        const addItem = (current, total) => {
                            const item = document.createElement('div');
                            item.className = 'progress-item';
                            item.dataset.current = String(current);
                            item.dataset.total = String(total);
                            container.appendChild(item);
                        };

                        addItem(3, 3); // Completed lifecycle task
                        addItem(1, 3); // In-progress lifecycle task

                        handler.notifyTrainingState('running', { job_id: 'selenium-job' }, {});

                        const remaining = Array.from(container.querySelectorAll('.progress-item')).map(item => ({
                            current: item.dataset.current,
                            total: item.dataset.total
                        }));

                        handler.notifyTrainingState('idle', { job_id: 'selenium-job' }, { force: true });

                        if (hadContainer) {
                            container.innerHTML = '';
                            previousChildren.forEach(child => container.appendChild(child));
                        } else if (container && container.parentNode) {
                            container.parentNode.removeChild(container);
                        }

                        return { hasHandler: true, remaining };
                    })();
                    """
                )
                self.assertTrue(lifecycle_check.get("hasHandler"), "Event handler should be initialised on the trainer page")
                remaining_progress = lifecycle_check.get("remaining", [])
                self.assertEqual(
                    len(remaining_progress),
                    1,
                    "Running status should remove completed lifecycle progress entries while preserving ongoing ones",
                )
                self.assertEqual(remaining_progress[0].get("current"), "1")
                self.assertEqual(remaining_progress[0].get("total"), "3")

            with self.subTest("lifecycle_stage_completion_schedules_removal"):
                lifecycle_stage_check = driver.execute_script(
                    """
                    return (function() {
                        const handler = window.eventHandler;
                        if (!handler || typeof handler.parseStructuredData !== 'function') {
                            return { hasHandler: false };
                        }

                        let container = document.getElementById('progressBars');
                        const hadContainer = !!container;
                        if (!container) {
                            container = document.createElement('div');
                            container.id = 'progressBars';
                            const dock = document.querySelector('.event-dock-body') || document.body;
                            dock.appendChild(container);
                        }

                        container.innerHTML = '';

                        handler.parseStructuredData({
                            message_type: 'lifecycle.stage',
                            stage: {
                                key: 'dataset_indexing',
                                label: 'Dataset Indexing',
                                status: 'completed',
                                progress: {
                                    current: 1,
                                    total: 10,
                                    percent: 10
                                }
                            }
                        });

                        const item = container.querySelector('.progress-item');
                        const result = {
                            hasHandler: true,
                            itemExists: !!item,
                            lifecycleStatus: item ? item.dataset.lifecycleStatus : null,
                            removalScheduled: item ? item.dataset.removalScheduled === 'true' : false
                        };

                        container.innerHTML = '';
                        if (!hadContainer && container.parentNode) {
                            container.parentNode.removeChild(container);
                        }

                        return result;
                    })();
                    """
                )
                self.assertTrue(lifecycle_stage_check.get("hasHandler"), "Event handler should handle lifecycle stages")
                self.assertTrue(
                    lifecycle_stage_check.get("itemExists"), "Lifecycle stage event should create a progress entry"
                )
                self.assertEqual(lifecycle_stage_check.get("lifecycleStatus"), "completed")
                self.assertTrue(
                    lifecycle_stage_check.get("removalScheduled"),
                    "Completed lifecycle stages should schedule progress removal even if percent < 100",
                )

            with self.subTest("startup_and_running_preserve_unrelated_notices"):
                notice = driver.find_element(By.ID, "training-status")
                driver.execute_script(
                    "arguments[0].innerHTML = 'Worker notice<span data-local-training-queued=harness-job>Queued</span>';",
                    notice,
                )
                for status in ("starting", "running"):
                    driver.execute_script(
                        dispatch_script, {"type": "training.status", "status": status, "job_id": "harness-job"}
                    )
                    self.assertEqual(notice.get_attribute("textContent"), "Worker notice")

            with self.subTest("notification_error_does_not_stop_training"):
                driver.execute_script(
                    """
                    if (window.eventHandler && typeof window.eventHandler.processProcessKeeperEvents === 'function') {
                        window.eventHandler.processProcessKeeperEvents([{
                            id: 'notif-err-1',
                            type: 'notification',
                            severity: 'error',
                            message: 'Upload failed due to quota',
                            job_id: 'harness-job',
                            data: { status: 'uploading_model' }
                        }]);
                    }
                    """
                )

                WebDriverWait(driver, 5).until(
                    lambda d: d.execute_script("return document.body && document.body.dataset.trainingActive === 'true';")
                )

            with self.subTest("notification_error_with_failure_status_stops_training"):
                driver.execute_script(
                    """
                    if (window.eventHandler && typeof window.eventHandler.processProcessKeeperEvents === 'function') {
                        window.eventHandler.processProcessKeeperEvents([{
                            id: 'notif-err-2',
                            type: 'notification',
                            severity: 'error',
                            message: 'Training failed',
                            job_id: 'harness-job',
                            data: { status: 'failed' }
                        }]);
                    }
                    """
                )

                WebDriverWait(driver, 5).until(
                    lambda d: d.execute_script("return document.body && document.body.dataset.trainingActive === 'false';")
                )

            driver.execute_script(
                dispatch_script,
                {
                    "type": "training.status",
                    "status": "starting",
                    "severity": "info",
                    "message": "Training is starting",
                    "job_id": "harness-job",
                    "data": {"status": "starting", "job_id": "harness-job"},
                },
            )

            driver.execute_script(
                dispatch_script,
                {
                    "type": "training.status",
                    "status": "failed",
                    "severity": "error",
                    "message": "Caption file not found",
                    "job_id": "harness-job",
                    "data": {"status": "failed", "job_id": "harness-job"},
                },
            )

            WebDriverWait(driver, 5).until(
                lambda d: d.execute_script(
                    "const runBtn=document.getElementById('runBtn');"
                    "const cancelBtn=document.getElementById('cancelBtn');"
                    "return !!(runBtn && cancelBtn && !runBtn.disabled && cancelBtn.disabled);"
                )
            )

            trainer_state = driver.execute_script(
                "const store = window.Alpine && Alpine.store ? Alpine.store('trainer') : null;"
                "return store ? { isTraining: !!store.isTraining, showTrainingProgress: !!store.showTrainingProgress } : null;"
            )
            self.assertIsNotNone(trainer_state)
            self.assertFalse(trainer_state.get("isTraining"))
            self.assertFalse(trainer_state.get("showTrainingProgress"))

            self.assertEqual(
                driver.execute_script(
                    "return document.body && document.body.dataset.trainingActive ? document.body.dataset.trainingActive : 'false';"
                ),
                "false",
            )

            status_text = driver.execute_script(
                "const el = document.getElementById('training-status');"
                "return el ? (el.textContent || '').toLowerCase() : '';"
            )
            self.assertNotIn("running", status_text)

            trainer_page.wait_for_training_inactive(timeout=10)

        self.for_each_browser("test_training_failure_updates_ui_state", scenario)


class DatasetManagementTestCase(_TrainerPageMixin, WebUITestCase):
    """Test dataset management functionality."""

    MAX_BROWSERS = 1

    def test_add_and_remove_dataset(self) -> None:
        self.seed_defaults()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            datasets_tab = DatasetsTab(driver, base_url=self.base_url)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_datasets_tab()
            trainer_page.wait_for_tab("datasets")

            initial_count = datasets_tab.get_dataset_count()
            datasets_tab.add_dataset()
            datasets_tab.fill_latest_dataset("/test/dataset/path")
            datasets_tab.save_datasets()

            # Give the UI a moment to surface feedback
            WebDriverWait(driver, 5).until(lambda d: trainer_page.get_toast_message() is not None)
            trainer_page.dismiss_toast()

            new_count = datasets_tab.get_dataset_count()
            self.assertGreaterEqual(new_count, initial_count + 1)

            datasets_tab.delete_dataset(0)
            final_count = datasets_tab.get_dataset_count()
            self.assertEqual(final_count, initial_count)

        self.for_each_browser("test_add_and_remove_dataset", scenario)


class WebShartConnectionTestCase(_TrainerPageMixin, WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    MAX_BROWSERS = 1

    def test_plug_enables_for_webshart_and_displays_connection_result(self):
        self.seed_defaults()
        source = self.home_path / "local-webshart"
        source.mkdir()
        datasets = [
            {
                "id": dataset_id,
                "type": "webshart",
                "dataset_type": "image",
                "source": path,
                "resolution": 256,
                "caption_strategy": "webshart",
                "metadata_backend": "webshart",
                "webshart": {"format": "parquet"},
            }
            for dataset_id, path in (("local-webshart", str(source)), ("network-webshart", "s3:///missing-bucket"))
        ]
        (self.config_dir / "default" / "multidatabackend.json").write_text(json.dumps(datasets))

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#datasets")
            wait = WebDriverWait(driver, 20)
            self.dismiss_onboarding(driver)

            def click(locator):
                button = wait.until(EC.element_to_be_clickable(locator))
                self.dismiss_onboarding(driver)
                driver.execute_script("arguments[0].scrollIntoView({block: 'center'})", button)
                button.click()

            click((By.CSS_SELECTOR, "#datasets-tab-content .hero-dismiss-btn"))
            click((By.CSS_SELECTOR, '#dataloaderSection button[title="Grid view"]'))
            selector = '.dataset-grid-card[data-dataset-id="{}"] button[title="Test connection"]'
            local = selector.format("local-webshart")
            click((By.CSS_SELECTOR, local))
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, local + ".text-success")))
            network = selector.format("network-webshart")
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".toast.show")))
            click((By.CSS_SELECTOR, network))
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, network + ".text-danger")))
            self.assertIn(
                "s3://bucket",
                driver.execute_script(
                    """
                return Alpine.store('trainer').datasets
                    .find(dataset => dataset.id === 'network-webshart')._connectionMessage;
                """
                ),
            )

        self.for_each_browser("webshart_connection", scenario)


class RemoteWorkerDatasetsTestCase(_TrainingWorkerFixture, _TrainerPageMixin, WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    MAX_BROWSERS = 1

    def test_completed_job_shows_its_saved_dataset_after_a_newer_job_starts(self):
        environment = "dataset-history"
        job_id = "original-dataset-run"
        self.register_job(job_id, "Original GPU", "H200", config_name=environment)
        status_url = f"{self.base_url}/api/workers/job/{job_id}/status"
        headers = {"X-Worker-Token": f"{job_id}-token"}
        expected = [{"id": "original-images", "source": "https://example.com/shards"}]
        requests.post(
            status_url,
            headers=headers,
            json={
                "status": "starting",
                "dataloader": [
                    {
                        "id": "original-images",
                        "source": "https://user:password@example.com/shards?secret=token",
                        "aws_secret_access_key": "redacted",
                    }
                ],
            },
            timeout=5,
        ).raise_for_status()
        requests.post(status_url, headers=headers, json={"status": "completed"}, timeout=5).raise_for_status()
        self.register_job("newer-dataset-run", "Newer GPU", "H200", config_name=environment)

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#job_queue")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 15)

            def click(locator):
                button = wait.until(EC.element_to_be_clickable(locator))
                self.dismiss_onboarding(driver)
                driver.execute_script("arguments[0].scrollIntoView({block: 'center'})", button)
                button.click()

            click((By.CSS_SELECTOR, ".job-queue-filters .queue-icon"))
            Select(driver.find_element(By.ID, "queue-status")).select_by_value("completed")
            click((By.CSS_SELECTOR, ".job-queue-filters .queue-icon"))
            click(
                (
                    By.XPATH,
                    f"//div[contains(@class, 'job-queue-item')][.//span[@class='job-id' and text()='{job_id[:8]}']]",
                )
            )
            target = driver.find_element(
                By.XPATH, "//span[@class='detail-label' and text()='Execution']/following-sibling::span"
            )
            self.assertEqual(target.text, "GPU worker")
            self.assertIn("fa-server", target.find_element(By.TAG_NAME, "i").get_attribute("class"))
            click((By.CSS_SELECTOR, '[data-testid="view-job-dataset"]'))
            recorded = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, '[data-testid="job-dataset-config"]')))
            self.assertEqual(json.loads(recorded.get_property("textContent")), expected)
            provenance = driver.find_element(By.CSS_SELECTOR, '[data-testid="job-dataset-source"]')
            self.assertIn("Saved worker snapshot", provenance.text)

        self.for_each_browser("completed_job_dataset_snapshot", scenario)

    def test_remote_environment_can_pull_and_enable_a_local_dataset_copy(self):
        import asyncio
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from unittest.mock import patch

        import httpx

        from simpletuner.worker_agent import WorkerAgent, WorkerConfig

        remote_environment = "remote-environment"
        remote_dir = self.config_dir / remote_environment
        remote_dir.mkdir()
        model_config = json.loads((self.config_dir / "default" / "config.json").read_text())
        dataset_file = "multidatabackend.json"
        model_config["--data_backend_config"] = str(remote_dir / dataset_file)
        (remote_dir / "config.json").write_text(json.dumps(model_config))
        (remote_dir / dataset_file).write_text(json.dumps([{"id": "stale-local-copy", "type": "local"}]))
        (self.config_dir / "default" / dataset_file).write_text(json.dumps([{"id": "local-images", "type": "local"}]))
        self.seed_defaults(active_config=remote_environment)

        job_id = "remote-dataset-run"
        self.register_job(job_id, "Lead GPU", "H200", config_name=remote_environment)
        self.register_job("other-run", "Other GPU", "L40S", group={"dataloader": [{"id": "other-run-images"}]})

        picker = requests.get(f"{self.base_url}/api/configs/", params={"include_worker_sources": True}, timeout=10)
        self.assertTrue(picker.ok, picker.text)
        self.assertIn(
            remote_environment,
            {config["name"] for config in picker.json()["configs"] if config["remote_datasets"]},
        )

        worker_file = self.home_path / "worker-datasets.json"
        worker_config = self.home_path / "worker-launch.json"
        worker_config.write_text(json.dumps({"--data_backend_config": str(worker_file)}))
        source = "s3://training-images"
        endpoint = "https://storage.example"
        dataset = {
            "id": "remote-images",
            "type": "webshart",
            "dataset_type": "image",
            "source": source,
            "crop": False,
            "resolution": 256,
            "caption_strategy": "webshart",
            "metadata_backend": "webshart",
            "webshart": {"format": "parquet", "manifest": "data/train.json"},
        }
        online = {"id": "online-text", "type": "local", "dataset_type": "text_embeds", "text_cache_encode_only": True}
        cached = {"id": "cached-text", "type": "local", "dataset_type": "text_embeds", "cache_dir": "cache/text/precomputed"}
        worker_file.write_text(
            json.dumps(
                [{**dataset, "aws_secret_access_key": "hidden-value"}, {**online, "cache_dir": "cache/text/online"}, cached]
            )
        )
        connected = Event()

        async def serve_worker():
            agent = WorkerAgent(WorkerConfig(self.base_url, f"{job_id}-token", "Lead GPU"))
            agent.current_job = {"job_id": job_id}
            agent._job_config_path = worker_config
            async with httpx.AsyncClient(timeout=25) as client:
                async with client.stream(
                    "GET",
                    f"{self.base_url}/api/workers/stream",
                    headers={"X-Worker-Token": f"{job_id}-token"},
                    params={"worker_id": f"worker-{job_id}", "dataset_config": "true"},
                ) as stream:
                    stream.raise_for_status()
                    connected.set()
                    served = 0
                    async for line in stream.aiter_lines():
                        with patch.dict("os.environ", {"AWS_ENDPOINT_URL_S3": endpoint, "AWS_REGION": "us-east-2"}):
                            await agent._handle_sse_line(line)
                            if agent._response_tasks:
                                await asyncio.gather(*agent._response_tasks)
                                served += 1
                                if served == 3:
                                    return

        def scenario(driver, _):
            executor = ThreadPoolExecutor(max_workers=1)
            self.addCleanup(executor.shutdown)
            worker = executor.submit(asyncio.run, serve_worker())
            self.assertTrue(connected.wait(10))

            driver.get(f"{self.base_url}/web/trainer#datasets")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 30)
            section = (By.ID, "dataloaderSection")

            def click(locator):
                button = wait.until(EC.element_to_be_clickable(locator))
                self.dismiss_onboarding(driver)
                driver.execute_script("arguments[0].scrollIntoView({block: 'center'})", button)
                button.click()

            def assert_storage(row, dataset_id, path, label, title):
                selector = f'#dataloaderSection .{row}[data-dataset-id="{dataset_id}"] .{path}'
                elements = driver.find_elements(By.CSS_SELECTOR, selector)
                self.assertEqual(len(elements), 1)
                self.assertTrue(elements[0].is_displayed())
                self.assertEqual(elements[0].text, label)
                self.assertEqual(elements[0].get_dom_attribute("title"), title)

            dialog = (By.ID, "worker-dataset-pull-dialog")
            wait.until(EC.visibility_of_element_located(dialog))
            click((By.CSS_SELECTOR, "#worker-dataset-pull-dialog button:first-of-type"))
            wait.until(EC.invisibility_of_element_located(dialog))
            click((By.CSS_SELECTOR, ".config-selector__toggle-wrapper > button"))
            remote_marker = wait.until(
                EC.visibility_of_element_located(
                    (By.CSS_SELECTOR, '.config-selector__menu .dropdown-item.active [aria-label="Remote datasets"]')
                )
            )
            self.assertEqual(remote_marker.text, "☁️")
            click((By.CSS_SELECTOR, ".config-selector__toggle-wrapper > button"))

            online_title = "Text embeddings are encoded for each batch without using the cache"
            click((By.CSS_SELECTOR, 'button[title="List view"]'))
            wait.until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, '.dataset-list-item[data-dataset-id="remote-images"]'))
            )
            assert_storage("dataset-list-item", "remote-images", "list-item-path", source, source)
            assert_storage("dataset-list-item", "online-text", "list-item-path", "Online encoding", online_title)
            assert_storage("dataset-list-item", "cached-text", "list-item-path", "text/precomputed", cached["cache_dir"])
            self.assertNotIn("stale-local-copy", driver.find_element(*section).get_attribute("outerHTML"))

            updated = {key: value for key, value in dataset.items() if key != "source"}
            updated.update(id="remote-images-updated", webshart={**dataset["webshart"], "source": source})
            worker_file.write_text(json.dumps([{**updated, "aws_secret_access_key": "hidden"}, online, cached]))
            click((By.XPATH, '//button[normalize-space()="Refresh"]'))
            row = (By.CSS_SELECTOR, '#dataloaderSection [data-dataset-id="remote-images-updated"]')
            wait.until(EC.visibility_of_element_located(row))
            click((By.CSS_SELECTOR, 'button[title="Grid view"]'))
            grid_row = (By.CSS_SELECTOR, '.dataset-grid-card[data-dataset-id="remote-images-updated"]')
            wait.until(EC.visibility_of_element_located(grid_row))
            assert_storage("dataset-grid-card", "remote-images-updated", "grid-card-path", source, source)
            assert_storage("dataset-grid-card", "online-text", "grid-card-path", "Online encoding", online_title)
            assert_storage("dataset-grid-card", "cached-text", "grid-card-path", "text/precomputed", cached["cache_dir"])
            self.assertIn("Lead GPU", driver.find_element(By.ID, "datasets-tab-content").text)
            self.assertFalse(driver.find_elements(By.CSS_SELECTOR, '[data-dataset-id="other-run-images"]'))

            driver.execute_script("Alpine.store('trainer').switchDataLoaderMode('json')")
            controls = "#dataloaderSection .mode-switcher button, #dataloaderSection .dataset-actions-row button"
            json_editor_locator = (By.CSS_SELECTOR, "#dataloaderSection .json-editor-container textarea")
            window_size = driver.get_window_size()
            for width in (1280, 390):
                driver.set_window_size(width, window_size["height"])
                self.assertEqual(driver.execute_script("return matchMedia('(max-width: 768px)').matches"), width <= 768)
                wait.until(EC.visibility_of_element_located(grid_row))
                self.assertFalse(any(button.is_displayed() for button in driver.find_elements(By.CSS_SELECTOR, controls)))
                self.assertFalse(driver.find_elements(*json_editor_locator))
            driver.set_window_size(window_size["width"], window_size["height"])

            expected = [{**updated, "aws_endpoint_url": endpoint, "aws_region_name": "us-east-2"}, online, cached]
            click((By.XPATH, '//div[@id="datasets-tab-content"]//button[normalize-space()="Pull locally"]'))
            enable = (By.XPATH, '//button[normalize-space()="Enable local copy"]')
            wait.until(EC.element_to_be_clickable(enable))
            worker.result(timeout=5)
            requests.post(
                f"{self.base_url}/api/workers/job/{job_id}/status",
                json={"status": "completed"},
                headers={"X-Worker-Token": f"{job_id}-token"},
                timeout=5,
            ).raise_for_status()
            snapshot = requests.get(
                f"{self.base_url}/api/datasets/remote-config",
                params={"environment": remote_environment, "job_id": job_id},
                timeout=5,
            )
            snapshot.raise_for_status()
            self.assertEqual(snapshot.json()["source"], "snapshot")
            self.assertEqual(snapshot.json()["datasets"], expected)

            local_copy = remote_dir / "multidatabackend.worker.json"
            self.assertEqual(json.loads(local_copy.read_text()), expected)
            self.assertEqual(
                json.loads((remote_dir / dataset_file).read_text()), [{"id": "stale-local-copy", "type": "local"}]
            )
            self.assertFalse(driver.find_elements(*json_editor_locator))
            self.assertEqual(json.loads((remote_dir / "config.json").read_text()), model_config)

            click(enable)
            save = (By.CSS_SELECTOR, '[aria-label="Save dataset configuration"]')
            wait.until(EC.element_to_be_clickable(save))
            self.assertEqual(
                json.loads((remote_dir / "config.json").read_text())["data_backend_config"],
                f"{remote_environment}/{local_copy.name}",
            )
            driver.execute_script("Alpine.$data(document.querySelector('.dashboard-wrapper')).eventDockCollapsed = true")
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".toast.show")))
            click((By.CSS_SELECTOR, "#dataloaderSection .mode-switcher button:nth-child(2)"))
            json_editor = wait.until(EC.visibility_of_element_located(json_editor_locator))
            self.assertIsNone(json_editor.get_dom_attribute("readonly"))
            edited = json.loads(json_editor.get_property("value"))
            edited[0]["id"] = "local-edited-images"
            driver.execute_script(
                """
                const fetch = window.fetch;
                window.fetch = async (url, options) => {
                    const response = await fetch(url, options);
                    if (url === '/api/datasets/plan' && options?.method === 'POST') {
                        window.datasetSaveResponse = {ok: response.ok, body: await response.clone().json()};
                    }
                    return response;
                };
                arguments[0].value = arguments[1];
                arguments[0].dispatchEvent(new Event('input', {bubbles: true}));
                """,
                json_editor,
                json.dumps(edited),
            )
            click((By.CSS_SELECTOR, "#dataloaderSection .json-actions [data-save-dataset]"))
            response = wait.until(lambda d: d.execute_script("return window.datasetSaveResponse"))
            self.assertTrue(response["ok"], response["body"])
            saved = json.loads(local_copy.read_text())[0]
            self.assertEqual(saved["id"], "local-edited-images")
            self.assertEqual(saved["aws_endpoint_url"], endpoint)
            self.assertEqual(saved["aws_region_name"], "us-east-2")
            self.assertNotIn("aws_secret_access_key", saved)
            driver.refresh()
            self.dismiss_onboarding(driver)
            wait.until(EC.element_to_be_clickable(save))
            self.assertFalse(driver.find_element(*dialog).is_displayed())

            self.assertTrue(
                driver.execute_async_script(
                    "Alpine.store('trainer').switchEnvironment(arguments[0]).then(arguments[1])", "default"
                )
            )
            self.dismiss_onboarding(driver)
            wait.until(EC.presence_of_element_located((By.ID, "datasets-tab-content")))
            driver.execute_script("document.querySelector('#datasets-tab-content .hero-dismiss-btn')?.click()")
            builder = wait.until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, "#dataloaderSection .mode-switcher button:nth-child(1)"))
            )
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'})", builder)
            builder.click()
            local_card = (By.CSS_SELECTOR, '.dataset-grid-card[data-dataset-id="local-images"]')
            wait.until(EC.visibility_of_element_located(local_card))
            self.assertFalse(driver.find_elements(*row))
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, '[aria-label="Save dataset configuration"]')))

        self.for_each_browser("remote_environment_datasets", scenario)


class DatasetSaveActiveRunTestCase(_TrainingWorkerFixture, _TrainerPageMixin, WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    MAX_BROWSERS = 1

    def test_dataset_save_warns_to_restart_the_active_remote_run(self):
        self.seed_defaults()
        job_id = "dataset-save-active"
        self.register_job(job_id, "Worker", "H200", config_name="default", group={"worker_id": None})
        dataset_path = self.config_dir / "default" / "multidatabackend.json"
        original = [
            {
                "id": "webshart-images",
                "type": "webshart",
                "dataset_type": "image",
                "source": "org/dataset",
                "caption_strategy": "webshart",
                "metadata_backend": "webshart",
                "resolution": 256,
                "resolution_type": "pixel",
            }
        ]
        dataset_path.write_text(json.dumps(original))

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#datasets")
            wait = WebDriverWait(driver, 20)
            wait.until(
                lambda d: d.execute_script("return window.Alpine?.store('trainer')?.datasets[0]?.id === 'webshart-images'")
            )
            self.dismiss_onboarding(driver)
            driver.execute_script(
                """
                const original = window.showToast;
                window.datasetSaveMessages = [];
                window.showToast = (message, severity, ...args) => {
                    window.datasetSaveMessages.push([message, severity]);
                    return original(message, severity, ...args);
                };
                Alpine.store('trainer').datasets[0].source = 'org/updated-dataset';
                """
            )
            button = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, '[aria-label="Save dataset configuration"]')))
            self.dismiss_onboarding(driver)
            button.click()
            wait.until(
                lambda d: d.execute_script(
                    "return window.datasetSaveMessages.some(([message, severity]) => severity === 'warning' && "
                    "message.includes('Restart the active training run'));"
                )
            )
            self.assertEqual(json.loads(dataset_path.read_text())[0]["source"], "org/updated-dataset")

        self.for_each_browser("restart_notice_on_dataset_save", scenario)


class DatasetViewerSourceShardsTestCase(_ImagesEnabledBrowserMixin, _TrainerPageMixin, WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    MAX_BROWSERS = 1

    def test_viewer_filters_shards_and_pages_selected_samples_without_preparation(self):
        self.seed_defaults()
        source = self.home_path / "viewer-shard-source"
        source.mkdir()
        for index in range(55):
            (source / f"shard-{index:03d}.parquet").touch()
        import io

        import pyarrow as pa
        import pyarrow.parquet as pq
        from PIL import Image

        with io.BytesIO() as buffer:
            Image.new("RGB", (640, 320), "red").save(buffer, format="PNG")
            payload = buffer.getvalue()
        pq.write_table(pa.table({"image": [payload, None] + [payload] * 11}), source / "shard-017.parquet")
        pq.write_table(pa.table({"image": [payload]}), source / "special.parquet")
        plan = [
            {
                "id": "viewer-shards",
                "type": "webshart",
                "dataset_type": "image",
                "source": str(source),
                "resolution": 256,
                "caption_strategy": "webshart",
                "metadata_backend": "webshart",
                "webshart": {"format": "parquet"},
            }
        ]
        (self.config_dir / "default" / "multidatabackend.json").write_text(json.dumps(plan))

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#datasets")
            wait = WebDriverWait(driver, 25)
            viewer_button = wait.until(EC.element_to_be_clickable((By.ID, "dataset-tab-viewer")))
            self.dismiss_onboarding(driver)
            viewer_button.click()
            driver.execute_script(
                """
                const fetch = window.fetch;
                window.viewerScanRequests = 0;
                window.fetch = (url, options) => {
                    if (new URL(url, window.location.origin).pathname.startsWith('/api/datasets/scan')
                        && options?.method === 'POST') window.viewerScanRequests++;
                    return fetch(url, options);
                };
                """
            )
            card = wait.until(
                EC.element_to_be_clickable(
                    (By.XPATH, "//div[contains(@class,'viewer-card-header')][.//span[text()='viewer-shards']]")
                )
            )
            self.dismiss_onboarding(driver)
            card.click()
            panel = (By.CSS_SELECTOR, '[aria-label="Source shards"]')
            wait.until(EC.text_to_be_present_in_element(panel, "of 56 shards"))
            wait.until(EC.text_to_be_present_in_element(panel, "shard-049.parquet"))
            self.assertNotIn("special.parquet", driver.find_element(*panel).text)
            next_page = wait.until(
                EC.element_to_be_clickable((By.XPATH, "//section[@aria-label='Source shards']//button[text()='Next']"))
            )
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'})", next_page)
            next_page.click()
            wait.until(EC.text_to_be_present_in_element(panel, "special.parquet"))
            field = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, 'input[aria-label="Filter shards"]')))
            field.send_keys("ShArD-017")
            wait.until(EC.text_to_be_present_in_element(panel, "of 1 matching shard"))
            wait.until(EC.text_to_be_present_in_element(panel, "shard-017.parquet"))
            self.assertNotIn("special.parquet", driver.find_element(*panel).text)
            shard = wait.until(EC.element_to_be_clickable((By.XPATH, "//button[text()='shard-017.parquet']")))
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'})", shard)
            shard.click()
            samples = (By.CSS_SELECTOR, '[aria-label="Shard samples"]')
            wait.until(EC.text_to_be_present_in_element(samples, "1–12 of 13"))
            image_selector = (By.CSS_SELECTOR, '[aria-label="Shard samples"] img')
            wait.until(lambda d: len(d.find_elements(*image_selector)) == 11)
            self.assertTrue(driver.find_element(*image_selector).get_attribute("src").startswith("data:image/jpeg;base64,"))
            trigger = driver.find_element(By.CSS_SELECTOR, '[aria-label="Preview Row 1"]')
            self.assertFalse(
                driver.execute_script(
                    "return performance.getEntriesByType('resource').some(entry => entry.name.includes('/viewer/shard-preview?'))"
                )
            )
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'})", trigger)
            trigger.send_keys(Keys.ENTER)
            lightbox = (By.ID, "event-lightbox")
            wait.until(EC.visibility_of_element_located(lightbox))

            def preview_loaded(browser, name, offset):
                return browser.execute_script(
                    """
                    const image = document.querySelector('#event-lightbox .event-lightbox-image');
                    return image.alt === arguments[0] && image.naturalWidth === 640
                        && new URL(image.src).searchParams.get('offset') === arguments[1];
                    """,
                    name,
                    str(offset),
                )

            wait.until(lambda d: preview_loaded(d, "Row 1", 0))
            driver.switch_to.active_element.send_keys(Keys.ARROW_RIGHT)
            wait.until(lambda d: preview_loaded(d, "Row 3", 2))
            driver.switch_to.active_element.send_keys(Keys.ESCAPE)
            wait.until(EC.invisibility_of_element_located(lightbox))
            self.assertEqual(driver.switch_to.active_element, trigger)
            next_samples = wait.until(EC.element_to_be_clickable((By.XPATH, "//button[text()='Next samples']")))
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'})", next_samples)
            next_samples.click()
            wait.until(EC.text_to_be_present_in_element(samples, "Row 13"))
            self.assertEqual(len(driver.find_elements(*image_selector)), 1)
            field.send_keys(Keys.END, Keys.BACKSPACE * len("ShArD-017"), "special")
            other = wait.until(EC.element_to_be_clickable((By.XPATH, "//button[text()='special.parquet']")))
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'})", other)
            other.click()
            wait.until(EC.text_to_be_present_in_element(samples, "1–1 of 1"))
            self.assertNotIn("Row 13", driver.find_element(*samples).text)
            close = driver.find_element(By.CSS_SELECTOR, '[aria-label="Close shard samples"]')
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'})", close)
            close.click()
            wait.until(EC.invisibility_of_element_located(samples))
            self.assertEqual(driver.execute_script("return window.viewerScanRequests"), 0)

        self.for_each_browser("browse_source_shards", scenario)


class DatasetViewerRevisionTestCase(_TrainerPageMixin, WebUITestCase):
    MAX_BROWSERS = 1

    def test_viewer_ignores_delayed_summaries_from_the_previous_environment(self) -> None:
        self.seed_defaults()

        def scenario(driver, _browser):
            trainer = self._trainer_page(driver)
            trainer.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer.switch_to_datasets_tab()
            trainer.wait_for_tab("datasets")
            wait = WebDriverWait(driver, 15)
            wait.until(EC.element_to_be_clickable((By.ID, "dataset-tab-viewer"))).click()
            result = driver.execute_async_script(
                """
                const done = arguments[0];
                const view = Alpine.$data(document.querySelector('[x-data="datasetViewerComponent()"]'));
                const originalFetch = window.fetch;
                const response = data => new Response(JSON.stringify(data));
                let resolveOld;
                let pending = true;
                window.fetch = (url, options) => {
                    const path = new URL(url, window.location.origin).pathname;
                    if (path.endsWith('/viewer/summaries')) {
                        if (pending) {
                            pending = false;
                            return new Promise(resolve => { resolveOld = resolve; });
                        }
                        return Promise.resolve(response([{dataset_id: 'new-plan', has_cache: false}]));
                    }
                    if (path.endsWith('/viewer/graph')) return Promise.resolve(response(null));
                    return originalFetch(url, options);
                };
                const old = view.loadAllSummaries();
                window.dispatchEvent(new CustomEvent('environment-changed'));
                (async () => {
                    const deadline = Date.now() + 5000;
                    while (view.loading && Date.now() < deadline)
                        await new Promise(resolve => setTimeout(resolve, 20));
                    resolveOld(response([{dataset_id: 'old-plan', has_cache: false}]));
                    await old;
                    done(view.datasets.map(dataset => dataset.dataset_id));
                })();
                """
            )
            self.assertEqual(result, ["new-plan"])

        self.for_each_browser("test_viewer_ignores_delayed_summaries_from_the_previous_environment", scenario)

    def test_scan_progress_ignores_stale_events_and_waits_for_worker_shutdown(self) -> None:
        self.seed_defaults()

        def scenario(driver, _browser):
            trainer = self._trainer_page(driver)
            trainer.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer.switch_to_datasets_tab()
            trainer.wait_for_tab("datasets")
            wait = WebDriverWait(driver, 15)
            wait.until(EC.element_to_be_clickable((By.ID, "dataset-tab-viewer"))).click()
            driver.execute_async_script(
                """
                const done = arguments[0];
                const view = Alpine.$data(document.querySelector('[x-data="datasetViewerComponent()"]'));
                window.scanFixture = {
                    active: true, plan_scope: 'current-plan', job_id: 'current-job', dataset_id: 'photos',
                    status: 'running', current: 2, total: 10,
                };
                const originalFetch = window.fetch;
                window.fetch = (url, options) => {
                    const target = new URL(url, window.location.origin);
                    const response = body => Promise.resolve(new Response(JSON.stringify(body)));
                    if (target.pathname.endsWith('/scan/active') || target.pathname.endsWith('/scan/status'))
                        return response(window.scanFixture);
                    if (target.pathname.endsWith('/scan/cancel')) {
                        window.cancelledScan = target.searchParams.get('job_id');
                        window.scanFixture = {...window.scanFixture, status: 'cancelling'};
                        return response({cancelled: true});
                    }
                    return originalFetch(url, options);
                };
                view._checkActiveScan().then(done);
                """
            )
            cancel = (By.CSS_SELECTOR, "button[aria-label='Cancel dataset scan']")
            button = wait.until(EC.element_to_be_clickable(cancel))
            driver.execute_script(
                """
                for (const overrides of [{job_id: 'previous-job'}, {plan_scope: 'previous-plan'}]) {
                    window.dispatchEvent(new CustomEvent('sse:dataset_scan', {
                        detail: {...window.scanFixture, ...overrides, status: 'completed'},
                    }));
                }
                """
            )
            self.assertTrue(button.is_displayed())
            button.click()
            wait.until(lambda d: not d.find_element(*cancel).is_enabled())
            self.assertTrue(button.is_displayed())
            self.assertEqual(driver.execute_script("return window.cancelledScan;"), "current-job")
            driver.execute_script(
                """
                window.scanFixture = {...window.scanFixture, status: 'cancelled'};
                window.dispatchEvent(new CustomEvent('sse:connected'));
                """
            )
            wait.until(EC.invisibility_of_element_located(cancel))

        self.for_each_browser("test_scan_progress_ignores_stale_events_and_waits_for_worker_shutdown", scenario)

    def test_text_cache_actions_follow_each_datasets_saved_store(self) -> None:
        root = self.home_path / "cache-capabilities"
        root.mkdir()
        plan = []
        for name in ("cached", "online"):
            plan.extend(
                [
                    {"id": name, "type": "local", "instance_data_dir": str(root), "text_embeds": name + "-store"},
                    {
                        "id": name + "-store",
                        "type": "local",
                        "dataset_type": "text_embeds",
                        "cache_dir": str(root / name),
                        "text_cache_encode_only": name == "online",
                    },
                ]
            )
            (root / f"aspect_ratio_bucket_indices_{name}.json").write_text(
                json.dumps({"aspect_ratio_bucket_indices": {"square": ["image.jpg"]}})
            )
        (self.config_dir / "default" / "multidatabackend.json").write_text(json.dumps(plan))
        self.seed_defaults()

        def scenario(driver, _browser):
            trainer = self._trainer_page(driver)
            trainer.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer.switch_to_datasets_tab()
            trainer.wait_for_tab("datasets")
            wait = WebDriverWait(driver, 15)
            wait.until(EC.element_to_be_clickable((By.ID, "dataset-tab-viewer"))).click()
            for dataset_id, enabled in (("online", False), ("cached", True)):
                card = f"//div[contains(@class,'viewer-dataset-card')][div[contains(@class,'viewer-card-header')]//span[normalize-space(.)='{dataset_id}']]"
                wait.until(
                    EC.element_to_be_clickable((By.XPATH, card + "/div[contains(@class,'viewer-card-header')]"))
                ).click()
                button = wait.until(
                    EC.visibility_of_element_located((By.XPATH, card + "//button[contains(., 'Text Embeds')]"))
                )
                wait.until(lambda _d: button.is_enabled() == enabled)
                if not enabled:
                    self.assertIn("Encode-only", button.get_attribute("title"))
            status = driver.execute_async_script(
                """
                const done = arguments[0];
                fetch('/api/datasets/cache/start', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({dataset_id: 'online', cache_type: 'text_embeds'}),
                }).then(response => done(response.status)).catch(error => done(String(error)));
                """
            )
            self.assertEqual(status, 422)

        self.for_each_browser("test_text_cache_actions_follow_each_datasets_saved_store", scenario)

    def test_cache_progress_stays_bound_to_the_active_job_until_shutdown(self) -> None:
        self.seed_defaults()

        def scenario(driver, _browser):
            trainer = self._trainer_page(driver)
            trainer.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer.switch_to_datasets_tab()
            trainer.wait_for_tab("datasets")
            wait = WebDriverWait(driver, 15)
            wait.until(EC.element_to_be_clickable((By.ID, "dataset-tab-viewer"))).click()
            driver.execute_async_script(
                """
                const done = arguments[0];
                const view = Alpine.$data(document.querySelector('[x-data="datasetViewerComponent()"]'));
                window.cacheFixture = {
                    active: true, job_id: 'active-job', dataset_id: 'images', cache_type: 'vae',
                    status: 'running', stage: 'Preparing latents', current: 3, total: 10,
                };
                const originalFetch = window.fetch;
                window.fetch = (url, options) => {
                    const target = new URL(url, window.location.origin);
                    const response = body => Promise.resolve(new Response(JSON.stringify(body)));
                    if (target.pathname.endsWith('/cache/active')) return response(window.cacheFixture);
                    if (target.pathname.endsWith('/cache/status')) return response(window.cacheFixture);
                    if (target.pathname.endsWith('/cache/cancel')) {
                        window.cancelledJob = target.searchParams.get('job_id');
                        window.cacheFixture = {...window.cacheFixture, status: 'cancelling', stage: 'Cancelling'};
                        return response({cancelled: true});
                    }
                    return originalFetch(url, options);
                };
                view._checkActiveCacheJob().then(done);
                """
            )
            cancel = (By.CSS_SELECTOR, "button[aria-label='Cancel cache preparation']")
            button = wait.until(EC.element_to_be_clickable(cancel))
            driver.execute_script(
                """
                window.dispatchEvent(new CustomEvent('sse:dataset_cache', {
                    detail: {job_id: 'old-job', status: 'completed'},
                }));
                """
            )
            self.assertTrue(button.is_displayed())
            button.click()
            wait.until(lambda d: not d.find_element(*cancel).is_enabled())
            self.assertTrue(button.is_displayed())
            self.assertEqual(driver.execute_script("return window.cancelledJob;"), "active-job")
            driver.execute_script(
                """
                window.cacheFixture = {...window.cacheFixture, status: 'cancelled'};
                window.dispatchEvent(new CustomEvent('sse:connected'));
                """
            )
            wait.until(EC.invisibility_of_element_located(cancel))

        self.for_each_browser("test_cache_progress_stays_bound_to_the_active_job_until_shutdown", scenario)

    def test_delayed_thumbnail_response_does_not_change_another_dataset(self) -> None:
        root = self.home_path / "viewer-race"
        root.mkdir()
        datasets = []
        for name in ("first", "second"):
            datasets.append({"type": "local", "id": name, "dataset_type": "image", "instance_data_dir": str(root)})
            (root / f"aspect_ratio_bucket_indices_{name}.json").write_text(
                json.dumps({"aspect_ratio_bucket_indices": {"square": [f"{name}.jpg"]}})
            )
        (self.config_dir / "default" / "multidatabackend.json").write_text(json.dumps(datasets))
        self.seed_defaults()

        def scenario(driver, _browser):
            trainer = self._trainer_page(driver)
            trainer.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer.switch_to_datasets_tab()
            trainer.wait_for_tab("datasets")
            wait = WebDriverWait(driver, 15)
            wait.until(EC.element_to_be_clickable((By.ID, "dataset-tab-viewer"))).click()
            wait.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, ".viewer-card-header")) == 2)
            for status in (409, 200):
                driver.execute_script(
                    """
                    const view = Alpine.$data(document.querySelector('[x-data="datasetViewerComponent()"]'));
                    const originalFetch = window.fetch;
                    window.fetch = (url, options) => {
                        const target = new URL(url, window.location.origin);
                        if (target.pathname.endsWith('/thumbnails') && target.searchParams.get('dataset_id') === 'first') {
                            window.fetch = originalFetch;
                            return new Promise(resolve => {
                                window.releaseFirstRequest = () => resolve(new Response(
                                    '[{"path":"old.jpg","filename":"old.jpg"}]',
                                    {status: arguments[0], headers: {'Content-Type': 'application/json'}}
                                ));
                            });
                        }
                        return originalFetch(url, options);
                    };
                    view.toggleDataset('first');
                    window.firstRequest = view.selectBucket('first', view.datasets[0].buckets[0]);
                    view.toggleDataset('second');
                    view.selectBucket('second', view.datasets[1].buckets[0]);
                    """,
                    status,
                )
                selectors = (By.CSS_SELECTOR, ".viewer-thumbnail-label")
                wait.until(lambda d: any(label.text == "second.jpg" for label in d.find_elements(*selectors)))
                driver.execute_async_script(
                    """
                    const done = arguments[0];
                    window.releaseFirstRequest();
                    window.firstRequest.then(done);
                    """
                )
                self.assertEqual([label.text for label in driver.find_elements(*selectors) if label.text], ["second.jpg"])
                self.assertEqual(len(driver.find_elements(By.CSS_SELECTOR, ".viewer-bucket-btn.active")), 1)

        self.for_each_browser("test_delayed_thumbnail_response_does_not_change_another_dataset", scenario)

    def test_conditioning_pairs_keep_the_selected_link_and_view(self) -> None:
        root = self.home_path / "viewer-pairs"
        root.mkdir()
        datasets = [
            {"type": "local", "id": "source", "conditioning_data": ["first", "second"]},
            {"type": "local", "id": "first", "dataset_type": "conditioning"},
            {"type": "local", "id": "second", "dataset_type": "conditioning"},
        ]
        for config in datasets:
            config["instance_data_dir"] = str(root)
            (root / f"aspect_ratio_bucket_indices_{config['id']}.json").write_text(
                json.dumps({"aspect_ratio_bucket_indices": {"square": ["image.jpg"]}})
            )
        (self.config_dir / "default" / "multidatabackend.json").write_text(json.dumps(datasets))
        self.seed_defaults()

        def scenario(driver, _browser):
            trainer = self._trainer_page(driver)
            trainer.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer.switch_to_datasets_tab()
            trainer.wait_for_tab("datasets")
            wait = WebDriverWait(driver, 15, ignored_exceptions=(StaleElementReferenceException,))
            wait.until(EC.element_to_be_clickable((By.ID, "dataset-tab-viewer"))).click()
            wait.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, ".viewer-card-header")) == 3)
            self.dismiss_onboarding(driver)
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".onboarding-overlay")))

            def click_when_visible(locator):
                def click(driver):
                    element = EC.element_to_be_clickable(locator)(driver)
                    if not element:
                        return False
                    driver.execute_script("arguments[0].click();", element)
                    return True

                wait.until(click)

            viewer_card = "//div[contains(@class,'viewer-dataset-card')][div[contains(@class,'viewer-card-header')]//span[normalize-space(.)='source']]"
            click_when_visible((By.XPATH, viewer_card + "/div[contains(@class,'viewer-card-header')]"))
            driver.execute_script(
                """
                window.pairRequests = [];
                const originalFetch = window.fetch;
                window.fetch = (url, options) => {
                    const target = new URL(url, window.location.origin);
                    const response = body => new Response(JSON.stringify(body), {
                        headers: {'Content-Type': 'application/json'},
                    });
                    if (target.pathname.endsWith('/conditioning-pairs')) {
                        const query = Object.fromEntries(target.searchParams);
                        window.pairRequests.push(query);
                        if (query.conditioning_id === 'first') {
                            return new Promise(resolve => {
                                window.releaseFirstPair = () => resolve(new Response('{}', {status: 409}));
                            });
                        }
                        return Promise.resolve(response({
                            source_total: 12,
                            source_view_revision: 'source-view',
                            conditioning_view_revision: 'second-view',
                            pairs: [{source_path: 'source.jpg', conditioning_path: 'page-' + query.offset + '.jpg'}],
                        }));
                    }
                    if (target.pathname.endsWith('/file-metadata') || target.pathname.endsWith('/preview')) {
                        window.detailQuery = Object.fromEntries(target.searchParams);
                        return Promise.resolve(response({
                            path: window.detailQuery.file_path,
                            found: true,
                            metadata_editable: window.detailQuery.dataset_id !== 'first',
                            metadata_revision: 'file-revision',
                            view_revision: window.detailQuery.view_revision,
                        }));
                    }
                    if (target.pathname.endsWith('/rebuild-metadata')) {
                        window.rebuildRequest = JSON.parse(options.body);
                        return new Promise(resolve => {
                            window.releaseRebuild = () => resolve(response({rebuilt: true}));
                        });
                    }
                    return originalFetch(url, options);
                };
                for (const name of ['first', 'second']) {
                    const buttons = arguments[0].querySelectorAll('.viewer-bucket-btn');
                    [...buttons].find(button => button.textContent.trim() === name).click();
                }
                """,
                wait.until(EC.presence_of_element_located((By.XPATH, viewer_card))),
            )
            self.assertEqual(
                driver.execute_script("return window.pairRequests.map(p => p.conditioning_id);"), ["first", "second"]
            )
            next_page = viewer_card + "//button[@aria-label='Next conditioning pairs']"
            click_when_visible((By.XPATH, next_page))
            second_detail = (
                By.XPATH,
                viewer_card + "//*[contains(@class,'viewer-pair-thumb') and contains(.,'page-6.jpg')]",
            )
            wait.until(EC.element_to_be_clickable(second_detail))
            driver.execute_async_script("window.releaseFirstPair(); setTimeout(arguments[0], 30);")
            click_when_visible(second_detail)
            requests = driver.execute_script("return window.pairRequests;")
            self.assertEqual([entry["conditioning_id"] for entry in requests], ["first", "second", "second"])
            self.assertEqual(requests[-1]["offset"], "6")
            self.assertEqual(requests[-1]["source_view_revision"], "source-view")
            self.assertEqual(requests[-1]["conditioning_view_revision"], "second-view")
            self.assertEqual(
                driver.execute_script("return window.detailQuery;"),
                {"dataset_id": "second", "file_path": "page-6.jpg", "view_revision": "second-view"},
            )
            click_when_visible((By.XPATH, "//button[@type='button' and contains(., 'Rebuild Metadata')]"))
            self.assertEqual(
                driver.execute_script("return window.rebuildRequest;"),
                {
                    "dataset_id": "second",
                    "file_path": "page-6.jpg",
                    "view_revision": "second-view",
                    "metadata_revision": "file-revision",
                },
            )
            self.assertEqual(
                driver.execute_async_script(
                    """
                    const done = arguments[0];
                    const view = Alpine.$data(document.querySelector('[x-data="datasetViewerComponent()"]'));
                    view.showFileDetail('first', 'other.jpg').then(() => {
                        window.releaseRebuild();
                        setTimeout(() => done(view.selectedFile?.path), 30);
                    }).catch(error => done(String(error)));
                    """
                ),
                "other.jpg",
            )
            self.assertEqual(driver.execute_script("return window.detailQuery.file_path;"), "other.jpg")
            self.assertTrue(
                wait.until(EC.invisibility_of_element_located((By.XPATH, "//button[contains(., 'Rebuild Metadata')]")))
            )

        self.for_each_browser("test_conditioning_pairs_keep_the_selected_link_and_view", scenario)

    def test_replaced_view_refreshes_bucket_choices_from_bucket_and_file(self) -> None:
        from simpletuner.helpers.metadata.backends.webshart_membership import write_membership

        root = self.home_path / "viewer-data"
        root.mkdir(exist_ok=True)
        source = root / "source"
        source.mkdir()
        config = {
            "type": "webshart",
            "id": "indexed",
            "dataset_type": "image",
            "conditioning_data": ["reference"],
            "caption_strategy": "textfile",
            "webshart": {"source": str(source), "cache_dir": str(root), "format": "parquet", "manifest": "dataset.json"},
        }
        (self.config_dir / "default" / "multidatabackend.json").write_text(json.dumps([config]))
        publication = root / "aspect_ratio_bucket_indices_source_0123456789abcdef_indexed.json"
        properties = {"config": config, "geometry_format": "sqlite-v1", "physical_rows": 3}
        write_membership(publication, {"square": ["partial"]}, {**properties, "scan_in_progress": True})
        self.seed_defaults()

        def scenario(driver, _browser):
            trainer = self._trainer_page(driver)
            trainer.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer.switch_to_datasets_tab()
            trainer.wait_for_tab("datasets")
            wait = WebDriverWait(driver, 15)
            wait.until(EC.element_to_be_clickable((By.ID, "dataset-tab-viewer"))).click()
            status = (By.CSS_SELECTOR, ".viewer-preparation-status")
            wait.until(EC.text_to_be_present_in_element(status, "Scan incomplete"))
            self.assertFalse(
                any(element.is_displayed() for element in driver.find_elements(By.CSS_SELECTOR, ".viewer-bucket-btn"))
            )
            write_membership(publication, {"square": ["old"]}, properties)
            driver.execute_async_script(
                """
                const viewer = Alpine.$data(document.querySelector('[x-data="datasetViewerComponent()"]'));
                viewer.loadAllSummaries().then(arguments[0]);
                """
            )
            wait.until(EC.text_to_be_present_in_element(status, "Cached"))
            wait.until(
                EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".viewer-prepared-count"), "1 accepted / 3 source rows")
            )
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".viewer-card-header"))).click()
            wait.until(lambda d: "Unavailable" in d.find_element(By.CSS_SELECTOR, ".viewer-dataset-card").text)
            bucket_selector = (By.CSS_SELECTOR, ".viewer-bucket-list .viewer-bucket-btn")
            bucket = wait.until(EC.element_to_be_clickable(bucket_selector))
            self.assertIn("square", bucket.text)
            write_membership(publication, {"wide": ["new"]}, properties)
            bucket.click()
            wait.until(lambda d: "wide" in d.find_element(By.CSS_SELECTOR, ".viewer-bucket-list").text)
            self.assertFalse(driver.find_elements(By.CSS_SELECTOR, ".viewer-bucket-btn.active"))

            wait.until(EC.element_to_be_clickable(bucket_selector)).click()
            thumbnail = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".viewer-thumbnail-item")))
            self.assertIn("new", thumbnail.text)
            write_membership(publication, {"portrait": ["latest"]}, properties)
            driver.execute_script(
                """
                const originalFetch = window.fetch;
                window.fetch = (url, options) => {
                    const target = new URL(url, window.location.origin);
                    if (target.pathname.endsWith('/file-metadata') || target.pathname.endsWith('/preview')) {
                        return Promise.resolve(new Response('{}', {status: 200}));
                    }
                    if (target.pathname.endsWith('/conditioning-match')) {
                        window.fetch = originalFetch;
                        window.matchRevision = target.searchParams.get('view_revision');
                        return Promise.resolve(new Response('{}', {status: 409}));
                    }
                    return originalFetch(url, options);
                };
                """
            )
            thumbnail.click()
            wait.until(lambda d: "portrait" in d.find_element(By.CSS_SELECTOR, ".viewer-bucket-list").text)
            self.assertFalse(driver.find_elements(By.CSS_SELECTOR, ".viewer-bucket-btn.active"))
            self.assertTrue(driver.execute_script("return Boolean(window.matchRevision);"))

        self.for_each_browser("test_replaced_view_refreshes_bucket_choices_from_bucket_and_file", scenario)


class DatasetCaptioningTabSmokeTestCase(_TrainerPageMixin, WebUITestCase):
    """Dataset Captioning sub-tab should initialize without Alpine wiring errors."""

    MAX_BROWSERS = 1

    def test_captioning_subtab_initializes(self) -> None:
        dataset_dir = self.home_path / "caption-images"
        dataset_dir.mkdir(parents=True, exist_ok=True)
        default_env_dir = self.config_dir / "default"
        (default_env_dir / "multidatabackend.json").write_text(
            json.dumps(
                [
                    {
                        "id": "caption-smoke",
                        "type": "local",
                        "dataset_type": "image",
                        "instance_data_dir": str(dataset_dir),
                    },
                    {"id": "remote-caption-smoke", "type": "webshart", "dataset_type": "image", "source": "s3://images"},
                ]
            ),
            encoding="utf-8",
        )
        self.seed_defaults()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_datasets_tab()
            trainer_page.wait_for_tab("datasets")

            captioning_button = WebDriverWait(driver, 10).until(
                EC.element_to_be_clickable((By.ID, "dataset-tab-captioning"))
            )
            captioning_button.click()

            def captioning_panel_ready(active_driver):
                return active_driver.execute_script(
                    """
                    const root = document.querySelector('[x-data="datasetCaptioningComponent()"]');
                    if (!root) return false;
                    const text = root.innerText || '';
                    return text.includes('Captioning')
                        && (
                            text.includes("pip install 'simpletuner[captioning]'")
                            || text.includes('No image datasets are available')
                            || !!root.querySelector('button[type="submit"]')
                        );
                    """
                )

            self.assertTrue(
                WebDriverWait(driver, 10).until(captioning_panel_ready),
                "Captioning sub-tab did not initialize",
            )
            dataset_options = driver.execute_async_script(
                """
                const done = arguments[0];
                const root = document.querySelector('[x-data="datasetCaptioningComponent()"]');
                const component = Alpine.$data(root);
                component.capabilities.eligible_dataset_ids = ['caption-smoke'];
                component.selectedDatasetId = 'remote-caption-smoke';
                component.loadDatasets().then(() => done({
                    options: component.datasets.map(dataset => dataset.dataset_id),
                    selected: component.selectedDatasetId,
                })).catch(error => done({error: error.message}));
                """
            )
            self.assertEqual(dataset_options, {"options": ["caption-smoke"], "selected": "caption-smoke"})

            raw_buttons = [
                button
                for button in driver.find_elements(By.XPATH, "//button[contains(., 'Raw Config')]")
                if button.is_displayed()
            ]
            if raw_buttons:
                raw_buttons[0].click()
                WebDriverWait(driver, 5).until(
                    EC.visibility_of_element_located((By.CSS_SELECTOR, 'textarea[x-model="rawConfig"]')),
                    message="Captioning raw config textarea did not become visible",
                )
            else:
                self.assertIn("pip install 'simpletuner[captioning]'", driver.page_source)

            scroll_state = driver.execute_async_script(
                """
                const done = arguments[0];
                const root = document.querySelector('[x-data="datasetCaptioningComponent()"]');
                const comp = root && window.Alpine && window.Alpine.$data ? window.Alpine.$data(root) : null;
                if (!root || !comp) {
                    done({ ready: false, reason: 'captioning component not found' });
                    return;
                }
                if (comp.statusPollTimer) {
                    clearInterval(comp.statusPollTimer);
                    comp.statusPollTimer = null;
                }
                comp.loading = false;
                comp.capabilities = { ready: true, installed: true, version: 'test' };
                comp.datasets = [{ dataset_id: 'caption-smoke', total_files: 1, config: { dataset_type: 'image' } }];
                comp.selectedDatasetId = 'caption-smoke';
                comp.captionJobs = [{ job_id: 'job-scroll', status: 'running', config_name: 'Captioning' }];
                comp.activeJobId = 'job-scroll';
                comp.autoScrollLogs = true;
                comp.jobLogs = Array.from({ length: 80 }, (_, idx) => `caption log line ${idx}`).join('\\n');
                comp.$nextTick(() => {
                    const viewer = root.querySelector('[x-ref="captioningLogViewer"]');
                    if (!viewer) {
                        done({ ready: false, reason: 'log viewer not rendered' });
                        return;
                    }
                    viewer.style.height = '80px';
                    viewer.style.maxHeight = '80px';
                    comp.scrollLogsAfterUpdate(true);
                    setTimeout(() => {
                        done({
                            ready: true,
                            scrollTop: viewer.scrollTop,
                            scrollHeight: viewer.scrollHeight,
                            clientHeight: viewer.clientHeight,
                            atBottom: viewer.scrollTop + viewer.clientHeight >= viewer.scrollHeight - 2
                        });
                    }, 100);
                });
                """
            )
            self.assertTrue(scroll_state.get("ready"), scroll_state)
            self.assertTrue(scroll_state.get("atBottom"), scroll_state)

        self.for_each_browser("test_captioning_subtab_initializes", scenario)


class JobQueueHeroTestCase(WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    MAX_BROWSERS = 1

    def test_aborted_prediction_shows_elapsed_time(self):
        import asyncio
        from unittest.mock import patch

        from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository

        with patch.dict(JobRepository._instances, clear=True):
            repo = JobRepository(self.home_path / ".simpletuner" / "cloud" / "jobs.db")
        job = UnifiedJob(
            "deadline-prediction",
            JobType.CLOUD,
            "replicate",
            "cancelled",
            None,
            "2026-01-01T00:00:00Z",
            completed_at="2026-01-01T00:14:59Z",
        )
        asyncio.run(repo.add(job))
        self.addCleanup(lambda: asyncio.run(repo.delete(job.job_id)))

        def scenario(driver, _):
            wait = WebDriverWait(driver, 15)
            driver.get(f"{self.base_url}/web/trainer#job_queue")
            row = wait.until(
                EC.element_to_be_clickable((By.XPATH, "//*[contains(@class,'job-queue-item')][contains(.,'deadline')]"))
            )
            self.dismiss_onboarding(driver)
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'})", row)
            row.click()
            elapsed = wait.until(
                EC.visibility_of_element_located((By.XPATH, "//*[text()='Elapsed since creation']/following-sibling::span"))
            )
            self.assertEqual(elapsed.text, "14m 59s")
            self.assertFalse(driver.find_elements(By.XPATH, "//*[@id='job-queue-tab-content']//*[text()='Duration']"))

        self.for_each_browser("aborted_prediction_elapsed", scenario)

    def test_dismissal_and_restore_survive_reload(self):
        queue_selector = "#job-queue-tab-content"
        hero = (By.CSS_SELECTOR, f"{queue_selector} .hero-cta")
        dismiss = (By.CSS_SELECTOR, f"{queue_selector} .hero-dismiss-btn")
        restore = (By.CSS_SELECTOR, f'{queue_selector} button[title="Show getting started guide"]')

        def is_dismissed():
            response = requests.get(f"{self.base_url}/api/cloud/hints", timeout=5)
            response.raise_for_status()
            return "job_queue_hero" in response.json()["dismissed_hints"]

        def scenario(driver, _):
            wait = WebDriverWait(driver, 15)

            def wait_for_queue():
                wait.until(
                    lambda d: d.execute_script(
                        "const queue = document.querySelector(arguments[0]);"
                        "return !!(queue && window.Alpine?.$data(queue).loaded);",
                        queue_selector,
                    )
                )
                self.dismiss_onboarding(driver)

            driver.get(f"{self.base_url}/web/trainer#job_queue")
            wait_for_queue()
            wait.until(EC.element_to_be_clickable(dismiss)).click()
            wait.until(EC.invisibility_of_element_located(hero))
            wait.until(lambda _: is_dismissed(), "The Job Queue dismissal did not reach the server")

            driver.refresh()
            wait_for_queue()
            self.assertFalse(driver.find_element(*hero).is_displayed())
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".queue-heading [x-ref='more']"))).click()
            wait.until(EC.element_to_be_clickable(restore)).click()
            wait.until(lambda _: not is_dismissed(), "The Job Queue restore did not reach the server")

            driver.refresh()
            wait_for_queue()
            wait.until(EC.visibility_of_element_located(hero))

        self.for_each_browser("job_queue_hero_dismissal", scenario)


class LocalJobQueueTestCase(WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    MAX_BROWSERS = 1

    def test_runtime_follows_queue_execution_and_period(self):
        import asyncio
        from datetime import timedelta
        from unittest.mock import patch

        from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository

        with patch.dict(JobRepository._instances, clear=True):
            repo = JobRepository(self.home_path / ".simpletuner" / "cloud" / "jobs.db")
        for key, provider, age, hours in (("old", None, 15, 1), ("here", "local", 1, 2), ("remote", "worker", 2, 3.5)):
            start = datetime.now(timezone.utc) - timedelta(days=age)
            job = UnifiedJob(
                key,
                JobType.LOCAL,
                provider,
                "completed",
                key,
                start.isoformat(),
                user_id=5102,
                started_at=start.isoformat(),
                completed_at=(start + timedelta(hours=hours)).isoformat(),
            )
            asyncio.run(repo.add(job))
            self.addCleanup(lambda key=key: asyncio.run(repo.delete(key)))

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#job_queue")
            wait = WebDriverWait(driver, 15)
            total = (By.CSS_SELECTOR, ".queue-runtime-total strong")
            wait.until(EC.visibility_of_element_located(total))
            self.dismiss_onboarding(driver)
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".job-queue-filters .queue-icon"))).click()
            user_filter = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, 'input[placeholder="User ID"]')))
            user_filter.send_keys("5102")
            wait.until(EC.text_to_be_present_in_element(total, "6.50 h"))
            for source, hours in (("local", "3.00 h"), ("worker", "3.50 h")):
                self.assertIn(hours, driver.find_element(By.CSS_SELECTOR, f".queue-runtime [data-source='{source}']").text)

            def click(selector):
                el = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))
                driver.execute_script("arguments[0].scrollIntoView({block:'center',behavior:'instant'})", el)
                el.click()

            click(".job-queue-filters .queue-icon")
            Select(driver.find_element(By.CSS_SELECTOR, ".queue-runtime select")).select_by_value("7")
            wait.until(EC.text_to_be_present_in_element(total, "5.50 h"))
            click(".job-queue-filters .queue-icon")
            Select(driver.find_element(By.ID, "queue-source")).select_by_value("local")
            execution = Select(wait.until(EC.visibility_of_element_located((By.ID, "queue-execution-filter"))))
            execution.select_by_value("local")
            wait.until(EC.text_to_be_present_in_element(total, "2.00 h"))
            execution.select_by_value("worker")
            wait.until(EC.text_to_be_present_in_element(total, "3.50 h"))
            Select(driver.find_element(By.ID, "queue-status")).select_by_value("failed")
            wait.until(EC.text_to_be_present_in_element(total, "0.00 h"))

        self.for_each_browser("queue_runtime", scenario)

    def test_stop_targets_only_the_clicked_local_run(self):
        import asyncio
        from unittest.mock import patch

        from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository

        with patch.dict(JobRepository._instances, clear=True):
            repo = JobRepository(self.home_path / ".simpletuner" / "cloud" / "jobs.db")
        for job_id, provider, status in (
            ("local-run", "local", "running"),
            ("local-start", None, "starting"),
            ("caption-job", "captionflow", "running"),
        ):
            job = UnifiedJob(job_id, JobType.LOCAL, provider, status, job_id, datetime.now(timezone.utc).isoformat())
            asyncio.run(repo.add(job))
            self.addCleanup(lambda job_id=job_id: asyncio.run(repo.delete(job_id)))

        def scenario(driver, _):
            driver.get(f"{self.base_url}/web/trainer#job_queue")
            wait = WebDriverWait(driver, 15)
            stop = (By.CSS_SELECTOR, '[aria-label="Stop training run"]')

            def row(job_id):
                return wait.until(
                    EC.visibility_of_element_located(
                        (By.XPATH, f"//div[contains(@class,'job-queue-item')][.//div[text()='{job_id}']]")
                    )
                )

            active = row("local-run")
            button = active.find_element(*stop)
            self.dismiss_onboarding(driver)
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".onboarding-overlay")))
            self.assertTrue(row("local-start").find_element(*stop).is_displayed())
            self.assertFalse(row("caption-job").find_elements(*stop))
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'})", button)
            button.click()
            wait.until(EC.alert_is_present()).dismiss()
            self.assertEqual(asyncio.run(repo.get("local-run")).status, "running")
            button.click()
            wait.until(EC.alert_is_present()).accept()
            wait.until(lambda _: active.find_elements(By.CSS_SELECTOR, ".status-cancelled"))
            self.assertFalse(active.find_elements(*stop))
            self.assertFalse(
                driver.execute_script("return Alpine.$data(document.getElementById('job-queue-tab-content')).mobileDetails")
            )
            self.assertEqual(asyncio.run(repo.get("local-run")).status, "cancelled")
            self.assertEqual(asyncio.run(repo.get("local-start")).status, "starting")

        self.for_each_browser("local_queue_stop", scenario)


class ClearVisibleJobsTestCase(WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    MAX_BROWSERS = 1

    def test_clear_confirms_snapshot_and_removes_only_job_owned_logs(self):
        import asyncio
        from unittest.mock import patch

        from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository

        with patch.dict(JobRepository._instances, clear=True):
            repo = JobRepository(self.home_path / ".simpletuner" / "cloud" / "jobs.db")
        output = self.home_path / "runs"

        def add(job_id, status, provider="local", user_id=5101):
            job = UnifiedJob(
                job_id,
                JobType.CLOUD if provider == "replicate" else JobType.LOCAL,
                provider,
                status,
                job_id,
                datetime.now(timezone.utc).isoformat(),
                user_id=user_id,
                output_url=str(output),
            )
            asyncio.run(repo.add(job))
            self.addCleanup(lambda: asyncio.run(repo.delete(job_id)))

        for index in range(203):
            add(f"older-{index}", "cancelled", "worker")
        asyncio.run(repo.update("older-0", {"started_at": "2026-01-01T00:00:00Z", "completed_at": "2026-01-01T01:30:00Z"}))
        add("finished-local", "completed")
        add("failed-worker", "failed", "worker")
        asyncio.run(repo.update("failed-worker", {"status": "failed"}, worker_log_tail="worker output"))
        add("hidden-cloud", "completed", "replicate", user_id=2)
        add("active-worker", "running", "worker")
        runtime = output / ".simpletuner_runtime"
        owned = runtime / "trainer_finished-local_12345678" / "stdout.log"
        other = runtime / "trainer_finished-local_other_12345678" / "stdout.log"
        shared = output / "debug.log"
        for path in (owned, other, shared):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("training output")

        def scenario(driver, _):
            wait = WebDriverWait(driver, 15, ignored_exceptions=(StaleElementReferenceException,))
            driver.get(f"{self.base_url}/web/trainer#job_queue")
            queue = wait.until(EC.visibility_of_element_located((By.ID, "job-queue-tab-content")))
            self.dismiss_onboarding(driver)
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".job-queue-filters .queue-icon"))).click()
            user_filter = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, 'input[placeholder="User ID"]')))
            user_filter.send_keys("5101")
            Select(driver.find_element(By.ID, "queue-source")).select_by_value("local")
            execution = Select(wait.until(EC.visibility_of_element_located((By.ID, "queue-execution-filter"))))
            rows = (By.CSS_SELECTOR, ".job-queue-item")
            execution.select_by_value("local")
            wait.until(
                lambda _: [row.find_element(By.CLASS_NAME, "job-name").text for row in queue.find_elements(*rows)]
                == ["finished-local"]
            )
            execution.select_by_value("worker")
            wait.until(
                lambda _: len(queue.find_elements(*rows)) == 100
                and len(queue.find_elements(By.CSS_SELECTOR, ".job-type-icon[title='GPU worker']")) == 100
            )
            runtime = (By.CSS_SELECTOR, ".queue-runtime-total strong")
            wait.until(EC.text_to_be_present_in_element(runtime, "1.50 h"))
            execution.select_by_value("")
            wait.until(lambda _: len(queue.find_elements(*rows)) == 100)
            filtered = requests.get(
                f"{self.base_url}/api/cloud/jobs", params={"user_id": 2, "status": "completed"}, timeout=5
            )
            filtered.raise_for_status()
            self.assertEqual([job["job_id"] for job in filtered.json()["jobs"]], ["hidden-cloud"])
            queue.find_element(By.CSS_SELECTOR, ".queue-heading [x-ref='more']").click()
            clear = queue.find_element(By.XPATH, ".//button[normalize-space()='Clear visible jobs']")
            clear.click()
            dialog = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "dialog[open]")))
            self.assertIn("205 finished jobs", " ".join(dialog.text.split()))
            self.assertIn("Runtime totals", dialog.text)
            dialog.find_element(By.XPATH, ".//button[normalize-space()='Cancel']").click()
            wait.until(EC.invisibility_of_element(dialog))
            self.assertTrue(owned.exists())
            self.assertEqual(asyncio.run(repo.get_worker_log_tail("failed-worker")), "worker output")

            queue.find_element(By.CSS_SELECTOR, ".queue-heading [x-ref='more']").click()
            clear.click()
            wait.until(EC.visibility_of(dialog))
            add("new-arrival", "cancelled")
            driver.execute_async_script("Alpine.$data(arguments[0]).loadJobs(true).then(arguments[1])", queue)
            self.assertEqual(len(queue.find_elements(*rows)), 100)
            dialog.find_element(By.XPATH, ".//button[normalize-space()='Clear records and logs']").click()
            wait.until(EC.invisibility_of_element(dialog))
            wait.until(
                lambda _: {r.find_element(By.CLASS_NAME, "job-name").text for r in queue.find_elements(*rows)}
                == {"new-arrival", "active-worker"}
            )
            wait.until(EC.text_to_be_present_in_element(runtime, "1.50 h"))
            self.assertIsNotNone(asyncio.run(repo.get("hidden-cloud")))
            self.assertIsNone(asyncio.run(repo.get("finished-local")))
            self.assertIsNone(asyncio.run(repo.get("failed-worker")))
            self.assertIsNone(asyncio.run(repo.get_worker_log_tail("failed-worker")))
            self.assertFalse(owned.exists())
            self.assertTrue(other.is_file())
            self.assertTrue(shared.is_file())

            def tab_counts():
                badges = queue.find_elements(By.CSS_SELECTOR, ".queue-tab .queue-count")
                return [badge.text for badge in badges if badge.is_displayed()]

            self.assertEqual(tab_counts(), ["2", "1", "0"])
            queue.find_element(By.CSS_SELECTOR, ".filter-running").click()
            wait.until(lambda _: len(queue.find_elements(*rows)) == 1)
            wait.until(EC.text_to_be_present_in_element(runtime, "0.00 h"))
            self.assertEqual(tab_counts(), ["2", "1", "0"])
            self.assertFalse(clear.is_enabled())

            driver.execute_script("Alpine.$data(document.querySelector('.dashboard-wrapper')).eventDockCollapsed = true;")
            original = driver.get_window_size()
            self.addCleanup(driver.set_window_size, original["width"], original["height"])
            driver.set_window_size(320, 640)
            self.assertEqual(tab_counts(), ["2", "1", "0"])
            tabs = queue.find_element(By.CLASS_NAME, "job-queue-filters")
            driver.execute_script("arguments[0].scrollIntoView({block:'center',behavior:'instant'})", tabs)
            self.assertLessEqual(tabs.get_property("scrollWidth"), tabs.get_property("clientWidth"))
            queue.find_element(By.CSS_SELECTOR, ".filter-all").click()
            wait.until(EC.text_to_be_present_in_element(runtime, "1.50 h"))
            self.assertEqual(tab_counts(), ["2", "1", "0"])

        self.for_each_browser("clear_visible_jobs", scenario)


class DatasetCredentialPublishingTestCase(_TrainerPageMixin, WebUITestCase):
    MAX_BROWSERS = 1

    def test_manage_dataset_seat(self):
        self.seed_defaults()

        def scenario(driver, _browser):
            page = self._trainer_page(driver)
            page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            page.click_element(By.CSS_SELECTOR, ".tab-btn[data-tab='publishing']")
            hero = WebDriverWait(driver, 10).until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, "#publishing-tab-content .hero-dismiss-btn"))
            )
            hero.click()
            root = WebDriverWait(driver, 15).until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, "[x-data='datasetHubCredentials()']"))
            )
            name = root.find_element(By.CSS_SELECTOR, "input[type=text]")
            token = root.find_element(By.CSS_SELECTOR, "input[type=password]")
            save = root.find_element(By.CSS_SELECTOR, "button.btn-primary")
            for value in ["example-read-one", "example-read-two"]:
                name.send_keys("transfer")
                token.send_keys(value)
                save.click()
                WebDriverWait(driver, 10).until(lambda d: not token.get_attribute("value"))
                self.assertEqual([e.text for e in root.find_elements(By.TAG_NAME, "code")], ["transfer"])
            field = driver.find_element(By.NAME, "hf_dataset_token_names")
            field.clear()
            field.send_keys('["transfer"]')
            field.send_keys(Keys.TAB)
            driver.execute_async_script("const done = arguments[0]; Alpine.store('trainer').doSaveConfig().then(done);")
            path = self.config_dir / "default" / "config.json"
            WebDriverWait(driver, 10).until(lambda d: "transfer" in path.read_text())
            stored = json.loads(path.read_text())
            self.assertEqual(stored.get("--hf_dataset_token_names", stored.get("hf_dataset_token_names")), ["transfer"])
            self.assertNotIn("example-read-", path.read_text())
            page.switch_to_basic_tab()
            page.click_element(By.CSS_SELECTOR, ".tab-btn[data-tab='publishing']")
            root = WebDriverWait(driver, 10).until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, "[x-data='datasetHubCredentials()']"))
            )
            WebDriverWait(driver, 10).until(
                lambda d: [e.text for e in root.find_elements(By.TAG_NAME, "code")] == ["transfer"]
            )
            self.assertEqual(
                json.loads(driver.find_element(By.NAME, "hf_dataset_token_names").get_attribute("value")), ["transfer"]
            )
            remove = root.find_element(By.CSS_SELECTOR, "button.btn-outline-danger")
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", remove)
            remove.click()
            WebDriverWait(driver, 10).until(lambda d: not root.find_elements(By.TAG_NAME, "code"))

        self.for_each_browser("test_manage_dataset_seat", scenario)


class TabNavigationTestCase(_TrainerPageMixin, WebUITestCase):
    """Test tab navigation functionality."""

    def test_all_tabs_load(self) -> None:
        self.seed_defaults()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)

            # Temporarily reduce wait timeout for faster test execution
            original_wait_time = trainer_page.wait._timeout
            trainer_page.wait._timeout = 3

            tabs_to_test = [
                ("basic", trainer_page.switch_to_basic_tab),
                ("model", trainer_page.switch_to_model_tab),
                ("training", trainer_page.switch_to_training_tab),
                ("datasets", trainer_page.switch_to_datasets_tab),
                ("environments", trainer_page.switch_to_environments_tab),
            ]

            for tab_name, switch_method in tabs_to_test:
                # Switch to tab
                switch_method()

                # Verify tab content is visible using a fast custom check
                selector = trainer_page.TAB_SELECTORS.get(tab_name, f"#tab-content #{tab_name}-tab-content")

                # Wait for element to be present and visible
                is_visible = driver.execute_script(
                    f"""
                    const selector = '{selector}';
                    const el = document.querySelector(selector);
                    return el && el.offsetParent !== null && el.offsetHeight > 0;
                """
                )

                if not is_visible:
                    # If not immediately visible, wait a bit
                    wait = WebDriverWait(driver, 2)

                    def element_is_visible(driver):
                        try:
                            return driver.execute_script(
                                f"""
                                const el = document.querySelector('{selector}');
                                return el && el.offsetParent !== null && el.offsetHeight > 0;
                            """
                            )
                        except Exception:
                            return False

                    self.assertTrue(wait.until(element_is_visible), f"Tab {tab_name} failed to load")

            # Restore original timeout
            trainer_page.wait._timeout = original_wait_time

        self.for_each_browser("test_all_tabs_load", scenario)


class ToastNotificationsTestCase(_TrainerPageMixin, WebUITestCase):
    """Test toast notification behavior."""

    SERVER_MODE = ServerMode.UNIFIED

    def _open_trainer(self, driver):
        driver.get(f"{self.base_url}/web/trainer")
        wait = WebDriverWait(driver, 15)
        wait.until(lambda d: d.execute_script("return !!window.Alpine?.store('trainer')?.defaults"))
        self.dismiss_onboarding(driver)
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".onboarding-overlay")))

    def test_optional_toast_title_and_close_button(self):
        self.seed_defaults()

        def scenario(driver, _):
            self._open_trainer(driver)
            plain, titled = driver.execute_script(
                """
                return [window.showToast('Saved <draft>', 'success', 0, '   '),
                        window.showToast('Review the dataset', 'error', 0, 'Validation errors')];
                """
            )
            self.assertFalse(plain.find_elements(By.CLASS_NAME, "toast-header"))
            self.assertEqual(plain.find_element(By.CLASS_NAME, "toast-body").text, "Saved <draft>")
            header = titled.find_element(By.CLASS_NAME, "toast-header")
            self.assertEqual(header.text, "Validation errors")
            self.assertLess(plain.size["height"], titled.size["height"])
            for theme in ("dark", "light"):
                driver.execute_script("window.applyTheme(arguments[0])", theme)
                color = header.value_of_css_property("color")
                self.assertEqual(color, titled.value_of_css_property("color"))
                foreground = Color.from_string(color)
                background = Color.from_string(titled.value_of_css_property("background-color"))
                self.assertGreater(abs(foreground.green - background.green), 120)
            titled.find_element(By.CSS_SELECTOR, 'button[aria-label="Close"]').click()
            self.assertTrue(EC.staleness_of(titled)(driver))
            self.assertTrue(plain.is_displayed())
            plain.find_element(By.CLASS_NAME, "btn-close").click()

        self.for_each_browser("optional_toast_title", scenario)

    def test_validation_toast_tracks_one_cycle_and_respects_dismissal(self):
        self.seed_defaults()

        def scenario(driver, browser):
            self._open_trainer(driver)
            wait = WebDriverWait(driver, 15)
            wait.until(lambda d: d.execute_script("return window.sseManager?.getState().connectionState === 'connected'"))
            locator = (By.CSS_SELECTOR, "#toast-container .validation-toast")

            def report(kind, **payload):
                requests.post(
                    f"{self.base_url}/callback",
                    json={"job_id": f"toast-{browser}", "type": kind, **payload},
                    timeout=5,
                ).raise_for_status()

            def stage(status):
                report("lifecycle.stage", stage={"key": "validation", "status": status})

            stage("running")
            toast = wait.until(EC.visibility_of_element_located(locator))
            bar = toast.find_element(By.TAG_NAME, "progress")
            self.assertIsNone(bar.get_dom_attribute("value"))
            report("validation.image", data={"step": 3, "total_steps": 10})
            wait.until(lambda _: bar.get_property("value") == 30)
            for prompt in ("first", "second"):
                report("training.validation", message=f"Validation: {prompt}")
            wait.until(lambda d: "Validation: second" in d.find_element(By.ID, "eventList").get_property("textContent"))
            self.assertEqual(driver.find_elements(*locator), [toast])
            self.assertNotIn("completed", toast.text)
            stage("completed")
            wait.until(lambda _: "Validation completed" in toast.text)
            self.assertEqual(bar.get_property("value"), 100)
            self.assertEqual(driver.find_elements(*locator), [toast])
            wait.until(EC.staleness_of(toast))

            stage("running")
            toast = wait.until(EC.visibility_of_element_located(locator))
            toast.find_element(By.CLASS_NAME, "btn-close").click()
            stage("running")
            stage("completed")
            report("training.validation", message="Validation: dismissed")
            wait.until(lambda d: "Validation: dismissed" in d.find_element(By.ID, "eventList").get_property("textContent"))
            self.assertFalse(driver.find_elements(*locator))

            stage("running")
            toast = wait.until(EC.visibility_of_element_located(locator))
            stage("cancelled")
            wait.until(EC.staleness_of(toast))
            self.assertFalse(driver.find_elements(*locator))

            def worker_snapshot(status, validation=None):
                driver.execute_script(
                    """
                    window.dispatchEvent(new CustomEvent('worker-training-runs', {detail: [{
                        job_id: 'worker-toast', status: 'running', progress: {step: 1, total_steps: 10},
                        validation_status: arguments[0], validation: arguments[1],
                    }]}));
                    """,
                    status,
                    validation,
                )

            worker_snapshot("completed")
            self.assertFalse(driver.find_elements(*locator))
            worker_snapshot("running", {"current": 1, "total": 4, "percent": 25})
            toast = wait.until(EC.visibility_of_element_located(locator))
            self.assertEqual(toast.find_element(By.TAG_NAME, "progress").get_property("value"), 25)
            worker_snapshot("completed")
            self.assertIn("Validation completed", toast.text)

        self.for_each_browser("validation_toast", scenario)

    def test_toast_positioning(self) -> None:
        self.seed_defaults()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            basic_tab = BasicConfigTab(driver, base_url=self.base_url)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.wait_for_tab("basic")
            basic_tab.set_output_dir(str(self.home_path.parent / "toast-position"))
            basic_tab.save_changes()

            toast_container = driver.find_element(By.CSS_SELECTOR, ".toast-container")
            toast_top = driver.execute_script("return arguments[0].offsetTop;", toast_container)
            self.assertEqual(toast_top, 60)
            trainer_page.dismiss_toast()

        self.for_each_browser("test_toast_positioning", scenario)


class ResponsiveDesignTestCase(_TrainerPageMixin, WebUITestCase):
    """Test responsive design functionality."""

    def test_mobile_viewport(self) -> None:
        self.seed_defaults()

        def scenario(driver, browser):
            if browser != "chrome":
                self.skipTest("Chrome only scenario")
            trainer_page = self._trainer_page(driver)
            driver.set_window_size(375, 812)
            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            driver.set_window_size(1920, 1080)

        self.for_each_browser("test_mobile_viewport", scenario)


class OnboardingFlowTestCase(_TrainerPageMixin, WebUITestCase):
    """Test onboarding flow for new users."""

    def setUp(self) -> None:
        super().setUp()

        # Reset the server's onboarding state via API
        import requests

        response = requests.post(f"{self.base_url}/api/webui/onboarding/reset")
        response.raise_for_status()

        # Clear any defaults as well
        # Note: We're not manipulating directories directly since the server
        # is running in a separate process with its own environment

    def test_first_time_user_onboarding(self) -> None:
        # Do not seed defaults so onboarding overlay is required.

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            trainer_page.navigate_to_trainer()

            # Wait for overlay to be visible (wait for opacity transition)
            try:
                onboarding_overlay = WebDriverWait(driver, 5).until(
                    EC.visibility_of_element_located((By.CSS_SELECTOR, ".onboarding-overlay"))
                )
                self.assertTrue(onboarding_overlay.is_displayed())
            except TimeoutException:
                # If still not visible, check what's wrong
                try:
                    overlay = driver.find_element(By.CSS_SELECTOR, ".onboarding-overlay")
                    print(f"DEBUG: Overlay found but not visible, style: {overlay.get_attribute('style')}")
                except Exception:
                    print("DEBUG: Overlay element not found at all")
                self.fail("Onboarding overlay not visible after waiting")

        self.for_each_browser("test_first_time_user_onboarding", scenario)


class DatasetBuilderViewModeTestCase(_TrainerPageMixin, WebUITestCase):
    """Test dataset builder view mode switching and new UI features."""

    MAX_BROWSERS = 1

    def test_dataset_media_overrides_save_from_direct_dataset_tab_load(self) -> None:
        self.seed_defaults()
        config_path = self.config_dir / "default" / "multidatabackend.json"
        config_path.write_text(
            json.dumps(
                [
                    {"id": "images", "type": "local", "dataset_type": "image", "instance_data_dir": str(self.home_path)},
                    {
                        "id": "videos",
                        "type": "huggingface",
                        "dataset_type": "video",
                        "dataset_name": "owner/media",
                        "huggingface": {"video_column": "legacy_video", "revision": "pinned"},
                    },
                    {"id": "audio", "type": "huggingface", "dataset_type": "audio", "dataset_name": "owner/audio"},
                ]
            ),
            encoding="utf-8",
        )

        def scenario(driver, _browser):
            wait = WebDriverWait(driver, 10)
            driver.get(f"{self.base_url}/web/trainer#datasets")
            self._trainer_page(driver).wait_for_tab("datasets")
            self.dismiss_onboarding(driver)
            driver.execute_script(
                """
                document.querySelector('#datasets-tab-content .hero-dismiss-btn')?.click();
                document.querySelector('#dataloaderSection button[title="List view"]')?.click();
                """
            )

            def click(element):
                driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", element)
                element.click()

            def open_tab(dataset_id, tab):
                selector = f'[data-dataset-id="{dataset_id}"] .list-item-toggle'
                toggle = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))
                if toggle.get_attribute("aria-expanded") != "true":
                    click(toggle)
                wrapper = toggle.find_element(By.XPATH, "./ancestor::*[contains(@class,'dataset-list-item-wrapper')]")
                button = wrapper.find_element(By.XPATH, f".//div[@class='list-item-tabs']/button[span='{tab}']")
                click(button)

            def control(dataset_id, name):
                selector = f'.dataset-list-item-wrapper:has([data-dataset-id="{dataset_id}"]) [id^="{name}-"]'
                return wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, selector)))

            def dirty(expected):
                wait.until(
                    lambda d: d.execute_script(
                        "return Alpine.store('trainer').hasUnsavedChanges === arguments[0];", expected
                    )
                )

            def save():
                driver.execute_async_script("requestAnimationFrame(arguments[0]);")
                DatasetsTab(driver, base_url=self.base_url).save_datasets()
                try:
                    dirty(False)
                except TimeoutException:
                    self.fail(
                        driver.execute_script(
                            "return {errors: Alpine.store('trainer').datasetValidationErrors, "
                            "toasts: Array.from(document.querySelectorAll('.toast')).map(e => e.textContent.trim())};"
                        )
                    )
                return {entry["id"]: entry for entry in json.loads(config_path.read_text())}

            open_tab("videos", "Storage")
            video = control("videos", "hf-video-column")
            self.assertEqual(video.get_attribute("value"), "legacy_video")
            video.send_keys(Keys.COMMAND if driver.capabilities["platformName"] == "mac" else Keys.CONTROL, "a")
            video.send_keys("clip_frames")
            dirty(True)
            open_tab("audio", "Storage")
            control("audio", "hf-audio-column").send_keys("waveform")
            open_tab("images", "Caching")
            click(control("images", "disable-validation"))
            Select(control("images", "compress-cache")).select_by_value("false")
            saved = save()
            self.assertIs(saved["images"]["disable_validation"], True)
            self.assertIs(saved["images"]["compress_cache"], False)
            self.assertEqual(saved["videos"]["video_column"], "clip_frames")
            self.assertEqual(saved["videos"]["huggingface"]["revision"], "pinned")
            self.assertEqual(saved["audio"]["audio_column"], "waveform")

            open_tab("images", "Basic")
            open_tab("images", "Caching")
            Select(control("images", "compress-cache")).select_by_value("")
            dirty(True)
            self.assertNotIn("compress_cache", save()["images"])

        self.for_each_browser("test_dataset_media_overrides_save_from_direct_dataset_tab_load", scenario)

    def test_s3_text_cache_listing_saves_and_stays_bound_across_tabs(self) -> None:
        self.seed_defaults()
        config_path = self.config_dir / "default" / "multidatabackend.json"
        config_path.write_text(
            json.dumps(
                [
                    {"id": "images", "type": "local", "dataset_type": "image", "instance_data_dir": str(self.home_path)},
                    {
                        "id": "text-aws",
                        "type": "aws",
                        "dataset_type": "text_embeds",
                        "default": True,
                        "aws_bucket_name": "text-embeddings",
                        "aws_data_prefix": "embeddings/",
                        "aws_region_name": "us-east-1",
                    },
                ]
            ),
            encoding="utf-8",
        )

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            datasets_tab = DatasetsTab(driver, base_url=self.base_url)
            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_datasets_tab()
            trainer_page.wait_for_tab("datasets")
            driver.execute_script(
                """
                document.querySelector('#datasets-tab-content .hero-dismiss-btn')?.click();
                const toggle = document.querySelector('[data-dataset-id="text-aws"] .list-item-toggle');
                if (toggle.getAttribute('aria-expanded') !== 'true') toggle.click();
                """
            )

            def open_tab(tab):
                driver.execute_script(
                    """
                    const item = document.querySelector('[data-dataset-id="text-aws"]').closest('.dataset-list-item-wrapper');
                    [...item.querySelectorAll('[data-editor-tab]')].find(button => button.querySelector('span').textContent === arguments[0]).click();
                    """,
                    tab,
                )

            def visible_listing_control(d):
                return next(
                    (
                        element
                        for element in d.find_elements(By.CSS_SELECTOR, '[id^="text-cache-listing-"]')
                        if element.is_displayed()
                    ),
                    False,
                )

            def dirty(expected):
                return WebDriverWait(driver, 5).until(
                    lambda d: d.execute_script(
                        "return Alpine.store('trainer').hasUnsavedChanges === arguments[0];", expected
                    )
                )

            open_tab("Storage")
            driver.execute_script("Alpine.store('trainer').hasUnsavedChanges = false;")
            control = WebDriverWait(driver, 10).until(visible_listing_control)
            self.assertFalse(control.is_selected())
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", control)
            control.click()
            dirty(True)
            datasets_tab.save_datasets()
            dirty(False)
            saved = next(entry for entry in json.loads(config_path.read_text()) if entry["id"] == "text-aws")
            self.assertIs(saved.get("text_cache_use_listing"), True)
            driver.execute_script("document.querySelector('[data-dataset-id=text-aws] .list-item-toggle').click()")
            driver.execute_script("document.querySelector('[data-dataset-id=text-aws] .list-item-toggle').click()")
            open_tab("Storage")
            control = WebDriverWait(driver, 10).until(visible_listing_control)
            self.assertTrue(control.is_selected())
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", control)
            control.click()
            dirty(True)

        self.for_each_browser("test_s3_text_cache_listing_saves_and_stays_bound_across_tabs", scenario)

    def test_webshart_caption_keys_edit_and_save(self) -> None:
        self.seed_defaults()
        config_path = self.config_dir / "default" / "multidatabackend.json"
        config_path.write_text(
            json.dumps(
                [
                    {
                        "id": "webshart-captions",
                        "type": "webshart",
                        "dataset_type": "image",
                        "source": "org/dataset",
                        "caption_strategy": "webshart",
                        "metadata_backend": "webshart",
                        "webshart": {"caption_key": "original"},
                        "filter_func": {"path_include": "photos"},
                    }
                ]
            ),
            encoding="utf-8",
        )

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            datasets_tab = DatasetsTab(driver, base_url=self.base_url)
            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_datasets_tab()
            trainer_page.wait_for_tab("datasets")
            driver.execute_script(
                """
                document.querySelector('#datasets-tab-content .hero-dismiss-btn').click();
                const toggle = document.querySelector('[data-dataset-id="webshart-captions"] .list-item-toggle');
                if (toggle.getAttribute('aria-expanded') !== 'true') toggle.click();
            """
            )

            def select_tab(name):
                driver.execute_script(
                    """
                    const item = document.querySelector('[data-dataset-id="webshart-captions"]').closest('.dataset-list-item-wrapper');
                    [...item.querySelectorAll('[data-editor-tab]')].find(button => button.querySelector('span').textContent === arguments[0]).click();
                """,
                    name,
                )

            select_tab("Captions & mapping")
            selector = (By.CSS_SELECTOR, ".dataset-list-item-expanded .webshart-caption-keys")

            def visible_field(d):
                return next((element for element in d.find_elements(*selector) if element.is_displayed()), False)

            field = WebDriverWait(driver, 10).until(visible_field)
            self.assertEqual(field.get_attribute("value"), "original")
            driver.execute_script("Alpine.store('trainer').hasUnsavedChanges = false;")

            def set_limit(color, value):
                select_tab("Filters")
                control = driver.find_element(By.CSS_SELECTOR, f".dataset-list-item-expanded .webshart-max-{color}")
                control.clear()
                control.send_keys(value, Keys.TAB)
                select_tab("Captions & mapping")

            set_limit("white", "0.98")
            set_limit("black", "0")
            for value, expected in [
                ("long_caption", "long_caption"),
                ("long_caption\nshort_caption", ["long_caption", "short_caption"]),
                ("", None),
            ]:
                with self.subTest(value=value):
                    field.clear()
                    field.send_keys(value, Keys.TAB)
                    WebDriverWait(driver, 5).until(
                        lambda d: d.execute_script("return Alpine.store('trainer').hasUnsavedChanges === true;")
                    )
                    saved = driver.execute_script(
                        "return Alpine.store('trainer').prepareDatasetsForSave().find(d => d.id === 'webshart-captions');"
                    )
                    self.assertEqual(saved.get("webshart", {}).get("caption_key"), expected, saved)
                    datasets_tab.save_datasets()
                    persisted = next(
                        d for d in json.loads(config_path.read_text(encoding="utf-8")) if d["id"] == "webshart-captions"
                    )
                    filters = {"path_include": "photos", "max_black_fraction": 0}
                    if value == "long_caption":
                        filters["max_white_fraction"] = 0.98
                    self.assertEqual(persisted["filter_func"], filters)
                    self.assertEqual(persisted.get("webshart", {}).get("caption_key"), expected)
                    WebDriverWait(driver, 5).until(
                        lambda d: d.execute_script("return Alpine.store('trainer').hasUnsavedChanges === false;")
                    )
                    select_tab("Basic")
                    select_tab("Captions & mapping")
                    field = WebDriverWait(driver, 10).until(visible_field)
                    self.assertEqual(field.get_attribute("value"), value)
                    if value == "long_caption":
                        set_limit("white", "")

        self.for_each_browser("test_webshart_caption_keys_edit_and_save", scenario)

    def test_audio_relationship_settings_survive_a_form_edit(self) -> None:
        self.seed_defaults()
        config_path = self.config_dir / "default" / "multidatabackend.json"
        training_config = config_path.with_name("config.json")
        settings = json.loads(training_config.read_text())
        settings.update({"--model_family": "wan_s2v", "--model_flavour": "s2v-14b-2.2"})
        training_config.write_text(json.dumps(settings))
        source = {
            "id": "video",
            "type": "local",
            "dataset_type": "video",
            "instance_data_dir": str(self.home_path),
            "s2v_datasets": ["embedded", "sidecars"],
            "audio": {"auto_split": False, "sample_rate": 16000},
        }
        embedded = {
            "id": "embedded",
            "type": "local",
            "dataset_type": "audio",
            "instance_data_dir": str(self.home_path),
            "source_dataset_id": "video",
            "audio": {"source_from_video": True, "allow_zero_audio": False, "sample_rate": 16000},
        }
        sidecars = {
            "id": "sidecars",
            "type": "local",
            "dataset_type": "audio",
            "instance_data_dir": str(self.home_path),
            "audio": {"sample_rate": 22050, "sidecar_match": "relative_path"},
        }
        config_path.write_text(json.dumps([source, embedded, sidecars]))

        def scenario(driver, _browser):
            trainer = self._trainer_page(driver)
            trainer.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer.switch_to_datasets_tab()
            trainer.wait_for_tab("datasets")
            wait = WebDriverWait(driver, 10)
            driver.execute_script(
                """
                document.querySelector('#datasets-tab-content .hero-dismiss-btn')?.click();
                const toggle = document.querySelector('[data-dataset-id="sidecars"] .list-item-toggle');
                if (toggle.getAttribute('aria-expanded') !== 'true') toggle.click();

                """
            )
            driver.execute_script("document.querySelector('.dataset-list-item-expanded [data-editor-tab=audio]').click()")
            selector = (By.CSS_SELECTOR, ".dataset-list-item-expanded .audio-sidecar-match")
            field = wait.until(
                lambda d: next((element for element in d.find_elements(*selector) if element.is_displayed()), False)
            )
            self.assertEqual(Select(field).first_selected_option.get_attribute("value"), "relative_path")
            Select(field).select_by_value("stem")
            wait.until(lambda d: d.execute_script("return Alpine.store('trainer').hasUnsavedChanges === true;"))
            DatasetsTab(driver, base_url=self.base_url).save_datasets()
            self.assertEqual(driver.execute_script("return Alpine.store('trainer').datasetValidationErrors;"), {})
            saved = {dataset["id"]: dataset for dataset in json.loads(config_path.read_text())}
            self.assertEqual(saved["embedded"]["source_dataset_id"], "video")
            self.assertEqual(saved["embedded"]["audio"], embedded["audio"])
            self.assertEqual(saved["sidecars"]["audio"], {"sample_rate": 22050, "sidecar_match": "stem"})
            self.assertEqual(saved["video"]["s2v_datasets"], source["s2v_datasets"])
            self.assertEqual(saved["video"]["audio"], source["audio"])

        self.for_each_browser("test_audio_relationship_settings_survive_a_form_edit", scenario)

    def test_webshart_repacked_cache_edit_and_save(self) -> None:
        self.seed_defaults()
        config_path = self.config_dir / "default" / "multidatabackend.json"
        config_path.write_text(
            json.dumps(
                [
                    {
                        "id": "repacked",
                        "metadata": "example/index",
                        "type": "webshart",
                        "dataset_type": "image",
                        "source": "org/images",
                        "caption_strategy": "webshart",
                        "metadata_backend": "webshart",
                        "webshart": {"format": "parquet"},
                    }
                ]
            )
        )

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_datasets_tab()
            trainer_page.wait_for_tab("datasets")
            driver.execute_script(
                """
                document.querySelector('#datasets-tab-content .hero-dismiss-btn')?.click();
                const row = document.querySelector('[data-dataset-id="repacked"]');
                if (row.querySelector('.list-item-toggle').getAttribute('aria-expanded') !== 'true')
                    row.querySelector('.list-item-toggle').click();
            """
            )
            driver.execute_script("document.querySelector('.dataset-list-item-expanded [data-editor-tab=advanced]').click()")
            field = WebDriverWait(driver, 10).until(
                EC.visibility_of_element_located(
                    (By.CSS_SELECTOR, '.dataset-list-item-expanded input[placeholder="0"][min="0"].webshart-repacked-cache')
                )
            )
            field.send_keys("64", Keys.TAB)
            driver.find_element(By.CSS_SELECTOR, ".dataset-list-item-expanded .webshart-transform-cache").send_keys(
                "0.25", Keys.TAB
            )
            driver.execute_script(
                """
                const item = document.querySelector('.dataset-list-item-expanded');
                item.querySelector('[data-editor-tab=storage]').click();
                item.querySelector('.webshart-revision').closest('details').open = true;
            """
            )
            for selector, commit in (("revision", "a" * 40), ("metadata-revision", "b" * 40)):
                driver.find_element(By.CSS_SELECTOR, f".dataset-list-item-expanded .webshart-{selector}").send_keys(
                    commit, Keys.TAB
                )
            DatasetsTab(driver, base_url=self.base_url).save_datasets()
            saved = json.loads(config_path.read_text())[0]["webshart"]
            self.assertEqual(saved["repacked_cache_gb"], 64)
            self.assertEqual(saved["transform_cache_gb"], 0.25)
            self.assertEqual(saved["revision"], "a" * 40)
            self.assertEqual(saved["metadata_revision"], "b" * 40)

        self.for_each_browser("test_webshart_repacked_cache_edit_and_save", scenario)

    def test_webshart_parquet_settings_edit_and_save(self) -> None:
        self.seed_defaults()
        config_path = self.config_dir / "default" / "multidatabackend.json"
        cache_options = {
            "cache_dir": "cache/prepared",
            "metadata_cache_dir": "cache/metadata",
            "shard_cache_dir": "cache/shards",
            "shard_cache_gb": 0,
            "parallel_downloads": 7,
        }
        config_path.write_text(
            json.dumps(
                [
                    {
                        "id": "webshart-parquet",
                        "type": "webshart",
                        "dataset_type": "image",
                        "source": "s3://images",
                        "caption_strategy": "webshart",
                        "metadata_backend": "webshart",
                        "start_epoch": 1,
                        "start_step": 1,
                        "end_epoch": 5,
                        "end_step": 200,
                        "webshart": {"caption_key": "original", "optimize_captions": True, **cache_options},
                    }
                ]
            ),
            encoding="utf-8",
        )

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            datasets_tab = DatasetsTab(driver, base_url=self.base_url)
            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_datasets_tab()
            trainer_page.wait_for_tab("datasets")
            driver.execute_script(
                """
                document.querySelector('#datasets-tab-content .hero-dismiss-btn').click();
                const toggle = document.querySelector('[data-dataset-id="webshart-parquet"] .list-item-toggle');
                if (toggle.getAttribute('aria-expanded') !== 'true') toggle.click();
            """
            )

            def select_tab(name):
                driver.execute_script(
                    """
                    const item = document.querySelector('[data-dataset-id="webshart-parquet"]').closest('.dataset-list-item-wrapper');
                    [...item.querySelectorAll('[data-editor-tab]')].find(button => button.querySelector('span').textContent === arguments[0]).click();
                """,
                    name,
                )

            def schedule_field(name):
                return WebDriverWait(driver, 10).until(
                    EC.visibility_of_element_located(
                        (
                            By.CSS_SELECTOR,
                            rf'.dataset-list-item-expanded input[x-model\.number\.lazy="editingDataset.{name}"]',
                        )
                    )
                )

            select_tab("Scheduling")
            for name, value in (("start_epoch", "1"), ("start_step", "1"), ("end_epoch", "5"), ("end_step", "200")):
                self.assertEqual(schedule_field(name).get_attribute("value"), value)
            last_step = schedule_field("end_step")
            last_step.clear()
            last_step.send_keys("300", Keys.TAB)
            select_tab("Source & format")
            selector = (By.CSS_SELECTOR, ".dataset-list-item-expanded .webshart-format")
            field = WebDriverWait(driver, 10).until(
                lambda d: next((e for e in d.find_elements(*selector) if e.is_displayed()), False)
            )
            driver.execute_script("Alpine.store('trainer').hasUnsavedChanges = false;")
            select_tab("Sampling")
            policy_selector = (By.CSS_SELECTOR, ".dataset-list-item-expanded .webshart-sampling-policy")
            policy = WebDriverWait(driver, 10).until(EC.visibility_of_element_located(policy_selector))
            Select(policy).select_by_value("shard_local")
            WebDriverWait(driver, 5).until(
                lambda d: d.execute_script("return Alpine.store('trainer').hasUnsavedChanges === true;")
            )
            materialize = WebDriverWait(driver, 5).until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, ".dataset-list-item-expanded .webshart-materialize"))
            )
            driver.execute_script("arguments[0].scrollIntoView({block:'center',behavior:'instant'})", materialize)
            materialize.click()
            width_selector = (By.CSS_SELECTOR, ".dataset-list-item-expanded .webshart-window-shards")
            width = WebDriverWait(driver, 5).until(EC.visibility_of_element_located(width_selector))
            width.send_keys("32", Keys.TAB)
            datasets_tab.save_datasets()
            saved = next(d for d in json.loads(config_path.read_text()) if d["id"] == "webshart-parquet")
            self.assertEqual(saved["webshart"]["window_shards"], 32)
            self.assertTrue(saved["webshart"]["materialize_index"])
            Select(driver.find_element(*policy_selector)).select_by_value("rank_shard_local")
            WebDriverWait(driver, 5).until(EC.invisibility_of_element_located(width_selector))
            select_tab("Source & format")
            Select(WebDriverWait(driver, 5).until(EC.element_to_be_clickable(selector))).select_by_value("parquet")
            select_tab("Sampling")
            order_selector = (By.CSS_SELECTOR, ".dataset-list-item-expanded .webshart-sampling-order")
            order = WebDriverWait(driver, 10).until(EC.visibility_of_element_located(order_selector))
            self.assertEqual(Select(order).first_selected_option.get_attribute("value"), "sequential")
            driver.execute_script("Alpine.store('trainer').hasUnsavedChanges = false;")
            Select(order).select_by_value("shuffled")
            seed_selector = (By.CSS_SELECTOR, ".dataset-list-item-expanded .webshart-shuffle-seed")
            driver.find_element(*seed_selector).send_keys("0", Keys.TAB)
            WebDriverWait(driver, 5).until(
                lambda d: d.execute_script("return Alpine.store('trainer').hasUnsavedChanges === true;")
            )
            select_tab("Source & format")
            driver.execute_script("document.querySelector('.webshart-manifest').closest('details').open = true")
            manifest = WebDriverWait(driver, 10).until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, ".dataset-list-item-expanded .webshart-manifest"))
            )
            manifest.send_keys("combined/dataset.json", Keys.TAB)
            select_tab("Filters")
            expanded = ".dataset-list-item-expanded "
            driver.find_element(By.CSS_SELECTOR, expanded + ".webshart-max-watermark").send_keys("0.3", Keys.TAB)
            driver.find_element(By.CSS_SELECTOR, expanded + ".webshart-caption-exclusions").send_keys(
                "watermark", Keys.ENTER, "stock photo", Keys.TAB
            )
            select_tab("Cache & downloads")
            driver.execute_script("document.querySelector('.webshart-cache-dir').closest('details').open = true")
            new_cache_paths = {
                "metadata_cache_dir": "cache/shared-catalogue",
                "shard_cache_dir": "cache/local-shards",
            }
            for key, value in new_cache_paths.items():
                cache_field = WebDriverWait(driver, 10).until(
                    EC.visibility_of_element_located(
                        (By.CSS_SELECTOR, f'.dataset-list-item-expanded input[x-model$=".webshart.{key}"]')
                    )
                )
                self.assertEqual(cache_field.get_attribute("value"), cache_options[key])
                cache_field.clear()
                cache_field.send_keys(value, Keys.TAB)
            expected_cache_options = {**cache_options, **new_cache_paths}
            for model, value in [
                ("dataset.aws_endpoint_url", "https://storage.example"),
                ("dataset.aws_session_token", "example-session"),
                ("dataset.webshart.columns.captions", "caption_text"),
            ]:
                select_tab("Source & format" if "aws_" in model else "Captions & mapping")
                driver.execute_script(
                    "document.querySelector(arguments[0]).closest('details').open = true",
                    ".webshart-columns-captions" if "columns" in model else ".aws-endpoint-url",
                )
                setting = model.split(".", 1)[1]
                field = WebDriverWait(driver, 5).until(
                    EC.visibility_of_element_located(
                        (By.CSS_SELECTOR, f'.dataset-list-item-expanded [data-setting="{setting}"] input')
                    )
                )
                field.clear()
                field.send_keys(value, Keys.TAB)
            WebDriverWait(driver, 5).until(
                lambda d: d.execute_script("return Alpine.store('trainer').hasUnsavedChanges === true;")
            )
            datasets_tab.save_datasets()
            persisted = next(d for d in json.loads(config_path.read_text(encoding="utf-8")) if d["id"] == "webshart-parquet")
            self.assertTrue(persisted["webshart"]["optimize_captions"])
            self.assertEqual(persisted["webshart"]["format"], "parquet")
            self.assertEqual(persisted["webshart"]["sampling_policy"], "rank_shard_local")
            self.assertEqual(persisted["webshart"]["sampling_order"], "shuffled")
            self.assertNotIn("window_shards", persisted["webshart"])
            self.assertEqual(persisted["webshart"]["shuffle_seed"], 0)
            self.assertEqual(persisted["webshart"]["manifest"], "combined/dataset.json")
            self.assertEqual(persisted["webshart"]["columns"], {"captions": "caption_text"})
            self.assertEqual(
                persisted["filter_func"],
                {"max_p_watermark": 0.3, "caption_exclude_substrings": ["watermark", "stock photo"]},
            )
            for key, value in expected_cache_options.items():
                self.assertEqual(persisted["webshart"][key], value)
            self.assertEqual(persisted["aws_endpoint_url"], "https://storage.example")
            self.assertEqual(persisted["aws_session_token"], "example-session")
            self.assertEqual(
                [persisted[name] for name in ("start_epoch", "start_step", "end_epoch", "end_step")], [1, 1, 5, 300]
            )
            WebDriverWait(driver, 5).until(
                lambda d: d.execute_script("return Alpine.store('trainer').hasUnsavedChanges === false;")
            )
            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_datasets_tab()
            trainer_page.wait_for_tab("datasets")
            driver.execute_script(
                "const toggle = document.querySelector('[data-dataset-id=\"webshart-parquet\"] .list-item-toggle'); if (toggle.getAttribute('aria-expanded') !== 'true') toggle.click();"
            )
            select_tab("Scheduling")
            self.assertEqual(schedule_field("end_step").get_attribute("value"), "300")
            select_tab("Source & format")
            field = WebDriverWait(driver, 10).until(
                lambda d: next((e for e in d.find_elements(*selector) if e.is_displayed()), False)
            )
            select_tab("Sampling")
            self.assertEqual(
                Select(driver.find_element(*policy_selector)).first_selected_option.get_attribute("value"),
                "rank_shard_local",
            )
            self.assertEqual(
                Select(driver.find_element(*order_selector)).first_selected_option.get_attribute("value"), "shuffled"
            )
            self.assertEqual(field.get_attribute("value"), "parquet")
            self.assertEqual(driver.find_element(*seed_selector).get_attribute("value"), "0")
            select_tab("Source & format")
            driver.execute_script("document.querySelector('.aws-endpoint-url').closest('details').open = true")
            endpoint = WebDriverWait(driver, 10).until(
                lambda d: next(
                    (
                        e
                        for e in d.find_elements(
                            By.CSS_SELECTOR, '.dataset-list-item-expanded input[x-model$=".aws_endpoint_url"]'
                        )
                        if e.is_displayed()
                    ),
                    False,
                )
            )
            self.assertEqual(endpoint.get_attribute("value"), "https://storage.example")
            select_tab("Cache & downloads")
            driver.execute_script("document.querySelector('.webshart-cache-dir').closest('details').open = true")
            for key, value in expected_cache_options.items():
                cache_field = (
                    driver.find_element(By.CSS_SELECTOR, f'.dataset-list-item-expanded input[x-model$=".webshart.{key}"]')
                    if isinstance(value, str)
                    else driver.find_element(
                        By.CSS_SELECTOR, rf'.dataset-list-item-expanded input[x-model\.number$=".webshart.{key}"]'
                    )
                )
                self.assertEqual(cache_field.get_attribute("value"), str(value))
            select_tab("Source & format")
            field = WebDriverWait(driver, 10).until(
                lambda d: next((e for e in d.find_elements(*selector) if e.is_displayed()), False)
            )
            Select(field).select_by_value("tar")
            WebDriverWait(driver, 5).until(
                lambda d: d.execute_script("return Alpine.store('trainer').hasUnsavedChanges === true;")
            )

            datasets_tab.save_datasets()
            saved = next(d for d in json.loads(config_path.read_text()) if d["id"] == "webshart-parquet")
            self.assertTrue(saved["webshart"]["optimize_captions"])
            self.assertNotIn("manifest", saved["webshart"])
            self.assertEqual(saved["webshart"]["sampling_order"], "shuffled")
            self.assertEqual(saved["webshart"]["shuffle_seed"], 0)
            self.assertNotIn("columns", saved["webshart"])
            self.assertNotIn("filter_func", saved)

        self.for_each_browser("test_webshart_parquet_settings_edit_and_save", scenario)

    def test_view_mode_toggle(self) -> None:
        """Test switching between list and grid view modes."""
        self.seed_defaults()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            datasets_tab = DatasetsTab(driver, base_url=self.base_url)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_datasets_tab()
            trainer_page.wait_for_tab("datasets")

            # Add a dataset first
            datasets_tab.add_dataset("image")

            # Default should be list view
            self.assertEqual(datasets_tab.get_view_mode(), "list")

            # Switch to grid view
            datasets_tab.switch_to_grid_view()
            self.assertEqual(datasets_tab.get_view_mode(), "cards")

            # Switch back to list view
            datasets_tab.switch_to_list_view()
            self.assertEqual(datasets_tab.get_view_mode(), "list")

        self.for_each_browser("test_view_mode_toggle", scenario)

    def test_dataset_modal(self) -> None:
        """Test opening and closing the dataset configuration modal."""
        self.seed_defaults()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            datasets_tab = DatasetsTab(driver, base_url=self.base_url)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_datasets_tab()
            trainer_page.wait_for_tab("datasets")

            driver.execute_script("document.querySelector('#datasets-tab-content .hero-dismiss-btn')?.click()")
            datasets_tab.add_dataset("image")

            # Open modal via JavaScript
            datasets_tab.open_dataset_modal_by_js(datasets_tab.get_dataset_count() - 1)
            self.assertTrue(datasets_tab.is_modal_open())

            self.assertEqual(datasets_tab.get_modal_tab(), "storage")

            # Switch tabs
            datasets_tab.switch_modal_tab("basic")
            self.assertEqual(datasets_tab.get_modal_tab(), "basic")

            datasets_tab.switch_modal_tab("advanced")
            self.assertEqual(datasets_tab.get_modal_tab(), "advanced")

            # Close modal
            datasets_tab.close_dataset_modal()
            self.assertFalse(datasets_tab.is_modal_open())

        self.for_each_browser("test_dataset_modal", scenario)

    def test_dataset_resolution_list_survives_save_and_reopens_as_one_entry(self):
        self.seed_defaults()
        path = self.config_dir / "default" / "multidatabackend.json"
        dataset = {
            "id": "sizes",
            "type": "local",
            "dataset_type": "image",
            "instance_data_dir": "data/images",
            "resolution": 768,
            "resolution_type": "pixel_area",
            "cache_dir_vae": "cache/{resolution}",
        }
        path.write_text(json.dumps([dataset]), encoding="utf-8")

        def scenario(driver, _browser):
            trainer = self._trainer_page(driver)
            tab = DatasetsTab(driver, base_url=self.base_url)
            wait = WebDriverWait(driver, 12)
            trainer.navigate_to_trainer()
            for before, after, expected in (("768", "512, 1024", [512, 1024]), ("512, 1024", "896", 896)):
                self.dismiss_onboarding(driver)
                trainer.switch_to_datasets_tab()
                trainer.wait_for_tab("datasets")
                driver.execute_script("document.querySelector('#datasets-tab-content .hero-dismiss-btn')?.click()")
                toggle = wait.until(
                    EC.presence_of_element_located((By.CSS_SELECTOR, '[data-dataset-id="sizes"] .list-item-toggle'))
                )
                if toggle.get_attribute("aria-expanded") != "true":
                    driver.execute_script("arguments[0].click()", toggle)
                driver.execute_script("document.querySelector('[data-editor-tab=basic]').click()")
                field = wait.until(
                    lambda d: next(
                        (e for e in d.find_elements(By.CLASS_NAME, "dataset-resolution") if e.is_displayed()), False
                    )
                )
                driver.execute_script("arguments[0].scrollIntoView({block:'center'})", field)
                self.assertEqual(field.get_attribute("value"), before)
                field.clear()
                field.send_keys(after, Keys.TAB)
                wait.until(lambda d: d.execute_script("return Alpine.store('trainer').hasUnsavedChanges"))
                tab.save_datasets()
                wait.until(lambda d: d.execute_script("return !Alpine.store('trainer').hasUnsavedChanges"))
                saved = [entry for entry in json.loads(path.read_text()) if entry.get("dataset_type") == "image"]
                self.assertEqual([(item["id"], item["resolution"]) for item in saved], [("sizes", expected)])
                self.assertEqual(saved[0]["cache_dir_vae"], "cache/{resolution}")
                summaries = driver.execute_script(
                    "return fetch('/api/datasets/viewer/summaries').then(response => response.json())"
                )
                ids = ["sizes-512", "sizes-1024"] if isinstance(expected, list) else ["sizes"]
                self.assertEqual([item["dataset_id"] for item in summaries], ids)
                driver.refresh()

        self.for_each_browser("dataset_resolution_list", scenario)

    def test_dataset_train_batch_size_marks_unsaved_and_saves_clean_json(self) -> None:
        """Dataset train_batch_size should only render and serialize for supported dataset types."""
        self.seed_defaults()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            datasets_tab = DatasetsTab(driver, base_url=self.base_url)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_datasets_tab()
            trainer_page.wait_for_tab("datasets")

            datasets_tab.add_dataset("image")
            dataset_index = datasets_tab.get_dataset_count() - 1
            driver.execute_script(
                "const store = window.Alpine && Alpine.store ? Alpine.store('trainer') : null;"
                "if (store) { store.hasUnsavedChanges = false; }"
            )

            driver.execute_script("document.querySelector('#datasets-tab-content .hero-dismiss-btn')?.click()")
            datasets_tab.open_dataset_modal_by_js(dataset_index)
            datasets_tab.switch_modal_tab("sampling")
            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script(
                    "return !!document.querySelector('.dataset-modal input[x-model\\\\.number\\\\.lazy=\"editingDataset.train_batch_size\"]');"
                )
            )
            driver.execute_script(
                """
                const input = document.querySelector('.dataset-modal input[x-model\\\\.number\\\\.lazy="editingDataset.train_batch_size"]');
                input.scrollIntoView({ block: 'center' });
                input.value = '3';
                input.dispatchEvent(new Event('input', { bubbles: true }));
                input.dispatchEvent(new Event('change', { bubbles: true }));
                """
            )

            state = WebDriverWait(driver, 5).until(
                lambda d: d.execute_script(
                    """
                    const comp = window.dataloaderSectionComponentInstance;
                    const store = window.Alpine && Alpine.store ? Alpine.store('trainer') : null;
                    if (!comp || !store || !Array.isArray(comp.datasets)) { return null; }
                    const dataset = comp.datasets[arguments[0]];
                    const cleaned = typeof store.prepareDatasetsForSave === 'function'
                        ? store.prepareDatasetsForSave(comp.datasets)
                        : [];
                    const saved = cleaned[arguments[0]] || {};
                    return dataset && dataset.train_batch_size === 3 && store.hasUnsavedChanges === true
                        && saved.train_batch_size === 3
                        ? { dirty: store.hasUnsavedChanges, trainBatchSize: saved.train_batch_size }
                        : null;
                    """,
                    dataset_index,
                )
            )
            self.assertTrue(state["dirty"])
            self.assertEqual(state["trainBatchSize"], 3)

            driver.execute_script(
                """
                const select = document.querySelectorAll('.list-item-type-select')[arguments[0]];
                select.value = 'conditioning';
                select.dispatchEvent(new Event('input', { bubbles: true }));
                select.dispatchEvent(new Event('change', { bubbles: true }));
                """,
                dataset_index,
            )
            unsupported_state = WebDriverWait(driver, 5).until(
                lambda d: d.execute_script(
                    """
                    const comp = window.dataloaderSectionComponentInstance;
                    const store = window.Alpine && Alpine.store ? Alpine.store('trainer') : null;
                    if (!comp || !store || !Array.isArray(comp.datasets)) { return null; }
                    const dataset = comp.datasets[arguments[0]];
                    const saved = store.prepareDatasetsForSave(comp.datasets)[arguments[0]] || {};
                    return dataset.dataset_type === 'conditioning'
                        && !Object.prototype.hasOwnProperty.call(dataset, 'train_batch_size')
                        && !Object.prototype.hasOwnProperty.call(saved, 'train_batch_size')
                        ? { datasetType: dataset.dataset_type }
                        : null;
                    """,
                    dataset_index,
                )
            )
            self.assertEqual(unsupported_state["datasetType"], "conditioning")

            hidden_for_conditioning = WebDriverWait(driver, 5).until(
                lambda d: d.execute_script(
                    """
                    const input = document.querySelector('.dataset-modal input[x-model\\\\.number\\\\.lazy="editingDataset.train_batch_size"]');
                    const field = input ? input.closest('.col-md-4') : null;
                    return field ? window.getComputedStyle(field).display === 'none' : false;
                    """
                )
            )
            self.assertTrue(hidden_for_conditioning)

            eval_state = WebDriverWait(driver, 5).until(
                lambda d: d.execute_script(
                    """
                    const comp = window.dataloaderSectionComponentInstance;
                    const store = window.Alpine && Alpine.store ? Alpine.store('trainer') : null;
                    const dataset = comp && Array.isArray(comp.datasets) ? comp.datasets[arguments[0]] : null;
                    if (!dataset || !store) { return null; }
                    dataset.train_batch_size = 7;
                    dataset.dataset_type = 'eval';
                    comp.onDatasetTypeChange(dataset);
                    const saved = store.prepareDatasetsForSave(comp.datasets)[arguments[0]] || {};
                    return !Object.prototype.hasOwnProperty.call(dataset, 'train_batch_size')
                        && !Object.prototype.hasOwnProperty.call(saved, 'train_batch_size')
                        ? { datasetType: dataset.dataset_type }
                        : null;
                    """,
                    dataset_index,
                )
            )
            self.assertEqual(eval_state["datasetType"], "eval")

        self.for_each_browser("test_dataset_train_batch_size_marks_unsaved_and_saves_clean_json", scenario)

    def test_dataset_vae_cache_options_mark_unsaved(self) -> None:
        """Toggling per-dataset VAE cache options should update Alpine state and mark datasets dirty."""
        self.seed_defaults()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            datasets_tab = DatasetsTab(driver, base_url=self.base_url)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_datasets_tab()
            trainer_page.wait_for_tab("datasets")

            datasets_tab.add_dataset("image")
            dataset_index = datasets_tab.get_dataset_count() - 1
            driver.execute_script(
                "const store = window.Alpine && Alpine.store ? Alpine.store('trainer') : null;"
                "if (store) { store.hasUnsavedChanges = false; }"
            )

            dataset_id, row_key = driver.execute_script(
                "const comp = window.dataloaderSectionComponentInstance;"
                "const dataset = comp && comp.datasets ? comp.datasets[arguments[0]] : null;"
                "if (!dataset) { return null; }"
                "if (typeof comp.expandSectionIfCollapsed === 'function') { comp.expandSectionIfCollapsed(dataset, 'card'); }"
                "if (typeof comp.setListTab === 'function') { comp.setListTab(dataset, 'advanced'); }"
                "return [dataset.id, dataset._uiKey];",
                dataset_index,
            )
            self.assertIsInstance(dataset_id, str)

            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script(
                    "return !!document.getElementById('vae-cache-ondemand-' + arguments[0]);",
                    row_key,
                )
            )
            self.assertTrue(
                driver.execute_script(
                    "const checkbox = document.getElementById('vae-cache-ondemand-' + arguments[0]);"
                    "checkbox.scrollIntoView({ block: 'center' });"
                    "checkbox.click();"
                    "return checkbox.checked;",
                    row_key,
                )
            )
            ondemand_state = WebDriverWait(driver, 5).until(
                lambda d: d.execute_script(
                    "const comp = window.dataloaderSectionComponentInstance;"
                    "const store = window.Alpine && Alpine.store ? Alpine.store('trainer') : null;"
                    "const dataset = comp && Array.isArray(comp.datasets)"
                    "  ? comp.datasets.find((candidate) => candidate && candidate.id === arguments[0])"
                    "  : null;"
                    "return dataset && dataset.vae_cache_ondemand === true"
                    "  && store && store.hasUnsavedChanges === true;",
                    dataset_id,
                )
            )
            self.assertTrue(ondemand_state)
            driver.execute_script(
                "const store = window.Alpine && Alpine.store ? Alpine.store('trainer') : null;"
                "if (store) { store.hasUnsavedChanges = false; }"
            )

            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script(
                    "return !!document.getElementById('vae-cache-disable-' + arguments[0]);",
                    row_key,
                )
            )
            self.assertFalse(
                driver.execute_script(
                    "return document.getElementById('vae-cache-disable-' + arguments[0]).checked;",
                    row_key,
                )
            )
            self.assertTrue(
                driver.execute_script(
                    "const checkbox = document.getElementById('vae-cache-disable-' + arguments[0]);"
                    "checkbox.scrollIntoView({ block: 'center' });"
                    "checkbox.click();"
                    "return checkbox.checked;",
                    row_key,
                )
            )

            state = WebDriverWait(driver, 5).until(
                lambda d: d.execute_script(
                    "const comp = window.dataloaderSectionComponentInstance;"
                    "const store = window.Alpine && Alpine.store ? Alpine.store('trainer') : null;"
                    "const dataset = comp && Array.isArray(comp.datasets)"
                    "  ? comp.datasets.find((candidate) => candidate && candidate.id === arguments[0])"
                    "  : null;"
                    "const state = {"
                    "  enabled: !!(dataset && dataset.vae_cache_disable === true),"
                    "  unsaved: !!(store && store.hasUnsavedChanges === true)"
                    "};"
                    "return state.enabled && state.unsaved ? state : null;",
                    dataset_id,
                )
            )
            self.assertTrue(state["enabled"])
            self.assertTrue(state["unsaved"])

        self.for_each_browser("test_dataset_vae_cache_options_mark_unsaved", scenario)

    def test_audio_identity_transfer_controls_mark_unsaved(self) -> None:
        """Audio identity-transfer controls should update Alpine state and enable saving."""
        self.seed_defaults()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            datasets_tab = DatasetsTab(driver, base_url=self.base_url)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_datasets_tab()
            trainer_page.wait_for_tab("datasets")

            datasets_tab.add_dataset("audio")
            dataset_index = datasets_tab.get_dataset_count() - 1
            driver.execute_script(
                "const store = window.Alpine && Alpine.store ? Alpine.store('trainer') : null;"
                "if (store) { store.hasUnsavedChanges = false; }"
            )

            dataset_id, row_key = driver.execute_script(
                "const comp = window.dataloaderSectionComponentInstance;"
                "const dataset = comp && comp.datasets ? comp.datasets[arguments[0]] : null;"
                "if (!dataset) { return null; }"
                "if (typeof comp.expandSectionIfCollapsed === 'function') { comp.expandSectionIfCollapsed(dataset, 'card'); }"
                "if (typeof comp.setListTab === 'function') { comp.setListTab(dataset, 'audio'); }"
                "return [dataset.id, dataset._uiKey];",
                dataset_index,
            )
            self.assertIsInstance(dataset_id, str)

            checkbox_id = f"audio-identity-transfer-{row_key}"
            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script("return !!document.getElementById(arguments[0]);", checkbox_id)
            )
            self.assertTrue(
                driver.execute_script(
                    "const checkbox = document.getElementById(arguments[0]);"
                    "checkbox.scrollIntoView({ block: 'center' });"
                    "checkbox.click();"
                    "return checkbox.checked;",
                    checkbox_id,
                )
            )

            enabled_state = WebDriverWait(driver, 5).until(
                lambda d: d.execute_script(
                    """
                    const comp = window.dataloaderSectionComponentInstance;
                    const store = window.Alpine && Alpine.store ? Alpine.store('trainer') : null;
                    const saveButton = document.querySelector('button[aria-label="Save dataset configuration"]');
                    const dataset = comp && Array.isArray(comp.datasets)
                        ? comp.datasets.find((candidate) => candidate && candidate.id === arguments[0])
                        : null;
                    const transform = dataset && Array.isArray(dataset.data_transforms)
                        ? dataset.data_transforms.find((entry) => entry && entry.task === 'identity_transfer')
                        : null;
                    return transform && transform.method === 'rvc'
                        && store && store.hasUnsavedChanges === true
                        && saveButton && saveButton.offsetParent !== null
                        && saveButton.classList.contains('btn-warning')
                        ? { dirty: store.hasUnsavedChanges, transformId: transform.id }
                        : null;
                    """,
                    dataset_id,
                )
            )
            self.assertTrue(enabled_state["dirty"])
            self.assertEqual(enabled_state["transformId"], f"{dataset_id}_identity_transfer")

            driver.execute_script(
                "const store = window.Alpine && Alpine.store ? Alpine.store('trainer') : null;"
                "if (store) { store.hasUnsavedChanges = false; }"
            )

            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script(
                    """
                    return Array.from(document.querySelectorAll('.dataset-list-item-expanded input'))
                        .some((input) => input.placeholder === 'org/voice-artifact');
                    """
                )
            )
            driver.execute_script(
                """
                const input = Array.from(document.querySelectorAll('.dataset-list-item-expanded input'))
                    .find((candidate) => candidate.placeholder === 'org/voice-artifact');
                input.scrollIntoView({ block: 'center' });
                input.value = 'RareConcepts/test-voice';
                input.dispatchEvent(new Event('input', { bubbles: true }));
                input.dispatchEvent(new Event('change', { bubbles: true }));
                """
            )

            edited_state = WebDriverWait(driver, 5).until(
                lambda d: d.execute_script(
                    """
                    const comp = window.dataloaderSectionComponentInstance;
                    const store = window.Alpine && Alpine.store ? Alpine.store('trainer') : null;
                    const saveButton = document.querySelector('button[aria-label="Save dataset configuration"]');
                    const dataset = comp && Array.isArray(comp.datasets)
                        ? comp.datasets.find((candidate) => candidate && candidate.id === arguments[0])
                        : null;
                    const transform = dataset && Array.isArray(dataset.data_transforms)
                        ? dataset.data_transforms.find((entry) => entry && entry.task === 'identity_transfer')
                        : null;
                    return transform && transform.model && transform.model.hub_model_id === 'RareConcepts/test-voice'
                        && store && store.hasUnsavedChanges === true
                        && saveButton && saveButton.offsetParent !== null
                        && saveButton.classList.contains('btn-warning')
                        ? { hubModelId: transform.model.hub_model_id, dirty: store.hasUnsavedChanges }
                        : null;
                    """,
                    dataset_id,
                )
            )
            self.assertTrue(edited_state["dirty"])
            self.assertEqual(edited_state["hubModelId"], "RareConcepts/test-voice")

        self.for_each_browser("test_audio_identity_transfer_controls_mark_unsaved", scenario)

    def test_text_embed_cache_options_mark_unsaved(self) -> None:
        """Text cache mode controls should update the text_embeds entry and mark datasets dirty."""
        self.seed_defaults()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            datasets_tab = DatasetsTab(driver, base_url=self.base_url)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_datasets_tab()
            trainer_page.wait_for_tab("datasets")

            datasets_tab.add_dataset("text_embeds")
            dataset_index = datasets_tab.get_dataset_count() - 1
            driver.execute_script(
                "const store = window.Alpine && Alpine.store ? Alpine.store('trainer') : null;"
                "if (store) { store.hasUnsavedChanges = false; }"
            )

            dataset_id, row_key = driver.execute_script(
                "const comp = window.dataloaderSectionComponentInstance;"
                "const dataset = comp && comp.datasets ? comp.datasets[arguments[0]] : null;"
                "if (!dataset) { return null; }"
                "if (typeof comp.expandSectionIfCollapsed === 'function') { comp.expandSectionIfCollapsed(dataset, 'card'); }"
                "if (typeof comp.setListTab === 'function') { comp.setListTab(dataset, 'storage'); }"
                "return [dataset.id, dataset._uiKey];",
                dataset_index,
            )
            self.assertIsInstance(dataset_id, str)

            for field in ("text-cache-ondemand-storage-", "text-cache-disable-storage-", "text-cache-encode-only-storage-"):
                WebDriverWait(driver, 10).until(
                    lambda d, prefix=field: d.execute_script(
                        "return !!document.getElementById(arguments[0] + arguments[1]);",
                        prefix,
                        row_key,
                    )
                )
                self.assertTrue(
                    driver.execute_script(
                        "const checkbox = document.getElementById(arguments[0] + arguments[1]);"
                        "checkbox.scrollIntoView({ block: 'center' });"
                        "checkbox.click();"
                        "return checkbox.checked;",
                        field,
                        row_key,
                    )
                )

            state = WebDriverWait(driver, 5).until(
                lambda d: d.execute_script(
                    "const comp = window.dataloaderSectionComponentInstance;"
                    "const store = window.Alpine && Alpine.store ? Alpine.store('trainer') : null;"
                    "const dataset = comp && Array.isArray(comp.datasets)"
                    "  ? comp.datasets.find((candidate) => candidate && candidate.id === arguments[0])"
                    "  : null;"
                    "return dataset && dataset.text_cache_ondemand === true"
                    "  && dataset.text_cache_disable === true && dataset.text_cache_encode_only === true"
                    "  && store && store.hasUnsavedChanges === true;",
                    dataset_id,
                )
            )
            self.assertTrue(state)

        self.for_each_browser("test_text_embed_cache_options_mark_unsaved", scenario)

    def test_dataset_search(self) -> None:
        """Test searching/filtering datasets."""
        self.seed_defaults()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            datasets_tab = DatasetsTab(driver, base_url=self.base_url)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_datasets_tab()
            trainer_page.wait_for_tab("datasets")

            # Add multiple datasets
            datasets_tab.add_dataset("image")
            datasets_tab.add_dataset("video")
            datasets_tab.add_dataset("text_embeds")

            # All should be visible initially (auto text embed + 3 added)
            self.assertEqual(datasets_tab.get_filtered_dataset_count(), 4)

            # Search for "image"
            datasets_tab.search_datasets("image")
            self.assertEqual(datasets_tab.get_filtered_dataset_count(), 1)

            # Clear search
            datasets_tab.clear_dataset_search()
            self.assertEqual(datasets_tab.get_filtered_dataset_count(), 4)

            # Search for "video"
            datasets_tab.search_datasets("video")
            self.assertEqual(datasets_tab.get_filtered_dataset_count(), 1)

        self.for_each_browser("test_dataset_search", scenario)

    def test_caption_generator_edit_save_and_reload(self) -> None:
        self.seed_defaults()
        config_path = self.config_dir / "default" / "multidatabackend.json"
        config_path.write_text(
            json.dumps(
                [
                    {
                        "id": "generated-captions",
                        "type": "local",
                        "dataset_type": "caption",
                        "instance_data_dir": "data/prompts",
                        "caption_strategy": "textfile",
                        "metadata_backend": "discovery",
                    }
                ]
            ),
            encoding="utf-8",
        )

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            datasets_tab = DatasetsTab(driver, base_url=self.base_url)
            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_datasets_tab()
            trainer_page.wait_for_tab("datasets")
            driver.execute_script(
                """
                document.querySelector('#datasets-tab-content .hero-dismiss-btn').click();
                const toggle = document.querySelector('[data-dataset-id="generated-captions"] .list-item-toggle');
                if (toggle.getAttribute('aria-expanded') !== 'true') toggle.click();
            """
            )
            driver.execute_script("document.querySelector('.dataset-list-item-expanded [data-editor-tab=captions]').click()")

            def visible_field(selector):
                self.dismiss_onboarding(driver)
                element = WebDriverWait(driver, 10).until(
                    lambda d: next(
                        (element for element in d.find_elements(By.CSS_SELECTOR, selector) if element.is_displayed()), False
                    )
                )
                driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", element)
                return element

            extensions = visible_field(".caption-file-extensions")
            extensions.send_keys("jsonl", Keys.TAB)
            visible_field(".caption-generator-enabled").click()
            resolutions = visible_field(".caption-generator-resolutions")
            resolutions.clear()
            resolutions.send_keys("512x512\n768x1024", Keys.TAB)
            batch = visible_field(".caption-generator-batch-size")
            batch.clear()
            batch.send_keys("3", Keys.TAB)
            WebDriverWait(driver, 5).until(
                lambda d: d.execute_script("return Alpine.store('trainer').hasUnsavedChanges === true;")
            )
            prepared = driver.execute_script(
                "return Alpine.store('trainer').prepareDatasetsForSave().find(entry => entry.id === 'generated-captions');"
            )
            self.assertIn("data_generator", prepared, prepared)
            datasets_tab.save_datasets()
            saved = next(entry for entry in json.loads(config_path.read_text()) if entry["id"] == "generated-captions")
            errors = driver.execute_script("return Alpine.store('trainer').datasetValidationErrors;")
            self.assertIn("data_generator", saved, {"prepared": prepared, "errors": errors, "saved": saved})
            self.assertEqual(saved["data_generator"]["resolutions"], ["512x512", "768x1024"])
            self.assertEqual(saved["data_generator"]["batch_size"], 3)
            self.assertEqual(saved["caption_file_extensions"], ["jsonl"])
            WebDriverWait(driver, 5).until(
                lambda d: d.execute_script("return Alpine.store('trainer').hasUnsavedChanges === false;")
            )
            # A second edit after save must enable saving again.
            batch = visible_field(".caption-generator-batch-size")
            batch.clear()
            batch.send_keys("2", Keys.TAB)
            WebDriverWait(driver, 5).until(
                lambda d: d.execute_script("return Alpine.store('trainer').hasUnsavedChanges === true;")
            )
            datasets_tab.save_datasets()
            driver.refresh()
            self.dismiss_onboarding(driver)
            WebDriverWait(driver, 10).until(
                EC.visibility_of_element_located(
                    (By.CSS_SELECTOR, '[data-dataset-id="generated-captions"] .list-item-toggle')
                )
            )
            driver.execute_script(
                """
                const toggle = document.querySelector('[data-dataset-id="generated-captions"] .list-item-toggle');
                if (toggle.getAttribute('aria-expanded') !== 'true') toggle.click();
            """
            )
            driver.execute_script("document.querySelector('.dataset-list-item-expanded [data-editor-tab=captions]').click()")
            self.assertEqual(visible_field(".caption-generator-batch-size").get_attribute("value"), "2")
            self.assertEqual(visible_field(".caption-file-extensions").get_attribute("value"), "jsonl")
            self.assertEqual(visible_field(".caption-generator-resolutions").get_attribute("value"), "512x512\n768x1024")
            visible_field(".caption-generator-enabled").click()
            datasets_tab.save_datasets()
            saved = next(entry for entry in json.loads(config_path.read_text()) if entry["id"] == "generated-captions")
            # Plain captions still require a consuming distiller, so removing the only image source is rejected.
            self.assertIn("data_generator", saved)
            errors = driver.execute_script("return Alpine.store('trainer').datasetValidationErrors;")
            self.assertIn("datasets", errors)

        self.for_each_browser("test_caption_generator_edit_save_and_reload", scenario)


class DatasetLayoutTestCase(WebUITestCase):
    MAX_BROWSERS = 1
    SERVER_MODE = ServerMode.UNIFIED

    def setUp(self):
        super().setUp()
        self.with_sample_environment()
        self.plan = self.config_dir / "test-config" / "multidatabackend.json"
        self.plan.write_text(
            json.dumps(
                [
                    {"id": "portraits", "type": "local", "dataset_type": "image", "instance_data_dir": "photos"},
                    {
                        "id": "cached-text",
                        "type": "local",
                        "dataset_type": "text_embeds",
                        "cache_dir": "text",
                        "default": True,
                    },
                ]
            )
        )

    def open_builder(self, driver):
        driver.get(f"{self.base_url}/health")
        driver.execute_script("localStorage.setItem('st_datasets_hints', JSON.stringify({hero_dismissed: true}))")
        driver.get(f"{self.base_url}/web/trainer#datasets")
        wait = WebDriverWait(driver, 15)
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, '.dataset-list-item[data-dataset-id="portraits"]')))
        self.dismiss_onboarding(driver)
        wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, ".onboarding-overlay")))
        return wait

    def test_dataset_header_saves_active_json_and_keeps_invalid_edits(self):
        def scenario(driver, _browser):
            wait = self.open_builder(driver)
            driver.find_element(By.CSS_SELECTOR, ".mode-switcher button:last-child").click()
            editor = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".json-editor")))
            save = driver.find_element(By.CSS_SELECTOR, '[aria-label="Save dataset configuration"]')
            original = self.plan.read_text()
            editor.clear()
            editor.send_keys("[")
            save.click()
            wait.until(EC.visibility_of_element_located((By.ID, "dataset-json-error")))
            self.assertEqual(driver.switch_to.active_element, editor)
            driver.find_element(By.CSS_SELECTOR, ".mode-switcher button:first-child").click()
            self.assertEqual(editor.get_attribute("value"), "[")
            self.assertEqual(self.plan.read_text(), original)
            rows = json.loads(original)
            rows[0].update(repeats=7, compress_cache=False, custom={"_tag": "preserved"})
            editor.clear()
            editor.send_keys(json.dumps(rows))
            save.click()
            wait.until(lambda d: d.execute_script("return !Alpine.store('trainer').hasUnsavedChanges"))
            saved = json.loads(self.plan.read_text())[0]
            self.assertEqual(saved["repeats"], 7)
            self.assertIs(saved["compress_cache"], False)
            self.assertEqual(saved["custom"], {"_tag": "preserved"})
            driver.find_element(By.CSS_SELECTOR, ".mode-switcher button:first-child").click()
            self.assertEqual(driver.execute_script("return Alpine.store('trainer').datasets[0].repeats"), 7)

        self.for_each_browser("dataset-json-draft", scenario)

    def test_dataset_duplicate_remove_uses_only_the_clicked_row(self):
        def scenario(driver, _browser):
            wait = self.open_builder(driver)
            rows = driver.find_elements(By.CSS_SELECTOR, ".dataset-list-item")
            second = rows[1].find_element(By.CSS_SELECTOR, ".list-item-id-input")
            second.clear()
            second.send_keys("portraits")
            wait.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, ".list-item-id-input[aria-invalid=true]")) == 2)
            rows[1].find_element(By.CSS_SELECTOR, ".dropdown-toggle").click()
            rows[1].find_element(By.CSS_SELECTOR, '[title="Remove"]').click()
            wait.until(EC.alert_is_present()).accept()
            wait.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, ".dataset-list-item")) == 1)
            self.assertEqual(driver.execute_script("return Alpine.store('trainer').datasets[0].dataset_type"), "image")
            self.assertEqual(len(json.loads(self.plan.read_text())), 2)

        self.for_each_browser("dataset-remove-collision", scenario)

    def test_review_missing_downsample_target_from_another_section(self):
        def scenario(driver, _browser):
            wait = self.open_builder(driver)

            def find_setting(field):
                search = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".editor-nav input")))
                search.send_keys(field, Keys.ENTER)
                return wait.until(
                    lambda d: (
                        d.switch_to.active_element
                        if d.execute_script("return document.activeElement.closest('[data-section]') !== null")
                        else False
                    )
                )

            find_setting("maximum_image_size").send_keys("2048", Keys.TAB)
            find_setting("repeats")
            driver.find_element(By.CSS_SELECTOR, '[aria-label="Save dataset configuration"]').click()
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "[data-editor-tab=basic] .text-danger")))
            go = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".dataset-list .alert-danger .btn-link")))
            driver.execute_script("arguments[0].scrollIntoView({block:'center',behavior:'instant'})", go)
            go.click()
            target = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, 'input[placeholder="Target size"]')))
            wait.until(lambda d: d.switch_to.active_element == target)
            target.send_keys("1024", Keys.TAB)
            DatasetsTab(driver, base_url=self.base_url).save_datasets()
            self.assertEqual(json.loads(self.plan.read_text())[0]["target_downsample_size"], 1024)

        self.for_each_browser("dataset-review-target", scenario)

    def test_editor_search_type_transitions_and_tar_settings(self):
        def scenario(driver, _browser):
            wait = self.open_builder(driver)

            def visible(selector):
                return wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, selector)))

            def find_setting(query, key):
                search = visible(".dataset-editor [type=search]")
                search.send_keys(query, Keys.ENTER)
                return wait.until(
                    lambda d: (
                        d.switch_to.active_element
                        if d.execute_script(
                            "return document.activeElement.closest('[data-setting]')?.dataset.setting === arguments[0]", key
                        )
                        else False
                    )
                )

            backend = 'select[x-model="editingDataset.type"]'
            Select(visible(backend)).select_by_value("webshart")
            visible('input[x-model="editingDataset.source"]').send_keys("org/photos")
            Select(visible(".webshart-format")).select_by_value("parquet")
            target = find_setting("buffer_size", "webshart.format")
            self.assertEqual(target.get_attribute("value"), "parquet")
            Select(target).select_by_value("tar")
            for label, key, value in [
                ("Subfolder", "subfolder", "train"),
                ("webshart.parallel_downloads", "parallel_downloads", "7"),
                ("Buffer size", "buffer_size", "112"),
                ("max_file_size", "max_file_size", "98765"),
                ("shard_cache_gb", "shard_cache_gb", "0"),
            ]:
                find_setting(label, "webshart." + key).send_keys(value, Keys.TAB)
            find_setting("optimize captions", "webshart_optimize_captions").send_keys(Keys.SPACE)
            DatasetsTab(driver, base_url=self.base_url).save_datasets()
            saved = json.loads(self.plan.read_text())[0]
            for key, value in {
                "subfolder": "train",
                "parallel_downloads": 7,
                "buffer_size": 112,
                "max_file_size": 98765,
                "shard_cache_gb": 0,
                "optimize_captions": True,
            }.items():
                self.assertEqual(saved["webshart"][key], value)
            wait = self.open_builder(driver)
            self.assertEqual(find_setting("Buffer size", "webshart.buffer_size").get_attribute("value"), "112")
            opener = visible('[data-dataset-id="portraits"] [title="Expand editor"]')
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'})", opener)
            opener.click()
            visible("dialog[open] .webshart-buffer-size")
            size = driver.get_window_size()
            self.addCleanup(driver.set_window_size, size["width"], size["height"])
            driver.set_window_size(390, 680)
            mobile = visible("dialog[open] .editor-nav-select")
            Select(mobile).select_by_value("storage")
            Select(visible(backend)).select_by_value("huggingface")
            prepared = driver.execute_script("return Alpine.store('trainer').prepareDatasetsForSave()[0]")
            self.assertEqual(prepared["caption_strategy"], "huggingface")
            self.assertNotIn("webshart", prepared)
            Select(visible(backend)).select_by_value("webshart")
            self.assertEqual(visible('input[x-model="editingDataset.source"]').get_attribute("value"), "org/photos")
            Select(visible(backend)).select_by_value("local")
            visible('textarea[x-model\\.lazy="editingDataset.instance_data_dir"]').send_keys("photos", Keys.TAB)
            driver.switch_to.active_element.send_keys(Keys.ESCAPE)
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, "dialog.dataset-modal")))
            self.assertEqual(driver.switch_to.active_element, opener)
            DatasetsTab(driver, base_url=self.base_url).save_datasets()
            local = json.loads(self.plan.read_text())[0]
            self.assertEqual(
                (local["type"], local["caption_strategy"], local["metadata_backend"]), ("local", "textfile", "discovery")
            )
            self.assertNotIn("webshart", local)
            self.assertNotIn("source", local)

        self.for_each_browser("dataset-webshart-search", scenario)

    def test_memory_storage_in_grid_and_agent_draft_resume(self):
        def scenario(driver, _browser):
            wait = self.open_builder(driver)

            def click(selector):
                element = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))
                driver.execute_script("arguments[0].scrollIntoView({block: 'center', behavior: 'instant'})", element)
                element.click()

            click('[title="Grid view"]')
            click('.dataset-grid-card[data-dataset-id="cached-text"] .btn-primary')
            backend = (By.CSS_SELECTOR, 'dialog[open] select[x-model="editingDataset.type"]')
            Select(wait.until(EC.visibility_of_element_located(backend))).select_by_value("memory")
            size = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "dialog .memory-filesystem-size")))
            size.send_keys("64G")
            click("dialog .editor-footer .btn-primary")
            click('[aria-label="Save dataset configuration"]')
            wait.until(lambda d: d.execute_script("return !Alpine.store('trainer').hasUnsavedChanges"))
            cache = next(row for row in json.loads(self.plan.read_text()) if row["id"] == "cached-text")
            self.assertEqual((cache["type"], cache["memory_filesystem_size"]), ("memory", "64G"))

            driver.execute_script(
                """
                Alpine.store('agentChat').handoffFromWizard = request => {
                    window.datasetHandoff = request;
                    return true;
                };
            """
            )
            click("#open-dataset-wizard")
            click("#dataset-guided-setup")
            name = (By.CSS_SELECTOR, '[x-model="currentDataset.id"]')
            wait.until(EC.visibility_of_element_located(name)).send_keys("birds")
            driver.execute_script(
                """
                const draft = Alpine.$data(document.querySelector('.dataset-wizard-modal')).currentDataset;
                draft.aws_session_token = 'private-fixture';
                draft.source = 'https://example.org/?token=private-fixture';
            """
            )
            click(".dataset-wizard-modal .modal-footer .btn-link")
            wait.until(EC.invisibility_of_element_located(name))
            request = driver.execute_script("return window.datasetHandoff")
            self.assertEqual(request["source"], "dataset-wizard")
            self.assertIn("birds", request["message"])
            self.assertNotIn("private-fixture", request["message"])
            click("#open-dataset-wizard")
            self.assertEqual(wait.until(EC.visibility_of_element_located(name)).get_attribute("value"), "birds")

        self.for_each_browser("dataset-memory-and-wizard", scenario)

    def test_edit_while_saving_keeps_draft_dirty_and_backup_uses_active_editor(self):
        def scenario(driver, _browser):
            wait = self.open_builder(driver)
            driver.find_element(By.CSS_SELECTOR, ".mode-switcher button:last-child").click()
            editor = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".json-editor")))
            driver.execute_script(
                """
                const originalFetch = window.fetch;
                window.fetch = async (url, options) => {
                    const response = await originalFetch(url, options);
                    if (url === '/api/datasets/plan' && options?.method === 'POST') {
                        window.savedPayload = JSON.parse(options.body);
                        await new Promise(resolve => { window.finishSave = resolve; });
                    }
                    return response;
                };
            """
            )
            rows = json.loads(self.plan.read_text())
            rows[0]["repeats"] = 3
            editor.clear()
            editor.send_keys(json.dumps(rows))
            driver.find_element(By.CSS_SELECTOR, ".json-actions button:last-child").click()
            wait.until(EC.element_to_be_clickable((By.ID, "createBackupCheck"))).click()
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "#createBackupCheck ~ div code")))
            wait.until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, ".save-dataset-modal:has(#createBackupCheck) .btn-primary"))
            ).click()
            wait.until(lambda d: d.execute_script("return !!window.finishSave"))
            self.assertTrue(driver.execute_script("return window.savedPayload.createBackup"))
            self.assertEqual(json.loads(self.plan.read_text())[0]["repeats"], 3)
            rows[0]["repeats"] = 4
            editor.clear()
            editor.send_keys(json.dumps(rows))
            driver.execute_script("window.finishSave()")
            wait.until(lambda d: d.execute_script("return !Alpine.store('trainer').datasetSaving"))
            self.assertTrue(driver.execute_script("return Alpine.store('trainer').hasUnsavedChanges"))
            self.assertEqual(json.loads(editor.get_attribute("value"))[0]["repeats"], 4)

        self.for_each_browser("dataset-pending-save", scenario)

    def test_list_controls_filter_rows_and_settings(self):
        def scenario(driver, _browser):
            wait = self.open_builder(driver)
            header = driver.find_element(By.CSS_SELECTOR, ".dataset-list .dataset-builder-header")
            search = header.find_element(By.CSS_SELECTOR, ".dataset-search input")
            toggle = header.find_element(By.CLASS_NAME, "view-toggle")
            self.assertLess(search.rect["x"], toggle.rect["x"])
            self.assertAlmostEqual(toggle.rect["x"] + toggle.rect["width"], header.rect["x"] + header.rect["width"], delta=2)
            self.assertFalse(
                driver.find_elements(By.CSS_SELECTOR, ".dataset-list [data-preset], #dataloaderSection .add-dataset-btn")
            )
            rows = (By.CSS_SELECTOR, ".dataset-list-item")
            driver.execute_script(
                """
                const button = document.querySelector('[data-dataset-id=portraits] .list-item-toggle');
                if (button.getAttribute("aria-expanded") !== "true") button.click();
            """
            )
            settings = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".editor-nav input")))
            settings.send_keys("resolution", Keys.ENTER)
            wait.until(lambda d: "dataset-resolution" in d.switch_to.active_element.get_attribute("class"))
            self.assertEqual(len(driver.find_elements(*rows)), 2)
            search.send_keys("portraits")
            wait.until(lambda d: len(d.find_elements(*rows)) == 1)
            toggle.find_element(By.CSS_SELECTOR, '[title="Grid view"]').click()
            grid = wait.until(EC.visibility_of_all_elements_located((By.CSS_SELECTOR, ".dataset-grid-card")))
            self.assertEqual([el.get_attribute("data-dataset-id") for el in grid], ["portraits"])
            size = driver.get_window_size()
            self.addCleanup(driver.set_window_size, size["width"], size["height"])
            driver.set_window_size(480, 900)
            self.assertTrue(
                driver.execute_script(
                    """
                const row = arguments[0].getBoundingClientRect();
                return row.right <= innerWidth && Array.from(arguments).slice(1).every(control => {
                    const bounds = control.getBoundingClientRect();
                    return bounds.left >= row.left && bounds.right <= row.right && bounds.bottom <= row.bottom;
                });
            """,
                    header,
                    search,
                    toggle,
                )
            )

        self.for_each_browser("dataset-list-controls", scenario)

    def test_keyboard_wizard_shows_source_and_format_before_caches(self):
        def scenario(driver, _browser):
            wait = self.open_builder(driver)

            def button(selector):
                return wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))

            button("#open-dataset-wizard").click()
            button("#dataset-guided-setup").click()
            button('[x-model="currentDataset.id"]').send_keys("birds", Keys.ENTER)
            size = driver.get_window_size()
            self.addCleanup(driver.set_window_size, size["width"], size["height"])
            driver.set_window_size(320, 640)
            button('.wizard-choice[data-backend="webshart"]').send_keys(Keys.SPACE)
            button('.dataset-wizard-modal [aria-label="Continue to next step"]').click()
            source = button("#dataset-wizard-source")
            self.assertTrue(
                driver.execute_script(
                    """
                const body = arguments[0].closest('.modal-body');
                return body.scrollTop === 0 && body.scrollWidth <= body.clientWidth;
            """,
                    source,
                )
            )
            source.send_keys("org/birds")
            Select(button('.dataset-wizard-modal [x-model="currentDataset.webshart.format"]')).select_by_value("parquet")
            self.assertEqual(
                driver.execute_script("return Alpine.$data(arguments[0]).currentDataset.webshart.format", source), "parquet"
            )
            button('.dataset-wizard-modal [aria-label="Cancel and close wizard"]').click()
            self.assertFalse(driver.execute_script("return Alpine.store('trainer').hasUnsavedChanges"))

        self.for_each_browser("dataset-wizard-source", scenario)

    def test_wizard_distinguishes_append_from_preset_replacement(self):
        saved = self.plan.read_text()

        def scenario(driver, _browser):
            wait = self.open_builder(driver)

            def click(selector):
                wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector))).click()

            def ids():
                return driver.execute_script("return Alpine.store('trainer').datasets.map(dataset => dataset.id)")

            wizard = (By.CSS_SELECTOR, ".dataset-wizard-backdrop")
            before = ids()
            click("#open-dataset-wizard")
            click("#dataset-guided-setup")
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, '[x-model="currentDataset.id"]')))
            click('.dataset-wizard-modal [aria-label="Go back to previous step"]')
            click('[data-dataset-type="image"]')
            wait.until(EC.invisibility_of_element_located(wizard))
            appended = ids()
            self.assertEqual(appended[:-1], before)
            self.assertTrue(driver.execute_script("return Alpine.store('trainer').hasUnsavedChanges"))
            click("#open-dataset-wizard")
            preset = '[data-preset="simple-local"]'
            click(preset)
            confirm = wait.until(EC.alert_is_present())
            self.assertIn("Replace 3 datasets", confirm.text)
            confirm.dismiss()
            self.assertEqual(ids(), appended)
            click(preset)
            wait.until(EC.alert_is_present()).accept()
            wait.until(EC.invisibility_of_element_located(wizard))
            self.assertEqual(ids(), ["training-images", "text-embeds"])
            self.assertEqual(self.plan.read_text(), saved)

        self.for_each_browser("dataset-wizard-choices", scenario)

    def test_new_configuration_previews_the_destination_and_supports_keyboard_creation(self):
        def scenario(driver, _browser):
            wait = self.open_builder(driver)
            size = driver.get_window_size()
            self.addCleanup(driver.set_window_size, size["width"], size["height"])
            driver.set_window_size(480, 800)
            launch = driver.find_element(By.CSS_SELECTOR, ".dataset-config-actions button")
            launch.click()
            dialog = wait.until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, '#new-dataloader-config-modal [role="dialog"]'))
            )
            field = dialog.find_element(By.ID, "new-config-name")
            wait.until(lambda d: d.switch_to.active_element == field)
            self.assertFalse(dialog.find_element(By.CSS_SELECTOR, "button[type=submit]").is_enabled())
            field.send_keys("long-training-configuration-" * 3)
            preview = dialog.find_element(By.ID, "new-config-path")
            self.assertTrue(driver.execute_script("return arguments[0].scrollWidth <= arguments[0].clientWidth", preview))
            field.send_keys(Keys.ESCAPE)
            wait.until(EC.invisibility_of_element(dialog))
            wait.until(lambda d: d.switch_to.active_element == launch)

            launch.click()
            wait.until(EC.visibility_of(dialog))
            wait.until(lambda d: d.switch_to.active_element == field)
            self.assertEqual(field.get_attribute("value"), "")
            field.send_keys("my-data")
            destination = self.plan.parent / "multidatabackend-my-data.json"
            self.assertEqual(preview.text, f"test-config/{destination.name}")
            field.send_keys(Keys.ENTER)
            wait.until(EC.invisibility_of_element(dialog))
            self.assertTrue(destination.is_file())
            wait.until(lambda d: d.switch_to.active_element == launch)

        self.for_each_browser("dataset-new-configuration-keyboard", scenario)

    def test_new_configuration_becomes_selectable_in_the_current_environment(self):
        def scenario(driver, _browser):
            wait = self.open_builder(driver)
            driver.find_element(By.CSS_SELECTOR, ".dataset-config-actions button").click()
            wait.until(EC.visibility_of_element_located((By.ID, "new-config-name"))).send_keys("new-data")
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "#new-dataloader-config-modal .btn-primary"))).click()
            name = "multidatabackend-new-data.json"
            wait.until(EC.text_to_be_present_in_element((By.CLASS_NAME, "dataset-config-toggle"), name))
            self.assertTrue((self.plan.parent / name).exists())
            driver.find_element(By.ID, "filterByEnvironment").click()
            driver.find_element(By.CLASS_NAME, "dataset-config-toggle").click()
            active = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".dataset-config-menu .active")))
            self.assertIn(name, active.text)

        self.for_each_browser("dataset-new-configuration", scenario)

    def test_selector_filters_and_loads_long_configuration_names(self):
        def right_edge(element):
            rect = element.rect
            return rect["x"] + rect["width"]

        other = "separate-environment-with-a-long-name-for-training"
        folder = self.config_dir / other
        folder.mkdir()
        path = folder / "multidatabackend-long-alternate-configuration-name.json"
        path.write_text(
            json.dumps([{"id": "alternate", "type": "local", "dataset_type": "image", "instance_data_dir": "alt"}])
        )

        def scenario(driver, _browser):
            wait = self.open_builder(driver)
            toggle = driver.find_element(By.CLASS_NAME, "dataset-config-toggle")
            checkbox = driver.find_element(By.ID, "filterByEnvironment")
            option = (By.XPATH, f'//button[contains(@class,"dataset-config-name")][strong[text()="{other}"]]')
            self.assertIn("test-config", toggle.text)
            label = toggle.find_element(By.CLASS_NAME, "dataset-config-name")
            filename = label.find_element(By.TAG_NAME, "bdi")
            self.assertAlmostEqual(right_edge(filename), right_edge(label), delta=1)
            self.assertEqual(filename.text, self.plan.name)
            checkbox.click()
            toggle.click()
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".dataset-config-menu .active")))
            self.assertFalse(driver.find_elements(*option))
            toggle.click()
            checkbox.click()
            toggle.click()
            alternate = wait.until(EC.element_to_be_clickable(option))
            active = driver.find_element(By.CSS_SELECTOR, ".dataset-config-menu .active")
            self.assertEqual(
                active.find_element(By.TAG_NAME, "strong").rect["x"], alternate.find_element(By.TAG_NAME, "strong").rect["x"]
            )
            current_file = active.find_element(By.TAG_NAME, "span")
            other_file = alternate.find_element(By.TAG_NAME, "span")
            self.assertAlmostEqual(right_edge(current_file), right_edge(other_file), delta=1)
            self.assertEqual(other_file.text, path.name)
            self.assertEqual(alternate.get_attribute("title"), str(path.relative_to(self.config_dir)))
            alternate.click()
            wait.until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, '.dataset-list-item[data-dataset-id="alternate"]'))
            )
            self.assertIn(other, toggle.text)
            self.assertIn(path.name, toggle.get_attribute("title"))
            size = driver.get_window_size()
            self.addCleanup(driver.set_window_size, size["width"], size["height"])
            driver.set_window_size(480, 900)
            toggle.click()
            selected = wait.until(EC.visibility_of_element_located(option))
            self.assertTrue(
                driver.execute_script(
                    """
                return arguments[0].scrollWidth <= arguments[0].clientWidth &&
                    arguments[1].scrollWidth <= arguments[1].clientWidth &&
                    arguments[0].getBoundingClientRect().right <= innerWidth;
            """,
                    toggle,
                    selected,
                )
            )

        self.for_each_browser("dataset-config-selector", scenario)


class DatasetWizardUiSmokeTestCase(_TrainerPageMixin, WebUITestCase):
    """Lightweight UI check for dataset wizard Alpine state."""

    MAX_BROWSERS = 1

    def open_guided_setup(self, driver):
        wait = WebDriverWait(driver, 15)
        launch = wait.until(
            EC.element_to_be_clickable((By.CSS_SELECTOR, "#dataset-panel-configuration .hero-actions .btn-primary"))
        )
        driver.execute_script("arguments[0].scrollIntoView({block: 'center', behavior: 'instant'})", launch)
        launch.click()
        wait.until(EC.element_to_be_clickable((By.ID, "dataset-guided-setup"))).click()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, '[x-model="currentDataset.id"]')))

    def test_dataset_wizard_initializes_modal_state(self) -> None:
        """Dataset wizard should expose new folder/upload state without Alpine errors."""
        datasets_root = self.home_path / "datasets"
        datasets_root.mkdir(parents=True, exist_ok=True)
        self.seed_defaults(datasets_dir=datasets_root)

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_datasets_tab()
            trainer_page.wait_for_tab("datasets")

            # Dismiss any visible toast that might block the button
            trainer_page.dismiss_toast()

            self.open_guided_setup(driver)

            state = driver.execute_script(
                """
                const root = document.querySelector('#datasets-tab-content');
                const comp = window.Alpine && window.Alpine.$data ? window.Alpine.$data(root) : window.datasetWizardComponentInstance;
                if (!comp) { return { ready: false }; }
                try {
                    comp.openNewFolderDialog();
                    const showNewFolder = comp.showNewFolderInput === true;
                    comp.cancelNewFolder();
                    comp.openUploadModal();
                    const uploadOpen = comp.uploadModalOpen === true;
                    comp.closeUploadModal();
                    const hasFields = ['activeSubTab','showNewFolderInput','newFolderName','newFolderError','uploadModalOpen','selectedUploadFiles','captionModalOpen','captionStatus','pendingCaptions']
                        .every(key => key in comp && typeof comp[key] !== 'undefined');
                    return { ready: true, hasFields, showNewFolder, uploadOpen };
                } catch (err) {
                    return { ready: false, error: String(err) };
                }
                """
            )

            self.assertTrue(state.get("ready"), state)
            self.assertTrue(state.get("hasFields"), state)
            self.assertTrue(state.get("showNewFolder"), state)
            self.assertTrue(state.get("uploadOpen"), state)

            step_ready = driver.execute_script(
                """
                const root = document.querySelector('#datasets-tab-content');
                const comp = window.Alpine && window.Alpine.$data ? window.Alpine.$data(root) : window.datasetWizardComponentInstance;
                if (!comp) { return null; }
                const captionsStep = comp.getStepNumber('captions');
                if (!captionsStep) { return null; }
                comp.wizardStep = captionsStep;
                if (typeof comp.updateWizardTitle === 'function') {
                    comp.updateWizardTitle();
                }
                comp.selectedBackend = 'local';
                comp.currentDataset.type = 'local';
                comp.currentDataset.caption_strategy = 'parquet';
                return captionsStep;
                """
            )
            self.assertIsNotNone(step_ready)

            trainer_page.wait.until(
                lambda d: d.execute_script(
                    "const pathInput = document.querySelector('input[x-model=\"currentDataset.parquet.path\"]');"
                    "const filenameInput = document.querySelector('input[x-model=\"currentDataset.parquet.filename_column\"]');"
                    "const captionInput = document.querySelector('input[x-model=\"currentDataset.parquet.caption_column\"]');"
                    "const extToggle = document.querySelector('#identifierExt');"
                    "return !!(pathInput && filenameInput && captionInput && extToggle);"
                )
            )

            parquet_state = driver.execute_script(
                """
                const filenameInput = document.querySelector('input[x-model="currentDataset.parquet.filename_column"]');
                const captionInput = document.querySelector('input[x-model="currentDataset.parquet.caption_column"]');
                const extToggle = document.querySelector('#identifierExt');
                return {
                    filenameValue: filenameInput ? filenameInput.value : null,
                    captionValue: captionInput ? captionInput.value : null,
                    extChecked: extToggle ? extToggle.checked : null
                };
                """
            )
            self.assertEqual(parquet_state.get("filenameValue"), "id")
            self.assertEqual(parquet_state.get("captionValue"), "caption")
            self.assertFalse(parquet_state.get("extChecked"))

            try:
                logs = driver.get_log("browser")
            except Exception:
                logs = []
            for entry in logs:
                message = entry.get("message", "")
                self.assertNotIn("Alpine Expression Error", message)
                self.assertNotIn("is not defined", message)

        self.for_each_browser("test_dataset_wizard_initializes_modal_state", scenario)

    def test_dataset_wizard_name_step_enables_next_after_typing(self) -> None:
        """The Name step should react to Dataset ID input when no primary dataset exists yet."""
        datasets_root = self.home_path / "datasets"
        datasets_root.mkdir(parents=True, exist_ok=True)
        self.seed_defaults(datasets_dir=datasets_root)

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_datasets_tab()
            trainer_page.wait_for_tab("datasets")
            trainer_page.dismiss_toast()

            self.open_guided_setup(driver)

            next_button = trainer_page.wait.until(
                EC.presence_of_element_located(
                    (By.CSS_SELECTOR, ".dataset-wizard-modal button[aria-label='Continue to next step']")
                )
            )
            self.assertFalse(next_button.is_enabled())

            trainer_page.wait.until(
                EC.presence_of_element_located((By.CSS_SELECTOR, ".dataset-wizard-modal input[x-model='currentDataset.id']"))
            )
            driver.execute_script(
                """
                const input = document.querySelector(".dataset-wizard-modal input[x-model='currentDataset.id']");
                input.value = 'primary-images';
                input.dispatchEvent(new Event('input', { bubbles: true }));
                """
            )

            trainer_page.wait.until(
                lambda d: d.execute_script(
                    """
                    const button = document.querySelector(".dataset-wizard-modal button[aria-label='Continue to next step']");
                    return button && !button.disabled;
                    """
                )
            )

            state = driver.execute_script(
                """
                const root = document.querySelector('#datasets-tab-content');
                const comp = window.Alpine && window.Alpine.$data ? window.Alpine.$data(root) : window.datasetWizardComponentInstance;
                return {
                    canProceed: comp ? comp.canProceed === true : null,
                    hasPrimaryDatasetAvailable: comp ? comp.hasPrimaryDatasetAvailable === true : null,
                    regularisationChecked: !!document.querySelector('#regularisationDatasetToggle')?.checked,
                    infoVisible: (() => {
                        const alert = document.querySelector('.dataset-wizard-modal form .alert-info');
                        if (!alert) { return null; }
                        return window.getComputedStyle(alert).display !== 'none';
                    })()
                };
                """
            )
            self.assertTrue(state.get("canProceed"), state)
            self.assertFalse(state.get("hasPrimaryDatasetAvailable"), state)
            self.assertFalse(state.get("regularisationChecked"), state)
            self.assertTrue(state.get("infoVisible"), state)

        self.for_each_browser("test_dataset_wizard_name_step_enables_next_after_typing", scenario)

    def test_dataset_wizard_path_filter_controls_queue_filter_func(self) -> None:
        """Path filter controls should serialize to flat filter_func path keys."""
        datasets_root = self.home_path / "datasets"
        datasets_root.mkdir(parents=True, exist_ok=True)
        self.seed_defaults(datasets_dir=datasets_root)

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_datasets_tab()
            trainer_page.wait_for_tab("datasets")
            trainer_page.dismiss_toast()

            self.open_guided_setup(driver)

            ready = driver.execute_script(
                """
                const root = document.querySelector('#datasets-tab-content');
                const comp = window.Alpine && window.Alpine.$data ? window.Alpine.$data(root) : window.datasetWizardComponentInstance;
                if (!comp) { return false; }
                comp.currentDataset.id = 'filtered-images';
                comp.selectDatasetType('image');
                comp.selectBackend('local');
                comp.currentDataset.show_path_filter = true;
                comp.wizardStep = comp.getStepNumber('config');
                comp.updateWizardTitle();
                return true;
                """
            )
            self.assertTrue(ready)

            trainer_page.wait.until(
                EC.presence_of_element_located(
                    (By.CSS_SELECTOR, ".dataset-wizard-modal input[x-model='currentDataset.filter_path_include']")
                )
            )
            driver.execute_script(
                """
                const includeInput = document.querySelector(".dataset-wizard-modal input[x-model='currentDataset.filter_path_include']");
                const excludeInput = document.querySelector(".dataset-wizard-modal input[x-model='currentDataset.filter_path_exclude']");
                const modeSelect = document.querySelector(".dataset-wizard-modal select[x-model='currentDataset.filter_path_mode']");
                includeInput.value = 'keep, regularisation';
                includeInput.dispatchEvent(new Event('input', { bubbles: true }));
                excludeInput.value = 'watermark';
                excludeInput.dispatchEvent(new Event('input', { bubbles: true }));
                modeSelect.value = 'glob';
                modeSelect.dispatchEvent(new Event('change', { bubbles: true }));
                """
            )

            queued = driver.execute_script(
                """
                const root = document.querySelector('#datasets-tab-content');
                const comp = window.Alpine && window.Alpine.$data ? window.Alpine.$data(root) : window.datasetWizardComponentInstance;
                comp.addDatasetToQueue();
                return comp.datasetQueue[0];
                """
            )
            self.assertEqual(
                queued.get("filter_func"),
                {
                    "path_include": ["keep", "regularisation"],
                    "path_exclude": ["watermark"],
                    "path_match": "glob",
                },
            )
            self.assertNotIn("filter_path_include", queued)
            self.assertNotIn("filter_path_exclude", queued)
            self.assertNotIn("filter_path_mode", queued)
            self.assertNotIn("show_path_filter", queued)

        self.for_each_browser("test_dataset_wizard_path_filter_controls_queue_filter_func", scenario)


class RemoteAccessWizardTestCase(_TrainerPageMixin, WebUITestCase):
    MAX_BROWSERS = 1

    def test_select_zone_and_connect(self):
        def scenario(driver, _browser):
            page = self._trainer_page(driver)
            page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            page.wait_for_tab("basic")
            driver.execute_script(
                """
                const original = window.fetch.bind(window);
                const status = {phase:'disabled', installed:false, install_manager:'Homebrew', enabled:false, hostname:''};
                window.fetch = async (url, opts = {}) => {
                    if (url === '/api/users/meta/auth-status') return Response.json({in_use:true});
                    if (url === '/api/system/remote-access/install') {
                        status.installed = true;
                        return Response.json(status);
                    }
                    if (url === '/api/system/remote-access/inspect') {
                        const zone = JSON.parse(opts.body).zone;
                        return Response.json({zones:['example.org','example.net'],selected:zone,read_access:{}});
                    }
                    if (url === '/api/system/remote-access') {
                        if (opts.method === 'PUT') {
                            const data = JSON.parse(opts.body);
                            window.submittedTunnel = data;
                            Object.assign(status, {enabled:data.enabled,hostname:data.hostname,phase:data.enabled?'connecting':'disabled'});
                        }
                        if (opts.method !== 'PUT' && status.enabled) status.phase = 'connected';
                        return Response.json(status);
                    }
                    return original(url,opts);
                };
            """
            )
            driver.execute_async_script("Alpine.store('cloudAuth').loadAuthStatus().then(arguments[0])")
            driver.find_element(By.CSS_SELECTOR, ".tab-btn[data-tab='ui_settings']").click()
            page.wait_for_tab("ui_settings")
            wait = WebDriverWait(driver, 10)
            card = wait.until(EC.visibility_of_element_located((By.ID, "remote-access-settings")))
            self.assertEqual(card.find_element(By.TAG_NAME, "h6").text, "Remote WebUI Access")
            self.assertFalse(card.find_elements(By.CSS_SELECTOR, ":scope > summary"))
            install = card.find_element(By.XPATH, ".//button[contains(., 'Install cloudflared with Homebrew')]")
            driver.execute_script("arguments[0].scrollIntoView({block:'center'})", install)
            install.click()
            wait.until(EC.invisibility_of_element(install))
            card.find_element(By.ID, "remote-access-token").send_keys("fixture")
            button = card.find_element(By.XPATH, ".//button[contains(., 'Find zones')]")
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", button)
            button.click()
            select = wait.until(EC.visibility_of_element_located((By.ID, "remote-access-zone")))
            Select(select).select_by_visible_text("example.net")
            wait.until(
                lambda d: card.find_element(By.ID, "remote-access-hostname").get_attribute("value") == "training.example.net"
            )
            button = card.find_element(By.XPATH, ".//button[contains(., 'Connect tunnel')]")
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", button)
            button.click()
            wait.until(lambda d: d.execute_script("return window.submittedTunnel?.enabled"))
            wait.until(lambda d: card.find_element(By.ID, "remote-access-token").get_property("value") == "")
            wait.until(lambda d: card.find_element(By.CSS_SELECTOR, ".badge[role='status']").text.lower() == "connected")
            button = card.find_element(By.XPATH, ".//button[contains(., 'Disconnect tunnel')]")
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", button)
            button.click()
            wait.until(lambda d: d.execute_script("return window.submittedTunnel.enabled === false"))

        self.for_each_browser("remote_access_wizard", scenario)


class TrainerRunValidationTestCase(WebUITestCase):
    MAX_BROWSERS = 1

    def test_run_shows_configuration_errors_without_a_separate_validation_step(self) -> None:
        self.with_sample_environment()
        config_path = self.config_dir / "test-config" / "config.json"
        config = json.loads(config_path.read_text())
        config.update({"--num_train_epochs": 2, "--max_train_steps": 5})
        config_path.write_text(json.dumps(config))

        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#basic")
            wait = WebDriverWait(driver, 10)
            wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "input[name='tracker_project_name']")))
            self.dismiss_onboarding(driver)
            self.assertFalse(driver.find_elements(By.ID, "validateBtn"))
            driver.execute_script("window.scrollTo(0, document.body.scrollHeight)")
            wait.until(EC.element_to_be_clickable((By.ID, "runBtn"))).click()
            error = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "#training-status .alert-danger")))
            self.assertIn("num_train_epochs and max_train_steps cannot both be set", error.text)
            wait.until(lambda d: d.execute_script("return arguments[0].getBoundingClientRect().top >= 0", error))
            self.assertTrue(driver.find_element(By.ID, "runBtn").is_enabled())

        self.for_each_browser("run_validation", scenario)


class _CloudProviderPageMixin(_TrainerPageMixin):
    def setUp(self):
        super().setUp()
        self.with_sample_environment()
        state = requests.get(f"{self.base_url}/api/webui/state", timeout=10)
        state.raise_for_status()
        steps = {step["id"]: {"completed_version": step["version"]} for step in state.json()["onboarding"]["steps"]}
        (self.state_dir / "onboarding.json").write_text(json.dumps({"steps": steps}), encoding="utf-8")


class CloudWorkerPoolsTestCase(_CloudProviderPageMixin, WebUITestCase):
    MAX_BROWSERS = 1

    def test_replicate_first_pool_and_launch_history(self):
        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#cloud")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 15)

            def field(element_id):
                return wait.until(EC.element_to_be_clickable((By.ID, element_id)))

            driver.execute_script(
                """
                const original = window.fetch.bind(window);
                const base = '/api/cloud/worker-pools';
                const pools = {};
                window.fetch = async (url, options={}) => {
                    if (!url.startsWith?.(base)) return original(url, options);
                    const path = url.slice(base.length);
                    if (!path) return Response.json({pools, pricing_policies:{}, profiles:[
                        {id:'h100', label:'H100', num_gpus:1}, {id:'h100-x4', label:'4x H100', num_gpus:4}]});
                    if (path.startsWith('/replicate/versions?')) return Response.json(['a'.repeat(64)]);
                    if (path === '/members') {
                        const {pool, member} = JSON.parse(options.body);
                        pools[pool] = [member];
                        return Response.json(pools);
                    }
                    if (path === '/deployments') return Response.json([{request_id:'abc',pool:'Training',
                        pricing_policy:'lowest_total', selected:{member:pools.Training[0]},
                        resource:'abc123', phase:'ready',attempts:1}]);
                    throw new Error('Unexpected pool request');
                };
                """
            )
            field("cloud-open-pools").click()
            dialog = (By.ID, "cloud-worker-pools")
            field("pool-new-name").send_keys("Training")
            self.assertFalse(driver.find_element(By.ID, "pool-name").is_displayed())
            self.assertFalse(driver.find_element(By.ID, "pool-deploy").is_enabled())
            self.assertEqual(field("pool-provider").get_property("value"), "replicate")
            Select(field("pool-profile")).select_by_value("h100-x4")
            field("pool-add").click()
            wait.until(EC.text_to_be_present_in_element(dialog, "4x H100 ·"))
            self.assertFalse(driver.find_element(By.ID, "pool-add").is_enabled())
            field("pool-deploy").click()
            self.assertEqual(field("pool-num_gpus").get_property("value"), "4")
            self.assertFalse(driver.find_element(By.ID, "pool-min_download_mbps").is_displayed())
            field("pool-history").click()
            wait.until(EC.text_to_be_present_in_element(dialog, "Prediction abc123"))
            field("pool-members").click()
            field("pool-new").click()
            field("pool-new-name").send_keys("Second")
            Select(field("pool-provider")).select_by_value("vast")
            field("pool-host").send_keys("31")
            field("pool-add").click()
            self.assertEqual(field("pool-name").get_property("value"), "Second")
            Select(field("pool-name")).select_by_visible_text("Training")
            self.assertFalse(driver.find_element(By.ID, "pool-new-name").is_displayed())
            driver.find_element(By.CSS_SELECTOR, "[aria-label='Close worker pools']").click()
            driver.find_element(By.CSS_SELECTOR, "[data-provider-tab='vast']").click()
            field("cloud-open-pools").click()
            field("pool-min_download_mbps")
            self.assertEqual(field("pool-name").get_property("value"), "Second")

        self.for_each_browser("replicate_pool", scenario)

    def test_pool_pricing_priority_is_saved_per_pool(self):
        url = f"{self.base_url}/api/cloud/worker-pools/members"
        for name in ("Training", "Testing"):
            body = {"pool": name, "member": {"provider": "vast", "target": "31"}}
            requests.put(url, json=body, timeout=10).raise_for_status()
            self.addCleanup(requests.delete, url, json=body, timeout=10)

        def scenario(driver, _browser):
            wait = WebDriverWait(driver, 15)

            def field(selector):
                return wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))

            def open_pools():
                self.dismiss_onboarding(driver)
                field("[data-provider-tab='vast']").click()
                field("#cloud-open-pools").click()
                Select(field("#pool-name")).select_by_visible_text("Training")
                return Select(field("#pool-pricing-policy"))

            driver.get(f"{self.base_url}/web/trainer#cloud")
            priority = open_pools()
            self.assertEqual(priority.first_selected_option.text, "Lowest estimated total")
            priority.select_by_value("lowest_base")
            Select(field("#pool-name")).select_by_visible_text("Testing")
            self.assertEqual(priority.first_selected_option.text, "Lowest estimated total")
            field("[aria-label='Close worker pools']").click()
            driver.refresh()
            self.assertEqual(open_pools().first_selected_option.text, "Lowest base rate")

        self.for_each_browser("pool_pricing", scenario)

    def test_pool_history_error_does_not_follow_member_navigation(self):
        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#cloud")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 10)
            driver.execute_script(
                """
                const original = window.fetch.bind(window);
                window.fetch = (url, options) => {
                    if (url === '/api/cloud/worker-pools/deployments') {
                        return new Promise(resolve => {
                            window.failHistory = () => resolve(Response.json({detail: 'Old history error'}, {status: 500}));
                        });
                    }
                    return original(url, options);
                };
                """
            )
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[data-provider-tab='vast']"))).click()
            wait.until(EC.element_to_be_clickable((By.ID, "cloud-open-pools"))).click()
            members = wait.until(EC.element_to_be_clickable((By.ID, "pool-members")))
            members.send_keys(Keys.END)
            wait.until(lambda d: d.execute_script("return typeof window.failHistory === 'function'"))
            history = driver.find_element(By.ID, "pool-history")
            self.assertEqual(driver.switch_to.active_element, history)
            history.send_keys(Keys.HOME)
            wait.until(EC.visibility_of_element_located((By.ID, "pool-panel-members")))
            driver.execute_async_script("window.failHistory(); requestAnimationFrame(arguments[0])")
            self.assertEqual(members.get_attribute("aria-selected"), "true")
            self.assertEqual(driver.switch_to.active_element, members)
            self.assertFalse(driver.find_element(By.CSS_SELECTOR, "#cloud-worker-pools [role=alert]").is_displayed())
            members.send_keys(Keys.ESCAPE)
            wait.until(EC.invisibility_of_element_located((By.ID, "cloud-worker-pools")))
            self.assertEqual(driver.switch_to.active_element.get_attribute("id"), "cloud-open-pools")

        self.for_each_browser("pool_history_navigation", scenario)

    def test_mixed_pool_approval_and_cancel_from_either_provider(self):
        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#cloud")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 15)

            def click(selector):
                element = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))
                driver.execute_script("arguments[0].scrollIntoView({block:'center',behavior:'instant'})", element)
                element.click()

            click("[data-provider-tab='vast']")
            driver.execute_script(
                """
                const original = window.fetch.bind(window);
                const base = '/api/cloud/worker-pools';
                const pools = {};
                const pricing_policies = {};
                window.fetch = async (url, options={}) => {
                    if (!url.startsWith?.(base)) return original(url, options);
                    const path = url.slice(base.length);
                    if (!path) return Response.json({pools, pricing_policies,
                        profiles:[{id:'h100', label:'H100', num_gpus:1}]});
                    if (path === '/members') {
                        const {pool, member} = JSON.parse(options.body);
                        (pools[pool] ||= []).push(member);
                        return Response.json(pools);
                    }
                    if (path.startsWith('/replicate/versions?')) return Response.json(['pinned-version']);
                    if (path === '/pricing-policy') {
                        const {pool, pricing_policy} = JSON.parse(options.body);
                        pricing_policies[pool] = pricing_policy;
                        return Response.json(pricing_policies);
                    }
                    if (path === '/quotes') {
                        const pricing_policy = pricing_policies.fast || 'lowest_total';
                        const offers = pools.fast.map((member,i) => ({member, offer_id:String(i),
                            hardware:i ? 'H100' : '4090', total_vram_mib:i ? 81920 : 24576,
                            usd_per_hour:i+1, base_usd_per_hour:i ? 2 : 0.5, transfer_usd_per_hour:i ? 0 : 0.5}));
                        if (pricing_policy === 'best_vram_value') offers.reverse();
                        return Response.json({unavailable:[], offers, pricing_policy});
                    }
                    if (path === '/deployments' && options.method === 'POST') {
                        window.approval = JSON.parse(options.body);
                        return Response.json({});
                    }
                    if (path === '/deployments/abc/cancel') {
                        window.cancelled = true;
                        return Response.json({});
                    }
                    if (path === '/deployments') return Response.json([{request_id:'abc',pool:'fast',
                        pricing_policy:window.approval.pricing_policy,
                        phase:window.cancelled ? 'cancelled' : 'connecting',attempts:1,cancel:!!window.cancelled}]);
                    throw new Error('Unexpected pool path');
                };
                """
            )
            click("#cloud-open-pools")
            wait.until(EC.visibility_of_element_located((By.ID, "pool-new-name"))).send_keys("fast")
            driver.find_element(By.ID, "pool-host").send_keys("31")
            click("#pool-add")
            dialog = (By.ID, "cloud-worker-pools")
            wait.until(EC.text_to_be_present_in_element(dialog, "Host #31"))
            Select(driver.find_element(By.ID, "pool-provider")).select_by_value("replicate")
            click("#pool-add")
            wait.until(EC.text_to_be_present_in_element(dialog, "Replicate · H100"))
            click("[aria-label='Close worker pools']")
            click("[data-provider-tab='replicate']")
            click("#cloud-open-pools")
            original = driver.get_window_size()
            self.addCleanup(driver.set_window_size, original["width"], original["height"])
            driver.set_window_size(320, 640)
            click("#pool-compare")
            wait.until(EC.text_to_be_present_in_element(dialog, "Over limit"))
            results = driver.find_element(By.CLASS_NAME, "pool-results")
            wait.until(lambda d: d.switch_to.active_element == results)
            self.assertTrue(
                driver.execute_script(
                    """
                    const dialog = document.querySelector('#cloud-worker-pools');
                    const body = dialog.querySelector('.pool-content');
                    const table = dialog.querySelector('.pool-offers');
                    const visible = element => {
                        const rect = element.getBoundingClientRect();
                        return element.contains(document.elementFromPoint(rect.x + rect.width / 2, rect.y + rect.height / 2));
                    };
                    return visible(dialog.querySelector('[aria-label="Close worker pools"]')) &&
                        visible(table.querySelector('.pool-total')) && visible(table.querySelector('.pool-rank')) &&
                        [dialog, body, table].every(el => el.scrollWidth <= el.clientWidth + 1);
                    """
                )
            )
            self.assertFalse(driver.execute_script("return Alpine.store('trainer').formDirty"))
            driver.set_window_size(original["width"], original["height"])
            first = (By.CSS_SELECTOR, "#cloud-worker-pools tbody tr:first-of-type")
            wait.until(EC.text_to_be_present_in_element(first, "Vast.ai"))
            Select(driver.find_element(By.ID, "pool-pricing-policy")).select_by_value("best_vram_value")
            wait.until(EC.invisibility_of_element_located((By.ID, "pool-start")))
            click("#pool-compare")
            wait.until(EC.text_to_be_present_in_element(first, "Replicate"))
            self.assertIn("Over limit", driver.find_element(*first).text)
            self.assertIn("40.00", driver.find_element(*first).text)
            self.assertIsNone(driver.execute_script("return window.approval"))
            limit = driver.find_element(By.ID, "pool-limit")
            self.assertEqual(limit.get_property("value"), "1")
            limit.send_keys(Keys.HOME, Keys.DELETE, "2")
            wait.until_not(EC.text_to_be_present_in_element(dialog, "Over limit"))
            click("#pool-start")
            wait.until(EC.text_to_be_present_in_element(dialog, "connecting"))
            body = driver.execute_script("return window.approval")
            self.assertEqual(body["max_usd_per_hour"], 2)
            self.assertEqual(body["pricing_policy"], "best_vram_value")
            self.assertEqual([q["member"]["provider"] for q in body["offers"]], ["replicate", "vast"])
            self.assertIn("Most GPU memory per dollar", driver.find_element(*dialog).text)
            click("#cloud-worker-pools > section .btn-outline-danger")
            wait.until(EC.text_to_be_present_in_element(dialog, "cancelled"))

        self.for_each_browser("mixed_pool", scenario)


class CloudSpendingLimitTestCase(_CloudProviderPageMixin, WebUITestCase):
    MAX_BROWSERS = 1

    def test_cloud_footer_tracks_provider_and_period(self):
        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#cloud")
            self.dismiss_onboarding(driver)
            self._show_configured_cloud_dashboard(driver)
            wait = WebDriverWait(driver, 12)
            footer = (By.CSS_SELECTOR, ".cloud-stats-bar")
            bar = wait.until(EC.visibility_of_element_located(footer))
            self.assertEqual(len(driver.find_elements(*footer)), 1)
            driver.execute_script(
                """
                const original = window.fetch.bind(window);
                window.fetch = (url, options) => {
                    if (typeof url !== 'string' || !url.startsWith('/api/metrics?')) return original(url, options);
                    const params = new URL(url, location.href).searchParams;
                    const days = Number(params.get('days'));
                    if (days === 90) return Promise.resolve(new Response(null, {status: 503}));
                    const vast = params.get('provider') === 'vast';
                    const billed = days === 7 ? 2 : 14;
                    return Promise.resolve(Response.json({
                        period_days: days, total_cost: vast ? billed + 0.75 : 42,
                        billed_usd: billed, estimated_usd: 0.75, reserved_usd: 1.25,
                        total_runtime_hours: vast ? (days === 7 ? 0.005 : 12.75) : 3.5,
                        lifetime_runtime_hours: vast ? 905.25 : 42.5,
                        job_count: 3, jobs_by_status: {completed: 3}, avg_job_duration_seconds: 120
                    }));
                };
                """
            )

            def click(selector):
                control = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))
                driver.execute_script("arguments[0].scrollIntoView({block:'center',behavior:'instant'})", control)
                control.click()

            click("[data-provider-tab='vast']")
            wait.until(EC.text_to_be_present_in_element(footer, "$14.75"))
            self.assertEqual(bar.get_attribute("data-provider"), "vast")
            for value in ("$14.00", "$0.75", "$1.25"):
                self.assertIn(value, bar.text)
            self.assertNotIn("Connected", bar.text)
            click(".cloud-stats-bar .period-selector button:first-child")
            wait.until(EC.text_to_be_present_in_element(footer, "$2.75"))
            self.assertNotIn("Job runtime", bar.text)
            self.assertNotIn("Lifetime", bar.text)
            self.assertEqual(bar.find_element(By.CSS_SELECTOR, "[aria-pressed=true]").text, "7d")
            click("[data-provider-tab='replicate']")
            wait.until(EC.text_to_be_present_in_element(footer, "$42.00"))
            self.assertNotIn("Job runtime", bar.text)
            self.assertNotIn("Avg Duration", bar.text)
            self.assertNotIn("/hr", bar.text)
            self.assertTrue(bar.find_element(By.ID, "replicate-limit").is_displayed())
            self.assertNotIn("$1.25", bar.text)
            click("[data-provider-tab='vast']")
            wait.until(EC.text_to_be_present_in_element(footer, "$2.75"))
            click(".cloud-stats-bar .period-selector button:last-child")
            wait.until(EC.text_to_be_present_in_element(footer, "Usage unavailable"))
            self.assertNotIn("$", bar.text)
            self.assertNotIn("<0.01 h", bar.text)
            self.assertNotIn("905.25 h", bar.text)
            driver.refresh()
            self.dismiss_onboarding(driver)
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".cloud-stats-bar[data-provider='vast']")))
            wait.until(
                lambda d: d.execute_script(
                    "return Alpine.$data(document.querySelector('#cloud-tab-content')).metricsProvider === 'vast'"
                )
            )
            self.assertIn("Spent", driver.find_element(*footer).text.title())

        self.for_each_browser("cloud_footer", scenario)

    def test_spending_settings_follow_provider_and_require_stop_opt_in(self):
        def scenario(driver, browser):
            page = self._trainer_page(driver)
            wait = WebDriverWait(driver, 12)

            def open_cloud():
                page.navigate_to_trainer()
                self.dismiss_onboarding(driver)
                page.click_element(By.CSS_SELECTOR, ".tab-btn[data-tab='cloud']")
                page.click_element(By.CSS_SELECTOR, "[data-provider-tab='replicate']")
                self._show_configured_cloud_dashboard(driver)

            def control(name):
                return wait.until(EC.element_to_be_clickable((By.ID, "cost-limit-" + name)))

            def open_settings(provider):
                page.click_element(By.CSS_SELECTOR, f"[data-provider-tab='{provider}']")
                trigger = (
                    "#replicate-limit"
                    if provider == "replicate"
                    else ".cloud-action-bar [aria-controls='cloud-settings-panel']"
                )
                page.click_element(By.CSS_SELECTOR, trigger)
                wait.until(
                    EC.visibility_of_element_located((By.CSS_SELECTOR, f"#cloud-spending-limit[data-provider='{provider}']"))
                )
                control("enabled")

            def close_settings():
                page.click_element(By.CSS_SELECTOR, "#cloud-settings-panel [aria-label='Close configuration']")
                wait.until(EC.invisibility_of_element_located((By.ID, "cloud-settings-panel")))

            def saved(provider, key, value):
                def check(_):
                    response = requests.get(
                        f"{self.base_url}/api/cloud/cost-limit/status", params={"provider": provider}, timeout=5
                    )
                    response.raise_for_status()
                    return response.json()[key] == value

                wait.until(check)
                control("enabled")

            open_cloud()
            for provider, amount in [("replicate", 14), ("vast", 26)]:
                open_settings(provider)
                self.assertFalse(control("enabled").is_selected())
                field = control("amount")
                field.send_keys(Keys.HOME, Keys.SHIFT, Keys.END, Keys.NULL, str(amount), Keys.TAB)
                saved(provider, "limit_amount", amount)
                control("enabled").click()
                saved(provider, "enabled", True)
                Select(control("period")).select_by_value("daily")
                saved(provider, "period", "daily")
                Select(control("action")).select_by_value("block")
                saved(provider, "action", "block")
                self.assertFalse(control("stop").is_selected())
                if provider == "vast":
                    control("stop").click()
                    wait.until(EC.alert_is_present()).dismiss()
                    self.assertFalse(control("stop").is_selected())
                    control("stop").click()
                    wait.until(EC.alert_is_present()).accept()
                    saved(provider, "stop_running", True)
                close_settings()
            driver.refresh()
            open_cloud()
            for provider, amount in [("replicate", 14), ("vast", 26)]:
                open_settings(provider)
                self.assertTrue(control("enabled").is_selected())
                self.assertEqual(float(control("amount").get_attribute("value")), amount)
                self.assertEqual(control("stop").is_selected(), provider == "vast")
                control("enabled").click()
                saved(provider, "enabled", False)
                saved(provider, "stop_running", False)
                close_settings()

        self.for_each_browser("cloud_spending_limits", scenario)


class JobQueueNavigationTestCase(_CloudProviderPageMixin, WebUITestCase):
    MAX_BROWSERS = 1

    def test_cloud_has_no_queue_or_job_polling_after_navigation(self):
        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#job_queue")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 15)
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[x-ref='queueToggle']"))).click()
            panel = wait.until(EC.visibility_of_element_located((By.ID, "queue-controls")))
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".queue-stepper")))
            self.assert_theme_styles(driver, panel, {".scheduler-sections": {"backgroundColor": "var(--field-bg)"}})
            driver.execute_script(
                """
                window.queuePage = Alpine.$data(document.getElementById('job-queue-tab-content'));
                const fetch = window.fetch;
                window.queueRequests = [];
                window.fetch = (url, options) => {
                    if (String(url).startsWith('/api/queue') || String(url).startsWith('/api/cloud/jobs?')) {
                        window.queueRequests.push(String(url));
                    }
                    return fetch(url, options);
                };
                """
            )
            self._trainer_page(driver).click_element(By.CSS_SELECTOR, ".tab-btn[data-tab='cloud']")
            self._show_configured_cloud_dashboard(driver)
            wait.until(lambda d: d.execute_script("return window.queuePage.pollingInterval === null"))
            cloud = driver.find_element(By.ID, "cloud-tab-content")
            self.assertFalse(
                cloud.find_elements(By.CSS_SELECTOR, "#queue-controls, #cloud-job-queue, .job-list, .job-runtime")
            )
            self.assertNotIn("Job Queue", cloud.text)
            self.assertEqual(driver.execute_script("return window.queueRequests"), [])
            self.assertTrue(cloud.find_element(By.ID, "cloud-open-pools").is_displayed())
            cloud.find_element(By.CSS_SELECTOR, ".cloud-action-links a[href='#job_queue']").click()
            wait.until(EC.visibility_of_element_located((By.ID, "job-queue-tab-content")))

        self.for_each_browser("queue_navigation", scenario)


class CloudToolbarActionsTestCase(_CloudProviderPageMixin, WebUITestCase):
    MAX_BROWSERS = 1

    def test_replicate_account_links_to_ui_settings_when_git_mirror_is_disabled(self):
        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#cloud")
            self.dismiss_onboarding(driver)
            self._show_configured_cloud_dashboard(driver)
            wait = WebDriverWait(driver, 12)
            self.assertFalse(driver.find_elements(By.CSS_SELECTOR, ".tab-btn[data-tab=git_mirror]"))
            driver.execute_script("Alpine.$data(document.querySelector('#cloud-tab-content')).hints.git_dismissed = false")
            account = (By.CSS_SELECTOR, ".cloud-action-bar [aria-controls='cloud-settings-panel']")
            wait.until(EC.element_to_be_clickable(account)).click()
            link = wait.until(EC.element_to_be_clickable((By.ID, "replicate-git-settings")))
            self.assertEqual(link.text, "Open UI Settings")
            link.click()
            wait.until(EC.visibility_of_element_located((By.ID, "ui-git-mirror-enabled")))

        self.for_each_browser("replicate_git_settings", scenario)

    def test_providers_share_the_toolbar_and_configuration_drawer(self) -> None:

        def scenario(driver, browser):
            page = self._trainer_page(driver)
            wait = WebDriverWait(driver, 10)
            page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            page.click_element(By.CSS_SELECTOR, ".tab-btn[data-tab='cloud']")
            self._show_configured_cloud_dashboard(driver)
            self.assertEqual(driver.find_element(By.CSS_SELECTOR, "[data-provider-tab='replicate']").text, "Replicate")

            toolbar = driver.find_element(By.CSS_SELECTOR, ".cloud-action-bar")
            self.assertEqual(len(driver.find_elements(By.CSS_SELECTOR, ".cloud-action-bar")), 1)
            self.assertFalse(toolbar.find_elements(By.ID, "cloud-validate-btn"))
            settings = toolbar.find_element(By.CSS_SELECTOR, "[aria-controls='cloud-settings-panel']")
            billing = toolbar.find_element(By.CSS_SELECTOR, "a[title='Billing']")
            panel = driver.find_element(By.ID, "cloud-settings-panel")
            for provider, billing_url, settings_id in (
                ("replicate", "https://replicate.com/account/billing", "replicate-api-key-status"),
                ("vast", "https://cloud.vast.ai/billing/", "vast-config-key"),
            ):
                page.click_element(By.CSS_SELECTOR, f"[data-provider-tab='{provider}']")
                controls = [el for el in toolbar.find_elements(By.CSS_SELECTOR, "button, a") if el.is_displayed()]
                labels = [
                    "",
                    "All jobs",
                    "Worker Pools",
                    "Account" if provider == "replicate" else "Configuration",
                    "Billing",
                ]
                self.assertEqual([el.text for el in controls], labels)
                self.assertEqual(billing.get_attribute("href"), billing_url)
                self.assertEqual(billing.get_attribute("target"), "_blank")
                for width in (390, 710, 1024, 1025, 1040, 1280):
                    if browser == "chrome":
                        driver.execute_cdp_cmd(
                            "Emulation.setDeviceMetricsOverride",
                            {"width": width, "height": 900, "deviceScaleFactor": 1, "mobile": True},
                        )
                    else:
                        driver.set_window_size(width, 900)
                    wait.until(lambda _d: [el.text for el in controls] == labels)
                    if width >= 1024:
                        self._wait_for_cloud_toolbar_row(driver, toolbar, width)
                    self.assertTrue(
                        driver.execute_script(
                            """
                            const toolbar = arguments[0].getBoundingClientRect();
                            return arguments[1].every(el => {
                                const r = el.getBoundingClientRect();
                                return r.left >= toolbar.left && r.right <= Math.min(toolbar.right, innerWidth);
                            });
                            """,
                            toolbar,
                            controls,
                        ),
                        f"{provider} toolbar overflow at {width}px",
                    )
                if browser == "chrome":
                    driver.execute_cdp_cmd("Emulation.clearDeviceMetricsOverride", {})
                self.assertEqual(settings.get_attribute("aria-expanded"), "false")
                settings.click()
                wait.until(EC.visibility_of_element_located((By.ID, settings_id)))
                self.assertEqual(settings.get_attribute("aria-expanded"), "true")
                self.assertTrue(driver.execute_script("return arguments[0].matches(':modal')", panel))
                other_settings = "replicate-api-key-status" if provider == "vast" else "vast-config-key"
                self.assertFalse(panel.find_element(By.ID, other_settings).is_displayed())
                guide = panel.find_element(By.CSS_SELECTOR, "a[title='Documentation']")
                self.assertTrue(guide.is_displayed())
                self.assertIn("browse-vastai-gpus" if provider == "vast" else "/REPLICATE/", guide.get_attribute("href"))
                if provider == "vast":
                    driver.switch_to.active_element.send_keys(Keys.ESCAPE)
                else:
                    panel.find_element(By.CSS_SELECTOR, "button[aria-label='Close configuration']").click()
                wait.until(EC.invisibility_of_element(panel))
                wait.until(lambda _d: settings.get_attribute("aria-expanded") == "false")
                self.assertEqual(driver.switch_to.active_element, settings)
                self.assertFalse(toolbar.find_elements(By.CLASS_NAME, "cloud-submit-btn"))
                self.assertTrue(driver.find_element(By.ID, "runBtn").is_enabled())

        self.for_each_browser("cloud_toolbar_actions", scenario)


class CloudTabVisibilityTestCase(_TrainerPageMixin, WebUITestCase):
    """Ensure the Cloud tab default matches UI Settings."""

    MAX_BROWSERS = 1

    def test_cloud_tab_visible_when_default_setting_omitted(self) -> None:
        self.with_sample_environment()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.wait_for_tab("basic")

            cloud_tab = WebDriverWait(driver, 10).until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, ".tab-btn[data-tab='cloud']"))
            )
            self.assertTrue(cloud_tab.is_displayed())

            settings_tab = WebDriverWait(driver, 10).until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, ".tab-btn[data-tab='ui_settings']"))
            )
            settings_tab.click()
            trainer_page.wait_for_tab("ui_settings")

            checkbox = WebDriverWait(driver, 10).until(EC.presence_of_element_located((By.ID, "ui-cloud-tab-enabled")))
            self.assertTrue(checkbox.is_selected())

        self.for_each_browser("test_cloud_tab_visible_when_default_setting_omitted", scenario)


class VastCloudMarketplaceTestCase(_CloudProviderPageMixin, WebUITestCase):
    MAX_BROWSERS = 1

    def dismiss_storage_intro(self, driver, wait):
        self.addCleanup(driver.execute_script, "localStorage.removeItem('storage_hero_dismissed')")
        wait.until(
            EC.element_to_be_clickable((By.CSS_SELECTOR, "#storage-tab-content .hero-actions .btn-outline-secondary"))
        ).click()

    def test_vast_publishing_uses_account_storage(self):
        url = f"{self.base_url}/api/storage"
        initial = requests.get(url, timeout=5).json()["settings"]

        def restore():
            revision = requests.get(url, timeout=5).json()["settings"]["revision"]
            requests.put(url, json={**initial, "revision": revision}, timeout=5).raise_for_status()

        self.addCleanup(restore)
        settings = {
            **initial,
            "cloud": "Hub",
            "workers": {**initial["workers"], "other": "@return"},
            "vast": "",
            "destinations": [
                *initial["destinations"],
                {"name": "Hub", "kind": "hub", "repo": "team/model", "hub_token": "test-write"},
                {"name": "Disk", "kind": "directory", "path": "local"},
            ],
        }
        requests.put(url, json=settings, timeout=5).raise_for_status()

        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#cloud")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 15)
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[data-provider-tab='vast']"))).click()
            configure = (By.CSS_SELECTOR, ".cloud-action-bar [aria-controls='cloud-settings-panel']")
            wait.until(EC.element_to_be_clickable(configure)).click()
            picker = (By.ID, "vast-output")
            select = Select(wait.until(EC.element_to_be_clickable(picker)))
            self.assertEqual(select.first_selected_option.text, "Inherit · Hub")
            self.assertNotIn("Disk", [option.text for option in select.options])
            select.select_by_value("@return")
            wait.until(EC.element_to_be_clickable((By.ID, "vast-save-output"))).click()
            wait.until(EC.text_to_be_present_in_element((By.ID, "cloud-settings-panel"), "Vast.ai destination saved."))
            saved = requests.get(url, timeout=5).json()["settings"]
            self.assertEqual(saved["vast"], "@return")
            for key in ("workers", "cloud", "replicate"):
                self.assertEqual(saved[key], settings[key])
            driver.find_element(By.CSS_SELECTOR, "[aria-label='Close configuration']").click()
            wait.until(EC.invisibility_of_element_located((By.ID, "cloud-settings-panel")))
            wait.until(EC.element_to_be_clickable(configure)).click()
            self.assertEqual(
                Select(wait.until(EC.element_to_be_clickable(picker))).first_selected_option.text, "Return to orchestrator"
            )
            driver.find_element(
                By.XPATH,
                "//*[@id='cloud-settings-panel']//button[normalize-space()='Manage storage defaults' and ancestor::section]",
            ).click()
            self.dismiss_storage_intro(driver, wait)
            wait.until(lambda d: d.find_element(By.ID, "storage-vast").get_attribute("value") == "@return")
            driver.find_element(By.ID, "storage-tab-targets").click()
            row = wait.until(
                EC.visibility_of_element_located((By.XPATH, "//table[@aria-label='Saved storage targets']//tr[th='Hub']"))
            )
            self.assertIn("Full training state off", row.text)
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'})", row)
            row.find_element(By.XPATH, ".//button[.='Edit']").click()
            toggle = wait.until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, '#storage-panel-targets [x-model="draft.full_training_state"]'))
            )
            self.assertFalse(toggle.is_selected())
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'})", toggle)
            toggle.click()
            save_target = driver.find_element(By.ID, "storage-target-save")
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'})", save_target)
            save_target.click()
            wait.until(lambda _: "Full training state enabled" in row.text)
            saved = requests.get(url, timeout=5).json()["settings"]
            self.assertTrue(
                next(target for target in saved["destinations"] if target["name"] == "Hub")["full_training_state"]
            )

        self.for_each_browser("vast_publishing", scenario)

    def test_vast_dials_presets_and_exact_values(self):
        from selenium.webdriver.common.action_chains import ActionChains

        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#cloud")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 10)
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[data-provider-tab='vast']"))).click()
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[aria-controls='cloud-vast-offers']"))).click()
            wait.until(EC.visibility_of_element_located((By.ID, "cloud-vast-offers-form")))
            marketplace = driver.find_element(By.ID, "cloud-vast-marketplace")
            for width, rows in ((1100, 1), (740, 1), (366, 2), (296, 2)):
                positions = driver.execute_script(
                    """
                    const [panel, width] = arguments;
                    panel.style.width = width + 'px';
                    const form = panel.querySelector('#cloud-vast-offers-form');
                    return Array.from(form.querySelectorAll('.vast-dial'),
                                      el => Math.round(el.getBoundingClientRect().bottom));
                    """,
                    marketplace,
                    width,
                )
                self.assertEqual(len(positions), 4)
                self.assertEqual(len(set(positions)), rows, positions)
                self.assertLessEqual(marketplace.get_property("scrollWidth"), marketplace.get_property("clientWidth"))
            driver.execute_script("arguments[0].style.removeProperty('width')", marketplace)

            def dial(name):
                return marketplace.find_element(By.CLASS_NAME, "vast-dial--" + name)

            gpu = dial("gpus").find_element(By.TAG_NAME, "svg")
            driver.execute_script("arguments[0].scrollIntoView({block:'center',behavior:'instant'})", gpu)
            radius = round(gpu.rect["width"] * 57 / 144)
            drag = ActionChains(driver).move_to_element_with_offset(gpu, 0, -radius).click_and_hold()
            drag.move_by_offset(radius, radius).release().perform()
            self.assertEqual(driver.find_element(By.ID, "cloud-vast-gpus").get_property("value"), "4")
            vram = dial("vram").find_element(By.CSS_SELECTOR, "button:last-child")
            vram.send_keys(Keys.SPACE)
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".vast-memory strong"), "320 GB"))
            self.assertEqual(vram.get_attribute("aria-pressed"), "true")

            hours = dial("hours")
            hours.find_element(By.CSS_SELECTOR, "button:last-child").click()
            self.assertEqual(hours.find_element(By.TAG_NAME, "input").get_property("value"), "24")
            arc = hours.find_element(By.TAG_NAME, "svg")
            ActionChains(driver).move_to_element_with_offset(arc, 0, -radius).click().perform()
            self.assertEqual(hours.find_element(By.TAG_NAME, "input").get_property("value"), "6")
            disk = dial("disk")
            disk.find_element(By.CSS_SELECTOR, "button:last-child").click()
            size = disk.find_element(By.TAG_NAME, "input")
            self.assertEqual(size.get_property("value"), "500")
            size.clear()
            size.send_keys("1024")
            self.assertEqual(size.get_property("value"), "1024")
            self.assertFalse(disk.find_elements(By.CSS_SELECTOR, "button[aria-pressed='true']"))
            self.assertFalse(driver.find_element(By.CLASS_NAME, "vast-results").is_displayed())

        self.for_each_browser("vast_dials", scenario)

    def test_direct_cloud_load_search_and_provider_switch(self):

        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#cloud")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 15)
            replicate = (By.CSS_SELECTOR, "[data-provider-tab='replicate']")
            vast = (By.CSS_SELECTOR, "[data-provider-tab='vast']")
            panel = (By.ID, "cloud-vast-marketplace")
            wait.until(EC.element_to_be_clickable(vast))
            self.assertEqual(driver.find_element(*replicate).text, "Replicate")
            self.assertEqual(driver.find_element(*replicate).get_attribute("aria-selected"), "true")
            self.assertFalse(driver.find_element(*panel).is_displayed())
            toolbar = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".cloud-action-bar")))
            self.assertFalse(toolbar.find_elements(By.CLASS_NAME, "cloud-submit-btn"))
            run = driver.find_element(By.ID, "runBtn")
            self.assertTrue(run.is_enabled())
            driver.execute_script(
                """
                const original = window.fetch.bind(window);
                window.vastSearches = [];
                window.diskRequests = [];
                window.fetch = async (url, options) => {
                    if (url === '/api/training/worker-disk') {
                        const inputs = JSON.parse(options.body);
                        window.diskRequests.push(inputs);
                        return Response.json({environment: inputs.environment,
                            disk_gb: inputs.environment === 'test-config' ? 185 : 240, notes: []});
                    }
                    if (typeof url !== 'string' || !url.startsWith('/api/cloud/providers/vast/offers?')) {
                        return original(url, options);
                    }
                    window.vastSearches.push(Object.fromEntries(new URL(url, location.href).searchParams));
                    if (window.vastSearches.length === 2) return Response.json({offers: []});
                    return Response.json({offers: [{
                        id: 1, host_id: 31, machine_id: 123, storage_usd_per_gb_month: 0.12, gpu_name: 'L40S', num_gpus: 4, vram_mib: 49140,
                        usd_per_hour: 2.1, duration_seconds: 45000, geolocation: 'Oregon, US',
                        download_mbps: 1250.5, upload_mbps: 340, download_usd_per_tib: 1.25, upload_usd_per_tib: 3.75
                    }, {
                        id: 2, host_id: 32, machine_id: 124, gpu_name: 'A6000', num_gpus: 4, vram_mib: 49152, geolocation: 'Canada, CA',
                        usd_per_hour: 3, duration_seconds: 86400, download_mbps: null, upload_mbps: 500,
                        download_usd_per_tib: null, upload_usd_per_tib: 0
                    }]});
                };
                """
            )
            driver.find_element(*vast).click()
            wait.until(EC.visibility_of_element_located(panel))
            self.assertEqual(driver.find_element(*vast).get_attribute("aria-selected"), "true")
            self.assertTrue(run.is_enabled())
            self.assertEqual(driver.execute_script("return window.vastSearches.length"), 0)
            self.assertEqual(driver.execute_script("return window.diskRequests"), [])
            self.assertFalse(driver.find_element(By.ID, "cloud-vast-offers").is_displayed())
            self.assertFalse(driver.find_element(By.ID, "cloud-vast-volumes").is_displayed())
            setup = wait.until(
                EC.element_to_be_clickable(
                    (By.CSS_SELECTOR, "#cloud-vast-marketplace .hero-cta button:not(.hero-dismiss-btn):last-child")
                )
            )
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'})", setup)
            setup.click()
            wait.until(EC.visibility_of_element_located((By.ID, "vast-config-key")))
            close = (By.CSS_SELECTOR, "button[aria-label='Close configuration']")
            driver.find_element(*close).click()
            wait.until(EC.invisibility_of_element_located((By.ID, "cloud-settings-panel")))
            self.assertEqual(driver.switch_to.active_element, setup)
            find_gpus = driver.find_element(
                By.XPATH, "//*[@id='cloud-vast-marketplace']//button[normalize-space()='Find GPUs']"
            )
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", find_gpus)
            find_gpus.click()
            wait.until(EC.visibility_of_element_located((By.ID, "cloud-vast-offers")))
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, "#cloud-vast-marketplace .hero-cta")))

            disk = driver.find_element(By.ID, "cloud-vast-disk")
            wait.until(lambda _: disk.get_property("value") == "185")
            self.assertEqual(
                driver.execute_script("return window.diskRequests"), [{"provider": "vast", "environment": "test-config"}]
            )
            self.assertEqual(driver.execute_script("return window.vastSearches"), [])
            Select(driver.find_element(By.ID, "cloud-vast-gpus")).select_by_value("4")
            Select(driver.find_element(By.ID, "cloud-vast-vram")).select_by_value("48")
            hours = driver.find_element(By.ID, "cloud-vast-hours")
            hours.clear()
            hours.send_keys("12")
            submit = (By.CSS_SELECTOR, "#cloud-vast-offers-form button[type='submit']")
            driver.find_element(*submit).click()

            table_rows = (By.CSS_SELECTOR, "#cloud-vast-offers tr.vast-offer")
            rows = wait.until(EC.visibility_of_all_elements_located(table_rows))
            cells = rows[0].find_elements(By.CSS_SELECTOR, "td:not(.vast-check)")
            self.assertEqual(cells[0].text, "48GB L40S")
            self.assertEqual(cells[1].find_element(By.TAG_NAME, "span").accessible_name, "United States")
            self.assertIn("1,250.5", cells[2].text)
            self.assertIn("340", cells[2].text)
            self.assertEqual([cell.text for cell in cells[3:5]], ["$2.100", "$2.100"])
            price = (By.CSS_SELECTOR, ".vast-price strong")
            wait.until(EC.text_to_be_present_in_element(price, "$2.100/hr"))
            self.assertIn("L40S", driver.find_element(By.CLASS_NAME, "vast-price").text)
            self.assertIn("—", rows[1].text)
            driver.execute_script("arguments[0].scrollIntoView({block:'center',behavior:'instant'})", cells[0])
            cells[0].click()
            detail = wait.until(EC.visibility_of_element_located((By.ID, "vast-details-1")))
            for value in ("Host #31", "Machine #123", "12 h", "$1.25", "$3.75", "$0.128849"):
                self.assertIn(value, detail.text)
            cells[0].click()
            network = driver.find_element(By.ID, "vast-network-options")
            summary = network.find_element(By.TAG_NAME, "summary")
            driver.execute_script("arguments[0].scrollIntoView({block:'center',behavior:'instant'})", summary)
            summary.send_keys(Keys.ENTER)
            upload = driver.find_element(By.ID, "cloud-vast-upload")
            download = driver.find_element(By.ID, "cloud-vast-download")
            upload.clear()
            upload.send_keys("1")
            wait.until(EC.text_to_be_present_in_element(table_rows, "A6000"))
            wait.until(EC.text_to_be_present_in_element(price, "$3.000/hr"))
            self.assertIn("A6000", driver.find_element(By.CLASS_NAME, "vast-price").text)
            self.assertIn("$3.000", rows[1].text)
            self.assertEqual([cell.text for cell in cells[3:5]], ["$2.100", "$5.850"])
            track = rows[1].find_element(By.CLASS_NAME, "vast-rate-track")
            price_bar = track.find_element(By.CLASS_NAME, "vast-price-bar")
            self.assertAlmostEqual(price_bar.rect["width"] / track.rect["width"], 3 / 5.85, places=2)
            download.clear()
            download.send_keys("0.5")
            wait.until(EC.text_to_be_present_in_element(table_rows, "$6.475"))
            wait.until(EC.text_to_be_present_in_element(price, "$6.475/hr"))
            self.assertIn("Transfer $4.375", driver.find_element(By.CLASS_NAME, "vast-price-key").text)
            bar = driver.find_element(By.CSS_SELECTOR, ".vast-price .vast-price-bar")
            self.assertAlmostEqual(
                bar.find_element(By.TAG_NAME, "span").rect["width"] / bar.rect["width"], 2.1 / 6.475, places=2
            )
            self.assertEqual(
                [cell.text for cell in rows[1].find_elements(By.CSS_SELECTOR, "td:not(.vast-check)")[3:5]],
                ["$3.000", "Unavailable"],
            )
            self.assertFalse(track.is_displayed())
            for field in (upload, download):
                field.send_keys(Keys.END, *[Keys.BACKSPACE] * len(field.get_property("value")))
            wait.until(lambda _d: rows[0].find_elements(By.CSS_SELECTOR, "td:not(.vast-check)")[4].text == "$2.100")
            self.assertEqual(driver.execute_script("return window.vastSearches.length"), 1)
            self.assertEqual(
                driver.execute_script("return window.vastSearches[0]"),
                {"num_gpus": "4", "min_vram_gb": "48", "min_hours": "12", "disk_gb": "185"},
            )

            replicate_button = driver.find_element(*replicate)
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", replicate_button)
            replicate_button.click()
            wait.until(EC.invisibility_of_element_located(panel))
            self.assertEqual(driver.find_element(*replicate).get_attribute("aria-selected"), "true")
            driver.execute_script("Alpine.store('trainer').activeEnvironment = 'second'")
            driver.find_element(*vast).click()
            wait.until(lambda _: disk.get_property("value") == "240")
            wait.until(EC.element_to_be_clickable(submit)).click()
            wait.until(EC.text_to_be_present_in_element(panel, "No offers match these filters"))
            self.assertEqual(
                driver.execute_script("return window.vastSearches[1]"),
                {"num_gpus": "4", "min_vram_gb": "48", "min_hours": "12", "disk_gb": "240"},
            )
            configuration = (By.CSS_SELECTOR, ".cloud-action-bar [aria-controls='cloud-settings-panel']")
            driver.find_element(*configuration).click()
            wait.until(EC.visibility_of_element_located((By.ID, "vast-config-key")))
            self.assertEqual(driver.find_element(*configuration).get_attribute("aria-expanded"), "true")
            driver.find_element(*close).click()
            wait.until(EC.invisibility_of_element_located((By.ID, "cloud-settings-panel")))
            self.assertTrue(driver.find_element(By.ID, "cloud-vast-offers").is_displayed())
            self.assertEqual(driver.find_element(By.ID, "cloud-vast-hours").get_property("value"), "12")

        self.for_each_browser("vast_cloud_marketplace", scenario)

    def test_cloud_remembers_provider_across_navigation_and_refresh(self):
        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#cloud")
            wait = WebDriverWait(driver, 15)
            vast = (By.CSS_SELECTOR, "[data-provider-tab='vast']")
            replicate = (By.CSS_SELECTOR, "[data-provider-tab='replicate']")
            marketplace = (By.ID, "cloud-vast-marketplace")

            def assert_provider(provider):
                tab = wait.until(EC.element_to_be_clickable(provider))
                self.assertEqual(tab.get_attribute("aria-selected"), "true")
                visibility = EC.visibility_of_element_located if provider == vast else EC.invisibility_of_element_located
                wait.until(visibility(marketplace))
                self.assertTrue(driver.find_element(By.ID, "runBtn").is_enabled())
                self.assertFalse(driver.find_elements(By.CLASS_NAME, "cloud-submit-btn"))

            assert_provider(replicate)
            driver.find_element(*vast).click()
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[aria-controls='cloud-vast-offers']"))).click()
            wait.until(EC.visibility_of_element_located((By.ID, "cloud-vast-offers")))

            old_tab = driver.find_element(*vast)
            driver.find_element(By.CSS_SELECTOR, ".tab-btn[data-tab='cloud']").click()
            wait.until(EC.staleness_of(old_tab))
            assert_provider(vast)

            old_tab = driver.find_element(*vast)
            driver.find_element(By.CSS_SELECTOR, ".tab-btn[data-tab='basic']").click()
            wait.until(EC.staleness_of(old_tab))
            driver.find_element(By.CSS_SELECTOR, ".tab-btn[data-tab='cloud']").click()
            assert_provider(vast)
            for panel in ("cloud-vast-offers", "cloud-vast-volumes", "cloud-vast-hosts"):
                self.assertFalse(driver.find_element(By.ID, panel).is_displayed(), panel)

            driver.refresh()
            assert_provider(vast)
            driver.find_element(*replicate).click()
            assert_provider(replicate)
            self.assertFalse(driver.find_elements(By.ID, "cloud-job-queue"))
            driver.refresh()
            assert_provider(replicate)

        self.for_each_browser("cloud_reopen", scenario)

    def test_offer_pool_registration_and_reuse(self):
        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#cloud")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 15)
            driver.execute_script(
                """
                const original = window.fetch.bind(window);
                const root = '/api/cloud/providers/vast';
                const preferences = {pool_names:['Training'], pools: {Training: [42]}, bans:{}, hero_dismissed: true};
                window.registrations = [];
                const workers = [];
                window.fetch = async (url, options = {}) => {
                    if (url === root + '/settings') return Response.json({can_register:true, preferences});
                    if (typeof url === 'string' && url.startsWith(root + '/offers?')) {
                        return Response.json({offers:[{
                            id:12, host_id:31, machine_id:123, gpu_name:'RTX 4090', num_gpus:1,
                            vram_mib:24576, usd_per_hour:0.3, duration_seconds:86400
                        }]});
                    }
                    if (url === root + '/workers') {
                        const body = JSON.parse(options.body);
                        registrations.push(body);
                        if (registrations.length === 1) return Response.json({detail:'Price changed'}, {status:409});
                        const pool = body.add_to_pool;
                        preferences.pools[pool] = [...(preferences.pools[pool] || []), 31];
                        const result = {worker_id:'vast-test',preferences};
                        if (!workers.length) {
                            workers.push({worker_id:'vast-test',name:'Vast #31 · RTX 4090',status:'connecting',provider:'vast'});
                            result.token = 'one-time-test-token';
                        }
                        return Response.json(result);
                    }
                    if (url === '/api/admin/workers') return Response.json({workers});
                    if (url === '/api/admin/workers/vast-test/revision') return Response.json({connected:false});
                    return original(url, options);
                };
                """
            )

            def control(selector):
                element = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))
                driver.execute_script("arguments[0].scrollIntoView({block:'center',behavior:'instant'})", element)
                return element

            control("[data-provider-tab='vast']").click()
            control("[aria-controls='cloud-vast-offers']").click()
            form = control("#cloud-vast-offers-form")
            driver.execute_script("arguments[0].requestSubmit()", form)
            control("#cloud-vast-offers tr.vast-offer td.fw-semibold").click()
            pool = control("#vast-details-12 input[aria-label='Pool name']")
            pool.send_keys(" Training ")
            submit = "#vast-details-12 button[type=submit]"
            dialog = ".vast-worker-dialog[open]"
            control(submit).click()
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, dialog), "Price changed"))
            control(dialog + " button").click()
            self.assertEqual(pool.get_property("value").strip(), "Training")
            self.assertNotIn("Remove from Training", driver.find_element(By.ID, "vast-details-12").text)

            control(submit).click()
            self.assertEqual(control("#vast-worker-token").get_property("value"), "one-time-test-token")
            self.assertIn("Host pool: Training", driver.find_element(By.CSS_SELECTOR, dialog).text)
            control(dialog + " button").click()
            self.assertIn("Remove from Training", driver.find_element(By.ID, "vast-details-12").text)
            self.assertEqual(pool.get_property("value"), "")
            pool.send_keys("Second", Keys.ENTER)
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, dialog), "token is unchanged"))
            self.assertFalse(driver.find_elements(By.ID, "vast-worker-token"))
            control(dialog + " button").click()
            requests = driver.execute_script("return registrations")
            self.assertEqual([r["add_to_pool"] for r in requests], ["Training", "Training", "Second"])
            for body in requests:
                self.assertEqual(body["deployment"], "manual")
                self.assertEqual((body["offer_id"], body["host_id"], body["machine_id"]), (12, 31, 123))
                self.assertEqual(body["max_usd_per_hour"], 0.3)
            button = driver.find_element(By.XPATH, "//*[@id='cloud-vast-offers']//button[.='GPU Workers']")
            driver.execute_script("arguments[0].scrollIntoView({block:'center',behavior:'instant'})", button)
            button.click()
            wait.until(
                EC.text_to_be_present_in_element((By.CSS_SELECTOR, "#workers-tab-content .worker-summary"), "Vast #31")
            )
            self.assertEqual(len(driver.find_elements(By.CSS_SELECTOR, "#workers-tab-content .worker-summary")), 1)

        self.for_each_browser("vast_offer_pool", scenario)

    def test_add_checked_offers_across_pages_and_retry_failures(self):
        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#cloud")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 15)
            driver.execute_script(
                """
                const original = window.fetch.bind(window);
                const root = '/api/cloud/providers/vast';
                const preferences = {pool_names:['Training'], pools:{}, bans:{}, hero_dismissed:true};
                const offers = Array.from({length: 12}, (_, i) => ({
                    id:i+1, host_id:i+101, machine_id:i+201, gpu_name:'RTX 4090', num_gpus:1,
                    vram_mib:24576, usd_per_hour:i+1, duration_seconds:86400
                }));
                window.registrations = [];
                window.fetch = async (url, options = {}) => {
                    if (url === root + '/settings') return Response.json({can_register:true, preferences});
                    if (typeof url === 'string' && url.startsWith(root + '/offers?')) return Response.json({offers});
                    if (url === root + '/workers') {
                        const {offer_id, host_id, add_to_pool, deployment} = JSON.parse(options.body);
                        registrations.push([offer_id, add_to_pool, deployment]);
                        if (offer_id === 11 && registrations.length === 2) {
                            return Response.json({detail:'Price changed'}, {status:409});
                        }
                        if (!preferences.pool_names.includes(add_to_pool)) preferences.pool_names.push(add_to_pool);
                        (preferences.pools[add_to_pool] ??= []).push(host_id);
                        const result = {preferences, worker_id:'vast-' + offer_id};
                        if (add_to_pool !== 'Training') result.token = 'token-' + offer_id;
                        return Response.json(result);
                    }
                    return original(url, options);
                };
                """
            )

            def control(selector):
                element = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))
                driver.execute_script("arguments[0].scrollIntoView({block:'center',behavior:'instant'})", element)
                return element

            control("[data-provider-tab='vast']").click()
            control("[aria-controls='cloud-vast-offers']").click()
            driver.execute_script("arguments[0].requestSubmit()", control("#cloud-vast-offers-form"))
            results = control(".vast-results")
            check_page = control(".vast-check input")
            check_one = ".vast-offer .vast-check input"
            submit = ".vast-bulk-pool button[type=submit]"
            pool = control(".vast-bulk-pool input")

            def pool_names():
                return driver.execute_script("return Array.from(arguments[0].list.options, el => el.value)", pool)

            self.assertEqual(pool_names(), ["Training"])
            self.assertNotIn("Training", driver.find_element(By.ID, "vast-host-pool").text)
            pool.send_keys(" New pool ")
            self.assertFalse(driver.find_element(By.CSS_SELECTOR, submit).is_enabled())
            control(check_one).click()
            self.assertFalse(driver.find_elements(By.CSS_SELECTOR, ".vast-selected"))
            self.assertTrue(check_page.get_property("indeterminate"))
            control(".vast-results nav button:last-child").click()
            self.assertFalse(check_page.get_property("indeterminate"))
            check_page.send_keys(Keys.SPACE)
            self.assertIn("3 selected (1 off page)", results.text)
            self.assertTrue(check_page.is_selected())
            driver.execute_script("arguments[0].style.width = '338px'", results)
            toolbar = control(".vast-bulk-pool")
            self.assertLessEqual(toolbar.get_property("scrollWidth"), toolbar.get_property("clientWidth"))
            driver.execute_script("arguments[0].style.removeProperty('width')", results)
            control(submit).click()
            dialog = ".vast-worker-dialog[open]"
            close = control(dialog + " button")
            self.assertIn("2 of 3 offers added", control(dialog).text)
            self.assertIn("Price changed", control(dialog).text)
            tokens = dialog + " input[readonly]"
            self.assertEqual(
                [field.get_property("value") for field in driver.find_elements(By.CSS_SELECTOR, tokens)],
                ["token-1", "token-12"],
            )
            close.click()
            wait.until(lambda d: not d.find_elements(By.CSS_SELECTOR, ".vast-worker-dialog input[readonly]"))
            self.assertEqual(pool_names(), ["Training", "New pool"])
            self.assertTrue(control(check_one).is_selected())
            self.assertEqual(pool.get_property("value").strip(), "New pool")
            self.assertIn("1 selected", results.text)
            control(submit).click()
            self.assertEqual(control(tokens).get_property("value"), "token-11")
            control(dialog + " button").click()
            wait.until(lambda _: pool.get_property("value") == "")
            self.assertFalse(check_page.is_selected())
            self.assertFalse(check_page.get_property("indeterminate"))
            control(".vast-check input").click()
            pool.send_keys("Training", Keys.ENTER)
            self.assertIn("Existing GPU worker", control(dialog).text)
            self.assertFalse(driver.find_elements(By.CSS_SELECTOR, tokens))
            control(dialog + " button").click()
            self.assertEqual(
                driver.execute_script("return registrations"),
                [[i, "New pool", "manual"] for i in (1, 11, 12, 11)] + [[i, "Training", "manual"] for i in (11, 12)],
            )

        self.for_each_browser("vast_checked_offers", scenario)

    def test_offer_sort_filter_and_pagination(self):

        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#cloud")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 15)
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[data-provider-tab='vast']"))).click()
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[aria-controls='cloud-vast-offers']"))).click()
            driver.execute_script(
                """
                const original = window.fetch.bind(window);
                window.vastSearchCount = 0;
                window.fetch = async (url, options) => {
                    if (typeof url !== 'string' || !url.startsWith('/api/cloud/providers/vast/offers?')) {
                        return original(url, options);
                    }
                    window.vastSearchCount++;
                    const offers = Array.from({length: 12}, (_, index) => ({
                        id: index + 1, host_id: index + 100, machine_id: index + 120, gpu_name: 'RTX ' + (index + 1), num_gpus: 1, vram_mib: 24474,
                        usd_per_hour: 12 - index, duration_seconds: 86400,
                        geolocation: index % 2 ? 'Toronto, CA' : 'Oregon, US',
                        download_mbps: index === 11 ? null : (index + 1) * 100, upload_mbps: 800,
                        download_usd_per_tib: index === 11 ? null : 11 - index, upload_usd_per_tib: 0
                    }));
                    return Response.json({offers});
                };
                """
            )
            form = wait.until(EC.visibility_of_element_located((By.ID, "cloud-vast-offers-form")))
            Select(form.find_element(By.ID, "cloud-vast-vram")).select_by_value("24")
            driver.execute_script("arguments[0].requestSubmit()", form)
            results = wait.until(EC.visibility_of_element_located((By.CLASS_NAME, "vast-results")))

            def control(selector):
                element = results.find_element(By.CSS_SELECTOR, selector)
                driver.execute_script("arguments[0].scrollIntoView({block: 'center', behavior: 'instant'})", element)
                return element

            def gpu_names():
                return [cell.text for cell in results.find_elements(By.CSS_SELECTOR, "tr.vast-offer td.fw-semibold")]

            wait.until(lambda _d: len(gpu_names()) == 10)
            self.assertEqual(gpu_names()[0], "24GB RTX 12")
            control("nav button:last-child").click()
            self.assertEqual(gpu_names(), ["24GB RTX 2", "24GB RTX 1"])
            Select(control("[aria-label='Offers per page']")).select_by_value("5")
            self.assertIn("Showing 1–5 of 12 offers", results.text)
            speed = control("[aria-label='Sort by download speed']")
            speed.click()
            self.assertEqual(gpu_names()[0], "24GB RTX 1")
            speed.send_keys(Keys.ENTER)
            self.assertEqual(gpu_names()[0], "24GB RTX 11")
            self.assertEqual(speed.get_attribute("aria-pressed"), "true")
            control("nav button:last-child").click()
            country = Select(control("[aria-label='Filter by country']"))
            country.select_by_visible_text("Canada")
            self.assertIn("Showing 1–5 of 6 offers (filtered from 12)", results.text)
            search = control("input[type='search']")
            search.send_keys("rtX 1000")
            self.assertEqual(gpu_names(), ["24GB RTX 10"])
            offers = driver.find_element(By.ID, "cloud-vast-offers")
            self.assertEqual(offers.find_element(By.CSS_SELECTOR, ".vast-price strong").text, "$3.000/hr")
            search.send_keys(" oregon")
            wait.until(lambda _d: "No matching offers" in results.text)
            self.assertNotIn("Lowest estimate", offers.text)
            control("button.btn-link").click()
            self.assertEqual(search.get_property("value"), "")
            self.assertEqual(country.first_selected_option.text, "All countries")
            self.assertEqual(len(gpu_names()), 5)
            self.assertEqual(driver.execute_script("return window.vastSearchCount"), 1)
            self.assert_theme_styles(
                driver,
                results,
                {
                    "th[aria-sort]": {"color": "var(--indigo-300)"},
                    "tbody:nth-of-type(even)": {"backgroundColor": "var(--slate-800)"},
                },
            )

        self.for_each_browser("vast_offer_table", scenario)

    def test_country_exclusion_survives_reload_and_can_be_removed(self):
        def scenario(driver, _browser):
            wait = WebDriverWait(driver, 15)
            country = (By.ID, "vast-exclude-country")

            def open_hosts():
                driver.get(f"{self.base_url}/web/trainer#cloud")
                self.dismiss_onboarding(driver)
                wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[data-provider-tab='vast']"))).click()
                wait.until(EC.element_to_be_clickable((By.ID, "vast-tab-hosts"))).click()

            open_hosts()
            select = Select(wait.until(EC.element_to_be_clickable(country)))
            select.select_by_value("CN")
            button = driver.find_element(By.CSS_SELECTOR, "#cloud-vast-hosts button[type=submit]")
            driver.execute_script("arguments[0].scrollIntoView({block:'center'})", button)
            button.click()
            remove = (By.CSS_SELECTOR, "#cloud-vast-hosts button.vast-region")
            wait.until(EC.element_to_be_clickable(remove))
            driver.refresh()
            open_hosts()
            allow = wait.until(EC.element_to_be_clickable(remove))
            self.assertIn("🇨🇳", allow.text)
            self.assertFalse(driver.find_elements(By.CSS_SELECTOR, "#vast-exclude-country option[value=CN]"))
            driver.execute_script("arguments[0].scrollIntoView({block:'center'})", allow)
            allow.click()
            wait.until(EC.invisibility_of_element_located(remove))
            wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "#vast-exclude-country option[value=CN]")))

        self.for_each_browser("vast_country_exclusion", scenario)

    def test_instance_inventory_and_host_actions(self):
        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#cloud")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 15)

            def click(selector):
                wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector))).click()

            driver.execute_script(
                """
                const original = window.fetch.bind(window);
                let calls = 0;
                window.fetch = async (url, options) => {
                    if (url !== '/api/cloud/providers/vast/instances') return original(url, options);
                    return Response.json(++calls > 1 ? [] : [
                        {id:99,host_id:52,gpu_name:'H100',num_gpus:2,actual_status:'running',geolocation:'Oregon, US'},
                        {id:101,host_id:55,gpu_name:'L40S',num_gpus:1,cur_state:'stopped',cost:{current:0.0111,running:0.2778,storage:0.0111,state:'stopped'}}]);
                };
                """
            )
            click("[data-provider-tab='vast']")
            click("#vast-tab-offers")
            driver.find_element(By.ID, "vast-tab-offers").send_keys(Keys.ARROW_RIGHT)
            tab = driver.find_element(By.ID, "vast-tab-instances")
            wait.until(lambda d: d.switch_to.active_element == tab and tab.get_attribute("aria-selected") == "true")
            panel = (By.ID, "cloud-vast-instances")
            rows = (By.ID, "cloud-vast-instances")
            wait.until(EC.text_to_be_present_in_element(rows, "stopped"))
            self.assertIn("running", driver.find_element(*rows).text)
            self.assertIn("0.0111", driver.find_element(*rows).text)
            self.assertNotIn("0.2778", driver.find_element(*rows).text)
            click("#cloud-vast-instances details:last-of-type summary")
            self.assertIn("$0.2778/hr", driver.find_element(*rows).text)
            driver.find_element(By.CSS_SELECTOR, ".vast-rental summary").send_keys(Keys.ENTER)
            click(".vast-rental .btn-outline-secondary")
            host = wait.until(EC.visibility_of_element_located((By.ID, "pool-host")))
            self.assertEqual(host.get_property("value"), "52")
            click("[aria-label='Close worker pools']")
            click(".vast-rental .btn-outline-danger")
            selected = wait.until(EC.visibility_of_element_located((By.ID, "vast-ban-host")))
            self.assertIn("Instance #99", Select(selected).first_selected_option.text)
            self.assertIn("🇺🇸", driver.find_element(By.CLASS_NAME, "vast-region").text)
            self.assertFalse(driver.find_element(By.ID, "vast-ban-id").is_displayed())
            driver.find_element(By.ID, "vast-ban-note").send_keys("Connection failed", Keys.ENTER)
            wait.until(EC.text_to_be_present_in_element((By.ID, "cloud-vast-hosts"), "Connection failed"))
            click("#cloud-open-pools")
            click("#pool-history")
            click("#cloud-worker-pools > section .pool-inline-link")
            wait.until(EC.text_to_be_present_in_element(panel, "no instances"))
            click("[data-provider-tab='replicate']")
            wait.until(EC.invisibility_of_element_located(panel))

        self.for_each_browser("vast_instances", scenario)

    def test_webshart_disk_plan_in_marketplace(self):
        import webshart

        if not hasattr(webshart, "DiskInventory"):
            self.skipTest("Requires Webshart disk planning")
        self.seed_defaults(active_config="test-config", datasets_dir=self.config_dir)
        folder = self.config_dir / "test-config"
        (folder / "dataset.json").write_text(
            json.dumps(dict(format="parquet-image-capture", version=1, files_manifest="files.jsonl"))
        )
        (folder / "files.jsonl").write_text(json.dumps(dict(key="shard.parquet", num_rows=128, size_bytes=95000)))
        data = [
            dict(
                id="capture",
                type="webshart",
                source=str(folder),
                webshart=dict(format="parquet", manifest="dataset.json", shard_cache_gb=0),
            )
        ]
        path = folder / "multidatabackend.json"
        path.write_text(json.dumps(data))

        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#cloud")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 15)

            def click(selector):
                element = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))
                driver.execute_script("arguments[0].scrollIntoView({block:'center',behavior:'instant'})", element)
                element.click()

            click("[data-provider-tab='vast']")
            click("[aria-controls='cloud-vast-offers']")
            click("#vast-disk-estimator > summary")
            for key, value in (("model_gb", "20"), ("trainable_millions", "1")):
                wait.until(EC.element_to_be_clickable((By.ID, f"vast-{key}"))).send_keys(value)
            click("#vast-disk-estimator button[type=submit]")
            click("#vast-disk-estimator .webshart-disk-plan > summary")
            panel = driver.find_element(By.CSS_SELECTOR, "#vast-disk-estimator .webshart-disk-plan")
            self.assertIn("128 rows", panel.text)
            self.assertIn("Low disk", panel.text)
            self.assertIn("Complete index", panel.text)
            low, full = [json.loads(element.text) for element in panel.find_elements(By.TAG_NAME, "pre")]
            self.assertGreater(low["transform_cache_gb"], 0)
            self.assertTrue(full["materialize_index"])
            self.assertEqual(json.loads(path.read_text()), data)

        self.for_each_browser("test_webshart_disk_plan_in_marketplace", scenario)

    def test_host_pool_bans_and_storage_confirmation(self):
        path = self.config_dir / "test-config" / "config.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "--max_train_steps": 100}))

        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#cloud")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 15)
            driver.execute_script(
                """
                const original = window.fetch.bind(window);
                const root = '/api/cloud/providers/vast/';
                window.fetch = async (url, options = {}) => {
                    if (url === root + 'settings') {
                        const data = await (await original(url, options)).json();
                        return Response.json({...data, server_key:true, orchestrator_url:'https://example.test'});
                    }
                    if (url === root + 'test-access') return Response.json({success:true});
                    if (url === '/api/admin/workers/test/revision') {
                        return Response.json({connected: Boolean(window.vastConnected), status: 'idle'});
                    }
                    if (url === root + 'workers') {
                        const body = JSON.parse(options.body);
                        if (body.add_to_pool) {
                            const saved = await original(root + 'hosts/' + body.host_id + '/pool', {
                                method:'PUT', headers:options.headers, body:JSON.stringify({pool:body.add_to_pool})
                            });
                            if (!saved.ok) return saved;
                            return Response.json({worker_id:'test', token:'test-only', preferences:await saved.json()});
                        }
                        window.vastWorker = body;
                        return Response.json({worker_id:'test', instance_id:99, deployment:body.deployment});
                    }
                    if (typeof url === 'string' && url.startsWith(root + 'offers?')) {
                        window.offerFilters = Object.fromEntries(new URL(url, location.href).searchParams);
                        return Response.json({offers:[{id: 12, host_id: 31, machine_id: 123, storage_usd_per_gb_month: 0.12,
                            gpu_name:'RTX 4090', num_gpus:1, vram_mib:24474, geolocation:'Oregon, US', usd_per_hour:0.3,
                            duration_seconds:86400, download_mbps:3000, upload_mbps:1500}]});
                    }
                    return original(url, options);
                };
                """
            )

            def click(selector):
                element = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))
                driver.execute_script("arguments[0].scrollIntoView({block:'center',behavior:'instant'})", element)
                element.click()

            def check_dialog_theme(selector):
                dialog = driver.find_element(By.CSS_SELECTOR, selector + ":modal")
                palettes = driver.execute_script(
                    """
                    const dialog = arguments[0], initial = document.body.dataset.theme;
                    const sample = document.createElement('span');
                    sample.style.cssText = 'background:var(--modal-surface);border-color:var(--modal-border);color:var(--modal-backdrop)';
                    dialog.append(sample);
                    try {
                        return ['dark', 'light', 'tron'].map(theme => {
                            window.applyTheme(theme);
                            const actual = getComputedStyle(dialog), expected = getComputedStyle(sample);
                            return [theme,
                                [actual.backgroundColor, actual.borderTopColor, getComputedStyle(dialog, '::backdrop').backgroundColor],
                                [expected.backgroundColor, expected.borderTopColor, expected.color]];
                        });
                    } finally {
                        sample.remove();
                        window.applyTheme(initial);
                    }
                    """,
                    dialog,
                )
                for theme, actual, expected in palettes:
                    self.assertEqual(actual, expected, f"{selector} in the {theme} theme")

            click("[data-provider-tab='vast']")
            click(".cloud-action-bar [aria-controls='cloud-settings-panel']")
            drawer = (By.ID, "cloud-settings-panel")
            wait.until(EC.text_to_be_present_in_element(drawer, "Using server VAST_API_KEY"))
            click("#vast-test-access")
            wait.until(EC.text_to_be_present_in_element(drawer, "accepted the active API key"))
            click("[aria-label='Close configuration']")
            click("[aria-controls='cloud-vast-offers']")
            form = wait.until(EC.visibility_of_element_located((By.ID, "cloud-vast-offers-form")))
            driver.execute_script("arguments[0].requestSubmit()", form)
            click(".vast-offer button")
            pool = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".vast-offer-details input")))
            details = driver.find_element(By.CSS_SELECTOR, ".vast-selected .vast-detail-content")
            metrics = [el.rect for el in details.find_elements(By.CSS_SELECTOR, ".vast-costs > div")]
            self.assertEqual(len(metrics), 5)
            self.assertEqual(len({m["y"] for m in metrics}), 1)
            self.assertGreater(metrics[-1]["x"] - details.rect["x"], details.rect["width"] * 0.75)

            results = driver.find_element(By.CSS_SELECTOR, ".vast-results")
            driver.execute_script("arguments[0].style.width = '338px'", results)
            register = details.find_element(By.CSS_SELECTOR, ".btn-primary")
            ban = details.find_element(By.CSS_SELECTOR, ".btn-outline-danger")
            wait.until(lambda _driver: abs(register.rect["y"] - ban.rect["y"]) <= 2, "Host actions should share a row")
            self.assertGreater(pool.rect["y"], register.rect["y"])
            self.assertLessEqual(pool.rect["x"] + pool.rect["width"], results.rect["x"] + results.rect["width"])
            driver.execute_script("arguments[0].style.removeProperty('width')", results)

            pool.send_keys("fast", Keys.ENTER)
            wait.until(EC.visibility_of_element_located((By.ID, "vast-worker-token")))
            click(".vast-worker-dialog button")
            wait.until(EC.text_to_be_present_in_element((By.ID, "vast-host-pool"), "fast"))
            Select(driver.find_element(By.ID, "vast-host-pool")).select_by_visible_text("fast")
            estimator = driver.find_element(By.ID, "vast-disk-estimator")
            summary = estimator.find_element(By.CSS_SELECTOR, ":scope > summary")
            self.assertIn("Disk space estimator", summary.text)
            environment = summary.find_element(By.CLASS_NAME, "vast-disk-environment")
            self.assertEqual(environment.text, "test-config")
            summary.send_keys(Keys.ENTER)
            self.assert_theme_styles(
                driver,
                estimator,
                {
                    ":scope > summary": {"color": "var(--text-primary)"},
                    ":scope > p": {"color": "var(--text-secondary)"},
                },
            )
            for width, rows in ((1000, 1), (680, 2), (335, 4)):
                positions = driver.execute_script(
                    """
                    const [panel, width] = arguments;
                    panel.style.width = width + 'px';
                    return Array.from(panel.querySelector('form').querySelectorAll('input, button'),
                                      el => Math.round(el.getBoundingClientRect().bottom));
                    """,
                    estimator,
                    width,
                )
                self.assertEqual(len(set(positions)), rows, positions)
                self.assertLessEqual(estimator.get_property("scrollWidth"), estimator.get_property("clientWidth"))
            driver.execute_script("arguments[0].style.removeProperty('width')", estimator)
            for key, value in (("model_gb", "20"), ("trainable_millions", "1"), ("extra_gb", "188")):
                wait.until(EC.element_to_be_clickable((By.ID, f"vast-{key}"))).send_keys(value)
            # Another tab activates a different environment while this one still shows test-config.
            requests.post(f"{self.base_url}/api/configs/default/activate", timeout=5).raise_for_status()
            click("#vast-disk-estimator button[type=submit]")
            wait.until(EC.text_to_be_present_in_element((By.ID, "vast-disk-estimator"), "Use 258 GB"))
            self.assertEqual(requests.get(f"{self.base_url}/api/configs/active", timeout=5).json()["name"], "default")
            requests.post(f"{self.base_url}/api/configs/test-config/activate", timeout=5).raise_for_status()
            preview = driver.find_element(By.ID, "vast-disk-estimator").text
            self.assertIn("Final export", preview)
            self.assertIn("Container image", preview)
            self.assertIn("16 GB", preview)
            self.assertNotIn("before the first regular checkpoint", preview)
            panel = driver.find_element(By.CSS_SELECTOR, "#vast-disk-estimator .disk-preview")
            self.assertIn("test-config", panel.text)
            ring = panel.find_element(By.CSS_SELECTOR, ".disk-preview__ring")
            self.assertIn("conic-gradient", ring.value_of_css_property("background-image"))
            self.assert_theme_styles(
                driver,
                panel,
                {
                    ".disk-preview__item dd": {"color": "var(--text-primary)"},
                    ".disk-preview__ring span": {"color": "var(--text-secondary)"},
                    ".disk-preview__details summary": {"color": "var(--text-primary)"},
                },
            )
            driver.execute_script("arguments[0].style.width='335px'", panel)
            self.assertLessEqual(panel.get_property("scrollWidth"), panel.get_property("clientWidth"))
            legend = panel.find_element(By.CSS_SELECTOR, ".disk-preview__legend")
            self.assertGreaterEqual(legend.rect["y"], ring.rect["y"] + ring.rect["height"])
            driver.execute_script("arguments[0].style.removeProperty('width')", panel)
            click("#vast-disk-estimator .disk-preview__details summary")
            self.assertIn("before the first regular checkpoint at step 500", panel.text)
            click("#vast-disk-estimator .disk-preview__details summary")
            disk = driver.find_element(By.ID, "cloud-vast-disk")
            self.assertNotEqual(disk.get_property("value"), "258")
            click("#vast-disk-estimator button[type=button]")
            wait.until(lambda _driver: disk.get_property("value") == "258")
            click("#vast-disk-estimator > summary")
            click("#vast-network-options > summary")
            driver.find_element(By.ID, "cloud-vast-min-download").send_keys("1250.5")
            driver.find_element(By.ID, "cloud-vast-min-upload").send_keys("600")
            driver.execute_script("arguments[0].requestSubmit()", form)
            wait.until(lambda d: d.execute_script("return window.offerFilters.pool === 'fast'"))
            filters = driver.execute_script("return window.offerFilters")
            self.assertEqual(filters["disk_gb"], "258")
            self.assertEqual((filters["min_download_mbps"], filters["min_upload_mbps"]), ("1250.5", "600"))
            driver.execute_script("Alpine.store('trainer').activeEnvironment = 'other-config'")
            wait.until(EC.staleness_of(panel))
            self.assertEqual(environment.text, "other-config")
            driver.execute_script("Alpine.store('trainer').activeEnvironment = 'test-config'")
            click("#vast-deploy-pool")
            pool_disk = wait.until(EC.element_to_be_clickable((By.ID, "pool-disk_gb")))
            self.assertEqual(pool_disk.get_property("value"), "258")
            for name, speed in (("download", "1250.5"), ("upload", "600")):
                field = wait.until(EC.element_to_be_clickable((By.ID, f"pool-min_{name}_mbps")))
                wait.until(lambda _driver: field.get_property("value") == speed)
            check_dialog_theme("#cloud-worker-pools")
            click("[aria-label='Close worker pools']")
            click(".vast-offer button")
            click(".vast-offer-details .btn-primary")
            check_dialog_theme(".vast-worker-dialog")
            select = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".vast-worker-dialog .worker-storage")))
            Select(select).select_by_value("@return")
            self.assertIsNone(driver.execute_script("return window.vastWorker"))
            cleanup = '.vast-worker-dialog [aria-describedby="vast-delete-help"]'
            self.assertTrue(driver.find_element(By.CSS_SELECTOR, cleanup).is_selected())
            self.assertIn("15 minutes", driver.find_element(By.ID, "vast-delete-help").text)
            click(cleanup)
            self.assertFalse(driver.find_element(By.ID, "vast-volume-data").is_displayed())
            click("#vast-storage-only")
            click(".vast-worker-dialog fieldset button")
            wait.until(EC.text_to_be_present_in_element((By.CLASS_NAME, "vast-worker-dialog"), "Vast instance #99"))
            body = driver.execute_script("return window.vastWorker")
            self.assertEqual(body["disk_gb"], 258)
            self.assertFalse(body["delete_stopped"])
            self.assertEqual(body["output_destination"], "@return")
            self.assertEqual((body["deployment"], body["pool"], body["host_id"]), ("stopped", "fast", 31))
            self.assertEqual((body["min_download_mbps"], body["min_upload_mbps"]), (1250.5, 600))
            connection = (By.CSS_SELECTOR, ".vast-worker-dialog [role=status]")
            wait.until(EC.text_to_be_present_in_element(connection, "Worker offline"))
            click(".vast-worker-dialog button")
            click(".vast-offer-details .btn-primary")
            click(".vast-worker-dialog fieldset button")
            wait.until(EC.text_to_be_present_in_element(connection, "Waiting for the worker"))
            self.assertEqual(driver.execute_script("return window.vastWorker.deployment"), "running")
            self.assertTrue(driver.execute_script("return window.vastWorker.delete_stopped"))
            driver.execute_script("window.vastConnected = true")
            wait.until(EC.text_to_be_present_in_element(connection, "ready for jobs"))
            click(".vast-worker-dialog button")
            click(".vast-offer-details .btn-outline-danger")
            driver.find_element(By.ID, "vast-ban-note").send_keys("Unreliable network", Keys.ENTER)
            hosts = (By.ID, "cloud-vast-hosts")
            wait.until(EC.text_to_be_present_in_element(hosts, "Unreliable network"))
            self.assertNotIn("fast", driver.find_element(*hosts).text)
            click("#cloud-vast-hosts .btn-outline-secondary")
            wait.until_not(EC.text_to_be_present_in_element(hosts, "Unreliable network"))

        self.for_each_browser("vast_hosts", scenario)

    def test_submitted_gpu_search_is_restored_after_reload(self):
        def scenario(driver, _browser):
            wait = WebDriverWait(driver, 10)
            form = (By.ID, "cloud-vast-offers-form")
            pool = (By.ID, "vast-host-pool")

            def open_form(pools):
                self.dismiss_onboarding(driver)
                driver.execute_script(
                    """
                    const pools = arguments[0];
                    const original = window.fetch.bind(window);
                    window.offerRequests = [];
                    window.fetch = (url, options) => {
                        if (url === '/api/cloud/providers/vast/settings') {
                            return Promise.resolve(Response.json({preferences: {pool_names: Object.keys(pools), pools, bans: {}, hero_dismissed: true}}));
                        }
                        if (typeof url === 'string' && url.startsWith('/api/cloud/providers/vast/offers?')) {
                            window.offerRequests.push(url);
                            return Promise.resolve(Response.json({offers: []}));
                        }
                        return original(url, options);
                    };
                    """,
                    pools,
                )
                wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[data-provider-tab='vast']"))).click()
                wait.until(EC.visibility_of_element_located(form))
                self.assertEqual(driver.execute_script("return window.offerRequests.length"), 0)
                summary = driver.find_element(By.CSS_SELECTOR, "#vast-network-options > summary")
                driver.execute_script("arguments[0].scrollIntoView({block:'center',behavior:'instant'})", summary)
                return summary

            def field(suffix):
                return driver.find_element(By.ID, "cloud-vast-" + suffix)

            def reload_from_replicate():
                tab = driver.find_element(By.CSS_SELECTOR, "[data-provider-tab='replicate']")
                driver.execute_script("arguments[0].scrollIntoView({block:'center',behavior:'instant'})", tab)
                tab.click()
                driver.refresh()

            driver.get(f"{self.base_url}/web/trainer#cloud")
            pools = {"render": [42]}
            summary = open_form(pools)
            self.assertFalse(field("min-download").is_displayed())
            summary.click()
            Select(field("gpus")).select_by_value("8")
            Select(field("vram")).select_by_value("80")
            Select(driver.find_element(*pool)).select_by_value("render")
            values = {"hours": "36", "min-download": "1250.5", "min-upload": "0", "download": "0.25", "upload": "1"}
            for name, value in values.items():
                field(name).clear()
                field(name).send_keys(value)
            driver.execute_script("arguments[0].requestSubmit()", driver.find_element(*form))
            wait.until(lambda d: d.execute_script("return window.offerRequests.length === 1"))
            field("hours").clear()
            field("hours").send_keys("72")

            reload_from_replicate()
            summary = open_form(pools)
            self.assertIn("1250.5 ↓ / 0 ↑ Mbps", summary.text)
            self.assertIn("0.25 ↓ / 1 ↑ TiB/h", summary.text)
            summary.click()
            for name, value in {"gpus": "8", "vram": "80", **values}.items():
                self.assertEqual(field(name).get_property("value"), value, name)
            self.assertEqual(Select(driver.find_element(*pool)).first_selected_option.get_attribute("value"), "render")

            download = field("min-download")
            select_all = Keys.COMMAND if driver.capabilities["platformName"] == "mac" else Keys.CONTROL
            download.send_keys(select_all, "a")
            download.send_keys(Keys.BACKSPACE)
            download.send_keys("-1")
            self.assertEqual(download.get_property("value"), "-1")
            summary.click()
            driver.find_element(By.CSS_SELECTOR, "#cloud-vast-offers-form button[type=submit]").click()
            wait.until(EC.visibility_of(download))
            self.assertEqual(driver.switch_to.active_element, download)
            self.assertEqual(driver.execute_script("return window.offerRequests.length"), 0)
            download.send_keys(select_all, "a")
            download.send_keys(Keys.BACKSPACE)
            self.assertEqual(download.get_property("value"), "")
            driver.execute_script("arguments[0].requestSubmit()", driver.find_element(*form))
            wait.until(lambda d: d.execute_script("return window.offerRequests.length === 1"))
            reload_from_replicate()
            open_form({})
            self.assertEqual(field("min-download").get_property("value"), "")
            self.assertEqual(driver.find_element(*pool).get_property("value"), "")

        self.for_each_browser("vast_saved_search", scenario)

    def test_vast_hero_dismissal_survives_reload(self):
        def scenario(driver, _browser):
            wait = WebDriverWait(driver, 15)

            def open_vast():
                driver.get(f"{self.base_url}/web/trainer#cloud")
                self.dismiss_onboarding(driver)
                wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[data-provider-tab='vast']"))).click()

            open_vast()
            dismiss = (By.CSS_SELECTOR, "#cloud-vast-marketplace .hero-dismiss-btn")
            wait.until(EC.element_to_be_clickable(dismiss)).click()
            wait.until(EC.visibility_of_element_located((By.ID, "cloud-vast-offers")))
            driver.get("about:blank")
            open_vast()
            wait.until(EC.visibility_of_element_located((By.ID, "cloud-vast-offers")))
            self.assertFalse(driver.find_element(*dismiss).is_displayed())

        self.for_each_browser("vast_hero", scenario)

    def test_vast_capacity_retry_and_host_selection(self):
        from simpletuner.simpletuner_sdk.server.routes.training import _vast_launch_failure, _vast_launch_notice

        def scenario(driver, browser):
            driver.get(f"{self.base_url}/web/trainer#cloud")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 15)

            def click(selector):
                wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector))).click()

            click("[data-provider-tab='vast']")
            status = (By.ID, "training-status")
            worker = "Vast #221174 · RTX 3090"
            failure = _vast_launch_failure(
                "old",
                worker,
                "The old rental was deleted. Machine #51355 has no matching offer right now.",
                False,
                "wjob-retry",
                retryable=True,
            )
            driver.execute_script(
                """
                const [failure, queued] = arguments;
                const original = ApiClient.fetch.bind(ApiClient);
                window.launchRequests = [];
                window.schedules = [];
                window.retryJob = {status: 'pending', metadata: {vast_retry: {
                    attempts: 0, max_attempts: 4, next_at: Date.now() / 1000 + 120
                }}};
                ApiClient.fetch = async (url, options, routing) => {
                    if (url.startsWith('/api/training/launch-workers?')) {
                        return Response.json({default_worker_ids:['old'], workers: window.noWorkers ? [] : [
                            {id:'old', name:'Unavailable host', status:'on_demand'},
                            {id:'new', name:'Another GPU', status:'on_demand'}
                        ]});
                    }
                    if (url === '/api/training/vast-retry/wjob-retry') {
                        window.schedules.push(JSON.parse(options.body));
                        return new Response(queued, {headers: {'Content-Type':'text/html'}});
                    }
                    if (url === '/api/cloud/jobs/wjob-retry') return Response.json({job:window.retryJob});
                    return original(url, options, routing);
                };
                document.body.addEventListener('htmx:beforeRequest', event => {
                    if (event.detail.requestConfig.path === '/api/training/start') {
                        event.preventDefault();
                        window.launchRequests.push(event.detail.requestConfig.headers['X-Training-Destination']);
                    }
                });
                document.getElementById('training-status').innerHTML = failure;
                """,
                failure,
                _vast_launch_notice("wjob-retry", worker, "old", waiting=True),
            )
            actions = "#training-status [data-vast-capacity] "
            picker = "#training-launch-picker-header "
            click(actions + "[data-worker-id]")
            wait.until(EC.text_to_be_present_in_element((By.ID, "training-launch-picker-header"), "Another GPU"))
            self.assertFalse(driver.find_elements(By.CSS_SELECTOR, picker + "input[value=old]"))
            click(picker + "input[value=new]")
            click(picker + ".btn-outline-secondary")
            self.assertEqual(driver.execute_script("return window.launchRequests"), [])
            self.assertNotIn("Manage Vast instances", driver.find_element(*status).text)
            size = driver.get_window_size()
            self.addCleanup(driver.set_window_size, size["width"], size["height"])
            dialog = "#vast-retry-dialog "
            if browser == "chrome":
                self.addCleanup(driver.execute_cdp_cmd, "Emulation.clearDeviceMetricsOverride", {})
            for width in (390, 1280):
                if browser == "chrome":
                    driver.execute_cdp_cmd(
                        "Emulation.setDeviceMetricsOverride",
                        {"width": width, "height": 950, "deviceScaleFactor": 1, "mobile": False},
                    )
                else:
                    driver.set_window_size(width, 950)
                click(actions + "[data-job]")
                wait.until(EC.visibility_of_element_located((By.ID, "vast-retry-dialog")))
                for selector in (dialog, "#training-status .alert"):
                    element = driver.find_element(By.CSS_SELECTOR, selector.strip())
                    self.assertTrue(
                        driver.execute_script("return arguments[0].scrollWidth <= arguments[0].clientWidth", element)
                    )
                for radio in driver.find_elements(By.CSS_SELECTOR, dialog + "input[type=radio]"):
                    self.assertLessEqual(radio.size["width"], 24)
                click(dialog + ".btn-outline-secondary")
            self.assertEqual(driver.execute_script("return window.schedules"), [])
            click(actions + "[data-job]")
            interval = driver.find_element(By.CSS_SELECTOR, dialog + "input[autofocus]")
            interval.clear()
            interval.send_keys("61")
            click(dialog + "button[type=submit]")
            self.assertEqual(driver.execute_script("return window.schedules"), [])
            interval.clear()
            interval.send_keys("2")
            click(dialog + "input[value=attempts]")
            count = driver.find_element(By.CSS_SELECTOR, dialog + "input[type=number]:enabled:not([autofocus])")
            count.clear()
            count.send_keys("4")
            click(dialog + "button[type=submit]")
            wait.until(EC.text_to_be_present_in_element(status, "Retry 1 of 4"))
            self.assertEqual(
                driver.execute_script("return window.schedules"), [{"interval_minutes": 2, "limit": "attempts", "value": 4}]
            )
            driver.execute_script(
                """
                window.retryJob = {status:'failed', error_message:'Retry limit reached.', metadata:{vast_retryable:true}};
                Alpine.store('trainer').refreshManualTargets();
            """
            )
            wait.until(EC.text_to_be_present_in_element(status, "Retry limit reached"))
            click(actions + "[data-worker-id]")
            click(picker + "input[value=new]")
            click(picker + ".btn-primary")
            wait.until(lambda d: d.execute_script("return window.launchRequests.length"))
            self.assertEqual(driver.execute_script("return window.launchRequests"), ["new"])
            driver.execute_script(
                """
                document.getElementById('training-status').innerHTML = arguments[0];
                window.noWorkers = true;
            """,
                failure,
            )
            click("#training-status [data-vast-capacity] [data-worker-id]")
            click("#training-launch-picker-header .btn-outline-secondary")
            self.assertEqual(driver.execute_script("return window.launchRequests"), ["new"])

        self.for_each_browser("vast_retry", scenario)

    def test_deleted_vast_worker_can_be_recreated_from_launch_alert(self):
        from simpletuner.simpletuner_sdk.server.routes.training import _vast_launch_failure, _vast_launch_notice

        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#cloud")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 15)
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[data-provider-tab='vast']"))).click()
            status = (By.ID, "training-status")
            driver.execute_script(
                """
                const [quote, started] = arguments;
                const original = window.fetch.bind(window);
                window.approvals = [];
                window.fetch = async (url, options) => {
                    if (url === '/api/training/vast-replacement/wjob-replace/quote1') {
                        window.approvals.push(options.method);
                        return new Response(started, {headers:{'Content-Type':'text/html'}});
                    }
                    if (String(url).endsWith('/api/cloud/jobs/wjob-replace')) return Response.json({job:{status:'pending'}});
                    return original(url, options);
                };
                document.getElementById('training-status').innerHTML = quote;
                """,
                _vast_launch_failure(
                    "vast-7-test",
                    "Vast #31",
                    "Plain text for the job queue",
                    False,
                    "wjob-replace",
                    "quote1",
                    {
                        "GPU": "1 × RTX 3090",
                        "Running rate": "$0.243333/hr plus transfers",
                        "New disk": "60 GB at $0.20/GB/month",
                        "Hardware IDs": "Host #221174 · Machine #51355",
                        "Volume": "No attached volume",
                        "Docker image": "ghcr.io/bghira/simpletuner:5.1.0-cu132-vast.1",
                    },
                ),
                _vast_launch_notice("wjob-replace", "Vast #31", "vast-7-test"),
            )
            wait.until(EC.text_to_be_present_in_element(status, "$0.243333/hr"))
            review = driver.find_element(By.CSS_SELECTOR, "#training-status [data-vast-replacement]")
            self.assertNotIn("Plain text", review.text)
            self.assertIn("cannot be recovered", review.text)
            self.assertIn("future replacements", review.text)
            size = driver.get_window_size()
            self.addCleanup(driver.set_window_size, size["width"], size["height"])
            for width, columns in ((390, 1), (1040, 2), (1440, 3)):
                driver.set_window_size(width, 1100)
                wait.until(
                    lambda _: driver.execute_script(
                        "return new Set(Array.from(arguments[0].querySelectorAll('dd'), el => el.offsetLeft)).size",
                        review,
                    )
                    == columns
                )
                self.assertTrue(driver.execute_script("return arguments[0].scrollWidth <= arguments[0].clientWidth", review))
            self.assertEqual(driver.execute_script("return window.approvals"), [])
            button = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "#training-status [data-quote]")))
            self.assertEqual(button.text, "Recreate and run")
            button.click()
            wait.until(EC.text_to_be_present_in_element(status, "is starting on Vast.ai"))
            self.assertEqual(driver.execute_script("return window.approvals"), ["POST"])
            self.assertEqual(driver.execute_script("return location.hash"), "#cloud")

        self.for_each_browser("vast_replacement", scenario)

    def test_stopped_vast_worker_is_an_explicit_paid_launch(self):
        from simpletuner.simpletuner_sdk.server.routes.training import _vast_launch_failure

        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#cloud")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 15)
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[data-provider-tab='vast']"))).click()
            driver.execute_script(
                """
                const original = ApiClient.fetch.bind(ApiClient);
                ApiClient.fetch = async (url, options) => {
                    if (url.startsWith('/api/training/launch-workers?')) {
                        return Response.json({default_worker_ids: [], workers: [
                            {id:'vast-7-test', name:'Vast #31', status:'on_demand', multinode_gpus:0},
                            {id:'vast-7-starting', name:'Vast #32', status:'starting', multinode_gpus:0},
                            {id:'offline', name:'Offline host', status:'offline'},
                            {id:'busy', name:'Connected host', status:'busy', multinode_gpus:1}
                        ]});
                    }
                    return original(url, options);
                };
                const alertHtml = arguments[0];
                window.repairs = [];
                window.launchCount = 0;
                const originalFetch = window.fetch.bind(window);
                window.fetch = async (url, options) => {
                    if (url !== '/api/cloud/providers/vast/workers/vast-7-test/image') return originalFetch(url, options);
                    if (options.method !== 'PUT') {
                        return Response.json({instance_id: 42, current: 'stable', tags: ['newer', 'stable'], connection_error:'Missing settings'});
                    }
                    window.repairs.push(JSON.parse(options.body));
                    if (window.repairs.length === 1) return Response.json({detail:'Instance is busy'}, {status:409});
                    return Response.json({success:true});
                };
                document.body.addEventListener('htmx:beforeRequest', event => {
                    if (event.detail.requestConfig.path === '/api/training/start') {
                        event.preventDefault();
                        window.launchCount++;
                        window.launchHeaders = event.detail.requestConfig.headers;
                        event.detail.target.innerHTML = alertHtml;
                    }
                });
            """,
                _vast_launch_failure("vast-7-test", 'Vast #31 "test"', "Missing settings", True),
            )
            wait.until(EC.element_to_be_clickable((By.ID, "runBtn"))).click()
            picker = (By.ID, "training-launch-picker-header")
            dialog = wait.until(EC.visibility_of_element_located(picker))
            wait.until(EC.text_to_be_present_in_element(picker, "On demand"))
            self.assertNotIn("Offline host", dialog.text)
            self.assertNotIn("Disk storage stays billable", dialog.text)
            self.assertIn("Starting · queue here", dialog.text)
            starting = dialog.find_element(By.CSS_SELECTOR, "input[value='vast-7-starting']")
            reason = "Groups require connected CUDA workers with a distributed address."
            busy = dialog.find_element(By.CSS_SELECTOR, "input[value='busy']")
            busy_row = busy.find_element(By.XPATH, "..")
            height = busy_row.size["height"]
            starting.click()
            wait.until(EC.text_to_be_present_in_element(picker, "Review queued GPU launch"))
            self.assertEqual(dialog.text.count(reason), 1)
            self.assertEqual(busy_row.size["height"], height)
            self.assertEqual(busy_row.get_attribute("title"), reason)
            starting.click()
            self.assertNotIn(reason, dialog.text)
            dialog.find_element(By.CSS_SELECTOR, "input[value='vast-7-test']").click()
            wait.until(EC.text_to_be_present_in_element(picker, "Disk storage stays billable"))
            self.assertEqual(starting.get_attribute("aria-description"), reason)
            self.assertFalse(busy.is_enabled())
            dialog.find_element(By.XPATH, ".//button[normalize-space()='Review worker launch']").click()
            headers = wait.until(lambda d: d.execute_script("return window.launchHeaders"))
            self.assertEqual(headers["X-Training-Destination"], "vast-7-test")
            self.assertEqual(headers["X-On-Demand-Worker"], "vast-7-test")
            status = (By.ID, "training-status")
            repair = (By.CSS_SELECTOR, "#training-status .alert-danger [data-vast-repair] button")
            wait.until(EC.element_to_be_clickable(repair)).click()
            confirmation = wait.until(EC.alert_is_present())
            self.assertIn('Vast #31 "test"', confirmation.text)
            self.assertIn("replace its worker token", confirmation.text)
            confirmation.dismiss()
            self.assertEqual(driver.execute_script("return window.repairs"), [])
            wait.until(EC.element_to_be_clickable(repair)).click()
            wait.until(EC.alert_is_present()).accept()
            wait.until(EC.text_to_be_present_in_element(status, "Instance is busy"))
            wait.until(EC.element_to_be_clickable(repair)).click()
            wait.until(EC.alert_is_present()).accept()
            wait.until(EC.text_to_be_present_in_element(status, "Submit the job again"))
            self.assertEqual(driver.execute_script("return window.launchCount"), 1)
            self.assertEqual(
                driver.execute_script("return window.repairs"),
                [{"current": "stable", "tag": "stable", "repair": True, "recycle_instance_id": 42}] * 2,
            )
            self.assertEqual(driver.execute_script("return location.hash"), "#cloud")
            self.assertNotIn("Repair worker", driver.find_element(*status).text)

        self.for_each_browser("vast_on_demand", scenario)

    def test_run_submits_to_the_selected_worker_and_opens_the_queue(self):

        import asyncio
        from unittest.mock import patch

        from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository
        from simpletuner.simpletuner_sdk.server.services.worker_repository import WorkerRepository
        from simpletuner.worker_agent import WorkerConfig
        from simpletuner.worker_dataset_copy import DatasetCopy
        from tests.test_checkpoint_storage import save

        self.seed_defaults(active_config="test-config", datasets_dir=self.home_path)
        images = self.home_path / "launch-images"
        images.mkdir(exist_ok=True)
        (images / "training.jpg").write_bytes(b"photo")
        (images / "training.txt").write_bytes(b"caption")
        (self.config_dir / "test-config" / "multidatabackend.json").write_text(
            json.dumps(
                [
                    {
                        "id": "photos",
                        "type": "local",
                        "instance_data_dir": str(images),
                        "resolution": 512,
                        "resolution_type": "pixel",
                    }
                ]
            )
        )
        owner = requests.get(f"{self.base_url}/api/auth/me", timeout=5).json()["id"]
        with patch.dict(JobRepository._instances, clear=True):
            jobs = JobRepository(self.home_path / ".simpletuner" / "cloud" / "jobs.db")
        for day, run in enumerate(("first", "second", "cancelled"), 1):
            root = (self.home_path / run).resolve()
            output = root / run
            metadata = {"output_destination": {"kind": "return", "return_root": str(root), "name": run}}
            if run != "cancelled":
                save(output, 100)
                metadata.update(output_directory=str(output), worker_output_archive={"size": 20})
            when = f"2026-01-0{day}T00:00:00+00:00"
            asyncio.run(
                jobs.add(
                    UnifiedJob(
                        job_id=run,
                        job_type=JobType.LOCAL,
                        provider="worker",
                        status="cancelled" if run == "cancelled" else "completed",
                        config_name="test-config",
                        started_at=when,
                        created_at=when,
                        user_id=owner,
                        metadata=metadata,
                    )
                )
            )
            self.addCleanup(lambda job=run: asyncio.run(jobs.delete(job)))

        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#cloud")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 15)
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[data-provider-tab='vast']"))).click()
            submit = (By.ID, "runBtn")
            picker = (By.ID, "training-launch-picker-header")
            wait.until(EC.element_to_be_clickable(submit)).click()
            dialog = wait.until(EC.visibility_of_element_located(picker))
            self.assertIn("No GPU workers are available", dialog.text)
            self.assertNotIn("Review worker launch", dialog.text)
            self.assertNotIn("Replicate", dialog.text)
            dialog.find_element(By.XPATH, ".//button[normalize-space()='Cancel']").click()

            name = "Vast test worker"
            response = requests.post(f"{self.base_url}/api/admin/workers", json={"name": name}, timeout=5)
            response.raise_for_status()
            worker = response.json()
            self.addCleanup(
                requests.delete, f"{self.base_url}/api/admin/workers/{worker['worker_id']}?force=true", timeout=5
            )
            with patch.dict(WorkerRepository._instances, clear=True):
                workers = WorkerRepository(self.home_path / ".simpletuner" / "cloud" / "workers.db")
                asyncio.run(
                    workers.update_worker(
                        worker["worker_id"],
                        {
                            "provider": "vast",
                            "labels": {"vast_disk_gb": "1"},
                            "vast_rental": {"volume_id": 12, "volume_data": True},
                        },
                    )
                )
            auth = {"X-Worker-Token": worker["token"]}
            requests.post(
                f"{self.base_url}/api/workers/register",
                headers=auth,
                json={
                    "name": name,
                    "persistent": True,
                    "gpu_info": {
                        "name": "RTX 3090",
                        "accelerator": "cuda",
                        "count": 1,
                        "checkpoint_storage": True,
                        "dataset_copy": True,
                    },
                },
                timeout=5,
            ).raise_for_status()

            with requests.get(
                f"{self.base_url}/api/workers/stream",
                params={"worker_id": worker["worker_id"]},
                headers=auth,
                stream=True,
                timeout=15,
            ) as connection:
                connection.raise_for_status()
                wait.until(EC.element_to_be_clickable(submit)).click()
                dialog = wait.until(EC.visibility_of_element_located(picker))
                wait.until(EC.text_to_be_present_in_element(picker, name))
                self.assertIn("This machine", dialog.text)
                dialog.find_element(By.CSS_SELECTOR, ".worker-group-list input[type='checkbox']").click()
                run = (
                    By.XPATH,
                    "//*[@id='training-launch-picker-header']//button[normalize-space()='Review worker launch']",
                )
                wait.until(EC.element_to_be_clickable(run)).click()
                output = wait.until(EC.visibility_of_element_located((By.ID, "worker-output-dialog")))
                copy = Select(
                    wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "#worker-output-dialog .dataset-copy-mode")))
                )
                self.assertEqual(copy.first_selected_option.text, "Use existing worker paths")
                self.assertIn("Dataset transfer · 0 B", output.text)
                self.assertIn("Vast volume #12", output.text)
                self.assertIn("12 B per worker", output.text)
                warning = output.find_element(By.CSS_SELECTOR, ".alert-warning[role=alert]")
                self.assertIn(f"{name} has 1 GB requested", warning.text)
                self.assertIn("Estimated disk use", warning.text)
                self.assertIn("Training may run out of disk space", warning.text)
                summary = output.find_element(By.CSS_SELECTOR, "details summary")
                summary.click()
                self.assertIn("VAE latent cache", output.text)
                self.assertIn("Text embedding cache", output.text)
                self.assertIn("Container image", output.text)
                details = output.find_element(By.CSS_SELECTOR, ".disk-preview__details summary")
                details.click()
                self.assertIn("1 cached sample", output.text)
                details.click()

                def disk_items():
                    return {
                        row.find_element(By.TAG_NAME, "dt").text: row.find_element(By.TAG_NAME, "dd").text
                        for row in output.find_elements(By.CSS_SELECTOR, ".disk-preview__item")
                    }

                self.assertNotIn("Dataset copy", disk_items())
                summary.click()
                copy.select_by_value("true")
                retention = wait.until(EC.element_to_be_clickable((By.ID, "dataset-copy-retention")))
                unit = Select(output.find_element(By.CSS_SELECTOR, "[aria-label='Retention unit']"))
                unit.select_by_visible_text("Hours")
                retention.clear()
                retention.send_keys("0")
                self.assertFalse(output.find_element(By.CSS_SELECTOR, "button[type=submit]").is_enabled())
                retention.clear()
                retention.send_keys("2")
                unit.select_by_visible_text("Days")
                self.assertNotIn("Dataset transfer · 0 B", output.text)
                summary.click()
                self.assertEqual(disk_items()["Dataset copy"], "12 B")
                summary.click()
                choice = Select(wait.until(EC.element_to_be_clickable((By.ID, "worker-output-choice"))))
                self.assertEqual(choice.first_selected_option.get_attribute("value"), "@return")
                source = Select(output.find_element(By.ID, "worker-resume-source"))
                source.select_by_value("")
                summary.click()
                self.assertNotIn("Staged checkpoint", output.text)
                self.assertEqual(disk_items()["Dataset copy"], "12 B")
                summary.click()
                source.select_by_value("cancelled")
                wait.until(EC.text_to_be_present_in_element((By.ID, "worker-output-dialog"), "did not return"))
                self.assertFalse(output.find_element(By.CSS_SELECTOR, "button[type=submit]").is_enabled())
                for run in ("second", "first"):
                    source.select_by_value(run)
                    wait.until(
                        lambda _: Select(
                            output.find_element(By.ID, "worker-resume-step")
                        ).first_selected_option.get_attribute("value")
                        == "checkpoint-100"
                    )
                summary.click()
                self.assertIn("Staged checkpoint", output.text)
                self.assertEqual(disk_items()["Dataset copy"], "12 B")
                summary.click()
                choice.select_by_value("@s3")
                self.assertEqual(source.first_selected_option.get_attribute("value"), "first")
                wait.until(EC.element_to_be_clickable((By.ID, "launch-output-name"))).send_keys("Launch R2")
                for label, value in [
                    ("Bucket", "my-models"),
                    ("HTTPS endpoint", "https://account.r2.cloudflarestorage.com"),
                    ("Access key ID", "test-key"),
                    ("Secret access key", "test-secret"),
                ]:
                    output.find_element(By.XPATH, f".//label[starts-with(normalize-space(.), '{label}')]/input").send_keys(
                        value
                    )
                output.find_element(By.CSS_SELECTOR, "button[type=submit]").click()
                wait.until(EC.invisibility_of_element(output))
                status = (By.ID, "training-status")
                wait.until(EC.text_to_be_present_in_element(status, f"submitted to {name}"))
                job_id = driver.find_element(*status).text.split("Job ID: ")[-1].strip()
                job = requests.get(f"{self.base_url}/api/cloud/jobs/{job_id}", timeout=5)
                job.raise_for_status()
                self.assertEqual(job.json()["job"]["metadata"]["worker_id"], worker["worker_id"])
                self.assertEqual(job.json()["job"]["metadata"]["dataset_copy"]["hours"], 48)
                self.assertEqual(job.json()["job"]["worker_providers"], ["vast"])
                metadata = job.json()["job"]["metadata"]
                with patch("simpletuner.worker_dataset_copy.cache_root", return_value=self.home_path / "worker-cache"):
                    worker_config = WorkerConfig(orchestrator_url=self.base_url, worker_token=worker["token"], name=name)
                    lease = DatasetCopy(self.base_url, worker["worker_id"], {**metadata["dataset_copy"], "owner": owner})
                    copied = lease.prepare(worker_config, job_id, metadata["dataloader"], lambda: False)
                    self.addCleanup(lease.release)
                    local = Path(copied[0]["instance_data_dir"])
                    self.assertNotEqual(local, images)
                    self.assertEqual((local / "training.jpg").read_bytes(), b"photo")
                    self.assertEqual((local / "training.txt").read_text(), "caption")

                storage = requests.get(f"{self.base_url}/api/storage", timeout=5)
                storage.raise_for_status()
                self.assertNotIn("test-secret", storage.text)
                self.assertNotIn(worker["worker_id"], storage.json()["settings"]["workers"])
                self.assertEqual(job.json()["job"]["metadata"]["output_destination"]["name"], "Launch R2")
                self.assertEqual(
                    job.json()["job"]["metadata"]["checkpoint_source"],
                    {"kind": "return", "name": "checkpoint-100", "job_id": "first"},
                )
                self.assertNotIn("test-secret", job.text)
                self._trainer_page(driver).click_element(By.CSS_SELECTOR, ".tab-btn[data-tab='job_queue']")
                queue_panel = (By.ID, "job-queue-tab-content")
                wait.until(EC.visibility_of_element_located(queue_panel))
                self.assertEqual(driver.execute_script("return location.hash"), "#job_queue")
                requests.post(
                    f"{self.base_url}/api/workers/job/{job_id}/status", headers=auth, json={"status": "completed"}, timeout=5
                ).raise_for_status()

            driver.get(f"{self.base_url}/web/trainer?test=launch#storage")
            self.dismiss_storage_intro(driver, wait)
            wait.until(EC.element_to_be_clickable((By.ID, "storage-tab-targets"))).click()
            wait.until(EC.text_to_be_present_in_element((By.ID, "storage-panel-targets"), "Launch R2"))

        self.for_each_browser("vast_cloud_training_and_queue", scenario)

    def test_vast_volume_data_requires_an_explicit_choice_for_each_deployment(self):
        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#cloud")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 15)
            driver.execute_script(
                """
                const original = window.fetch.bind(window);
                const root = '/api/cloud/providers/vast/';
                window.fetch = async (url, options = {}) => {
                    if (url === root + 'settings') {
                        const data = await (await original(url, options)).json();
                        return Response.json({...data, server_key:true, orchestrator_url:'https://example.test'});
                    }
                    if (url === root + 'volumes') return Response.json({volumes:[
                        {id: 12, machine_id: 123, size_gb: 60, usd_per_hour: 0.01, attached: false}
                    ]});
                    if (url === root + 'workers') {
                        window.rental = JSON.parse(options.body);
                        return Response.json({worker_id:'test', instance_id:99, deployment:'running'});
                    }
                    if (typeof url === 'string' && url.startsWith(root + 'offers?')) {
                        return Response.json({offers:[{id: 12, host_id: 31, machine_id: 123, storage_usd_per_gb_month: 0.12,
                            gpu_name:'RTX 4090', num_gpus:1, vram_mib:24474, geolocation:'Oregon, US', usd_per_hour:0.3,
                            duration_seconds:86400, download_mbps:3000, upload_mbps:1500}]});
                    }
                    return original(url, options);
                };
                """
            )

            def click(selector):
                element = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))
                driver.execute_script("arguments[0].scrollIntoView({block:'center',behavior:'instant'})", element)
                element.click()

            click("[data-provider-tab='vast']")
            click("#vast-tab-volumes")
            click("#cloud-vast-volumes tbody .btn-outline-info")
            click(".vast-offer button")
            for attempt in range(2):
                click(".vast-selected .vast-detail-content .btn-primary")
                option = wait.until(EC.element_to_be_clickable((By.ID, "vast-volume-data")))
                self.assertFalse(option.is_selected())
                click("#vast-volume-data")
                wait.until(EC.text_to_be_present_in_element((By.CLASS_NAME, "vast-worker-dialog"), "5.2.0-cu132-vast.1"))
                if not attempt:
                    click(".vast-worker-dialog button")
                    wait.until(EC.invisibility_of_element_located((By.ID, "vast-volume-data")))
            self.assertIsNone(driver.execute_script("return window.rental"))
            click(".vast-worker-dialog fieldset button")
            body = wait.until(lambda d: d.execute_script("return window.rental"))
            self.assertEqual((body["deployment"], body["volume_id"], body["volume_data"]), ("running", 12, True))

        self.for_each_browser("vast_volume_data", scenario)

    def test_volume_lifecycle_requires_confirmation_and_filters_gpu_by_volume(self):

        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#cloud")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 15)
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[data-provider-tab='vast']"))).click()
            driver.execute_script(
                """
                const original = window.fetch.bind(window);
                const root = '/api/cloud/providers/vast/';
                let owned = true, keySaved = false;
                window.volumeWrites = [];
                window.vastVolumeFilter = null;
                window.fetch = async (url, options = {}) => {
                    if (url === '/api/training/worker-disk') {
                        await new Promise(resolve => { window.finishVolumeEstimate = resolve; });
                        return Response.json({disk_gb: 175, environment: JSON.parse(options.body).environment, notes: []});
                    }
                    if (url === '/api/users/me/credentials' && options.method === 'POST') {
                        keySaved = JSON.parse(options.body).provider === 'vast';
                        return Response.json({success: true});
                    }
                    if (typeof url !== 'string' || !url.startsWith(root)) return original(url, options);
                    const request = new URL(url, location.href);
                    const path = request.pathname.slice(root.length);
                    if (path === 'volumes' && !options.method) {
                        if (!keySaved) return Response.json({detail: 'Save your Vast.ai API key'}, {status: 412});
                        return Response.json({volumes: owned ? [{
                            id: 12, machine_id: 99, label: 'training', size_gb: 60, status: 'initialized',
                            usd_per_hour: 0.01, attached: false
                        }] : []});
                    }
                    if (path === 'offers') {
                        window.vastVolumeFilter = Object.fromEntries(request.searchParams);
                        return Response.json({offers: []});
                    }
                    if (path === 'volumes/12' && options.method === 'DELETE') {
                        owned = false;
                        window.volumeWrites.push('deleted');
                        return Response.json({success: true});
                    }
                    return original(url, options);
                };
                """
            )

            def click(label):
                button = wait.until(
                    EC.element_to_be_clickable(
                        (
                            By.XPATH,
                            f"//*[@id='cloud-vast-marketplace']//button[normalize-space(.)='{label}']",
                        )
                    )
                )
                driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", button)
                button.click()

            click("Volumes")
            click("Configure API Key")
            drawer = wait.until(EC.visibility_of_element_located((By.ID, "cloud-settings-panel")))
            drawer.find_element(By.ID, "vast-config-key").send_keys("fake-test-key")
            drawer.find_element(By.CSS_SELECTOR, "button[type=submit]").click()
            wait.until(EC.text_to_be_present_in_element((By.ID, "cloud-settings-panel"), "Vast.ai API key saved."))
            drawer.find_element(By.CSS_SELECTOR, "button[aria-label='Close configuration']").click()
            inventory = driver.find_element(By.ID, "cloud-vast-volumes")
            self.assertNotIn("New Volume", inventory.text)
            self.assertIn("Configure Worker", inventory.text)
            self.assertIn("$7.20 for 30 days", inventory.text)
            click("Find GPUs on this host")
            wait.until(lambda d: d.execute_script("return typeof window.finishVolumeEstimate === 'function'"))
            self.assertIsNone(driver.execute_script("return window.vastVolumeFilter"))
            driver.execute_script("window.finishVolumeEstimate()")
            filters = wait.until(lambda d: d.execute_script("return window.vastVolumeFilter"))
            self.assertEqual((filters["volume_id"], filters["disk_gb"]), ("12", "175"))
            wait.until(EC.visibility_of_element_located((By.ID, "cloud-vast-offers")))
            self.assertFalse(driver.find_element(By.ID, "cloud-vast-volumes").is_displayed())
            click("Volumes")
            click("Delete volume")
            self.assertEqual(driver.execute_script("return window.volumeWrites.length"), 0)
            click("Cancel")
            click("Delete volume")
            click("Confirm")
            wait.until(lambda d: d.execute_script("return window.volumeWrites[0] === 'deleted'"))

            click("Set up storage targets")
            wait.until(EC.visibility_of_element_located((By.ID, "storage-panel-targets")))
            self.assertEqual(driver.find_element(By.ID, "storage-tab-targets").get_attribute("aria-selected"), "true")
            self.assertEqual(driver.execute_script("return location.hash"), "#storage")

        self.for_each_browser("vast_volume_lifecycle", scenario)


class CloudCredentialSaveTestCase(_TrainerPageMixin, WebUITestCase):
    MAX_BROWSERS = 1

    def _open_credentials_settings(self, driver):
        page = self._trainer_page(driver)
        page.click_element(By.CSS_SELECTOR, ".tab-btn[data-tab='cloud']")
        self._show_configured_cloud_dashboard(driver)
        page.click_element(By.CSS_SELECTOR, "button[aria-controls='cloud-settings-panel']")
        return WebDriverWait(driver, 10).until(
            EC.element_to_be_clickable(
                (By.CSS_SELECTOR, ".cloud-credentials button[aria-controls='cloud-credentials-body']")
            )
        )

    def test_narrow_credentials_sidebar_layout_and_supported_actions(self):
        self.with_sample_environment()
        long_name = "training_" + "x" * 55

        def scenario(driver, _browser):
            driver.set_window_size(1440, 960)
            page = self._trainer_page(driver)
            page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            driver.execute_script(
                """
                const original = window.fetch.bind(window);
                const credentials = [
                    {id: 1, provider: 'cloudflare_tunnel', credential_name: 'api_token'},
                    {id: 2, provider: 'cloudflare_tunnel', credential_name: 'connector'},
                    {id: 3, provider: 'replicate', credential_name: arguments[0], last_used_at: new Date().toISOString()},
                ];
                window.fetch = async (url, options = {}) => {
                    if (url === '/api/users/me/credentials') return Response.json(credentials);
                    if (url === '/api/users/me/credentials/validate') {
                        window.validatedCredential = JSON.parse(options.body);
                        return Response.json({valid: true});
                    }
                    return original(url, options);
                };
                """,
                long_name,
            )
            toggle = self._open_credentials_settings(driver)
            wait = WebDriverWait(driver, 10)
            header_padding = driver.execute_script(
                "const s = getComputedStyle(arguments[0]); return [parseFloat(s.paddingTop), parseFloat(s.paddingBottom)];",
                toggle,
            )
            self.assertGreaterEqual(min(header_padding), 10, "The credentials header should have vertical padding")
            self.assertEqual(toggle.get_attribute("aria-expanded"), "false")
            toggle.send_keys(Keys.ENTER)
            wait.until(lambda _driver: toggle.get_attribute("aria-expanded") == "true")
            rows = wait.until(EC.visibility_of_all_elements_located((By.CSS_SELECTOR, ".cloud-credentials li")))
            self.assertEqual(len(rows), 3)
            for row in rows[:2]:
                self.assertEqual(row.find_element(By.CLASS_NAME, "badge").text, "Cloudflare Tunnel")
                self.assertFalse(row.find_elements(By.CSS_SELECTOR, "button[aria-label^='Validate ']"))

            replicate = rows[-1]
            self.assertEqual(replicate.find_element(By.TAG_NAME, "code").text.replace("\n", ""), long_name)
            self.assertEqual(replicate.find_element(By.TAG_NAME, "time").text, "just now")
            provider = driver.find_element(By.ID, "cloud-credential-provider")
            name = driver.find_element(By.ID, "cloud-credential-name")
            value = driver.find_element(By.ID, "cloud-credential-value")
            self.assertEqual([field.accessible_name for field in (provider, name, value)], ["Provider", "Name", "Value"])
            self.assertGreaterEqual(min(provider.size["width"], name.size["width"]), 130)
            self.assertGreater(value.size["width"], provider.size["width"])
            self.assertTrue(
                driver.execute_script(
                    """
                    const code = arguments[0].querySelector('code');
                    const body = arguments[0].closest('#cloud-credentials-body');
                    return code.scrollWidth <= code.clientWidth && body.scrollWidth <= body.clientWidth;
                    """,
                    replicate,
                ),
                "Long credential names should wrap without overflowing the sidebar",
            )
            validate = replicate.find_element(By.CSS_SELECTOR, "button[aria-label^='Validate ']")
            validate.click()
            wait.until(lambda d: d.execute_script("return !!window.validatedCredential"))
            self.assertEqual(
                driver.execute_script("return window.validatedCredential"),
                {"provider": "replicate", "credential_name": long_name},
            )
            toggle.send_keys(Keys.SPACE)
            wait.until(EC.invisibility_of_element_located((By.ID, "cloud-credentials-body")))

        self.for_each_browser("narrow_credentials_sidebar", scenario)

    def test_save_and_reload_replicate_credential(self):
        self.with_sample_environment()
        name = "test_cloud_save"
        self.addCleanup(requests.delete, f"{self.base_url}/api/users/me/credentials/replicate/{name}", timeout=5)

        def scenario(driver, _browser):
            page = self._trainer_page(driver)
            wait = WebDriverWait(driver, 10)

            def open_credentials():
                page.navigate_to_trainer()
                self.dismiss_onboarding(driver)
                self._open_credentials_settings(driver).click()

            open_credentials()
            provider = wait.until(EC.element_to_be_clickable((By.ID, "cloud-credential-provider")))
            Select(provider).select_by_value("replicate")
            driver.find_element(By.ID, "cloud-credential-name").send_keys(name)
            driver.find_element(By.ID, "cloud-credential-value").send_keys("dummy-replicate-token", Keys.ENTER)
            row = (By.XPATH, f"//li[contains(@class,'cloud-credentials__row')][.//code[text()='{name}']]")
            wait.until(EC.visibility_of_element_located(row))
            open_credentials()
            saved = wait.until(EC.visibility_of_element_located(row))
            self.assertEqual(saved.find_element(By.CLASS_NAME, "badge").text, "Replicate")

        self.for_each_browser("save_and_reload_replicate_credential", scenario)


class EnterpriseSpendingFormsTestCase(_TrainerPageMixin, WebUITestCase):
    MAX_BROWSERS = 1

    def test_admin_limits_and_approval_rules(self):
        def scenario(driver, browser):
            self._trainer_page(driver).navigate_to_trainer()
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 12)
            driver.execute_script(
                """
                window.saves = [];
                window.limits = [];
                window.rules = [];
                localStorage.setItem('admin_enterprise_onboarding', JSON.stringify({
                    auth_skipped:true,org_created:true,created_org_id:9,team_created:true
                }));
                const original = window.fetch.bind(window);
                window.fetch = async (url, options={}) => {
                    if (url === '/api/auth/setup/status') return Response.json({needs_setup:false,has_admin:true});
                    if (url === '/api/users/') return Response.json([{id:7,username:'riley'}]);
                    if (url === '/api/users/meta/levels') return Response.json({levels:[{id:2,name:'lead'}]});
                    if (url === '/api/approvals/conditions') return Response.json({conditions:[
                        {value:'cost_exceeds',description:'Cost exceeds'}]});
                    if (url === '/api/quotas/types') return Response.json({
                        quota_types:['concurrent_jobs','local_gpus'].map(value => ({value,description:value})),
                        actions:['warn','block'].map(value => ({value,description:value}))
                    });
                    if (url === '/api/orgs/9/quotas' && !options.body) return Response.json({quotas:[]});
                    if (url === '/api/orgs/9/quotas' && options.body) {
                        saves.push([url,options.method,JSON.parse(options.body)]);
                        if (saves.length === 3) return Response.json({detail:'Denied'},{status:403});
                        return Response.json({success:true});
                    }
                    if (url === '/api/quotas/4' && options.method === 'DELETE') {
                        window.limits = [];
                        return Response.json({success:true});
                    }
                    if (url === '/api/quotas') {
                        if (!options.body) return Response.json({quotas:limits});
                        const body = JSON.parse(options.body);
                        saves.push([url,options.method,body]);
                        window.limits = [{id:4,scope:'user',...body}];
                        return Response.json(limits[0]);
                    }
                    if (url === '/api/approvals/rules' || url === '/api/approvals/rules/5') {
                        if (!options.body) return Response.json({rules});
                        const body=JSON.parse(options.body);
                        saves.push([url,options.method,body]);
                        window.rules = [{id:5,...body}];
                        return Response.json(rules[0]);
                    }
                    return original(url,options);
                };
            """
            )

            def field(selector):
                return wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, selector)))

            def click(selector):
                element = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))
                driver.execute_script("arguments[0].scrollIntoView({block:'center'});", element)
                element.click()

            def tab(name):
                driver.execute_script("document.querySelector('.tab-btn[data-tab='+arguments[0]+']').click()", name)

            def fill(selector, value):
                element = field(selector)
                element.clear()
                element.send_keys(value)

            def saved(count):
                wait.until(lambda d: d.execute_script("return saves.length") == count)
                return driver.execute_script("return saves.at(-1)")

            tab("quotas")
            click("#quotas-tab-content button.btn-primary")
            Select(field("select[x-model='quotaForm.target_type']")).select_by_value("user")
            Select(field("#quota-target")).select_by_value("7")
            fill("#quotas-tab-content .modal.show input[type=number]", "18")
            click("#quotas-tab-content .modal.show .btn-primary")
            self.assertEqual(
                saved(1), ["/api/quotas", "POST", dict(quota_type="cost_monthly", user_id=7, limit_value=18, action="warn")]
            )
            click("#quotas-tab-content button[title=Edit]")
            self.assertFalse(field("#quota-target").is_enabled())
            fill("#quotas-tab-content .modal.show input[type=number]", "20")
            click("#quotas-tab-content .modal.show .btn-primary")
            self.assertEqual(saved(2)[2]["user_id"], 7)
            self.assertEqual(saved(2)[2]["limit_value"], 20)
            click("#quotas-tab-content button[title=Delete]")
            wait.until(EC.alert_is_present()).accept()
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, "#quotas-tab-content button[title=Delete]")))
            self.assertEqual(driver.execute_script("return limits"), [])
            tab("users")
            fill(".quota-form input[type=number]", "42")
            click(".quota-form .btn-success")
            self.assertEqual(
                saved(3), ["/api/orgs/9/quotas", "POST", dict(quota_type="cost_monthly", limit_value=42, action="block")]
            )
            self.assertIn("Could not save", field(".quota-form .text-danger").text)
            self.assertFalse(
                driver.execute_script(
                    "return Alpine.$data(document.querySelector('#admin-tab-content')).enterpriseOnboarding.quotas_configured"
                )
            )
            click(".quota-form .btn-success")
            self.assertEqual(saved(4), driver.execute_script("return saves[2]"))
            wait.until(
                lambda d: d.execute_script(
                    "return JSON.parse(localStorage.getItem('admin_enterprise_onboarding')).quotas_configured"
                )
            )
            driver.execute_script("Alpine.$data(document.querySelector('#admin-tab-content')).skipEnterpriseOnboarding()")
            click("#admin-tab-content .admin-tabs button:has(.fa-check-double)")
            click("#admin-tab-content [x-show*='approvals'] button.btn-primary")
            fill("input[x-model='approvalRuleForm.name']", "Large runs")
            fill("input[x-model='approvalRuleForm.threshold']", "10")
            click("#admin-tab-content .modal.show .btn-primary")
            self.assertEqual(saved(5)[2]["condition"], "cost_exceeds")
            self.assertEqual(saved(5)[2]["threshold"], "10")
            click("#admin-tab-content [x-show*='approvals'] button[title=Edit]")
            fill("input[x-model='approvalRuleForm.threshold']", "12")
            click("#admin-tab-content .modal.show .btn-primary")
            self.assertEqual(saved(6)[:2], ["/api/approvals/rules/5", "PATCH"])
            self.assertEqual(saved(6)[2]["threshold"], "12")
            wait.until(lambda d: not d.execute_script("return !!document.querySelector('#admin-tab-content .modal.show')"))
            driver.execute_script(
                "Alpine.$data(document.querySelector('#admin-tab-content')).openOrgQuotas({id:9,name:'Test'})"
            )
            action = field("select[x-model='newEntityQuota.action']")
            Select(action).select_by_value("warn")
            Select(field("select[x-model='newEntityQuota.quota_type']")).select_by_value("local_gpus")
            self.assertFalse(action.is_enabled())
            self.assertEqual(action.get_attribute("value"), "block")
            click("#admin-tab-content .modal.show .btn-primary")
            self.assertEqual(saved(7)[2], dict(quota_type="local_gpus", limit_value=10, action="block"))

        self.for_each_browser("enterprise_spending", scenario)


class JobQueueApprovalsTestCase(_TrainerPageMixin, WebUITestCase):
    MAX_BROWSERS = 1

    def test_pending_approvals_open_the_queue_and_require_a_rejection_reason(self):
        self.with_sample_environment()

        def scenario(driver, _browser):
            page = self._trainer_page(driver)
            wait = WebDriverWait(driver, 15)
            page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            driver.execute_script(
                """
                const original = window.fetch.bind(window);
                const entries = Array.from({length: 23}, (_, index) => ({
                    job_id: 'blocked-' + index,
                    config_name: 'Review training ' + (index + 1),
                    estimated_cost: 0,
                    user_id: 1,
                    status: 'blocked',
                    requires_approval: true,
                }));
                const active = {job_id: 'active', config_name: 'Active training', user_id: 1, status: 'running',
                                requires_approval: true, estimated_cost: 0};
                const completed = {job_id: 'done', config_name: 'Completed training', user_id: 1, status: 'completed',
                                   requires_approval: false, estimated_cost: 0};
                let includeBlocked = true;
                window.fetch = (url, options) => {
                    if (String(url).startsWith('/api/queue/blocked-0/reject?')) {
                        window.reviewReason = new URL(url, location.origin).searchParams.get('reason');
                        includeBlocked = false;
                        return Promise.resolve(Response.json({success: true}));
                    }
                    if (String(url).startsWith('/api/queue?status=blocked')) {
                        const result = includeBlocked ? [...entries, active, completed] : [active, completed];
                        return Promise.resolve(Response.json({entries: result}));
                    }
                    return original(url, options);
                };
                """
            )
            page.click_element(By.CSS_SELECTOR, ".tab-btn[data-tab='job_queue']")
            action = (By.CSS_SELECTOR, ".filter-approval")
            badge = (By.CSS_SELECTOR, ".filter-approval .queue-count")
            wait.until(EC.text_to_be_present_in_element(badge, "23"))
            page.click_element(*action)
            section = wait.until(EC.visibility_of_element_located((By.CLASS_NAME, "job-queue-list")))
            self.assertIn("Review training 1", section.text)
            self.assertEqual(len(section.find_elements(By.CLASS_NAME, "job-queue-item")), 23)
            self.assertNotIn("Active training", section.text)
            self.assertNotIn("Completed training", section.text)
            self.assertTrue(driver.find_element(By.CSS_SELECTOR, "[title='Approve this job']").is_displayed())
            page.click_element(By.CSS_SELECTOR, "[title='Reject this job']")
            dialog = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "dialog[open]")))
            reject = dialog.find_element(By.CSS_SELECTOR, ".btn-danger")
            self.assertFalse(reject.is_enabled())
            dialog.find_element(By.ID, "queue-reason").send_keys("Over budget")
            wait.until(lambda _: reject.is_enabled())
            reject.click()
            wait.until(EC.invisibility_of_element(dialog))
            wait.until(EC.invisibility_of_element_located(badge))
            wait.until(EC.text_to_be_present_in_element((By.CLASS_NAME, "queue-empty"), "No approvals waiting"))
            self.assertEqual(driver.execute_script("return window.reviewReason"), "Over budget")
            self.assertEqual(driver.execute_script("return location.hash"), "#job_queue")

        self.for_each_browser("queue_pending_approvals", scenario)

    def test_scheduler_refresh_preserves_edits_and_cleanup_reports_deleted_count(self):
        self.with_sample_environment()

        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#job_queue")
            wait = WebDriverWait(driver, 15)
            wait.until(EC.visibility_of_element_located((By.ID, "job-queue-tab-content")))
            self.dismiss_onboarding(driver)

            def find(selector):
                return wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, selector)))

            def click(selector):
                element = find(selector)
                driver.execute_script("arguments[0].scrollIntoView({block:'center',behavior:'instant'})", element)
                element.click()

            wait.until(
                lambda d: d.execute_script(
                    "const root = document.querySelector('#job-queue-tab-content'); return root && Alpine.$data(root).loaded"
                )
            )
            driver.execute_script(
                """
                const queue = Alpine.$data(document.querySelector('#job-queue-tab-content'));
                queue.stopPolling();
                const original = window.fetch;
                window.fetch = async (url, options) => {
                    if (url === '/api/queue/concurrency') {
                        window.savedLimits = JSON.parse(options.body);
                        return Response.json(window.savedLimits);
                    }
                    if (url === '/api/queue/cleanup?days=30') {
                        window.cleanupMethod = options.method;
                        return Response.json({deleted: 7, days: 30});
                    }
                    return original(url, options);
                };
                """
            )
            click("[x-ref='queueToggle']")
            limit = find("#limit-max_concurrent")
            before = int(limit.get_attribute("value"))
            click("[aria-label='Increase concurrent jobs']")
            click("[aria-label='Refresh jobs']")
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[aria-label='Refresh jobs']")))
            self.assertEqual(int(limit.get_attribute("value")), before + 1)
            click("#queue-controls .job-actions .btn-primary")
            wait.until(lambda d: d.execute_script("return window.savedLimits?.max_concurrent") == before + 1)
            click("[x-ref='operations']")
            click("#queue-controls .btn-outline-danger")
            click("#queue-controls dialog .btn-secondary")
            self.assertIsNone(driver.execute_script("return window.cleanupMethod"))
            click("#queue-controls .btn-outline-danger")
            click("#queue-controls dialog .btn-danger")
            wait.until(
                EC.text_to_be_present_in_element(
                    (By.CSS_SELECTOR, "#queue-controls small[role=status]"), "7 entries removed"
                )
            )
            self.assertEqual(driver.execute_script("return window.cleanupMethod"), "POST")
            driver.switch_to.active_element.send_keys(Keys.ESCAPE)
            wait.until(EC.invisibility_of_element_located((By.ID, "queue-controls")))
            self.assertEqual(driver.switch_to.active_element.get_attribute("x-ref"), "queueToggle")

        self.for_each_browser("queue_scheduler_edits", scenario)

    def test_member_reviews_own_waiting_job_without_admin_actions_on_mobile(self):
        self.with_sample_environment()

        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#job_queue")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 15)
            wait.until(
                lambda d: d.execute_script(
                    "const root = document.querySelector('#job-queue-tab-content'); return root && Alpine.$data(root).loaded"
                )
            )
            driver.execute_script(
                """
                const auth = Alpine.store('cloudAuth');
                auth.authStatus.inUse = true;
                auth.currentUser = {id: 42, is_admin: false, permissions: ['queue.view']};
                const queue = Alpine.$data(document.getElementById('job-queue-tab-content'));
                queue.stopPolling();
                queue.queueBlockedJobs = [42, 43].map(user_id => ({
                    job_id: 'approval-' + user_id, config_name: 'Job ' + user_id, user_id,
                    provider: 'replicate', status: 'blocked', requires_approval: true, estimated_cost: 12.5,
                }));
                """
            )
            original = driver.get_window_size()
            self.addCleanup(driver.set_window_size, original["width"], original["height"])
            driver.set_window_size(390, 844)
            page = self._trainer_page(driver)
            page.click_element(By.CSS_SELECTOR, ".filter-approval")
            rows = driver.find_elements(By.CLASS_NAME, "job-queue-item")
            self.assertEqual(len(rows), 1)
            self.assertIn("Job 42", rows[0].text)
            rows[0].send_keys(Keys.ENTER)
            wait.until(
                EC.text_to_be_present_in_element((By.CLASS_NAME, "job-details-body"), "Waiting for administrator approval")
            )
            self.assertFalse(driver.find_elements(By.CSS_SELECTOR, "[title='Approve this job'], [title='Reject this job']"))
            page.click_element(By.CSS_SELECTOR, ".queue-back")
            wait.until(EC.visibility_of(rows[0]))
            self.assertFalse(driver.find_element(By.CSS_SELECTOR, "[x-ref='queueToggle']").is_displayed())
            page.click_element(By.CSS_SELECTOR, "[x-ref='filters']")
            self.assertFalse(driver.find_element(By.CSS_SELECTOR, "[x-model='adminUserFilter']").is_displayed())

        self.for_each_browser("queue_member_review", scenario)


class ReplicateSavedCredentialsTestCase(_TrainerPageMixin, WebUITestCase):
    MAX_BROWSERS = 1

    def test_saved_replicate_token_updates_sidebar_in_place(self):
        self.with_sample_environment()

        def scenario(driver, _browser):
            page = self._trainer_page(driver)
            wait = WebDriverWait(driver, 15)
            page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            driver.execute_script(
                """
                const original = window.fetch.bind(window);
                let credential = 'studio-key';
                window.fetch = async (url, options = {}) => {
                    const action = options.method || 'GET';
                    if (url === '/api/cloud/providers') {
                        return Response.json({providers: [{id: 'replicate', name: 'Replicate', configured: !!credential}]});
                    }
                    if (url === '/api/cloud/providers/replicate/validate') {
                        return Response.json({
                            valid: !!credential,
                            user_info: credential ? {username: 'fixture-account', token_source: 'user', credential_name: credential} : null,
                        });
                    }
                    if (url === '/api/users/me/credentials') {
                        if (action === 'POST') {
                            credential = JSON.parse(options.body).credential_name;
                            return Response.json({success: true});
                        }
                        return Response.json(credential ? [{id: 1, provider: 'replicate', credential_name: credential}] : []);
                    }
                    if (url.includes('/api/users/me/credentials/replicate/') && action === 'DELETE') {
                        credential = null;
                        return Response.json({success: true});
                    }
                    if (url === '/api/cloud/providers/replicate/token' && action === 'DELETE') {
                        throw new Error('The saved credential must not delete the shared token');
                    }
                    return original(url, options);
                };
                """
            )
            page.click_element(By.CSS_SELECTOR, ".tab-btn[data-tab='cloud']")
            wait.until(
                lambda d: d.execute_script(
                    "const el = document.querySelector('#cloud-tab-content');"
                    "const comp = el && window.Alpine?.$data(el);"
                    "return comp && !comp.providersLoading && comp.getActiveProvider?.()?.configured;"
                )
            )
            driver.execute_script(
                "window.Alpine.$data(document.querySelector('#cloud-tab-content')).onboarding = "
                "{data_understood: true, results_understood: true, cost_understood: true};"
            )
            page.click_element(By.CSS_SELECTOR, ".cloud-action-bar [aria-controls='cloud-settings-panel']")
            card = (By.ID, "replicate-api-key-status")
            wait.until(EC.text_to_be_present_in_element(card, "studio-key"))
            self.assertIn("Connected", driver.find_element(*card).text)
            self.assertIn("fixture-account", driver.find_element(*card).text)
            self.assertFalse(driver.find_element(*card).find_element(By.CSS_SELECTOR, "[title='Disconnect']").is_displayed())

            credentials = ".cloud-credentials"
            page.click_element(By.CSS_SELECTOR, credentials + " button[aria-controls='cloud-credentials-body']")
            page.click_element(By.CSS_SELECTOR, credentials + " [title^='Delete']")
            wait.until(EC.alert_is_present()).accept()
            wait.until(EC.text_to_be_present_in_element(card, "Not Configured"))

            select = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, credentials + " select")))
            Select(select).select_by_value("replicate")
            driver.find_element(By.CSS_SELECTOR, credentials + " input[type=text]").send_keys("replacement-key")
            driver.find_element(By.CSS_SELECTOR, credentials + " input[type=password]").send_keys("fixture-token")
            page.click_element(By.CSS_SELECTOR, credentials + " button.btn-primary")
            wait.until(EC.text_to_be_present_in_element(card, "replacement-key"))
            self.assertIn("Connected", driver.find_element(*card).text)

        self.for_each_browser("saved_replicate_token_sidebar", scenario)


class CloudUploadProgressTestCase(_TrainerPageMixin, WebUITestCase):
    """Test cloud upload progress wiring for SSE updates."""

    MAX_BROWSERS = 1

    def test_upload_progress_uses_webhooks_endpoint(self) -> None:
        self.with_sample_environment()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)

            cloud_tab = WebDriverWait(driver, 10).until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, ".tab-btn[data-tab='cloud']"))
            )
            cloud_tab.click()
            WebDriverWait(driver, 10).until(EC.presence_of_element_located((By.ID, "cloud-tab-content")))
            trainer_page.wait_for_htmx()

            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script("return !!(window.Alpine && document.querySelector('#cloud-tab-content'));")
            )

            started = driver.execute_script(
                """
                window.__cloudTestOriginalEventSource = window.EventSource;
                window.__cloudTestEventSourceUrl = null;
                window.__cloudTestEventSourceInstance = null;
                window.EventSource = function(url) {
                    window.__cloudTestEventSourceUrl = url;
                    const instance = { close: function() {}, onmessage: null, onerror: null };
                    window.__cloudTestEventSourceInstance = instance;
                    return instance;
                };
                const el = document.querySelector('#cloud-tab-content');
                const comp = window.Alpine && window.Alpine.$data ? window.Alpine.$data(el) : null;
                if (!comp || typeof comp.startUploadProgress !== 'function') {
                    return false;
                }
                comp.startUploadProgress('upload-test-1');
                return true;
                """
            )
            self.assertTrue(started)

            url = driver.execute_script("return window.__cloudTestEventSourceUrl;")
            self.assertEqual(url, "/api/webhooks/upload/progress/upload-test-1")

            driver.execute_script(
                """
                const instance = window.__cloudTestEventSourceInstance;
                if (instance && instance.onmessage) {
                    instance.onmessage({
                        data: JSON.stringify({
                            stage: 'uploading',
                            current: 512,
                            total: 1024,
                            percent: 50,
                            message: 'Uploading...'
                        })
                    });
                }
                """
            )

            WebDriverWait(driver, 5).until(
                lambda d: d.execute_script(
                    "const el = document.querySelector('#cloud-tab-content');"
                    "const comp = window.Alpine && window.Alpine.$data ? window.Alpine.$data(el) : null;"
                    "return comp && comp.uploadProgress && comp.uploadProgress.message === 'Uploading...';"
                )
            )

            driver.execute_script(
                "if (window.__cloudTestOriginalEventSource) { window.EventSource = window.__cloudTestOriginalEventSource; }"
            )

        self.for_each_browser("test_upload_progress_uses_webhooks_endpoint", scenario)


class CloudRealtimeIndicatorTestCase(_CloudProviderPageMixin, WebUITestCase):
    MAX_BROWSERS = 1

    def test_toolbar_plug_checks_the_selected_provider_api(self):
        def scenario(driver, _browser):
            page = self._trainer_page(driver)
            driver.get(f"{self.base_url}/web/trainer#cloud")
            self.dismiss_onboarding(driver)
            self._show_configured_cloud_dashboard(driver)
            wait = WebDriverWait(driver, 10)
            plug = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "button.sse-status-indicator")))
            driver.execute_script(
                """
                const fetch = window.fetch;
                window.providerChecks = [];
                window.fetch = (url, options) => {
                    if (url === '/api/cloud/providers/replicate/validate') {
                        window.providerChecks.push('replicate');
                        return new Promise(resolve => {
                            window.finishReplicateCheck = () => resolve(Response.json({valid: true}));
                        });
                    }
                    if (url === '/api/cloud/providers/vast/test-access' && options.method === 'POST') {
                        window.providerChecks.push('vast');
                        return Promise.resolve(Response.json({detail: 'Invalid credential'}, {status: 403}));
                    }
                    return fetch(url, options);
                };
                """
            )
            self.assertFalse(driver.find_elements(By.CSS_SELECTOR, ".event-dock button.connection-status-badge"))
            self.assertIn("Test Replicate API connection", plug.accessible_name)
            plug.send_keys(Keys.ENTER)
            wait.until(lambda _: not plug.is_enabled())
            self.assertTrue(plug.find_element(By.CLASS_NAME, "fa-spinner").is_displayed())
            self.assertEqual(plug.get_dom_attribute("aria-busy"), "true")

            page.click_element(By.CSS_SELECTOR, "[data-provider-tab='vast']")
            wait.until(lambda _: plug.is_enabled() and "Test Vast.ai API connection" in plug.accessible_name)
            plug.click()
            toast = (By.ID, "toast-container")
            wait.until(EC.text_to_be_present_in_element(toast, "Vast.ai API connection test failed."))
            driver.execute_script("window.finishReplicateCheck()")
            wait.until(EC.text_to_be_present_in_element(toast, "Replicate API connection test passed."))
            self.assertEqual(driver.execute_script("return window.providerChecks"), ["replicate", "vast"])

        self.for_each_browser("cloud_toolbar_connection_test", scenario)

    def test_realtime_status_has_one_label_and_a_padded_square_icon(self) -> None:

        def scenario(driver, _browser):
            page = self._trainer_page(driver)
            wait = WebDriverWait(driver, 10)
            page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            page.click_element(By.CSS_SELECTOR, ".tab-btn[data-tab='cloud']")
            self._show_configured_cloud_dashboard(driver)

            badge = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".sse-status-indicator")))
            driver.execute_script("window.SSEManager?.disconnect();")

            def show_status(status, message):
                driver.execute_script(
                    "window.updateConnectionStatus(arguments[0], arguments[1]);",
                    status,
                    message,
                )

            show_status("connected", "Connected")
            self.assertEqual(badge.get_attribute("title"), "Test Replicate API connection · Real-time updates: Connected")
            self.assertEqual(badge.accessible_name, "Test Replicate API connection · Real-time updates: Connected")
            self.assertIn("text-bg-success", badge.get_attribute("class").split())
            self.assertTrue(badge.find_element(By.CLASS_NAME, "fa-plug").is_displayed())

            for width in (1280, 710):
                driver.set_window_size(width, 900)
                metrics = driver.execute_script(
                    """
                    const badge = arguments[0];
                    const box = badge.getBoundingClientRect();
                    const icon = badge.querySelector('i').getBoundingClientRect();
                    return {
                        width: box.width, height: box.height,
                        radius: parseFloat(getComputedStyle(badge).borderTopLeftRadius),
                        top: icon.top - box.top, bottom: box.bottom - icon.bottom,
                    };
                    """,
                    badge,
                )
                self.assertAlmostEqual(metrics["width"], metrics["height"], delta=1)
                self.assertGreater(metrics["radius"], 0)
                self.assertLess(metrics["radius"], metrics["height"] / 2)
                self.assertGreaterEqual(min(metrics["top"], metrics["bottom"]), 4)

            show_status("reconnecting", "Reconnecting in 5s...")
            self.assertEqual(
                badge.get_attribute("title"), "Test Replicate API connection · Real-time updates: Reconnecting in 5s..."
            )
            self.assertIn("text-bg-warning", badge.get_attribute("class").split())
            show_status("disconnected", "")
            self.assertEqual(badge.get_attribute("title"), "Test Replicate API connection · Real-time updates: Disconnected")
            self.assertIn("text-bg-danger", badge.get_attribute("class").split())

        self.for_each_browser("cloud_realtime_indicator", scenario)


class CloudHardwareProfileSubmitTestCase(_CloudProviderPageMixin, WebUITestCase):
    MAX_BROWSERS = 1

    def setUp(self):
        super().setUp()
        credentials = f"{self.base_url}/api/users/me/credentials"
        requests.post(
            credentials,
            json={"provider": "replicate", "credential_name": "run-test", "value": "dummy-replicate-token"},
            timeout=5,
        ).raise_for_status()
        self.addCleanup(requests.delete, f"{credentials}/replicate/run-test", timeout=5)

    def _configure_replicate(self, driver):
        driver.get(f"{self.base_url}/web/trainer#basic")
        WebDriverWait(driver, 15).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "input[name='tracker_project_name']"))
        )
        self.dismiss_onboarding(driver)
        driver.execute_script(
            """
            localStorage.setItem('cloud_onboarding', JSON.stringify({
                data_understood: true, results_understood: true, cost_understood: true
            }));
            const original = window.fetch.bind(window);
            window.submissions = [];
            window.fetch = async (url, options) => {
                const request = new URL(url, location.origin);
                if (request.pathname === '/api/training/launch-workers') {
                    const data = await (await original(url, options)).json();
                    data.local_output_default = 's3://example/training/outputs';
                    return Response.json(data);
                }
                if (request.pathname === '/api/cloud/providers') {
                    const data = await (await original(url, options)).json();
                    const provider = data.providers.find(p => p.id === 'replicate');
                    provider.hardware_profile = 'l40s-x4';
                    return Response.json(data);
                }
                if (request.pathname === '/api/cloud/providers/replicate/validate') return Response.json({valid:true});
                if (request.pathname === '/api/cloud/cost-estimate') {
                    window.estimateProfile = request.searchParams.get('hardware_profile');
                    const cost = window.estimateProfile === 'h100-x8' ? 43.92 : 14;
                    return Response.json({has_estimate:true, estimated_cost_usd:cost, hardware_cost_per_hour:cost});
                }
                if (request.pathname === '/api/quotas/cost-estimate') {
                    const amount = Number(request.searchParams.get('estimated_cost'));
                    return Response.json({impacts:[{quota_type:'cost_daily', action:'block', would_exceed:amount>100,
                        current:0, after:amount, limit:100, percent_after:amount}]});
                }
                if (request.pathname === '/api/cloud/jobs/submit') {
                    window.submissions.push(JSON.parse(options.body));
                    return Response.json({success:true, job_id:'replicate-fixture'});
                }
                return original(url, options);
            };
            """
        )

    def _open_run_picker(self, driver):
        wait = WebDriverWait(driver, 10)
        wait.until(EC.element_to_be_clickable((By.ID, "runBtn"))).click()
        picker = wait.until(EC.visibility_of_element_located((By.ID, "training-launch-picker-header")))
        wait.until(EC.text_to_be_present_in_element((By.ID, "training-launch-picker-header"), "Replicate"))
        self.assertLess(picker.text.index("Local"), picker.text.index("Replicate"))
        return picker

    def _choose_replicate(self, driver):
        self._open_run_picker(driver).find_element(By.CSS_SELECTOR, "[data-testid='run-replicate']").click()

    def test_run_destinations_and_replicate_dialogs_share_the_wizard_theme(self):
        def scenario(driver, browser):
            self._configure_replicate(driver)
            wait = WebDriverWait(driver, 15)

            def palette(dialog):
                return driver.execute_script(
                    """
                    const dialog = arguments[0], initial = document.body.dataset.theme;
                    try {
                        return ['dark', 'light', 'tron'].map(theme => {
                            window.applyTheme(theme);
                            const style = getComputedStyle(dialog);
                            return [style.backgroundColor, style.color];
                        });
                    } finally {
                        window.applyTheme(initial);
                    }
                    """,
                    dialog,
                )

            picker = self._open_run_picker(driver)
            local = picker.find_element(By.CLASS_NAME, "training-launch-local")
            replicate = picker.find_element(By.CSS_SELECTOR, "[data-testid='run-replicate']")
            self.assertIn("s3://example/training/outputs", picker.text)
            for width in (1280, 390, 320):
                if browser == "chrome":
                    driver.execute_cdp_cmd(
                        "Emulation.setDeviceMetricsOverride",
                        {"width": width, "height": 640, "deviceScaleFactor": 1, "mobile": width < 768},
                    )
                else:
                    driver.set_window_size(width, 640)
                self.assertEqual(local.size, replicate.size)
                self.assertGreaterEqual(replicate.size["height"], 44)
                self.assertEqual(picker.get_property("scrollWidth"), picker.get_property("clientWidth"))

            expected = palette(picker)
            self.assertNotEqual(expected[0], expected[1])
            replicate.click()
            hardware = wait.until(EC.visibility_of_element_located((By.ID, "replicate-hardware-dialog")))
            self.assertEqual(palette(hardware), expected)
            hardware.find_element(By.CSS_SELECTOR, ".btn-primary").click()
            wizard = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "#cloud-pre-submit .modal-content")))
            self.assertEqual(palette(wizard), expected)
            self.assertEqual(wizard.get_property("scrollWidth"), wizard.get_property("clientWidth"))
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[data-testid='cloud-submit-next-button']"))).click()
            submit = wait.until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, "[data-testid='cloud-submit-final-button']"))
            )
            self.assertTrue(
                driver.execute_script(
                    """
                    const button = arguments[0], rect = button.getBoundingClientRect();
                    const center = document.elementFromPoint(rect.x + rect.width / 2, rect.y + rect.height / 2);
                    return rect.bottom <= innerHeight && rect.right <= innerWidth && button.contains(center);
                    """,
                    submit,
                )
            )
            driver.switch_to.active_element.send_keys(Keys.ESCAPE)
            wait.until(EC.invisibility_of_element(wizard))
            self.assertEqual(driver.execute_script("return window.submissions"), [])

        self.for_each_browser("run_picker_theme", scenario)

    def test_run_override_is_temporary_and_skip_uses_the_default_after_reload(self):
        def scenario(driver, _browser):
            wait = WebDriverWait(driver, 15)
            self._configure_replicate(driver)
            self._choose_replicate(driver)
            dialog = wait.until(EC.visibility_of_element_located((By.ID, "replicate-hardware-dialog")))
            hardware = Select(dialog.find_element(By.ID, "replicate-run-profile"))
            self.assertEqual(hardware.first_selected_option.get_attribute("value"), "l40s-x4")
            self.assertCountEqual(
                [option.get_attribute("value") for option in hardware.options],
                [model + count for model in ("h100", "l40s") for count in ("", "-x2", "-x4", "-x8")],
            )
            hardware.select_by_value("h100-x8")
            dialog.find_element(By.CSS_SELECTOR, "input[type=checkbox]").click()
            dialog.find_element(By.CSS_SELECTOR, ".btn-primary").click()
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[data-testid='cloud-submit-next-button']"))).click()
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, "[data-testid='quota-projection']"), "$43.92"))
            self.assertEqual(driver.execute_script("return window.submissions"), [])
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[data-testid='cloud-submit-final-button']"))).click()
            payload = wait.until(lambda d: d.execute_script("return window.submissions[0]"))
            self.assertEqual(payload["hardware_profile"], "h100-x8")
            self.assertTrue(payload["validate_config"])
            self.assertIsNone(driver.execute_script("return localStorage.getItem('cloud_replicate_hardware_profile')"))

            self._configure_replicate(driver)
            self._choose_replicate(driver)
            wait.until(EC.visibility_of_element_located((By.ID, "cloud-pre-submit")))
            wait.until(lambda d: d.execute_script("return window.estimateProfile") == "l40s-x4")
            self.assertFalse(driver.find_element(By.ID, "replicate-hardware-dialog").is_displayed())
            self.assertEqual(driver.execute_script("return window.submissions"), [])
            driver.find_element(By.CSS_SELECTOR, "[aria-label='Close submit dialog']").click()
            driver.execute_script("Alpine.$data(document.querySelector('.dashboard-wrapper')).eventDockCollapsed = true;")
            ask = wait.until(EC.element_to_be_clickable((By.ID, "replicate-confirm")))
            self.assertFalse(ask.is_selected())
            ask.click()
            self._choose_replicate(driver)
            wait.until(EC.visibility_of_element_located((By.ID, "replicate-hardware-dialog")))
            driver.switch_to.active_element.send_keys(Keys.ESCAPE)
            self.assertEqual(driver.execute_script("return window.submissions"), [])

        self.for_each_browser("replicate_run_override", scenario)

    def test_replicate_dashboard_reflects_training_datasets_and_missing_hub_repository(self):
        def scenario(driver, _browser):
            self._configure_replicate(driver)
            wait = WebDriverWait(driver, 15)
            driver.find_element(By.CSS_SELECTOR, ".tab-btn[data-tab='cloud']").click()
            summary = wait.until(EC.visibility_of_element_located((By.CLASS_NAME, "replicate-summary")))
            driver.execute_script(
                """
                Alpine.$data(document.querySelector('.dashboard-wrapper')).eventDockCollapsed = true;
                const trainer = Alpine.store('trainer');
                trainer.datasets = ['image_embeds', 'text_embeds', 'conditioning', 'eval']
                    .map(dataset_type => ({dataset_type}));
                trainer.datasets.push({dataset_type:'image', disabled:true});
                const cloud = Alpine.$data(document.querySelector('#cloud-tab-content'));
                cloud.publishingStatus = {push_to_hub:true, hub_model_id:null, output_destination:'Set a Hub repository'};
                """
            )
            wait.until(lambda _: "Add training data" in summary.text)
            self.assertIn("Set a Hub repository", summary.text)
            self.assertNotIn("Ready to Submit", summary.text)
            driver.execute_script("Alpine.store('trainer').datasets.push({type:'local', dataset_type:'video'})")
            wait.until(lambda _: "1 local dataset" in summary.text)
            driver.execute_script("Alpine.store('trainer').hasUnsavedChanges = true")
            wait.until(lambda _: "Unsaved changes" in summary.text)
            driver.execute_script("Alpine.store('trainer').loadValidationErrors = [{level:'error'}]")
            wait.until(lambda _: "Review errors" in summary.text)
            driver.execute_script(
                "const trainer = Alpine.store('trainer'); trainer.hasUnsavedChanges = false; trainer.loadValidationErrors = []"
            )
            button = summary.find_element(By.CSS_SELECTOR, "button:nth-child(2)")
            driver.execute_script("arguments[0].scrollIntoView({block:'center', behavior:'instant'})", button)
            button.click()
            wait.until(lambda d: d.execute_script("return Alpine.store('trainer').activeTab === 'datasets'"))
            self.assertEqual(driver.execute_script("return window.submissions"), [])

        self.for_each_browser("replicate_dataset_summary", scenario)

    def test_replicate_onboarding_links_to_job_updates_and_member_limit_is_read_only(self):
        def scenario(driver, _browser):
            self._configure_replicate(driver)
            wait = WebDriverWait(driver, 15)
            driver.find_element(By.CSS_SELECTOR, ".tab-btn[data-tab='cloud']").click()
            wait.until(EC.visibility_of_element_located((By.CLASS_NAME, "replicate-summary")))
            driver.execute_script(
                """
                Alpine.$data(document.querySelector('.dashboard-wrapper')).eventDockCollapsed = true;
                const auth = Alpine.store('cloudAuth');
                auth.authStatus.inUse = true;
                auth.currentUser = {id: 42, is_admin: false, permissions: []};
                const cloud = Alpine.$data(document.querySelector('#cloud-tab-content'));
                cloud.onboarding = {data_understood:true, results_understood:false, cost_understood:false};
                """
            )
            trigger = wait.until(EC.element_to_be_clickable((By.XPATH, "//button[normalize-space()='Set Webhook URL']")))
            driver.execute_script("arguments[0].scrollIntoView({block:'center', behavior:'instant'})", trigger)
            trigger.click()
            field = wait.until(EC.visibility_of_element_located((By.ID, "cloud-webhook-url")))
            self.assertEqual(len(driver.find_elements(By.ID, "cloud-webhook-url")), 1)
            field.send_keys(Keys.ESCAPE)
            wait.until(EC.invisibility_of_element(field))
            self.assertEqual(driver.switch_to.active_element, trigger)
            driver.execute_script(
                "Alpine.$data(document.querySelector('#cloud-tab-content')).onboarding.results_understood = true"
            )
            wait.until(EC.presence_of_element_located((By.CLASS_NAME, "cost-limit-quick-setup")))
            self.assertFalse(driver.find_element(By.CLASS_NAME, "cost-limit-quick-setup").is_displayed())
            driver.execute_script(
                "Alpine.$data(document.querySelector('#cloud-tab-content')).onboarding.cost_understood = true"
            )
            limit = wait.until(EC.element_to_be_clickable((By.ID, "replicate-limit")))
            self.assertEqual(limit.text, "View limit")
            driver.execute_script("arguments[0].scrollIntoView({block:'center', behavior:'instant'})", limit)
            limit.click()
            enabled = wait.until(EC.visibility_of_element_located((By.ID, "cost-limit-enabled")))
            self.assertFalse(enabled.is_enabled())

        self.for_each_browser("replicate_onboarding_and_member_limit", scenario)

    def test_replicate_dashboard_hardware_updates_cost_and_persists(self):
        from selenium.webdriver.common.action_chains import ActionChains

        def scenario(driver, _browser):
            self._configure_replicate(driver)
            wait = WebDriverWait(driver, 15)
            driver.find_element(By.CSS_SELECTOR, ".tab-btn[data-tab='cloud']").click()
            panel = wait.until(EC.visibility_of_element_located((By.CLASS_NAME, "replicate-hardware")))
            h100, l40s = [panel.find_element(By.CSS_SELECTOR, f"[data-gpu={name}]") for name in ("h100", "l40s")]
            rate = panel.find_element(By.CLASS_NAME, "replicate-rate")
            h100.click()
            wait.until(lambda _: "$21.96" in rate.text)
            dial = panel.find_element(By.CSS_SELECTOR, ".cloud-dial-face svg")
            radius = round(dial.rect["width"] * 57 / 144)
            ActionChains(driver).move_to_element_with_offset(dial, 0, -radius).click().perform()
            wait.until(lambda _: "$10.98" in rate.text)
            panel.find_element(By.CSS_SELECTOR, "[aria-label='8 GPUs']").send_keys(Keys.SPACE)
            wait.until(lambda _: "$43.92" in rate.text)
            self.assertEqual(h100.get_attribute("aria-pressed"), "true")
            l40s.click()
            wait.until(lambda _: "$28.00" in rate.text)
            self.assertIn("advanced-trainer-l40s-x8", rate.text)
            self.assertIn("8 × 48 GB", panel.text)
            driver.execute_script("window.UIHelpers.writeToClipboard = async value => { window.copiedEndpoint = value; }")
            rate.find_element(By.CSS_SELECTOR, "[aria-label='Copy training endpoint']").click()
            self.assertEqual(driver.execute_script("return window.copiedEndpoint"), "simpletuner/advanced-trainer-l40s-x8")
            self.assertEqual(l40s.get_attribute("aria-pressed"), "true")
            self.assertFalse(driver.execute_script("return Alpine.store('trainer').formDirty"))
            self.assertEqual(driver.execute_script("return window.submissions"), [])
            self.assertEqual(
                driver.execute_script("return localStorage.getItem('cloud_replicate_hardware_profile')"), "l40s-x8"
            )
            driver.find_element(By.CSS_SELECTOR, "[data-provider-tab='vast']").click()
            self._choose_replicate(driver)
            profile = wait.until(EC.visibility_of_element_located((By.ID, "replicate-run-profile")))
            self.assertEqual(profile.get_attribute("value"), "l40s-x8")
            self.assertEqual(
                driver.find_element(By.CSS_SELECTOR, "[data-provider-tab='replicate']").get_attribute("aria-selected"),
                "true",
            )

        self.for_each_browser("replicate_default_profile", scenario)


class CloudUploadStatusTestCase(_TrainerPageMixin, WebUITestCase):
    """Ensure the unified queue includes uploading cloud jobs."""

    MAX_BROWSERS = 1

    def _seed_cloud_job(self, job_id: str, status: str, run_name: str, error_message: str | None = None) -> None:
        import asyncio
        from unittest.mock import patch

        from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository

        with patch.dict(JobRepository._instances, clear=True):
            repo = JobRepository(self.home_path / ".simpletuner" / "cloud" / "jobs.db")
        job = UnifiedJob(
            job_id=job_id,
            job_type=JobType.CLOUD,
            provider="replicate",
            status=status,
            config_name="test-config",
            created_at=datetime.now(timezone.utc).isoformat(),
            error_message=error_message,
            metadata={"tracker_run_name": run_name},
        )
        asyncio.run(repo.add(job))
        self.addCleanup(lambda: asyncio.run(repo.delete(job_id)))

    def test_uploading_job_visible_in_job_queue(self) -> None:
        self._seed_cloud_job("upload-test-1", "uploading", "Upload Smoke")
        self._seed_cloud_job("upload-failed-1", "failed", "Upload Failed", "Upload failed")

        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#job_queue")
            self.dismiss_onboarding(driver)
            wait = WebDriverWait(driver, 15)
            driver.execute_script(
                """
                const original = window.fetch.bind(window);
                window.fetch = (url, options) => {
                    if (url === '/api/cloud/jobs/sync') {
                        window.syncMethod = options.method;
                        return Promise.resolve(Response.json({synced: 0, message: 'No new jobs'}));
                    }
                    return original(url, options);
                };
                """
            )
            page = self._trainer_page(driver)
            page.click_element(By.CSS_SELECTOR, ".queue-heading [x-ref='more']")
            page.click_element(By.XPATH, "//button[normalize-space()='Sync Replicate']")
            wait.until(lambda d: d.execute_script("return window.syncMethod === 'POST'"))
            page.click_element(By.CSS_SELECTOR, ".job-queue-filters .queue-icon")
            Select(driver.find_element(By.ID, "queue-source")).select_by_value("cloud")
            search = wait.until(EC.element_to_be_clickable((By.ID, "queue-search")))
            search.send_keys("Upload")
            rows = (By.CLASS_NAME, "job-queue-list")
            wait.until(EC.text_to_be_present_in_element(rows, "Upload Failed"))
            wait.until(EC.text_to_be_present_in_element(rows, "Upload Smoke"))
            self.assertIn("uploading", driver.find_element(*rows).text.lower())
            search.send_keys(" Failed", Keys.ESCAPE)
            wait.until_not(EC.text_to_be_present_in_element(rows, "Upload Smoke"))
            row = wait.until(EC.element_to_be_clickable((By.CLASS_NAME, "job-queue-item")))
            row.send_keys(Keys.ENTER)
            wait.until(EC.text_to_be_present_in_element((By.CLASS_NAME, "error-message"), "Upload failed"))

        self.for_each_browser("cloud_upload_in_job_queue", scenario)


class CloudWebhookDraftInputTestCase(_TrainerPageMixin, WebUITestCase):
    """Ensure the Replicate webhook input remains editable before save."""

    MAX_BROWSERS = 1

    def test_tunnel_setup_unlocks_after_first_admin_without_reload(self):
        def scenario(driver, _browser):
            wait = WebDriverWait(driver, 15)
            self._trainer_page(driver).navigate_to_trainer()
            self.dismiss_onboarding(driver)
            driver.execute_script(
                """
                const fetchFromServer = window.fetch.bind(window);
                window.fetch = async (url, options = {}) => {
                    const user = window.createdAdmin;
                    if (url === '/api/users/meta/auth-status') return Response.json({in_use: !!user, user_count: 1});
                    if (url === '/api/auth/setup/status') {
                        return Response.json({needs_setup: !user, has_admin: !!user, user_count: 1});
                    }
                    if (url === '/api/auth/setup/first-admin' && options.method === 'POST') {
                        const {username, email} = JSON.parse(options.body);
                        window.createdAdmin = {id: 1, username, email, is_admin: true};
                        return Response.json({success: true, user: window.createdAdmin});
                    }
                    if (url === '/api/users/me' && user) return Response.json(user);
                    if (url === '/api/auth/check' && user) {
                        return Response.json({authenticated: true, user_id: user.id, username: user.username, is_admin: true});
                    }
                    if (url === '/api/system/remote-access') {
                        return Response.json({installed: true, enabled: false, phase: 'disabled', hostname: 'train.example.net'});
                    }
                    return fetchFromServer(url, options);
                };
                """
            )
            driver.execute_async_script("Alpine.store('cloudAuth').loadAuthStatus().then(arguments[0])")

            def click(locator):
                button = wait.until(EC.element_to_be_clickable(locator))
                driver.execute_script("arguments[0].scrollIntoView({block:'center'})", button)
                button.click()

            def open_tunnel():
                click((By.CSS_SELECTOR, ".tab-btn[data-tab='cloud']"))
                self._show_configured_cloud_dashboard(driver)
                click((By.CSS_SELECTOR, "#replicate-updates"))
                click((By.CSS_SELECTOR, "[aria-controls='replicate-tunnel-dialog']"))
                return wait.until(EC.visibility_of_element_located((By.ID, "replicate-tunnel-dialog")))

            notice = (By.CSS_SELECTOR, "#replicate-tunnel-dialog a[href='#users']")
            connect = (By.XPATH, ".//button[normalize-space()='Connect tunnel']")
            dialog = open_tunnel()
            self.assertFalse(dialog.find_element(*connect).is_enabled())
            click(notice)
            for field, value in (
                ("setup-email", "admin@example.net"),
                ("setup-username", "tunnel-admin"),
                ("setup-password", "test-password-123"),
                ("setup-confirm-password", "test-password-123"),
            ):
                wait.until(EC.visibility_of_element_located((By.ID, field))).send_keys(value)
            click((By.CSS_SELECTOR, "#admin-tab-content .cloud-first-run-setup button[type='submit']"))
            wait.until(EC.invisibility_of_element_located((By.CSS_SELECTOR, "#admin-tab-content .cloud-first-run-setup")))

            dialog = open_tunnel()
            self.assertEqual(driver.execute_script("return window.createdAdmin?.username"), "tunnel-admin")
            self.assertFalse(driver.find_element(*notice).is_displayed(), "First-admin prompt should clear after setup")
            self.assertTrue(dialog.find_element(*connect).is_enabled())

        self.for_each_browser("tunnel_setup_after_first_admin", scenario)

    def test_use_managed_tunnel_from_replicate_dashboard(self):
        self.with_sample_environment()

        config_api = f"{self.base_url}/api/cloud/providers/replicate/config"
        previous = requests.get(config_api, timeout=5).json()["config"].get("webhook_url", "")
        self.addCleanup(lambda: requests.put(config_api, json={"webhook_url": previous or ""}, timeout=5).raise_for_status())

        def scenario(driver, _browser):
            wait = WebDriverWait(driver, 15)
            self._trainer_page(driver).navigate_to_trainer()
            self.dismiss_onboarding(driver)
            driver.execute_script(
                """
                const original = window.fetch;
                window.tunnel = {enabled: false, installed: true, phase: 'disabled', hostname: 'train.example.net'};
                window.fetch = (url, options = {}) => {
                    if (url === '/api/system/remote-access') {
                        if (options.method === 'PUT') {
                            window.tunnel = {...window.tunnel, enabled: true, phase: 'connecting'};
                        }
                        return Promise.resolve(Response.json(window.tunnel));
                    }
                    if (url === '/api/cloud/providers/replicate/config' && options.method === 'PUT') {
                        window.savedTunnel = JSON.parse(options.body);
                        return original(url, options);
                    }
                    if (url === '/api/cloud/providers/replicate/test-webhook') {
                        return Promise.resolve(Response.json({success: true, latency_ms: 7}));
                    }
                    return original(url, options);
                };
                """
            )
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".tab-btn[data-tab='cloud']"))).click()
            self._show_configured_cloud_dashboard(driver)
            driver.execute_script("Alpine.store('cloudAuth').authStatus.inUse = true")

            def click(button):
                driver.execute_script("arguments[0].scrollIntoView({block:'center'})", button)
                button.click()

            click(wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "#replicate-updates"))))
            launch = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[aria-controls='replicate-tunnel-dialog']")))
            click(launch)
            dialog = wait.until(EC.visibility_of_element_located((By.ID, "replicate-tunnel-dialog")))
            connect = dialog.find_element(By.XPATH, ".//button[normalize-space()='Connect tunnel']")
            click(connect)
            wait.until(lambda _: "connecting" in dialog.text.lower())
            use = dialog.find_element(By.XPATH, ".//button[normalize-space()='Use tunnel for Replicate']")
            self.assertFalse(use.is_displayed())
            self.assertIsNone(driver.execute_script("return window.savedTunnel"))
            driver.execute_script("Object.assign(window.tunnel, {phase:'connected', url:'https://train.example.net'})")
            wait.until(lambda _: use.is_displayed())
            click(use)
            wait.until(EC.invisibility_of_element(dialog))
            self.assertEqual(
                driver.execute_script("return window.savedTunnel"), {"webhook_url": "https://train.example.net"}
            )
            self.assertEqual(
                driver.find_element(By.ID, "cloud-webhook-url").get_property("value"), "https://train.example.net"
            )
            saved = requests.get(f"{self.base_url}/api/cloud/providers/replicate/config", timeout=5).json()
            self.assertEqual(saved["config"]["webhook_url"], "https://train.example.net")
            click(
                launch.find_element(
                    By.XPATH, "./ancestor::div[contains(@class,'cloud-card-body')]//button[normalize-space()='Internal']"
                )
            )
            wait.until(lambda _: "Internal check passed" in driver.find_element(By.ID, "replicate-detail").text)
            self.assertIn(
                "https://train.example.net/api/webhooks/replicate/prediction",
                launch.find_element(By.XPATH, "./ancestor::div[contains(@class,'cloud-card-body')]").text,
            )
            click(launch)
            wait.until(EC.visibility_of(use))
            self.assertFalse(connect.is_displayed())

        self.for_each_browser("replicate_managed_tunnel", scenario)

    def test_webhook_draft_survives_switching_details_until_explicit_save(self) -> None:
        self.with_sample_environment()
        secrets_path = self.home_path / ".simpletuner" / "secrets.json"
        secrets_path.parent.mkdir(parents=True, exist_ok=True)
        secrets_path.write_text(json.dumps({"REPLICATE_API_TOKEN": "r8_test_dummy"}), encoding="utf-8")

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)

            driver.execute_script(
                "localStorage.removeItem('cloud_hints');"
                "localStorage.setItem('cloud_onboarding', JSON.stringify({"
                "data_understood: true, results_understood: true, cost_understood: true}));"
            )

            cloud_tab = WebDriverWait(driver, 10).until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, ".tab-btn[data-tab='cloud']"))
            )
            cloud_tab.click()

            WebDriverWait(driver, 10).until(EC.presence_of_element_located((By.ID, "cloud-tab-content")))
            trainer_page.wait_for_htmx()

            self._show_configured_cloud_dashboard(driver)

            wait = WebDriverWait(driver, 10)
            driver.execute_script(
                """
                Alpine.$data(document.querySelector('.dashboard-wrapper')).eventDockCollapsed = true;
                window.webhookSaves = [];
                const original = window.fetch;
                window.fetch = async (url, options = {}) => {
                    if (url === '/api/cloud/providers/replicate/config' && options.method === 'PUT') {
                        const config = JSON.parse(options.body);
                        window.webhookSaves.push(config);
                        return Response.json({config});
                    }
                    if (url === '/api/cloud/publishing-status') {
                        return Response.json({push_to_hub:true, hub_model_id:'test/model', output_destination:'Hub · test/model'});
                    }
                    return original(url, options);
                };
                """
            )

            def click(name):
                button = wait.until(EC.element_to_be_clickable((By.ID, name)))
                driver.execute_script("arguments[0].scrollIntoView({block:'center',behavior:'instant'})", button)
                button.click()

            click("replicate-updates")
            field = wait.until(EC.visibility_of_element_located((By.ID, "cloud-webhook-url")))
            field.send_keys("https://train.example.com")
            click("replicate-delivery")
            wait.until(EC.invisibility_of_element(field))
            click("replicate-updates")
            wait.until(EC.visibility_of(field))
            self.assertEqual(field.get_property("value"), "https://train.example.com")
            self.assertEqual(driver.execute_script("return window.webhookSaves"), [])
            self.assertIn("Polling", driver.find_element(By.ID, "replicate-updates").text)
            click("replicate-save-url")
            wait.until(EC.text_to_be_present_in_element((By.ID, "replicate-updates"), "Webhook"))
            wait.until(EC.text_to_be_present_in_element((By.ID, "replicate-delivery"), "Hub · test/model"))
            self.assertEqual(
                driver.execute_script("return window.webhookSaves"), [{"webhook_url": "https://train.example.com"}]
            )
            self.assertFalse(driver.execute_script("return Alpine.store('trainer').formDirty"))
            field.send_keys(Keys.ESCAPE)
            wait.until(EC.invisibility_of_element(field))
            self.assertEqual(driver.switch_to.active_element.get_attribute("id"), "replicate-updates")

        self.for_each_browser("test_webhook_draft_survives_switching_details_until_explicit_save", scenario)


class EasyModeFormDirtyTestCase(_TrainerPageMixin, WebUITestCase):
    """Test that Easy Mode field changes correctly enable the save button.

    Regression test for: Easy Mode events must use .stop modifier to prevent
    bubbling to form handlers that reset formDirty state.
    """

    MAX_BROWSERS = 1

    def test_easy_mode_enables_save_on_direct_load(self) -> None:
        """Editing Easy Mode fields on direct page load should enable save button."""
        self.with_sample_environment()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)

            driver.get(f"{self.base_url}/web/trainer#model")
            self.dismiss_onboarding(driver)
            trainer_page.wait_for_tab("model")
            wait = WebDriverWait(driver, 10)
            wait.until(
                lambda d: d.execute_script(
                    "const s = window.Alpine?.store('trainer');"
                    "return s?.activeEnvironmentConfig?.['--job_id'] === 'test-model' && !s._suppressDirtyTracking"
                )
            )
            save = (By.CSS_SELECTOR, 'button[aria-label="Save configuration"]')
            self.assertFalse(driver.find_element(*save).is_enabled())
            family = wait.until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, '.ez-mode-form select[x-model="model_family"]'))
            )
            Select(family).select_by_value("sdxl")
            wait.until(EC.element_to_be_clickable(save))

        self.for_each_browser("test_easy_mode_enables_save_on_direct_load", scenario)

    def test_easy_mode_select_enables_save(self) -> None:
        """Changing Easy Mode select dropdowns should enable save button."""
        self.with_sample_environment()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_model_tab()
            trainer_page.wait_for_tab("model")
            trainer_page.wait_for_htmx()

            # Wait for Easy Mode model family select
            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script("return document.querySelector('.ez-mode-form select') !== null;")
            )

            # Change a select in Easy Mode (base model precision)
            driver.execute_script(
                """
                const precisionSelect = document.querySelector('.ez-mode-form select[x-model="base_model_precision"]');
                if (precisionSelect) {
                    precisionSelect.value = 'int8-quanto';
                    precisionSelect.dispatchEvent(new Event('change', { bubbles: false }));
                }
                """
            )

            time.sleep(0.2)

            # Verify formDirty is true
            dirty_state = driver.execute_script(
                "const store = window.Alpine?.store?.('trainer');" "return store ? store.formDirty : null;"
            )
            self.assertTrue(dirty_state, "formDirty should be true after Easy Mode select change")

        self.for_each_browser("test_easy_mode_select_enables_save", scenario)

    def test_main_form_still_enables_save(self) -> None:
        """Regular form fields should still enable save button (sanity check)."""
        self.with_sample_environment()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)
            basic_tab = BasicConfigTab(driver, base_url=self.base_url)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.wait_for_tab("basic")
            trainer_page.wait_for_htmx()

            # Change a regular form field
            basic_tab.set_output_dir("/new/output/path")

            time.sleep(0.2)

            # Verify formDirty is true
            dirty_state = driver.execute_script(
                "const store = window.Alpine?.store?.('trainer');" "return store ? store.formDirty : null;"
            )
            self.assertTrue(dirty_state, "formDirty should be true after main form change")

        self.for_each_browser("test_main_form_still_enables_save", scenario)


class EasyModeOptimizerSyncTestCase(_TrainerPageMixin, WebUITestCase):
    """Test that Easy Mode optimizer controls reflect full form values."""

    MAX_BROWSERS = 1

    def test_easy_mode_optimizer_syncs_from_full_form(self) -> None:
        self.with_sample_environment()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_training_tab()
            trainer_page.wait_for_tab("training")
            trainer_page.wait_for_htmx()

            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script(
                    "return document.querySelector('.ez-mode-form select[x-model=\"optimizer\"]') !== null;"
                )
            )

            def get_optimizer_values(active_driver):
                return active_driver.execute_script(
                    "const ez = document.querySelector('.ez-mode-form select[x-model=\"optimizer\"]');"
                    "const full = document.getElementById('optimizer');"
                    "return { ez: ez ? ez.value : null, full: full ? full.value : null };"
                )

            WebDriverWait(driver, 10).until(lambda d: get_optimizer_values(d)["full"])

            WebDriverWait(driver, 10).until(lambda d: get_optimizer_values(d)["ez"] == get_optimizer_values(d)["full"])

            new_value = driver.execute_script(
                """
                const fullSelect = document.getElementById('optimizer');
                if (!fullSelect || !fullSelect.options || fullSelect.options.length === 0) {
                    return null;
                }
                const options = Array.from(fullSelect.options);
                const current = fullSelect.value;
                const next = options.find(opt => opt.value && opt.value !== current) || options[0];
                fullSelect.value = next.value;
                fullSelect.dispatchEvent(new Event('change', { bubbles: true }));
                fullSelect.dispatchEvent(new Event('input', { bubbles: true }));
                return next.value;
                """
            )
            self.assertTrue(new_value, "Expected to find optimizer options in full form.")

            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script(
                    "const ez = document.querySelector('.ez-mode-form select[x-model=\"optimizer\"]');"
                    "return ez ? ez.value : null;"
                )
                == new_value
            )

        self.for_each_browser("test_easy_mode_optimizer_syncs_from_full_form", scenario)

    def test_easy_mode_max_grad_norm_uses_full_form_default(self) -> None:
        self.with_sample_environment()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_training_tab()
            trainer_page.wait_for_tab("training")
            trainer_page.wait_for_htmx()

            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script(
                    "return document.querySelector('.ez-mode-form input[x-model\\\\.number=\"max_grad_norm\"]') !== null;"
                )
            )

            def get_grad_norm_values(active_driver):
                return active_driver.execute_script(
                    """
                    const ez = document.querySelector('.ez-mode-form input[x-model\\\\.number="max_grad_norm"]');
                    const full = document.getElementById('max_grad_norm');
                    return { ez: ez ? ez.value : null, full: full ? full.value : null };
                    """
                )

            WebDriverWait(driver, 10).until(lambda d: get_grad_norm_values(d)["full"])
            WebDriverWait(driver, 10).until(lambda d: get_grad_norm_values(d)["ez"])

            values = get_grad_norm_values(driver)
            self.assertEqual(float(values["full"]), 2.0)
            self.assertEqual(float(values["ez"]), 2.0)

        self.for_each_browser("test_easy_mode_max_grad_norm_uses_full_form_default", scenario)

    def test_easy_mode_optimizer_preset_selection_updates_from_full_form_batch_size(self) -> None:
        self.with_sample_environment()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_training_tab()
            trainer_page.wait_for_tab("training")
            trainer_page.wait_for_htmx()

            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script(
                    """
                    return Array.from(document.querySelectorAll('.ez-mode-form .optimizer-preset-card'))
                        .some(card => card.textContent.includes('Moderate'));
                    """
                )
            )

            driver.execute_script(
                """
                const moderateCard = Array.from(document.querySelectorAll('.ez-mode-form .optimizer-preset-card'))
                    .find(card => card.textContent.includes('Moderate'));
                moderateCard.click();
                """
            )

            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script(
                    """
                    const component = window.Alpine?.$data(document.getElementById('training-tab-content'));
                    return component?.selectedOptimizerPreset === 'moderate';
                    """
                )
            )

            driver.execute_script(
                """
                const batchSizeInput = document.getElementById('train_batch_size');
                batchSizeInput.value = '3';
                batchSizeInput.dispatchEvent(new Event('input', { bubbles: true }));
                batchSizeInput.dispatchEvent(new Event('change', { bubbles: true }));
                """
            )

            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script(
                    """
                    const component = window.Alpine?.$data(document.getElementById('training-tab-content'));
                    const selectedCards = document.querySelectorAll('.ez-mode-form .optimizer-preset-card.selected');
                    return component?.train_batch_size === 3
                        && component?.selectedOptimizerPreset === null
                        && selectedCards.length === 0;
                    """
                )
            )

        self.for_each_browser(
            "test_easy_mode_optimizer_preset_selection_updates_from_full_form_batch_size",
            scenario,
        )

    def test_full_form_optimizer_presets_button_applies_preset(self) -> None:
        self.with_sample_environment()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.switch_to_training_tab()
            trainer_page.wait_for_tab("training")
            trainer_page.wait_for_htmx()

            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script("return document.querySelector('.ez-mode-footer button') !== null;")
            )

            driver.execute_script(
                """
                const switchButton = Array.from(document.querySelectorAll('.ez-mode-footer button'))
                    .find(button => button.textContent.includes('Switch to Full Form'));
                if (switchButton) {
                    switchButton.click();
                }
                """
            )

            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script(
                    "return document.querySelector('#section-optimizer_config .optimizer-presets-btn') !== null;"
                )
            )

            driver.execute_script("document.querySelector('#section-optimizer_config .optimizer-presets-btn').click();")

            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script(
                    """
                    return Array.from(document.querySelectorAll('.optimizer-presets-modal .optimizer-preset-card'))
                        .some(card => card.textContent.includes('Moderate'));
                    """
                )
            )

            driver.execute_script(
                """
                const moderateCard = Array.from(document.querySelectorAll('.optimizer-presets-modal .optimizer-preset-card'))
                    .find(card => card.textContent.includes('Moderate'));
                moderateCard.click();
                document.querySelector('.optimizer-presets-modal .modal-footer .btn-primary').click();
                """
            )

            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script("return document.getElementById('learning_rate')?.value === '0.0001';")
            )

            values = driver.execute_script(
                """
                const store = window.Alpine?.store?.('trainer');
                return {
                    learningRate: document.getElementById('learning_rate')?.value,
                    optimizer: document.getElementById('optimizer')?.value,
                    trainBatchSize: store?.activeEnvironmentConfig?.['--train_batch_size'],
                    gradAccum: store?.activeEnvironmentConfig?.['--gradient_accumulation_steps'],
                    dirty: store?.formDirty
                };
                """
            )

            self.assertEqual(values["learningRate"], "0.0001")
            self.assertEqual(values["optimizer"], "adamw_bf16")
            self.assertEqual(values["trainBatchSize"], 2)
            self.assertEqual(values["gradAccum"], 1)
            self.assertTrue(values["dirty"])

        self.for_each_browser("test_full_form_optimizer_presets_button_applies_preset", scenario)


class SaveAsNewConfigurationTestCase(_TrainerPageMixin, WebUITestCase):
    """Regression coverage for the top-bar "Save As..." config cloning flow.

    Previously Save As captured only the inputs materialized in the DOM, so any
    field on an unvisited tab was dropped and the new config came back as mostly
    defaults. It must now clone the complete loaded config (including a live
    edit) and repoint name-derived identity fields to the new name.
    """

    MAX_BROWSERS = 1

    def _seed_source_config(self) -> None:
        env_dir = self.config_dir / "rank32-src"
        env_dir.mkdir(parents=True, exist_ok=True)
        config_payload = {
            "--model_family": "flux",
            "--model_type": "lora",
            "--model_flavour": "libreflux",
            "--pretrained_model_name_or_path": "jimmycarter/LibreFlux-SimpleTuner",
            "--lora_rank": "32",
            "--output_dir": "output/rank32-src",
            "--tracker_run_name": "rank32-src-run",
            "--data_backend_config": str(env_dir / "multidatabackend.json"),
            "--job_id": "rank32-src",
            "--report_to": "none",
        }
        (env_dir / "config.json").write_text(json.dumps(config_payload), encoding="utf-8")
        (env_dir / "multidatabackend.json").write_text("[]", encoding="utf-8")
        self.seed_defaults(active_config="rank32-src", output_dir="output/rank32-src")

    def test_save_as_preserves_config_and_repoints_identity(self) -> None:
        self._seed_source_config()

        def scenario(driver, _browser):
            trainer_page = self._trainer_page(driver)

            trainer_page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            trainer_page.wait_for_tab("basic")

            # Confirm the source config loaded before we edit it.
            trainer_page.switch_to_model_tab()
            trainer_page.wait_for_tab("model")
            WebDriverWait(driver, 10).until(
                lambda d: d.find_element(By.ID, "lora_rank").get_attribute("value") in ("32", "32.0"),
                message="lora_rank did not populate from the loaded config",
            )

            # The user's scenario: bump rank 32 -> 64 in the form.
            driver.execute_script(
                "const el = document.getElementById('lora_rank');"
                "el.value = arguments[0];"
                "el.dispatchEvent(new Event('input', { bubbles: true }));"
                "el.dispatchEvent(new Event('change', { bubbles: true }));",
                "64",
            )

            # Trigger Save As through the real header dropdown. window.prompt is
            # overridden because Selenium cannot interact with the native dialog. The
            # ".json" suffix exercises name sanitization: the backend strips it, so the
            # UI must switch to the sanitized "rank64-clone", not "rank64-clone.json".
            driver.execute_script("window.prompt = function () { return 'rank64-clone.json'; };")
            toggle = WebDriverWait(driver, 10).until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, ".config-selector__toggle-wrapper button")),
                message="config selector toggle not clickable",
            )
            toggle.click()
            save_as = WebDriverWait(driver, 10).until(
                EC.element_to_be_clickable(
                    (By.XPATH, "//div[contains(@class, 'config-selector')]//a[contains(normalize-space(.), 'Save As')]")
                ),
                message="Save As menu item not clickable",
            )
            save_as.click()

            def _config_created(_driver):
                response = requests.get(f"{self.base_url}/api/configs/rank64-clone", timeout=5)
                return response if response.status_code == 200 else False

            config_response = WebDriverWait(driver, 10).until(
                _config_created,
                message="Save As did not create the new configuration",
            )
            body = config_response.json().get("config") or {}

            WebDriverWait(driver, 10).until(
                lambda d: d.execute_script("return Alpine.store('trainer').activeEnvironment") == "rank64-clone",
                message="Save As did not activate the new configuration",
            )

            # Live edit captured.
            self.assertIn(body.get("--lora_rank"), ("64", "64.0"))
            # Untouched fields preserved (would be absent/default under the old bug).
            self.assertEqual(body.get("--model_flavour"), "libreflux")
            self.assertEqual(
                body.get("--pretrained_model_name_or_path"),
                "jimmycarter/LibreFlux-SimpleTuner",
            )
            # Identity fields repointed to the new name, not the source's.
            output_dir = body.get("--output_dir") or ""
            self.assertIn("rank64-clone", output_dir)
            self.assertNotIn("rank32-src", output_dir)
            tracker_run = body.get("--tracker_run_name") or ""
            self.assertIn("rank64-clone", tracker_run)
            self.assertNotIn("rank32-src", tracker_run)

            # The original config is untouched.
            source_response = requests.get(f"{self.base_url}/api/configs/rank32-src", timeout=5)
            source_response.raise_for_status()
            source_body = source_response.json().get("config") or {}
            self.assertIn(source_body.get("--lora_rank"), ("32", "32.0"))
            self.assertEqual(source_body.get("--output_dir"), "output/rank32-src")

        self.for_each_browser("test_save_as_preserves_config_and_repoints_identity", scenario)


class FailedLocalJobContinueTestCase(_TrainerPageMixin, WebUITestCase):
    MAX_BROWSERS = 1

    def _continue_scenario(self, driver, *, missing_config=False, config_load_failure=False):
        driver.get(f"{self.base_url}/web/trainer#job_queue")
        self.dismiss_onboarding(driver)
        WebDriverWait(driver, 15).until(
            lambda d: d.execute_script(
                "const el = document.getElementById('job-queue-tab-content'); return el && Alpine.$data(el).loaded"
            )
        )
        driver.execute_script(
            """
            window.__continueRequests = [];
            window.__configLoadFailures = 0;
            if (arguments[1]) {
                const originalFetch = window.fetch;
                window.fetch = (url, options) => {
                    if (new URL(url, window.location.origin).pathname === '/api/configs/test-config') {
                        window.__configLoadFailures++;
                        return Promise.resolve(new Response('{}', {status: 500}));
                    }
                    return originalFetch(url, options);
                };
            }
            document.body.addEventListener('htmx:beforeRequest', event => {
                if (event.detail.requestConfig.path === '/api/training/start') {
                    window.__continueRequests.push({
                        environment: Alpine.store('trainer').activeEnvironment,
                        parameters: {...event.detail.requestConfig.parameters},
                    });
                    event.preventDefault();
                }
            });
            const comp = Alpine.$data(document.querySelector('#job-queue-tab-content'));
            comp.stopPolling();
            comp.jobs = [{job_id: 'failed-job', job_type: 'local', provider: 'local',
                status: 'failed', config_name: arguments[0], created_at: new Date().toISOString(),
                metadata: {env_name: arguments[0], runtime_config: {
                    '--tracker_project_name': 'portraits', '--tracker_run_name': 'shared-run'
                }}}];
            comp.selectedId = null;
            window.__selectedJobs = 0;
            comp.selectJob = () => { window.__selectedJobs++; };
            """,
            "missing-config" if missing_config else "test-config",
            config_load_failure,
        )
        button = WebDriverWait(driver, 15).until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".job-continue-btn")))
        name = driver.find_element(By.CSS_SELECTOR, ".job-name")
        self.assertEqual(name.text, "portraits / shared-run")
        self.assertEqual(name.get_attribute("title"), "portraits / shared-run")
        driver.execute_script("Alpine.$data(document.querySelector('#job-queue-tab-content')).jobSearchQuery = 'PORTRAITS';")
        self.assertEqual(len(driver.find_elements(By.CSS_SELECTOR, ".job-continue-btn")), 1)
        self.dismiss_onboarding(driver)
        driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", button)
        if missing_config:
            button.send_keys(Keys.ENTER)
        else:
            button.click()
        if config_load_failure:
            WebDriverWait(driver, 15).until(
                lambda d: d.execute_script(
                    "return window.__configLoadFailures > 0 && Alpine.store('trainer').continuingJob === null;"
                )
            )
            self.assertEqual(driver.execute_script("return window.__continueRequests"), [])
            self.assertEqual(driver.execute_script("return Alpine.store('trainer').activeEnvironment"), "test-config")
            self.assertIsNone(driver.execute_script("return Alpine.store('trainer').activeEnvironmentConfig"))
            self.assertFalse(driver.find_element(By.CSS_SELECTOR, ".job-continue-btn").get_property("disabled"))
        elif missing_config:
            WebDriverWait(driver, 15).until(
                lambda d: not d.find_element(By.CSS_SELECTOR, ".job-continue-btn").get_property("disabled")
            )
            self.assertEqual(driver.execute_script("return window.__continueRequests"), [])
            self.assertEqual(driver.execute_script("return Alpine.store('trainer').activeEnvironment"), "default")
        else:
            WebDriverWait(driver, 20).until(lambda d: d.execute_script("return window.__continueRequests.length === 1"))
            request = driver.execute_script("return window.__continueRequests[0]")
            self.assertEqual(request["environment"], "test-config")
            self.assertEqual(request["parameters"]["--resume_from_checkpoint"], "checkpoint-100")
            self.assertEqual(driver.execute_script("return Alpine.store('trainer').activeTab"), "basic")
        self.assertEqual(driver.execute_script("return window.__selectedJobs"), 0)

    def test_continue_selects_failed_job_config_and_uses_run_flow(self):
        self.with_sample_environment()
        config_path = self.config_dir / "test-config" / "config.json"
        config = json.loads(config_path.read_text())
        config["--resume_from_checkpoint"] = "checkpoint-100"
        config_path.write_text(json.dumps(config))
        self.seed_defaults(active_config="default")
        self.for_each_browser("continue_failed_local_job", lambda driver, _: self._continue_scenario(driver))

    def test_continue_does_not_run_when_config_activation_fails(self):
        self.seed_defaults(active_config="default")
        self.for_each_browser(
            "continue_missing_config", lambda driver, _: self._continue_scenario(driver, missing_config=True)
        )

    def test_continue_does_not_run_when_activated_config_cannot_be_loaded(self):
        self.with_sample_environment()
        self.seed_defaults(active_config="default")
        self.for_each_browser(
            "continue_config_load_failure",
            lambda driver, _: self._continue_scenario(driver, config_load_failure=True),
        )


if __name__ == "__main__":
    unittest.main()


class EnvironmentInventoryTestCase(WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    MAX_BROWSERS = 1

    def setUp(self):
        super().setUp()
        self.with_sample_environment()
        self.sample = self.config_dir / "adapter-test"
        self.sample.mkdir(exist_ok=True)
        (self.sample / "config.json").write_text(
            json.dumps(
                {
                    "model_family": "flux",
                    "model_type": "lora",
                    "lora_type": "lycoris",
                    "lycoris_config": "adapter-test/lycoris_config.json",
                    "data_backend_config": "adapter-test/multidatabackend.json",
                }
            )
        )
        (self.sample / "lycoris_config.json").write_text(
            json.dumps({"algo": "lora", "multiplier": 1, "linear_dim": 8, "linear_alpha": 8})
        )
        (self.sample / "multidatabackend.json.bak").write_text("[]")

    def open_inventory(self, driver):
        driver.set_window_size(1242, 1100)
        driver.get(self.base_url + "/health")
        driver.execute_script(
            """
            localStorage.setItem('st_environments_hints', JSON.stringify({hero_dismissed:true, default_env_dismissed:true}));
            """
        )
        driver.get(self.base_url + "/web/trainer#environments")
        wait = WebDriverWait(driver, 15)
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".env-item")))
        self.dismiss_onboarding(driver)
        if "collapsed" not in driver.find_element(By.CSS_SELECTOR, ".event-dock").get_attribute("class").split():
            driver.find_element(By.CSS_SELECTOR, '[aria-label="Toggle events panel"]').click()
        return wait

    def test_setup_checks_and_selection_in_both_layouts(self):
        def scenario(driver, _):
            wait = self.open_inventory(driver)
            panel = driver.find_element(By.ID, "environment-panel-configs")
            self.assertLessEqual(panel.get_property("scrollWidth"), panel.get_property("clientWidth"))
            self.assertEqual(len(panel.find_elements(By.CSS_SELECTOR, '[aria-label="Select default"]')), 1)
            entry = panel.find_element(By.CSS_SELECTOR, ".env-item:has([aria-label='Select adapter-test'])")
            toggle = entry.find_element(By.CLASS_NAME, "env-disclosure")
            self.assertIn("Dataloader not found", entry.text)
            self.assertIn("LyCORIS linked", entry.text)
            self.assertNotIn(
                "LyCORIS", panel.find_element(By.CSS_SELECTOR, ".env-item:has([aria-label='Select default'])").text
            )
            entry.find_element(By.TAG_NAME, "strong").click()
            wait.until(lambda _: "Create dataloader" in entry.text)
            self.assertIn("adapter-test/multidatabackend.json", entry.text)
            self.assertNotIn("Copy JSON", entry.text)
            entry.find_element(By.CLASS_NAME, "env-checkbox").click()
            self.assertEqual(toggle.get_attribute("aria-expanded"), "true")
            entry.find_element(By.CSS_SELECTOR, '[title="Rename"]').click()
            wait.until(EC.alert_is_present()).dismiss()
            self.assertEqual(toggle.get_attribute("aria-expanded"), "true")
            panel.find_element(By.CSS_SELECTOR, '[title="Card view"]').click()
            self.assertTrue(entry.find_element(By.CLASS_NAME, "env-checkbox").is_selected())
            entry.find_element(By.XPATH, ".//button[normalize-space()='Edit LyCORIS']").click()
            modal = (By.CLASS_NAME, "lycoris-modal-backdrop")
            wait.until(EC.visibility_of_element_located(modal))
            driver.switch_to.active_element.send_keys(Keys.ESCAPE)
            wait.until(EC.invisibility_of_element_located(modal))
            toggle.send_keys(Keys.ENTER)
            wait.until(lambda _: toggle.get_attribute("aria-expanded") == "false")
            panel.find_element(By.CSS_SELECTOR, '[title="List view"]').click()
            panel.find_element(By.CSS_SELECTOR, ".env-search input").send_keys("adapter-test")
            wait.until(lambda _: len(panel.find_elements(By.CLASS_NAME, "env-item")) == 1)
            select_all = panel.find_element(By.CSS_SELECTOR, ".env-select-all input")
            self.assertFalse(select_all.is_selected())
            select_all.click()
            wait.until(lambda _: "1 selected" in panel.text)
            for width in (1040, 390):
                driver.set_window_size(width, 980)
                self.assertLessEqual(panel.get_property("scrollWidth"), panel.get_property("clientWidth"))
                self.assertTrue(entry.find_element(By.CSS_SELECTOR, '[title="Delete"]').is_displayed())

        self.for_each_browser("environment_inventory", scenario)

    def test_link_webhook_in_details_and_return_from_the_webhook_library(self):
        hooks = self.config_dir / "webhooks"
        hooks.mkdir(exist_ok=True)
        (hooks / "notify.json").write_text(json.dumps({"webhook_type": "raw"}))

        def scenario(driver, _):
            wait = self.open_inventory(driver)
            disclosure = (By.CSS_SELECTOR, '[aria-label="Setup checks for adapter-test"]')
            driver.find_element(*disclosure).click()
            picker = (By.CSS_SELECTOR, ".env-checks select")
            wait.until(lambda d: len(Select(d.find_element(*picker)).options) == 2)
            Select(driver.find_element(*picker)).select_by_visible_text("notify")
            wait.until(lambda d: d.find_element(*picker).is_enabled())
            driver.find_element(By.XPATH, "//button[normalize-space()='Webhook']").click()
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, '[title="Test Webhook"]')))
            driver.find_element(By.XPATH, "//div[contains(@class,'env-types')]/button[normalize-space()='Model']").click()
            wait.until(EC.element_to_be_clickable(disclosure)).click()
            wait.until(lambda d: Select(d.find_element(*picker)).first_selected_option.text == "notify")
            self.assertEqual(driver.find_element(*disclosure).get_attribute("aria-expanded"), "true")

        self.for_each_browser("environment_link_webhook", scenario)

    def test_create_dataloader_refreshes_checks_and_opens_the_right_environment(self):
        def scenario(driver, _):
            wait = self.open_inventory(driver)
            driver.find_element(By.CSS_SELECTOR, '[aria-label="Setup checks for adapter-test"]').send_keys(Keys.SPACE)
            create = (By.XPATH, "//button[normalize-space()='Create dataloader']")
            wait.until(EC.element_to_be_clickable(create)).click()
            modal = (By.CSS_SELECTOR, '[x-show="dataloaderModal.open"]')
            wait.until(EC.visibility_of_element_located(modal)).find_element(
                By.CSS_SELECTOR, "button[type='submit']"
            ).click()
            wait.until(EC.invisibility_of_element_located(modal))
            checks = wait.until(EC.visibility_of_element_located((By.CLASS_NAME, "env-checks")))
            wait.until(lambda _: "Copy JSON" in checks.text and "datasets" in checks.text)
            self.assertIn("Dataloader linked", checks.text)
            self.assertNotIn("Create dataloader", checks.text)
            self.assertTrue((self.sample / "multidatabackend.json").is_file())
            goto = checks.find_element(By.XPATH, ".//button[normalize-space()='Switch & open Dataset']")
            driver.execute_script("Alpine.store('trainer').hasUnsavedChanges = true")
            goto.click()
            wait.until(EC.alert_is_present()).dismiss()
            self.assertEqual(driver.execute_script("return Alpine.store('trainer').activeEnvironment"), "test-config")
            goto.click()
            wait.until(EC.alert_is_present()).accept()
            wait.until(EC.visibility_of_element_located((By.ID, "datasets-tab-content")))
            self.assertEqual(driver.execute_script("return Alpine.store('trainer').activeEnvironment"), "adapter-test")

        self.for_each_browser("environment_dataset_handoff", scenario)


class EnvironmentExampleFilterTestCase(_TrainerPageMixin, WebUITestCase):
    MAX_BROWSERS = 1

    @staticmethod
    def _select(driver, form, field):
        return Select(driver.find_element(By.CSS_SELECTOR, f"{form} select[x-model='newEnvironment.{field}']"))

    def _exercise_filter(self, driver, form):
        family = lambda: self._select(driver, form, "model_family")
        examples = lambda: self._select(driver, form, "example")
        WebDriverWait(driver, 20).until(lambda _: len(family().options) > 1 and len(examples().options) > 1)
        if examples().first_selected_option.get_attribute("value"):
            examples().select_by_value("")
        for selected_family in ("flux3_image", "moss_image"):
            family().select_by_value(selected_family)
            WebDriverWait(driver, 10).until(
                lambda _: len(examples().options) > 1
                and all(opt.get_attribute("value").startswith(selected_family + "/") for opt in examples().options[1:])
            )
            self.assertEqual(examples().first_selected_option.get_attribute("value"), "")
            name = next(opt.get_attribute("value") for opt in examples().options if "/48g/" in opt.get_attribute("value"))
            examples().select_by_value(name)
            flavour = lambda: self._select(driver, form, "model_flavour")
            WebDriverWait(driver, 10).until(lambda _: not flavour()._el.is_enabled())
            self.assertTrue(family()._el.is_enabled())
            state = driver.execute_script("return Alpine.$data(document.querySelector(arguments[0])).buildPayload();", form)
            self.assertEqual(state["example"], name)
            self.assertEqual(state["model_family"], selected_family)
            self.assertEqual(state["model_flavour"], name.split("/")[1])
        family().select_by_value("flux3_image")
        WebDriverWait(driver, 10).until(lambda _: examples().first_selected_option.get_attribute("value") == "")
        self.assertTrue(self._select(driver, form, "model_flavour")._el.is_enabled())
        state = driver.execute_script(
            "const c = Alpine.$data(document.querySelector(arguments[0]));"
            "return {locked: c.exampleLocked, hasDataset: c.exampleHasDataloader, keepDataset: c.keepExampleDataloader};",
            form,
        )
        self.assertEqual(state, {"locked": False, "hasDataset": False, "keepDataset": False})

    def test_environment_modal_filters_examples_by_family(self):
        self.with_sample_environment()

        def scenario(driver, _browser):
            page = self._trainer_page(driver)
            driver.get(self.base_url + "/web/trainer")
            page.wait_for_tab("basic")
            self.dismiss_onboarding(driver)
            page.switch_to_environments_tab()
            driver.execute_script("Alpine.$data(document.querySelector('#environments-tab-content')).dismissHeroCTA();")
            button = WebDriverWait(driver, 15).until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, "button[aria-label='Create Environment']"))
            )
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", button)
            button.click()
            form = "[x-ref='createEnvironmentForm']"
            WebDriverWait(driver, 10).until(EC.visibility_of_element_located((By.CSS_SELECTOR, form)))
            driver.find_element(By.CSS_SELECTOR, f'{form} input[placeholder="my-environment"]').send_keys("filtered-modal")
            self._exercise_filter(driver, form)

        self.for_each_browser("environment_example_filter", scenario)

    def test_onboarding_filters_examples_and_bootstraps_nested_preset(self):
        self.with_sample_environment()

        def scenario(driver, _browser):
            driver.get(self.base_url + "/web/trainer")
            self._trainer_page(driver).wait_for_tab("basic")
            driver.execute_script(
                "const store = Alpine.store('trainer');"
                "store.activeOnboardingStep = {id: 'environment', input_type: 'environment', title: 'Create Environment'};"
                "store.overlayVisible = true;"
            )
            form = "[x-ref='onboardingEnvironmentForm']"
            WebDriverWait(driver, 20).until(EC.visibility_of_element_located((By.CSS_SELECTOR, form)))
            preset = "flux3_image/klein/24g/peft-lora"
            result = driver.execute_async_script(
                "const done = arguments[arguments.length - 1];"
                'Alpine.$data(document.querySelector(arguments[0])).prepareForDisplay({name: "filtered-onboarding", example: arguments[1]})'
                ".then(() => done(true)).catch(e => done(String(e)));",
                form,
                preset,
            )
            self.assertIs(result, True)
            self.assertEqual(
                self._select(driver, form, "model_family").first_selected_option.get_attribute("value"), "flux3_image"
            )
            self.assertEqual(self._select(driver, form, "example").first_selected_option.get_attribute("value"), preset)
            self._exercise_filter(driver, form)

        self.for_each_browser("onboarding_example_filter", scenario)


class NotificationAgentsFlowTestCase(WebUITestCase):
    BROWSERS = ("chrome",)
    SERVER_MODE = ServerMode.UNIFIED

    def _reset_browser_state(self, driver):
        super()._reset_browser_state(driver)
        # Web Storage belongs to the trainer origin, including the current chat and Easy Mode.
        driver.get(f"{self.base_url}/health")
        driver.execute_script("sessionStorage.clear(); localStorage.clear();")

    def _prepare_browser_state(self):
        from simpletuner.simpletuner_sdk.server.routes.webui_state import _CORE_STEP_DEFINITIONS, _OPTIONAL_STEPS

        steps = {
            step.id: {"completed_version": step.version} for step in (*_CORE_STEP_DEFINITIONS, *_OPTIONAL_STEPS.values())
        }
        (self.state_dir / "onboarding.json").write_text(json.dumps({"steps": steps}), encoding="utf-8")

    def test_configuration_templates_and_manual_run(self):
        """Test the browser wiring with a fixture that never executes an agent CLI."""
        self._prepare_browser_state()

        def scenario(driver, _):
            script = driver.execute_cdp_cmd(
                "Page.addScriptToEvaluateOnNewDocument",
                {
                    "source": """
                    localStorage.setItem('eventDockCollapsed', 'true');
                    const realFetch = window.fetch.bind(window);
                    const initialAgents = {
                        config: {
                            enabled: false, backend: 'codex', model: '', instruction_dirs: '',
                            binary: '', arguments: '', api_url: '', log_retention_jobs: 20,
                            install: {
                                kind: 'installed package', package_path: '/example/site-packages/simpletuner',
                                workspace: '/example/agent-workspace',
                            },
                            events: ['job.failed'], variables: ['job_id'], installed: {codex: true, claude: false},
                        },
                        templates: [{
                            id: 'job-repair', name: 'Repair training', prompt: 'Inspect {job_id}',
                            builtin: true, enabled: false, events: ['job.failed'], threshold: 2,
                        }],
                        runs: [],
                    };
                    window.fetch = async (input, options = {}) => {
                        const url = new URL(input.url || input, window.location.href);
                        const path = url.pathname;
                        if (!path.startsWith('/api/agents/')) return realFetch(input, options);
                        const store = JSON.parse(sessionStorage.getItem('agentsTest') || 'null') || initialAgents;
                        const method = options.method || 'GET';
                        const body = options.body ? JSON.parse(options.body) : null;
                        const [, , , resource, id, action] = path.split('/');
                        let result;
                        if (resource === 'ollama') {
                            if (!sessionStorage.ollamaModels) return Response.json({ detail: 'Start Ollama.' }, { status: 503 });
                            return Response.json({ models: JSON.parse(sessionStorage.ollamaModels) });
                        } else if (resource === 'config') {
                            if (method === 'PUT') Object.assign(store.config, body);
                            result = {...store.config, context_window_tokens: store.config.model === 'fixture-coder' ? 16000 : null, backend_ready: store.config.enabled, launcher: {visible:true, destination:'floating', backend_ready:store.config.enabled}};
                        } else if (resource === 'launcher') {
                            result = {visible: true, destination: 'floating', backend_ready: store.config.enabled};
                        } else if (resource === 'interact') {
                            if (method === 'POST') {
                                (store.chatRequests ||= []).push(body);
                                (store.messages ||= []).push({role: 'user', content: body.message}, {role: 'assistant', content: 'Look for learning rate.'});
                                store.chatTemplate ||= body.template_id;
                                result = {session_id: 'conversation', reply: 'Look for learning rate.', action: {type: 'parameter_search', query: 'learning rate'}};
                            } else result = id ? {messages: store.messages, template_id: store.chatTemplate} : {backend: store.config.backend, templates: store.templates};
                        } else if (resource === 'templates') {
                            if (method === 'PATCH') {
                                const template = store.templates.find(t => t.id === id);
                                Object.assign(template, body);
                                sessionStorage.setItem('agentsTest', JSON.stringify(store));
                                return Response.json(template);
                            }
                            if (method === 'POST') store.templates.push({ ...body, id: 'new' });
                            if (method === 'PUT') {
                                Object.assign(store.templates.find(template => template.id === id), body);
                            }
                            if (method === 'DELETE') store.templates = store.templates.filter(template => template.id !== id);
                            result = { templates: store.templates };
                        } else if (resource === 'training-jobs') {
                            result = {jobs: [
                                {job_id: 'test-job-2', status: 'completed', created_at: '2026-01-02T00:00:00Z'},
                                {job_id: 'test-job-1', status: 'failed', created_at: '2026-01-01T00:00:00Z'},
                            ]};
                        } else if (resource === 'runs') {
                            if (action === 'log') {
                                if (sessionStorage.agentLogState) {
                                    const expired = sessionStorage.agentLogState === 'expired';
                                    return Response.json({
                                        status: expired ? 'completed' : 'running',
                                        retention: expired ? 'expired' : 'retained', text: '', cursor: 0, has_more: false,
                                    });
                                }
                                const after = url.searchParams.get('after');
                                const event = JSON.stringify({
                                    type: 'item.completed',
                                    item: {type: 'agent_message', text: JSON.stringify({
                                        status: 'success', summary: 'Fixture assistant message\\nSecond line',
                                        last_context: 'Fixture handoff',
                                    })},
                                });
                                const command = {
                                    id: 'cmd-1', type: 'command_execution',
                                    command: 'git status -- ' + 'nested/'.repeat(24) + 'file.py\\ngit diff --stat',
                                };
                                const started = JSON.stringify({type: 'item.started', item: command});
                                const completed = JSON.stringify({
                                    type: 'item.completed',
                                    item: {...command, aggregated_output: '<b>Clean</b>\\n', exit_code: 0},
                                });
                                const silent = JSON.stringify({
                                    type: 'item.completed',
                                    item: {...command, id: 'cmd-2', command: 'git diff --quiet', aggregated_output: '', exit_code: 1},
                                });
                                return Response.json(after === '0' ? {
                                    status: 'completed', retention: 'retained',
                                    text: [event, started, completed, silent, '{"type":'].join('\\n'),
                                    cursor: 1, has_more: true, starts_mid_line: false,
                                } : {
                                    status: 'completed', retention: 'retained',
                                    text: '"continuation"}\\n<script>literal log output</script>', cursor: 2, has_more: false, starts_mid_line: true,
                                });
                            }
                            if (body?.job_id === 'unknown') return Response.json({ detail: 'Training job not found' }, { status: 404 });
                            const scope = url.searchParams.has('archived') ? 'archived' : 'current';
                            const visibleRuns = () => store.runs.filter(run => (run.history_state || 'current') === scope);
                            const history = () => {
                                const all = visibleRuns();
                                const size = Number(url.searchParams.get('page_size') || 100);
                                const start = Number(url.searchParams.get('page') || 0) * size;
                                return {
                                    runs: all.slice(start, start + size), has_more: all.length > start + size,
                                    has_completed: all.some(run => run.status === 'completed'),
                                    can_clear_history: all.some(run => ['completed', 'failed'].includes(run.status)),
                                };
                            };
                            if (['archive-completed', 'clear-completed', 'clear-history'].includes(id) && method === 'POST') {
                                const state = id === 'archive-completed' ? 'archived' : 'cleared';
                                const selected = url.searchParams.get('run_id');
                                const statuses = id === 'clear-history' ? ['completed', 'failed'] : ['completed'];
                                const matches = visibleRuns().filter(run => statuses.includes(run.status) && (!selected || run.id === selected));
                                matches.forEach(run => { run.history_state = state; });
                                result = { ...history(), [state]: matches.length };
                            } else if (method === 'POST') {
                                result = {
                                    ...body, config_name: 'default', id: 'manual-' + (store.runs.length + 1), status: 'completed', event: 'manual',
                                    template_name: store.templates.find(t => t.id === body.template_id).name,
                                    created_at: '2026-01-01T10:00:00Z', output: '<script>literal agent output</script>',
                                    retry_job_id: 'verification-job-2',
                                };
                                store.runs.unshift(result);
                            } else {
                                result = id ? store.runs.find(run => run.id === id) : history();
                            }
                        }
                        sessionStorage.setItem('agentsTest', JSON.stringify(store));
                        return Response.json(result);
                    };
                    """
                },
            )
            try:
                self._exercise_agents(driver)
            finally:
                driver.execute_cdp_cmd("Page.removeScriptToEvaluateOnNewDocument", script)

        self.for_each_browser("notification_agents", scenario)

    def _exercise_agents(self, driver):
        wait = WebDriverWait(driver, 15)
        root = "#agents-tab-content"

        def field(field_id):
            return wait.until(EC.visibility_of_element_located((By.ID, field_id)))

        def click_element(element):
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", element)
            element.click()

        def click_button(text, container="agents-tab-content"):
            locator = (By.XPATH, f"//*[@id='{container}']//button[normalize-space()='{text}']")
            wait.until(lambda d: any(button.is_displayed() and button.is_enabled() for button in d.find_elements(*locator)))
            button = next(
                button for button in driver.find_elements(*locator) if button.is_displayed() and button.is_enabled()
            )
            click_element(button)

        def status(message):
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, f"{root} .alert-success"), message))

        driver.get(f"{self.base_url}/web/trainer?agents=templates#notifications")
        wait.until(EC.url_contains("agents=templates#agents"))
        wait.until(
            EC.visibility_of_element_located((By.XPATH, "//*[@id='agents-tab-content']//h5[text()='Prompt templates']"))
        )
        click_element(driver.find_element(By.CSS_SELECTOR, ".sidebar [data-tab='notifications']"))
        wait.until(EC.visibility_of_element_located((By.ID, "notifications-tab-content")))
        self.assertFalse(driver.find_elements(By.ID, "agents-tab-content"))
        self.assertNotIn("agents=", driver.current_url)
        click_element(driver.find_element(By.CSS_SELECTOR, ".sidebar [data-tab='agents']"))
        wait.until(
            EC.visibility_of_element_located((By.XPATH, "//*[@id='agents-tab-content']//h5[text()='Prompt templates']"))
        )
        click_element(driver.find_element(By.CSS_SELECTOR, f"{root} nav a[href*='agents=configuration']"))
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, f"{root} .hero-cta")))
        self.assertFalse(driver.find_elements(By.ID, "notifications-tab-content"))
        links = driver.find_elements(By.CSS_SELECTOR, f"{root} nav a")
        self.assertEqual([link.text for link in links], ["Interact", "Runs", "Configuration", "Templates"])
        self.assertTrue(all(link.get_attribute("aria-disabled") == "true" for link in links[:2]))
        self.assertNotIn("Instruction directories", driver.find_element(By.CSS_SELECTOR, root).text)
        driver.back()
        wait.until(
            EC.visibility_of_element_located((By.XPATH, "//*[@id='agents-tab-content']//h5[text()='Prompt templates']"))
        )
        driver.forward()
        wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, f"{root} .hero-cta")))
        click_button("Set up an agent")
        driver.execute_cdp_cmd(
            "Emulation.setDeviceMetricsOverride", {"width": 375, "height": 820, "deviceScaleFactor": 1, "mobile": False}
        )
        self.addCleanup(driver.execute_cdp_cmd, "Emulation.clearDeviceMetricsOverride", {})
        picker = Select(field("agent-setup-provider"))
        self.assertTrue(
            driver.execute_script(
                """
            const hero = document.querySelector('#agents-tab-content .hero-cta');
            return hero.scrollWidth <= hero.clientWidth + 1 && hero.getBoundingClientRect().right <= innerWidth + 1;
        """
            )
        )
        picker.select_by_value("claude")
        self.assertFalse(
            driver.find_element(By.XPATH, "//*[@id='agents-tab-content']//button[text()='Continue']").is_enabled()
        )
        click_button("Check again")
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, f"{root} [role=alert]"), "Tool is still missing."))
        picker.select_by_value("ollama")
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, root), "Start Ollama."))
        self.assertFalse(
            driver.find_element(By.XPATH, "//*[@id='agents-tab-content']//button[text()='Continue']").is_enabled()
        )
        driver.execute_script("sessionStorage.ollamaModels = '[]'")
        click_button("Refresh models")
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, root), "No models found"))
        driver.execute_script("sessionStorage.ollamaModels = JSON.stringify(['local-coder', 'another-model'])")
        click_button("Refresh models")
        wait.until(lambda d: len(Select(field("agent-setup-model")).options) == 3)
        Select(field("agent-setup-model")).select_by_value("local-coder")
        click_button("Continue")
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, root), "(local-coder)"))
        click_button("Advanced settings")
        self.assertEqual(Select(field("agents-backend")).first_selected_option.get_attribute("value"), "ollama")
        self.assertEqual(field("agents-model").get_attribute("value"), "local-coder")
        click_button("Easy Mode")
        click_button("Set up an agent")
        picker.select_by_value("codex")
        click_button("Continue")
        click_button("Back")
        click_button("Cancel")
        self.assertFalse(driver.execute_script("return JSON.parse(sessionStorage.agentsTest).config.enabled"))
        click_button("Set up an agent")
        field("agent-setup-model-id").send_keys("fixture-coder")
        click_element(
            driver.find_element(By.CSS_SELECTOR, "#agent-setup-context").find_element(
                By.XPATH, "./ancestor::details/summary"
            )
        )
        field("agent-setup-context").send_keys("8192")
        click_button("Continue")
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, root), "(fixture-coder)"))
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, root), "turn on automatic repairs later"))
        click_button("Enable agents")
        status("Agent settings saved.")
        config = driver.execute_script("return JSON.parse(sessionStorage.agentsTest).config")
        self.assertEqual((config["model"], config["max_context_tokens"]), ("fixture-coder", 8192))
        click_button("Change tool")
        self.assertEqual(field("agent-setup-model-id").get_attribute("value"), "fixture-coder")
        self.assertEqual(field("agent-setup-context").get_attribute("max"), "16000")
        field("agent-setup-context").clear()
        field("agent-setup-context").send_keys("16001")
        self.assertFalse(
            driver.find_element(By.XPATH, "//*[@id='agents-tab-content']//button[text()='Continue']").is_enabled()
        )
        click_button("Cancel")
        driver.execute_cdp_cmd("Emulation.clearDeviceMetricsOverride", {})
        driver.refresh()
        click_element(wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, f"{root} nav a[href*='agents=interact']"))))
        Select(field("agents-chat-template")).select_by_value("job-repair")
        field("agents-chat-message").send_keys("Find the learning rate parameter")
        click_button("Send message")
        wait.until(lambda d: d.find_element(By.ID, "sidebar-search").get_attribute("value") == "learning rate")
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agents-chat-history"), "Look for learning rate."))
        sent = driver.execute_script("return JSON.parse(sessionStorage.agentsTest).chatRequests[0]")
        self.assertEqual(sent["template_id"], "job-repair")
        self.assertTrue(sent["environment"])
        self.assertIs(sent["include_datasets"], True)
        self.assertEqual(set(sent), {"message", "environment", "template_id", "include_datasets"})
        driver.get(f"{self.base_url}/web/trainer#agents")
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agents-chat-history"), "Look for learning rate."))
        self.assertEqual(Select(field("agents-chat-template")).first_selected_option.get_attribute("value"), "job-repair")
        self.assertFalse(field("agents-chat-template").is_enabled())
        consent = driver.find_element(By.CSS_SELECTOR, ".agents-chat input[type=checkbox]")
        self.assertTrue(consent.is_selected())
        click_element(consent)
        driver.execute_cdp_cmd(
            "Emulation.setDeviceMetricsOverride", {"width": 375, "height": 820, "deviceScaleFactor": 1, "mobile": False}
        )
        wait.until(lambda d: d.find_element(By.CSS_SELECTOR, ".sidebar").rect["x"] < 0)
        self.assertTrue(
            driver.execute_script(
                "const c = document.querySelector('.agents-chat'); return c.scrollWidth <= c.clientWidth + 1"
            )
        )
        field("agents-chat-message").send_keys("Tell me more")
        click_button("Send message")
        wait.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, ".agents-chat-message")) == 4)
        sent = driver.execute_script("return JSON.parse(sessionStorage.agentsTest).chatRequests[1]")
        self.assertEqual(sent, {"message": "Tell me more", "session_id": "conversation"})
        wait.until(lambda d: "active" in d.find_element(By.CSS_SELECTOR, ".sidebar").get_attribute("class").split())
        driver.execute_cdp_cmd("Emulation.clearDeviceMetricsOverride", {})
        click_button("New chat")
        self.assertFalse(driver.find_elements(By.CSS_SELECTOR, ".agents-chat-message"))
        click_element(driver.find_element(By.CSS_SELECTOR, f"{root} nav a[href*='agents=configuration']"))
        click_button("Run for a job")
        self.assertEqual(Select(field("agents-run-template")).first_selected_option.get_attribute("value"), "job-repair")
        click_button("Cancel", "agents-manual-run")
        self.assertIn("agents=configuration", driver.current_url)
        click_button("Manage automatic runs")
        switch = field("agent-easy-auto-enable")
        self.assertFalse(switch.is_selected())
        click_element(switch)
        count = field("agent-easy-failures")
        count.clear()
        count.send_keys("3")
        click_button("Save automatic repairs")
        status("Automatic repair settings saved.")
        wait.until(lambda browser: browser.switch_to.active_element.text == "Manage automatic runs")
        driver.refresh()
        click_button("Manage automatic runs")
        self.assertTrue(field("agent-easy-auto-enable").is_selected())
        self.assertEqual(field("agent-easy-failures").get_attribute("value"), "3")
        click_element(field("agent-easy-auto-enable"))
        click_button("Save automatic repairs")
        status("Automatic repair settings saved.")
        click_button("Turn agents off")
        status("Agent settings saved.")
        click_button("Advanced settings")
        driver.refresh()
        field("agents-enabled")
        click_button("Easy Mode")
        click_button("Set up an agent")
        Select(field("agent-setup-provider")).select_by_value("custom")
        click_button("Advanced settings")
        self.assertEqual(Select(field("agents-backend")).first_selected_option.get_attribute("value"), "custom")
        enabled = field("agents-enabled")
        self.assertFalse(enabled.is_selected())
        self.assertIn("/example/agent-workspace", driver.find_element(By.CSS_SELECTOR, root).text)
        click_element(enabled)
        Select(field("agents-backend")).select_by_value("custom")
        field("agents-binary").send_keys("example-agent")
        field("agents-arguments").send_keys("--prompt {template}")
        field("agents-instructions").send_keys("team:local")
        click_button("Save settings")
        status("Agent settings saved.")

        template_link = driver.find_element(By.CSS_SELECTOR, f"{root} nav a[href*='agents=templates']")
        self.assertEqual(template_link.get_dom_attribute("href"), f"{self.base_url}/web/trainer?agents=templates#agents")
        click_element(template_link)
        wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, f"{root} .list-group"), "Triggers off"))
        click_button("New template")
        field("agents-template-name").send_keys("Investigation")
        Select(field("agents-template-type")).select_by_visible_text("Built-in")
        field("agents-template-description").send_keys("Investigate this training run.")
        field("agents-template-prompt").send_keys("Inspect job {job_id}")
        click_element(field("agents-template-enabled"))
        click_element(wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, f"{root} input[value='job.failed']"))))
        field("agents-template-threshold").clear()
        field("agents-template-threshold").send_keys("3")
        click_button("Save template")
        status("Template saved.")

        driver.refresh()
        row = wait.until(
            EC.visibility_of_element_located(
                (By.XPATH, "//*[@id='agents-tab-content']//li[.//strong[text()='Investigation']]")
            )
        )
        self.assertIn("Triggers on", row.text)
        self.assertIn("Built-in", row.text)
        click_element(row.find_element(By.XPATH, ".//button[text()='Edit']"))
        self.assertEqual(field("agents-template-threshold").get_attribute("value"), "3")
        self.assertEqual(field("agents-template-description").get_attribute("value"), "Investigate this training run.")
        Select(field("agents-template-type")).select_by_visible_text("Custom")
        click_button("Save template")
        status("Template saved.")
        wait.until(lambda _: "Custom" in row.text)
        click_element(row.find_element(By.XPATH, ".//button[text()='Run manually']"))
        self.assertIn("agents=templates", driver.current_url)
        self.assertTrue(field("agents-manual-run").is_displayed())

        contents = wait.until(
            EC.element_to_be_clickable(
                (By.XPATH, "//*[@id='agents-tab-content']//summary[normalize-space()='Template contents']")
            )
        )
        self.assertEqual(contents.text, "Template contents")
        click_element(contents)
        self.assertIn("Investigate this training run.", driver.find_element(By.CSS_SELECTOR, root).text)
        self.assertIn("Inspect job {job_id}", driver.find_element(By.CSS_SELECTOR, root).text)
        click_element(contents)
        Select(field("agents-run-job")).select_by_visible_text("default")
        Select(field("agents-run-attempt")).select_by_value("test-job-1")
        click_button("Run agent")
        status("Agent run submitted.")
        timestamp = wait.until(
            EC.visibility_of_element_located((By.CSS_SELECTOR, f"{root} li time[datetime='2026-01-01T10:00:00Z']"))
        )
        self.assertEqual(
            timestamp.text,
            driver.execute_script("return new Date(arguments[0]).toLocaleString()", timestamp.get_dom_attribute("datetime")),
        )
        history_row = timestamp.find_element(By.XPATH, "ancestor::li")
        self.assertIn("default", history_row.text)
        self.assertNotIn("test-job-1", history_row.text)
        self.assertIn("agents=runs", driver.current_url)
        self.assertFalse(driver.find_element(By.ID, "agents-manual-run").is_displayed())
        self.assertEqual(history_row.find_element(By.TAG_NAME, "button").get_attribute("aria-pressed"), "true")
        history = driver.find_element(By.CSS_SELECTOR, f"{root} .agent-run-history")
        reader = driver.find_element(By.CSS_SELECTOR, f"{root} section[aria-labelledby='agents-selected-run']")
        self.assertGreaterEqual(reader.rect["x"], history.rect["x"] + history.rect["width"] - 1)
        self.assertGreater(reader.rect["width"], history.rect["width"])
        run_events = (By.ID, "agents-run-output-events")
        wait.until(EC.text_to_be_present_in_element(run_events, "Fixture assistant message"))
        self.assertIn("Fixture assistant message\nSecond line\nFixture handoff", driver.find_element(*run_events).text)
        self.assertNotIn('"summary":', driver.find_element(*run_events).text)
        events = driver.find_element(*run_events)
        self.assertEqual(events.text.count("ran command: git status"), 1)
        self.assertIn("ran command: git diff --quiet", events.text)
        self.assertIn("Exit 1", events.text)
        self.assertEqual(events.text.count("Show output"), 1)
        self.assertNotIn("command_execution", events.text)
        self.assertNotIn("Clean", events.text)
        toggle = events.find_element(By.CSS_SELECTOR, "button[aria-expanded]")
        for label in ("Show output", "Hide output"):
            wait.until(lambda _: toggle.text == label)
            self.assertLessEqual(toggle.get_property("scrollWidth"), toggle.get_property("clientWidth"))
            self.assertLessEqual(events.get_property("scrollWidth"), events.get_property("clientWidth"))
            click_element(toggle)
            if label == "Show output":
                wait.until(EC.text_to_be_present_in_element(run_events, "<b>Clean</b>"))
        wait.until(lambda _: "Clean" not in events.text)
        click_button("Next page", "agents-run-output")
        wait.until(EC.text_to_be_present_in_element(run_events, "<script>literal log output</script>"))
        click_element(reader.find_element(By.CSS_SELECTOR, "details > summary"))
        detail = reader.find_element(By.TAG_NAME, "dl").text
        self.assertIn("Completed", detail)
        self.assertIn("test-job-1", detail)
        self.assertIn("Verification job ID", detail)
        self.assertIn("verification-job-2", detail)
        self.assertFalse(driver.find_elements(By.CSS_SELECTOR, f"{root} pre script"))
        click_button("View log")
        log = field("agents-session-log")
        log_events = (By.ID, "agents-session-log-events")
        log_output = (By.ID, "agents-session-log-output")
        wait.until(EC.text_to_be_present_in_element(log_events, "Fixture assistant message"))
        self.assertIn("agent_message", driver.find_element(*log_events).text)
        self.assertIn("Fixture assistant message\nSecond line\nFixture handoff", driver.find_element(*log_events).text)
        self.assertNotIn('"summary":', driver.find_element(*log_events).text)
        self.assertIn("ends in the middle of a line", driver.find_element(*log_events).text)
        self.assertEqual(log.get_attribute("aria-labelledby"), "agents-session-log-heading")
        self.assertNotEqual(log.value_of_css_property("background-color"), "rgba(255, 255, 255, 1)")
        close = log.find_element(By.CSS_SELECTOR, "form[method='dialog'] button")
        self.assertTrue(close.is_displayed())
        self.assertEqual(driver.switch_to.active_element, close)
        click_element(log.find_element(By.CSS_SELECTOR, "details summary"))
        self.assertIn('"type": "item.completed"', log.find_element(By.CSS_SELECTOR, "details pre").text)
        click_button("Next page", "agents-session-log")
        wait.until(EC.text_to_be_present_in_element(log_events, "starts in the middle of a line"))
        self.assertIn("<script>literal log output</script>", driver.find_element(*log_events).text)
        self.assertFalse(log.find_elements(By.CSS_SELECTOR, "pre script"))
        click_button("Raw output", "agents-session-log")
        wait.until(EC.visibility_of_element_located(log_output))
        self.assertEqual(
            driver.find_element(*log_output).get_property("textContent"),
            '"continuation"}\n<script>literal log output</script>',
        )
        click_button("Previous page", "agents-session-log")
        wait.until(EC.text_to_be_present_in_element(log_output, '"type":"agent_message"'))
        self.assertIn('"type":"command_execution"', driver.find_element(*log_output).text)
        driver.execute_script("sessionStorage.agentLogState = 'waiting'")
        click_button("Refresh log", "agents-session-log")
        wait.until(EC.text_to_be_present_in_element((By.ID, "agents-session-log"), "Waiting for output."))
        driver.execute_script("sessionStorage.agentLogState = 'expired'")
        click_button("Refresh log", "agents-session-log")
        wait.until(EC.text_to_be_present_in_element((By.ID, "agents-session-log"), "This session log has expired."))
        click_button("Close log", "agents-session-log")
        wait.until(EC.invisibility_of_element_located((By.ID, "agents-session-log")))
        wait.until(lambda d: d.switch_to.active_element.text == "View log")
        click_button("Previous page", "agents-run-output")
        wait.until(
            EC.text_to_be_present_in_element((By.ID, "agents-run-output-saved"), "<script>literal agent output</script>")
        )
        click_button("Use for another run")
        wait.until(lambda _: field("agents-run-attempt").get_attribute("value") == "test-job-1")
        self.assertEqual(field("agents-run-job").get_attribute("value"), "default")
        click_button("Cancel", "agents-manual-run")

        driver.execute_cdp_cmd(
            "Emulation.setDeviceMetricsOverride",
            {"width": 375, "height": 820, "deviceScaleFactor": 1, "mobile": False},
        )
        try:
            wait.until(
                lambda d: d.execute_script("return document.querySelector('.sidebar').getBoundingClientRect().right <= 1;")
            )
            cards = driver.execute_script(
                """
                return Array.from(document.querySelectorAll(arguments[0] + ' .agent-run-viewer > :is(div, section)'))
                    .filter(card => card.getClientRects().length)
                    .map(card => {
                        const { left, right, top, bottom } = card.getBoundingClientRect();
                        return {
                            top, bottom,
                            fits: left >= 0 && right <= innerWidth + 1 && card.scrollWidth <= card.clientWidth + 1,
                        };
                    });
                """,
                root,
            )
            self.assertEqual(len(cards), 2)
            self.assertTrue(all(card["fits"] for card in cards), cards)
            self.assertLessEqual(cards[0]["bottom"], cards[1]["top"])
        finally:
            driver.execute_cdp_cmd("Emulation.clearDeviceMetricsOverride", {})

        click_button("Archive")
        status("Archived 1 completed run.")
        self.assertFalse(driver.find_elements(By.ID, "agents-selected-run"))
        self.assertFalse(driver.find_element(By.XPATH, "//button[normalize-space()='Clear history']").is_enabled())
        click_button("View archive")
        wait.until(EC.visibility_of_element_located((By.ID, "agents-selected-run")))
        driver.execute_script("delete sessionStorage.agentLogState")
        click_button("View log")
        wait.until(EC.text_to_be_present_in_element(log_events, "Fixture assistant message"))
        click_button("Close log", "agents-session-log")
        click_button("Clear archived runs")
        wait.until(EC.alert_is_present()).dismiss()
        self.assertTrue(driver.find_element(By.ID, "agents-selected-run").is_displayed())
        click_button("Clear archived runs")
        wait.until(EC.alert_is_present()).accept()
        status("Cleared 1 run.")
        self.assertFalse(driver.find_elements(By.ID, "agents-selected-run"))
        wait.until(EC.visibility_of_element_located((By.XPATH, "//p[text()='No archived runs.']")))
        click_button("Back to run history")
        wait.until(EC.visibility_of_element_located((By.XPATH, "//p[text()='No runs in history.']")))

        click_element(driver.find_element(By.CSS_SELECTOR, f"{root} nav a[href*='agents=templates']"))
        click_element(row.find_element(By.XPATH, ".//button[text()='Run manually']"))
        Select(field("agents-run-job")).select_by_visible_text("default")
        Select(field("agents-run-attempt")).select_by_value("test-job-1")
        click_button("Run agent")
        status("Agent run submitted.")
        driver.execute_script(
            "const store = JSON.parse(sessionStorage.agentsTest); store.runs[0].status = 'failed';"
            "sessionStorage.agentsTest = JSON.stringify(store);"
        )
        click_button("Refresh")
        archive_button = (By.XPATH, "//button[normalize-space()='Archive completed runs']")
        wait.until(lambda d: not d.find_element(*archive_button).is_enabled())
        click_button("Clear history")
        confirmation = wait.until(EC.alert_is_present())
        self.assertIn("completed and failed runs", confirmation.text)
        confirmation.dismiss()
        wait.until(EC.visibility_of_element_located((By.ID, "agents-selected-run")))
        click_button("Clear history")
        wait.until(EC.alert_is_present()).accept()
        status("Cleared 1 run.")
        wait.until(EC.visibility_of_element_located((By.XPATH, "//p[text()='No runs in history.']")))

        pager = driver.find_element(By.CSS_SELECTOR, f"{root} nav[aria-label='Run history pages']")
        self.assertFalse(pager.is_displayed())
        driver.execute_script(
            """
            const store = JSON.parse(sessionStorage.agentsTest);
            store.runs = ['current', 'archived'].flatMap(scope =>
                Array.from({length: 12}, (_, i) => ({
                    ...store.runs[0], history_state: scope, id: scope + i, template_name: scope + i,
                }))
            );
            sessionStorage.agentsTest = JSON.stringify(store);
            """
        )

        def assert_page(scope, number):
            expected = [f"{scope}{i}" for i in (range(10) if number == 1 else range(10, 12))]
            names = f"{root} ul[aria-label='Agent runs'] li strong"
            wait.until(
                lambda d: d.execute_script(
                    "return Array.from(document.querySelectorAll(arguments[0]), el => el.innerText)", names
                )
                == expected
            )
            wait.until(lambda _: f"Page {number}" in pager.text)
            newer, older = pager.find_elements(By.TAG_NAME, "button")
            wait.until(lambda _: newer.is_enabled() == (number == 2) and older.is_enabled() == (number == 1))

        click_button("Refresh")
        assert_page("current", 1)
        entries = history.find_elements(By.CSS_SELECTOR, "li button")
        self.assertEqual(entries[0].get_attribute("aria-pressed"), "true")
        run_list = history.find_element(By.TAG_NAME, "ul")
        self.assertGreater(run_list.get_property("scrollHeight"), run_list.get_property("clientHeight"))
        click_element(entries[-1])
        wait.until(EC.text_to_be_present_in_element((By.ID, "agents-selected-run"), "current9"))
        self.assertEqual(entries[-1].get_attribute("aria-pressed"), "true")
        click_button("Refresh")
        wait.until(lambda _: entries[-1].is_enabled())
        self.assertEqual(field("agents-selected-run").text, "current9")
        for scope in ("current", "archived"):
            assert_page(scope, 1)
            click_button("Older runs")
            assert_page(scope, 2)
            self.assertEqual(field("agents-selected-run").text, scope + "10")
            click_button("Refresh")
            assert_page(scope, 2)
            click_button("Newer runs")
            assert_page(scope, 1)
            click_button("Older runs")
            click_button("View archive" if scope == "current" else "Back to run history")
        assert_page("current", 1)
        click_button("Older runs")
        assert_page("current", 2)
        driver.execute_script(
            "const store = JSON.parse(sessionStorage.agentsTest); store.runs = store.runs.slice(0, 10);"
            "sessionStorage.agentsTest = JSON.stringify(store);"
        )
        click_button("Refresh")
        wait.until(EC.invisibility_of_element(pager))
        self.assertEqual(driver.find_element(By.CSS_SELECTOR, f"{root} ul[aria-label='Agent runs'] strong").text, "current0")

        template_link = driver.find_element(By.CSS_SELECTOR, f"{root} nav a[href*='agents=templates']")
        self.assertEqual(template_link.get_dom_attribute("href"), f"{self.base_url}/web/trainer?agents=templates#agents")
        click_element(template_link)
        click_button("Delete")
        click_button("Confirm delete")
        status("Template deleted.")

    def test_unread_warning_waits_until_failed_run_details_open(self):
        self._prepare_browser_state()

        def scenario(driver, _):
            script = driver.execute_cdp_cmd(
                "Page.addScriptToEvaluateOnNewDocument",
                {
                    "source": """
                    localStorage.setItem('eventDockCollapsed', 'true');
                    const fetchOriginal = window.fetch.bind(window);
                    const run = {
                        id: 'run-failed', job_id: 'job-failed', event: 'job.failed', template_name: 'Repair training',
                        status: 'failed', attempt: 2, created_at: '2026-01-01T00:00:00Z',
                        failure_version: '0123456789abcdef0123456789abcdef',
                        outcome: {status: 'blocked', summary: 'The repair needs operator input'},
                    };
                    window.fetch = async (input, options = {}) => {
                        const path = new URL(input.url || input, location.href).pathname;
                        if (path === '/api/agents/config') return Response.json({
                            enabled: true, backend_ready: true, backend: 'custom', install: {}, installed: {}, events: [], variables: [],
                            launcher: {visible:true, destination:'floating', backend_ready:true},
                        });
                        if (path === '/api/agents/templates') return Response.json({templates: []});
                        const acknowledged_at = sessionStorage.agentsAcknowledgement ? 1 : null;
                        const unread_failure = !acknowledged_at && sessionStorage.agentsFailureAvailable
                            ? {
                                id: run.id, version: run.failure_version, summary: run.outcome.summary,
                            } : null;
                        if (path === '/api/agents/runs/unread-failure') {
                            sessionStorage.agentsStatusChecked = 'true';
                            return Response.json({unread_failure});
                        }
                        if (path === '/api/agents/runs') {
                            sessionStorage.agentsHistoryRequested = 'true';
                            return Response.json({runs: [run], unread_failure});
                        }
                        if (path === '/api/agents/runs/acknowledge-all' && options.method === 'POST') {
                            if (!sessionStorage.agentsBulkAllowed) {
                                return Response.json({detail: 'Could not mark failures as read'}, {status: 503});
                            }
                            sessionStorage.agentsAcknowledgement = 'bulk';
                            return Response.json({acknowledged: 2, unread_failure: null});
                        }
                        if (path === '/api/agents/runs/' + run.id) {
                            if (!sessionStorage.agentsOpenAllowed) {
                                return Response.json({detail: 'Details unavailable'}, {status: 503});
                            }
                            return Response.json({...run, acknowledged_at, trigger_error: 'ValueError: missing captions\\nDataset: <training>'});
                        }
                        if (path === '/api/agents/runs/' + run.id + '/acknowledge') {
                            const details = document.querySelector('#agents-selected-run');
                            if (!details?.getClientRects().length ||
                                JSON.parse(options.body).version !== run.failure_version) {
                                return Response.json({detail: 'Wrong details or failure version'}, {status: 409});
                            }
                            sessionStorage.agentsAcknowledgement = options.body;
                            return new Response(null, {status: 204});
                        }
                        return fetchOriginal(input, options);
                    };
                """
                },
            )
            wait = WebDriverWait(driver, 20)
            warning = (By.ID, "agents-unread-failure")
            badge = (By.CSS_SELECTOR, "#agents-tab-content nav a[href*='agents=runs'] .agents-runs-warning")
            tab = (By.CSS_SELECTOR, ".sidebar button[data-tab='agents']")
            tab_badge = (By.CSS_SELECTOR, "[data-testid='agents-tab-warning']")

            def click(button):
                element = wait.until(
                    EC.element_to_be_clickable(
                        (By.XPATH, f"//*[@id='agents-tab-content']//button[normalize-space()='{button}']")
                    )
                )
                driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", element)
                element.click()

            try:
                driver.get(f"{self.base_url}/web/trainer#basic")
                wait.until(lambda d: d.execute_script("return sessionStorage.agentsStatusChecked"))
                self.assertFalse(driver.find_element(*tab_badge).is_displayed())
                driver.execute_script("sessionStorage.agentsFailureAvailable = 'true'")
                marker = wait.until(EC.visibility_of_element_located(tab_badge))
                self.assertEqual(marker.find_element(By.CSS_SELECTOR, "[aria-hidden]").get_property("textContent"), "⚠️")
                self.assertIsNone(driver.execute_script("return sessionStorage.agentsHistoryRequested"))
                wait.until(EC.element_to_be_clickable(tab)).click()
                runs = (By.CSS_SELECTOR, "#agents-tab-content nav a[href*='agents=runs']")
                wait.until(EC.element_to_be_clickable(runs)).click()
                self.assertIn("The repair needs operator input", wait.until(EC.visibility_of_element_located(warning)).text)
                self.assertTrue(driver.find_element(*badge).is_displayed())
                driver.find_element(By.CSS_SELECTOR, "#agents-tab-content nav a[href*='agents=configuration']").click()
                wait.until(EC.invisibility_of_element_located(warning))
                self.assertTrue(driver.find_element(*badge).is_displayed())
                driver.find_element(By.CSS_SELECTOR, "#agents-tab-content nav a[href*='agents=runs']").click()
                wait.until(EC.visibility_of_element_located(warning))
                click("Refresh")
                wait.until(EC.visibility_of_element_located(warning))
                self.assertIsNone(driver.execute_script("return sessionStorage.getItem('agentsAcknowledgement')"))
                click("View failed run")
                wait.until(
                    EC.text_to_be_present_in_element(
                        (By.CSS_SELECTOR, "#agents-tab-content .alert-danger"), "Details unavailable"
                    )
                )
                self.assertTrue(driver.find_element(*warning).is_displayed())
                self.assertTrue(driver.find_element(*tab_badge).is_displayed())
                self.assertIsNone(driver.execute_script("return sessionStorage.getItem('agentsAcknowledgement')"))

                driver.execute_script("sessionStorage.agentsOpenAllowed = 'true'")
                click("View failed run")
                wait.until(EC.visibility_of_element_located((By.ID, "agents-selected-run")))
                error = driver.find_element(
                    By.XPATH, "//*[@id='agents-tab-content']//dt[text()='Original job error']/following-sibling::dd[1]"
                )
                self.assertEqual(error.text, "ValueError: missing captions\nDataset: <training>")
                wait.until(EC.invisibility_of_element_located(warning))
                self.assertFalse(driver.find_element(*badge).is_displayed())
                self.assertFalse(driver.find_element(*tab_badge).is_displayed())
                self.assertEqual(
                    json.loads(driver.execute_script("return sessionStorage.agentsAcknowledgement")),
                    {"version": "0123456789abcdef0123456789abcdef"},
                )
                driver.refresh()
                wait.until(
                    EC.visibility_of_element_located((By.XPATH, "//*[@id='agents-tab-content']//h5[text()='Run history']"))
                )
                reader = wait.until(EC.visibility_of_element_located((By.ID, "agents-selected-run")))
                history = driver.find_element(By.CSS_SELECTOR, ".agent-run-history")
                self.assertGreater(reader.rect["x"], history.rect["x"] + history.rect["width"] - 1)
                self.assertFalse(driver.find_element(*warning).is_displayed())
                self.assertFalse(driver.find_element(*tab_badge).is_displayed())

                driver.execute_script("delete sessionStorage.agentsAcknowledgement")
                click("Refresh")
                click("Mark all read")
                wait.until(
                    EC.text_to_be_present_in_element(
                        (By.CSS_SELECTOR, "#agents-tab-content .alert-danger"), "Could not mark failures as read"
                    )
                )
                self.assertTrue(driver.find_element(*warning).is_displayed())
                driver.execute_script("sessionStorage.agentsBulkAllowed = 'true'")
                click("Mark all read")
                wait.until(
                    EC.text_to_be_present_in_element(
                        (By.CSS_SELECTOR, "#agents-tab-content .alert-success"), "Marked 2 failures as read."
                    )
                )
                wait.until(EC.invisibility_of_element_located(warning))
                self.assertFalse(driver.find_element(*badge).is_displayed())
                self.assertFalse(driver.find_element(*tab_badge).is_displayed())
                self.assertEqual(driver.find_element(By.ID, "agents-selected-run").text, "Repair training")
                click("Refresh")
                self.assertEqual(driver.execute_script("return sessionStorage.agentsAcknowledgement"), "bulk")
            finally:
                driver.execute_cdp_cmd("Page.removeScriptToEvaluateOnNewDocument", script)

        self.for_each_browser("notification_agents_warning", scenario)

    def test_live_backend_runs_fixture_cli(self):
        """Verify the browser, HTTP API, durable job store and CLI runner together."""
        import asyncio
        import sys

        from simpletuner.simpletuner_sdk.server.services.agents.templates import AgentConfig
        from simpletuner.simpletuner_sdk.server.services.cloud.base import JobType, UnifiedJob
        from simpletuner.simpletuner_sdk.server.services.cloud.storage.job_repository import JobRepository

        self._prepare_browser_state()
        job_id = "agents-browser-smoke"
        created = datetime.now(timezone.utc).isoformat()
        job = UnifiedJob(
            job_id=job_id,
            job_type=JobType.LOCAL,
            provider="local",
            status="completed",
            config_name="default",
            created_at=created,
            completed_at=created,
        )
        asyncio.run(JobRepository(self.home_path / ".simpletuner" / "cloud" / "jobs.db").add(job))
        config_url = f"{self.base_url}/api/agents/config"

        def scenario(driver, _):
            script = driver.execute_cdp_cmd(
                "Page.addScriptToEvaluateOnNewDocument",
                {
                    "source": """
                    localStorage.setItem('eventDockCollapsed', 'true');
                    localStorage.removeItem('agents_easy_mode_dismissed');
                """
                },
            )
            self.addCleanup(driver.execute_cdp_cmd, "Page.removeScriptToEvaluateOnNewDocument", script)
            wait = WebDriverWait(driver, 20)

            def field(field_id):
                return wait.until(EC.visibility_of_element_located((By.ID, field_id)))

            def click(element):
                driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", element)
                element.click()

            def button(name):
                return wait.until(
                    EC.element_to_be_clickable(
                        (By.XPATH, f"//*[@id='agents-tab-content']//button[normalize-space()='{name}']")
                    )
                )

            def open_section(section):
                click(driver.find_element(By.CSS_SELECTOR, f"#agents-tab-content nav a[href*='agents={section}']"))

            def notice(message):
                wait.until(
                    EC.text_to_be_present_in_element((By.CSS_SELECTOR, "#agents-tab-content .alert-success"), message)
                )

            driver.get(f"{self.base_url}/web/trainer?agents=configuration#agents")
            click(button("Advanced settings"))
            enabled = field("agents-enabled")
            response = requests.get(config_url, timeout=10)
            response.raise_for_status()
            config = response.json()
            initial_config = {key: config[key] for key in AgentConfig.model_fields}

            def restore_settings():
                requests.put(config_url, json=initial_config, timeout=10).raise_for_status()

            self.addCleanup(restore_settings)
            self.assertFalse(enabled.is_selected())
            click(enabled)
            Select(field("agents-backend")).select_by_value("custom")
            field("agents-binary").send_keys(sys.executable)
            arguments = field("agents-arguments")
            arguments.clear()
            agent = self.state_dir / "fixture_agent.py"
            agent.write_text(
                "import json,sys\n"
                "prompt = sys.argv[1]\n"
                "context = json.loads(prompt.split('SimpleTuner runtime context (data):\\n')[1].splitlines()[0])\n"
                "print(prompt.splitlines()[0])\n"
                "print(json.dumps(dict(version=1,run_id=context['run_id'],status='success',summary='Fixture',"
                "original_failure_passed=None,last_context=None,pull_request=None,commit=None)))\n"
            )
            arguments.send_keys(f'"{agent}" {{template}}')
            click(button("Save settings"))
            notice("Agent settings saved.")

            open_section("templates")
            click(button("New template"))
            field("agents-template-name").send_keys("CLI smoke template")
            field("agents-template-prompt").send_keys("Fixture CLI confirmed job {job_id}")
            click(button("Save template"))
            notice("Template saved.")

            click(
                driver.find_element(By.XPATH, "//li[.//strong[text()='CLI smoke template']]//button[text()='Run manually']")
            )
            self.assertEqual(Select(field("agents-run-template")).first_selected_option.text, "CLI smoke template")
            Select(field("agents-run-job")).select_by_visible_text("default")
            wait.until(EC.text_to_be_present_in_element((By.ID, "agents-job-help"), job_id))
            click(button("Run agent"))
            notice("Agent run submitted.")

            def completed(browser):
                pre = browser.find_elements(By.CSS_SELECTOR, "#agents-tab-content section pre")
                if pre and f"Fixture CLI confirmed job {job_id}" in pre[0].text:
                    return True
                click(button("Refresh"))
                return False

            wait.until(completed)
            self.assertIn(
                f"Fixture CLI confirmed job {job_id}",
                driver.find_element(By.CSS_SELECTOR, "#agents-tab-content section pre").text,
            )

            click(button("View log"))
            wait.until(
                EC.text_to_be_present_in_element((By.ID, "agents-session-log-events"), f"Fixture CLI confirmed job {job_id}")
            )

        self.for_each_browser("live_notification_agents", scenario)

    def test_first_environment_handoff_selects_tool_then_opens_floating_chat(self):
        import sys

        from simpletuner.simpletuner_sdk.server.routes.webui_state import _CORE_STEP_DEFINITIONS
        from simpletuner.simpletuner_sdk.server.services.agents.templates import AgentConfig

        self.seed_defaults()
        steps = {step.id: {"completed_version": step.version} for step in _CORE_STEP_DEFINITIONS}
        (self.state_dir / "onboarding.json").write_text(json.dumps({"steps": steps}), encoding="utf-8")
        self._set_launcher_preferences(visible=False, destination="interact")
        config_url = f"{self.base_url}/api/agents/config"
        config = requests.get(config_url, timeout=5).json()
        saved = {key: config[key] for key in AgentConfig.model_fields}
        self.addCleanup(lambda: requests.put(config_url, json=saved, timeout=5).raise_for_status())
        requests.put(config_url, json={**saved, "enabled": False}, timeout=5).raise_for_status()
        if Path(sys.executable).with_name("claude").exists():
            self.skipTest("A venv-local Claude executable takes precedence over the browser fixture")
        executable = self.home_path / "bin" / "claude"
        executable.parent.mkdir(exist_ok=True)
        executable.write_text(
            f"#!{sys.executable}\n"
            "import json, sys\n"
            "prompt = sys.stdin.read()\n"
            "assert 'my-first-training-env' in prompt and 'stream-json' in sys.argv\n"
            "result = json.dumps({'reply':'Which model would you like to train?', 'action':None})\n"
            "print(json.dumps({'type':'result','subtype':'success','is_error':False,'result':result}))\n",
            encoding="utf-8",
        )
        executable.chmod(0o700)
        self.addCleanup(executable.unlink)

        def scenario(driver, _):
            wait = WebDriverWait(driver, 25)

            def button(selector):
                element = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))
                driver.execute_script("arguments[0].scrollIntoView({block:'center'})", element)
                element.click()

            driver.get(f"{self.base_url}/web/trainer#basic")
            form = "[x-ref='onboardingEnvironmentForm']"
            wait.until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, form + " input[placeholder='my-first-project']"))
            ).send_keys("my-first-training-env")
            cta = wait.until(EC.element_to_be_clickable((By.XPATH, "//button[normalize-space()='Set up with agent']")))
            driver.execute_script("arguments[0].scrollIntoView({block:'center'})", cta)
            cta.click()
            picker = (By.ID, "agent-setup-provider")
            wait.until(EC.visibility_of_element_located(picker))
            driver.refresh()
            Select(wait.until(EC.visibility_of_element_located(picker))).select_by_value("claude")
            button("[data-agent-handoff-continue]")
            button("[data-agent-handoff-enable]")
            history = (By.CSS_SELECTOR, "[data-agent-chat='launcher'] .agents-chat-history")
            wait.until(EC.text_to_be_present_in_element(history, "Which model would you like to train?"))
            self.assertEqual(
                len(driver.find_elements(By.CSS_SELECTOR, "[data-agent-chat='launcher'] .agents-chat-message")), 2
            )
            self.assertIn("my-first-training-env", driver.find_element(*history).text)
            self.assertNotIn(
                "my-first-training-env",
                [config["name"] for config in requests.get(f"{self.base_url}/api/configs/", timeout=5).json()["configs"]],
            )
            button("#agent-launcher-close")
            self.assertFalse(driver.find_element(By.ID, "agent-launcher-button").is_displayed())

        self.for_each_browser("first_environment_agent_handoff", scenario)

    def test_configuration_wizard_hands_current_choices_to_configured_agent(self):
        import shlex
        import sys

        from simpletuner.simpletuner_sdk.server.services.agents.templates import AgentConfig

        self._prepare_browser_state()
        self._set_launcher_preferences(visible=False, destination="interact")
        api = f"{self.base_url}/api/agents/config"
        config = requests.get(api, timeout=5).json()
        saved = {key: config[key] for key in AgentConfig.model_fields}
        self.addCleanup(lambda: requests.put(api, json=saved, timeout=5).raise_for_status())
        script = self.state_dir / "wizard-handoff-fixture.py"
        script.write_text(
            "import json, sys\n"
            "message = json.loads(sys.argv[1].split('\\n\\n', 1)[1])['messages'][-1]['content']\n"
            "assert 'flux' in message.lower()\n"
            "print(json.dumps({'reply':'Which dataset should we configure?', 'action':None}))\n",
            encoding="utf-8",
        )
        requests.put(
            api,
            json={
                **saved,
                "enabled": True,
                "backend": "custom",
                "model": "",
                "binary": sys.executable,
                "arguments": f"{shlex.quote(str(script))} {{template}}",
            },
            timeout=5,
        ).raise_for_status()

        def scenario(driver, _):
            wait = WebDriverWait(driver, 25)
            driver.get(f"{self.base_url}/web/trainer#basic")
            wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, ".wizard-launch-btn"))).click()
            modal = driver.find_element(By.CSS_SELECTOR, ".training-wizard-modal")
            cta = (By.XPATH, ".//button[normalize-space()='Send to agent']")
            wait.until(lambda _: modal.find_element(*cta).is_displayed())
            card = wait.until(
                EC.element_to_be_clickable(
                    (
                        By.XPATH,
                        "//div[contains(@class,'wizard-option-card')][h6[contains(translate(.,'FLUX','flux'),'flux')]]",
                    )
                )
            )
            driver.execute_script("arguments[0].scrollIntoView({block:'center'})", card)
            card.click()
            target = wait.until(lambda _: modal.find_element(*cta))
            driver.execute_script("arguments[0].scrollIntoView({block:'center'})", target)
            target.click()
            wait.until(EC.invisibility_of_element(modal))
            history = (By.CSS_SELECTOR, "[data-agent-chat='launcher'] .agents-chat-history")
            wait.until(EC.text_to_be_present_in_element(history, "Which dataset should we configure?"))
            self.assertEqual(
                len(driver.find_elements(By.CSS_SELECTOR, "[data-agent-chat='launcher'] .agents-chat-message")), 2
            )
            driver.find_element(By.ID, "agent-launcher-close").click()
            driver.find_element(By.CSS_SELECTOR, ".wizard-launch-btn").click()
            wait.until(EC.visibility_of(modal))
            self.assertTrue(driver.execute_script("return !!Alpine.$data(arguments[0]).answers.model_family", modal))

        self.for_each_browser("configuration_wizard_agent_handoff", scenario)

    def test_interact_with_live_cli(self):
        import shlex
        import sys

        self._prepare_browser_state()
        self._set_launcher_preferences()
        script = self.state_dir / "interact_fixture.py"
        script.write_text(
            """import json, sys
prompt = sys.argv[1]
assert 'blue otter' in prompt and 'Use this template as reference' in prompt
messages = json.loads(prompt.split('\\n\\n', 1)[1])['messages']
message = messages[-1]['content']
if message == 'Find blue otter':
    query, reply = 'learning rate', 'Look in the sidebar.'
elif message == 'second turn':
    assert messages[-2]['parameter_search_result'] == {'query':'learning rate','outcome':'multiple'}
    query, reply = 'gradient_accumulation_steps', 'Remembered blue otter.'
else:
    assert messages[-2]['parameter_search_result'] == {'query':'gradient_accumulation_steps','outcome':'selected'}
    query, reply = 'zzzzzzzzz', 'Trying another search.'
print(json.dumps({'reply':reply, 'action':{'type':'parameter_search', 'query':query}}))
""",
            encoding="utf-8",
        )
        api = f"{self.base_url}/api/agents"
        config = requests.get(f"{api}/config", timeout=10).json()
        original = {
            key: config[key] for key in ("enabled", "backend", "model", "api_url", "arguments", "binary", "instruction_dirs")
        }
        self.addCleanup(lambda: requests.put(f"{api}/config", json=original, timeout=10).raise_for_status())
        requests.put(
            f"{api}/config",
            json={
                **original,
                "enabled": True,
                "backend": "custom",
                "binary": sys.executable,
                "arguments": f"{shlex.quote(str(script))} {{template}}",
            },
            timeout=10,
        ).raise_for_status()
        template = requests.post(
            f"{api}/templates", json={"name": "Chat fixture", "prompt": "Use this template as reference"}, timeout=10
        ).json()
        self.addCleanup(lambda: requests.delete(f"{api}/templates/{template['id']}", timeout=10).raise_for_status())

        def scenario(driver, _):
            wait = WebDriverWait(driver, 20)
            driver.get(f"{self.base_url}/web/trainer?agents=interact#agents")
            select = wait.until(EC.visibility_of_element_located((By.ID, "agents-chat-template")))
            Select(select).select_by_visible_text("Chat fixture")

            def send(view, message):
                chat = f"[data-agent-chat='{view}']"
                wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, chat + " textarea"))).send_keys(message)
                button = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, chat + " button[type=submit]")))
                driver.execute_script("arguments[0].scrollIntoView({block:'center'})", button)
                button.click()

            driver.execute_script("localStorage.setItem('st_training_hints', JSON.stringify({ez_mode: true}))")
            original_size = driver.get_window_size()
            driver.set_window_size(900, 900)
            send("interact", "Find blue otter")
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agents-chat-history"), "Several matches"))
            search = driver.find_element(By.ID, "sidebar-search")
            self.assertEqual(search, driver.switch_to.active_element)
            self.assertGreater(sum(el.is_displayed() for el in driver.find_elements(By.CLASS_NAME, "search-result-item")), 1)
            self.assertTrue(driver.find_element(By.CSS_SELECTOR, ".sidebar.active").is_displayed())
            driver.set_window_size(original_size["width"], original_size["height"])
            driver.refresh()
            send("interact", "second turn")
            wait.until(
                EC.visibility_of_element_located(
                    (By.CSS_SELECTOR, ".search-highlighted-field-primary[name*='gradient_accumulation_steps']")
                )
            )
            self.assertTrue(driver.execute_script("return JSON.parse(localStorage.st_training_hints).ez_mode"))
            wait.until(EC.element_to_be_clickable((By.ID, "agent-launcher-button"))).click()
            send("launcher", "Find an absent setting")
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, ".search-no-results")))
            self.assertEqual(driver.find_element(By.ID, "sidebar-search"), driver.switch_to.active_element)
            driver.get(f"{self.base_url}/web/trainer?agents=interact#agents")
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".agents-chat-history"), "Remembered blue otter."))
            self.assertEqual(driver.find_element(By.ID, "sidebar-search").get_attribute("value"), "")

        self.for_each_browser("interact_live_cli", scenario)

    def test_interact_switches_saved_environment_from_both_chat_views(self):
        import shlex
        import sys

        from simpletuner.simpletuner_sdk.server.services.agents.templates import AgentConfig

        self.with_sample_environment()
        self._prepare_browser_state()
        self._set_launcher_preferences()
        api = f"{self.base_url}/api/agents/config"
        saved = requests.get(api, timeout=10).json()
        saved = {key: saved[key] for key in AgentConfig.model_fields}
        self.addCleanup(lambda: requests.put(api, json=saved, timeout=10).raise_for_status())
        script = self.state_dir / "switch_environment.py"
        script.write_text(
            """import json, sys
prompt = sys.argv[1]
rules, payload = prompt.split('\\n\\n', 1)
assert '"type":"switch_environment"' in rules
turn = json.loads(payload)
message = turn["messages"][-1]["content"]
if message == "preview":
    result = {"reply": "Preview", "action": {"type":"preview_config", "changes":{"learning_rate":0.001}}}
elif message == "receipt":
    receipt = turn["messages"][-2]["switch_result"]
    result = {"reply": "Browser reports " + receipt["outcome"] + " in " + receipt["active"], "action": None}
elif message == "current":
    assert turn["messages"][-2]["switch_result"] == {"requested":"default","active":"default","outcome":"switched"}
    result = {"reply": "Viewing " + turn["environment_context"]["environment"], "action": None}
else:
    target = message.split()[-1]
    result = {"reply": "Requesting " + target, "action": {"type": "switch_environment", "environment": target}}
print(json.dumps(result))
""",
            encoding="utf-8",
        )
        requests.put(
            api,
            json={
                **saved,
                "enabled": True,
                "backend": "custom",
                "binary": sys.executable,
                "arguments": f"{shlex.quote(str(script))} {{template}}",
            },
            timeout=10,
        ).raise_for_status()

        def scenario(driver, _):
            wait = WebDriverWait(driver, 20)

            def send(surface, message):
                host = f"[data-agent-chat='{surface}']"
                wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, host + " textarea"))).send_keys(message)
                button = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, host + " button[type=submit]")))
                driver.execute_script("arguments[0].scrollIntoView({block:'center'})", button)
                button.click()

            def active():
                return driver.execute_script("return Alpine.store('trainer').activeEnvironment")

            driver.get(f"{self.base_url}/web/trainer?agents=interact#agents")
            wait.until(EC.visibility_of_element_located((By.ID, "agents-chat-message")))
            wait.until(lambda _: active() == "test-config")
            send("interact", "Switch to default")
            wait.until(lambda _: active() == "default")
            wait.until(
                EC.text_to_be_present_in_element(
                    (By.CSS_SELECTOR, "[data-agent-chat='interact']"), "Environment switched. Active: default"
                )
            )
            driver.refresh()
            send("interact", "current")
            history = (By.CSS_SELECTOR, "[data-agent-chat='interact'] .agents-chat-history")
            wait.until(EC.text_to_be_present_in_element(history, "Viewing default"))

            driver.find_element(By.CSS_SELECTOR, ".sidebar [data-tab='basic']").click()
            basic = BasicConfigTab(driver, base_url=self.base_url)
            basic.set_output_dir("output/unsaved-agent-switch")
            wait.until(lambda _: driver.execute_script("return Alpine.store('trainer').formDirty"))
            wait.until(EC.element_to_be_clickable((By.ID, "agent-launcher-button"))).click()
            send("launcher", "Switch to test-config")
            prompt = wait.until(EC.alert_is_present())
            self.assertIn("test-config", prompt.text)
            prompt.dismiss()
            self.assertEqual(active(), "default")
            self.assertTrue(driver.execute_script("return Alpine.store('trainer').formDirty"))
            self.assertEqual(basic.get_output_dir(), "output/unsaved-agent-switch")
            send("launcher", "receipt")
            floating = (By.CSS_SELECTOR, "[data-agent-chat='launcher'] .agents-chat-history")
            wait.until(EC.text_to_be_present_in_element(floating, "Browser reports cancelled in default"))
            send("launcher", "preview")
            wait.until(EC.text_to_be_present_in_element(floating, "→ 0.001 (WebUI default)"))
            self.assertTrue(driver.execute_script("return Alpine.store('trainer').formDirty"))
            send("launcher", "Switch to test-config")
            wait.until(EC.alert_is_present()).accept()
            wait.until(lambda _: active() == "test-config")
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, ".config-selector button"), "test-config"))
            self.assertEqual(requests.get(f"{self.base_url}/api/configs/", timeout=5).json()["active"], "test-config")

            send("launcher", "Switch to missing-env")
            wait.until(EC.text_to_be_present_in_element((By.TAG_NAME, "body"), "unavailable in the selector"))
            self.assertEqual(active(), "test-config")
            requests.post(f"{self.base_url}/api/configs/default/activate", timeout=5).raise_for_status()
            driver.get(f"{self.base_url}/web/trainer?agents=interact#agents")
            wait.until(EC.text_to_be_present_in_element(history, "Requesting test-config"))
            self.assertEqual(active(), "default")

        self.for_each_browser("interact_switch_environment", scenario)

    def _set_launcher_preferences(self, visible=True, destination="floating"):
        url = f"{self.base_url}/api/agents/launcher"
        original = requests.get(url, timeout=10)
        original.raise_for_status()
        prefs = original.json()
        self.addCleanup(
            lambda: requests.put(
                url, json={"visible": prefs["visible"], "destination": prefs["destination"]}, timeout=10
            ).raise_for_status()
        )
        requests.put(url, json={"visible": visible, "destination": destination}, timeout=10).raise_for_status()

    def test_agent_input_form_moves_between_chat_views_and_browses_dataset(self):
        import shlex
        import sys

        from simpletuner.simpletuner_sdk.server.services.agents.templates import AgentConfig

        self._prepare_browser_state()
        self._set_launcher_preferences()
        datasets = self.state_dir / "datasets"
        directory = datasets / "relocated"
        directory.mkdir(parents=True)
        manifest = directory / "manifest.csv"
        manifest.write_text("file,caption\n", encoding="utf-8")
        self.seed_defaults(datasets_dir=datasets)
        config_file = self.config_dir / "default" / "multidatabackend.json"
        config_file.write_text(
            json.dumps(
                [
                    {
                        "id": "photo-fixture",
                        "type": "local",
                        "dataset_type": "image",
                        "instance_data_dir": str(datasets / "old-location"),
                        "resolution": 768,
                        "aws_secret_access_key": "fixture-must-stay-in-config",
                    }
                ]
            ),
            encoding="utf-8",
        )
        api = f"{self.base_url}/api/agents"
        config = requests.get(f"{api}/config", timeout=10).json()
        saved = {name: config[name] for name in AgentConfig.model_fields}
        self.addCleanup(lambda: requests.put(f"{api}/config", json=saved, timeout=10).raise_for_status())
        fixture = self.state_dir / "form_cli.py"
        fixture.write_text(
            """import json, sys
payload = json.loads(sys.argv[1].split("\\n\\n", 1)[1])
message = payload["messages"][-1]["content"]
context = json.dumps(payload["environment_context"])
assert "fixture-must-stay-in-config" not in context
if message == "Locate my dataset":
    assert "photo-fixture" in context and "768" in context and "old-location" in context
    result = {"reply": "Which manifest should I use?", "action": {"type": "request_form", "title": "Choose training inputs", "fields": [
        {"id": "manifest", "type": "dataset_path", "backend_id": "photo-fixture", "label": "Dataset manifest", "required": True},
        {"id": "skip", "type": "number", "label": "Rows to skip", "required": True},
        {"id": "format", "type": "select", "label": "Format", "options": ["CSV", "JSON"], "required": True},
        {"id": "note", "type": "text", "label": "Notes", "required": False},
    ]}}
else:
    answers = payload["messages"][-1]["answers"]
    assert answers["manifest"].endswith("manifest.csv") and answers["format"] == "CSV" and answers["skip"] == 0
    assert "note" not in answers and "Rows to skip" in message
    assert payload["environment_context"] is None
    result = {"reply": "Received the manifest and row count.", "action": None}
print(json.dumps(result))
""",
            encoding="utf-8",
        )
        requests.put(
            f"{api}/config",
            json={
                **saved,
                "enabled": True,
                "backend": "custom",
                "binary": sys.executable,
                "arguments": f"{shlex.quote(str(fixture))} {{template}}",
            },
            timeout=10,
        ).raise_for_status()

        def scenario(driver, _):
            wait = WebDriverWait(driver, 20)

            def visible(css):
                return wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, css)))

            def click(css):
                el = visible(css)
                driver.execute_script("arguments[0].scrollIntoView({block:'center', behavior:'instant'})", el)
                el.click()

            driver.get(f"{self.base_url}/web/trainer#basic")
            toggle = visible('[aria-label="Toggle events panel"]')
            if "collapsed" not in driver.find_element(By.CSS_SELECTOR, ".event-dock").get_attribute("class").split():
                toggle.click()
            click("#agent-launcher-button")
            click("[data-agent-chat='launcher'] summary")
            label = "Provide extra info to agent"
            self.assertEqual(visible("[data-agent-chat='launcher'] input[type=checkbox]").accessible_name, label)
            click("[data-agent-chat='launcher'] summary")
            visible("[data-agent-chat='launcher'] textarea").send_keys("Locate my dataset")
            click("[data-agent-chat='launcher'] button[type=submit]")
            modal = visible("[data-agent-form][open]")
            self.assertIn("Choose training inputs", modal.text)
            self.assertEqual(modal.find_element(By.CSS_SELECTOR, "input[type=checkbox]").accessible_name, label)
            click("[data-agent-form-dismiss]")
            click("#agent-launcher-interact")
            full = "[data-agent-chat='interact']"
            visible(full + " [data-agent-form-reopen]")
            driver.refresh()
            # Opt out for the answer turn. The user can still explicitly provide a chosen path.
            self.assertEqual(visible(full + " input[type=checkbox]").accessible_name, label)
            click(full + " input[type=checkbox]")
            driver.execute_cdp_cmd(
                "Emulation.setDeviceMetricsOverride",
                {
                    "width": 390,
                    "height": 740,
                    "deviceScaleFactor": 1,
                    "mobile": False,
                },
            )
            self.addCleanup(driver.execute_cdp_cmd, "Emulation.clearDeviceMetricsOverride", {})
            click(full + " [data-agent-form-reopen]")
            modal = visible("[data-agent-form][open]")
            self.assertTrue(
                driver.execute_script(
                    """
                const el = arguments[0], rect = el.getBoundingClientRect();
                return rect.x >= 0 && rect.right <= innerWidth && rect.y >= 0 && rect.bottom <= innerHeight
                    && el.clientWidth >= el.scrollWidth;
            """,
                    modal,
                )
            )
            click("[data-agent-form-submit]")
            self.assertTrue(visible("[data-agent-form][open]").is_displayed())
            visible('[data-agent-form-field="skip"]').send_keys("0")
            Select(visible('[data-agent-form-field="format"]')).select_by_visible_text("CSV")
            click("[data-agent-form-browse]")
            directory_choice = wait.until(
                EC.element_to_be_clickable((By.XPATH, "//*[@data-agent-form-directory and contains(., 'relocated')]"))
            )
            directory_choice.click()
            file_choice = wait.until(
                EC.element_to_be_clickable((By.XPATH, "//*[@data-agent-form-file and contains(., 'manifest.csv')]"))
            )
            file_choice.click()
            wait.until(
                lambda _: visible('[data-agent-form-field="manifest"]').get_attribute("value") == str(manifest.resolve())
            )
            wait.until(
                lambda browser: browser.switch_to.active_element.get_attribute("data-agent-form-browse") == "manifest"
            )
            click("[data-agent-form-submit]")
            wait.until(
                EC.text_to_be_present_in_element(
                    (By.CSS_SELECTOR, full + " .agents-chat-history"), "Received the manifest and row count."
                )
            )
            self.assertFalse(
                driver.find_elements(By.CSS_SELECTOR, full + " [data-agent-form-reopen]:not([style*='display: none'])")
            )
            driver.refresh()
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, full + " .agents-chat-history"), "manifest.csv"))

        self.for_each_browser("agent_dataset_form", scenario)

    def test_launcher_setup_and_preferences(self):
        from selenium.webdriver.common.action_chains import ActionChains

        self._prepare_browser_state()
        self._set_launcher_preferences()

        def scenario(driver, _):
            wait = WebDriverWait(driver, 15)

            def control(name):
                return wait.until(EC.visibility_of_element_located((By.ID, name)))

            def reveal(element):
                wait.until(
                    lambda browser: browser.execute_script(
                        "const el = arguments[0]; el.scrollIntoView({block:'center', behavior:'instant'}); "
                        "const rect = el.getBoundingClientRect(); "
                        "return el.contains(document.elementFromPoint(rect.x + rect.width / 2, rect.y + rect.height / 2));",
                        element,
                    )
                )

            def click(element):
                reveal(element)
                ActionChains(driver).move_to_element(element).click().perform()

            driver.get(f"{self.base_url}/web/trainer#basic")
            toggle_events = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, '[aria-label="Toggle events panel"]')))
            if "collapsed" not in driver.find_element(By.CSS_SELECTOR, ".event-dock").get_attribute("class").split():
                toggle_events.click()
            wait.until(lambda browser: browser.find_element(By.CSS_SELECTOR, ".event-dock").size["height"] <= 57)
            launcher = control("agent-launcher-button")
            self.assertEqual(launcher.accessible_name, "Chat with agent")
            self.assertEqual(launcher.get_attribute("title"), "Chat with agent")
            self.assertFalse(launcher.text.strip())
            self.assertTrue(launcher.find_element(By.CSS_SELECTOR, ".fa-robot").is_displayed())
            self.assertEqual(launcher.size, {"width": 44, "height": 44})
            self.assertEqual(launcher.value_of_css_property("border-top-left-radius"), "50%")
            click(launcher)
            wait.until(EC.url_contains("agents=configuration#agents"))
            easy = control("agent-easy-launcher-toggle")
            self.assertEqual(easy.text, "Hide chat button")
            self.assertFalse(driver.find_element(By.ID, "agents-launcher-destination").is_displayed())
            click(easy)
            wait.until(EC.invisibility_of_element_located((By.ID, "agent-launcher-button")))
            driver.refresh()
            self.assertEqual(control("agent-easy-launcher-toggle").text, "Show chat button")
            self.assertFalse(driver.find_element(By.ID, "agents-launcher-visible").is_displayed())
            wait.until(EC.invisibility_of_element_located((By.ID, "agent-launcher-button")))
            advanced = (By.XPATH, "//*[@id='agents-tab-content']//button[normalize-space()='Advanced settings']")
            click(wait.until(EC.element_to_be_clickable(advanced)))
            self.assertFalse(control("agents-launcher-visible").is_selected())
            click(control("agents-launcher-visible"))
            destination = control("agents-launcher-destination")
            reveal(destination)
            Select(destination).select_by_value("interact")
            click(control("agents-launcher-save"))
            control("agent-launcher-button")
            driver.refresh()
            self.assertTrue(control("agents-launcher-visible").is_selected())
            self.assertEqual(
                Select(control("agents-launcher-destination")).first_selected_option.get_attribute("value"), "interact"
            )
            click(driver.find_element(By.CSS_SELECTOR, ".sidebar [data-tab='basic']"))
            click(control("agent-launcher-button"))
            wait.until(EC.url_contains("agents=configuration#agents"))

        self.for_each_browser("agent_launcher_preferences", scenario)

    def test_live_agent_progress_follows_conversation_between_views(self):
        import sys

        from simpletuner.simpletuner_sdk.server.services.agents.templates import AgentConfig

        self._prepare_browser_state()
        self._set_launcher_preferences()
        api = f"{self.base_url}/api/agents/config"
        config = requests.get(api, timeout=10).json()
        saved = {key: config[key] for key in AgentConfig.model_fields}
        self.addCleanup(lambda: requests.put(api, json=saved, timeout=10).raise_for_status())

        # The isolated Selenium server resolves native CLIs from its test home's bin directory.
        if Path(sys.executable).with_name("claude").exists():
            self.skipTest("A venv-local Claude executable takes precedence over the browser fixture")
        executable = self.home_path / "bin" / "claude"
        executable.parent.mkdir(exist_ok=True)
        gate = self.state_dir / "finish_live_chat"
        executable.write_text(
            f"""#!{sys.executable}
import json, sys, time
from pathlib import Path
assert 'stream-json' in sys.argv and '--include-partial-messages' in sys.argv
assert 'status fixture' in sys.stdin.read()
print(json.dumps({{"type":"stream_event","event":{{"type":"content_block_start","content_block":{{"type":"thinking"}}}}}}), flush=True)
for _ in range(1200):
    if Path({str(gate)!r}).exists(): break
    time.sleep(0.05)
answer = json.dumps({{"reply":"Live turn finished.", "action":None}})
print(json.dumps({{"type":"result", "subtype":"success", "is_error":False, "result":answer}}))
""",
            encoding="utf-8",
        )
        executable.chmod(0o700)
        self.addCleanup(executable.unlink)
        requests.put(api, json={**saved, "enabled": True, "backend": "claude"}, timeout=10).raise_for_status()

        def scenario(driver, _):
            wait = WebDriverWait(driver, 20)
            driver.get(f"{self.base_url}/web/trainer#basic")
            wait.until(EC.element_to_be_clickable((By.ID, "agent-launcher-button"))).click()
            launcher = "[data-agent-chat='launcher']"
            full = "[data-agent-chat='interact']"
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, launcher + " textarea"))).send_keys(
                "status fixture"
            )
            driver.find_element(By.CSS_SELECTOR, launcher + " button[type=submit]").click()
            try:
                for surface in (launcher, full):
                    if surface == full:
                        driver.find_element(By.ID, "agent-launcher-interact").click()
                    indicator = wait.until(
                        EC.visibility_of_element_located((By.CSS_SELECTOR, surface + " [data-agent-progress]"))
                    )
                    wait.until(lambda _: "Agent is thinking" in indicator.text)
                    self.assertEqual(indicator.get_attribute("role"), "status")
            finally:
                gate.touch()
            history = (By.CSS_SELECTOR, full + " .agents-chat-history")
            wait.until(EC.text_to_be_present_in_element(history, "Live turn finished."))
            self.assertEqual(len(driver.find_elements(By.CSS_SELECTOR, full + " .agents-chat-message")), 2)
            wait.until(lambda _: "Agent is thinking" not in driver.find_element(By.CSS_SELECTOR, full).text)

        self.for_each_browser("live_agent_progress", scenario)

    def test_recent_chats_open_in_overlay_switch_and_rename(self):
        import shlex
        import sys

        from simpletuner.simpletuner_sdk.server.services.agents.templates import AgentConfig

        self._prepare_browser_state()
        self._set_launcher_preferences(visible=False, destination="interact")
        api = f"{self.base_url}/api/agents"
        config = requests.get(f"{api}/config", timeout=5).json()
        saved = {key: config[key] for key in AgentConfig.model_fields}
        self.addCleanup(lambda: requests.put(f"{api}/config", json=saved, timeout=5).raise_for_status())
        script = self.state_dir / "picker_fixture.py"
        script.write_text("import json,sys\nprint(json.dumps({'reply':'Ready','action':None}))\n")
        requests.put(
            f"{api}/config",
            json={
                **saved,
                "enabled": True,
                "backend": "custom",
                "binary": sys.executable,
                "arguments": f"{shlex.quote(str(script))} {{template}}",
            },
            timeout=5,
        ).raise_for_status()
        ids = []
        for name in ("Image dataset", "Video dataset"):
            resp = requests.post(f"{api}/interact", json={"message": name}, timeout=10)
            resp.raise_for_status()
            ids.append(resp.json()["session_id"])

        def scenario(driver, _):
            wait = WebDriverWait(driver, 15)

            def visible(selector):
                return wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, selector)))

            def click(element):
                driver.execute_script("arguments[0].scrollIntoView({block:'center'})", element)
                element.click()

            def button(root, text):
                return root.find_element(By.XPATH, f".//button[normalize-space()='{text}']")

            def messages(surface):
                return (By.CSS_SELECTOR, f"[data-agent-chat='{surface}'] .agents-chat-history")

            driver.get(f"{self.base_url}/web/trainer?agents=interact#agents")
            full = visible("[data-agent-chat='interact']")
            click(button(full, "Chats"))
            dialog = visible("[data-agent-chat='interact'] dialog[open]")
            click(
                wait.until(
                    lambda _: dialog.find_element(By.CSS_SELECTOR, "[aria-label='Open in floating chat: Image dataset']")
                )
            )
            overlay = visible("[data-agent-chat='launcher']")
            wait.until(EC.text_to_be_present_in_element(messages("launcher"), "Image dataset"))
            click(overlay.find_element(By.CSS_SELECTOR, "[aria-label='Rename current chat']"))
            name = visible("#agent-launcher-chat-name")
            name.clear()
            name.send_keys("Dataset repair")
            click(button(overlay, "Save name"))
            wait.until(lambda _: full.find_element(By.CLASS_NAME, "agents-session-title").text == "Dataset repair")
            draft = overlay.find_element(By.CSS_SELECTOR, "[data-agent-chat-input]")
            draft.send_keys("unsent notes")
            click(button(overlay, "Chats"))
            dialog = visible("[data-agent-chat='launcher'] dialog[open]")
            previous = wait.until(lambda _: dialog.find_element(By.XPATH, ".//button[span[text()='Video dataset']]"))
            click(previous)
            wait.until(EC.alert_is_present()).dismiss()
            self.assertEqual(draft.get_attribute("value"), "unsent notes")
            click(previous)
            wait.until(EC.alert_is_present()).accept()
            wait.until(EC.text_to_be_present_in_element(messages("launcher"), "Video dataset"))
            self.assertEqual(draft.get_attribute("value"), "")
            driver.refresh()
            overlay = visible("[data-agent-chat='launcher']")
            wait.until(EC.text_to_be_present_in_element(messages("launcher"), "Video dataset"))
            click(button(overlay, "Chats"))
            dialog = visible("[data-agent-chat='launcher'] dialog[open]")
            click(wait.until(lambda _: dialog.find_element(By.XPATH, ".//button[span[text()='Dataset repair']]")))
            wait.until(EC.text_to_be_present_in_element(messages("launcher"), "Image dataset"))
            self.assertEqual(driver.execute_script("return Alpine.store('agentChat').conversation.sessionId"), ids[0])
            self.assertEqual(len(overlay.find_elements(By.CLASS_NAME, "agents-chat-message")), 2)

            click(driver.find_element(By.ID, "agent-launcher-close"))
            click(driver.find_element(By.CSS_SELECTOR, "[aria-label='Open current chat in floating window']"))
            overlay = visible("[data-agent-chat='launcher']")
            overlay.find_element(By.CSS_SELECTOR, "[data-agent-chat-input]").send_keys("Continue this repair")
            click(overlay.find_element(By.CSS_SELECTOR, "button[type='submit']"))
            wait.until(lambda _: len(overlay.find_elements(By.CLASS_NAME, "agents-chat-message")) == 4)
            self.assertEqual(len(requests.get(f"{api}/interact/{ids[1]}", timeout=5).json()["messages"]), 2)

        self.for_each_browser("recent_agent_chats", scenario)

    def test_edit_and_rewind_chat_context_across_views(self):
        import shlex
        import sys

        from simpletuner.simpletuner_sdk.server.services.agents.templates import AgentConfig

        self._prepare_browser_state()
        self._set_launcher_preferences()
        api = f"{self.base_url}/api/agents"
        config = requests.get(f"{api}/config", timeout=5).json()
        saved = {key: config[key] for key in AgentConfig.model_fields}
        self.addCleanup(lambda: requests.put(f"{api}/config", json=saved, timeout=5).raise_for_status())
        cli = self.state_dir / "history_echo.py"
        cli.write_text(
            "import json,sys\n"
            "messages = json.loads(sys.argv[1].split('\\n\\n', 1)[1])['messages']\n"
            "print(json.dumps({'reply':' | '.join(m['content'] for m in messages), 'action':None}))\n",
            encoding="utf-8",
        )
        requests.put(
            f"{api}/config",
            json={
                **saved,
                "enabled": True,
                "backend": "custom",
                "binary": sys.executable,
                "arguments": f"{shlex.quote(str(cli))} {{template}}",
            },
            timeout=5,
        ).raise_for_status()
        prompt = (
            "1. Open **Cloud → Replicate** in SimpleTuner.\n"
            "2. Click **Save & Connect**.\n"
            "3. Check the `h100-x4` hardware profile.\n"
            "4. Click **Submit** when ready.\n\n"
            "Example markup: <button>café</button>."
        )
        first = requests.post(f"{api}/interact", json={"message": prompt}, timeout=10).json()
        sid = first["session_id"]
        second = requests.post(f"{api}/interact", json={"session_id": sid, "message": "obsolete plan"}, timeout=10)
        second.raise_for_status()

        def scenario(driver, _):
            wait = WebDriverWait(driver, 15)

            def click(element):
                driver.execute_script("arguments[0].scrollIntoView({block:'center'})", element)
                element.click()

            driver.get(f"{self.base_url}/web/trainer?agents=interact#agents")
            wait.until(EC.visibility_of_element_located((By.ID, "agents-chat-message")))
            driver.execute_script(
                "sessionStorage.setItem(Alpine.store('agentChat').storageKey, arguments[0]); localStorage.setItem('eventDockCollapsed','true')",
                sid,
            )
            driver.refresh()
            wait.until(
                EC.text_to_be_present_in_element(
                    (By.CSS_SELECTOR, "[data-agent-chat='interact'] [role='log']"), "obsolete plan"
                )
            )
            driver.execute_cdp_cmd(
                "Browser.grantPermissions",
                {"origin": self.base_url, "permissions": ["clipboardReadWrite", "clipboardSanitizedWrite"]},
            )
            self.addCleanup(driver.execute_cdp_cmd, "Browser.resetPermissions", {})

            def assert_copy(row, expected):
                click(row.find_element(By.CSS_SELECTOR, "button[aria-label='Copy message']"))
                wait.until(lambda d: d.execute_script("return navigator.clipboard.readText()") == expected)

            click(driver.find_element(By.ID, "agent-launcher-button"))
            floating = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "[data-agent-chat='launcher']")))

            def assert_formatted_reply(view):
                row = view.find_elements(By.CLASS_NAME, "agents-chat-message")[1]
                body = row.find_element(By.CLASS_NAME, "agents-chat-text")
                steps = body.find_elements(By.CSS_SELECTOR, "ol > li")
                self.assertEqual(len(steps), 4)
                self.assertEqual(steps[0].find_element(By.TAG_NAME, "strong").text, "Cloud → Replicate")
                self.assertEqual(steps[2].find_element(By.TAG_NAME, "code").text, "h100-x4")
                self.assertIn("<button>café</button>", body.text)
                self.assertFalse(body.find_elements(By.TAG_NAME, "button"))
                assert_copy(row, prompt)

            assert_formatted_reply(floating)
            row = floating.find_elements(By.CLASS_NAME, "agents-chat-message")[0]
            self.assertIn("**Cloud → Replicate**", row.text)
            assert_copy(row, prompt)
            click(row.find_element(By.CSS_SELECTOR, "[aria-label='Edit message']"))
            editor = wait.until(lambda _: row.find_element(By.TAG_NAME, "textarea"))
            editor.clear()
            editor.send_keys("correct dataset")
            click(row.find_element(By.XPATH, ".//button[text()='Save edit']"))
            wait.until(lambda _: row.find_element(By.CLASS_NAME, "agents-chat-text").text == "correct dataset")
            click(driver.find_element(By.ID, "agent-launcher-interact"))
            wait.until(EC.invisibility_of_element_located((By.ID, "agent-launcher-window")))
            full = driver.find_element(By.CSS_SELECTOR, "[data-agent-chat='interact']")
            rows = full.find_elements(By.CLASS_NAME, "agents-chat-message")
            self.assertEqual(len(rows), 4)
            assert_formatted_reply(full)
            assert_copy(rows[-1], second.json()["reply"])
            assert_copy(rows[0], "correct dataset")
            row = rows[0]
            click(row.find_element(By.CSS_SELECTOR, "[aria-label='Rewind to this message']"))
            click(row.find_element(By.XPATH, ".//button[text()='Cancel']"))
            self.assertEqual(len(full.find_elements(By.CLASS_NAME, "agents-chat-message")), 4)
            click(row.find_element(By.CSS_SELECTOR, "[aria-label='Rewind to this message']"))
            click(row.find_element(By.XPATH, ".//button[text()='Rewind']"))
            wait.until(lambda _: len(full.find_elements(By.CLASS_NAME, "agents-chat-message")) == 1)
            driver.refresh()
            full = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "[data-agent-chat='interact']")))
            wait.until(lambda _: full.find_element(By.CLASS_NAME, "agents-chat-text").text == "correct dataset")
            full.find_element(By.CSS_SELECTOR, "[data-agent-chat-input]").send_keys("**continue**")
            click(full.find_element(By.CSS_SELECTOR, "button[type=submit]"))
            reply = wait.until(lambda _: full.find_elements(By.CSS_SELECTOR, ".agents-chat-markdown strong"))
            self.assertEqual(reply[-1].text, "continue")
            self.assertEqual(full.find_elements(By.CLASS_NAME, "agents-chat-text")[-1].text, "correct dataset | continue")

        self.for_each_browser("edit_and_rewind_chat", scenario)

    def test_training_event_wait_resumes_across_chat_views(self):
        self._prepare_browser_state()
        self._set_launcher_preferences()

        def scenario(driver, _):
            script = driver.execute_cdp_cmd(
                "Page.addScriptToEvaluateOnNewDocument",
                {
                    "source": """
                    localStorage.setItem('eventDockCollapsed', 'true');
                    const realFetch = window.fetch.bind(window);
                    window.fetch = async (input, options = {}) => {
                        const path = new URL(input.url || input, location.href).pathname;
                        const root = '/api/agents';
                        if (path === root + '/config') {
                            const config = await (await realFetch(input, options)).json();
                            return Response.json({...config, enabled: true, backend: 'custom', backend_ready: true});
                        }
                        if (path === root + '/launcher') {
                            return Response.json({visible: true, destination: 'floating', backend_ready: true});
                        }
                        if (path === root + '/interact' && options.method !== 'POST') {
                            return Response.json({backend: 'custom', templates: []});
                        }
                        const save = history => sessionStorage.setItem('waitHistory', JSON.stringify(history));
                        if (path === root + '/interact' && options.method === 'POST') {
                            const history = JSON.parse(sessionStorage.getItem('waitHistory') || 'null') ||
                                {revision: 0, messages: [], title: 'Training watch'};
                            const {message} = JSON.parse(options.body);
                            const reply = 'I will wait for validation.';
                            history.messages.push({role: 'user', content: message}, {role: 'assistant', content: reply});
                            history.revision += 1;
                            history.wait = {event: 'validation_completed', job_id: 'training-123',
                                            deadline: Math.floor(Date.now() / 1000) + 120};
                            save(history);
                            return Response.json({session_id: 'watch', reply, wait: history.wait,
                                                  revision: history.revision, retained_messages: history.messages.length});
                        }
                        if (path === root + '/interact/watch' || path === root + '/interact/watch/wait') {
                            const history = JSON.parse(sessionStorage.getItem('waitHistory'));
                            if (options.method === 'DELETE') {
                                history.wait = null;
                                history.revision += 1;
                                save(history);
                            }
                            return Response.json(history);
                        }
                        return realFetch(input, options);
                    };
                    """
                },
            )
            self.addCleanup(
                driver.execute_cdp_cmd, "Page.removeScriptToEvaluateOnNewDocument", {"identifier": script["identifier"]}
            )
            wait = WebDriverWait(driver, 15)
            launcher = "[data-agent-chat='launcher']"
            full = "[data-agent-chat='interact']"
            composer = " [data-agent-chat-input]"
            badge = " [data-agent-wait]"
            submit = " button[type=submit]"

            driver.get(f"{self.base_url}/web/trainer#basic")
            wait.until(EC.element_to_be_clickable((By.ID, "agent-launcher-button"))).click()
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, launcher + composer))).send_keys(
                "Watch validation"
            )
            driver.find_element(By.CSS_SELECTOR, launcher + submit).click()
            status = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, launcher + badge)))
            self.assertIn("Validation completes", status.text)
            self.assertIn("training-123", status.text)
            driver.find_element(By.ID, "agent-launcher-interact").click()
            full_wait = (By.CSS_SELECTOR, full + badge)
            wait.until(EC.visibility_of_element_located(full_wait))
            driver.refresh()
            wait.until(EC.visibility_of_element_located(full_wait))
            draft = driver.find_element(By.CSS_SELECTOR, full + composer)
            draft.send_keys("My unsent draft")
            driver.execute_script(
                """
                const history = JSON.parse(sessionStorage.waitHistory);
                history.wait = null;
                history.revision++;
                history.messages.push({role:'assistant', content:'Validation finished.'});
                sessionStorage.waitHistory = JSON.stringify(history);
                """
            )
            wait.until(EC.invisibility_of_element_located(full_wait))
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, full + " [role=log]"), "Validation finished."))
            self.assertEqual(draft.get_property("value"), "My unsent draft")
            send = driver.find_element(By.CSS_SELECTOR, full + submit)
            driver.execute_script("arguments[0].scrollIntoView({block:'center'})", send)
            send.click()
            status = wait.until(EC.visibility_of_element_located(full_wait))
            cancel = status.find_element(By.XPATH, ".//button[normalize-space()='Cancel wait']")
            driver.execute_script("arguments[0].scrollIntoView({block:'center'})", cancel)
            cancel.click()
            wait.until(EC.invisibility_of_element_located(full_wait))
            self.assertIsNone(driver.execute_script("return JSON.parse(sessionStorage.waitHistory).wait"))

        self.for_each_browser("agent_training_event_wait", scenario)

    def test_scroll_to_latest_message_in_both_chat_views(self):
        import sys

        from simpletuner.simpletuner_sdk.server.services.agents.templates import AgentConfig

        self._prepare_browser_state()
        self._set_launcher_preferences()
        api = f"{self.base_url}/api/agents/config"
        config = requests.get(api, timeout=10).json()
        saved = {key: config[key] for key in AgentConfig.model_fields}
        self.addCleanup(lambda: requests.put(api, json=saved, timeout=10).raise_for_status())
        requests.put(
            api, json={**saved, "backend": "custom", "binary": sys.executable, "enabled": True}, timeout=10
        ).raise_for_status()

        def scenario(driver, _):
            wait = WebDriverWait(driver, 15)
            driver.get(f"{self.base_url}/web/trainer#basic")
            wait.until(EC.element_to_be_clickable((By.ID, "agent-launcher-button"))).click()

            def add_messages(count):
                driver.execute_script(
                    """
                    const messages = Alpine.store('agentChat').conversation.messages;
                    for (let i = 0; i < arguments[0]; i++) {
                        messages.push({role: 'assistant', content: 'Message ' + (messages.length + 1)});
                    }
                    """,
                    count,
                )

            for surface in ("launcher", "interact"):
                if surface == "interact":
                    driver.find_element(By.ID, "agent-launcher-interact").click()
                view = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, f"[data-agent-chat='{surface}']")))
                history = view.find_element(By.CSS_SELECTOR, "[role='log']")
                jump = view.find_element(By.CSS_SELECTOR, "button[aria-label='Scroll to latest message']")
                if surface == "launcher":
                    self.assertFalse(jump.is_displayed())
                    add_messages(32)

                def at_bottom(_):
                    return driver.execute_script(
                        "const h=arguments[0]; return h.scrollTop > 0 && h.scrollHeight-h.scrollTop-h.clientHeight <= 1;",
                        history,
                    )

                wait.until(at_bottom)
                self.assertFalse(jump.is_displayed())
                driver.execute_script("arguments[0].scrollTop = 25", history)
                wait.until(lambda _: jump.is_displayed())
                count = len(view.find_elements(By.CLASS_NAME, "agents-chat-message"))
                add_messages(1)
                wait.until(lambda _: len(view.find_elements(By.CLASS_NAME, "agents-chat-message")) == count + 1)
                self.assertEqual(history.get_property("scrollTop"), 25)
                self.assertTrue(jump.find_element(By.CSS_SELECTOR, ".fa-angle-double-down").is_displayed())
                jump.click()
                wait.until(at_bottom)
                wait.until(lambda _: not jump.is_displayed())
                self.assertEqual(driver.switch_to.active_element, history)
                add_messages(1)
                wait.until(lambda _: len(view.find_elements(By.CLASS_NAME, "agents-chat-message")) == count + 2)
                wait.until(at_bottom)

        self.for_each_browser("scroll_to_latest_agent_message", scenario)

    def test_account_menu_is_clickable_over_docked_agent_chat(self):
        import sys

        from simpletuner.simpletuner_sdk.server.services.agents.templates import AgentConfig

        self._prepare_browser_state()
        self._set_launcher_preferences()
        config_url = f"{self.base_url}/api/agents/config"
        response = requests.get(config_url, timeout=10)
        response.raise_for_status()
        config = response.json()
        saved = {key: config[key] for key in AgentConfig.model_fields}
        self.addCleanup(lambda: requests.put(config_url, json=saved, timeout=10).raise_for_status())
        requests.put(
            config_url,
            json={**saved, "enabled": True, "backend": "custom", "binary": sys.executable, "arguments": '"{template}"'},
            timeout=10,
        ).raise_for_status()

        def scenario(driver, _):
            wait = WebDriverWait(driver, 15)
            driver.set_window_size(1440, 1000)
            driver.get(f"{self.base_url}/web/trainer#basic")
            wait.until(
                lambda browser: browser.execute_script(
                    "const auth = window.Alpine?.store('cloudAuth'); return auth?.isReady && auth.loaded;"
                )
            )
            driver.execute_script(
                """
                const auth = Alpine.store('cloudAuth');
                auth.currentUser = {...auth.currentUser, display_name: 'Test operator', is_admin: true};
                auth.authStatus.inUse = true;
                """
            )

            wait.until(EC.element_to_be_clickable((By.ID, "agent-launcher-button"))).click()
            wait.until(EC.element_to_be_clickable((By.ID, "agent-launcher-dock"))).click()
            panel = wait.until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, '#agent-launcher-window[data-docked="true"]'))
            )
            wait.until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, '.user-profile-dropdown [title="Account menu"]'))
            ).click()
            profile = wait.until(
                EC.visibility_of_element_located(
                    (By.CSS_SELECTOR, '.user-profile-dropdown .dropdown-menu.show [data-bs-target="#userProfileModal"]')
                )
            )
            overlap, topmost = driver.execute_script(
                """
                const [profile, panel] = arguments;
                const item = profile.getBoundingClientRect();
                const chat = panel.getBoundingClientRect();
                const x = item.x + item.width / 2, y = item.y + item.height / 2;
                return [
                    chat.left < x && x < chat.right && chat.top < y && y < chat.bottom,
                    profile.contains(document.elementFromPoint(x, y)),
                ];
                """,
                profile,
                panel,
            )
            self.assertTrue(overlap, "The profile menu item should overlap the docked chat in this test")
            self.assertTrue(topmost, "The docked chat covers the profile menu item")
            profile.click()
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "#userProfileModal.show")))

        self.for_each_browser("account_menu_over_docked_agent_chat", scenario)

    def test_floating_chat_geometry_and_conversation_handoff(self):
        import shlex
        import sys

        from selenium.webdriver.common.action_chains import ActionChains

        from simpletuner.simpletuner_sdk.server.services.agents.templates import AgentConfig

        self._prepare_browser_state()
        self._set_launcher_preferences()
        api = f"{self.base_url}/api/agents"
        cfg = requests.get(f"{api}/config", timeout=10).json()
        saved = {k: cfg[k] for k in AgentConfig.model_fields}
        self.addCleanup(lambda: requests.put(f"{api}/config", json=saved, timeout=10).raise_for_status())
        script = self.state_dir / "launcher_chat.py"
        gate = self.state_dir / "release_chat_turn"
        script.write_text(
            "import json, sys, time\nfrom pathlib import Path\n"
            "for _ in range(1200):\n"
            "    if Path(sys.argv[1]).exists(): break\n"
            "    time.sleep(0.05)\n"
            "if 'geometry fixture' not in sys.argv[2]: sys.exit(2)\n"
            "print(json.dumps({'reply':'Conversation carried over.', 'action':None}))\n",
            encoding="utf-8",
        )
        args = f"{shlex.quote(str(script))} {shlex.quote(str(gate))} {{template}}"
        requests.put(
            f"{api}/config",
            json={**saved, "enabled": True, "backend": "custom", "binary": sys.executable, "arguments": args},
            timeout=10,
        ).raise_for_status()

        def scenario(driver, _):
            wait = WebDriverWait(driver, 18)

            def control(name):
                return wait.until(EC.visibility_of_element_located((By.ID, "agent-launcher-" + name)))

            def bounds(element):
                return driver.execute_script("return arguments[0].getBoundingClientRect().toJSON()", element)

            def dock_clear(element):
                return driver.execute_script(
                    """
                    const rect = arguments[0].getBoundingClientRect(), bar = document.querySelector('.event-dock').getBoundingClientRect();
                    const button = document.querySelector('[aria-label="Toggle events panel"]'), b = button.getBoundingClientRect();
                    return rect.bottom <= bar.top + 1 && button.contains(document.elementFromPoint(b.x+b.width/2, b.y+b.height/2));
                """,
                    element,
                )

            driver.set_window_size(1440, 1000)
            driver.get(f"{self.base_url}/web/trainer#basic")
            launch = control("button")
            self.assertTrue(dock_clear(launch))
            toggle = driver.find_element(By.CSS_SELECTOR, '[aria-label="Toggle events panel"]')
            toggle.click()
            wait.until(lambda _: dock_clear(launch))
            if "collapsed" not in driver.find_element(By.CSS_SELECTOR, ".event-dock").get_attribute("class").split():
                toggle.click()
            launch.click()
            panel = control("window")
            wait.until(lambda _: dock_clear(panel))
            wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "[data-agent-chat='launcher'] textarea")))
            wait.until(
                lambda _: driver.execute_script(
                    """
                const box = document.querySelector('#agent-launcher-drag'), r = box.getBoundingClientRect();
                return box.contains(document.elementFromPoint(r.x + r.width/2, r.y + r.height/2));
            """
                )
            )
            start = bounds(panel)
            ActionChains(driver).drag_and_drop_by_offset(control("drag"), -155, -100).perform()
            wait.until(lambda _: bounds(panel)["left"] < start["left"] - 45)
            before = bounds(panel)
            ActionChains(driver).drag_and_drop_by_offset(control("resize"), 56, 46).perform()
            wait.until(lambda _: abs(bounds(panel)["width"] - before["width"]) > 20)
            floating = bounds(panel)
            self.assertTrue(dock_clear(panel))
            # Keep talking while visiting another HTMX tab.
            box = panel.find_element(By.CSS_SELECTOR, "[data-agent-chat-input]")
            box.send_keys("geometry fixture")
            panel.find_element(By.TAG_NAME, "summary").click()
            picker = Select(driver.find_element(By.ID, "agent-launcher-chat-template"))
            picker.select_by_value("job-repair")
            driver.refresh()
            panel = control("window")
            box = wait.until(EC.visibility_of_element_located((By.ID, "agent-launcher-chat-message")))
            self.assertEqual(box.get_attribute("value"), "geometry fixture")
            self.assertEqual(driver.find_element(By.ID, "agent-launcher-chat-template").get_attribute("value"), "job-repair")
            self.assertNotEqual(driver.switch_to.active_element, box)
            for prop in ("left", "top", "width", "height"):
                self.assertAlmostEqual(bounds(panel)[prop], floating[prop], delta=2)
            driver.find_element(By.CSS_SELECTOR, ".sidebar [data-tab='notifications']").click()
            wait.until(EC.visibility_of_element_located((By.ID, "notifications-tab-content")))
            self.assertEqual(box.get_attribute("value"), "geometry fixture")
            control("dock").click()
            wait.until(lambda _: panel.get_attribute("data-docked") == "true")
            self.assertTrue(dock_clear(panel))
            self.assertGreater(bounds(panel)["height"], before["height"])
            content = bounds(driver.find_element(By.ID, "notifications-tab-content"))
            self.assertLessEqual(content["right"], bounds(panel)["left"] + 2)
            driver.refresh()
            panel = control("window")
            wait.until(lambda _: panel.get_attribute("data-docked") == "true")
            wait.until(lambda _: dock_clear(panel))
            control("dock").click()
            wait.until(lambda _: panel.get_attribute("data-docked") != "true")
            for prop in ("left", "top", "width", "height"):
                self.assertAlmostEqual(bounds(panel)[prop], floating[prop], delta=2)
            control("close").click()
            wait.until(EC.invisibility_of_element_located((By.ID, "agent-launcher-window")))
            driver.refresh()
            control("button").click()
            panel = control("window")
            self.assertEqual(
                panel.find_element(By.CSS_SELECTOR, "[data-agent-chat-input]").get_attribute("value"), "geometry fixture"
            )
            panel.find_element(By.CSS_SELECTOR, "button[type=submit]").click()
            control("interact").click()
            try:
                wait.until(EC.url_contains("agents=interact#agents"))
                history = (By.CSS_SELECTOR, "[data-agent-chat='interact'] .agents-chat-history")
                wait.until(EC.text_to_be_present_in_element(history, "geometry fixture"))
                self.assertTrue(driver.find_element(By.ID, "agents-chat-message").get_property("disabled"))
            finally:
                gate.touch()
            wait.until(EC.text_to_be_present_in_element(history, "Conversation carried over."))
            self.assertEqual(
                len(driver.find_elements(By.CSS_SELECTOR, "[data-agent-chat='interact'] .agents-chat-message")), 2
            )
            # Restoring an open window must resume the saved chat without issuing another turn.
            control("button").click()
            panel = control("window")
            control("dock").click()
            driver.refresh()
            panel = control("window")
            wait.until(lambda _: panel.get_attribute("data-docked") == "true")
            saved_chat = (By.CSS_SELECTOR, "[data-agent-chat='launcher'] .agents-chat-history")
            wait.until(EC.text_to_be_present_in_element(saved_chat, "Conversation carried over."))
            self.assertEqual(len(panel.find_elements(By.CLASS_NAME, "agents-chat-message")), 2)
            # A narrow screen must leave both the composer and Events controls reachable,
            # even when a previously expanded Events panel takes most of the viewport.
            layout = control("dock")
            self.assertEqual(layout.get_attribute("aria-label"), "Undock Agent chat")
            driver.execute_cdp_cmd(
                "Emulation.setDeviceMetricsOverride", {"width": 390, "height": 780, "deviceScaleFactor": 1, "mobile": False}
            )
            wait.until(lambda _: layout.get_attribute("aria-label") == "Float Agent chat")
            driver.execute_script(
                "localStorage.setItem('eventDockHeight', '650'); localStorage.setItem('eventDockCollapsed', 'false');"
            )
            driver.refresh()
            panel = control("window")
            wait.until(lambda _: panel.get_attribute("data-docked") != "true")
            bar = driver.find_element(By.CSS_SELECTOR, ".event-dock")
            wait.until(EC.text_to_be_present_in_element(saved_chat, "Conversation carried over."))
            send = wait.until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, "[data-agent-chat='launcher'] button[type=submit]"))
            )
            wait.until(lambda _: dock_clear(panel))
            capped_height = bounds(bar)["height"]
            self.assertGreaterEqual(bounds(panel)["left"], 0)
            self.assertLessEqual(bounds(panel)["right"], 390)
            self.assertLessEqual(bounds(send)["bottom"], bounds(panel)["bottom"])
            self.assertTrue(driver.execute_script("return arguments[0].scrollWidth <= arguments[0].clientWidth", panel))
            expanded = bounds(panel)
            box = panel.find_element(By.CSS_SELECTOR, "[data-agent-chat-input]")
            box.send_keys("narrow window draft")
            layout = control("dock")
            self.assertEqual(layout.get_attribute("aria-label"), "Float Agent chat")
            layout.click()
            wait.until(lambda _: layout.get_attribute("aria-label") == "Expand Agent chat")
            wait.until(lambda _: bounds(panel)["width"] < expanded["width"] - 30)
            compact = bounds(panel)
            self.assertLess(compact["height"], expanded["height"])
            self.assertAlmostEqual(compact["right"], expanded["right"], delta=2)
            self.assertAlmostEqual(compact["bottom"], expanded["bottom"], delta=2)
            self.assertTrue(dock_clear(panel))
            self.assertEqual(box.get_attribute("value"), "narrow window draft")

            driver.refresh()
            panel = control("window")
            layout = control("dock")
            wait.until(lambda _: layout.get_attribute("aria-label") == "Expand Agent chat")
            box = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "[data-agent-chat='launcher'] textarea")))
            self.assertEqual(box.get_attribute("value"), "narrow window draft")
            wait.until(EC.text_to_be_present_in_element(saved_chat, "Conversation carried over."))
            self.assertAlmostEqual(bounds(panel)["width"], compact["width"], delta=2)
            self.assertTrue(dock_clear(panel))
            layout.click()
            wait.until(lambda _: bounds(panel)["width"] > compact["width"] + 30)
            self.assertEqual(layout.get_attribute("aria-label"), "Float Agent chat")
            self.assertAlmostEqual(bounds(panel)["width"], expanded["width"], delta=2)
            bar = driver.find_element(By.CSS_SELECTOR, ".event-dock")
            control("close").click()
            wait.until(lambda _: bounds(bar)["height"] > capped_height + 2)
            driver.execute_cdp_cmd("Emulation.clearDeviceMetricsOverride", {})
            driver.find_element(By.CSS_SELECTOR, '[aria-label="Toggle events panel"]').click()
            # Exercise both launcher destinations after setup.
            driver.get(f"{self.base_url}/web/trainer?agents=configuration#agents")
            advanced = (By.XPATH, "//*[@id='agents-tab-content']//button[normalize-space()='Advanced settings']")
            wait.until(EC.element_to_be_clickable(advanced)).click()
            destination = wait.until(EC.visibility_of_element_located((By.ID, "agents-launcher-destination")))
            Select(destination).select_by_value("interact")
            driver.find_element(By.ID, "agents-launcher-save").click()
            wait.until(lambda _: requests.get(f"{api}/launcher", timeout=5).json()["destination"] == "interact")
            driver.find_element(By.CSS_SELECTOR, ".sidebar [data-tab='basic']").click()
            control("button").click()
            wait.until(EC.text_to_be_present_in_element(history, "Conversation carried over."))

        self.for_each_browser("floating_agent_chat", scenario)


class StorageTestCase(WebUITestCase):
    SERVER_MODE = ServerMode.UNIFIED
    MAX_BROWSERS = 1

    def open_storage(self, driver, action=".hero-dismiss-btn"):
        driver.get(f"{self.base_url}/web/trainer#storage")
        wait = WebDriverWait(driver, 15)
        root = wait.until(EC.visibility_of_element_located((By.ID, "storage-tab-content")))
        self.dismiss_onboarding(driver)
        self.addCleanup(driver.execute_script, "localStorage.removeItem('storage_hero_dismissed')")
        hero = wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "#storage-tab-content .hero-cta")))
        wait.until(lambda d: d.execute_script("return !!Alpine.$data(arguments[0]).settings", root))
        self.assertFalse(root.find_elements(By.CSS_SELECTOR, '[role="tablist"], [role="tabpanel"]'))
        hero.find_element(By.CSS_SELECTOR, action).click()
        wait.until(EC.invisibility_of_element(hero))
        return root

    def test_storage_dismissal_survives_refresh(self):
        def scenario(driver, _browser):
            self.open_storage(driver)
            outputs = (By.ID, "storage-panel-outputs")
            wait = WebDriverWait(driver, 15)
            wait.until(EC.visibility_of_element_located(outputs))
            driver.refresh()
            wait.until(EC.visibility_of_element_located(outputs))
            self.assertFalse(driver.find_element(By.CSS_SELECTOR, "#storage-tab-content .hero-cta").is_displayed())

        self.for_each_browser("storage_hero", scenario)

    def test_register_with_output_override(self):
        self.seed_defaults()
        state = requests.get(f"{self.base_url}/api/webui/state", timeout=10)
        state.raise_for_status()
        steps = {step["id"]: {"completed_version": step["version"]} for step in state.json()["onboarding"]["steps"]}
        (self.state_dir / "onboarding.json").write_text(json.dumps({"steps": steps}), encoding="utf-8")

        def scenario(driver, _browser):
            driver.get(f"{self.base_url}/web/trainer#workers")
            wait = WebDriverWait(driver, 15)
            wait.until(EC.element_to_be_clickable((By.XPATH, "//button[normalize-space()='Add Worker']"))).click()
            select = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "#workers-tab-content .worker-storage")))
            Select(select).select_by_value("@return")
            driver.find_element(By.CSS_SELECTOR, "input[placeholder='e.g., gpu-server-1']").send_keys("Isolated GPU")
            driver.find_element(By.XPATH, "//button[normalize-space()='Create Worker']").click()

            def saved(_):
                data = requests.get(f"{self.base_url}/api/storage", timeout=5).json()
                return next(
                    (
                        w["id"]
                        for w in data["workers"]
                        if w["name"] == "Isolated GPU" and data["settings"]["workers"].get(w["id"]) == "@return"
                    ),
                    None,
                )

            worker_id = wait.until(saved)
            self.addCleanup(requests.delete, f"{self.base_url}/api/admin/workers/{worker_id}", timeout=10)
            self.open_storage(driver, ".hero-actions .btn-outline-secondary")
            panel = wait.until(EC.visibility_of_element_located((By.ID, "storage-panel-outputs")))
            self.assertNotIn("Isolated GPU", panel.text)
            self.assertIn("Configure Worker", panel.text)

        self.for_each_browser("storage_registration", scenario)

    def test_storage_target_buttons_fit_panel(self):
        def scenario(driver, _browser):
            self.open_storage(driver, ".hero-actions .btn-primary")
            panel = WebDriverWait(driver, 15).until(EC.visibility_of_element_located((By.ID, "storage-panel-targets")))
            buttons = panel.find_elements(By.CSS_SELECTOR, ".storage-target-types button")
            self.assertEqual(len(buttons), 4)
            for width, rows in ((1200, 1), (900, 1), (680, 1), (580, 2), (350, 4)):
                with self.subTest(width=width):
                    driver.execute_script("arguments[0].style.width = arguments[1] + 'px'", panel, width)
                    self.assertEqual(len({button.rect["y"] for button in buttons}), rows)
                    for element in [panel, *buttons]:
                        self.assertLessEqual(element.get_property("scrollWidth"), element.get_property("clientWidth"))

        self.for_each_browser("storage_target_layout", scenario)

    def test_storage_directory_default(self):
        jail = self.home_path / "storage-folders"
        jail.mkdir(exist_ok=True)
        self.seed_defaults(datasets_dir=jail)

        def scenario(driver, _browser):
            wait = WebDriverWait(driver, 15)
            root = self.open_storage(driver, ".hero-actions .btn-primary")
            wait.until(EC.visibility_of_element_located((By.ID, "storage-panel-targets")))
            if "collapsed" not in driver.find_element(By.CSS_SELECTOR, ".event-dock").get_attribute("class").split():
                driver.find_element(By.CSS_SELECTOR, '[aria-label="Toggle events panel"]').click()
            wait.until(lambda browser: browser.find_element(By.CSS_SELECTOR, ".event-dock").size["height"] <= 57)
            self.assertEqual(
                [tab.text for tab in root.find_elements(By.CSS_SELECTOR, '[role="tab"]')],
                ["Training outputs", "Storage targets", "Model cache"],
            )
            self.assert_theme_styles(
                driver,
                root,
                {
                    '[role="tab"][aria-selected="true"]': {
                        "color": "var(--text-primary)",
                        "backgroundColor": "var(--tab-basic-bg)",
                    },
                    ".storage-row span": {"color": "var(--text-secondary)"},
                    ".storage-panel": {"backgroundColor": "var(--panel-bg)"},
                },
            )
            targets = root.find_element(By.ID, "storage-panel-targets")
            # The light theme supplies its own table backgrounds and borders.
            self.assert_theme_styles(
                driver,
                targets,
                {
                    "thead th": {"backgroundColor": "var(--field-bg)", "color": "var(--text-primary)"},
                    "td[colspan]": {"backgroundColor": "transparent", "color": "var(--text-secondary)"},
                },
                themes=("dark", "tron"),
            )
            wait.until(EC.element_to_be_clickable((By.XPATH, "//button[strong='+ Directory']"))).click()
            wait.until(EC.visibility_of_element_located((By.ID, "storage-name"))).send_keys("Mounted")
            driver.find_element(By.XPATH, "//button[normalize-space()='Browse server folders']").click()
            browser = wait.until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, "#storage-panel-targets .file-browser-backdrop"))
            )
            wait.until(
                lambda _: browser.find_element(By.CSS_SELECTOR, "input[readonly]").get_attribute("value")
                == str(jail.resolve())
            )
            self.assertFalse(browser.find_element(By.CSS_SELECTOR, "[title='Go up one level']").is_enabled())
            browser.find_element(By.CSS_SELECTOR, "[aria-label='Use current directory']").click()
            wait.until(EC.invisibility_of_element(browser))
            self.assertEqual(driver.find_element(By.ID, "storage-path").get_attribute("value"), str(jail.resolve()))
            driver.find_element(By.ID, "storage-tab-targets").send_keys(Keys.HOME)
            wait.until(EC.visibility_of_element_located((By.ID, "storage-panel-outputs")))
            self.assertFalse(root.find_element(By.CLASS_NAME, "hero-cta").is_displayed())
            self.assertIn("output directory", driver.find_element(By.ID, "storage-help-local").text)
            Select(driver.find_element(By.ID, "storage-cloud")).select_by_value("@return")
            driver.find_element(By.ID, "storage-tab-targets").click()
            driver.find_element(By.ID, "storage-target-save").click()
            wait.until(EC.invisibility_of_element_located((By.ID, "storage-name")))
            self.assertNotIn("Full training state", targets.find_element(By.TAG_NAME, "tbody").text)
            self.assert_theme_styles(
                driver,
                targets,
                {
                    "tbody th, tbody td:not([colspan])": {
                        "backgroundColor": "transparent",
                        "color": "var(--text-primary)",
                        "borderBottomColor": "var(--border-soft)",
                    },
                },
                themes=("dark", "tron"),
            )
            self.assertEqual(requests.get(f"{self.base_url}/api/storage", timeout=5).json()["settings"]["cloud"], "")
            driver.find_element(By.ID, "storage-tab-outputs").click()
            Select(driver.find_element(By.ID, "storage-worker")).select_by_visible_text("Mounted")
            self.assertIn(str(jail.resolve()), driver.find_element(By.ID, "storage-help-worker").text)
            self.assertIn("webhook", driver.find_element(By.ID, "storage-help-replicate").text)
            self.assertNotIn("Mounted", driver.find_element(By.ID, "storage-replicate").text)
            driver.find_element(By.ID, "storage-save").click()
            wait.until(EC.text_to_be_present_in_element((By.CSS_SELECTOR, "#storage-tab-content [role=status]"), "saved"))
            driver.refresh()
            wait.until(EC.element_to_be_clickable((By.ID, "storage-worker")))
            self.assertEqual(Select(driver.find_element(By.ID, "storage-worker")).first_selected_option.text, "Mounted")
            self.assertIn(
                "Return to orchestrator", Select(driver.find_element(By.ID, "storage-vast")).first_selected_option.text
            )

        self.for_each_browser("storage_directory", scenario)

    def test_r2_and_hub_target_setup(self):
        def scenario(driver, _browser):
            wait = WebDriverWait(driver, 15)
            self.open_storage(driver, ".hero-actions .btn-primary")
            driver.execute_script(
                r"""
                const original = window.fetch;
                window.providerCalls = [];
                window.fetch = (url, options = {}) => {
                    if (!/^\/api\/storage\/(r2|hub)\//.test(url)) return original(url, options);
                    const body = JSON.parse(options.body || '{}');
                    window.providerCalls.push({url, body});
                    const account = '1'.repeat(32);
                    if (url.endsWith('r2/account')) return Promise.resolve(Response.json({account}));
                    if (url.includes('r2/buckets?')) {
                        if (!window.providerCalls.some(call => call.url.endsWith('r2/account')))
                            return Promise.resolve(Response.json({error:'Connect a Cloudflare account.'}, {status:409}));
                        return Promise.resolve(Response.json({account, buckets:['existing']}));
                    }
                    if (url.endsWith('r2/buckets')) return Promise.resolve(Response.json({bucket:body.bucket}));
                    if (url.endsWith('r2/targets')) {
                        const data = Alpine.$data(document.querySelector('#storage-tab-content')).settings;
                        return Promise.resolve(Response.json({...data, destinations:[...data.destinations,
                            {name:body.name, kind:'s3', bucket:body.bucket, path:'', r2_jurisdiction:body.jurisdiction}]}));
                    }
                    if (url.endsWith('/namespaces')) return Promise.resolve(Response.json({namespaces:['person','team']}));
                    if (url.endsWith('/models')) return Promise.resolve(Response.json({repos:['team/existing']}));
                    if (url.endsWith('/create')) return Promise.resolve(Response.json({repo:'team/' + body.repo}));
                    throw Error('Unexpected request');
                };
            """
            )

            def click(text):
                item = wait.until(
                    EC.element_to_be_clickable(
                        (
                            By.XPATH,
                            f"//*[@id='storage-panel-targets']//button[normalize-space()='{text}' or strong='{text}']",
                        )
                    )
                )
                driver.execute_script("arguments[0].scrollIntoView({block:'center'})", item)
                item.click()

            click("+ S3")
            self.assertFalse(driver.find_elements(By.CSS_SELECTOR, "#storage-panel-targets [x-model='accountToken']"))
            click("Cancel")
            click("+ Cloudflare R2")
            driver.find_element(By.ID, "storage-name").send_keys("R2 test")
            wait.until(
                EC.text_to_be_present_in_element(
                    (By.CSS_SELECTOR, "#storage-tab-content [role=alert]"), "Connect a Cloudflare account"
                )
            )
            driver.find_element(By.CSS_SELECTOR, "[x-model='accountId']").send_keys("1" * 32)
            driver.find_element(By.CSS_SELECTOR, "[x-model='accountToken']").send_keys("account-fixture")
            click("Save token and list buckets")
            bucket = Select(wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "[x-model='draft.bucket']"))))
            bucket.select_by_visible_text("existing")
            driver.find_element(By.CSS_SELECTOR, "[aria-label='New bucket name']").send_keys("new-bucket")
            click("Create bucket")
            wait.until(lambda _: bucket.first_selected_option.text == "new-bucket")
            click("Save target")
            row = wait.until(EC.visibility_of_element_located((By.XPATH, "//table//tr[th='R2 test']")))
            self.assertIn("Cloudflare R2", row.text)
            self.assertIn("s3://new-bucket/", row.text)
            click("+ Hugging Face Hub")
            Select(wait.until(EC.visibility_of_element_located((By.CSS_SELECTOR, "[x-model='namespace']")))).select_by_value(
                "team"
            )
            existing = wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "option[value='team/existing']")))
            Select(existing.find_element(By.XPATH, "..")).select_by_value("team/existing")
            driver.find_element(By.CSS_SELECTOR, "[aria-label='New model name']").send_keys("new-model")
            click("Create private model")
            repo = driver.find_element(By.CSS_SELECTOR, "[x-model='draft.repo']")
            wait.until(lambda _: repo.get_attribute("value") == "team/new-model")

        self.for_each_browser("storage_provider_setup", scenario)

    def test_review_cache_removal(self):
        def scenario(driver, _browser):
            self.open_storage(driver)
            wait = WebDriverWait(driver, 15)
            wait.until(EC.element_to_be_clickable((By.ID, "storage-tab-cache"))).click()
            scan = wait.until(EC.element_to_be_clickable((By.ID, "cache-scan")))
            driver.execute_script(
                """
                const original = window.fetch;
                window.cacheCommands = [];
                window.fetch = (url, options) => {
                    if (typeof url !== 'string' || !url.startsWith('/api/storage/model-cache')) return original(url, options);
                    const data = JSON.parse(options.body);
                    window.cacheCommands.push(data);
                    const revisions = window.cacheCommands.some(c => c.action === 'delete') ? [] :
                        [{model:'team/model',revision:'a'.repeat(40),size:2**30, refs:['main']}];
                    return Promise.resolve(Response.json({revisions,confirmation:'approved',bytes:2**30}));
                };
            """
            )

            def click(button):
                driver.execute_script("arguments[0].scrollIntoView({block:'center'})", button)
                button.click()

            click(scan)
            review = wait.until(EC.element_to_be_clickable((By.XPATH, "//button[normalize-space()='Review removal']")))
            self.assertFalse(driver.find_element(By.ID, "cache-select-all").is_displayed())
            self.assertFalse(driver.find_element(By.CSS_SELECTOR, ".cache-entry input").is_displayed())
            self.assertFalse(driver.find_element(By.CSS_SELECTOR, ".model-cache nav").is_displayed())
            click(review)
            alert = wait.until(EC.alert_is_present())
            self.assertIn("team/model", alert.text)
            alert.dismiss()
            self.assertEqual(driver.execute_script("return window.cacheCommands.map(c=>c.action)"), ["list", "preview"])
            click(review)
            wait.until(EC.alert_is_present()).accept()
            wait.until(EC.text_to_be_present_in_element((By.ID, "storage-tab-content"), "No cached model revisions"))
            self.assertEqual(driver.execute_script("return window.cacheCommands[3].confirmation"), "approved")

        self.for_each_browser("storage_cache_removal", scenario)

    def test_filter_and_remove_cache_revisions_across_pages(self):
        def scenario(driver, _browser):
            self.open_storage(driver)
            wait = WebDriverWait(driver, 15)
            wait.until(EC.element_to_be_clickable((By.ID, "storage-tab-cache"))).click()
            scan = wait.until(EC.element_to_be_clickable((By.ID, "cache-scan")))
            if "collapsed" not in driver.find_element(By.CSS_SELECTOR, ".event-dock").get_attribute("class").split():
                driver.find_element(By.CSS_SELECTOR, '[aria-label="Toggle events panel"]').click()
            wait.until(lambda browser: browser.find_element(By.CSS_SELECTOR, ".event-dock").size["height"] <= 57)
            driver.execute_script(
                """
                const original = window.fetch;
                window.cacheCommands = [];
                let revisions = Array.from({length: 13}, (_, i) => ({
                    model: 'team/model-' + i, revision: String(i).padStart(40, 'a'),
                    size: 2**30, refs: [i < 12 ? 'release' : 'main']
                }));
                window.fetch = (url, options) => {
                    if (typeof url !== 'string' || !url.startsWith('/api/storage/model-cache')) return original(url, options);
                    const data = JSON.parse(options.body);
                    window.cacheCommands.push(data);
                    if (data.action === 'delete') {
                        revisions = revisions.filter(r => !data.targets.some(t => t.revision === r.revision));
                    }
                    return Promise.resolve(Response.json({revisions, supports_bulk:true, confirmation:'batch', bytes:2**30}));
                };
                """
            )

            def click(element):
                wait.until(EC.element_to_be_clickable(element))
                driver.execute_script("arguments[0].scrollIntoView({block:'center', behavior:'instant'})", element)
                element.click()

            def entries():
                return driver.find_elements(By.CSS_SELECTOR, ".cache-entry input")

            click(scan)
            search = wait.until(EC.visibility_of_element_located((By.ID, "cache-filter")))
            panel = driver.find_element(By.CSS_SELECTOR, ".model-cache")
            select_all = panel.find_element(By.ID, "cache-select-all")
            select_matches = panel.find_element(By.ID, "cache-select-matches")
            clear = panel.find_element(By.ID, "cache-clear-selection")
            previous_page = panel.find_element(By.XPATH, ".//button[normalize-space()='Previous']")
            remove = panel.find_element(By.ID, "cache-remove-selected")
            next_page = panel.find_element(By.XPATH, ".//button[normalize-space()='Next']")
            wait.until(lambda _: len(entries()) == 10)
            self.assert_theme_styles(
                driver,
                panel,
                {
                    ".cache-entry": {"color": "var(--text-primary)", "borderBottomColor": "var(--border-soft)"},
                    ".cache-meta, .cache-meta code": {"color": "var(--text-secondary)"},
                    ".cache-toolbar": {"backgroundColor": "var(--field-bg)"},
                },
            )
            click(entries()[0])
            click(entries()[2])
            self.assertTrue(select_all.get_property("indeterminate"))
            click(remove)
            alert = wait.until(EC.alert_is_present())
            self.assertIn("2 cached revisions", alert.text)
            self.assertIn("team/model-2", alert.text)
            self.assertIn("1 GiB", alert.text)
            alert.dismiss()
            self.assertEqual(driver.execute_script("return window.cacheCommands.map(c=>c.action)"), ["list", "preview"])
            click(next_page)
            wait.until(lambda _: len(entries()) == 3)
            self.assertEqual(remove.text, "Remove selected (2)")
            self.assertFalse(select_all.is_selected())
            self.assertFalse(select_all.get_property("indeterminate"))
            self.assertFalse(next_page.is_enabled())
            click(entries()[1])
            click(previous_page)
            wait.until(lambda _: len(entries()) == 10)
            self.assertEqual([i for i, entry in enumerate(entries()) if entry.is_selected()], [0, 2])
            self.assertTrue(select_all.get_property("indeterminate"))
            wait.until(EC.invisibility_of_element(select_matches))
            click(select_all)
            self.assertEqual(remove.text, "Remove selected (11)")
            wait.until(lambda _: select_matches.text == "Select all 13 revisions")
            click(select_all)
            self.assertEqual(remove.text, "Remove selected (1)")
            click(next_page)
            wait.until(lambda _: len(entries()) == 3)
            self.assertTrue(entries()[1].is_selected())
            click(clear)
            self.assertFalse(any(entry.is_selected() for entry in entries()))
            self.assertFalse(remove.is_enabled())
            search.send_keys("missing")
            wait.until(lambda _: "No cached revisions match" in panel.text)
            search.clear()
            search.send_keys("TEAM/MODEL-12")
            wait.until(lambda _: len(entries()) == 1)
            search.clear()
            search.send_keys("aaaa11")
            wait.until(lambda _: "team/model-11" in panel.text)
            click(select_all)
            search.clear()
            search.send_keys("RELEASE")
            wait.until(lambda _: len(entries()) == 10)
            self.assertFalse(remove.is_enabled())
            click(next_page)
            wait.until(lambda _: len(entries()) == 2)
            click(select_all)
            self.assertTrue(all(entry.is_selected() for entry in entries()))
            wait.until(lambda _: select_matches.text == "Select all 12 matches")
            click(select_matches)
            self.assertEqual(remove.text, "Remove selected (12)")
            wait.until(EC.invisibility_of_element(select_matches))
            click(previous_page)
            wait.until(lambda _: len(entries()) == 10)
            self.assertTrue(select_all.is_selected())
            self.assertTrue(all(entry.is_selected() for entry in entries()))
            click(remove)
            alert = wait.until(EC.alert_is_present())
            self.assertIn("12 cached revisions", alert.text)
            alert.accept()
            wait.until(lambda _: "0 of 1 revisions" in panel.text)
            self.assertIn("No cached revisions match", panel.text)
            panel.find_element(By.ID, "cache-filter").send_keys(Keys.ESCAPE)
            wait.until(lambda _: len(entries()) == 1)
            self.assertIn("team/model-12", panel.text)
            self.assertFalse(panel.find_element(By.ID, "cache-remove-selected").is_enabled())
            self.assertFalse(any(entry.is_selected() for entry in entries()))
            commands = driver.execute_script("return window.cacheCommands")
            self.assertEqual([c["action"] for c in commands], ["list", "preview", "preview", "delete", "list"])
            self.assertEqual(commands[3]["targets"], commands[2]["targets"])
            self.assertEqual([t["model"] for t in commands[3]["targets"]], [f"team/model-{i}" for i in range(12)])
            self.assertEqual(commands[3]["confirmation"], "batch")
            click(panel.find_element(By.ID, "cache-select-all"))
            self.assertTrue(all(entry.is_selected() for entry in entries()))
            click(scan)
            wait.until(EC.text_to_be_present_in_element((By.ID, "cache-remove-selected"), "Remove selected (0)"))
            self.assertFalse(panel.find_element(By.ID, "cache-remove-selected").is_enabled())
            self.assertFalse(any(entry.is_selected() for entry in entries()))

        self.for_each_browser("storage_cache_bulk", scenario)
