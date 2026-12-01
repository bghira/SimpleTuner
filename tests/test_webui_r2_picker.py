import json

from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import Select, WebDriverWait

from tests.pages.trainer_page import TrainerPage
from tests.webui_test_base import WebUITestCase


class R2PickerTestCase(WebUITestCase):
    MAX_BROWSERS = 1

    def test_choose_bucket_updates_only_storage_fields(self):
        self.seed_defaults()
        config = self.config_dir / "default" / "multidatabackend.json"
        config.write_text(
            json.dumps(
                [
                    {
                        "id": "images",
                        "type": "aws",
                        "dataset_type": "image",
                        "aws_bucket_name": "original",
                        "aws_data_prefix": "prefix/",
                    }
                ]
            )
        )

        def scenario(driver, _browser):
            page = TrainerPage(driver, base_url=self.base_url)
            page.navigate_to_trainer()
            self.dismiss_onboarding(driver)
            page.switch_to_datasets_tab()
            page.wait_for_tab("datasets")
            driver.execute_script(
                """
                document.querySelector('#datasets-tab-content .hero-dismiss-btn')?.click();
                Alpine.store('cloudAuth').authStatus.inUse=true;
                Alpine.store('cloudAuth').currentUser={is_admin:true,username:'operator'};
                const wrapper=document.querySelector('[data-dataset-id="images"]').closest('.dataset-list-item-wrapper');
                const toggle=wrapper.querySelector('.list-item-toggle');
                if (toggle.getAttribute('aria-expanded') !== 'true') toggle.click();
                const original=window.fetch.bind(window);
                window.fetch = (url,opts) => typeof url==='string' && url.includes('/r2-buckets?')
                    ? Promise.resolve(Response.json({buckets:['training'],endpoint:'https://account.r2.cloudflarestorage.com'}))
                    : original(url,opts);
            """
            )
            driver.execute_script(
                """
                const row=document.querySelector('[data-dataset-id="images"]').closest('.dataset-list-item-wrapper');
                [...row.querySelectorAll('button')].find(b=>b.textContent.trim()==='Storage').click();
            """
            )
            wait = WebDriverWait(driver, 10)
            details = wait.until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, ".dataset-list-item-expanded .r2-picker"))
            )
            for selector in ("summary", "button"):
                button = details.find_element(By.CSS_SELECTOR, selector)
                driver.execute_script("arguments[0].scrollIntoView({block:'center'})", button)
                button.click()
            select = wait.until(
                EC.visibility_of_element_located((By.CSS_SELECTOR, ".dataset-list-item-expanded .r2-buckets"))
            )
            Select(select).select_by_visible_text("training")
            dataset = driver.execute_script(
                "return Alpine.store('trainer').prepareDatasetsForSave().find(d=>d.id==='images')"
            )
            self.assertEqual(
                (dataset["aws_bucket_name"], dataset["aws_region_name"], dataset["aws_data_prefix"]),
                ("training", "auto", "prefix/"),
            )
            self.assertEqual(dataset["aws_endpoint_url"], "https://account.r2.cloudflarestorage.com")
            self.assertTrue(driver.execute_script("return Alpine.store('trainer').hasUnsavedChanges"))

        self.for_each_browser("r2_picker", scenario)
