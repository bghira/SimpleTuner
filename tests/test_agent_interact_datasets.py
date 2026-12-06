import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from simpletuner.simpletuner_sdk.server.routes import datasets as dataset_routes
from simpletuner.simpletuner_sdk.server.services.agents import interact_datasets as browser
from simpletuner.simpletuner_sdk.server.services.agents.interact import InteractError, environment_context
from simpletuner.simpletuner_sdk.server.services.configs_service import CONFIGS_SERVICE


class InteractDatasetTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temporary).resolve()
        self.dataset_root = self.root / "datasets"
        self.dataset_root.mkdir()
        self.config_root = self.root / "configs"
        self.config_root.mkdir()
        self.dataloader = self.config_root / "dataloader.json"
        self.config = {"--data_backend_config": str(self.dataloader)}
        self.enterContext(
            patch.object(CONFIGS_SERVICE, "_get_store", return_value=SimpleNamespace(config_dir=self.config_root))
        )
        self.enterContext(patch.object(CONFIGS_SERVICE, "get_config", return_value={"config": self.config}))
        self.local_policy = self.enterContext(
            patch.object(dataset_routes, "_dataset_browse_scope", return_value=(str(self.dataset_root), False))
        )

    def write(self, *entries):
        self.dataloader.write_text(json.dumps(entries), encoding="utf-8")

    def scope(self, backend_id):
        return browser.dataset_context(self.config)["dataset_scopes"][backend_id]

    def test_opt_in_and_allowlist(self):
        local = self.dataset_root / "example images"
        self.write(
            {
                "id": "photos",
                "instance_data_dir": str(local),
                "resolution": 1024,
                "dataset_type": "image",
                "cache_dir_vae": str(local / "vae"),
            },
            {
                "id": "remote",
                "type": "aws",
                "aws_bucket_name": "sample-datasets",
                "aws_data_prefix": ["photos/train/", "photos?X-Amz-Signature=secret-marker", {"private": "secret-marker"}],
                "instance_data_dir": "https://user:secret-marker@server/sample",
                "aws_endpoint_url": "https://server/",
                "aws_access_key_id": "secret-marker",
                "aws_secret_access_key": "secret-marker",
                "aws_session_token": "secret-marker",
                "custom": {"resolution": "secret-marker"},
            },
            {"id": "web", "type": "webshart", "webshart_source": "s3://user:secret-marker@bucket/prefix"},
            {"id": "csv", "type": "csv", "csv_file": "https://server/secret-marker/file.csv?signature=abc"},
            {
                "id": "hub",
                "type": "huggingface",
                "huggingface": {"dataset_name": "sample/images", "token": "secret-marker"},
                "cache_dir": "https://server/cache?token=secret-marker",
            },
        )
        with patch.object(CONFIGS_SERVICE, "read_data_backend_file", wraps=CONFIGS_SERVICE.read_data_backend_file) as read:
            self.assertNotIn("datasets", environment_context("example"))
            read.assert_not_called()
            context = environment_context("example", include_datasets=True)
            read.assert_called_once()
        scopes = context.pop("dataset_scopes")
        self.assertEqual(set(scopes), {"photos", "remote"})
        self.assertEqual(context["datasets"][0]["paths"], [str(local)])
        self.assertEqual(context["datasets"][0]["resolution"], 1024)
        self.assertEqual(context["datasets"][0]["cache_dir_vae"], str(local / "vae"))
        self.assertEqual(context["datasets"][1]["paths"], ["photos/train/"])
        self.assertEqual(context["datasets"][4]["dataset_name"], "sample/images")
        self.assertNotIn("secret-marker", json.dumps(context))

    def test_saved_config_cannot_escape_allowed_directories(self):
        outside = self.root / "outside.json"
        outside.write_text('[{"id": "outside", "instance_data_dir": "secret-marker"}]')
        self.dataloader.symlink_to(outside)
        context = browser.dataset_context(self.config)
        self.assertEqual(context["datasets"], [])
        self.assertIn("unavailable", context["dataset_notice"])
        self.assertNotIn("secret-marker", json.dumps(context))

    def test_context_budget_limits_the_scopes_to_shared_data(self):
        self.write(*[{"id": f"photos-{i}", "instance_data_dir": "🚲" * 1000} for i in range(24)])
        context = browser.dataset_context(self.config)
        self.assertLessEqual(len(json.dumps(context["datasets"])), browser.MAX_CONTEXT)
        self.assertIn("dataset_notice", context)
        self.assertEqual(set(context["dataset_scopes"]), {item["id"] for item in context["datasets"]})
        self.assertTrue(browser._safe_path(r"C:\\Datasets\\Ordinary Folder", local=True))
        self.assertFalse(browser._safe_path(r"https://secret-marker@host", local=True))

    def test_missing_local_path_files_pagination_and_symlink_scope(self):
        folder = self.dataset_root / "alternate"
        folder.mkdir()
        file = self.dataset_root / "manifest.csv"
        file.touch()
        outside = self.root / "outside"
        outside.mkdir()
        (self.dataset_root / "escaped").symlink_to(outside)
        (self.dataset_root / ".env").touch()
        self.write({"id": "photos", "instance_data_dir": str(self.dataset_root / "missing")})
        scope = self.scope("photos")
        with patch.object(browser, "MAX_ENTRIES", 1):
            listing = browser.browse_dataset_path("example", "photos", scope=scope)
            self.assertIn("unavailable", listing["notice"])
            self.assertFalse(listing["canGoUp"])
            self.assertEqual(listing["selectionPath"], str(self.dataset_root))
            choices = [*listing["directories"], *listing["files"]]
            while cursor := listing["nextCursor"]:
                listing = browser.browse_dataset_path(
                    "example", "photos", str(self.dataset_root), scope=scope, cursor=cursor
                )
                choices.extend([*listing["directories"], *listing["files"]])
        self.assertEqual({item["path"] for item in choices}, {str(folder), str(file)})
        self.assertEqual(browser.validate_dataset_path("example", "photos", str(file), scope=scope), str(file))
        for path in (str(outside), str(self.dataset_root / "escaped"), str(self.dataset_root / "../outside")):
            with self.subTest(path=path), self.assertRaises(InteractError) as caught:
                browser.browse_dataset_path("example", "photos", path, scope=scope)
            self.assertEqual(caught.exception.status, 403)
        self.local_policy.return_value = (str(self.root), False)
        with self.assertRaises(InteractError) as caught:
            browser.browse_dataset_path("example", "photos", scope=scope)
        self.assertEqual(caught.exception.status, 409)

    def test_local_csv_browses_folders_but_only_accepts_manifests(self):
        folder = self.dataset_root / "example"
        folder.mkdir()
        csv_file = folder / "manifest.CSV"
        csv_file.touch()
        self.write({"id": "manifest", "type": "csv", "csv_file": str(csv_file)})
        scope = self.scope("manifest")
        listing = browser.browse_dataset_path("example", "manifest", scope=scope)
        self.assertEqual(listing["currentPath"], str(folder))
        self.assertIsNone(listing["selectionPath"])
        self.assertEqual(listing["files"], [{"name": csv_file.name, "path": str(csv_file)}])
        self.assertEqual(browser.validate_dataset_path("example", "manifest", str(csv_file), scope=scope), str(csv_file))
        with self.assertRaises(InteractError):
            browser.validate_dataset_path("example", "manifest", str(folder), scope=scope)

    def test_s3_lists_saved_bucket_and_paginates_without_revealing_credentials(self):
        entry = {
            "id": "photos",
            "type": "aws",
            "aws_bucket_name": "bucket-datasets",
            "aws_data_prefix": "missing/",
            "aws_endpoint_url": "https://saved-endpoint",
            "aws_secret_access_key": "secret-marker",
        }
        self.write(entry)
        scope = self.scope("photos")
        client = Mock()
        client.list_objects_v2.side_effect = [
            {},
            {
                "CommonPrefixes": [{"Prefix": "alternate/"}],
                "Contents": [{"Key": "manifest.csv"}, {"Key": "signature?token=secret-marker"}],
                "IsTruncated": True,
                "NextContinuationToken": "next-page",
            },
            {"CommonPrefixes": [{"Prefix": "last/"}]},
            {"Contents": [{"Key": "manifest.csv"}]},
            {"CommonPrefixes": [{"Prefix": "alternate/"}]},
        ]
        with patch.object(browser, "_s3_client", return_value=client) as connect:
            listing = browser.browse_dataset_path("example", "photos", scope=scope)
            self.assertEqual(listing["currentPath"], "")
            self.assertEqual(listing["selectionPath"], "/")
            self.assertEqual(listing["directories"], [{"name": "alternate", "path": "alternate/"}])
            self.assertEqual(listing["files"], [{"name": "manifest.csv", "path": "manifest.csv"}])
            self.assertIn("not found", listing["notice"])
            second = browser.browse_dataset_path("example", "photos", "", scope=scope, cursor=listing["nextCursor"])
            self.assertEqual(second["directories"], [{"name": "last", "path": "last/"}])
            self.assertEqual(browser.validate_dataset_path("example", "photos", "manifest.csv", scope=scope), "manifest.csv")
            self.assertEqual(browser.validate_dataset_path("example", "photos", "/", scope=scope), "")
            self.assertNotIn("secret-marker", json.dumps(listing))
            self.assertEqual(client.list_objects_v2.call_args_list[2].kwargs["ContinuationToken"], "next-page")
            self.assertTrue(
                all(call.kwargs["Bucket"] == "bucket-datasets" for call in client.list_objects_v2.call_args_list)
            )
            for path in ("s3://other-bucket/evil", "../evil", "evil?X-Amz-Credential=leak"):
                with self.assertRaises(InteractError):
                    browser.browse_dataset_path("example", "photos", path, scope=scope)
            self.assertEqual(connect.call_count, 4)
            self.write({**entry, "aws_endpoint_url": "https://changed"})
            with self.assertRaises(InteractError) as caught:
                browser.browse_dataset_path("example", "photos", scope=scope)
            self.assertEqual(caught.exception.status, 409)
            self.assertEqual(connect.call_count, 4)

    def test_unsupported_or_ambiguous_backends_do_not_get_browse_scopes(self):
        self.write(
            {"id": "hub", "type": "huggingface"},
            {"id": "ambiguous", "type": "local"},
            {"id": "ambiguous", "type": "local"},
            {"id": "disabled", "type": "local", "disable": True},
        )
        context = browser.dataset_context(self.config)
        self.assertFalse(any(item["can_browse"] for item in context["datasets"]))
        self.assertEqual(context["dataset_scopes"], {})
        with self.assertRaises(InteractError):
            browser.browse_dataset_path("example", "hub", scope="never-issued")


if __name__ == "__main__":
    unittest.main()
