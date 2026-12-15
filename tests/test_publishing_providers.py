import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from botocore.compat import HTTPHeaders

from simpletuner.helpers.publishing.providers.azure_blob import AzureBlobPublishingProvider
from simpletuner.helpers.publishing.providers.dropbox import DropboxPublishingProvider
from simpletuner.helpers.publishing.providers.s3 import S3PublishingProvider


class TestS3Provider(unittest.TestCase):
    def setUp(self):
        self.config = {
            "provider": "s3",
            "bucket": "test-bucket",
            "access_key": "acc",
            "secret_key": "sec",
            "region": "us-east-1",
            "name": "TestS3",
        }

    def test_init(self):
        mock_boto3 = MagicMock()
        with patch.dict(sys.modules, {"boto3": mock_boto3}):
            provider = S3PublishingProvider(self.config)

            mock_boto3.session.Session.assert_called_with(
                aws_access_key_id="acc", aws_secret_access_key="sec", region_name="us-east-1"
            )
            mock_boto3.session.Session.return_value.client.assert_called_with("s3", endpoint_url=None, use_ssl=True)
            self.assertEqual(provider.bucket, "test-bucket")

    def test_publish_file(self):
        mock_boto3 = MagicMock()
        mock_session = mock_boto3.session.Session.return_value
        mock_client = mock_session.client.return_value

        with patch.dict(sys.modules, {"boto3": mock_boto3}):
            provider = S3PublishingProvider(self.config)

            with patch("pathlib.Path.is_file", return_value=True), patch("pathlib.Path.name", "test_file.txt"):

                # We need to mock _iter_files because it touches the filesystem
                with patch.object(provider, "_iter_files", return_value=[Path("test_file.txt")]):
                    result = provider.publish("test_file.txt")

            mock_client.upload_file.assert_called()
            # Check if the destination key is correct
            args, _ = mock_client.upload_file.call_args
            self.assertEqual(args[1], "test-bucket")
            self.assertTrue(args[2].endswith("test_file.txt"))
            self.assertIn("s3://test-bucket", result.uri)

    def test_endpoint_url(self):
        config = self.config.copy()
        config["endpoint_url"] = "https://custom.endpoint"

        mock_boto3 = MagicMock()

        with patch.dict(sys.modules, {"boto3": mock_boto3}):
            provider = S3PublishingProvider(config)
            mock_boto3.session.Session.return_value.client.assert_called_with(
                "s3", endpoint_url="https://custom.endpoint", use_ssl=True
            )

            # Also check URI generation with endpoint
            with patch.object(provider, "_iter_files", return_value=[Path("f.txt")]):
                result = provider.publish("f.txt")
                self.assertIn("https://custom.endpoint", result.uri)

    def test_public_base_url(self):
        config = self.config.copy()
        config["public_base_url"] = "https://cdn.example.com"

        mock_boto3 = MagicMock()

        with patch.dict(sys.modules, {"boto3": mock_boto3}):
            provider = S3PublishingProvider(config)

            with patch.object(provider, "_iter_files", return_value=[Path("f.txt")]):
                result = provider.publish("f.txt")
                # Should use public_base_url instead of s3:// or endpoint_url
                self.assertEqual(result.uri, "https://cdn.example.com/f.txt")

    def test_resolve_key_prefix_s3_uri(self):
        mock_boto3 = MagicMock()
        with patch.dict(sys.modules, {"boto3": mock_boto3}):
            provider = S3PublishingProvider(self.config)
            prefix = provider.resolve_key_prefix("s3://test-bucket/jobs/run/checkpoint-100")
            self.assertEqual(prefix, "jobs/run/checkpoint-100")

    def test_r2_checkpoint_can_be_restored_using_the_s3_publishing_config(self):
        config = {**self.config, "region": "auto", "endpoint_url": "https://account-id.r2.cloudflarestorage.com"}
        boto = MagicMock()
        client = boto.session.Session.return_value.client.return_value
        stored = {}

        def upload(file, bucket, key):
            stored[(bucket, key)] = Path(file).read_bytes()

        def download(bucket, key, file):
            Path(file).write_bytes(stored[(bucket, key)])

        client.upload_file.side_effect = upload
        client.get_object.side_effect = lambda Bucket, Key: {"Body": io.BytesIO(stored[(Bucket, Key)])}
        client.download_file.side_effect = download

        with patch.dict(sys.modules, {"boto3": boto}), tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint-100"
            checkpoint.mkdir()
            members = {"training_state.json": b'{"global_step": 100}', "optimizer.bin": b"optimizer-state"}
            for name, data in members.items():
                (checkpoint / name).write_bytes(data)
            manifest_name = "checkpoint_manifest.json"
            (checkpoint / manifest_name).write_text(json.dumps({"files": list(members)}))

            publisher = S3PublishingProvider(config)
            result = publisher.publish(checkpoint)
            self.assertEqual(result.uri, f"{config['endpoint_url']}/test-bucket/checkpoint-100")
            boto.session.Session.assert_called_with(aws_access_key_id="acc", aws_secret_access_key="sec", region_name="auto")
            boto.session.Session.return_value.client.assert_called_with(
                "s3", endpoint_url=config["endpoint_url"], use_ssl=True
            )

            replacement = S3PublishingProvider(config)
            target = Path(directory) / "replacement" / checkpoint.name
            for uri in (result.uri, "r2://test-bucket/checkpoint-100"):
                replacement.download_checkpoint(
                    key_prefix=replacement.resolve_key_prefix(uri), local_dir=target, manifest_filename=manifest_name
                )
                self.assertEqual({name: (target / name).read_bytes() for name in members}, members)

    def test_download_checkpoint_uses_manifest(self):
        manifest = {"files": ["training_state.json", "model.safetensors"], "metadata": {"model_family": "sdxl"}}
        mock_boto3 = MagicMock()
        mock_session = mock_boto3.session.Session.return_value
        mock_client = mock_session.client.return_value
        mock_client.get_object.return_value = {"Body": io.BytesIO(json.dumps(manifest).encode("utf-8"))}

        def fake_download_file(_bucket, _key, filename):
            Path(filename).parent.mkdir(parents=True, exist_ok=True)
            Path(filename).write_text("data")

        mock_client.download_file.side_effect = fake_download_file

        with patch.dict(sys.modules, {"boto3": mock_boto3}):
            provider = S3PublishingProvider(self.config)
            with tempfile.TemporaryDirectory() as tmpdir:
                result = provider.download_checkpoint(
                    key_prefix="jobs/run/checkpoint-100",
                    local_dir=tmpdir,
                    manifest_filename="checkpoint_manifest.json",
                )
                self.assertEqual(result["metadata"]["model_family"], "sdxl")
                self.assertTrue((Path(tmpdir) / "training_state.json").exists())
                self.assertTrue((Path(tmpdir) / "model.safetensors").exists())
                self.assertTrue((Path(tmpdir) / "checkpoint_manifest.json").exists())

    def test_server_upload_uses_custom_header_and_single_put(self):
        """Server publishing should use bearer headers without multipart calls."""
        config = self.config.copy()
        config.update(
            {
                "request_headers": {"X-SimpleTuner-Secret": "job-token"},
                "force_single_part": True,
            }
        )
        mock_boto3 = MagicMock()
        mock_client = mock_boto3.session.Session.return_value.client.return_value

        with patch.dict(sys.modules, {"boto3": mock_boto3}):
            provider = S3PublishingProvider(config)
            request = MagicMock(headers=HTTPHeaders())
            header_handler = mock_client.meta.events.register.call_args.args[1]
            header_handler(request)
            self.assertEqual(request.headers["X-SimpleTuner-Secret"], "job-token")

            with tempfile.TemporaryDirectory() as tmpdir:
                artifact = Path(tmpdir) / "model.safetensors"
                artifact.write_bytes(b"weights")
                provider.publish(artifact)

        mock_client.put_object.assert_called_once()
        mock_client.upload_file.assert_not_called()


class TestAzureProvider(unittest.TestCase):
    def setUp(self):
        self.config = {
            "provider": "azure_blob",
            "connection_string": "DefaultEndpointsProtocol=https;AccountName=test;AccountKey=key;EndpointSuffix=core.windows.net",
            "container": "test-container",
        }

    def test_init_connection_string(self):
        mock_azure = MagicMock()
        mock_service_client = mock_azure.storage.blob.BlobServiceClient
        mock_client_instance = mock_service_client.from_connection_string.return_value

        modules = {
            "azure": mock_azure,
            "azure.core": MagicMock(),
            "azure.core.exceptions": MagicMock(),
            "azure.storage": MagicMock(),
            "azure.storage.blob": mock_azure.storage.blob,
        }

        with patch.dict(sys.modules, modules):
            provider = AzureBlobPublishingProvider(self.config)

            mock_service_client.from_connection_string.assert_called_with(self.config["connection_string"])
            mock_client_instance.get_container_client.assert_called_with("test-container")

    def test_publish(self):
        mock_azure = MagicMock()
        mock_service_client = mock_azure.storage.blob.BlobServiceClient
        mock_client_instance = mock_service_client.from_connection_string.return_value
        mock_container_client = mock_client_instance.get_container_client.return_value
        mock_container_client.url = "https://test.blob.core.windows.net/test-container"

        modules = {
            "azure": mock_azure,
            "azure.core": MagicMock(),
            "azure.core.exceptions": MagicMock(),
            "azure.storage": MagicMock(),
            "azure.storage.blob": mock_azure.storage.blob,
        }

        with patch.dict(sys.modules, modules):
            provider = AzureBlobPublishingProvider(self.config)

            with patch("builtins.open", unittest.mock.mock_open(read_data=b"data")) as mock_file:
                with patch.object(provider, "_iter_files", return_value=[Path("test_file.txt")]):
                    result = provider.publish("test_file.txt")

            mock_container_client.upload_blob.assert_called()
            self.assertIn("https://test.blob.core.windows.net/test-container", result.uri)


class TestDropboxProvider(unittest.TestCase):
    def setUp(self):
        self.config = {"provider": "dropbox", "token": "test-token", "base_path": "/runs"}

    def test_init(self):
        mock_dropbox = MagicMock()
        with patch.dict(sys.modules, {"dropbox": mock_dropbox, "dropbox.files": MagicMock()}):
            provider = DropboxPublishingProvider(self.config)
            mock_dropbox.Dropbox.assert_called_with("test-token")

    def test_publish_simple(self):
        mock_dropbox = MagicMock()
        mock_dbx_instance = mock_dropbox.Dropbox.return_value
        mock_dbx_instance.sharing_create_shared_link_with_settings.return_value.url = "https://dbx.com/link"

        with patch.dict(sys.modules, {"dropbox": mock_dropbox, "dropbox.files": MagicMock()}):
            provider = DropboxPublishingProvider(self.config)

            # Mock file size to be small (simple upload)
            with (
                patch("pathlib.Path.stat") as mock_stat,
                patch("pathlib.Path.is_dir", return_value=False),
                patch("pathlib.Path.is_file", return_value=True),
            ):

                mock_stat.return_value.st_size = 100

                with patch("builtins.open", unittest.mock.mock_open(read_data=b"data")):
                    with patch.object(provider, "_iter_files", return_value=[Path("test_file.txt")]):
                        result = provider.publish("test_file.txt")

            mock_dbx_instance.files_upload.assert_called()
            self.assertEqual(result.uri, "https://dbx.com/link")


if __name__ == "__main__":
    unittest.main()
