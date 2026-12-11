"""Tests for resolving a model repository without borrowing another account's identity."""

import unittest
from unittest.mock import patch

from simpletuner.helpers.publishing.hub_destination import HubModelDestination, displayable_output_url
from simpletuner.simpletuner_sdk.server.routes.cloud.helpers import enrich_jobs_with_queue_info


class HubModelDestinationTests(unittest.TestCase):
    def test_bare_name_uses_the_identity_of_the_explicit_token(self):
        with patch("simpletuner.helpers.publishing.hub_destination.HfApi") as api:
            api.return_value.whoami.return_value = {"name": "publisher"}
            target = HubModelDestination.resolve("example-model", token="fixture-token")

        api.return_value.whoami.assert_called_once_with(token="fixture-token")
        self.assertEqual(target.repo_id, "publisher/example-model")
        self.assertEqual(target.url, "https://huggingface.co/publisher/example-model")

    def test_org_repo_and_hub_url_do_not_resolve_against_the_token_owner(self):
        with patch("simpletuner.helpers.publishing.hub_destination.HfApi") as api:
            for value in (
                "studio/example-model",
                "https://huggingface.co/studio/example-model/",
                "hf.co/studio/example-model",
            ):
                with self.subTest(value=value):
                    target = HubModelDestination.resolve(value, token="fixture-token")
                    self.assertEqual(target.repo_id, "studio/example-model")
        api.assert_not_called()

    def test_bad_host_invalid_repo_or_missing_identity_does_not_produce_a_url(self):
        for value in ("https://example.com/studio/example-model", "studio/example-model/tree/main", ""):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Use a Hugging Face model repo ID"):
                HubModelDestination.resolve(value, token="fixture-token")
        with patch("simpletuner.helpers.publishing.hub_destination.HfApi") as api:
            api.return_value.whoami.return_value = {}
            with self.assertRaisesRegex(ValueError, "does not identify a username"):
                HubModelDestination.resolve("example-model", token="fixture-token")

    def test_legacy_hub_url_is_not_an_authoritative_output(self):
        self.assertIsNone(displayable_output_url("https://huggingface.co/example-model"))
        self.assertEqual(
            displayable_output_url("https://huggingface.co/studio/example-model"),
            "https://huggingface.co/studio/example-model",
        )
        self.assertEqual(displayable_output_url("s3://bucket/output"), "s3://bucket/output")
        self.assertEqual(
            displayable_output_url("https://replicate.delivery/checkpoint"), "https://replicate.delivery/checkpoint"
        )


class LegacyHubOutputTests(unittest.IsolatedAsyncioTestCase):
    async def test_job_details_do_not_link_an_unqualified_repo(self):
        job = {"provider": "replicate", "status": "completed", "output_url": "https://huggingface.co/example-model"}
        result = await enrich_jobs_with_queue_info([job])
        self.assertIsNone(result[0]["output_url"])
        self.assertEqual(job["output_url"], "https://huggingface.co/example-model")
