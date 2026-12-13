"""Webhook connectivity testing service.

Provides pre-flight webhook checks to avoid expensive GPU job failures
due to unreachable webhook endpoints.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import httpx

logger = logging.getLogger(__name__)


@dataclass
class WebhookTestResult:
    """Result of a webhook connectivity test."""

    success: bool
    latency_ms: Optional[float] = None
    status_code: Optional[int] = None
    error: Optional[str] = None
    provider_method: str = "direct"
    details: Optional[Dict[str, Any]] = None
    prediction_id: Optional[str] = None


class WebhookTestService:
    """Tests webhook connectivity before expensive cloud training jobs."""

    def __init__(self, timeout: float = 30.0):
        """Initialize the service.

        Args:
            timeout: Default timeout for webhook tests in seconds.
        """
        self.default_timeout = timeout

    async def test_webhook(
        self,
        webhook_url: str,
        provider: str = "generic",
        timeout: Optional[float] = None,
        force_method: Optional[str] = None,
        user=None,
    ) -> WebhookTestResult:
        """Run a direct check unless a metered Replicate check is explicitly requested."""
        timeout = timeout or self.default_timeout
        if force_method == "replicate_cog":
            return await self.external(webhook_url, user, min(timeout, 120.0))
        return await self._test_direct(webhook_url, timeout)

    async def external(self, webhook_url, user, timeout=30.0):
        from .approval.rules_engine import ApprovalRulesEngine, EvaluationContext
        from .container import get_job_store
        from .credential_resolver import get_credential_resolver
        from .http_client import get_async_client
        from .replicate_client import managed_replicate_webhook
        from .spending import BudgetDenied

        result = WebhookTestResult(False, provider_method="replicate_cog")
        if not user or not user.has_permission("job.submit"):
            result.error = "Submitting a paid webhook check requires job.submit."
            return result
        store = get_job_store()
        config = await store.get_provider_config("replicate")
        rate = config.get("hardware_info", {}).get("cpu", {}).get("cost_per_second")
        if rate is None:
            result.error = "Set the Replicate CPU rate for external checks or use the direct test."
            return result
        token = await get_credential_resolver().get_replicate_token(user.id)
        if not token:
            result.error = "No Replicate credential configured"
            return result

        api = "https://api.replicate.com/v1"
        headers = {"Authorization": f"Bearer {token}"}
        model = config.get("webhook_check_model", "simpletuner/webhook-check")
        estimate = rate * timeout
        context = EvaluationContext(
            user.id,
            ["admin"] if user.is_admin else [level.name for level in user.levels],
            estimated_cost=estimate,
            hardware_type="cpu",
            config_name=model,
        )
        if (await ApprovalRulesEngine(job_store=store).evaluate(context)).requires_approval:
            result.error = "This diagnostic requires approval. Use the direct test."
            return result
        try:
            async with get_async_client(timeout=120.0) as client:
                async with store.spending.authorize("replicate", user.id, estimate):
                    info = await client.get(f"{api}/models/{model}", headers=headers)
                    info.raise_for_status()
                    version = info.json()["latest_version"]["id"]
                    payload = {
                        "version": version,
                        "input": {
                            "webhook_url": managed_replicate_webhook(webhook_url, probe=True) or webhook_url,
                            "timeout_seconds": timeout,
                        },
                    }
                    response = await client.post(f"{api}/predictions", headers=headers, json=payload)
                    response.raise_for_status()
                    key = result.prediction_id = response.json()["id"]
                    await store.spending.track("replicate", key, user.id, rate * 3600, committed=estimate)

                deadline = time.monotonic() + timeout + 30
                amount = estimate
                try:
                    while time.monotonic() < deadline:
                        response = await client.get(f"{api}/predictions/{key}", headers=headers)
                        response.raise_for_status()
                        data = response.json()
                        if data["status"] in ("succeeded", "failed", "canceled", "cancelled"):
                            seconds = (data.get("metrics") or {}).get("predict_time")
                            if seconds is not None:
                                amount = rate * seconds
                            output = data.get("output") or {}
                            result.success = data["status"] == "succeeded" and bool(output.get("success"))
                            result.error = data.get("error") or output.get("error")
                            result.latency_ms = output.get("latency_ms")
                            result.status_code = output.get("status_code")
                            result.details = output.get("details")
                            return result
                        await asyncio.sleep(1)
                    result.error = "Webhook test timed out"
                finally:
                    await store.spending.observe("replicate", key, None, amount=amount)
        except BudgetDenied as exc:
            result.error = str(exc)
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            logger.exception("Replicate webhook check failed")
            result.error = "External webhook check failed"
        return result

    async def _test_direct(
        self,
        webhook_url: str,
        timeout: float,
    ) -> WebhookTestResult:
        """Test webhook with direct HTTP POST.

        Sends a test payload directly to the webhook URL to verify
        connectivity without using cloud resources.

        Args:
            webhook_url: The webhook URL to test.
            timeout: Request timeout in seconds.

        Returns:
            WebhookTestResult with test outcome.
        """
        test_payload = {
            "event": "webhook_check",
            "status": "test",
            "message": "SimpleTuner webhook connectivity test",
            "timestamp": time.time(),
        }

        result = WebhookTestResult(
            success=False,
            provider_method="direct",
            details={"webhook_url": webhook_url, "timeout_seconds": timeout},
        )

        start_time = time.perf_counter()

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(
                    webhook_url,
                    json=test_payload,
                    headers={
                        "Content-Type": "application/json",
                        "X-SimpleTuner-Event": "webhook_check",
                    },
                )

            elapsed_ms = (time.perf_counter() - start_time) * 1000
            result.latency_ms = round(elapsed_ms, 2)
            result.status_code = response.status_code

            if 200 <= response.status_code < 300:
                result.success = True
            else:
                result.error = f"HTTP {response.status_code}: {response.reason_phrase}"

        except httpx.ConnectError as exc:
            result.error = f"Connection failed: {exc}"
            if result.details:
                result.details["error_type"] = "connect_error"

        except httpx.TimeoutException:
            result.error = f"Request timed out after {timeout}s"
            if result.details:
                result.details["error_type"] = "timeout"

        except httpx.RequestError as exc:
            result.error = f"Request error: {exc}"
            if result.details:
                result.details["error_type"] = "request_error"

        except Exception as exc:
            result.error = f"Unexpected error: {type(exc).__name__}: {exc}"
            if result.details:
                result.details["error_type"] = "unexpected"

        return result


# Singleton instance
_service: Optional[WebhookTestService] = None


def get_webhook_test_service() -> WebhookTestService:
    """Get the singleton webhook test service instance."""
    global _service
    if _service is None:
        _service = WebhookTestService()
    return _service
