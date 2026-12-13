"""Pause cloud submissions before uploads or paid operations."""

import json
from uuid import uuid4

from ..auth.credential_encryption import decrypt_credential, encrypt_credential
from ..auth.user_store import UserStore
from .approval_store import ApprovalStore
from .rules_engine import ApprovalRulesEngine, EvaluationContext


async def review_submission(command, ctx, submission, quota_reason):
    from ..commands.job_commands import SubmitJobData

    store = ApprovalStore(ctx.job_store._db_path.parent / "approval.db")
    engine = ApprovalRulesEngine(store, ctx.job_store)
    context = EvaluationContext(
        user_id=ctx.user_id,
        user_levels=["admin"] if command.user.is_admin else [level.name for level in command.user.levels],
        provider=submission.provider,
        hardware_type=submission.hardware_profile,
        config_name=submission.config_name,
        estimated_cost=submission.estimate,
    )
    match = await engine.evaluate(context)
    if command.approval:
        approved = command.approval
        if submission.estimate > approved.estimated_cost or submission.hardware_profile != approved.hardware_type:
            raise ValueError("Estimate or hardware changed. Submit again for review.")
        if match.requires_approval and match.matching_rule.id != approved.rule_id and approved.rule_id != 0:
            raise ValueError("Approval policy changed. Submit again for review.")
        if quota_reason and approved.rule_id != 0:
            raise ValueError("Quota now requires administrator approval. Submit again for review.")
        submission.approved = approved.rule_id == 0
        return None
    if not match.requires_approval and not quota_reason:
        return None

    rule = await store.get_rule(0) if quota_reason else match.matching_rule
    reason = " ".join(filter(None, (quota_reason, match.reason if match.requires_approval else None)))
    payload = command.payload()
    payload["hardware_profile"] = submission.hardware_profile
    request = await engine.create_approval_request(
        f"approval-{uuid4().hex}", context, rule, reason, submission=encrypt_credential(json.dumps(payload))
    )
    return SubmitJobData(request.job_id, "pending_approval", submission.provider, submission.config_name)


async def launch_approved(request, encrypted):
    """Only the winning pending-to-approved transition can dispatch the saved request."""
    from ..commands import CommandContext, SubmitJobCommand, get_dispatcher
    from ..container import get_job_store

    users = UserStore()
    user = await users.get_user(request.user_id, include_permissions=True)
    if not user or not user.is_active or not user.has_permission("job.submit"):
        raise ValueError("Submitter no longer authorized")
    jobs = get_job_store()
    ctx = CommandContext(
        user_id=user.id,
        user_permissions=list(user.permissions),
        user_store=users,
        job_store=jobs,
        audit_callback=jobs.log_audit_event,
    )
    command = SubmitJobCommand(**json.loads(decrypt_credential(encrypted)), user=user)
    command.approval = request
    return await get_dispatcher().dispatch(command, ctx)
