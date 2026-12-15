# Design the states and transitions

## Remote access

The [remote access partial](../../../../simpletuner/templates/components/remote_access.html) appears in Workers, Settings → GPU Workers, and Replicate setup. It shares the connection details. The enclosing workflow decides what completing setup means. For example, [Replicate setup](../../../../simpletuner/templates/partials/cloud_webhook_config.html) can use the tunnel URL for its webhook.

Design each state around the user's next useful action. For a connection panel, consider the following.

| State | What to surface |
| --- | --- |
| Prerequisite missing | Explain what is missing and provide a direct route to resolve it. |
| Ready to configure | Show required inputs, the effect of connecting, and the connect action. |
| Connecting | Name the pending operation and prevent duplicate requests. |
| Connected | Lead with the endpoint and useful next action. Group diagnostics under details. Separate disconnect and explain its effect. |
| Failed | Preserve non-sensitive input, identify the failed step, and offer a way to retry or inspect it. |

## Keep work across boundaries

Trace Back, Cancel, Escape, retry, tab changes, and reopening. Distinguish editing a draft, changing a saved default, and choosing a one-run override. Show which will happen before the user commits. Check that cancellation leaves saved settings and external jobs untouched.

For configuration flows, consider whether users could continue with an Agent at the point they get stuck. The [training wizard](../../../../simpletuner/templates/partials/training_wizard_modal.html) offers **Send to agent** during setup. Follow [sendToAgent and resume behavior](../../../../simpletuner/static/js/training-wizard.js) and [handoff helpers](../../../../simpletuner/static/js/wizard-handoff.js). Gate the action on availability and explicit user intent. Carry selected values, progress, and open questions, omit credentials and sensitive URLs, and preserve the draft in the correct environment. Keep the ordinary completion path usable without an Agent.
