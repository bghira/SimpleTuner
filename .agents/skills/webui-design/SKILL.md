---
name: webui-design
description: Design, implement, or review SimpleTuner WebUI workflows, shared components, responsive layouts, and theme compatibility. Use also for backend changes that add or change user-facing training or dataloader settings.
---

# SimpleTuner WebUI design

Start with the task the user is trying to finish. Trace how they enter, what they need to decide, what changes, and where they go next. Inspect the current screen and its closest working counterpart before choosing a pattern.

## Choose the relevant guidance

| When working on | Read |
| --- | --- |
| Hierarchy, layout, density, or a design review | [Design principles](references/design-principles.md) |
| Templates, controls, dialogs, or repeated markup | [Shared components](references/component-library.md) |
| Trainer options, dataset capabilities, or long forms | [Configuration editors](references/configuration-editors.md) |
| Setup, connection states, wizards, or Agent handoff | [Workflow integration](references/workflow-integration.md) |
| Styling, contrast, or custom themes | [Theme compatibility](references/theme-compatibility.md) |
| Checking a rendered change before handoff | [Visual verification](references/visual-verification.md) |

## Make the comparison actionable

Judge alternatives by how easily users can find the next action, understand its consequences, and keep their work. Compare the same state, content, theme, and viewport. Borrow the better parts of each implementation. A polished wizard can still waste space.

When editing both surfaces, share the common behavior and presentation where the task permits. If a wider change would alter another workflow, offer it as a follow-up and continue the authorized work. Name the stronger pattern and the issue it solves. For example, “Remote access puts Disconnect beside the link users open every day. I’d adopt the wizard’s separate action area and keep the hostname and Open remote WebUI together.”

For implementation, verify the full affected path and inspect the rendered result. For a review, separate observed problems from proposed changes and state which interactions or layouts you could not verify.
