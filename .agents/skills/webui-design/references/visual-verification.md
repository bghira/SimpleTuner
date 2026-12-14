# Inspect the rendered workflow

Use the real WebUI with representative fixture data. Simulate provider responses and stop before live job submission or other external effects unless authorized. Keep screenshots and logs private and free of user data and credentials.

## Visual pass

1. Compare the changed surface with the related screen at the same size and theme. Capture the starting state, the change, and the next screen or return path. **Open the screenshots** and inspect them.
2. Check desktop and narrow layouts in Dark, Light, and Tron. For crowded controls or dialogs, try a short viewport such as 320 × 640 CSS pixels. Resize while open. Use long values, populated lists, and the densest supported backend.
3. Inspect alignment, reading order, spacing, clipped text, contrast, and the relative weight of peer actions. Check relevant empty, loading, error, disabled, selected, and success states. Verify progress and helper text remain legible.
4. Walk the task by keyboard and pointer. Check focus on entry and return, Escape and Cancel, scroll reachability, and whether the toolbar or event dock covers any action. Check direct load as well as tab navigation for reactive controls.

## Regression checks

Follow [the frontend testing rules](../../../../AGENTS.md#frontend-testing). Use Selenium for rendered interactions and Jest for isolated logic. Target one scenario with its fully qualified test name. The following command exercises the Run picker.

```sh
SIMPLETUNER_SELENIUM_TESTS=1 .venv/bin/python -m unittest -v tests.test_webui_e2e.CloudHardwareProfileSubmitTestCase.test_run_destinations_and_replicate_dialogs_share_the_wizard_theme
```

See [browser scenarios](../../../../tests/test_webui_e2e.py) for the Run picker comparison, WebShart edit and save, and wizard handoff. Assert meaningful outcomes such as equivalent hit areas, a reachable final action, and no submission on dismissal. Inspect screenshots separately for visual quality.

Report the states, themes, viewport sizes, and interactions actually checked. Distinguish skipped or simulated coverage from what ran in the browser.
