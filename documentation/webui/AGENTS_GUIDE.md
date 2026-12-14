# Agents

SimpleTuner Agents runs a coding assistant on the SimpleTuner server. Use **Interact** to ask questions, prepare configurations, or work through a problem in chat. Use **Runs** to apply a reusable prompt template to a specific training job, either manually or when an event triggers it. A chat session ID and an autonomous run ID are different.

In **Interact** or terminal chat, you can ask the agent to push a branch and open a pull request. Use a Git checkout and sign in to Git and the GitHub CLI (`gh`) as the account running SimpleTuner. Chat uses those saved logins and does not inherit the server’s `GH_TOKEN` or `GITHUB_TOKEN`.

In **Agents → Interact**, ask to deploy and enroll one GPU worker. Point the agent to a provisioning wrapper in a configured instruction directory. The chat needs worker administration permission. The agent transfers a ten-minute enrollment file to the host. The worker exchanges it directly for its own credential, and the chat reports the dashboard connection and detected GPUs. [Enrollment from agent chat](../experimental/server/WORKERS.md#chat-enrollment).

## Set up the CLI { #setup }

Start `simpletuner server` if it isn't already running. Install your chosen coding CLI on the server and sign into it as the account that runs SimpleTuner. For example, with Codex already installed and signed in:

```bash
simpletuner agents config show
simpletuner agents config set --backend codex --enabled
simpletuner agents interact --metadata
```

`config set` changes only the settings you pass. Enabling Agents does not enable a template's automatic triggers. Use `config set --model MODEL_ID` to select a model, or leave the model blank to use the backend default where supported. Ollama requires a model selection and uses Codex CLI for its coding tools. List the server's Ollama models with `simpletuner agents config models`.

The client defaults to `http://localhost:8001`. For a remote server, set `SIMPLETUNER_HOST` and `SIMPLETUNER_PORT`. Set `SIMPLETUNER_SSL_ENABLED=true` for HTTPS and provide an administrator API key in `SIMPLETUNER_API_KEY`. The backend runs in the server's workspace, with its own file and shell permissions. A path on your client machine isn't visible to a remote agent unless the server can also access it.

## Send a prompt { #prompt }

Use `--prompt` for a short request and `--stdin` for a longer one. `--json` returns a single result on stdout, including `reply`, `session_id`, and `revision`. Progress goes to stderr. Use `--env` for the context of an **existing** saved environment, and add `--include-datasets` to share its dataset summary. Use `--template ID` on the first turn to attach a template as background.

```bash
simpletuner agents interact --env studio-portraits-sdxl \
  --prompt "What learning rate is saved, and where does that value come from?" --json

simpletuner agents interact --sessions
simpletuner agents interact --session "$SESSION_ID" --history
simpletuner agents interact --session "$SESSION_ID" --env studio-portraits-sdxl \
  --prompt "Preview changing that value to 0.0001 without saving it."
```

Set `SESSION_ID` to the value returned by the first turn or shown by `--sessions`. Pass the same `--env` on follow-up calls that need saved settings. To wait for a pending training event response, use `--session "$SESSION_ID" --wait`. To cancel the wait without stopping training, use `--session "$SESSION_ID" --cancel-wait`.

## Create an environment from a dataset folder { #dataset-to-environment }

This example turns an existing folder of images and matching `.txt` captions into an SDXL LoRA environment. Replace the path and hardware with what the trainer can actually access. Give the new environment an unused name. Don't pass `--env` yet, since the environment doesn't exist.

```bash
simpletuner agents interact --stdin <<'PROMPT'
Create a new saved SimpleTuner environment named studio-portraits-sdxl
for standard SDXL base LoRA on one CUDA GPU with 24 GB of VRAM.
The dataset is /data/datasets/studio-portraits on the server.

Inspect the folder for images, dimensions, and matching .txt captions.
Use sidecar captions where the files support it. Ask me before choosing
another caption strategy if captions are missing. Check the SimpleTuner
SDXL guide and dataloader reference for settings supported by this version.

Save a complete config.json and multidatabackend.json under a new
subdirectory in the server's active configuration directory. Wire data_backend_config to the loader,
including the image dataset, a VAE cache location, and a text-embedding
cache. Set conservative LoRA, batch, learning-rate, checkpoint, and
validation settings, and use a separate output directory for this environment.

Do not modify the source dataset, overwrite an existing environment,
or start training. Validate what you can without launching a run.
Report the files saved, the resolved dataset and output paths, the
settings I should review, and any checks you could not complete.
If you can't read the folder or write to the configuration directory,
say so and give me a handoff instead of claiming it was saved.
PROMPT
```

If the agent asks for missing details, continue with the returned session ID or open that session in the terminal chat. If it could only draft the files, review and save them on the server before continuing. Once the environment is saved, check that SimpleTuner can load it without submitting a job:

```bash
simpletuner jobs submit studio-portraits-sdxl --dry-run
```

Review the effective model settings, caption strategy, cache and output paths, and execution target. The dry run checks the saved configuration and reports scheduling information. It does not iterate the dataset or prove the batch fits in memory. Use the [SDXL guide](../quickstart/SDXL.md) and [dataloader reference](../DATALOADER.md) to review what the agent chose.

## Work in the terminal chat { #terminal-chat }

Run `simpletuner agents interact` from a terminal with no message flags to open the TUI. Start with a saved environment or reopen a conversation from a previous one-shot prompt:

```bash
simpletuner agents interact --env studio-portraits-sdxl --include-datasets
simpletuner agents interact --session "$SESSION_ID"
```

- Type a message and press **Enter**. Use `/help` for commands, `/sessions` to list conversations, `/open ID` to resume one, and `/new` to start another.
- Use `/envs` to list saved environments, `/env NAME` to select one, and `/datasets on` to include its dataset context. `/switch` accepts an agent's environment suggestion for this chat only. It doesn't change the WebUI selection.
- Use `/fill` to answer a pending form one field at a time. For a dataset path field, use `/browse FIELD [PATH]` to list authorized paths and `/more` for another page.
- Use `/reload` if another client updated the conversation. Use `/quit` or **Ctrl+C** to leave the TUI.

## Run a reusable prompt against a training job { #autonomous-runs }

A template holds the instructions for an autonomous run. This example creates a manual diagnosis template. Use the IDs printed by the list and start commands for `TEMPLATE_ID`, `JOB_ID`, and `RUN_ID`.

```bash
cat > diagnosis.txt <<'PROMPT'
Inspect the logs for {job_id} in environment {config_name}.
Explain the first supported cause and suggest one confirming check.
Do not edit files, retry training, or publish anything.
PROMPT

simpletuner agents templates create diagnosis.txt --name Diagnosis
simpletuner agents templates list
simpletuner agents runs jobs --env studio-portraits-sdxl
simpletuner agents templates render "$TEMPLATE_ID" --env studio-portraits-sdxl --job "$JOB_ID"
simpletuner agents runs start --template "$TEMPLATE_ID" --job "$JOB_ID"
simpletuner agents runs show "$RUN_ID"
simpletuner agents runs log "$RUN_ID"
```

`templates render` previews the resolved prompt without starting a run. `templates triggers` manages automatic events and thresholds. A prompt-only update preserves template metadata. To acknowledge a specific failed run, pass its `failure_version` from `runs show` to `runs acknowledge "$RUN_ID" --version VERSION`.
Creating and updating templates accepts a UTF-8 prompt file or JSON from `templates export`. Omit `--job` when rendering to preview without job-specific context. Rendering works even when Agents is disabled, and the result may contain server paths.

## Use Agents in the WebUI { #webui }

For setup and chat, see [Agents in the WebUI tutorial](TUTORIAL.md#notification-agents).

- **Validation images.** Use an image-capable model. Ask for the next page after the first four images. To browse a remote checkpoint, keep the lead worker connected.
- **Event waits.** Ask the agent to wait for a checkpoint or validation on a specific job. Reopen the chat to see the result. Cancelling the wait leaves training running.
- **Run history.** Open **Runs → View log** for tool output. Opening a failed run’s details marks that update as seen for all administrators. Run history and the archive each show up to 10 runs per page, newest first. **Clear history** removes completed and failed runs from the current history and permanently deletes their session logs and saved output.
- **Chat timeout.** Each update from the coding tool restarts the 90-second idle timer.
- **Unread failures.** In **Runs**, select **Mark all read** to acknowledge all current failures for every administrator.
