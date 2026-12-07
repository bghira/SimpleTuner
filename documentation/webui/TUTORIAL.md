# SimpleTuner WebUI Tutorial

## Introduction

This tutorial will help you get started with the SimpleTuner Web interface.

## Installing requirements

For Ubuntu systems, start by installing the required packages:

```bash
apt -y install python3.13-venv python3.13-dev
apt -y install libopenmpi-dev openmpi-bin cuda-toolkit-12-8 libaio-dev # if you're using DeepSpeed
apt -y install ffmpeg # if training video models
```

## Creating a workspace directory

A workspace contains your configurations, output models, validation images, and potentially your datasets.

On Vast or similar providers, you can use the `/workspace/simpletuner` directory:

```bash
mkdir -p /workspace/simpletuner
export SIMPLETUNER_WORKSPACE=/workspace/simpletuner
cd $SIMPLETUNER_WORKSPACE
```

If you'd like to make it in your home directory instead:
```bash
mkdir ~/simpletuner-workspace
export SIMPLETUNER_WORKSPACE=~/simpletuner-workspace
cd $SIMPLETUNER_WORKSPACE
```

## Installing SimpleTuner into your workspace

Create a virtual environment to install dependencies to:

```bash
python3.13 -m venv .venv
. .venv/bin/activate
```

### CUDA-specific dependencies

NVIDIA users will have to use the CUDA extras to pull in all the right dependencies:

```bash
pip install 'simpletuner[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
# CUDA 13 / Blackwell users (NVIDIA B-series GPUs):
# pip install 'simpletuner[cuda13]' --extra-index-url https://download.pytorch.org/whl/cu132
# or, if you've cloned via git:
# pip install -e '.[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
```

There are other extras for users on apple and rocm hardware, see the [installation instructions](../INSTALL.md).

## Starting the server

To start the server with SSL on port 8080:

```bash
# for DeepSpeed, we'll need CUDA_HOME pointing to the correct location
export CUDA_HOME=/usr/local/cuda-12.8
export LIBRARY_PATH=$CUDA_HOME/targets/x86_64-linux/lib/stubs:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/targets/x86_64-linux/lib/stubs:$LD_LIBRARY_PATH

simpletuner server --ssl --port 8080
```

Now, visit https://localhost:8080 in your web browser.

You may need to forward the port over SSH, for example:

```bash
ssh -L 8080:localhost:8080 user@remote-server
```

> **Tip:** If you have an existing configuration environment (e.g., from previous CLI usage), you can start the server with `--env` to automatically begin training once the server is ready:
>
> ```bash
> simpletuner server --ssl --port 8080 --env my-training-config
> ```
>
> This is equivalent to starting the server and then manually clicking "Start Training" in the WebUI, but allows for unattended startup.

## First-time setup: Creating an admin account

On first launch, SimpleTuner requires you to create an administrator account. When you visit the WebUI for the first time, you'll see a setup screen prompting you to create the first admin user.

Enter your email, username, and a secure password. This account will have full administrative privileges.

### Managing users

After setup, you can manage users from the **Manage Users** page (accessible from the sidebar when logged in as an admin):

- **Users tab**: Create, edit, and delete user accounts. Assign permission levels (viewer, researcher, lead, admin).
- **Levels tab**: Define custom permission levels with fine-grained access control.
- **Auth Providers tab**: Configure external authentication (OIDC, LDAP) for single sign-on.
- **Registration tab**: Control whether new users can self-register (disabled by default).

### API keys for automation

Users can generate API keys for scripted access from their profile or the admin panel. API keys use the `st_` prefix and can be used with the `X-API-Key` header:

```bash
curl -s http://localhost:8080/api/training/status \
  -H 'X-API-Key: st_your_key_here'
```

> **Note:** For private/internal deployments, keep public registration disabled and create user accounts manually through the admin panel.

## Using the WebUI

### Onboarding steps

Once you have the page loaded, you'll be asked onboarding questions to set up your environment.

When you reach **Create Your First Environment**, you can choose **Set up with agent**. If Agents are off, select an installed coding tool and enable it. A floating chat opens with your environment choices and the agent asks what it needs to finish setup.

#### Configuration directory

The special configuration value `configs_dir` is introduced to point to a folder that contains all of your SimpleTuner configurations, which are recommended to be sorted into subdirectories - **the Web UI will do this for you**:

```
configs/
├── an-environment-named-something
│   ├── config.json
│   ├── lycoris_config.json
│   └── multidatabackend-DataBackend-Name.json
```

<img width="429" height="640" alt="image" src="https://github.com/user-attachments/assets/4be22081-f13d-4aed-a87c-2313ddefc8a4" />

##### Migrating from command-line usage

If you've been using SimpleTuner before without a WebUI, you can point to your existing config/ folder and all of your environments will be auto-discovered.

For new users, the default location of your configs and datasets will `~/.simpletuner/` and it's recommended to move your datasets somewhere with more space:

<img width="429" height="640" alt="image" src="https://github.com/user-attachments/assets/c5b3ab53-654e-4a9b-8e2d-7951f11619ef" />


#### (Multi-)GPU selection and configuration

After configuring the default paths, you'll reach a step where multi-GPU can be configured (pictured on a NVIDIA system)

<img width="429" height="640" alt="image" src="https://github.com/user-attachments/assets/61d5a7bc-0a02-4a0a-8df0-207cce4b7bc1" />

If you've got multiple GPUs and would like to just use the second one, this is where you can do that.

> **Note for multi-GPU users:** When training with multiple GPUs, your dataset size requirements increase proportionally. The effective batch size is calculated as `train_batch_size × num_gpus × gradient_accumulation_steps`. If your dataset is smaller than this value, you'll need to either increase the `repeats` setting in your dataset configuration or enable the `--allow_dataset_oversubscription` option in the Advanced settings. See the [batch size section](#multi-gpu-batch-size-considerations) below for more details.

#### Creating your first training environment

If you did not have any pre-existing configurations found in your `configs_dir`, you'll be asked to create **your first training environment**:

<img width="500" height="640" alt="image" src="https://github.com/user-attachments/assets/2110287a-16fd-4f87-893b-86d2a555a10f" />

Use **Bootstrap From Example** to select an example config to start from, or simply enter a descriptive name and create a random environment if you prefer to use a setup wizard instead.

### Switching between training environments

If you had any pre-existing configuration environments, they will show up in this drop-down menu.

Otherwise, the option we just created while onboarding will be selected and active already.

<img width="448" height="225" alt="image" src="https://github.com/user-attachments/assets/66fef6a9-2040-47fd-b22d-918470677992" />

Use **Manage Configs** to get to the `Environment` tab where a list of your environments, dataloader and other configurations can be found.

### Configuration wizard

I've worked hard to provide a comprehensive setup wizard that will help you configure some of the most important settings in a no-nonsense bootstrap to get started.

At any step, choose **Send to agent** to continue in floating chat with your selections. If you already have a conversation or a draft, you can keep it or start a new chat for the wizard.

<img width="470" height="358" alt="image" src="https://github.com/user-attachments/assets/e4bf1a4e-716c-4101-b753-e9e24bb42d8a" />

In the upper left navigation menu, the Wizard button will bring you to a selection dialogue:

<img width="448" height="440" alt="image" src="https://github.com/user-attachments/assets/68324fa8-3ca9-45b1-b947-1e7738fd1d8c" />

And then all built-in model variants are offered. Each variant will pre-enable required settings like Attention Masking or extended token limits.

#### LoRA model options

If you wish to train a LoRA, you'll be able to set the model quantisation options here.

In general, unless you're training a Stable Diffusion type model, int8-quanto is recommended as it won't harm quality, and allows higher batch sizes.

Some small models like Cosmos2, Sana, and PixArt, really do not like being quantised.

<img width="508" height="600" alt="image" src="https://github.com/user-attachments/assets/c2e721f2-b4da-4cd0-84fd-7ac81993e87c" />

#### Full-rank training

Full-rank training is discouraged, as it generally takes a lot longer and costs more in resources than a LoRA/LyCORIS, for the same dataset.

However, if you do wish to train a full checkpoint, you're able to configure DeepSpeed ZeRO stages here which will be required for larger models like Auraflow, Flux, and larger.

FSDP2 is supported, but not configurable in this wizard. Simply leave DeepSpeed disabled and manually configure FSDP2 later if you wish to use it

<img width="508" height="600" alt="image" src="https://github.com/user-attachments/assets/88438f1c-b0a2-4249-afd0-7878aa1abada" />

#### How long do you want to train for?

You'll have to decide whether you wish to measure training time in epochs or steps. It all is pretty much equal in the end, though some people develop a preference one way or the other.

<img width="508" height="475" alt="image" src="https://github.com/user-attachments/assets/dcb54279-0ce7-4c66-a9ab-4dd26f87278c" />

#### Sharing your model via Hugging Face Hub

Optionally, you can publish your final *and* intermediate checkpoints to [Hugging Face Hub](https://hf.co), but you'll require an account - you can login to the hub via the wizard, or the Publishing tab. Either way, you can always change your mind and enable or disable it.

If you do select to publish your model, be mindful to select `Private repo` if you don't want your model to be accessible to the broader public.

<img width="508" height="370" alt="image" src="https://github.com/user-attachments/assets/8d2d282b-e66f-48a8-a40e-4e4ecc2d280b" />

#### Checkpoint frequency

When training, your model will be saved periodically to disk. Keeping more checkpoints requires greater disk space.

Checkpoints allow resuming training later without having to repeat all of the steps. Keeping a handful of checkpoints allows testing multiple versions of your model to keep the one that works the best for you.

It's recommended to keep a checkpoint every 10% though it depends on how much data you're training on. With a small dataset, you'll want to checkpoint often to ensure you're not overfitting.

Extremely large datasets will benefit from longer checkpoint intervals to avoid wasting time writing them to disk.

<img width="508" height="485" alt="image" src="https://github.com/user-attachments/assets/c7b1cd0b-a1b9-47ec-87f9-1ecac2e0841a" />


#### Model validations

If you want the trainer to generate images periodically, you can configure a single validation prompt at this point of the wizard. Multiple prompt library can be configured inside the `Validations & Output` tab after the wizard is complete.

For models that accept reference images, a user prompt library can mix text prompts and edit instructions. Set `image_path` on an edit entry to a file on the worker. Relative paths start at the library directory.

```json
{"landscape": "A snowy hill", "restyle": {"prompt": "Paint this in watercolor", "image_path": "images/hill.png"}}
```

Want to outsource validation to your own script or service? Switch the **Validation Method** to `external-script` in the validation tab after the wizard and provide `--validation_external_script`. You can pass training context into the script with placeholders like `{local_checkpoint_path}`, `{global_step}`, `{tracker_run_name}`, `{tracker_project_name}`, `{model_family}`, `{huggingface_path}`, and any `validation_*` config value (e.g., `validation_num_inference_steps`, `validation_guidance`, `validation_noise_scheduler`). Enable `--validation_external_background` to fire-and-forget without blocking training.

Need a hook the moment a checkpoint hits disk? Use `--post_checkpoint_script` to fire a script right after each save (before uploads begin). It accepts the same placeholders, with `{remote_checkpoint_path}` left empty.

If you want to keep SimpleTuner's built-in publishing providers (or Hugging Face Hub uploads) but still trigger your own automation with the remote URL, use `--post_upload_script` instead. It runs once per upload with placeholders `{remote_checkpoint_path}`, `{local_checkpoint_path}`, `{global_step}`, `{tracker_run_name}`, `{tracker_project_name}`, `{model_family}`, `{huggingface_path}`. SimpleTuner doesn't capture the script's output—emit any tracker updates directly from your script.

Example hook:

```bash
--post_upload_script='/opt/hooks/notify.sh {remote_checkpoint_path} {tracker_project_name} {tracker_run_name}'
```

Where `notify.sh` posts the URL to your tracker web API. Feel free to adapt to Slack, custom dashboards, or any other integration.

Working sample: `simpletuner/examples/_shared/external-validation/replicate_post_upload.py` demonstrates using `{remote_checkpoint_path}`, `{model_family}`, `{model_type}`, `{lora_type}`, and `{huggingface_path}` to trigger a Replicate inference after uploads.

Another sample: `simpletuner/examples/_shared/external-validation/wavespeed_post_upload.py` calls the WaveSpeed API and polls for the result, using the same placeholders.

Flux-focused sample: `simpletuner/examples/_shared/external-validation/fal_post_upload.py` calls the fal.ai Flux LoRA endpoint; it requires `FAL_KEY` and only runs when `model_family` includes `flux`.

Local GPU sample: `simpletuner/examples/_shared/external-validation/use_second_gpu.py` runs Flux LoRA inference on another GPU (defaults to `cuda:1`) and can be used even when no uploads occur.


<img width="508" height="600" alt="image" src="https://github.com/user-attachments/assets/e699ba57-526b-4f60-9e8c-0ba410761c9f" />

#### Logging training statistics

SimpleTuner has support for multiple target APIs if you wish to send your training statistics to one.

Note: None of your personal data, training logs, captions, or data are **ever** sent to SimpleTuner project developers. Control of your data is in **your** hands.

<img width="508" height="438" alt="image" src="https://github.com/user-attachments/assets/0f8d15c5-456f-4637-af7e-c2f5f31cb968" />

#### Dataset Configuration

At this point, you can decide whether to keep any existing dataset, or create a new configuration (leaving any others untouched) through the Dataset Creation Wizard, which will appear upon clicking.

<img width="508" height="290" alt="image" src="https://github.com/user-attachments/assets/b5a7f883-e180-4662-b84c-fff609c6b1df" />

In **Datasets**, a configuration retrieved from a worker is read-only. Choose **Pull locally**, then **Enable local copy** to edit it. Scans use the server’s storage credentials and training uses the worker’s. Saved dataset changes take effect on the next run. For Cloudflare R2, signed-in administrators can use **Browse Cloudflare R2 buckets** to select a bucket in its jurisdiction.

##### Dataset Wizard

If you elected to create a new dataset, you'll see the following wizard, which will walk you through the adding of a local or cloud dataset.

<img width="508" height="332" alt="image" src="https://github.com/user-attachments/assets/c523930b-563e-4b5d-b104-8e7ce4658b2c" />

<img width="508" height="508" alt="image" src="https://github.com/user-attachments/assets/c263f58e-fd85-437e-811a-967b94e309fd" />

For a local dataset, you'll be able to use the **Browse directories** button to access a dataset browser modal.

<img width="396" height="576" alt="image" src="https://github.com/user-attachments/assets/14c51685-3559-4d16-be59-ed4b0959ca32" />

If you've pointed the datasets directory correctly during onboarding, you'll see your stuff here.

Click the directory you wish to add, and then **Select Directory**.

<img width="454" height="356" alt="image" src="https://github.com/user-attachments/assets/1d482655-158a-4e3f-93b7-ef158396813c" />

After this, you'll be guided through configuring resolution values and cropping.

When you reach the step to configure your captions, **carefully consider** which option is correct.

If you're just wanting to use a single trigger word, that'd be the **Instance Prompt** option.

<img width="1146" height="896" alt="image" src="https://github.com/user-attachments/assets/6252bf9a-5e68-41c6-8a95-906993f2f546" />

##### Optional: Upload a dataset from your browser

If your images and captions aren't on the box yet, the dataset wizard now includes an **Upload** button next to **Browse directories**. You can:

- Create a new subfolder under your configured datasets directory, then upload individual files or a ZIP (images plus .txt/.jsonl/.csv metadata are accepted).
- Let SimpleTuner extract the ZIP into that folder (sized for local backends; very large archives are rejected).
- Immediately pick the freshly uploaded folder in the browser and continue the wizard without leaving the UI.

#### Learning rate, batch size & optimiser

Once you complete the dataset wizard (or if you elected to keep your existing datasets), you'll be offered presets for optimiser/learning rate and batch size.

These are just starting points that help newcomers make somewhat better choices for their first few training runs - for experienced users, use **Manual configuration** for complete control.

**NOTE**: If you plan on using DeepSpeed later, the optimiser choice doesn't matter much here.

##### Multi-GPU Batch Size Considerations

When training with multiple GPUs, be aware that your dataset must accommodate the **effective batch size**:

```
effective_batch_size = train_batch_size × num_gpus × gradient_accumulation_steps
```

If your dataset is smaller than this value, SimpleTuner will raise an error with specific guidance. You can:
- Reduce the batch size
- Increase the `repeats` value in your dataset configuration
- Enable **Allow Dataset Oversubscription** in the Advanced settings to automatically adjust repeats

See [DATALOADER.md](../DATALOADER.md#multi-gpu-training-and-dataset-sizing) for more details on dataset sizing.

<img width="1118" height="1015" alt="image" src="https://github.com/user-attachments/assets/25d5650d-e77b-42fe-b749-06c0ec92b1e2" />

#### Memory optimisation presets

For easier setup on consumer hardware, each model has custom presets included that allow selecting for light, balanced, or aggressive memory savings.

On the **Training** tab's **Memory Optimisation** section, you'll find the **Load Presets** button:

<img width="1048" height="940" alt="image" src="https://github.com/user-attachments/assets/804e84f6-7eb8-493e-95d2-a89d930bafa5" />

Which brings up this interface:

<img width="1048" height="940" alt="image" src="https://github.com/user-attachments/assets/775aaee5-c3c0-4659-bbea-ebb39e3eb098" />


#### Review & save

If you're happy with all of your selected values, go ahead and **Finish** the wizard.

You'll then see your new environment actively selected and ready for training!

In most cases, these settings will be all you'll have needed to configure. You may want to add extra datasets or fiddle with other settings.

<img width="1096" height="1403" alt="image" src="https://github.com/user-attachments/assets/29fd0bb3-aab2-4455-9612-583ed949ce64" />

On the **Environment** page, you'll see the newly-configured training job, and buttons to download or duplicate the configuration, if you wished to use it like a template.

<img width="1881" height="874" alt="image" src="https://github.com/user-attachments/assets/33c0cafa-3fd8-40ee-b6fa-3704b6e698da" />

**NOTE**: The **Default** environment is special, and not recommended for use as a general training environment; its settings can be automatically merged into any environment that enables the option to do so, **Use environment defaults**:

<img width="1521" height="991" alt="image" src="https://github.com/user-attachments/assets/9d18b0c1-608e-4ab2-be14-65b98907ec69" />

In **Training Events**, filter logs by worker or open a completed validation image in the gallery. When shutting down the server, **Stop local jobs** is selected by default and **Stop worker jobs** is optional. Clear **Stop local jobs** to keep local trainers running and reattach to them after restarting the server.

## Agents { #notification-agents }

Open **Administration → Agents** as a server administrator. In **Easy Mode**, select **Set up an agent**, choose a coding tool, and check that the server can find it. Sign in to the tool as the account running SimpleTuner. The review step shows which templates can start automatically. On a fresh installation, **Enable agents** allows manual runs only. Select **Run for a job** to choose a training environment or **Manage automatic runs** to configure a trigger. **Advanced settings** opens the full form, including custom programs and instruction directories. The browser remembers your choice of view.

The page opens on **Configuration** the first time and remembers your last tab. Enabling a configured coding tool unlocks **Interact** and **Runs**. In **Interact**, ask about installation, environment setup, or training parameters. Choose a template before sending the first message to use its instructions as context for the conversation. **Provide extra info to agent** is on by default. It adds the active environment name and the names of non-default settings to the next message. Turn it off to omit that context. The assistant can search for a parameter in the sidebar. A single match opens automatically. If several entries match, the search box receives focus so you can choose one. On your next message, the assistant can see how its search turned out.

With **Provide extra info to agent** enabled, ask “What is my learning rate?” or “Preview changing it to 0.0001.” Chat shows the saved value or WebUI default and labels its source. A preview compares the current and proposed values without saving. These tools support numeric settings, checkboxes, and enumerated choices. After a requested environment switch, chat shows the browser’s outcome and active environment, including when you cancel to keep unsaved edits.

Ask “What is training right now?” to see the active run, or give a run ID to inspect an earlier run. The summary compares the saved environment settings at submission with the current save. Each trainer rank reports its device and whether it started fresh or loaded a particular checkpoint and step. Older runs and ranks that have yet to report may have missing details.

Ask “Review the latest validation images” or name a run ID and checkpoint. Chat passes a numbered sheet of up to four samples to your configured agent. Use an image-capable model, and ask for the next page to see more. Chat can review completed samples received from a remote worker before it saves a checkpoint. For checkpoint images, the lead worker must be connected and support gallery browsing. In **Checkpoints**, click the preview to open the validation gallery. Choose **Load more validation media**, or use the next arrow in the viewer, to see later samples.

Ask “Wait up to 30 minutes for the next validation to finish on training run JOB_ID, then review the new samples.” An agent can wait for training to start, complete, fail, or be cancelled, or for a checkpoint to be saved or validation to finish. A wait targets one job and one event and can last up to 24 hours. The agent continues when the event occurs or the deadline expires. Update remote workers as well as the server to receive checkpoint and validation milestones from those workers.

Both chats show the event, job ID, and deadline. The server remembers the wait through a restart, so the browser does not need to stay open. Reopen the same conversation to see the follow-up. Choose **Cancel wait**, or send a new message to replace a pending wait. Cancelling a wait does not stop training.

An autonomous agent can also wait for a training event. **Runs** shows its **Waiting** status and the event details. The agent continues in the same agent run after the event or timeout, rather than creating another entry in run history.

For example, ask “Switch to my validation environment.” Give the name shown in the environment selector. The selector updates in the same browser, and it asks before discarding unsaved edits.

When **Provide extra info to agent** is on, the chat also shares a summary of the active environment’s dataloader backends, including configured paths and resolutions. Storage credentials stay out of that summary. The agent can ask for several inputs in one form in either chat view. For example, if a dataset has moved, use the path picker to choose a file or folder on the indicated backend. Review the answers and submit them together to continue the conversation. You can dismiss the form and reopen it from the latest reply. The picker can browse files on the WebUI server and objects in a configured S3-compatible bucket. For other backends, enter the path manually.

While a reply is pending, the full and floating chats show the activity reported by the CLI. Depending on the backend, you may see the agent thinking, using a tool, or preparing a reply. You can switch views during a turn. Custom binaries show a waiting indicator until they return their reply.

In Agents configuration, enter the model ID your CLI accepts or leave it blank to use its default. For custom commands, include `{model}` in the arguments to pass the model ID. **Context settings** lets you limit how much input Interact sends per turn. SimpleTuner applies the detected model limit when available and estimates prompt size conservatively. When space runs short, it drops the oldest exchanges from the prompt while keeping them in the chat. If the instructions and your newest message alone exceed the budget, shorten the message or raise the limit. Each turn starts a fresh CLI session. Codex, including the Ollama integration, and Claude disable native session saving. Gemini, OpenCode, and custom commands may keep their own local records.

Use the round robot button (**Chat with agent**) above the Training Events dock to chat while working on another page. Before setup, it opens Agents configuration. After setup, it opens a floating chat by default. Drag the header to move it, resize the window, or use the dock button to place it along the right edge of the content area. **View in Interact interface** opens the same conversation in the full Agents page. In Easy Mode, use **Hide chat button** or **Show chat button**. In **Advanced settings**, you can also set the button to open Interact directly. Refreshing the same browser tab restores the open or closed chat window, its docked or floating position and size, and the active conversation. An unsent draft and its selected template are also kept for that account in the tab. On narrow windows, use **Float Agent chat** to move it to a smaller window in the lower-right corner, or **Expand Agent chat** to use the full width again.

Choose **Chats** in Interact or in the floating window to reopen a recent conversation. In the Interact list, the pop-out icon beside a chat opens it directly in the floating window. Select the pencil beside the current chat name to rename it in both views. The list shows your account’s retained conversations from the past 24 hours.

Use the pencil beside a message to edit its text and keep the later conversation. To discard a detour, select **Rewind to this message** and confirm. The next turn uses the saved history. Rewinding affects the chat only. Files and other actions already completed by the agent stay as they are.

For Ollama, choose an available model from the server list. After enabling agents, **Manage automatic runs** lets you turn on the built-in repair rule and choose how many failures trigger each repair. **Templates** contains custom events and prompts.

Codex, Claude, Gemini, and OpenCode use their own tool and approval settings. The Ollama option requires a running local Ollama model and Codex CLI, which supplies the coding tools. An optional model overrides the CLI default. A custom backend takes an executable and arguments containing `{template}`; `{model}` and `{workspace}` are also available. Review the CLI's file, shell, network, and publishing permissions before enabling a template. The agent runs as the server user and can modify its workspace.

Enter existing, colon-separated **Instruction directories** on the server, such as `instructions:team-instructions`. The run lists `AGENTS.md` and `CLAUDE.md` found directly in those directories and at the workspace root. Check **Installation and workspace** for the detected package location and starting directory. Source and editable installs start in their checkout. An installed package starts in the package directory. For a source fix or pull request, use a matching source checkout, not the installed package directory. Leave **Trusted frontend URL** blank for the local server or set it to a trusted HTTPS origin or local HTTP origin.

In **Templates**, write a diagnosis-only prompt, add a description, and choose **Built-in** or **Custom**. Choose **Run manually**, select the training environment by name, and pick a run if the environment has several. Expand **Template contents** to review the description and prompt before starting. Manual runs bypass event thresholds but still require global execution to be enabled. Prompt variables are `{job_id}`, `{config_name}`, `{provider}`, `{status}`, `{worker_ids}`, `{event}`, `{run_id}`, `{api_url}`, `{install_kind}`, `{install_version}`, `{install_revision}`, `{package_path}`, `{workspace}`, and `{instruction_files}`.

> Read {instruction_files}. Inspect the logs for {job_id} on {api_url}. Summarize the failure and suggest a test. Do not edit files, publish changes, restart anything, or retry the job.

To run automatically, enable the template's event triggers and select the events. The threshold counts each selected event separately for each template, job owner, provider, and training configuration, at most once per job per event. Without a configuration name, the job ID separates the counter. A threshold of 2 for `job.failed` runs on the second, fourth, and subsequent even failures in the same series. `job.completed` resets the failure counter even when completion is not selected. Replay jobs do not trigger agents automatically. **Runs → View run** shows the job ID, run ID, trigger, time, outcome, and a bounded tail of CLI output. Refresh to follow progress.

SimpleTuner appends the same outcome instructions to every template. A successful repair must be observed passing the original failure. The agent does not need to wait for the entire training run. **Runs** shows the agent attempt number, outcome, and any reported pull request or commit. The latest unread failure or blocked run adds a warning to the **Runs** tab. Opening that run’s details acknowledges that specific failure for all administrators. Refreshing the list does not acknowledge anything. The next attempt for the same training job receives the previous handoff (`last_context`) and any available references. Keep the handoff concise and use repository-relative paths. A custom CLI must write its final JSON report to stdout as specified in the appended instructions. A zero exit code alone is not a successful outcome.

**Run history** shows the environment and when the agent run was created. **View run** includes the paginated session output. Agent messages preserve line breaks, including messages wrapped in JSON by the CLI.

**Runs → View log** shows the complete session output in order, including plaintext and raw JSON, with recognized credentials redacted. Switch between **Readable events**, which summarizes recognized JSON events and lets you expand their details, and **Raw output**, which shows the original text. Use the page controls for long logs and **Refresh log** to see new output. In **Configuration → Advanced settings**, choose how many distinct training jobs keep their session logs (default 20). The count is based on when an agent most recently started a session for each job. Expiration removes the full logs, not the run history. Runs made before full session logging was added only have the output shown under **View run**.

Disabling a template cancels its queued automatic runs. Deleting it also cancels its queued manual runs. Run history keeps the template name recorded for each run.

Runs use a short-lived SimpleTuner credential for the bound job and its logs, retries created by that run, and update, revision, and resume operations for its assigned workers. It does not grant general administrator API access. The credential can also request an orchestrator shutdown that preserves active jobs. The repair template instructs the agent to verify that a supervisor will restart the service first. This API scope does not restrict the CLI's own filesystem or GitHub access. Review the built-in **Repair a failed training job** prompt before enabling it, since it asks the CLI to publish a pull request using the server's configured `gh`.

For a repair, opt in each [persistent worker](../experimental/server/WORKERS.md#update-a-workers-source) using its dedicated clean checkout. Request the branch and full commit SHA, then verify that every original worker has reconnected in a new session with that exact SHA before resuming scheduling. The retry keeps the original workers in rank order and uses a new output directory. It requires a recorded launch and a verifiable dataset configuration. It rejects ambiguous checkpoint inputs such as `latest`, and checks that an explicitly recorded local checkpoint path still exists without verifying its file contents. Use the returned job ID to follow the retry. In an agent run, use its run ID as the idempotency key.

```bash
simpletuner jobs retry "$JOB_ID" --require-revision "$FIX_SHA" --idempotency-key "$RUN_ID" --format json
```

### Agents from the command line

The CLI connects to the running SimpleTuner server. It defaults to `http://localhost:8001`. For a remote server, set `SIMPLETUNER_HOST` and `SIMPLETUNER_PORT`, set `SIMPLETUNER_SSL_ENABLED=true` for HTTPS, and supply an administrator API key in `SIMPLETUNER_API_KEY`.

`config set` changes only the settings you specify. Use `config models` to list the server’s Ollama models and `config launcher` to read or update launcher preferences. `templates create` and `templates update` accept a UTF-8 prompt file with metadata flags, or a JSON file from `templates export`. A prompt-only update keeps the other fields. Use `templates triggers` to set automatic events and the failure threshold.

```bash
simpletuner agents config show
simpletuner agents config set --backend codex --enabled
simpletuner agents templates create diagnosis.txt --name Diagnosis
simpletuner agents templates list
```

`templates render` expands a saved template with server context and the outcome instructions. It does not start an agent, create a run, or require agents to be enabled. Without `--job`, job-specific context is absent. With `--job`, use a job in the named environment. The rendered prompt may contain server paths. For a real run, use `runs start`, then inspect the run with `runs show` or read its retained transcript with `runs log`. To mark a specific failure as seen, pass its `failure_version` from `runs show` to `runs acknowledge ID --version VERSION`.

```bash
simpletuner agents templates render "$TEMPLATE_ID" --env my-environment
simpletuner agents runs jobs --env my-environment
simpletuner agents runs start --template "$TEMPLATE_ID" --job "$JOB_ID"
simpletuner agents runs show "$RUN_ID"
```

Run `simpletuner agents interact` in a terminal to open interactive chat. Use `--prompt` or `--stdin` for a single turn and `--json` for automation. Use `--session` to resume a conversation, `--history` to see its indexed messages, and `--wait` or `--cancel-wait` to manage a pending event wait. `--env` selects the training environment for the turn, and `--include-datasets` opts into dataset context.

```bash
simpletuner agents interact --env my-environment --prompt "What is my learning rate?" --json
simpletuner agents interact --sessions
simpletuner agents interact --session "$SESSION_ID" --history
```

In the terminal chat, use `/help` to list commands, `/fill` to answer a form, and `/switch` to accept an environment suggestion for the chat. Terminal chat does not switch the WebUI’s environment.

## Local training metrics

Choose **SimpleTuner (Local)** as the logging platform to record scalar charts and validation media in the output directory. Open **Metrics → Training Runs** to inspect them. See [Local training metrics](LOCAL_METRICS.md) for the file contract, offline report, compression options, and API.
