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
> With `--env`, training starts when the server is ready. For an interactive launch, select the environment in the WebUI and click **Run**.

## First-time setup: Creating an admin account

Local training can use single-user mode. To enable multi-user access or a managed Cloudflare Tunnel, open **Manage Users**, create the first administrator and sign in.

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

#### Output directory

Choose where SimpleTuner will write training outputs, including checkpoints and validation images. Select **Save & Continue**.

[![Output directory in the setup wizard](screenshots/onboarding-output.png)](screenshots/onboarding-output.png)

#### (Multi-)GPU selection and configuration

After configuring the default paths, you'll reach a step where multi-GPU can be configured (pictured on a NVIDIA system)

<img width="429" height="640" alt="image" src="https://github.com/user-attachments/assets/61d5a7bc-0a02-4a0a-8df0-207cce4b7bc1" />

If you've got multiple GPUs and would like to just use the second one, this is where you can do that.

For multiple GPUs, check that your dataset can fill the [effective batch size](#multi-gpu-batch-size-considerations).

#### Creating your first training environment

If you did not have any pre-existing configurations found in your `configs_dir`, you'll be asked to create **your first training environment**.

Name the environment and choose its model family and flavour. To start from a bundled configuration, use **Bootstrap From Example**. Select **Create Environment** to save it, or **Set up with agent** to continue in chat.

[![First environment form with example and agent options](screenshots/onboarding-first-environment.png)](screenshots/onboarding-first-environment.png)

### Switching between training environments

If you had any pre-existing configuration environments, they will show up in this drop-down menu.

Otherwise, the option we just created while onboarding will be selected and active already.

<img width="448" height="225" alt="image" src="https://github.com/user-attachments/assets/66fef6a9-2040-47fd-b22d-918470677992" />

Use **Manage Configs** to get to the `Environment` tab where a list of your environments, dataloader and other configurations can be found.

### Configuration wizard

I've worked hard to provide a comprehensive setup wizard that will help you configure some of the most important settings in a no-nonsense bootstrap to get started.

At any step, choose **Send to agent** to continue in floating chat with your selections. If you already have a conversation or a draft, you can keep it or start a new chat for the wizard.

<img width="470" height="358" alt="image" src="https://github.com/user-attachments/assets/e4bf1a4e-716c-4101-b753-e9e24bb42d8a" />

Open **Wizard** in the sidebar. In **Model Family**, choose the architecture you want to train. If the family has multiple variants, choose one in the next step.

[![Model family cards in the configuration wizard](screenshots/wizard-model-family.png)](screenshots/wizard-model-family.png)

#### LoRA model options

If you wish to train a LoRA, you'll be able to set the model quantisation options here.

In general, unless you're training a Stable Diffusion type model, int8-quanto is recommended as it won't harm quality, and allows higher batch sizes.

Some small models like Cosmos2, Sana, and PixArt, really do not like being quantised.

<img width="508" height="600" alt="image" src="https://github.com/user-attachments/assets/c2e721f2-b4da-4cd0-84fd-7ac81993e87c" />

#### Full-rank training

Select **Full Model**, then choose **None**, **DeepSpeed**, or **FSDP2** under **Acceleration Strategy**. The wizard shows the controls for your choice. To split the attention context across GPUs, set **Context Parallel Size** above 1.

[![Full model training with FSDP2 selected](screenshots/full-rank-strategy.png)](screenshots/full-rank-strategy.png)

#### How long do you want to train for?

You'll have to decide whether you wish to measure training time in epochs or steps. It all is pretty much equal in the end, though some people develop a preference one way or the other.

<img width="508" height="475" alt="image" src="https://github.com/user-attachments/assets/dcb54279-0ce7-4c66-a9ab-4dd26f87278c" />

#### Sharing your model via Hugging Face Hub

Optionally, you can publish your final *and* intermediate checkpoints to [Hugging Face Hub](https://hf.co), but you'll require an account - you can login to the hub via the wizard, or the Publishing tab. Either way, you can always change your mind and enable or disable it.

If you do select to publish your model, be mindful to select `Private repo` if you don't want your model to be accessible to the broader public.

<img width="508" height="370" alt="image" src="https://github.com/user-attachments/assets/8d2d282b-e66f-48a8-a40e-4e4ecc2d280b" />

To consolidate an existing model’s history, open **Publishing → Repository**, check the full ID and select **Super-squash history…**. Type the full ID to confirm. This immediately replaces the remote `main` history with one commit and keeps the current files. **You cannot undo this.** On shared installations, only administrators can run it.

#### Checkpoint frequency

This example saves a checkpoint every 100 steps and keeps the five newest checkpoints. Resume from a saved checkpoint to continue training.

[![Checkpoint interval set to 100 steps with a retention limit of five](screenshots/checkpoint-frequency.png)](screenshots/checkpoint-frequency.png)

#### Model validations

Enable validations, enter a prompt, and choose how many training steps to wait between samples. For multiple prompts, add a prompt library in **Validations & Output** after the wizard.

To send intermediate images to a configured raw webhook during validation, enable **Stream validation previews** and choose the sampling-step interval. Supported models include HDiT+, DeepFloyd IF, Flux, SDXL and SD3.

[![Validation prompt and intermediate preview interval](screenshots/wizard-validation.png)](screenshots/wizard-validation.png)

When a checkpoint has saved samples, open **Checkpoints**, select its step, and click a thumbnail in **Validation Gallery** to see the image at full size.

[![Validation Gallery with an alpine lake sample ready to open](screenshots/checkpoint-gallery.png)](screenshots/checkpoint-gallery.png)

For external scripts and checkpoint or upload hooks, see the [hook options and examples](../OPTIONS.md#-validation_external_script).

??? example "Using reference images in a prompt library"

    For models that accept reference images, a user prompt library can mix text prompts and edit instructions. Set `image_path` on an edit entry to a file on the worker. Relative paths start at the library directory.

    ```json
    {"landscape": "A snowy hill", "restyle": {"prompt": "Paint this in watercolor", "image_path": "images/hill.png"}}
    ```

#### Logging training statistics

Choose **SimpleTuner (Local)** to save metrics and validation media in the training output directory. Open **Metrics → Training Runs** to view them. You can also select an external tracker or **None**.

[![Logging platform choices with SimpleTuner (Local) selected](screenshots/wizard-logging.png)](screenshots/wizard-logging.png)

Note: None of your personal data, training logs, captions, or data are **ever** sent to SimpleTuner project developers. Control of your data is in **your** hands.

#### Dataset Configuration

Choose **Keep existing datasets** to continue with the current configuration, or **Create new dataset** to open the dataset wizard.

<img width="508" height="290" alt="image" src="https://github.com/user-attachments/assets/b5a7f883-e180-4662-b84c-fff609c6b1df" />

##### Dataset Wizard

If you elected to create a new dataset, you'll see the following wizard, which will walk you through the adding of a local or cloud dataset.

<img width="508" height="332" alt="image" src="https://github.com/user-attachments/assets/c523930b-563e-4b5d-b104-8e7ce4658b2c" />

Choose the dataset type and where the data is stored. **Audio Dataset** appears for audio-capable models. For TAR or Parquet image shards, choose **webshart dataset**.

[![Dataset type and storage choices including webshart](screenshots/dataset-type.png)](screenshots/dataset-type.png)

For Cloudflare R2, signed-in administrators can open **Browse Cloudflare R2 buckets** in the dataset’s storage settings to choose a bucket in its jurisdiction, or manage shared Cloudflare credentials, R2 targets, validation retention, and the Durable Objects worker relay under **Cloud → Cloudflare** (see [Cloudflare Integration](../experimental/cloud/CLOUDFLARE.md)).

For local data, open **Browse directories**. Choose **Use Current** for the open folder, or click a child folder and confirm with **Select: folder-name**. **New Folder** and **Upload** are available here too.

[![Local directory picker with portraits selected](screenshots/dataset-directory.png)](screenshots/dataset-directory.png)

After this, you'll be guided through configuring resolution values and cropping.

When you reach the step to configure your captions, **carefully consider** which option is correct.

If you're just wanting to use a single trigger word, that'd be the **Instance Prompt** option.

<img width="1146" height="896" alt="image" src="https://github.com/user-attachments/assets/6252bf9a-5e68-41c6-8a95-906993f2f546" />

##### Optional: Upload a dataset from your browser

If your images and captions aren't on the box yet, the dataset wizard now includes an **Upload** button next to **Browse directories**. You can:

- Create a new subfolder under your configured datasets directory, then upload individual files or a ZIP (images plus .txt/.jsonl/.csv metadata are accepted).
- Let SimpleTuner extract the ZIP into that folder (sized for local backends; very large archives are rejected).
- Immediately pick the freshly uploaded folder in the browser and continue the wizard without leaving the UI.

##### Edit a worker’s dataset configuration

In **Dataset**, the worker name identifies the read-only configuration. Choose **Pull locally** to copy it to the server.

[![Read-only configuration from studio-gpu with the Pull locally button](screenshots/worker-dataset-pull.png)](screenshots/worker-dataset-pull.png)

Choose **Enable local copy**, edit the datasets, and save. The next run uses those changes. Scans use the server’s storage credentials. Remote training uses the worker’s.

[![Local worker dataset copy available with Enable local copy](screenshots/worker-dataset-enable.png)](screenshots/worker-dataset-enable.png)

#### Learning rate, batch size & optimiser

Choose a preset to set the optimizer, learning rate, batch size and gradient accumulation together. Choose **Manual configuration** to set the values yourself.

[![Optimizer presets showing learning rate, batch size and gradient accumulation](screenshots/optimizer-presets.png)](screenshots/optimizer-presets.png)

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

#### Memory optimisation presets

Open **Model** and select **Full Form**. Under **Memory Optimisation**, choose **Load Presets**.

[![Load Presets in the Model tab’s Memory Optimisation section](screenshots/model-memory-section.png)](screenshots/model-memory-section.png)

Select a preset for your model, choose **Apply to Form**, then **Save** the environment.

[![Balanced block swap preset ready to apply to the form](screenshots/memory-presets.png)](screenshots/memory-presets.png)

#### Review & save

Check the summary. Use **Edit** to revisit a choice, then **Finish** to apply the settings to the active environment.

[![Wizard summary with Edit and Finish controls](screenshots/wizard-review.png)](screenshots/wizard-review.png)

Open **Environment → Configurations** to manage saved settings. Choose **Model**, **Dataloader**, **Webhook** or **LyCORIS** to filter the list. The **Active** badge marks the environment you are editing.

[![Saved configurations with monet-512 marked Active](screenshots/training-environments.png)](screenshots/training-environments.png)

In **Basic → Easy Mode**, review **Dataset and checkpoints**. To fill missing settings from the Default environment, switch to **Full Form**, expand **Advanced** under **Project Settings**, and enable **Use environment defaults**.

[![Dataset and checkpoint settings in Easy Mode with the Full Form button at the top](screenshots/basic-easy-mode.png)](screenshots/basic-easy-mode.png)

### Monitor a training run

Expand **Training Events** at the bottom of the page. When worker logs arrive, choose a name under **Worker** to follow that machine. The **Training Progress** header has a chevron to collapse the progress card.

In the lower right of each **Training Progress** card, **ETA** shows the estimated time left for training steps, excluding validation. It appears beside **Updated** once the trainer reports an estimate.

During validation, **Training step** identifies the step being validated. **Validation step** and the progress bar track sample generation.

The validation notification shows completed prompts, the total and the overall percentage. A prompt counts once per adapter run after all its resolutions finish. The ETA uses the last five complete prompt times, including earlier rounds in the same session. It appears after the first prompt finishes and keeps counting down when sampling steps restart at a new resolution.

[![Training Events filtered to studio-gpu during validation](screenshots/training-events-worker.png)](screenshots/training-events-worker.png)

Open a completed validation image in **Training Events**. The arrows cycle through outputs at that training step. Drag the **Step** slider to compare steps still in the dock for the same run and worker. The viewer keeps the same prompt and output number when available. New steps appear without changing the image you’re viewing.

To change the history length, open **Settings → Configuration → Training progress** and set **Validation steps to keep**. The server keeps the latest 32 steps across all jobs by default. Multiple prompts from the same job, worker and step count as one step. The server holds at most 500 output events, so runs with many prompts may show fewer steps.

Saving a lower limit removes older samples from open sliders immediately. If the current step expires, the viewer moves to another available step in that run or closes. Restarting the server clears this in-memory history. Files saved on disk remain available.

To inspect saved images, open the checkpoint’s [validation gallery](#model-validations). From a terminal, `simpletuner monitor JOB_ID` shows the job’s logs, validation outputs and dataset configuration.

### Shut down the server

Click **Shutdown** to review which jobs will stop. **Stop local jobs** is selected by default. Clear it to keep local trainers running and reconnect after restarting the server. Select **Stop worker jobs** if you also want to stop remote training, then confirm.

## Agents { #notification-agents }

- **Connect a coding tool.** As an administrator, open **Administration → Agents → Configuration** and select **Set up an agent**. Choose a tool installed on the server, sign in to it as the server user if required, then select **Continue → Enable agents**.

![Agents setup wizard with Codex selected and the Continue button available](screenshots/agents-setup.png)

- **Ask about your training.** Open **Interact** and try “What is training right now?” or “Review the latest validation images.” Keep **Provide extra info to agent** on to share context from the selected environment. The robot button opens chat while you work elsewhere.

![Interact chat with a question about the current training run ready to send](screenshots/agents-interact.png)

- **Automate a task.** Open **Templates** to review or create instructions. Automatic runs are off by default. Before enabling the built-in repair template, read its instructions. It can change files and open a pull request.
- **Check the result.** Open **Runs → View log** to see what the tool did for a job.

For terminal chat and template commands, see the [Agents guide](AGENTS_GUIDE.md).

## Local training metrics

Open **Metrics → Training Runs** and choose your run from the dropdown. In this example, the chart shows how `train_loss` changed over 100 training steps.

When a worker resumes from a previous job’s checkpoint, the dropdown shows one run with the number of jobs. The chart keeps the original samples through the checkpoint and uses the resumed job’s samples after it. A fresh start gets a separate run.

[![Alpine lake LoRA selected with training loss plotted against global step](screenshots/metrics-training-run.png)](screenshots/metrics-training-run.png)

See [Local training metrics](LOCAL_METRICS.md) for offline reports and the metrics API.
