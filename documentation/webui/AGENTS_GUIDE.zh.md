# 代理

SimpleTuner Agents 在 SimpleTuner 服务器上运行编程助手。用 **Interact** 提问、准备配置或在对话中排查问题。用 **Runs** 将可复用的提示词模板应用到指定训练任务，可手动运行，也可由事件触发。对话 ID 与自主运行 ID 不同。

在 **Interact** 或终端聊天中，你可以让代理推送分支并创建拉取请求。请使用已检出的 Git 仓库，并用运行 SimpleTuner 的系统账户配置 Git 和 GitHub CLI（`gh`）的登录凭据。聊天使用这些已保存的凭据，不会继承服务器的 `GH_TOKEN` 或 `GITHUB_TOKEN` 环境变量。

在 **Agents → Interact** 中请求部署并注册一个 GPU 工作节点，并指出已配置的指令目录中的部署脚本。聊天需要工作节点管理权限。智能体会将有效期为十分钟的注册文件传到目标主机。工作节点直接向编排器换取自己的凭据，聊天中会显示连接状态和检测到的 GPU。 [通过智能体聊天注册](../experimental/server/WORKERS.zh.md#chat-enrollment).

## 设置 CLI { #setup }

如果服务器还未运行，启动 `simpletuner server`。在服务器上安装所选的编程工具 CLI，并用运行 SimpleTuner 的账户登录。例如，已安装并登录 Codex 时：

```bash
simpletuner agents config show
simpletuner agents config set --backend codex --enabled
simpletuner agents interact --metadata
```

`config set` 只更改指定设置。启用 Agents 不会启用模板的自动触发器。可用 `config set --model MODEL_ID` 选择模型。如果后端支持默认模型，留空即可使用默认值。Ollama 需要选择模型，并使用 Codex CLI 提供编程工具。用 `simpletuner agents config models` 查看服务器上的 Ollama 模型。

客户端默认连接 `http://localhost:8001`。使用远程服务器时，设置 `SIMPLETUNER_HOST` 和 `SIMPLETUNER_PORT`。使用 HTTPS 时，将 `SIMPLETUNER_SSL_ENABLED` 设为 `true`，并通过 `SIMPLETUNER_API_KEY` 提供管理员 API 密钥。后端在服务器工作区运行，受自身的文件和 shell 权限约束。只有服务器也能访问的客户端路径，远程代理才看得到。

## 发送提示词 { #prompt }

短请求用 `--prompt`，长请求用 `--stdin`。`--json` 在 stdout 输出一条结果，包含 `reply`、`session_id` 和 `revision`，进度发送到 stderr。用 `--env` 传入**已有**环境的上下文，添加 `--include-datasets` 可分享其数据集摘要。首轮可用 `--template ID` 提供模板作为背景。

```bash
simpletuner agents interact --env studio-portraits-sdxl \
  --prompt "保存的学习率是多少？这个值来自哪里？" --json

simpletuner agents interact --sessions
simpletuner agents interact --session "$SESSION_ID" --history
simpletuner agents interact --session "$SESSION_ID" --env studio-portraits-sdxl \
  --prompt "预览将该值改为 0.0001 的结果，不要保存。"
```

将 `SESSION_ID` 设为首轮返回的值，也可以从 `--sessions` 查询。后续需要读取保存设置的请求应传入同一个 `--env`。用 `--session "$SESSION_ID" --wait` 等待挂起的训练事件。用 `--session "$SESSION_ID" --cancel-wait` 取消等待，不会停止训练。

## 从数据集目录创建训练环境 { #dataset-to-environment }

这个例子将含有图片和对应 `.txt` 描述的目录转换为 SDXL LoRA 环境。请替换为训练进程可访问的数据路径和实际硬件，给新环境取一个未使用的名字。此时环境还不存在，不要传入 `--env`。

```bash
simpletuner agents interact --stdin <<'PROMPT'
新建一个名为 studio-portraits-sdxl 的 SimpleTuner 环境，
在一张 24 GB 显存的 CUDA GPU 上训练标准 SDXL base LoRA。
数据集位于服务器的 /data/datasets/studio-portraits。

检查图片、尺寸及对应的 .txt 描述文件。有配套描述文件时使用它。
如果缺少描述，改用别的策略前先询问我。参考 SimpleTuner 的
SDXL 指南和数据加载器说明，确认当前版本支持的设置。

在服务器当前配置目录下新建环境子目录，保存完整的 config.json
和 multidatabackend.json。用 data_backend_config 指向数据加载器，
并配置图片数据集、VAE 缓存和文本嵌入缓存。为 LoRA、批量大小、
学习率、检查点和验证选择保守的设置，并为该环境使用独立输出目录。

不要修改原数据，不要覆盖已有环境，也不要启动训练。
验证能够在不启动任务的情况下验证的项目。报告保存的文件、
解析后的数据集路径和输出路径、需要我确认的设置以及未完成的检查。
如果无法读取数据或写入配置，请说明原因并给出配置草稿，不要声称已保存。
PROMPT
```

如果代理需要更多信息，用返回的会话 ID 继续对话，或在终端聊天中打开该会话。如果代理只能起草文件，请审核后在服务器上保存。环境保存后，不提交任务即可检查 SimpleTuner 是否能加载它：

```bash
simpletuner jobs submit studio-portraits-sdxl --dry-run
```

检查实际生效的模型设置、描述策略、缓存和输出路径，以及执行目标。试运行会检查已保存的配置并报告调度信息，不会遍历数据集，也不能确认批量大小是否适合可用内存。可参考 [SDXL 指南](../quickstart/SDXL.zh.md)和[数据加载器参考](../DATALOADER.zh.md)来复核代理的选择。

## 在终端中对话 { #terminal-chat }

在终端运行 `simpletuner agents interact`，不传消息参数即可打开 TUI。从已保存的环境开始，也可以继续单次提示词建立的对话：

```bash
simpletuner agents interact --env studio-portraits-sdxl --include-datasets
simpletuner agents interact --session "$SESSION_ID"
```

- 输入消息后按 **Enter**。用 `/help` 查看命令，`/sessions` 列出对话，`/open ID` 继续旧对话，`/new` 新建对话。
- 用 `/envs` 列出环境，`/env NAME` 选择环境，`/datasets on` 加入数据集上下文。`/switch` 只在当前对话中接受环境切换建议，不改变 WebUI 中的选择。
- 用 `/fill` 逐项填写待处理的表单。填写数据路径时，用 `/browse FIELD [PATH]` 查看有权限的路径，用 `/more` 翻页。
- 如果其他客户端更新了会话，用 `/reload` 刷新。用 `/quit` 或 **Ctrl+C** 退出。

## 对训练任务运行可复用的提示词 { #autonomous-runs }

模板保存自主运行的提示词。本例创建一个手动诊断模板。用列表或启动命令返回的 ID 设置 `TEMPLATE_ID`、`JOB_ID` 和 `RUN_ID`。

```bash
cat > diagnosis.txt <<'PROMPT'
查看环境 {config_name} 中训练任务 {job_id} 的日志。
解释日志证据支持的最早故障原因，并建议一个验证步骤。
不要编辑文件、重试训练或发布任何内容。
PROMPT

simpletuner agents templates create diagnosis.txt --name Diagnosis
simpletuner agents templates list
simpletuner agents runs jobs --env studio-portraits-sdxl
simpletuner agents templates render "$TEMPLATE_ID" --env studio-portraits-sdxl --job "$JOB_ID"
simpletuner agents runs start --template "$TEMPLATE_ID" --job "$JOB_ID"
simpletuner agents runs show "$RUN_ID"
simpletuner agents runs log "$RUN_ID"
```

`templates render` 仅预览解析后的提示词，不会启动运行。只修改提示词时会保留模板元数据。用 `templates triggers` 管理自动事件和阈值。要确认已看到某次失败，将 `runs show` 返回的 `failure_version` 传给 `runs acknowledge "$RUN_ID" --version VERSION`。
创建和更新模板时可使用 UTF-8 提示词文件或 `templates export` 生成的 JSON。预览时省略 `--job` 可排除特定任务的上下文。即使未启用 Agents 也能预览，输出可能包含服务器路径。

## 在 WebUI 中使用代理 { #webui }

设置和聊天步骤见 [WebUI 教程中的代理一节](TUTORIAL.zh.md#notification-agents)。

- **验证图像。** 选用支持图像输入的模型。看完前四张后，可以要求查看下一页。浏览远程检查点时，请保持主工作节点在线。
- **等待事件。** 可以请代理等待指定作业保存检查点或完成验证。重新打开聊天即可查看结果。取消等待后，训练仍会继续。
- **运行历史。** 在 **Runs → View log** 中查看工具输出。打开失败运行的详情后，所有管理员都会看到该次更新已读。运行历史和归档都按从新到旧的顺序显示，每页最多 10 条。**Clear history** 会从当前历史记录中移除已完成和失败的运行，并永久删除这些运行的会话日志和已保存的输出。
- **聊天超时。** 编程工具每次发来更新，90 秒的空闲计时都会重新开始。
- **未读失败通知。** 在 **Runs** 中选择 **Mark all read**，即可将当前所有失败通知标记为已读，对所有管理员生效。
