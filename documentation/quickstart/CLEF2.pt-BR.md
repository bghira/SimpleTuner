# Encaminhe chamados com o Clef-2

O [Cloudflare/clef-2](https://huggingface.co/Cloudflare/clef-2) pontua as opções de todas as perguntas em uma única passagem. Este exemplo escolhe a equipe de suporte e sinaliza chamados urgentes. Dois registros de treino e um de avaliação permitem conferir a configuração. Use mais exemplos para medir a qualidade.

Após a [instalação](../INSTALL.pt-BR.md), reserve cerca de 106 GiB em disco para a versão BF16 e espaço adicional para checkpoints. Ambos os modos carregam a base Qwen4-35B-A3B MoE e a cabeça conjunta de 109 milhões de parâmetros. A troca de blocos mantém a tabela de n-gramas na RAM do host. Revise o código da versão fixada antes de ativar `trust_remote_code`.

## 1. Prepare os registros

Na raiz do repositório, crie `config/clef2` e as duas pastas de dados. Salve o conteúdo abaixo nos arquivos indicados. Como a busca por JSONL é recursiva, deixe a pasta de avaliação fora da pasta de treino.

`data/clef2/train/tickets.jsonl`

```jsonl
{"state":"Please send a copy of my invoice.","questions":{"team":{"type":"choice","criteria":{"billing":"Invoices","support":"Service issues"}},"urgent":{"type":"noul","instructions":"Is the customer blocked?"}},"targets":{"team":"billing","urgent":false}}
{"state":"Our service is down for everyone.","questions":{"team":{"type":"choice","criteria":{"billing":"Invoices","support":"Service issues"}},"urgent":{"type":"noul","instructions":"Is the customer blocked?"}},"targets":{"team":"support","urgent":true}}
```

`data/clef2/dev/tickets.jsonl`

```jsonl
{"state":"Can I get the invoice for July?","questions":{"team":{"type":"choice","criteria":{"billing":"Invoices","support":"Service issues"}},"urgent":{"type":"noul","instructions":"Is the customer blocked?"}},"targets":{"team":"billing","urgent":false}}
```

Use o ID da opção em `choice`, um booleano em `noul` e um índice começando em zero em `score`. Rotule ao menos uma pergunta por linha. As demais fornecem contexto. Veja [registros de decisão](../DATALOADER.pt-BR.md#decision) para imagens, vídeos e rótulos parciais.

## 2. Escolha o que treinar

Salve estes dois arquivos. Na WebUI, selecione **Clef-2 → Decision head only**, adicione os dois conjuntos de decisões e escolha `dev` em **Validation → Held-out decision datasets**.

`config/clef2/multidatabackend.json`

```json
[
  {
    "id": "train",
    "type": "local",
    "dataset_type": "decision",
    "instance_data_dir": "data/clef2/train"
  },
  {
    "id": "dev",
    "type": "local",
    "dataset_type": "decision",
    "instance_data_dir": "data/clef2/dev"
  }
]
```

`config/clef2/config.json`

```json
{
  "model_family": "clef2",
  "model_flavour": "base",
  "pretrained_model_name_or_path": "Cloudflare/clef-2",
  "trust_remote_code": true,
  "model_type": "full",
  "data_backend_config": "config/clef2/multidatabackend.json",
  "output_dir": "output/clef2",
  "mixed_precision": "bf16",
  "train_batch_size": 1,
  "gradient_accumulation_steps": 1,
  "gradient_checkpointing": true,
  "musubi_blocks_to_swap": 1,
  "tokenizer_max_length": 512,
  "optimizer": "torch-adamw",
  "learning_rate": 0.00002,
  "lr_scheduler": "constant",
  "lr_warmup_steps": 0,
  "num_train_epochs": 1,
  "max_train_steps": 0,
  "checkpoint_step_interval": 2,
  "eval_dataset_id": [
    "dev"
  ],
  "eval_steps_interval": 1,
  "num_eval_images": 1,
  "tracker_project_name": "clef2-tickets",
  "report_to": "none",
  "seed": 42
}
```

`full` atualiza apenas a cabeça conjunta. Para **Qwen4 backbone adapters**, altere as chaves abaixo e use uma nova pasta de saída. A cabeça fica congelada. As [opções de memória do Qwen4](QWEN4.pt-BR.md#performance-tuning) também se aplicam à base. Para treinar LoKr, defina `lora_type` como `lycoris` e indique o JSON de LoKr em `lycoris_config`.

```json
{
  "model_type": "lora",
  "lora_type": "standard",
  "lora_rank": 16,
  "lora_alpha": 16,
  "output_dir": "output/clef2-lora"
}
```

## 3. Execute e avalie

Inicie o servidor na raiz do repositório. Acompanhe o progresso na WebUI ou execute as duas requisições em outro terminal.

```bash
simpletuner server --port 8001 --env clef2
```

```bash
curl -fsS http://127.0.0.1:8001/api/training/status
curl -fsS http://127.0.0.1:8001/api/training/events
```

`loss/val/dev` e `eval/decision_accuracy/dev` calculam a média das perguntas rotuladas por registro e depois atribuem o mesmo peso a cada registro. Para retomar, mantenha o modo, os dados, a amostragem e a distribuição de processos e defina `resume_from_checkpoint` como `latest`.

## 4. Recarregue o resultado

Se `load_release_model` da Cloudflare informar que falta o pacote `xgrammar`, execute `python -m pip install xgrammar` no ambiente de inferência. O carregador do Qwen4 do SimpleTuner permite treinar sem esse pacote.

Use a mesma [versão e o mesmo carregador](https://huggingface.co/Cloudflare/clef-2#usage) para obter `model` e `processor`. Para a cabeça, carregue os pesos exportados em `model.head`. O arquivo `joint_head_config.json` fica na mesma pasta.

```python
from safetensors.torch import load_file

model.head.load_state_dict(load_file("output/clef2/pipeline/joint_head.safetensors"), strict=True)
```

Para PEFT LoRA, mantenha a cabeça original e aplique o adaptador à base. Para LoKr, siga o README exportado e use `lycoris_config.json`.

```python
model.language_model.load_adapter("output/clef2-lora")
```
