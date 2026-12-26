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

### Velocidade de treinamento

Cada passo do otimizador em BF16 processou um chamado sintético com duas perguntas rotuladas, lote de tamanho 1 e checkpointing de gradientes. Cada coluna mostra a média de segundos por passo. Após dois passos de aquecimento por comprimento, medimos 10, 8 e 6 passos, respectivamente, sem avaliação nem salvamento. Esses tempos medem apenas a velocidade.

| Dispositivo | Treinamento | 209–210 tokens | 1024 tokens | 2048 tokens | Pico de VRAM |
| --- | --- | ---: | ---: | ---: | ---: |
| H100 SXM 80 GB | Apenas a cabeça | 0.228 | 0.278 | 0.359 | 68.17 GiB |
| H100 SXM 80 GB | LoRA (r=16, α=16) | 0.704 | 0.730 | 0.751 | 70.98 GiB |
| H100 SXM 80 GB | LoKr (dim=2, α=2, factor=4, ×0.5) | 0.936 | 0.781 | 0.963 | 70.91 GiB |
| M3 Max 128 GiB | Apenas a cabeça | 1.871 | 1.970 | 2.589 | — |
| M3 Max 128 GiB | LoRA (r=16, α=16) | 1.257 | 3.371 | 6.714 | — |
| M3 Max 128 GiB | LoKr (dim=2, α=2, factor=4, ×0.5) | 3.309 | 5.688 | 9.468 | — |

Nos dois testes apenas da cabeça, usamos `musubi_blocks_to_swap` em `0`, o que mantém automaticamente a tabela de n-gramas na RAM do host. Para adaptadores na H100, mantivemos esse valor e definimos `ramtorch` como `true` e `ramtorch_transformer_percent` como `0`. Com isso, apenas a tabela fica na CPU e o modo bypass do LoKr é ativado. Medimos a memória da GPU a cada 0,5 s, então picos breves podem ser maiores.

No M3 Max, trocamos um bloco ao treinar adaptadores. No modo eager, o Qwen4 usa shaders Metal para os especialistas congelados compatíveis e a RMSNorm por grupos. O treinamento da base também acelera a atenção Gated DeltaNet e a convolução causal. A ordem diferente das operações de ponto flutuante pode alterar os gradientes dos adaptadores. Com `bypass_mode` definido como `true` no JSON do LoKr, o M3 Max levou 1,425, 4,421 e 8,047 segundos por passo para os mesmos comprimentos.

Em GPUs Apple M5, o SimpleTuner ativa automaticamente caminhos de shader Metal 4 mantendo os kernels do M3 inalterados: aceleradores neurais `mpp::tensor_ops::matmul2d` do Metal 4 para especialistas congelados (com fallback para `simdgroup_matrix`), varreduras com 8 simdgroups em cache de threadgroup e `qk_grad` concorrente em duas passagens para atenção Gated DeltaNet, convolução causal vetorizada em 4 canais com gradientes de peso paralelos no tempo e um limite menor de 64 linhas para RMSNorm por grupos. Em benchmarks isolados de kernels BF16 em um Apple M5 Pro (16 núcleos de GPU, 48 GiB de memória unificada, macOS 27.3, PyTorch 2.16.0), os caminhos do M5 foram **1,94×** mais rápidos para especialistas com 2.048 tokens (10,69 ms forward / 8,94 ms backward contra 19,39 ms / 18,67 ms no shader M3) e **~2,7×** com 4.096 tokens, **1,29–1,31×** mais rápidos na atenção Gated DeltaNet com 2.048 tokens (15,98 ms contra 20,65 ms), **1,43–4,38×** mais rápidos nas passagens forward e backward da convolução causal e **1,4–4,3×** mais rápidos que o PyTorch para RMSNorm por grupos de 64–512 linhas, com saídas equivalentes. O treinamento completo de Clef-2 em BF16 excede 48 GiB de memória unificada, portanto o treinamento ponta a ponta em M5 exige uma configuração com mais memória (como 96+ GiB).

Com 8.192 tokens, a H100 registrou médias de **0,823 s** para a cabeça, **1,184 s** para LoRA e **1,406 s** para LoKr em 16 passos após três de aquecimento. Os dois adaptadores usaram as [configurações do Qwen4 para H100](QWEN4.pt-BR.md#performance-tuning) com transferência das ativações para a CPU via `unsloth`, pré-carregamento ativado e compilação regional do Inductor. O LoRA manteve rank e alfa em 16. O primeiro passo do LoRA terminou 268 segundos após o início do servidor, incluindo carregamento e compilação.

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
