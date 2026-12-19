# Treine uma LoRA do Qwen4 com textos e conversas

Neste guia, o [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) aprende a encaminhar chamados para `billing` ou `access`. Em quatro atualizações, você confere os dados, avalia dois chamados inéditos, salva uma LoRA e a carrega para inferência. Esse conjunto pequeno testa o fluxo. Use mais exemplos para avaliar a qualidade.

O **ajuste supervisionado** treina as respostas e a **continuação do pré-treinamento** usa texto puro. Ambos preveem o próximo token. O SimpleTuner atualiza adaptadores PEFT LoRA ou LyCORIS LoKr com a base congelada. Esta integração não oferece treinamento de todos os pesos ou pré-treinamento do zero.

## 1. Planeje a memória e instale

O [Qwen4](https://huggingface.co/blog/qwen4) tem cerca de 35 bilhões de parâmetros principais e outros 20,5 bilhões em uma tabela de embeddings de n-gramas por camada. Só os pesos BF16 ocupam cerca de 104 GiB. Reserve espaço em disco para download, checkpoints e cache, além de VRAM para ativações. O exemplo pressupõe uma GPU BF16 com bastante memória, como H200 ou B200. Para placas menores, veja a seção 7.

Use uma versão com a validação de texto do PR [#3987](https://github.com/bghira/SimpleTuner/pull/3987). Se ele ainda estiver aberto, entre no repositório após a clonagem e execute `git fetch origin pull/3987/head` e `git switch --detach FETCH_HEAD`. Os comandos são para Linux com driver compatível com CUDA 13.2. Para outras plataformas, veja a [instalação](../INSTALL.pt-BR.md). Trabalhe na raiz do repositório.

```bash
git clone https://github.com/bghira/SimpleTuner.git
cd SimpleTuner
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
simpletuner text inspect --help
```

Revise o código do modelo antes de ativar `trust_remote_code`. Até a inspeção executa o tokenizador e o processador. O ID padrão do Hub seleciona a revisão fixada pelo SimpleTuner. Use a mesma na inferência.

## 2. Separe os dados de treinamento e avaliação

Use pastas novas. Os comandos criam ou substituem dois arquivos JSONL em UTF-8 com um registro por linha. A busca é recursiva, então deixe a pasta de avaliação fora da pasta de treinamento.

```bash
mkdir -p config/qwen4 data/qwen4/train data/qwen4/dev
cat > data/qwen4/train/samples.jsonl <<'JSONL'
{"prompt":"Route: I was charged twice.","completion":"billing"}
{"prompt":"Route: Reset my password.","completion":"access"}
{"prompt":"Route: Change my card.","completion":"billing"}
{"prompt":"Route: My account is locked.","completion":"access"}
JSONL
cat > data/qwen4/dev/samples.jsonl <<'JSONL'
{"prompt":"Route: I cannot sign in.","completion":"access"}
{"prompt":"Route: I need a refund.","completion":"billing"}
JSONL
```

Antes de carregar os pesos, verifique os dois conjuntos com o tokenizador e o formato de conversa usados no treinamento.

```bash
simpletuner text inspect data/qwen4/train --trust-remote-code --context-length 2048
simpletuner text inspect data/qwen4/dev --trust-remote-code --context-length 2048
```

Espere quatro exemplos e oito tokens supervisionados no treino, dois exemplos e quatro tokens na avaliação. Nenhum deve passar do limite. A diferença entre o total de tokens e os supervisionados mostra o contexto que o modelo lê para responder.

### Escolha os tokens de treinamento

Estas são alternativas aos dados de exemplo. Use JSONL, listas JSON, CSV com cabeçalho e campos de texto ou Parquet. Para selecionar um arquivo, indique seu caminho relativo em `record_file`. Preserve a estrutura de conversas aninhadas.

```jsonl
{"text":"Each dispatch begins with a station code and ends with a timestamp."}
{"prompt":"Route: Send another receipt.","completion":"billing"}
{"messages":[{"role":"system","content":"Reply with a category."},{"role":"user","content":"I lost my password."},{"role":"assistant","content":"access"}]}
{"instruction":"Route this request","input":"The charge is incorrect.","output":"billing"}
{"conversations":[{"from":"human","value":"My login expired."},{"from":"gpt","value":"access"}]}
```

- **Texto puro** treina cada próximo token, inclusive o marcador de fim adicionado. Divida documentos longos em limites naturais. Cada registro inicia um contexto novo.
- **Pares de pergunta e resposta**, Alpaca e ShareGPT treinam a resposta. Se `prompt` e `completion` forem listas de mensagens, só as respostas do assistente na segunda lista são alvos.
- O **chat** pode começar com uma mensagem de sistema. Alterne usuário e assistente. O modelo aprende as respostas e chamadas de ferramentas. Resultados de ferramentas servem de contexto. Para IDs e `reasoning_content`, consulte o [formato dos registros](../DATALOADER.pt-BR.md).

### Inclua imagens e vídeos

Mantenha `dataset_type` como `text`. Os caminhos são relativos à raiz do conjunto. Sem marcadores, a mídia entra na primeira mensagem do usuário. Para escolher a posição, associe cada marcador a um arquivo do mesmo tipo, em ordem.

```jsonl
{"prompt":"Which fruit is shown?","completion":"A pear.","images":["media/pear.jpg"]}
{"messages":[{"role":"user","content":[{"type":"video"},{"type":"text","text":"What happens?"}]},{"role":"assistant","content":"A train stops."}],"videos":["media/train.mp4"],"media_kwargs":{"num_frames":8}}
```

Escolha `num_frames` ou `fps` para vídeos. A expansão da mídia e a formatação da conversa contam para `tokenizer_max_length`. O padrão é 16.384 e o intervalo vai de 2 a 1.048.576. A inspeção rejeita registros grandes demais. A memória ou o processamento podem se esgotar bem antes do limite.

### Importe um conjunto do Hub

O exemplo opcional cria um arquivo em outra pasta. Cada mapeamento usa `destino=origem`. Inspecione os dados, corrija linhas longas e troque a pasta de treino no plano. Reserve um conjunto equivalente para avaliação.

```bash
simpletuner text import tatsu-lab/alpaca data/alpaca/train.jsonl \
    --split train --limit 100 --column instruction=instruction \
    --column input=input --column output=output
simpletuner text inspect data/alpaca --trust-remote-code --context-length 2048
```

## 3. Configure a amostragem

Salve em `config/qwen4/multidatabackend.json`. A configuração da próxima seção reserva `dev`.

```json
[
  {
    "id": "train",
    "type": "local",
    "dataset_type": "text",
    "instance_data_dir": "data/qwen4/train",
    "shuffle": true
  },
  {
    "id": "dev",
    "type": "local",
    "dataset_type": "text",
    "instance_data_dir": "data/qwen4/dev",
    "shuffle": false
  }
]
```

O amostrador embaralha os IDs a cada época. Use `shuffle` como `false` para preservar a ordem. `repeats: 1` faz duas passagens. Para entregar lotes completos a cada processo, pode repetir registros no final. O preenchimento até a maior sequência do lote fica fora da perda.

O avaliador lê em ordem os primeiros `num_eval_images` registros de cada conjunto, inclusive o último lote parcial. A opção tem o mesmo nome dos modelos de imagem. No Qwen4 conta registros. Os IDs reservados ficam fora do treino mesmo com a avaliação desligada. Mantenha um conjunto de treino ativo.

Na WebUI escolha **Qwen4** em Model. Adicione cada pasta em **Dataset → Add text dataset** e confira com **Preview first record**. Marque `dev` em **Validation → Held-out text datasets**.

## 4. Configure a LoRA

Salve em `config/qwen4/config.json`. Os caminhos partem da pasta em que você inicia o SimpleTuner.

```json
{
  "model_family": "qwen4",
  "model_flavour": "35b-a3b",
  "pretrained_model_name_or_path": "Qwen/Qwen4-35B-A3B",
  "trust_remote_code": true,
  "model_type": "lora",
  "lora_type": "standard",
  "lora_rank": 16,
  "lora_alpha": 16,
  "data_backend_config": "config/qwen4/multidatabackend.json",
  "output_dir": "output/qwen4",
  "mixed_precision": "bf16",
  "gradient_checkpointing": true,
  "tokenizer_max_length": 2048,
  "train_batch_size": 1,
  "gradient_accumulation_steps": 1,
  "optimizer": "torch-adamw",
  "learning_rate": 0.0001,
  "lr_scheduler": "constant",
  "lr_warmup_steps": 0,
  "num_train_epochs": 0,
  "max_train_steps": 4,
  "checkpoint_step_interval": 2,
  "eval_dataset_id": ["dev"],
  "evaluation_type": "text",
  "eval_steps_interval": 2,
  "num_eval_images": 2,
  "validation_prompt": "Route: I forgot my login details.",
  "validation_step_interval": 2,
  "validation_num_inference_steps": 16,
  "validation_preview": true,
  "validation_preview_steps": 1,
  "seed": 42,
  "tracker_project_name": "qwen4-routing",
  "report_to": "none"
}
```

Rank e alfa de 16 são aplicados às projeções de atenção do decodificador de linguagem. O codificador visual fica congelado. Para LoKr, use as [opções de LyCORIS](../OPTIONS.pt-BR.md) e seu formato de pesos.

Em um treino real, aumente `max_train_steps` e o intervalo entre avaliações e checkpoints. Para treinar por épocas, defina `max_train_steps` como 0 e `num_train_epochs` como um número positivo. Use uma nova pasta de saída por experimento.

## 5. Inicie e acompanhe o treino

Inicie o servidor com o ambiente indicado. O treino começa automaticamente. Mantenha o terminal aberto.

```bash
simpletuner server --port 8001 --env qwen4
```

Abra a [WebUI](http://127.0.0.1:8001) ou consulte o progresso em outro terminal.

```bash
curl -fsS http://127.0.0.1:8001/api/training/status
curl -fsS http://127.0.0.1:8001/api/training/events
```

Espere checkpoints e avaliações nos passos 2 e 4. A perda mede a probabilidade do próximo token correto dado o prefixo de referência. A resposta gerada mostra o que acontece quando o modelo usa a própria saída.

| Métrica | Interpretação |
| --- | --- |
| `language/cross_entropy` | Entropia cruzada nos tokens supervisionados de treinamento |
| `loss/val/dev` | Entropia cruzada média de avaliação ponderada por tokens supervisionados |
| `eval/perplexity/dev` | Exponencial da perda. Quanto menor, melhor, com o mesmo conjunto e tokenizador. |
| `eval/token_accuracy/dev` | Fração dos tokens supervisionados em que o mais provável estava correto |
| `eval/tokens/dev` | Tokens avaliados, incluindo os marcadores de fim de resposta |

Para vários conjuntos, liste os IDs em `eval_dataset_id`. Em `pooled` todos os tokens têm o mesmo peso. `evaluation_type: "none"` mantém apenas a perda programada. Para usar épocas, troque `eval_steps_interval` por `eval_epoch_interval`.

`validation_preview_steps: 1` transmite eventos `validation.text`. Em `callback:validation`, agrupe por `data.stream_id`, concatene `data.delta` e leia `data.text` quando `data.done` for verdadeiro. As respostas ficam em `output/qwen4/validation_text/`. `validation_num_inference_steps` limita os novos tokens.

Para retomar, use `resume_from_checkpoint` com `"latest"` e a mesma pasta de saída. Preserve dados, semente, repetições, embaralhamento, lote, acumulação e topologia. O checkpoint inclui a posição do amostrador e o estado do otimizador.

## 6. Carregue o adaptador e compare respostas

Mantenha `adapter_config.json` e `adapter_model.safetensors` juntos em `output/qwen4/`. Após a liberação da GPU, salve o código em `infer_qwen4.py`. Ele usa a mesma revisão da base, processador e formato de chat da validação. O modelo BF16 inteiro é carregado em uma GPU.

```python
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import Qwen4MoeForConditionalGeneration

from simpletuner.helpers.models.qwen4.model import REPO, REVISION, load_processor

source = Path(snapshot_download(REPO, revision=REVISION))
processor, encoder = load_processor(source)
tokenizer = processor.tokenizer
base = Qwen4MoeForConditionalGeneration.from_pretrained(
    source, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False
).to("cuda")
model = PeftModel.from_pretrained(base, "output/qwen4").eval()

prompt = "Route: I forgot my login details."
ids = encoder.render_tokens(
    [{"role": "user", "content": prompt}],
    add_generation_prompt=True,
    reasoning_effort="off",
)
x = torch.tensor([ids], device=model.device)


@torch.inference_mode()
def reply():
    sequence = model.generate(
        input_ids=x,
        attention_mask=torch.ones_like(x),
        do_sample=False,
        max_new_tokens=16,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.decode(sequence[0, x.shape[1]:].tolist(), skip_special_tokens=True)


with model.disable_adapter():
    print("Base", reply())
print("LoRA", reply())
```

```bash
python infer_qwen4.py
```

A primeira chamada desativa o adaptador temporariamente. Ambas escolhem o token mais provável e mostram apenas os tokens novos. Quatro passos podem gerar textos iguais. Compare vários prompts inéditos e a perda de avaliação antes de escolher um checkpoint.

## 7. Amplie o treinamento

- **INT8 só nos pesos** aceita `int8-quanto`, `int8-torchao` e `int8-sdnq` em `base_model_precision`. Use `quantize_via` com `cpu` para evitar carregar a base densa primeiro na GPU. Também há `pipeline` e `accelerator`.
- **Transferência para CPU** com `musubi_blocks_to_swap` (1–39) ou `ramtorch` em CUDA/ROCm. Ambos mantêm a tabela de n-gramas na CPU. Musubi move blocos inteiros. RamTorch transfere projeções e mantém os especialistas empacotados no acelerador. Reserve RAM para a tabela e as transferências.
- **Sequências longas** custam mais mesmo dividindo a atenção em blocos. Comece com lote de um. `kohaku-fa-auto` seleciona kernels CuTe compatíveis. Para dimensões repetidas, experimente `dynamo_backend: "inductor"` e `dynamo_use_regional_compilation: true`. Meça após o aquecimento.
- O treinamento com **várias GPUs e vários nós** é gratuito. Você fornece a infraestrutura. Veja o [guia distribuído](../DISTRIBUTED.pt-BR.md) para paralelismo de dados. Cada réplica deve caber no dispositivo com as transferências escolhidas. O Qwen4 não aceita FSDP.

## 8. Compare opções de treinamento do Qwen4

Uma H100 de 80 GB, todas as 40 camadas, LoRA BF16 de rank 16, lote de um, 8.192 tokens de entrada, AdamW fundido e tabela de n-gramas congelada na CPU. Ambos usaram as mesmas sequências pré-tokenizadas. A tabela mostra a mediana da taxa em sete passos após dois de aquecimento e o pico de alocação do PyTorch incluindo o aquecimento (PyTorch 2.15.0+cu132, Transformers 5.27.1, PEFT 0.22.0, Unsloth Zoo 2026.12.9).

| Treinador | Fluxo para Qwen4 | Tokens de entrada/s | Pico alocado |
| --- | --- | ---: | ---: |
| SimpleTuner | LoRA, LoKr, INT8, métricas de avaliação e respostas ao vivo | 8056 | 77,73 GiB |
| [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit) | Kernels LoRA otimizados e um checkpoint de 4 bits separado para treinamento | 8109 | 72,98 GiB |
| [TRL](https://huggingface.co/docs/trl/en/sft_trainer) | Treinadores Python para SFT e [Qwen4 async GRPO](https://huggingface.co/blog/qwen4) | — | — |
| [Axolotl](https://docs.axolotl.ai/docs/models/qwen4.html) | Receitas YAML para QLoRA de texto e visão | — | — |

O SimpleTuner usou compilação regional e seleção automática de CuTe. O Unsloth 2026.12.11 usou recálculo. Neste teste curto, o Unsloth foi cerca de 0,7% mais rápido e usou 4,75 GiB a menos. A taxa exclui carregamento, preparo, compilação inicial, gravação e avaliação. Um traço indica que falta uma medição equivalente. Os tempos não preveem convergência nem duração total.

## 9. Solução de problemas

| Sintoma | O que verificar |
| --- | --- |
| Registro acima do limite | Confira a linha indicada. Encurte o texto ou reduza os quadros antes de aumentar o limite. |
| Nenhum alvo supervisionado | Confira se há uma resposta não vazia do assistente e se os turnos estão na ordem correta. |
| Falta de memória ao iniciar | Verifique a localização dos pesos. Um contexto menor reduz a memória de ativações após o carregamento. |
| Falha ao carregar o adaptador | Confira os dois arquivos PEFT, a revisão da base e o tipo de adaptador. LoKr usa outro carregador. |

[DATALOADER](../DATALOADER.pt-BR.md) · [OPTIONS](../OPTIONS.pt-BR.md) · [API](../api/TUTORIAL.pt-BR.md)
