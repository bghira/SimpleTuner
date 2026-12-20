# Ensine o Qwen4 a continuar uma cena

O que faria um jogador se herdasse a casa de penhores onde deixou o relógio? Você dará a mesma abertura ao [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) antes e depois de treinar uma LoRA com ficção em inglês. Também medirá como o modelo prevê passagens de uma autora excluída do ajuste.

O **ajuste supervisionado** treina as respostas e a **continuação do pré-treinamento** usa texto puro. Ambos preveem o próximo token. O SimpleTuner atualiza adaptadores PEFT LoRA ou LyCORIS LoKr com a base congelada. Esta integração não oferece treinamento de todos os pesos ou pré-treinamento do zero.

## 1. Planeje a memória e instale

O [modelo](https://huggingface.co/blog/qwen4) tem cerca de 35 bilhões de parâmetros principais e 20,5 bilhões em uma tabela de n-gramas. Reserve cerca de 106 GiB de disco para a revisão escolhida, além dos caches e checkpoints. Usamos uma H100 de 80 GB com pesos BF16, a tabela congelada na RAM do sistema e troca de um bloco do decodificador. Deixe RAM livre para a carga. Veja outras opções na seção 7.

Use a versão com o [script de preparação](https://github.com/bghira/SimpleTuner/pull/3989). Se ainda estiver em revisão, execute `git fetch origin pull/3989/head` e `git switch --detach FETCH_HEAD` logo após `cd SimpleTuner`. Os comandos são para Linux com driver compatível com CUDA 13.2. Para outras plataformas, veja a [instalação](../INSTALL.pt-BR.md). Trabalhe na raiz do repositório.

```bash
git clone https://github.com/bghira/SimpleTuner.git
cd SimpleTuner
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
simpletuner text inspect --help
```

Revise o código do modelo antes de ativar `trust_remote_code`. Até a inspeção executa o tokenizador e o processador. O ID padrão do Hub seleciona a revisão fixada pelo SimpleTuner. Use a mesma na inferência.

## 2. Transforme capítulos em exercícios de escrita

O [Fundgrube](https://huggingface.co/datasets/schneewolflabs/fundgrube) contém 884 capítulos de 25 obras do Project Gutenberg classificadas como domínio público nos EUA. Confira as condições locais e examine o material em busca de linguagem datada e estereótipos. O script fixa a revisão, embaralha os capítulos com a semente 42 e reserva George Eliot para avaliação. Execute uma vez em um diretório novo.

```bash
mkdir -p config/qwen4
python scripts/datasets/qwen4_prose.py
```

Para cada exemplo curto o script usa as últimas 100–180 palavras em parágrafos inteiros como resposta e até dois parágrafos anteriores como contexto. Leia uma linha de `scenes.jsonl` e confira se a continuação preserva a voz e faz a cena avançar.

```bash
simpletuner text inspect data/qwen4/train --trust-remote-code --context-length 1024
simpletuner text inspect data/qwen4/dev --trust-remote-code --context-length 1024
```

A contagem inclui o modelo de conversa e o marcador de fim. Apenas a continuação e seu terminador contribuem para a perda. O conjunto longo é usado separadamente na seção 7.

| Conjunto | Cenas | Tokens totais | Supervisionados | Máximo |
| --- | ---: | ---: | ---: | ---: |
| `train` | 128 | 47,381 | 21,448 | 605 |
| `dev` | 12 | 4,431 | 2,035 | 511 |
| `long` | 8 | 75,452 | 1,283 | 10,608 |

### Escolha os tokens de treinamento

Estas são alternativas aos dados de exemplo. Use JSONL, listas JSON, CSV com cabeçalho e campos de texto ou Parquet. Para selecionar um arquivo, indique seu caminho relativo em `record_file`. Preserve a estrutura de conversas aninhadas.

```jsonl
{"text":"By four o'clock there were three men in the queue, and none of them would admit to being first."}
{"prompt":"Give the dog a reason to distrust the postman.","completion":"The postman had been wearing Father's boots since Tuesday."}
{"messages":[{"role":"system","content":"Write in first person."},{"role":"user","content":"Open a story in a lost property office."},{"role":"assistant","content":"On my third day at the counter a woman came in to claim me."}]}
{"instruction":"Replace the abstract emotion with an action.","input":"He was nervous about the interview.","output":"He wiped his palm on his trousers before he shook her hand."}
{"conversations":[{"from":"human","value":"Cut the filler from 'It was at that moment that the bell rang.'"},{"from":"gpt","value":"The bell rang."}]}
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

### Registre o processo de revisão de um texto

Peça um rascunho ao modelo base, identifique uma falha concreta, escreva o pedido de edição e salve uma versão aprovada. O rascunho explica a emoção. A revisão mostra como o comerciante age. Ponha a conversa até o pedido de edição em `prompt` e só a última resposta em `completion`.

```jsonl
{"prompt": [{"role": "user", "content": "Show that the grocer knows Ada is short of money."}, {"role": "assistant", "content": "A wave of empathy washed over him as he sensed her unspoken struggle."}, {"role": "user", "content": "Keep the two people and the shop. Let him help without embarrassing her."}], "completion": [{"role": "assistant", "content": "Ada counted the coppers a third time. “You’ve forgotten the deposit on the jar,” said Mr Bell.\n\n“I didn’t bring a jar.”\n\nHe tipped his pencils onto the counter. “What do you call that, then?”"}]}
```

O inspetor conta 128 tokens e supervisiona 50. Uma única lista `messages` também ensinaria o rascunho ruim. Separe esses registros do experimento com capítulos. Mantenha todas as versões da mesma cena na mesma divisão e exclua do treino os pedidos de avaliação.

Para criar exemplos, chame `reply` da seção 6 com outra abertura dentro de `model.disable_adapter()`. Preserve o rascunho original. Peça a uma pessoa que faça a revisão e escreva a orientação e a versão final. Salve uma linha JSONL por conversa e inspecione a pasta antes do treino.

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
  "attention_mechanism": "kohaku-fa-auto",
  "tokenizer_max_length": 1024,
  "train_batch_size": 1,
  "gradient_accumulation_steps": 1,
  "optimizer": "torch-adamw",
  "learning_rate": 0.00002,
  "lr_scheduler": "constant",
  "lr_warmup_steps": 0,
  "num_train_epochs": 0,
  "max_train_steps": 128,
  "checkpoint_step_interval": 64,
  "eval_dataset_id": [
    "dev"
  ],
  "evaluation_type": "text",
  "eval_steps_interval": 64,
  "num_eval_images": 12,
  "validation_prompt": "Continue this scene in the same voice for about 120 words. Return only the continuation.\n\nWhen Aunt May died she left me the pawnshop, on condition that I should give up gambling. I went down on the Monday to see what the place was worth, and the first thing I saw in the window was my watch.",
  "validation_step_interval": 128,
  "validation_num_inference_steps": 256,
  "validation_preview": true,
  "validation_preview_steps": 1,
  "seed": 42,
  "tracker_project_name": "qwen4-prose",
  "report_to": "none",
  "musubi_blocks_to_swap": 1
}
```

Rank e alfa de 16 são aplicados às projeções de atenção do decodificador de linguagem. O codificador visual fica congelado. Para LoKr, use as [opções de LyCORIS](../OPTIONS.pt-BR.md) e seu formato de pesos.

Esta execução percorre as 128 cenas uma vez em uma GPU. Para usar épocas, defina `max_train_steps` como 0 e `num_train_epochs` com valor positivo. Use um diretório de saída novo em cada experimento.

O padrão `kohaku-fa-auto` usa KohakuFA-CuTe nas operações de treino compatíveis na H100 e SDPA nativa do PyTorch nas prévias de validação. Para exigir Kohaku nas duas fases, defina `attention_mechanism` como `kohaku-fa`. O script independente da seção 6 usa SDPA nativa para os dois modelos.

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

Os checkpoints e as métricas saem nos passos 64 e 128. A perda mede a previsão da continuação de referência token a token. Na geração livre o modelo usa as próprias palavras como contexto.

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

Mantenha os dois arquivos PEFT juntos em `output/qwen4/` (`adapter_config.json`, `adapter_model.safetensors`). Quando o treino liberar a GPU, salve este código como `infer_qwen4.py`. A tabela permanece na CPU e os demais pesos em uma GPU.

```python
import json
import math
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel

from simpletuner.helpers.data_backend.records import parse_record
from simpletuner.helpers.models.qwen4.memory import offload_ngram_tables
from simpletuner.helpers.models.qwen4.model import REPO, REVISION, encode_record, load_processor
from simpletuner.helpers.models.qwen4.training import Qwen4TrainingModel
from simpletuner.helpers.training.evaluation import TextModelEvaluator

source = Path(snapshot_download(REPO, revision=REVISION))
processor, encoder = load_processor(source)
tokenizer = processor.tokenizer
base = Qwen4TrainingModel.from_pretrained(
    source, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False
)
offload_ngram_tables(base.model.language_model.layers)
model = PeftModel.from_pretrained(base.to("cuda"), "output/qwen4").eval()

prompt = json.loads(Path("config/qwen4/config.json").read_text())["validation_prompt"]
instruction = prompt.split("\n\n", 1)[0]
prompts = [
    prompt,
    instruction + "\n\nThe ferry was a penny each way, a fact which Mr Bell explained to his passengers "
    "twice a day for thirty years. On Thursday a woman paid him a shilling and asked him to keep the "
    "change until she came back.",
    instruction + "\n\nBy the time the last train went through, Nell had darned the same sock twice. "
    "Across the table her brother was still reading the telegram upside down.",
]
dev = Path("data/qwen4/dev/scenes.jsonl")


@torch.inference_mode()
def evaluate():
    evaluator = TextModelEvaluator()
    loss_sum = count = correct = 0
    for line in dev.read_text(encoding="utf-8").splitlines():
        record = parse_record(line, kind="text", root=dev.parent)
        row = encode_record(record, encoder, processor, 1024)
        loss, hits = model(**{k: v.to("cuda") for k, v in row.items()}, evaluator=evaluator)
        loss_sum += loss.item()
        count += row["labels"][:, 1:].ne(-100).sum().item()
        correct += hits.item()
    print(count, loss_sum / count, math.exp(loss_sum / count), correct / count)


@torch.inference_mode()
def reply(text):
    ids = encoder.render_tokens(
        [{"role": "user", "content": text}], add_generation_prompt=True, reasoning_effort="off"
    )
    x = torch.tensor([ids], device="cuda")
    sequence = model.generate(
        input_ids=x,
        attention_mask=torch.ones_like(x),
        do_sample=False,
        max_new_tokens=256,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.decode(sequence[0, x.shape[1]:].tolist(), skip_special_tokens=True)


with model.disable_adapter():
    print("Base")
    evaluate()
    for opening in prompts:
        print(reply(opening))
print("LoRA")
evaluate()
for opening in prompts:
    print(reply(opening))
```

```bash
python infer_qwen4.py
```

A primeira chamada desativa o adaptador. Ambas usam decodificação gulosa com limite de 256 tokens. Cada linha informa tokens supervisionados, perda, perplexidade e acurácia. Compare os textos com os de `output/qwen4/validation_text/`.

Oculte os rótulos e leia as duas respostas em voz alta. A voz do narrador continua a mesma? O relógio e a condição da herança influenciam os acontecimentos? Marque frases que caberiam sem alterações em qualquer história. Uma perda menor em Eliot mede o ajuste a essas passagens. Não decide qual final funciona.

### O que mudou em uma H100

Definimos três aberturas antes do treino. Aqui está o primeiro par completo, gerado com o pedido da configuração. As medidas usam o adaptador exportado e o mesmo modelo congelado com o adaptador desativado.

| Modelo | Perda | Perplexidade | Acurácia por token |
| --- | ---: | ---: | ---: |
| Base | 3.3727 | 29.16 | 40.20% |
| 64 × `1e-4` | 2.7464 | 15.59 | 43.10% |
| 128 × `1e-4` | 2.7089 | 15.01 | 43.69% |
| 128 × `2e-5` | 2.8416 | 17.14 | 42.16% |

Eliot ficou fora do ajuste, mas o Qwen4 pode ter visto os livros no pré-treino. O resultado cobre uma semente e um estilo específico de prosa em inglês.

**Base**

> It was the one I'd wagered to Joe Bonnington in January and lost, and I stood there a moment, feeling the old heat crawl up the back of my neck. The ticket in the glass said it had been pawned that same morning. Which meant either Bonnington had moved fast, or— I turned the idea over carefully, the way you do when you don't want to look a gift horse in the mouth. Maybe somebody had found it fair and square. Maybe Aunt May had known. I bought it back for eleven shillings, which was robbery, and walked out with it ticking against my palm like a second heart. Outside, the street smelled of wet stone and coal smoke. I had a shop now, and a watch, and no intention of giving up gambling.

**Após 128 passos · `2e-5`**

> I hadn't seen it in three years. I'd pawned it in Atlantic City, the night I'd lost the car and the ring and the coat off my back. It was a good watch, too—Elgin, gold-filled, worth more than anything else in the window by a long shot. I stood there on the sidewalk and stared at it through the glass, and a man on a bench beside me lighting a cigarette said, "You want it, son?" I said I did. He said, "Then go in and buy it." I said I had no money. He said, "Then you'd better go in and sell something." I had nothing to sell. He looked at me a long time, and then he reached into his pocket and put a dollar on the ledge between us, and walked away before I could say a word.

Prefiro o diálogo da LoRA sobre comprar e vender. “Elgin, gold-filled” descreve o que um avaliador de penhores veria. A base usa uma comparação conhecida, “ticking against my palm like a second heart”, mas a última frase retoma melhor a promessa à tia May. Com `1e-4` os dois checkpoints pontuaram melhor em Eliot e repetiram trechos nas três aberturas com decodificação gulosa. Com `2e-5` a cena do relógio manteve a coerência. Considere esses efeitos ao escolher o checkpoint.

Cada linha indica passos e taxa de aprendizado. Recarregamos os adaptadores em uma H100 com BF16, Transformers 5.27.1, Flash Linear Attention 0.6.2 e causal-conv1d 1.7.0 compilado para Hopper. As prévias do treino com precisão mista diferiram da geração independente. Compare as duas versões no mesmo processo. Com a taxa menor os outros dois casos evitaram os ciclos, mas o do telegrama copiou a abertura e confundiu quem segurava a meia.

Repetimos o treino de `2e-5` na H100 com `kohaku-fa`. Os 200 tensores LoRA exportados foram idênticos bit a bit aos do modo automático, embora o treinador tenha gerado prévias diferentes da cena da casa de penhores. Use o mesmo backend de inferência para avaliar a escrita.

Para comparar os dois modelos com KohakuFA-CuTe em modo estrito, insira este bloco logo antes de `with model.disable_adapter():` em `infer_qwen4.py`. Execute o script em um novo processo. O ajuste vale para as duas passagens.

```python
from types import SimpleNamespace

from simpletuner.helpers.training.attention_backend import AttentionBackendController, AttentionPhase

cfg = SimpleNamespace(attention_mechanism="kohaku-fa", model_family="qwen4")
AttentionBackendController.apply(cfg, AttentionPhase.EVAL)
```

Com Kohaku nos dois casos, a perplexidade caiu de 29,25 para 17,13. Desta vez preferi a cena do modelo base. O narrador encontrou 43 registros no livro de contas da tia May. Com a LoRA, o narrador declarou que estava morto e a história terminou com um bilhete da tia May dizendo que continuava viva. A perda caiu nos dois backends, mas minha preferência pela continuação mudou.

## 7. Amplie o treinamento

### Experimente um capítulo inteiro

Aumentar o limite por si só mantém os mesmos exemplos. Aqui cada entrada inclui o capítulo inteiro até o desfecho reservado. Sete registros ultrapassam 8.192 tokens e todos os oito cabem em 16.384. O maior tem 10.608 tokens. Apenas 1.283 dos 75.452 são alvos. Inclua o custo de ler o contexto.

```bash
simpletuner text inspect data/qwen4/long --trust-remote-code --context-length 16384
```

Pare o primeiro servidor depois do treino. Na raiz do repositório, execute isto uma vez para criar outro plano e diretório de saída. Comece pelo modelo base sem retomar a execução curta. Mantenha o lote em um e o checkpointing de gradientes ativo.

```bash
python - <<'PY'
import json
from pathlib import Path

src = Path("config/qwen4")
dst = Path("config/qwen4-long")
dst.mkdir()
plan = json.loads((src / "multidatabackend.json").read_text())
plan[0]["instance_data_dir"] = "data/qwen4/long"
(dst / "multidatabackend.json").write_text(json.dumps(plan, indent=2))

cfg = json.loads((src / "config.json").read_text())
cfg.update(
    data_backend_config="config/qwen4-long/multidatabackend.json",
    output_dir="output/qwen4-long",
    tokenizer_max_length=16384,
    musubi_blocks_to_swap=12,
    learning_rate=0.0001,
    max_train_steps=8,
    checkpoint_step_interval=8,
    eval_steps_interval=8,
    validation_step_interval=8,
)
del cfg["validation_prompt"]
cfg["validation_preview"] = False
(dst / "config.json").write_text(json.dumps(cfg, indent=2))
PY
simpletuner server --port 8001 --env qwen4-long
```

Executamos os oito exemplos em uma H100 de 80 GB com troca de 12 blocos e `learning_rate` em `0.0001`. O treino salvou `checkpoint-8` e avaliou 2.035 tokens com perplexidade 23,52.

A avaliação continua com contextos curtos. Para testar a memória de longo alcance, reserve outros capítulos, inclua um fato no começo e escreva um desfecho que dependa dele. Pontue o mesmo desfecho com o contexto completo e com apenas os dois últimos parágrafos. Para 32K, junte capítulos consecutivos do mesmo livro na ordem original antes de separar o desfecho, inspecione com `--context-length 32768` e ajuste `tokenizer_max_length` para o mesmo valor. Verifique a memória com o registro mais longo antes de ampliar o treino.

### Outras opções de memória e desempenho

- **INT8 só nos pesos** aceita `int8-quanto`, `int8-torchao` e `int8-sdnq` em `base_model_precision`. Use `quantize_via` com `cpu` para evitar carregar a base densa primeiro na GPU. Também há `pipeline` e `accelerator`.
- **Transferência para CPU** com `musubi_blocks_to_swap` (1–39) ou `ramtorch` em CUDA/ROCm. Ambos mantêm a tabela de n-gramas na CPU. Musubi move blocos inteiros. RamTorch transfere projeções e mantém os especialistas empacotados no acelerador. Reserve RAM para a tabela e as transferências.
- **Sequências longas** custam mais mesmo dividindo a atenção em blocos. Comece com lote de um. `kohaku-fa-auto` seleciona kernels CuTe compatíveis. Para dimensões repetidas, experimente `dynamo_backend: "inductor"` e `dynamo_use_regional_compilation: true`. Meça após o aquecimento.
- O treinamento com **várias GPUs e vários nós** é gratuito. Você fornece a infraestrutura. Veja o [guia distribuído](../DISTRIBUTED.pt-BR.md) para paralelismo de dados. Cada réplica deve caber no dispositivo com as transferências escolhidas. O Qwen4 não aceita FSDP.

O **paralelismo de contexto** divide um registro longo entre GPUs. Em Hardware, defina **Context Parallel Size** como `2` para duas GPUs e mantenha **Context Parallel Rotation** em `allgather`. Quatro GPUs com tamanho `2` treinam dois lotes independentes. Use `4` para dividir cada registro em quatro. O tamanho deve dividir o número de processos e as quantidades de cabeças de chave e de valor da atenção recorrente.

```json
{
  "context_parallel_size": 2,
  "context_parallel_comm_strategy": "allgather"
}
```

Mantenha `attention_mechanism` em `kohaku-fa-auto`, que usa SDPA nativo nesse modo. Os pesos do modelo continuam replicados. A avaliação e a geração usam uma única GPU, portanto verifique se o maior exemplo de validação cabe nela. Mantenha a mesma topologia ao retomar.

Durante o treinamento, inclusive com uma GPU, o Qwen4 usa acumulação em precisão total sem split-K nas multiplicações de matrizes BF16 no CUDA. Isso reduz as mudanças na seleção de especialistas quando o comprimento das sequências varia entre dispositivos. Mudar a topologia ainda pode alterar quais especialistas processam cada token e como o adaptador é atualizado.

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
