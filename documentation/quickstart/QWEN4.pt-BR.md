# Ensine o Qwen4 a continuar uma cena

O que faria um jogador se herdasse a casa de penhores onde deixou o relógio? Você dará a mesma abertura ao [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) antes e depois de treinar uma LoRA com ficção em inglês. Também medirá como o modelo prevê passagens de uma autora excluída do ajuste.

O **ajuste supervisionado** treina as respostas e a **continuação do pré-treinamento** usa texto puro. Ambos preveem o próximo token. O SimpleTuner atualiza adaptadores PEFT LoRA ou LyCORIS LoKr com a base congelada. Esta integração não oferece treinamento de todos os pesos ou pré-treinamento do zero.

## 1. Planeje a memória e instale

O [modelo](https://huggingface.co/blog/qwen4) tem cerca de 35 bilhões de parâmetros principais e 20,5 bilhões em uma tabela de n-gramas. Reserve cerca de 106 GiB de disco para a revisão escolhida, além dos caches e checkpoints. Usamos uma H100 de 80 GB com pesos BF16, a tabela congelada na RAM do sistema e troca de um bloco do decodificador. Deixe RAM livre para a carga. Veja outras opções na seção 7. [Escolha uma configuração de GPU única pela VRAM](#vram-presets).

Os comandos são para Linux com driver compatível com CUDA 13.2. Para outras plataformas, veja a [instalação](../INSTALL.pt-BR.md). Trabalhe na raiz do repositório.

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

<a id="performance-tuning"></a>

## 8. Otimização de desempenho

**Comece pelo exemplo de treino mais longo, com lote de tamanho um.** Se ele couber em uma GPU, use paralelismo de dados (DDP) para processar mais exemplos. Se uma única sequência precisar de mais memória, divida-a com paralelismo de contexto (CP). Experimente a compilação regional quando as dimensões estiverem estáveis.

<a id="vram-presets"></a>

<details markdown="1">
<summary>Escolha uma GPU para as 128 cenas (24–141 GB)</summary>

Use a configuração original da seção 4 com lote de 1, rank 16, cálculo em BF16 e limite de 1.024 tokens. A maior cena tem 605 tokens. Para capítulos inteiros, consulte a seção 7.

- **24 e 32 GB** · Comece com `24g` ou `32g`. Nas RTX 3090, 4090 e 5090, com uso de VRAM semelhante, BF16 com troca de blocos foi cerca de quatro vezes mais rápido que INT8 com menos trocas.
- **48 GB** · Use `48g` para manter os pesos BF16. Com `48g-int8`, o decodificador ficou na GPU. Cada atualização levou metade do tempo na L40S e um terço na RTX A6000. Verifique a perda no conjunto de avaliação antes de escolher a precisão.
- **80 e 141 GB** · `80g` mantém a tabela de n-gramas na CPU e o recálculo de ativações ligado. Na H200, `141g` mantém o modelo inteiro na GPU e desliga o recálculo.

Reserve **RAM do sistema** para os pesos e os buffers de transferência. Na 4090, só a memória anônima e compartilhada do contêiner chegou a 93 GiB com `24g` e 74 GiB com `24g-int8`. Reserve mais para o cache de arquivos e o sistema operacional. Ambos baixam o checkpoint completo de 106 GiB.

Escolha uma opção em `profile`. Execute o comando uma vez na raiz do repositório para criar uma configuração separada. Ele reutiliza o arquivo de dados da seção 3. Em placas de até 48 GB, mantém a avaliação com dados reservados e omite a prévia de 256 tokens. Transferir pesos a cada token gerado pode consumir a maior parte do tempo. O script de inferência da seção 6 ainda precisa de espaço para o decodificador BF16.

```bash
profile=48g-int8
python - "$profile" <<'PY' &&
from pathlib import Path
import json
import sys

profile = sys.argv[1]
table = dict(musubi_blocks_to_swap=0, ramtorch=True, ramtorch_transformer_percent=0)
int8 = dict(base_model_precision="int8-torchao", quantize_via="pipeline")
profiles = {
    "24g": dict(musubi_blocks_to_swap=32),
    "24g-int8": dict(musubi_blocks_to_swap=28, **int8),
    "32g": dict(musubi_blocks_to_swap=27),
    "32g-int8": dict(musubi_blocks_to_swap=18, **int8),
    "48g": dict(musubi_blocks_to_swap=18),
    "48g-int8": {**table, **int8},
    "80g": table,
    "141g": dict(musubi_blocks_to_swap=0, gradient_checkpointing=False),
}
cfg = json.loads(Path("config/qwen4/config.json").read_text())
cfg.update(profiles[profile])
if profile.startswith(("24g", "32g", "48g")):
    cfg.pop("validation_prompt")
    cfg["validation_preview"] = False
cfg["output_dir"] = "output/qwen4-" + profile
dest = Path("config/qwen4-" + profile)
dest.mkdir()
(dest / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
PY
simpletuner server --port 8001 --env "qwen4-$profile"
```

Na seção 6, altere apenas o caminho do adaptador em `PeftModel.from_pretrained` para `output/qwen4-<profile>`. Mantenha o arquivo de prompt original.

</details>

<details markdown="1">
<summary>Compare tempos e memória em uma GPU</summary>

Medimos as atualizações 3–12 do otimizador nas mesmas cenas embaralhadas com `kohaku-fa-auto`. Quanto menor, mais rápido. Medimos a VRAM a cada 0,5 s ao longo de cada execução. Picos curtos podem ser maiores. Compare as linhas da mesma GPU, pois a RAM e a velocidade de PCIe variam. Os testes de 12 passos medem capacidade e velocidade. Só a H100 e a H200 concluíram aqui o tutorial de 128 cenas.

O número após a precisão é `musubi_blocks_to_swap`. Transferir um único bloco já move a tabela de n-gramas de 38,15 GiB para a RAM do sistema. **†** indica os testes com `gradient_checkpointing: false`. Os demais mantiveram o recálculo ligado.

Nas linhas **CPU**, somente a tabela de n-gramas fica na CPU (`ramtorch: true`, `ramtorch_transformer_percent: 0`, sem troca de blocos). INT8 usa `int8-torchao` e `quantize_via: "pipeline"`. O Qwen4 aceita BF16 e INT8 apenas para pesos. FP8 e NVFP4 estão indisponíveis mesmo em GPUs compatíveis.

| GPU | Base · blocos | s/atualização | Pico em GiB |
| --- | --- | ---: | ---: |
| 3090 · 24 GB | BF16 · 32 | 16,696 | 18,61 |
| 3090 · 24 GB | INT8 · 28 | 63,266 | 18,67 |
| 4090 · 24 GB | BF16 · 32 | 10,365 | 18,76 |
| 4090 · 24 GB | BF16 · 30 | 9,839 | 21,92 |
| 4090 · 24 GB | INT8 · 28 | 39,739 | 18,82 |
| 5090 · 32 GB | BF16 · 32 | 5,437 | 19,02 |
| 5090 · 32 GB | BF16 · 27 | 4,752 | 26,93 |
| 5090 · 32 GB | BF16 · 25 | 4,499 | 30,10 |
| 5090 · 32 GB | INT8 · 18 | 18,958 | 27,04 |
| RTX A6000 · 48 GB | BF16 · 18 | 14,875 | 40,75 |
| RTX A6000 · 48 GB | BF16 · 23 | 18,594 | 32,84 |
| RTX A6000 · 48 GB | INT8 · 0 (CPU) | 4,927 | 40,17 |
| L40S · 48 GB | BF16 · 18 | 5,823 | 40,93 |
| L40S · 48 GB | INT8 · 9 | 11,482 | 33,98 |
| L40S · 48 GB | INT8 · 4 | 6,731 | 37,96 |
| L40S · 48 GB | INT8 · 0 (CPU) | 2,904 | 40,35 |
| A100 PCIe · 80 GB | BF16 · 1 | 1,798 | 67,64 |
| A100 PCIe · 80 GB | BF16 · 0 (CPU) | 1,263 | 67,78 |
| A100 PCIe · 80 GB | BF16 · 0 (CPU) † | 0,804 | 79,17 |
| H100 · 80 GB | BF16 · 1 | 0,732 | 67,95 |
| H100 · 80 GB | BF16 · 0 (CPU) | 0,580 | 68,01 |
| H100 · 80 GB | BF16 · 0 (CPU) † | 0,356 | 79,17 |
| H200 · 141 GB | BF16 · 0 | 0,517 | 106,15 |
| H200 · 141 GB | BF16 · 0 † | 0,334 | 117,56 |

As configurações BF16 deixam cerca de 5 GiB livres em placas de 24 e 32 GB. Se houver espaço tanto para a maior cena quanto para a avaliação, tente reduzir `musubi_blocks_to_swap` para 30 na 4090 ou 25 na 5090. Economizamos cerca de 5% por atualização, mas sobraram apenas cerca de 2 GiB.

INT8 tem um custo inicial. Na RTX A6000, as 12 atualizações, incluindo carregamento, quantização, salvamento e avaliação, levaram **393 s** com `48g-int8` e **381 s** com `48g`. As atualizações mais rápidas de INT8 fazem mais diferença em treinos longos.

**Mantenha o recálculo de ativações com 80 GB.** Sem ele, os testes curtos na A100 e na H100 atingiram 79,17 GiB. A tentativa completa na H100 parou após duas atualizações com erro do cuBLASLt. Com recálculo e apenas a tabela de n-gramas na CPU, `80g` terminou em 162 s, com média de 0,550 s por atualização e pico de 68,13 GiB.

Na H200 com todos os pesos na GPU, desativar o recálculo reduziu o tempo do teste de 12 passos de 0,517 para 0,334 s por atualização. As 128 atualizações, a avaliação e as prévias levaram 135 s incluindo a inicialização do servidor, com os pesos já baixados. O pico foi de 118,90 GiB. Em placas maiores, experimente essas opções e meça de novo para sequências mais longas. Não testamos B200 nem B300 aqui.

</details>

<details markdown="1">
<summary>Compare execuções completas na mesma H100</summary>

Repetimos as seções 4 e 7 em uma H100 de 80 GB antes e depois das melhorias. Usamos a semente 42, rank 16, `kohaku-fa-auto` e os pesos fixados. Excluímos as duas primeiras atualizações e a de número 65, após o salvamento e a avaliação intermediários. O treinador calculou a perplexidade nos mesmos 2.035 tokens reservados.

[`bf967fa3f`](https://github.com/bghira/SimpleTuner/commit/bf967fa3fcca3593d9ae91c9564bf8d4e7fcd0c9) → [`b2cb9c84e`](https://github.com/bghira/SimpleTuner/commit/b2cb9c84ebdf294124787e34f06d46e191f50008) · PyTorch 2.15.0+cu132 · Transformers 5.27.1 · TorchAO 0.18.0 · Triton 3.9.0

| Execução | Atualizações | s/atualização | Pico em GiB | Perplexidade em dev |
| --- | --- | ---: | ---: | ---: |
| Cenas · Antes | 128 | 0,889 | 67,98 | 17,14 |
| Cenas · Depois | 128 | 0,702 | 67,95 | 17,07 |
| Capítulos · Antes | 8 | 12,998 | 69,88 | 22,95 |
| Capítulos · Depois | 8 | 5,800 | 69,63 | 23,15 |

Da inicialização do servidor até o fim, incluindo salvamentos, avaliação e prévias, as cenas levaram 265 s antes e 230 s depois. A repetição do código original com cache aquecido levou 247 s. Os capítulos levaram 197 s antes e 140 s depois. Esses totais excluem o download do modelo.

Nas 128 cenas, cada atualização levou **21% menos tempo**. Nos oito capítulos inteiros, a mesma GPU foi **2,24 vezes mais rápida**. A perplexidade variou em direções opostas. Uma única semente e um conjunto de avaliação pequeno não comprovam uma melhora na escrita.

Também recarregamos os dois adaptadores de cenas com o script SDPA da seção 6. As respostas do modelo base coincidiram nos três prompts. Na cena do telegrama, o adaptador anterior copiou a abertura. O novo começou com diálogo. Na recarga, a perplexidade de avaliação foi de 17,21 e 17,05, respectivamente. Mantenha os parâmetros de inferência ao comparar checkpoints.

</details>

<a id="checkpointing-8k"></a>

**8K em BF16 com uma GPU.** Em uma H100 de 80 GB, economize VRAM guardando na CPU as entradas usadas pelo checkpointing. Em uma H200 de 141 GB, aplicar checkpointing a três de cada oito camadas aumentou a vazão em **19,2%** em relação ao uso em todas as camadas. O pico de memória alocada subiu **53,29 GiB**.

<details markdown="1">
<summary>Escolha uma estratégia de checkpointing para 8.192 tokens</summary>

Medimos diretamente o modelo de treino do Qwen4 com um trecho de 8.192 tokens do [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) por atualização. Usamos LoRA em BF16 (rank e alfa 8), AdamW fundido e compilação regional do Inductor com `kohaku-fa-auto`. Após três atualizações de aquecimento, cronometramos 16 atualizações consecutivas com trechos diferentes. As tabelas mostram o tempo médio por atualização, o total de tokens de entrada dividido pelo tempo decorrido e os picos de memória do PyTorch. Excluímos carregamento, compilação, avaliação e salvamento.

| GPU e checkpointing | ms/atualização | Tokens de entrada/s | Alocada (GiB) | Reservada (GiB) |
| --- | ---: | ---: | ---: | ---: |
| H100 · `unsloth`, todas as camadas | 1.321,4 | 6.199 | 70,72 | 71,90 |
| H200 · `torch`, todas as camadas | 1.012,8 | 8.088 | 79,43 | 79,77 |
| H200 · `torch`, as 3 primeiras de cada 8 camadas | 849,7 | 9.641 | 132,72 | 132,99 |

Para **uma H200**, incorpore estes campos à configuração da seção 4. Use um novo diretório de saída e exemplos longos o suficiente para preencher o contexto.

```json
{
  "lora_rank": 8,
  "lora_alpha": 8,
  "tokenizer_max_length": 8192,
  "attention_mechanism": "kohaku-fa-auto",
  "ramtorch": true,
  "ramtorch_target_modules": "model.language_model.layers.*",
  "ramtorch_transformer_percent": 0,
  "musubi_blocks_to_swap": 0,
  "gradient_checkpointing": true,
  "gradient_checkpointing_backend": "torch",
  "gradient_checkpointing_interval": 3,
  "gradient_checkpointing_segment_stride": 8,
  "dynamo_backend": "inductor",
  "dynamo_use_regional_compilation": true,
  "dynamo_fullgraph": true,
  "dynamo_wrapper": "cpp"
}
```

Para **uma H100**, defina `gradient_checkpointing_backend` como `unsloth` e remova `gradient_checkpointing_interval` e `gradient_checkpointing_segment_stride`. Assim, o próprio SimpleTuner transfere as ativações para a CPU. Na H200, se faltar memória com a estratégia de 3 a cada 8 camadas, remova os mesmos dois campos e mantenha `torch`.

**Por que três a cada oito?** O Qwen4 usa atenção indexada a cada quatro camadas. Com checkpointing nas camadas 1–3, 9–11 e assim por diante, o modelo recalcula 15 das 40 camadas e mantém as ativações de todas as camadas de atenção indexada. Em um perfil separado, o número de lançamentos de kernels permaneceu em 4.558 na passagem direta e caiu de 7.572 para 4.507 na retropropagação.

**Qual foi o ganho com a compilação regional?** Em outro teste na H200 com os pesos do adaptador fixos e checkpointing em todas as camadas, a mediana de oito atualizações caiu de 1.863 ms no modo eager para 1.005 ms com a compilação regional. A estratégia de 3 a cada 8 camadas esgotou a memória no modo eager. Veja [outras estratégias testadas com SDPA nativo](../experimental/SEGMENTED_CHECKPOINTING.pt-BR.md#qwen4).

**Quais tensores são transferidos?** A tabela congelada de n-gramas de 38,15 GiB fica na CPU. Em 8K, a camada 2 lê 32 MiB de linhas na passagem direta e as lê de novo no recálculo. Os demais pesos do decodificador ficam na GPU. As transferências maiores na H100 trazem de volta as entradas das camadas salvas para a retropropagação. O Dynamo não registrou quebras de grafo nas regiões compiladas do decodificador, incluindo a consulta na CPU.

Usamos PyTorch 2.15.0+cu132, Transformers 5.27.1 e PEFT 0.22.0 com `TORCH_BLAS_PREFER_CUBLASLT=1` e `PYTORCH_ALLOC_CONF=expandable_segments:True`.

</details>

<details markdown="1">
<summary>Teste a pré-busca, o recálculo seletivo ou a transferência de ativações intermediárias para a CPU</summary>

**Configurações do treinador.** Estas opções exigem as [mudanças nas ativações do Qwen4](https://github.com/bghira/SimpleTuner/pull/4035). Comece com a configuração acima para sua GPU. Com o código integrado ao modelo, cronometramos mais 16 atualizações por configuração. Ao iniciar, o treinador testa a pré-busca e a mantém se o tempo total das passagens de ida e volta cair mais de 2%.

- **H100.** Defina `gradient_checkpointing_offload_prefetch` como `true`. A vazão subiu de 6.126 para 7.179 tokens de entrada/s com 70,72 GiB alocados. Se houver VRAM disponível, experimente `4` em `qwen4_keep_indexed_layers`. Com `5`, medimos 7.285 tokens/s e 77,27 GiB reservados, com pouca margem livre.
- **H200, maior vazão.** Remova `gradient_checkpointing_interval` e `gradient_checkpointing_segment_stride`. Defina `gradient_checkpointing` como `false`, `qwen4_gdn_budget_layers` como `20` e `qwen4_gdn_memory_budget` como `0.60`. Medimos 10.041 tokens/s com 133,11 GiB alocados, ante 9.666 tokens/s com checkpointing em 3 de cada 8 camadas.
- **H200, menos VRAM.** Mantenha o esquema de 3 a cada 8 camadas. Defina `qwen4_offload_intermediate_layers` como `36` e `gradient_checkpointing_offload_prefetch` como `true`. Transferir algumas ativações entre segmentos para a CPU reduziu o pico de memória alocada de 132,72 para 124,47 GiB com 9.538 tokens/s.

**Experimentos originais.** A tabela mostra as 16 atualizações medidas com cada protótipo original. Agora o treinador deixa o PyTorch reutilizar memória no fluxo CUDA que consome os dados, o que permite variar o tamanho dos buffers de restauração.

| GPU e protótipo | ms/atualização | Tokens de entrada/s | Alocada (GiB) | Reservada (GiB) |
| --- | ---: | ---: | ---: | ---: |
| H100 · Pré-busca das entradas de checkpointing | 1.143,2 | 7.166 | 70,72 | 73,93 |
| H100 · Pré-busca e ativações salvas de 4 camadas | 1.109,0 | 7.387 | 74,96 | 77,84 |
| H100 · Dois buffers de restauração e ativações salvas de 5 camadas | 1.094,4 | 7.485 | 76,81 | 77,86 |
| H200 · Orçamento de memória em 20 camadas de Gated DeltaNet | 818,6 | 10.007 | 133,11 | 133,40 |

**H100.** Com um identificador estável para cada ponto de checkpointing, o SimpleTuner aprendeu qual entrada buscar em seguida. Em um perfil separado, a parcela do tempo de transferência de volta à GPU que coincidiu com o processamento na GPU passou de 0% para **93,3%**. Foram 38 transferências de 256 MiB cada (9,5 GiB). As duas execuções lançaram 12.132 kernels. Só a pré-busca aumentou a vazão em **15,6%** com o mesmo pico de memória alocada.

Mantivemos as ativações das camadas de atenção indexada 28, 32, 36 e 40. Outro protótipo incluiu a camada 24 e alternou entre dois buffers na GPU ao restaurar as entradas. Essa versão superou a vazão de referência da H100 em **20,7%**. Em oito atualizações nas mesmas condições, a reutilização dos buffers eliminou 16 novas tentativas de alocação. Incluir uma sexta camada esgotou a memória.

**H200.** Desativamos o checkpointing de camadas inteiras e deixamos o Inductor escolher quais tensores intermediários recalcular em 20 camadas de Gated DeltaNet. Com um [orçamento regional de memória para ativações](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/autograd/graph.py#L574-L644) de `0.60`, os tensores intermediários salvos por camada afetada passaram de 3.105 para 671 MiB. A vazão aumentou **3,8%** em relação à estratégia de 3 a cada 8 camadas.

Outro protótipo na H200 manteve a estratégia de 3 a cada 8 camadas e transferiu algumas ativações de MoE e Gated DeltaNet para a CPU. Na comparação com as mesmas oito entradas, o pico de memória alocada caiu **8,06 GiB** e a mediana do tempo por atualização subiu de 841 para 849 ms.

Fixamos os pesos do adaptador e comparamos cada variante com o checkpointing em todas as camadas na mesma GPU. A perda coincidiu nas oito entradas. Os gradientes variaram ligeiramente. Antes de um treino mais longo, compare a perda em dados reservados e os textos gerados com seus próprios exemplos.

</details>

**Testes com contexto longo.** As tabelas mostram **tokens de entrada/s somados em todas as GPUs** e **pico de memória em GiB na GPU de maior consumo**. Os testes curtos de LoRA de rank 8 usaram texto sintético repetido. Use-os como ponto de partida e meça a velocidade e a perda em dados reservados do seu conjunto. A seção 9 usa outro teste, com rank 16.

<details markdown="1">
<summary>Treine com sequências de 32K a 128K tokens em H200</summary>

Para 32K em quatro H200, incorpore estes campos à configuração da seção 4. Use um novo diretório de saída e exemplos desse tamanho. Aumentar `tokenizer_max_length` só altera o limite. Para 64K ou 128K, use `65536` ou `131072`. Verifique a validação separadamente, pois ela roda em uma única GPU.

```json
{
  "lora_rank": 8,
  "lora_alpha": 8,
  "attention_mechanism": "diffusers",
  "gradient_checkpointing": true,
  "tokenizer_max_length": 32768,
  "num_processes": 4,
  "context_parallel_size": 4,
  "context_parallel_comm_strategy": "allgather",
  "musubi_blocks_to_swap": 1
}
```

As duas colunas usam execução imediata (eager), a operação recorrente fundida do Gated DeltaNet e a troca de um bloco. A tabela de n-gramas fica na RAM do sistema. A última coluna mostra o pico com a carga equilibrada.

| Contexto | GPUs | Ordem inicial | Equilibrado | Ganho | GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32K | 1 | 1.915 | — | — | 127,48 |
| 32K | 2 | 3.014 | 3.638 | +20,7% | 98,73 |
| 32K | 4 | 5.283 | 6.608 | +25,1% | 84,05 |
| 64K | 4 | 3.415 | 4.881 | +42,9% | 100,01 |
| 128K | 4 | 1.990 | 3.072 | +54,4% | 131,89 |

Com 32K, quatro GPUs processam uma sequência **3,45 vezes** mais rápido que uma. O SimpleTuner combina automaticamente consultas do início e do fim quando o dropout da atenção é zero e cada metade da partição de CP contém blocos inteiros de 512 tokens. Em outra medição de 32K com todos os pesos na GPU, o tempo de atenção dos quatro processos passou de 0,55–3,20 s para 1,87 s por processo. O processo 0 passou de 2,97 para 0,10 s em NCCL.

</details>

<details markdown="1">
<summary>Escolha entre mais exemplos e um contexto maior</summary>

Com quatro GPUs, um exemplo por réplica e sem acumulação, use `context_parallel_size` igual a `1` para quatro exemplos independentes, `2` para dois exemplos ou `4` para um exemplo. Considere o lote global ao comparar atualizações.

| 4 × H200, 32K | Exemplos/passo | Blocos trocados | Tokens/s | GiB |
| --- | ---: | ---: | ---: | ---: |
| DDP | 4 | 1 | 7.640 | 128,34 |
| CP4 | 1 | 1 | 6.608 | 84,05 |
| 2 × CP2 | 2 | 0 | 6.072 | 138,96 |
| Divisão sequencial (protótipo) | 2 | 0 | 3.862 | 114,69 |

O DDP alcançou 3,99 vezes a vazão de uma GPU ao processar quatro vezes mais exemplos. As duas últimas linhas usam o mesmo lote global, todos os pesos na GPU e a ordem inicial das consultas. O protótipo colocou 20 camadas em cada GPU do par. Transferiu 1 GiB de ativações entre estágios e devolveu os gradientes. Só um estágio rodou por vez. Essa distribuição não está disponível no treinador.

</details>

<details markdown="1">
<summary>Escolha o que transferir para a CPU em uma H100 de 80 GB</summary>

Para 8K em BF16, experimente manter na CPU apenas a tabela congelada de n-gramas (38,15 GiB). Incorpore estas opções à seção 4. O backend de checkpointing `unsloth` transfere as ativações salvas para a CPU. O treino continua no SimpleTuner.

```json
{
  "lora_rank": 8,
  "lora_alpha": 8,
  "attention_mechanism": "diffusers",
  "gradient_checkpointing": true,
  "tokenizer_max_length": 8192,
  "gradient_checkpointing_backend": "unsloth",
  "musubi_blocks_to_swap": 0,
  "ramtorch": true,
  "ramtorch_target_modules": "model.language_model.layers.*",
  "ramtorch_transformer_percent": 0
}
```

Defina `ramtorch_transformer_percent` como `100` para transferir as 602 projeções compatíveis (3,32 GiB). Os especialistas BF16 agrupados ainda ocupam cerca de 60 GiB na GPU. Para mover blocos inteiros, desative `ramtorch` e defina `musubi_blocks_to_swap` como `4`.

| Contexto | Pesos | Na CPU | Checkpointing | Tokens/s | GiB |
| --- | --- | --- | --- | ---: | ---: |
| 4K | BF16 | Só a tabela | torch | 1.231 | 74,76 |
| 4K | BF16 | Musubi × 4 | torch | 1.062 | 70,02 |
| 8K | BF16 | RamTorch 100% | torch | Sem memória | — |
| 8K | BF16 | Musubi × 4 | torch | 899 | 77,89 |
| 8K | BF16 | Só a tabela | unsloth | 941 | 74,54 |
| 8K | BF16 | RamTorch 100% | unsloth | 894 | 74,49 |
| 8K | BF16 | Musubi × 4 | unsloth | 876 | 68,85 |
| 12K | BF16 | RamTorch 100% | unsloth | 738 | 78,17 |
| 8K | INT8 | RamTorch 100% | torch | 815 | 53,90 |
| 8K | INT8 | Musubi × 4 | torch | 604 | 52,23 |

Os testes INT8 usaram `base_model_precision` = `int8-torchao` e `quantize_via` = `pipeline`. Ambos salvaram adaptadores. O arredondamento na desquantização pode alterar as atualizações. Verifique a perda em dados reservados antes de um treino longo.

Em oito passos com 4K, aprender a ordem de execução do decodificador reduziu os dados pré-carregados sem uso de 1,91 para 0,18 GiB e as transferências sob demanda na passagem direta de 7,52 para 3,69 GiB. Com várias GPUs, confira o espaço livre em `/dev/shm`. Se faltar espaço, aumente-o ou use `SIMPLETUNER_RAMTORCH_SHARED_PARAMETERS=0` para manter uma cópia na CPU por processo. Em um teste de RamTorch com 8K em duas H200, desativar o compartilhamento dos pesos permitiu usar CP2 a 1.398 tokens/s (pico de 76,92 GiB) em um contêiner com apenas 64 MiB de memória compartilhada.

</details>

<details markdown="1">
<summary>Decida quando a compilação regional vale a pena</summary>

Meça o primeiro passo separadamente. Para comprimentos de sequência recorrentes, incorpore estas opções a uma configuração que já funcione em modo eager. Altere `dynamo_wrapper` para `python` para comparar os wrappers.

```json
{
  "dynamo_backend": "inductor",
  "dynamo_use_regional_compilation": true,
  "dynamo_fullgraph": true,
  "dynamo_wrapper": "cpp"
}
```

| Hardware em 32K | Modo | Passo 1 (s) | Demais passos (s) | Tokens/s | GiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 × H100 | Eager | 42,84 | 18,98 | 1.727 | 40,2 |
| 2 × H100 | Python | 48,20 | 16,06 | 2.041 | 45,3 |
| 2 × H100 | C++ | 48,22 | 15,92 | 2.058 | 40,2 |
| 4 × H200 | Eager | 6,85 | 4,71 | 6.957 | 123,8 |
| 4 × H200 | C++ | 108,88 | 3,36 | 9.761 | 124,2 |

Compare as linhas do mesmo hardware. As H100 usaram cache aquecido, CP2, troca de 39 blocos e a ordem inicial das consultas. As H200 usaram cache vazio, CP4, consultas equilibradas e todos os pesos na GPU. O C++ economizou cerca de 1,35 s por passo posterior nas H200. Nesse ritmo, são necessários mais 76 passos para compensar os 102 s extras do primeiro.

Para reproduzir as linhas de compilação nas H200, defina `musubi_blocks_to_swap` como `0` e deixe `ramtorch` desativado. O exemplo anterior de 32K troca um bloco e economiza cerca de 40 GiB por GPU em modo eager.

Os dois wrappers registraram zero quebras de grafo. Após quatro atualizações nas H200, a similaridade de cosseno entre as matrizes B de LoRA em eager e C++ foi de 0,788. Pesos finitos por si só não comprovam convergência equivalente. Compare a perda em dados reservados e os textos gerados após treinar com o mesmo número de tokens.

</details>

<details markdown="1">
<summary>Compare H100 e H200 com a mesma transferência para CPU</summary>

Essas medições de referência usaram a implementação inicial de CP, execução eager e troca de 39 blocos. Em cada linha todas as GPUs processam uma única sequência. Os valores incluem o custo de transferir pesos. Uma H100 ficou sem memória em 64K e duas em 128K.

| Contexto | GPUs | H100 tokens/s | H200 tokens/s | Ganho na H200 |
| --- | ---: | ---: | ---: | ---: |
| 32K | 1 | 370 | 466 | +26,2% |
| 32K | 2 | 568 | 710 | +24,8% |
| 32K | 4 | 835 | 1.000 | +19,8% |
| 64K | 4 | 589 | 751 | +27,5% |
| 128K | 4 | 375 | 482 | +28,4% |

Duas H100 atingiram 376 tokens/s com 64K (71,88 GiB por GPU). Com 128K, quatro H100 chegaram ao pico de 73,67 GiB por GPU.

Com 32K em quatro H100, reduzir a troca para 12 blocos elevou a vazão de 835 para 918 tokens/s e o pico de 25,85 para 68,57 GiB. Com 39 blocos, intervalo de checkpointing 7 e passo de segmento 8, o uso chegou a 42,47 GiB a 829 tokens/s. Com intervalo 2 e passo 4, faltou memória. Use primeiro a VRAM livre para manter mais pesos na GPU.

Em quatro H200 com 32K e troca de 39 blocos, só a operação recorrente fundida elevou a vazão de 1.000 para 2.887 tokens/s. Manter todos os pesos na GPU elevou o valor para 5.546 antes de equilibrar as consultas. Uma única H200 precisou transferir pesos para a CPU mesmo em 32K.

</details>

<details markdown="1">
<summary>Por que o Gated DeltaNet mantém o estado recorrente em FP32</summary>

Em uma H100 com 32K e troca de 39 blocos, a operação recorrente fundida elevou o treino de 370 para 1.334 tokens/s. A tabela isola uma operação do Gated DeltaNet com oito cabeças de valor, incluindo as passagens direta e reversa. A saída em eager e os cinco gradientes de entrada coincidiram bit a bit com o Transformers.

| Contexto | Transformers (ms) | Fundida (ms) | Aceleração |
| --- | ---: | ---: | ---: |
| 8K | 96,33 | 5,25 | 18,4× |
| 32K | 658,16 | 19,04 | 34,6× |
| 64K | 2.193,11 | 37,28 | 58,8× |
| 128K | 7.946,59 | 73,56 | 108,0× |

Com uma entrada de 32K, a operação fundida reduziu o grafo de cálculo recorrente de 8.269 nós para 79. Com Inductor e C++, a operação isolada em 128K levou 49,66 ms.

O kernel usa produtos de matrizes em BF16 e estado em FP32. Simulamos o arredondamento do estado a cada 64 tokens com ativações reais da primeira camada em 32K e um gradiente de saída fixo. Os erros são relativos à norma L2 da referência FP32. A última coluna mostra o maior dos cinco erros de gradiente de entrada.

| Estado | Erro de saída | Erro máximo de gradiente |
| --- | ---: | ---: |
| FP32 | 0% | 0% |
| BF16, mais próximo | 3,99% | 5,39% |
| BF16, estocástico | 0,81% | 4,99% |
| BF16, compensação de Kahan | 0,21% | 1,28% |
| INT8, por coluna | 8,55% | 30,40% |

O treino sempre usa estado em FP32. A quantização apenas dos pesos para INT8 preserva esse estado.

</details>

<details markdown="1">
<summary>Como reproduzir os testes de contexto longo com SDPA nativo</summary>

Os testes usaram `Qwen/Qwen4-35B-A3B`, cálculo BF16, LoRA com rank e alfa 8, AdamW, SDPA nativo do PyTorch, um exemplo por réplica e um passo de acumulação. Usamos checkpointing completo das ativações salvo indicação em contrário. Os exemplos repetem um trecho curto até atingir o comprimento exato. 32K equivale a 32.768 tokens, incluindo o prompt.

**Hardware e software dos testes de contexto longo** · H100 80 GB · H200 141 GB · PyTorch 2.15.0+cu132 · Transformers 5.27.1 · PEFT 0.22.0

Os exemplos de contexto longo definem `attention_mechanism` como `diffusers` para medir sempre o SDPA nativo. Com CP, `kohaku-fa-auto` também seleciona o SDPA nativo. A comparação entre treinadores em 8K da seção 9 usa seleção automática de CuTe.

Descarte o primeiro passo e divida o total de tokens de entrada pelo tempo total dos passos medidos. Conte cada sequência apenas uma vez entre os processos de CP. Medimos mais dois ou três passos e coletamos o uso de memória a cada um ou dois segundos. Picos breves podem ser maiores. Excluímos carregamento, salvamento e avaliação. Repita com exemplos reais, pois o texto influencia a seleção dos especialistas.

</details>

<a id="8-compare-opcoes-de-treinamento-do-qwen4"></a>

## 9. Compare opções de treinamento do Qwen4

Uma H100 de 80 GB, todas as 40 camadas, LoRA BF16 de rank 16, lote de um, 8.192 tokens de entrada, AdamW fundido e tabela de n-gramas congelada na CPU. Ambos usaram as mesmas sequências pré-tokenizadas. A tabela mostra a mediana da taxa em sete passos após dois de aquecimento e o pico de alocação do PyTorch incluindo o aquecimento (PyTorch 2.15.0+cu132, Transformers 5.27.1, PEFT 0.22.0, Unsloth Zoo 2026.12.9).

| Treinador | Fluxo para Qwen4 | Tokens de entrada/s | Pico alocado |
| --- | --- | ---: | ---: |
| SimpleTuner | LoRA, LoKr, INT8, métricas de avaliação e respostas ao vivo | 8056 | 77,73 GiB |
| [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit) | Kernels LoRA otimizados e um checkpoint de 4 bits separado para treinamento | 8109 | 72,98 GiB |
| [TRL](https://huggingface.co/docs/trl/en/sft_trainer) | Treinadores Python para SFT e [Qwen4 async GRPO](https://huggingface.co/blog/qwen4) | — | — |
| [Axolotl](https://docs.axolotl.ai/docs/models/qwen4.html) | Receitas YAML para QLoRA de texto e visão | — | — |

O SimpleTuner usou compilação regional e seleção automática de CuTe. O Unsloth 2026.12.11 usou recálculo. Neste teste curto, o Unsloth foi cerca de 0,7% mais rápido e usou 4,75 GiB a menos. A taxa exclui carregamento, preparo, compilação inicial, gravação e avaliação. Um traço indica que falta uma medição equivalente. Os tempos não preveem convergência nem duração total.

<a id="9-solucao-de-problemas"></a>

## 10. Solução de problemas

| Sintoma | O que verificar |
| --- | --- |
| Registro acima do limite | Confira a linha indicada. Encurte o texto ou reduza os quadros antes de aumentar o limite. |
| Nenhum alvo supervisionado | Confira se há uma resposta não vazia do assistente e se os turnos estão na ordem correta. |
| Falta de memória ao iniciar | Verifique a localização dos pesos. Um contexto menor reduz a memória de ativações após o carregamento. |
| Falha ao carregar o adaptador | Confira os dois arquivos PEFT, a revisão da base e o tipo de adaptador. LoKr usa outro carregador. |

[DATALOADER](../DATALOADER.pt-BR.md) · [OPTIONS](../OPTIONS.pt-BR.md) · [API](../api/TUTORIAL.pt-BR.md)
