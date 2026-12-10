# Quickstart de continuacao AnyFlow

Este guia mostra como continuar o objetivo de treino AnyFlow em um dataset Wan downstream. Para a visao geral da implementacao, veja [AnyFlow](../experimental/ANYFLOW.pt-BR.md).

Os checkpoints publicos NVIDIA AnyFlow sao pipelines Diffusers completos com pesos completos do transformer, nao adapters LoRA. Nao aponte `init_lora` para esses repositorios. Use `init_lora` apenas quando voce tiver um arquivo ou repositorio LoRA compativel com SimpleTuner.

## Qual checkpoint usar

Use os checkpoints AnyFlow T2V bidirecionais como transformer pretreinado:

- `nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers`
- `nvidia/AnyFlow-Wan2.1-T2V-14B-Diffusers`

Mantenha o checkpoint Wan original como fonte para text encoder, tokenizer, VAE e scheduler:

- `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`
- `Wan-AI/Wan2.1-T2V-14B-Diffusers`

Os checkpoints FAR (`nvidia/AnyFlow-FAR-*`) usam uma arquitetura causal AnyFlow e nao sao o alvo deste quickstart do SimpleTuner.

## Config de exemplo

Comece com a config normal do Wan quickstart e altere os campos de modelo e destilacao:

```json
{
  "model_family": "wan",
  "model_type": "lora",
  "pretrained_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_t5_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_vae_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_transformer_model_name_or_path": "nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_transformer_subfolder": "transformer",
  "data_backend_config": "config/wan/multidatabackend.json",
  "output_dir": "output/wan-anyflow-lora",
  "lora_rank": 32,
  "lora_alpha": 32,
  "train_batch_size": 1,
  "gradient_accumulation_steps": 1,
  "learning_rate": 0.0001,
  "max_train_steps": 1000,
  "distillation_method": "anyflow",
  "distillation_config": {
    "anyflow": {
      "stage": "forward",
      "diffusion_ratio": 0.5,
      "consistency_ratio": 0.25,
      "central_difference_epsilon": 0.005,
      "gate_value": 0.25,
      "deltatime_type": "r",
      "loss_weight": 1.0
    }
  }
}
```

Execute o treino no diretorio do SimpleTuner:

```bash
simpletuner train
```

O LoRA resultante continua a partir do transformer AnyFlow destilado e mantem o objetivo AnyFlow ativo durante o fine-tuning downstream.

## Se voce tiver um LoRA AnyFlow

Se um LoRA AnyFlow extraido for publicado separadamente, use o checkpoint Wan original e carregue o adapter com `init_lora`:

```json
{
  "model_family": "wan",
  "model_type": "lora",
  "pretrained_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_t5_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_vae_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "init_lora": "your-org/anyflow-wan21-1.3b-lora",
  "lora_rank": 32,
  "lora_alpha": 32,
  "distillation_method": "anyflow"
}
```

O rank LoRA e os target modules devem corresponder ao adapter publicado. Um checkpoint transformer completo nao e um valor valido para `init_lora`.

## Sobre extrair um LoRA

Extrair um LoRA de um transformer AnyFlow completo e possivel em principio, mas isso e um projeto de conversao. SimpleTuner inclui scripts experimentais:

```bash
python scripts/extract_peft_lora.py \
  Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
  nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers \
  output/anyflow-wan21-1.3b-r32.safetensors \
  --rank 32
```

Para LyCORIS/LoCon, use `scripts/extract_lycoris_adapter.py` com os mesmos argumentos e `--algo locon`.

A conversao carrega o transformer Wan base e o transformer AnyFlow correspondentes, calcula deltas dos pesos lineares, fatora esses deltas em matrizes LoRA de baixo rank, salva um adapter compativel e valida o resultado.

Isso e aproximado e depende do rank. O target padrao corresponde aos defaults PEFT Wan do SimpleTuner (`to_q,to_k,to_v,to_out.0`). Use `--target-modules all-linear` apenas se a config downstream tambem mirar os mesmos modules.

## Limites atuais

- A licenca publica dos modelos NVIDIA AnyFlow e noncommercial; confira a model card upstream antes de publicar adapters derivados.
- A validacao AnyFlow esta conectada pelo hook de scheduler do distiller para pipelines FlowMap-capable registradas. Caminhos custom ou external de validacao ainda precisam passar `r_timestep` ou `timestep_r` ao componente do modelo.
- A etapa on-policy atualmente requer LoRA PEFT padrão para que seu discriminador possa compartilhar o transformer base congelado.

## AnyFlow 2 · Destilação de trajetórias

Parta de uma configuração de imagem, vídeo ou áudio que funcione com seu modelo e variante. Selecione `distillation_method=anyflow2` e remova as opções `stage` e `deltatime_type` da v1. Mantenha o carregador de dados nativo com as imagens de referência, máscaras de edição, quadros-chave e condições de fala ou música. Omita `data_free_latent_shape` nesses modelos.

```json
{
  "distillation_method": "anyflow2",
  "validation_guidance": 1.0,
  "validation_num_inference_steps": 4,
  "distillation_config": {
    "anyflow2": {"rollout_step_choices": [4], "guidance_scale": 1.0}
  }
}
```

A validação do SimpleTuner ativa automaticamente a cabeça de intervalo. Ao chamar diretamente um pipeline nativo com a cabeça treinada e o agendador instalados, execute a chamada dentro de `with pipe.scheduler.prediction_context():`.

### Wan T2V / Anima

A receita Wan usa lote global de 16, orientação do professor 5 e quatro passos de inferência com orientação 1. Converta o checkpoint EMA publicado e use o arquivo como `init_lora` com a base 14B original. O exemplo Anima começa com os pesos nativos.

```bash
python scripts/convert_anyflow2_wan.py AnyFlow2-Wan2.1-T2V-14B-4step.pt wan-anyflow2.safetensors
```

Use o exemplo da família de modelos. Os adaptadores exportados armazenam o número de bases, o deslocamento e a escala do último passo.

- `wan/t2v-480p-14b-2.1/default/anyflow2.peft-lora`
- `anima/base-v1.0/default/anyflow2.peft-lora`

Aponte `data_backend_config` para o `dataloader.json` copiado e defina `instance_data_dir` como o diretório das legendas. Os quatro prompts em JSONL servem para testar a configuração. O exemplo de Wan usa uma amostra por função e por processo. Para o lote global de referência de 16, use 16 processos de paralelismo de dados ou ajuste o lote local e a acumulação. Cada otimizador consome seu próprio lote.
