# Início rápido do Kandinsky 6 Video

Use `kandinsky6_video` para o Kandinsky 6 Pro. Ele é de uma família de modelos diferente do Kandinsky 5 Video. O exemplo abaixo usa o checkpoint [Kandinsky 6.0 Pro Distill 5s INT8 ConvRot](https://huggingface.co/kandinskylab/Kandinsky-6.0-Pro-distill-5s-INT8-ConvRot) do Kandinsky Lab para treinar um adaptador PEFT LoRA.

Use a variante `pro-distill-5s-int8-convrot` com `model_type: lora`, `lora_type: standard`, `mixed_precision: bf16` e `base_model_precision: no_change`. O SDNQ é instalado como dependência do SimpleTuner. O carregador lê os tensores INT8 e as escalas por linha diretamente, sem baixar o transformer BF16 nem requantizar os pesos. Só o transformer INT8 ocupa cerca de 35 GB em disco, sem contar os encoders de texto, o VAE e a memória de treinamento.

[A configuração de exemplo](https://github.com/bghira/SimpleTuner/tree/main/simpletuner/examples/kandinsky6_video/pro-distill-5s-int8-convrot/default/peft-lora) usa lote de tamanho 1, checkpointing de gradiente e um conjunto de vídeos com legendas. Adapte a fonte de dados aos seus clipes. Use dimensões divisíveis por 16, contagem de quadros `4n+1` e caches novos para latentes e texto. Comece com clipes curtos para avaliar o consumo de memória e a qualidade da validação.

A função de perda supervisiona a velocidade no início de cada segmento PiFlow. A validação integra toda a grade da política com o scheduler PiFlow do checkpoint e orientação `1.0`. Comece com 10 passos e compare com amostras do modelo base antes de um treinamento longo. Trata-se de ajuste supervisionado com LoRA, não de uma repetição da destilação original.

## Escolha uma variante

| Variante | Treinamento | Validação |
| --- | --- | --- |
| `pro-distill-5s-int8-convrot` (padrão) | PEFT LoRA padrão | PiFlow, orientação 1.0 |
| `pro-distill-5s` | PEFT LoRA padrão ou ajuste fino completo | PiFlow, orientação 1.0 |
| `pro-5s-int8-convrot` | PEFT LoRA padrão | Flow matching com orientação sem classificador |
| `pro-5s` | PEFT LoRA padrão ou ajuste fino completo | Flow matching com orientação sem classificador |

As variantes Pro sem destilação executam etapas separadas para os prompts positivo e negativo quando a orientação de validação é maior que 1. Elas também aceitam AnyFlow e TwinFlow para treinar vídeos, separadamente da receita original de PiFlow. Use o amostrador correspondente na validação de uma destilação.

## Condicionamento e opções de treinamento

- **Imagem para vídeo.** Defina `video.is_i2v: true` no conjunto de vídeos para extrair o primeiro quadro automaticamente. Para condicionar pelo primeiro e último quadros, vincule dois conjuntos `reference_strict` nessa ordem, com o nome-base dos arquivos igual ao dos vídeos. A validação por conjunto de dados usa as referências correspondentes. Sem referência, o modelo gera a partir de texto.
- **Áudio e vídeo.** Defina `audio.auto_split: true` no conjunto de vídeos para treinar também com sua trilha sonora. O Kandinsky 6 usa áudio mono a 44,1 kHz. A validação gera e incorpora o áudio ao vídeo. Sem áudio pareado, a receita de vídeo não muda e a validação é silenciosa. Isso é geração conjunta, não condicionamento de vídeo com áudio. Corte os vídeos de origem com suas trilhas para a duração dos clipes de treinamento e use a taxa de quadros configurada.
- **Regularização e memória.** Há suporte a TREAD, LayerSync, CREPA, à seleção de candidatos de ruído do XM, a DiffusionBlocks, aos controles de gradient checkpointing e à troca de blocos Musubi. Use `assistant_lora_path` para adicionar um PEFT LoRA compatível e congelado durante o treinamento. Nenhum LoRA auxiliar é incluído.
- **Offload de ativações.** Defina `gradient_checkpointing_offload_attention: true` para transferir da CUDA para a CPU os tensores de atenção salvos. Com `gradient_checkpointing: true`, use `torch-ffn` para recalcular apenas as camadas feed-forward ou `unsloth-ffn` para também transferir as entradas de seus checkpoints. `unsloth` aplica checkpointing a blocos inteiros e transfere suas entradas. Ambos os backends Unsloth exigem CUDA.
- **Self-Flow.** Ative CREPA com `crepa_feature_source: self_flow`, `use_ema: true` e `crepa_teacher_block_index`. O vídeo usa tempos de ruído por patch, enquanto o áudio pareado mantém um passo temporal por clipe.
- **Orientação interna e sliders.** Ative `internal_guidance_enabled` e use `validation_internal_guidance_scale` para orientar o vídeo na validação. Para LoRAs slider, configure `slider_lora_target: true` e valores positivos ou negativos de `slider_strength` nos conjuntos de dados. O slider não altera a intensidade do adaptador auxiliar congelado.
- **MixFlow e amostragem programada.** Ative `mixflow_enabled` para compartilhar a interpolação de ruído entre áudio e vídeo ou defina `scheduled_sampling_max_step_offset` para treinar com trajetórias curtas do estudante. No Pro Distill, o rollout usa a velocidade inicial, e a validação ainda usa a grade PiFlow.
- **Combinações.** MixFlow e amostragem programada não podem ser combinados entre si nem com CREPA Self-Flow. AnyFlow e TwinFlow não podem ser combinados com TREAD nem com áudio pareado. INT8 ConvRot é exclusivo para LoRA. LyCORIS e ajuste fino dos codificadores de texto não são compatíveis.
