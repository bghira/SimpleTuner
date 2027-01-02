# Guia rápido do Solstice

[Solstice 62M](https://huggingface.co/ThalisAI/solstice-62m-pixel-art) é um transformer de fluxo com 62M de parâmetros que desenha sprites de pixel art de 32x32 com transparência. Ele trabalha diretamente com pixels RGBA, sem VAE, e lê os prompts com um codificador de texto T5Gemma 2B. O SimpleTuner treina LoRAs padrão para ele.

## Requisitos

- Acesso ao repositório restrito [`google/t5gemma-2b-2b-ul2`](https://huggingface.co/google/t5gemma-2b-2b-ul2). Aceite os termos e execute `hf auth login`.
- Cerca de 5 GB de VRAM para o codificador de texto enquanto as legendas são armazenadas em cache. Ele é descarregado antes do treinamento.

## Iniciar o treinamento

O exemplo treina um estilo dourado com um conjunto público de sprites:

```bash
simpletuner train example=solstice/62m/default/peft-lora
```

## Seu próprio conjunto de dados

Use imagens de 32x32. Mantenha o fundo transparente: pixels com mais da metade de alfa contam como opacos. Imagens maiores são redimensionadas, o que borra o pixel art, então reduza-as antes com um método feito para sprites. Para usar uma palavra de ativação, comece cada legenda com ela.

```json
[
  {
    "id": "my-sprites",
    "type": "local",
    "instance_data_dir": "/datasets/my-sprites",
    "caption_strategy": "textfile",
    "crop": false,
    "resolution": 32,
    "resolution_type": "pixel",
    "minimum_image_size": 32
  },
  {
    "id": "text-embeds",
    "type": "local",
    "dataset_type": "text_embeds",
    "default": true,
    "cache_dir": "cache/text/solstice"
  }
]
```

As legendas e os prompts de validação recebem automaticamente o prefixo `pixel art, 32px, `, porque o modelo foi treinado com ele. Não o adicione. O texto é cortado em 64 tokens.

## Comportamento

- A LoRA cobre todas as camadas de atenção e feed-forward dos blocos do transformer. Defina `peft_lora_target_modules` para treinar menos.
- Metade de cada lote usa autocondicionamento, e a perda dá mais peso ao contorno do sprite do que ao fundo transparente, como no treinamento do modelo base.
- O gradient checkpointing fica desativado, porque o modelo é pequeno demais para precisar dele.
- A validação usa o método de Heun. 30 passos com orientação 4 equivalem às configurações de referência do modelo base. Defina `disable_benchmark` como `true`: os rótulos da comparação com o modelo base cobrem imagens tão pequenas.
- O treinamento usa apenas o codificador de texto T5Gemma. LoRAs de personagens com nome e de alguns estilos podem ficar fracas, ou não ter efeito, com os codificadores de texto [Solstice Prism](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b), que são menores. O treinador do repositório do Solstice mistura os codificadores para evitar isso.

## Saída

`pytorch_lora_weights.safetensors` usa o formato LoRA próprio do Solstice: tensores `<module>.A` e `<module>.B`, com rank e alpha nos metadados. Funciona com os scripts do repositório do Solstice e com `init_lora`.
