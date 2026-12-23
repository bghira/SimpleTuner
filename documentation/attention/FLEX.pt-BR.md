# Guia do FlexAttention

**FlexAttention requer dispositivos CUDA.**

FlexAttention e o kernel de atencao em nivel de bloco do PyTorch que chegou no PyTorch 2.5.0. Ele reescreve o calculo de SDPA como um loop programavel para que voce expresse estrategias de mascara sem escrever CUDA. O Diffusers expoe isso pelo novo dispatcher `attention_backend`, e o SimpleTuner conecta esse dispatcher a `--attention_mechanism=flex`.

> AVISO: O FlexAttention ainda esta rotulado como “prototype” upstream. Espere recompilar quando trocar drivers, versoes do CUDA ou builds do PyTorch.

## Pre-requisitos

1. **GPU Ampere+** - NVIDIA SM80 (A100), Ada (4090/L40S) ou Hopper (H100/H200) sao suportadas. Placas mais antigas falham na verificacao de capacidade durante o registro do kernel.
2. Consulte [extensões CUDA](../INSTALL.pt-BR.md#cuda-extensions) para os pré-requisitos de compilação. Use um toolkit que corresponda ao wheel do PyTorch.

## Compilando os kernels

O PyTorch compila o kernel ao executar a função de atenção compilada. Em uma máquina com CUDA, execute esta verificação no ambiente do SimpleTuner para detectar erros de compilação antes do treinamento.

```bash
python - <<'PYCODE'
import torch
from torch.nn.attention.flex_attention import flex_attention

run_attention = torch.compile(flex_attention)
sample = torch.randn(1, 1, 128, 64, device="cuda", dtype=torch.bfloat16)
output = run_attention(sample, sample, sample)
torch.cuda.synchronize()
print(output.shape)
PYCODE
```

## Habilitando FlexAttention no SimpleTuner

Selecione o backend no `config.json`.

```json
{
  "attention_mechanism": "flex"
}
```

O que esperar:

- Apenas blocos transformer com dispatch habilitado (Flux, Wan 2.2, LTXVideo, QwenImage, etc.) passam pelo `attention_backend` do Diffusers. UNets classicos de SD/SDXL continuam chamando o SDPA do PyTorch diretamente, entao o FlexAttention nao tem efeito ali.
- O FlexAttention atualmente suporta tensores BF16/FP16. Se voce usar pesos FP32 ou FP8, vera `ValueError: Query, key, and value must be either bfloat16 or float16`.
- O backend respeita apenas `is_causal=False`. Fornecer uma mascara a converte para a block mask que o kernel espera, mas mascaras irregulares arbitrarias ainda nao sao suportadas (espelha o comportamento upstream).

## Checklist de solucao de problemas

| Sintoma | Correcao |
| --- | --- |
| `RuntimeError: Flex Attention backend 'flex' is not usable because of missing package` | A build do PyTorch e < 2.5 ou nao inclui CUDA. Instale um wheel CUDA mais novo. |
| `Could not compile flex_attention kernels` | Consulte [extensões CUDA](../INSTALL.pt-BR.md#cuda-extensions) para os pré-requisitos de compilação. Use um toolkit que corresponda ao wheel do PyTorch. |
| `ValueError: Query, key, and value must be on a CUDA device` | FlexAttention e somente CUDA. Remova o backend em execucoes Apple/ROCm. |
| O treinamento nunca troca para o backend | Garanta que voce esta usando uma familia de modelo que ja usa o `dispatch_attention_fn` do Diffusers (Flux/Wan/LTXVideo). UNets SD padrao continuarao usando SDPA do PyTorch independentemente do backend selecionado. |

Consulte a documentacao upstream para mais detalhes de internals e flags de API: [PyTorch FlexAttention docs](https://docs.pytorch.org/docs/stable/nn.attention.flex_attention.html).
