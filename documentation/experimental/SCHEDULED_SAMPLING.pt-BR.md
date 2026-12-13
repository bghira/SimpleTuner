# Scheduled Sampling (Rollout)

## Contexto

O treinamento padrao de difusao depende de "Teacher Forcing". Pegamos uma imagem limpa, adicionamos uma quantidade precisa de ruido e pedimos ao modelo para predizer esse ruido (ou a velocidade/imagem original). A entrada para o modelo e sempre "perfeitamente" ruidosa - ela fica exatamente no schedule teorico de ruido.

No entanto, durante a inferencia (geracao), o modelo se alimenta das suas proprias saidas. Se ele comete um pequeno erro no step $t$, esse erro alimenta o step $t-1$. Esses erros se acumulam, fazendo a geracao sair da manifold de imagens validas. Essa discrepancia entre treinamento (entradas perfeitas) e inferencia (entradas imperfeitas) se chama **Exposure Bias**.

**Scheduled Sampling** (frequentemente chamado de "Rollout" neste contexto) resolve isso treinando o modelo com suas proprias saidas geradas.

## Como funciona

Em vez de simplesmente adicionar ruido a uma imagem limpa, o loop de treino ocasionalmente faz uma mini-sessao de inferencia:

1.  Escolha um **timestep alvo** $t$ (o step que queremos treinar).
2.  Escolha um **timestep de origem** $t+k$ (um step mais ruidoso mais atras no schedule).
3.  Use os pesos *atuais* do modelo para realmente gerar (denoise) de $t+k$ ate $t$.
4.  Use esse latente auto-gerado e levemente imperfeito no step $t$ como entrada para o passe de treino.

Ao fazer isso, o modelo ve entradas que contem exatamente o tipo de artefatos e erros que ele produz atualmente. Ele aprende a dizer: "Ah, eu cometi este erro, aqui esta como corrijo", efetivamente puxando a geracao de volta para o caminho valido.

## Configuracao

Este recurso e experimental e adiciona overhead computacional, mas pode melhorar bastante a aderencia ao prompt e a estabilidade estrutural, especialmente em datasets pequenos (Dreambooth).

Para habilitar, voce deve configurar um `max_step_offset` nao-zero.

### Configuracao basica

Adicione o seguinte ao seu `config.json`:

```json
{
  "scheduled_sampling_max_step_offset": 10,
  "scheduled_sampling_probability": 1.0,
  "scheduled_sampling_sampler": "unipc"
}
```

### Referencia de opcoes

#### `scheduled_sampling_max_step_offset` (Integer)
**Padrao:** `0` (Desativado)
Cada exemplo selecionado recebe de 1 a `scheduled_sampling_max_step_offset` passos de rollout. O limite de ruído pode encurtar o percurso.

#### `scheduled_sampling_step_stride`

Inteiro positivo, padrão `1`. Define os intervalos de treino por passo de rollout independentemente da validação. Com 1000 intervalos de fluxo, um salto de 32 e um máximo de 1 passo, uma única passagem leva a fração de ruído de 0,512 a 0,480. A difusão discreta usa índices do agendador. Se a origem ultrapassar o limite de ruído, o primeiro passo fica mais curto.

#### `scheduled_sampling_probability` (Float)
**Padrao:** `0.0`
A chance (0.0 a 1.0) de qualquer item do batch passar por rollout.
*   `1.0`: Toda amostra passa por rollout (compute mais pesado).
*   `0.5`: 50% das amostras sao treino padrao, 50% sao rollout.

#### `scheduled_sampling_ramp_steps` (Integer)
**Padrao:** `0`
Se definido, a probabilidade sobe linearmente de `scheduled_sampling_prob_start` (padrao 0.0) para `scheduled_sampling_prob_end` (padrao 0.5) ao longo desse numero de steps globais.
> **Dica:** Isso funciona como um "warmup". Permite que o modelo aprenda o denoising basico antes de introduzir a tarefa mais dificil de corrigir seus proprios erros.

#### `scheduled_sampling_sampler` (String)
**Padrao:** `unipc`
DDPM usa o método selecionado. Fluxo e EDM usam Euler na fração de ruído.
*   **Opcoes:** `unipc` (recomendado, rapido e preciso), `euler`, `dpm`.

### ReflexFlow

ReflexFlow só se aplica aos exemplos com rollout. É ativado por padrão para fluxo. Para predição de epsilon, v ou amostra limpa, use `scheduled_sampling_reflexflow=true`.

*   `scheduled_sampling_reflexflow_alpha`: Escala o peso da loss baseada em exposure bias (compensacao de frequencia).
*   `scheduled_sampling_reflexflow_beta1`: Escala o regularizador direcional anti-drift (padrao 10.0 para espelhar o paper).
*   `scheduled_sampling_reflexflow_beta2`: Escala a loss compensada por frequencia (padrao 1.0).

O SimpleTuner converte previsões em velocidades em direção ao ruído para alinhar as direções. O peso da perda nativa no estado gerado é o quadrado de 1 mais alfa vezes a diferença absoluta normalizada entre velocidades. A referência não recebe gradientes. Essa adaptação do [ReflexFlow](https://arxiv.org/abs/2512.04904) usa uma única passagem com gradientes.

### Impacto de desempenho

Cada passo processa o lote inteiro, inclusive linhas concluídas. A maior profundidade entre os processos determina o custo. A compensação de frequência adiciona uma passagem de referência se alfa for diferente de zero. Sem linhas ativas em nenhum processo, não há passagens extras.

O HDiT+ permite combinar amostragem programada com candidatos de ruído XM. Os candidatos de uma imagem compartilham a profundidade. A saída final seleciona o ruído vencedor após a ponderação do ReflexFlow. As saídas anteriores usam esse ruído com a perda nativa. Dois candidatos dobram o tamanho do lote de rollout.
