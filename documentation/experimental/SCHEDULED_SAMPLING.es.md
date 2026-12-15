# Scheduled Sampling (Rollout)

## Antecedentes

El entrenamiento estándar de difusión se basa en "Teacher Forcing". Tomamos una imagen limpia, le añadimos una cantidad precisa de ruido y pedimos al modelo que prediga ese ruido (o la velocidad/imagen original). La entrada al modelo siempre está "perfectamente" ruidosa: se encuentra exactamente en el schedule teórico de ruido.

Sin embargo, durante la inferencia (generación), el modelo se alimenta de sus propias salidas. Si comete un pequeño error en el paso $t$, ese error alimenta el paso $t-1$. Estos errores se acumulan, causando que la generación se desvíe del manifold de imágenes válidas. Esta discrepancia entre entrenamiento (entradas perfectas) e inferencia (entradas imperfectas) se llama **sesgo de exposición**.

**Scheduled Sampling** (a menudo llamado "Rollout" en este contexto) aborda esto entrenando al modelo con sus propias salidas generadas.

## Cómo funciona

En lugar de simplemente añadir ruido a una imagen limpia, el bucle de entrenamiento realiza ocasionalmente una mini sesión de inferencia:

1.  Elegir un **timestep objetivo** $t$ (el paso en el que queremos entrenar).
2.  Elegir un **timestep fuente** $t+k$ (un paso más ruidoso más atrás en el schedule).
3.  Usar los pesos *actuales* del modelo para generar (denoise) de $t+k$ hasta $t$.
4.  Usar este latente autogenerado y ligeramente imperfecto en el paso $t$ como entrada para la pasada de entrenamiento.

Al hacer esto, el modelo ve entradas que contienen exactamente los artefactos y errores que produce en ese momento. Aprende a decir: "Ah, cometí este error, así lo corrijo", llevando efectivamente la generación de vuelta al camino válido.

## Configuración

Esta función es experimental y añade overhead computacional, pero puede mejorar significativamente la adherencia al prompt y la estabilidad estructural, especialmente en datasets pequeños (Dreambooth).

Para habilitarla, debes configurar un `max_step_offset` distinto de cero.

### Configuración básica

Agrega lo siguiente a tu `config.json`:

```json
{
  "scheduled_sampling_max_step_offset": 10,
  "scheduled_sampling_probability": 1.0,
  "scheduled_sampling_sampler": "unipc"
}
```

### Referencia de opciones

#### `scheduled_sampling_max_step_offset` (Integer)
**Default:** `0` (Desactivado)
Cada ejemplo seleccionado usa entre 1 y `scheduled_sampling_max_step_offset` pasos de rollout. El límite de ruido puede acortar el recorrido.

#### `scheduled_sampling_step_stride`

Entero positivo, valor predeterminado `1`. Define los intervalos de entrenamiento por paso de rollout independientemente de la validación. Con 1000 intervalos de flujo, un salto de 32 y un máximo de 1 paso, una sola pasada lleva la fracción de ruido de 0,512 a 0,480. La difusión discreta usa índices del planificador. Si el origen superaría el límite de ruido, se acorta el primer paso.

#### `scheduled_sampling_probability` (Float)
**Default:** `0.0`
La probabilidad (0.0 a 1.0) de que cualquier elemento del batch haga rollout.
*   `1.0`: Cada muestra hace rollout (más costoso).
*   `0.5`: 50% de muestras con entrenamiento estándar, 50% con rollout.

#### `scheduled_sampling_ramp_steps` (Integer)
**Default:** `0`
Si se configura, la probabilidad subirá linealmente desde `scheduled_sampling_prob_start` (por defecto 0.0) hasta `scheduled_sampling_prob_end` (por defecto 0.5) a lo largo de este número de pasos globales.
> 🟢 **Tip:** Esto actúa como un "warmup". Permite que el modelo aprenda a denoising básico antes de introducir la tarea más difícil de corregir sus propios errores.

#### `scheduled_sampling_sampler` (String)
**Default:** `unipc`
DDPM usa el método seleccionado. Flujo y EDM usan Euler en la fracción de ruido.
*   **Opciones:** `unipc` (recomendado, rápido y preciso), `euler`, `dpm`.

### ReflexFlow

ReflexFlow solo se aplica a ejemplos con rollout. Se activa por defecto para flujo. Para predecir epsilon, v o la muestra limpia, usa `scheduled_sampling_reflexflow=true`.

*   `scheduled_sampling_reflexflow_alpha`: Escala el peso de pérdida basado en sesgo de exposición (compensación de frecuencia).
*   `scheduled_sampling_reflexflow_beta1`: Escala el regularizador direccional anti-deriva (por defecto 10.0 para igualar el paper).
*   `scheduled_sampling_reflexflow_beta2`: Escala la pérdida compensada por frecuencia (por defecto 1.0).

SimpleTuner convierte las predicciones en velocidades hacia el ruido para alinear direcciones. Pondera la pérdida nativa del estado generado por el cuadrado de 1 más alfa por la diferencia absoluta normalizada entre velocidades. La referencia no recibe gradientes. Esta adaptación de [ReflexFlow](https://arxiv.org/abs/2512.04904) requiere una sola pasada con gradientes.

### Impacto en el rendimiento

Cada paso procesa el lote completo, incluidas las filas terminadas. La mayor profundidad entre procesos determina el coste. La compensación de frecuencia añade una pasada de referencia si alfa es distinto de cero. Sin filas activas en ningún proceso no hay pasadas adicionales.

HDiT+ permite combinar el muestreo programado con candidatos de ruido XM. Los candidatos de una imagen comparten la profundidad. La salida final selecciona el ruido ganador tras aplicar los pesos de ReflexFlow. Las salidas anteriores usan el mismo ruido y su pérdida nativa. Dos candidatos duplican el tamaño del lote de rollout.
