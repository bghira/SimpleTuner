# Configuración

## Instalación

### Imagen de Docker

En un equipo Linux x86-64 con Docker configurado para usar una GPU NVIDIA y un controlador compatible con CUDA 13.2, descarga la [imagen precompilada de SimpleTuner](https://ghcr.io/bghira/simpletuner).

```bash
docker pull ghcr.io/bghira/simpletuner:5.2.0-cu132-vast.1
```

Consulta la [guía de Docker](DOCKER.es.md) para iniciar la interfaz web. En Windows, usa Docker con WSL2.

### Método de instalación con pip

Puedes instalar SimpleTuner con pip, recomendado para la mayoría de usuarios:

```bash
# para CUDA
pip install 'simpletuner[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
# para CUDA 13.2 / Blackwell (GPUs NVIDIA serie B)
pip install 'simpletuner[cuda13]' --extra-index-url https://download.pytorch.org/whl/cu132
# para ROCm
pip install 'simpletuner[rocm]' --extra-index-url https://download.pytorch.org/whl/rocm10.0 --extra-index-url https://download.pytorch.org/whl/cpu
# para Apple Silicon
pip install 'simpletuner[apple]'
# solo CPU (no recomendado)
pip install 'simpletuner[cpu]'
# soporte para JPEG XL (opcional)
pip install 'simpletuner[jxl]'

# requisitos de desarrollo (opcional, solo para enviar PRs o ejecutar tests)
pip install 'simpletuner[dev]'
```

Tanto `cuda` como `cuda13` seleccionan PyTorch 2.15 con CUDA 13.2. Estos extras ya no admiten CUDA 12. Usa un controlador compatible con CUDA 13.2. Las instalaciones de Apple Silicon y CPU también requieren PyTorch 2.15; TorchAO se actualiza a 0.18. Los alias nightly usan CUDA 13.2 y comparten los ajustes `SIMPLETUNER_CUDA_NIGHTLY_*`.

El extra ROCm selecciona PyTorch 2.15.0 para ROCm 10.0 y el wheel de TorchAO 0.17.0 que solo contiene Python (`+cpu`). Las operaciones PyTorch/Triton de TorchAO siguen ejecutándose en las GPU AMD. PyTorch instala el paquete `triton-rocm` correspondiente; no instales el paquete genérico `triton` junto a él.

Los extras `cuda` y `cuda13` incluyen CUTLASS DSL, TVM FFI y Ninja para KohakuFA-CuTe. Necesitas un compilador C++20; la extensión se compila durante el primer uso.

#### Extensiones CUDA {#cuda-extensions}

Si necesitas compilar una extensión CUDA, usa una imagen de desarrollo CUDA o instala el toolkit correspondiente a `torch.version.cuda`. Los extras `cuda` y `cuda13` de SimpleTuner 5.2.0 instalan wheels para CUDA 13.2, así que usa el toolkit CUDA 13.2. Añade `nvcc` al `PATH` y define `CUDA_HOME` si la compilación necesita la ruta del toolkit.

#### Transformer Engine FP8

Transformer Engine se compila contra el PyTorch instalado. Primero instala el extra `cuda` indicado arriba y el kit de desarrollo CUDA 13.2; después ejecuta estos comandos en el entorno virtual activo. Ajusta `CUDA_HOME` si el kit está instalado en otra ubicación.

```bash
pip install setuptools wheel pybind11 cmake ninja
export CUDA_HOME=/usr/local/cuda-13.2
export CUDNN_PATH="$(python -c 'import nvidia.cudnn; print(next(iter(nvidia.cudnn.__path__)))')"
export CPLUS_INCLUDE_PATH="$(python -c 'import nvidia.nccl; print(next(iter(nvidia.nccl.__path__)))')/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
pip install --no-build-isolation 'simpletuner[cuda13-transformerengine]' --extra-index-url https://download.pytorch.org/whl/cu132
```

### Método del repositorio Git

Para desarrollo local o pruebas, puedes clonar el repositorio de SimpleTuner y configurar el venv de Python:

```bash
git clone --branch=release https://github.com/bghira/SimpleTuner.git

cd SimpleTuner

python3.13 -m venv .venv

source .venv/bin/activate
```

> ℹ️ Puedes usar tu propia ruta de venv configurando `export VENV_PATH=/path/to/.venv` en tu archivo `config/config.env`.

**Nota:** Actualmente instalamos la rama `release`; la rama `main` puede contener funciones experimentales que podrían dar mejores resultados o usar menos memoria.

Instala SimpleTuner con detección automática de plataforma:

```bash
# Instalación básica (auto-detecta CUDA/ROCm/Apple)
pip install -e .

# Con soporte JPEG XL
pip install -e .[jxl]
```

**Nota:** El setup.py detecta automáticamente tu plataforma (CUDA/ROCm/Apple) e instala las dependencias adecuadas.

#### Pasos posteriores para NVIDIA Hopper / Blackwell

Opcionalmente, hardware Hopper (o más nuevo) puede usar FlashAttention3 para mejorar el rendimiento de inferencia y entrenamiento al usar `torch.compile`.

Necesitarás ejecutar la siguiente secuencia de comandos desde tu directorio de SimpleTuner, con tu venv activo:

```bash
git clone https://github.com/Dao-AILab/flash-attention
pushd flash-attention
  pushd hopper
    python setup.py install
  popd
popd
```

> ⚠️ La gestión del build de flash_attn tiene poco soporte en SimpleTuner por ahora. Esto puede romperse con actualizaciones, requiriendo que vuelvas a ejecutar este procedimiento de build manualmente de vez en cuando.

#### Pasos posteriores para AMD ROCm

Lo siguiente debe ejecutarse para que un AMD MI300X sea utilizable:

```bash
apt install amd-smi-lib
pushd /opt/rocm/share/amd_smi
  python3 -m pip install --upgrade pip
  python3 -m pip install .
popd
```

> ℹ️ **Defaults de aceleración ROCm**: Cuando SimpleTuner detecta un build PyTorch con HIP habilitado exporta automáticamente `PYTORCH_TUNABLEOP_ENABLED=1` (a menos que ya lo hayas configurado) para que los kernels TunableOp estén disponibles. En dispositivos MI300/gfx94x también configuramos `HIPBLASLT_ALLOW_TF32=1` por defecto, habilitando rutas TF32 de hipBLASLt sin ajustes manuales de entorno.

### Todas las plataformas

- 2a. **Opción Uno (Recomendada)**: Ejecuta `simpletuner configure`
- 2b. **Opción Dos**: Copia `config/config.json.example` a `config/config.json` y luego completa los detalles.

> ⚠️ Para usuarios ubicados en países donde Hugging Face Hub no es fácilmente accesible, agrega `HF_ENDPOINT=https://hf-mirror.com` a tu `~/.bashrc` o `~/.zshrc` dependiendo de qué `$SHELL` usa tu sistema.

#### Entrenamiento con múltiples GPUs {#multiple-gpu-training}

Al abrir la WebUI por primera vez, **GPU Configuration** muestra los dispositivos detectados. En **GPU Launch Strategy**, elige un modo para el entrenamiento local.

- **Single GPU only**. Inicia un proceso de entrenamiento.
- **Auto-detect available GPUs**. Usa las GPU detectadas.
- **Choose GPUs manually**. Selecciona los IDs de GPU o establece el número de procesos si no se detecta ningún dispositivo.
- **Use the GPU count specified in each environment**. Usa el número de GPU guardado en el entorno de entrenamiento.

Puedes cambiar el valor predeterminado en **Settings → GPU Workers → Local GPU defaults**. En la pestaña **Hardware** del entorno, deja marcada la opción **Use global defaults** para heredar esa configuración. Desmárcala para elegir el número de GPU o sus IDs para ese entorno. En Settings, el modo por entorno se llama **Use the GPU count from each environment**.

##### Configuración manual

Si no usas el WebUI, puedes controlar la visibilidad de GPUs directamente en tu `config.json`:

```json
{
  "accelerate_visible_devices": [0, 1, 2],
  "num_processes": 3
}
```

Esto restringirá el entrenamiento a las GPUs 0, 1 y 2, lanzando 3 procesos.

3. El seguimiento externo usa `report_to: "none"` de forma predeterminada. Para usar Weights & Biases, configura `"report_to": "wandb"` en `config.json` o pasa `--report_to=wandb`; después, inicia sesión:

```bash
wandb login
```

Sigue las instrucciones que se imprimen para localizar tu API key y configurarla.

Una vez hecho esto, tus sesiones de entrenamiento y datos de validación estarán disponibles en Weights & Biases.

> ℹ️ Si deseas deshabilitar por completo el reporte a Weights & Biases o Tensorboard, usa `--report_to=none`


4. Lanza el entrenamiento con simpletuner; los logs se escribirán en `debug.log`

```bash
simpletuner train
```

> ⚠️ En este punto, si usaste `simpletuner configure`, ¡ya terminaste! Si no, estos comandos funcionarán, pero se requiere configuración adicional. Consulta [el tutorial](TUTORIAL.md) para más información.

### Ejecutar pruebas unitarias

Para ejecutar pruebas unitarias y asegurar que la instalación terminó correctamente:

```bash
python -m unittest discover tests/
```

## Avanzado: Múltiples entornos de configuración

Para usuarios que entrenan múltiples modelos o necesitan cambiar rápidamente entre distintos datasets o ajustes, se inspeccionan dos variables de entorno al inicio.

Para usarlas:

```bash
simpletuner train env=default config_backend=env
```

- `env` será `default` por defecto, que apunta al directorio típico `SimpleTuner/config/` que esta guía te ayudó a configurar
  - Usar `simpletuner train env=pixart` usaría el directorio `SimpleTuner/config/pixart` para encontrar `config.env`
- `config_backend` será `env` por defecto, que usa el archivo típico `config.env` que esta guía te ayudó a configurar
  - Opciones soportadas: `env`, `json`, `toml`, o `cmd` si dependes de ejecutar `train.py` manualmente
  - Usar `simpletuner train config_backend=json` buscaría `SimpleTuner/config/config.json` en lugar de `config.env`
  - De forma similar, `config_backend=toml` usará `config.env`

Puedes crear `config/config.env` que contenga uno o ambos valores:

```bash
ENV=default
CONFIG_BACKEND=json
```

Se recordarán en ejecuciones posteriores. Ten en cuenta que se pueden añadir además de las opciones multiGPU descritas [arriba](#multiple-gpu-training).

## Datos de entrenamiento

Hay un dataset público disponible [en Hugging Face Hub](https://huggingface.co/datasets/bghira/pseudo-camera-10k) con aproximadamente 10k imágenes con captions como nombres de archivo, listo para usar con SimpleTuner.

Puedes organizar las imágenes en una sola carpeta o en subdirectorios.

### Guías de selección de imágenes

**Requisitos de calidad:**
- Sin artefactos JPEG ni imágenes borrosas: los modelos modernos los detectarán
- Evita ruido CMOS granulado (aparecerá en todas las imágenes generadas)
- Sin marcas de agua, badges o firmas (se aprenderán)
- Los frames de película generalmente no funcionan por compresión (usa stills de producción)

**Especificaciones técnicas:**
- Imágenes óptimamente divisibles por 64 (permite reutilizar sin redimensionar)
- Mezcla imágenes cuadradas y no cuadradas para capacidades equilibradas
- Usa datasets variados y de alta calidad para mejores resultados

### Captioning

Genera subtítulos con [CaptionFlow](CAPTIONFLOW.es.md). El entrenador admite estas fuentes de subtítulos.

- Nombre de archivo como caption (default)
- Archivos de texto con `--caption_strategy=textfile`
- JSONL, CSV o archivos avanzados de metadatos

**Herramientas de captioning recomendadas:**
- **InternVL2**: Mejor calidad pero lento (datasets pequeños)
- **BLIP3**: Mejor opción liviana con buen seguimiento de instrucciones
- **Florence2**: La más rápida pero con salidas que a algunos no les gustan

### Tamaño de batch de entrenamiento

Tu tamaño máximo de batch depende de VRAM y resolución:
```
uso_vram = batch size * resolución + requisitos_base
```

**Principios clave:**
- Usa el batch size más alto posible sin problemas de VRAM
- Mayor resolución = más VRAM = batch size más bajo
- Si batch size 1 a 128x128 no funciona, el hardware es insuficiente

#### Requisitos de dataset multi-GPU

Cuando entrenas con múltiples GPUs, tu dataset debe ser lo suficientemente grande para el **tamaño efectivo de batch**:
```
effective_batch_size = train_batch_size × num_gpus × gradient_accumulation_steps
```

**Ejemplo:** Con 4 GPUs y `train_batch_size=4`, necesitas al menos 16 muestras por bucket de aspecto.

**Soluciones para datasets pequeños:**
- Usa `--allow_dataset_oversubscription` para ajustar repeats automáticamente
- Configura `repeats` manualmente en tu dataloader config
- Reduce batch size o número de GPUs

Consulta [DATALOADER.md](DATALOADER.md#multi-gpu-training-and-dataset-sizing) para detalles completos.

## Publicar en Hugging Face Hub

Para hacer push automático de modelos al Hub al finalizar, añade a `config/config.json`:

```json
{
  "push_to_hub": true,
  "hub_model_name": "your-model-name"
}
```

Inicia sesión antes de entrenar:
```bash
huggingface-cli login
```

## Debugging

Habilita logging detallado añadiendo a `config/config.env`:

```bash
export SIMPLETUNER_LOG_LEVEL=DEBUG
export SIMPLETUNER_TRAINING_LOOP_LOG_LEVEL=DEBUG
```

Se creará un archivo `debug.log` en la raíz del proyecto con todas las entradas de log.
