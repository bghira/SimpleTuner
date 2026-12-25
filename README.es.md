# SimpleTuner 💹

> ℹ️ No se envían datos a terceros salvo a través de los flags opt-in `report_to`, `push_to_hub` o webhooks que deben configurarse manualmente.

Entrena grandes modelos de lenguaje (LLM) como [Qwen4](/documentation/quickstart/QWEN4.es.md) y modelos de imagen, vídeo y audio con **SimpleTuner**.

**SimpleTuner** está orientado a la simplicidad, con un enfoque en que el código sea fácil de entender. Esta base de código sirve como un ejercicio académico compartido y se agradecen las contribuciones.

Si quieres unirte a nuestra comunidad, nos puedes encontrar [en Discord](https://discord.gg/JGkSwEbjRb) a través de Terminus Research Group.
Si tienes alguna pregunta, no dudes en contactarnos allí.

<img width="1944" height="1657" alt="image" src="https://github.com/user-attachments/assets/af3a24ec-7347-4ddf-8edf-99818a246de1" />


## Tabla de contenidos

- [Filosofía de diseño](#filosofía-de-diseño)
- [Tutorial](#tutorial)
- [Características](#características)
  - [Características principales de entrenamiento](#características-principales-de-entrenamiento)
  - [Compatibilidad de arquitectura de modelos](#compatibilidad-de-arquitectura-de-modelos)
  - [Técnicas avanzadas de entrenamiento](#técnicas-avanzadas-de-entrenamiento)
  - [Características específicas del modelo](#características-específicas-del-modelo)
  - [Guías de inicio rápido](#guías-de-inicio-rápido)
- [Requisitos de hardware](#requisitos-de-hardware)
- [Kit de herramientas](#kit-de-herramientas)
- [Instalación](#instalación)
- [Solución de problemas](#solución-de-problemas)

## Filosofía de diseño

- **Simplicidad**: Apuntar a buenos valores predeterminados para la mayoría de los casos de uso, de modo que se requiera menos ajuste.
- **Versatilidad**: Diseñado para manejar un amplio rango de cantidades de imágenes, desde pequeños datasets hasta colecciones extensas.
- **Funciones de vanguardia**: Solo incorpora funciones con eficacia comprobada, evitando agregar opciones sin probar.

## Tutorial

Por favor, explora completamente este README antes de iniciar el [nuevo tutorial de Web UI](/documentation/webui/TUTORIAL.md) o el [tutorial clásico de línea de comandos](/documentation/TUTORIAL.md), ya que este documento contiene información vital que podrías necesitar primero.

Para un inicio rápido configurado manualmente sin leer toda la documentación ni usar interfaces web, puedes usar la guía de [Quick Start](/documentation/QUICKSTART.md).

Para sistemas con memoria limitada, consulta el [documento de DeepSpeed](/documentation/DEEPSPEED.md), que explica cómo usar 🤗Accelerate para configurar DeepSpeed de Microsoft para el offload del estado del optimizador. Para sharding basado en DTensor y paralelismo de contexto, lee la [guía de FSDP2](/documentation/FSDP2.md), que cubre el nuevo flujo FullyShardedDataParallel v2 dentro de SimpleTuner.

Para entrenamiento distribuido multi-nodo, [esta guía](/documentation/DISTRIBUTED.md) ayudará a ajustar las configuraciones de las guías INSTALL y Quickstart para que sean adecuadas para entrenamiento multi-nodo y optimizadas para datasets de imágenes con miles de millones de muestras.

---

## Características

SimpleTuner ofrece entrenamiento por difusión y autorregresivo desde la misma interfaz web, CLI y API.

### Características principales de entrenamiento

- **Web UI fácil de usar** - Gestiona todo el ciclo de vida de entrenamiento desde un panel moderno
- **Entrenamiento multimodal** - Pipeline unificado para modelos generativos de **Imagen, Video y Audio**
- **Entrenamiento de LLM** — Usa texto sin formato para continuar el preentrenamiento o ajusta Qwen4 con respuestas, conversaciones y llamadas a herramientas. Puedes incluir imágenes y vídeos en los mensajes.
- **Varias GPU y varios nodos** — SimpleTuner no cobra por el entrenamiento distribuido. Puedes usar tus propios equipos o pagar a tu proveedor de cómputo.
- **Caché avanzada** - Embeddings de imagen, video, audio y captions en caché en disco para entrenamientos más rápidos
- **Integración con CaptionFlow** - Genera captions de datasets con GPUs locales desde la cola de jobs de la Web UI usando [bghira/CaptionFlow](https://github.com/bghira/CaptionFlow); consulta la [guía de integración de CaptionFlow](/documentation/CAPTIONFLOW.es.md)
- **Aspect bucketing** - Soporte para tamaños y relaciones de aspecto variadas en imagen/video
- **Concept sliders** - Targeting compatible con sliders para LoRA/LyCORIS/full (vía LyCORIS `full`) con muestreo positivo/negativo/neutral y fuerza por prompt; ver la [guía de Slider LoRA](/documentation/SLIDER_LORA.md)
- **Optimización de memoria** - La mayoría de los modelos entrenables en GPU de 24G, muchos en 16G con optimizaciones
- **Integración con DeepSpeed y FSDP2** - Entrena modelos grandes en GPUs más pequeñas con sharding de optim/grad/param, atención paralela de contexto, gradient checkpointing y offload del estado del optimizador
- **Entrenamiento en S3** - Entrena directamente desde almacenamiento en la nube (Cloudflare R2, Wasabi S3)
- **Soporte EMA** - Pesos de media móvil exponencial para mayor estabilidad y calidad
- **Trackers de experimentos personalizados** - Coloca un `accelerate.GeneralTracker` en `simpletuner/custom-trackers` y usa `--report_to=custom-tracker --custom_tracker=<name>`

### Funciones multiusuario y empresariales

SimpleTuner incluye una plataforma completa de entrenamiento multiusuario con funciones de nivel empresarial - **gratuita y de código abierto, para siempre**.

- **Orquestación de workers** - Registra workers de GPU distribuidos que se conectan automáticamente a un panel central y reciben trabajos vía SSE; soporta workers efímeros (lanzados en la nube) y persistentes (siempre activos); ver la [Guía de orquestación de workers](/documentation/experimental/server/WORKERS.md)
- **Integración SSO** - Autenticación con LDAP/Active Directory u OIDC (Okta, Azure AD, Keycloak, Google); ver la [Guía de autenticación externa](/documentation/experimental/server/EXTERNAL_AUTH.md)
- **Control de acceso basado en roles** - Cuatro roles por defecto (Viewer, Researcher, Lead, Admin) con 17+ permisos granulares; define reglas de recursos con patrones glob para restringir configs, hardware o proveedores por equipo
- **Organizaciones y equipos** - Estructura multi-tenant jerárquica con cuotas basadas en topes; los límites de org definen máximos absolutos, los de equipo operan dentro de los límites de la org
- **Cuotas y límites de gasto** - Aplica topes de costo (diario/mensual), límites de concurrencia de trabajos y límites de tasa de envío a nivel de org, equipo o usuario; acciones: bloquear, advertir o requerir aprobación
- **Cola de trabajos con prioridades** - Cinco niveles de prioridad (Low → Critical) con planificación de fair-share entre equipos, prevención de starvation para trabajos con esperas largas y overrides de prioridad de admin
- **Flujos de aprobación** - Reglas configurables disparan aprobaciones para trabajos que exceden umbrales de costo, usuarios nuevos o solicitudes de hardware específicas; aprueba vía UI, API o respuesta por email
- **Notificaciones por email** - Integración SMTP/IMAP para estado de trabajos, solicitudes de aprobación, alertas de cuota y notificaciones de finalización
- **API keys y permisos con alcance** - Genera API keys con expiración y alcance limitado para pipelines CI/CD
- **Audit logging** - Registra todas las acciones de usuarios con verificación de cadena para cumplimiento; ver la [Guía de auditoría](/documentation/experimental/server/AUDIT.md)

Para detalles de despliegue, consulta la [Guía Enterprise](/documentation/experimental/server/ENTERPRISE.md).

### Compatibilidad de arquitectura de modelos

SimpleTuner es compatible con las siguientes familias de modelos. El soporte detallado de funciones de entrenamiento está en la [Guía Quickstart](/documentation/QUICKSTART.es.md).

| Modelo | Parámetros | Licencia | Uso comercial |
| --- | --- | --- | --- |
| **ACE-Step** | 3.5B | Apache-2.0 | Sí |
| **Anima** | No especificado | CircleStone Labs Non-Commercial License v1.2 | No (modelo); salidas permitidas |
| **Auraflow** | 6B | Apache-2.0 | Sí |
| **Boogu-Image** | No especificado | Apache-2.0 | Sí |
| **Chroma 1** | 8.9B | Apache-2.0 | Sí |
| **[Clef-2](/documentation/quickstart/CLEF2.es.md)** | 35B + 20.5B PLE + 109M | Apache-2.0 | Sí |
| **Cosmos2** | 2B-14B | NVIDIA Open Model License | Sí |
| **Cosmos3** | 16B-65B | OpenMDW-1.1 | Sí |
| **DeepFloyd IF** | 0.4B-4.3B stages | DeepFloyd IF License | Abandonware |
| **ERNIE-Image** | No especificado | Apache-2.0 | Sí |
| **Flux.1** | 8B-12B | Apache-2.0 (schnell); FLUX.1 [dev] Non-Commercial License (dev/Kontext) | Mixto por checkpoint |
| **Flux.2** | 4B-32B | Apache-2.0 (klein 4B); FLUX Non-Commercial License (dev/klein 9B) | Mixto por checkpoint |
| **HDiT+** | 141M (`256px`) | Consulta Hugging Face | Consulta la ficha |
| **HeartMuLa** | 3B | No especificada en SimpleTuner | Ver términos upstream |
| **HiDream** | 17B (8.5B MoE) | MIT | Sí |
| **Hunyuan Video** | 8.3B | AGPL-3.0 | Sí (copyleft) |
| **Ideogram 4** | 9B | Ideogram 4 Non-Commercial | No |
| **Kandinsky 5.0 Image** | 6B (lite) | MIT | Sí |
| **Kandinsky 5.0 Video** | 2B lite, 19B pro | MIT | Sí |
| **Kwai Kolors** | 2.7B | Apache-2.0 | Abandonware |
| **Krea2** | No especificado | Krea 2 Community License | Sí (menos de $1M en ingresos; salvaguardas requeridas) |
| **LongCat Image** | 6B | Apache-2.0 | Sí |
| **LongCat Video** | 13.6B | MIT | Sí |
| **LTX Video** | ~2.5B | Apache-2.0 | Sí |
| **LTX Video 2** | 19B | Apache-2.0 | Sí |
| **Lumina2** | 2B | Apache-2.0 | Sí |
| **Mage-Flow** | 4B | MIT | Sí |
| **MiniMax H3** | 33B | MiniMax H3 Community License | Aplican condiciones (exclusiones territoriales; autorización requerida en EE. UU./UE/Reino Unido/Corea del Sur) |
| **OmniGen** | 3.8B | MIT | Sí |
| **PixArt Sigma** | 0.6B-0.9B | OpenRAIL++ | Sí (restringido) |
| **[Qwen4-35B-A3B](/documentation/quickstart/QWEN4.es.md)** | 35B + 20.5B PLE | Apache-2.0 | Sí |
| **Qwen Image** | 20B | Apache-2.0 | Sí |
| **Sana** | 0.6B-4.8B | Apache-2.0 | Sí |
| **Sana Video** | 2B | Apache-2.0 | Sí |
| **SD 1.x/2.x (Legacy)** | 0.9B | OpenRAIL++ | Sí (restringido) |
| **Stable Diffusion 3** | 2B-8B | Stability AI Community License | Sí (menos de $1M en ingresos) |
| **Stable Diffusion XL** | 3.5B | CreativeML OpenRAIL-M | Sí (restringido) |
| **Stable Cascade (Stage C)** | 1B, 3.6B prior | No especificada en SimpleTuner | Abandonware |
| **Wan Video** | 1.3B-14B | Apache-2.0 | Sí |
| **Wan S2V** | 14B | Apache-2.0 | Sí |
| **Z-Image** | 6B | Apache-2.0 | Sí |
| **ZLab I1** | 3B | MIT | Sí |

*Los valores de licencia se toman de los helpers de modelos de SimpleTuner cuando están disponibles y de las tarjetas/licencias upstream para entradas que antes no estaban especificadas. `No especificada en SimpleTuner` significa que el helper no nombra una licencia y aquí no se resume ningún término upstream; revisa la tarjeta del modelo upstream antes de usarlo.*

### Técnicas avanzadas de entrenamiento

- **TREAD** - Dropout por token para modelos transformer, incluido el entrenamiento de Kontext
- **Entrenamiento con pérdida enmascarada** - Mejor convergencia con guía de segmentación/profundidad
- **Regularización de prior** - Mayor estabilidad de entrenamiento para consistencia de personajes
- **Gradient checkpointing** - Intervalos configurables para optimización de memoria/velocidad
- **Funciones de pérdida** - L2, Huber, Smooth L1 con soporte de scheduling
- **Ponderación SNR** - Ponderación Min-SNR gamma para mejorar la dinámica de entrenamiento
- **Barridos de adaptadores de validación** - Adjunta temporalmente adaptadores LoRA (individuales o presets JSON) durante la validación para medir renders solo de adaptador o comparativos sin tocar el training loop
- **Hooks de validación externos** - Sustituye el pipeline de validación integrado o los pasos post-upload por tus scripts, para ejecutar checks en otra GPU o reenviar artefactos a cualquier proveedor cloud que elijas ([detalles](/documentation/OPTIONS.md#validation_method))
- **Destilación AnyFlow** - Conditioning de intervalos FlowMap para modelos de flow matching con targets online del teacher ([guía](/documentation/experimental/ANYFLOW.es.md))
- **Regularización CREPA** - Alineación de representación entre frames para video DiTs ([guía](/documentation/experimental/VIDEO_CREPA.md))
- **Formatos de I/O de LoRA** - Carga/guarda LoRAs PEFT en layout estándar de Diffusers o claves estilo ComfyUI `diffusion_model.*` (Flux/Flux2/Lumina2/Z-Image detectan automáticamente entradas ComfyUI)

### Características específicas del modelo

- **Flux Kontext** - Conditioning de edición y entrenamiento image-to-image para modelos Flux
- **PixArt two-stage** - Soporte de pipeline eDiff para PixArt Sigma
- **Modelos de flow matching** - Scheduling avanzado con distribuciones beta/uniforme
- **HiDream MoE** - Aumento de pérdida de puerta Mixture of Experts
- **Entrenamiento con T5 enmascarado** - Mayor detalle fino para Flux y modelos compatibles
- **Fusión QKV** - Optimizaciones de memoria y velocidad (Flux, Lumina2)
- **Integración TREAD** - Enrutamiento selectivo de tokens para la mayoría de modelos
- **Wan 2.x I2V** - Presets de etapa alta/baja más un fallback de time-embedding 2.1 (ver quickstart de Wan)
- **Classifier-free guidance** - Reintroducción opcional de CFG para modelos destilados

### Guías de inicio rápido

Hay guías detalladas de inicio rápido disponibles para todos los modelos soportados:

- **[Guía de TwinFlow Few-Step (RCGM)](/documentation/distillation/TWINFLOW.md)** - Habilita pérdida auxiliar RCGM para generación de pocos pasos/un paso (modelos de flow o difusión vía diff2flow)
- **[Guía de Flux.1](/documentation/quickstart/FLUX.md)** - Incluye soporte de edición Kontext y fusión QKV
- **[Guía de Flux.2](/documentation/quickstart/FLUX2.md)** - **NUEVO**. Último y enorme modelo Flux con codificador de texto Mistral-3
- **[Guía de Z-Image](/documentation/quickstart/ZIMAGE.md)** - LoRA Base/Turbo con adaptador asistente + aceleración TREAD
- **[Guía de Ideogram 4](/documentation/quickstart/IDEOGRAM4.es.md)** - **NUEVO**. Entrenamiento LoRA con FP8 primero y captions JSON estructuradas
- **[Guía de ACE-Step](/documentation/quickstart/ACE_STEP.md)** - **NUEVO**. Entrenamiento de modelo de generación de audio (text-to-music)
- **[HDiT+](documentation/quickstart/HDIT_PLUS.es.md)** - Entrenamiento del modelo completo y edición de imágenes en RGB
- **[Guía de HeartMuLa](/documentation/quickstart/HEARTMULA.md)** - **NUEVO**. Entrenamiento de modelo de audio autoregresivo (text-to-audio)
- **[Guía de Chroma](/documentation/quickstart/CHROMA.md)** - Transformer de flow-matching de Lodestone con schedules específicos de Chroma
- **[Guía de Stable Diffusion 3](/documentation/quickstart/SD3.md)** - Entrenamiento full y LoRA con ControlNet
- **[Guía de Stable Diffusion XL](/documentation/quickstart/SDXL.md)** - Pipeline completo de entrenamiento SDXL
- **[Guía de Auraflow](/documentation/quickstart/AURAFLOW.md)** - Entrenamiento de modelos de flow-matching
- **[Guía de PixArt Sigma](/documentation/quickstart/SIGMA.md)** - Modelo DiT con soporte de dos etapas
- **[Guía de Sana](/documentation/quickstart/SANA.md)** - Modelo ligero de flow-matching
- **[Guía de Lumina2](/documentation/quickstart/LUMINA2.md)** - Modelo de flow-matching de 2B parámetros
- **[Guía de Kwai Kolors](/documentation/quickstart/KOLORS.md)** - Basado en SDXL con encoder ChatGLM
- **[Guía de LongCat-Video](/documentation/quickstart/LONGCAT_VIDEO.md)** - Flow-matching text-to-video e image-to-video con UMT5-XXL
- **[Guía de LongCat-Video Edit](/documentation/quickstart/LONGCAT_VIDEO_EDIT.md)** - Variante de conditioning-first (image-to-video)
- **[Guía de LongCat-Image](/documentation/quickstart/LONGCAT_IMAGE.md)** - Modelo bilingüe de flow-matching 6B con encoder Qwen-2.5-VL
- **[Guía de LongCat-Image Edit](/documentation/quickstart/LONGCAT_EDIT.md)** - Variante de edición de imagen que requiere latents de referencia
- **[Guía de LTX Video](/documentation/quickstart/LTXVIDEO.md)** - Entrenamiento de difusión de video
- **[Guía de Hunyuan Video 1.5](/documentation/quickstart/HUNYUANVIDEO.md)** - Flow-matching T2V/I2V de 8.3B con etapas de SR
- **[Guía de Wan Video](/documentation/quickstart/WAN.md)** - Flow-matching de video con soporte TREAD
- **[Guía de HiDream](/documentation/quickstart/HIDREAM.md)** - Modelo MoE con funciones avanzadas
- **[Guía de Cosmos2](/documentation/quickstart/COSMOS2IMAGE.md)** - Generación de imagen multimodal
- **[Guía de OmniGen](/documentation/quickstart/OMNIGEN.md)** - Modelo unificado de generación de imagen
- **[Qwen4 LoRA](/documentation/quickstart/QWEN4.es.md)** — Entrena una LoRA, evalúa texto reservado y ejecuta inferencia con el adaptador PEFT exportado
- **[Clef-2](/documentation/quickstart/CLEF2.es.md)** — Entrena la cabeza de decisión conjunta o adaptadores de Qwen4 y evalúa los registros reservados.
- **[Guía de Qwen Image](/documentation/quickstart/QWEN_IMAGE.md)** - Entrenamiento a gran escala de 20B parámetros
- **[Guía de Stable Cascade Stage C](/documentation/quickstart/STABLE_CASCADE_C.es.md)** - LoRAs de prior con validación combinada prior+decoder
- **[Guía de Kandinsky 5.0 Image](/documentation/quickstart/KANDINSKY5_IMAGE.md)** - Generación de imagen con Qwen2.5-VL + Flux VAE
- **[Guía de Kandinsky 5.0 Video](/documentation/quickstart/KANDINSKY5_VIDEO.md)** - Generación de video con HunyuanVideo VAE

---

## Requisitos de hardware

### Requisitos generales

- **NVIDIA**: RTX 3080+ recomendado (probado hasta H200)
- **AMD**: 7900 XTX 24GB y MI300X verificados (uso de memoria más alto que NVIDIA)
- **Apple**: M3 Max+ con 24GB+ de memoria unificada para entrenamiento LoRA

### Guías de memoria por tamaño de modelo

**Qwen4** requiere unos 104 GiB solo para los pesos BF16. Consulta las opciones de INT8 y descarga a CPU en la [guía de Qwen4](/documentation/quickstart/QWEN4.es.md).

- **Modelos grandes (12B+)**: A100-80G para full-rank, 24G+ para LoRA/Lycoris
- **Modelos medianos (2B-8B)**: 16G+ para LoRA, 40G+ para entrenamiento full-rank
- **Modelos pequeños (<2B)**: 12G+ suficiente para la mayoría de tipos de entrenamiento

**Nota**: La cuantización (int8/fp8/nf4) reduce significativamente los requisitos de memoria. Consulta las [guías de inicio rápido](#guías-de-inicio-rápido) para requisitos específicos por modelo.

## Instalación

SimpleTuner se puede instalar vía pip para la mayoría de los usuarios:

```bash
# Base installation (CPU-only PyTorch)
pip install simpletuner

# CUDA users (NVIDIA GPUs)
pip install 'simpletuner[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132

# CUDA 13.2 / Blackwell users (NVIDIA B-series GPUs)
pip install 'simpletuner[cuda13]' --extra-index-url https://download.pytorch.org/whl/cu132

# ROCm users (AMD GPUs)
pip install 'simpletuner[rocm]' --extra-index-url https://download.pytorch.org/whl/rocm10.0 --extra-index-url https://download.pytorch.org/whl/cpu

# Apple Silicon users (M1/M2/M3/M4 Macs)
pip install 'simpletuner[apple]'
```

Para Transformer Engine FP8, sigue los requisitos de compilación y los comandos de [la guía de instalación](documentation/INSTALL.es.md).

Para instalación manual o setup de desarrollo, consulta la [documentación de instalación](/documentation/INSTALL.md).

## Solución de problemas

Habilita logs de depuración para más detalle agregando `export SIMPLETUNER_LOG_LEVEL=DEBUG` a tu archivo de entorno (`config/config.env`).

Para análisis de rendimiento del loop de entrenamiento, configurar `SIMPLETUNER_TRAINING_LOOP_LOG_LEVEL=DEBUG` agrega marcas de tiempo que destacan problemas en tu configuración.

Para una lista completa de opciones disponibles, consulta [esta documentación](/documentation/OPTIONS.md).
