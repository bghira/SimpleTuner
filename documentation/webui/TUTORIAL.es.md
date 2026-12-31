# Tutorial del WebUI de SimpleTuner

## Introducción

Este tutorial te ayudará a comenzar con la interfaz web de SimpleTuner.

## Instalación de requisitos

Para sistemas Ubuntu, comienza instalando los paquetes requeridos:

```bash
apt -y install python3.13-venv python3.13-dev
apt -y install libopenmpi-dev openmpi-bin cuda-toolkit-12-8 libaio-dev # if you're using DeepSpeed
apt -y install ffmpeg # if training video models
```

## Crear un directorio de workspace

Un workspace contiene tus configuraciones, modelos de salida, imágenes de validación y, potencialmente, tus datasets.

En Vast o proveedores similares, puedes usar el directorio `/workspace/simpletuner`:

```bash
mkdir -p /workspace/simpletuner
export SIMPLETUNER_WORKSPACE=/workspace/simpletuner
cd $SIMPLETUNER_WORKSPACE
```

Si prefieres crearla en tu directorio home:
```bash
mkdir ~/simpletuner-workspace
export SIMPLETUNER_WORKSPACE=~/simpletuner-workspace
cd $SIMPLETUNER_WORKSPACE
```

## Instalar SimpleTuner en tu workspace

Crea un entorno virtual para instalar dependencias:

```bash
python3.13 -m venv .venv
. .venv/bin/activate
```

### Dependencias específicas de CUDA

Los usuarios de NVIDIA deberán usar los extras de CUDA para obtener todas las dependencias correctas:

```bash
pip install -e 'simpletuner[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
# CUDA 13 / Blackwell users (NVIDIA B-series GPUs):
# pip install -e 'simpletuner[cuda13]' --extra-index-url https://download.pytorch.org/whl/cu132
# or, if you've cloned via git:
# pip install -e '.[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
```

Hay otros extras para usuarios en hardware Apple y ROCm; consulta las [instrucciones de instalación](../INSTALL.md).

## Iniciar el servidor

Para iniciar el servidor con SSL en el puerto 8080:

```bash
# for DeepSpeed, we'll need CUDA_HOME pointing to the correct location
export CUDA_HOME=/usr/local/cuda-12.8
export LIBRARY_PATH=$CUDA_HOME/targets/x86_64-linux/lib/stubs:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/targets/x86_64-linux/lib/stubs:$LD_LIBRARY_PATH

simpletuner server --ssl --port 8080
```

Ahora, visita https://localhost:8080 en tu navegador.

Es posible que necesites reenviar el puerto por SSH, por ejemplo:

```bash
ssh -L 8080:localhost:8080 user@remote-server
```

> **Tip:** Si tienes un entorno de configuración existente (p. ej., de uso previo del CLI), puedes iniciar el servidor con `--env` para comenzar automáticamente el entrenamiento una vez que el servidor esté listo:
>
> ```bash
> simpletuner server --ssl --port 8080 --env my-training-config
> ```
>
> Con `--env`, el entrenamiento comienza cuando el servidor está listo. Para iniciarlo de forma interactiva, selecciona el entorno en la WebUI y haz clic en **Run**.

## Configuración inicial: crear una cuenta admin

El entrenamiento local puede usar el modo de usuario único. Para habilitar el acceso multiusuario o un túnel de Cloudflare administrado, abre **Manage Users**, crea la primera cuenta de administrador e inicia sesión.

Ingresa tu correo, nombre de usuario y una contraseña segura. Esta cuenta tendrá privilegios administrativos completos.

### Gestión de usuarios

Después de la configuración, puedes gestionar usuarios desde la página **Manage Users** (accesible desde la barra lateral al iniciar sesión como admin):

- **Users tab**: Crear, editar y eliminar cuentas de usuario. Asignar niveles de permiso (viewer, researcher, lead, admin).
- **Levels tab**: Definir niveles de permiso personalizados con control de acceso granular.
- **Auth Providers tab**: Configurar autenticación externa (OIDC, LDAP) para inicio de sesión único.
- **Registration tab**: Controlar si los nuevos usuarios pueden auto-registrarse (deshabilitado por defecto).

### API keys para automatización

Los usuarios pueden generar API keys para acceso mediante scripts desde su perfil o el panel admin. Las API keys usan el prefijo `st_` y pueden usarse con el encabezado `X-API-Key`:

```bash
curl -s http://localhost:8080/api/training/status \
  -H 'X-API-Key: st_your_key_here'
```

> **Nota:** Para despliegues privados/internos, mantén el registro público deshabilitado y crea cuentas manualmente desde el panel admin.

## Usar el WebUI

### Pasos de onboarding

Una vez que cargues la página, se te harán preguntas de onboarding para configurar tu entorno.

Al llegar a **Create Your First Environment**, puedes elegir **Set up with agent**. Si Agents está desactivado, selecciona una herramienta de programación instalada y actívala. Se abrirá un chat flotante con las opciones del entorno y el agente te preguntará lo que falte para terminar.

#### Directorio de configuración

Se introduce el valor de configuración especial `configs_dir` para apuntar a una carpeta que contiene todas tus configuraciones de SimpleTuner, que se recomienda ordenar en subdirectorios: **el Web UI lo hará por ti**:

```
configs/
├── an-environment-named-something
│   ├── config.json
│   ├── lycoris_config.json
│   └── multidatabackend-DataBackend-Name.json
```

<img width="429" height="640" alt="image" src="https://github.com/user-attachments/assets/4be22081-f13d-4aed-a87c-2313ddefc8a4" />

##### Migrar desde uso en línea de comandos

Si antes usabas SimpleTuner sin WebUI, puedes apuntar a tu carpeta config/ existente y todos tus entornos se auto-descubrirán.

#### Directorio de salida

Elige dónde guardará SimpleTuner los resultados del entrenamiento, incluidos los checkpoints y las imágenes de validación. Pulsa **Save & Continue**.

[![Directorio de salida en el asistente](screenshots/onboarding-output.png)](screenshots/onboarding-output.png)

#### Selección y configuración de (multi-)GPU

Después de configurar las rutas predeterminadas, llegarás a un paso donde se puede configurar multi-GPU (en la imagen, un sistema NVIDIA)

<img width="429" height="640" alt="image" src="https://github.com/user-attachments/assets/61d5a7bc-0a02-4a0a-8df0-207cce4b7bc1" />

Si tienes varias GPUs y quieres usar solo la segunda, aquí es donde puedes hacerlo.

Si usas varias GPU, comprueba que el dataset cubra el [tamaño de lote efectivo](#multi-gpu-batch-size-considerations).

#### Crear tu primer entorno de entrenamiento

Si no se encontraron configuraciones previas en tu `configs_dir`, se te pedirá crear **tu primer entorno de entrenamiento**.

Dale un nombre al entorno y elige la familia y la variante del modelo. **Bootstrap From Example** permite partir de una configuración incluida. Pulsa **Create Environment** para guardar o **Set up with agent** para continuar en el chat.

[![Formulario del primer entorno con opciones de ejemplo y agente](screenshots/onboarding-first-environment.png)](screenshots/onboarding-first-environment.png)

### Cambiar entre entornos de entrenamiento

Si tenías entornos de configuración preexistentes, aparecerán en este menú desplegable.

De lo contrario, la opción que creamos durante el onboarding ya estará seleccionada y activa.

<img width="448" height="225" alt="image" src="https://github.com/user-attachments/assets/66fef6a9-2040-47fd-b22d-918470677992" />

Usa **Manage Configs** para ir a la pestaña `Environment`, donde encontrarás una lista de tus entornos, configuraciones de dataloader y otras.

### Asistente de configuración

He trabajado para ofrecer un asistente de configuración completo que te ayudará a configurar algunos de los ajustes más importantes con un arranque directo y sin rodeos.

En cualquier paso, elige **Send to agent** para continuar en el chat flotante con las opciones que has seleccionado. Si ya tienes una conversación o un borrador, puedes conservarlo o iniciar otro chat para el asistente de configuración.

<img width="470" height="358" alt="image" src="https://github.com/user-attachments/assets/e4bf1a4e-716c-4101-b753-e9e24bb42d8a" />

Abre **Wizard** en la barra lateral. En **Model Family**, elige la arquitectura que vas a entrenar. Si la familia tiene varias variantes, elige una en el siguiente paso.

[![Tarjetas de familias de modelos en el asistente](screenshots/wizard-model-family.png)](screenshots/wizard-model-family.png)

#### Opciones de modelo LoRA

Si deseas entrenar un LoRA, podrás configurar aquí las opciones de cuantización del modelo.

En general, salvo que estés entrenando un modelo tipo Stable Diffusion, se recomienda int8-quanto porque no afectará la calidad y permite tamaños de batch más altos.

Algunos modelos pequeños como Cosmos2, Sana y PixArt no se llevan bien con la cuantización.

<img width="508" height="600" alt="image" src="https://github.com/user-attachments/assets/c2e721f2-b4da-4cd0-84fd-7ac81993e87c" />

#### Entrenamiento full-rank

Selecciona **Full Model** y elige **None**, **DeepSpeed** o **FSDP2** en **Acceleration Strategy**. El asistente muestra los ajustes correspondientes. Para repartir el contexto de atención entre varias GPU, usa un valor mayor que 1 en **Context Parallel Size**.

[![Entrenamiento del modelo completo con FSDP2](screenshots/full-rank-strategy.png)](screenshots/full-rank-strategy.png)

#### ¿Cuánto tiempo deseas entrenar?

Tendrás que decidir si deseas medir el tiempo de entrenamiento en épocas o pasos. Al final, es prácticamente lo mismo, aunque algunas personas desarrollan una preferencia por uno u otro.

<img width="508" height="475" alt="image" src="https://github.com/user-attachments/assets/dcb54279-0ce7-4c66-a9ab-4dd26f87278c" />

#### Compartir tu modelo vía Hugging Face Hub

Opcionalmente, puedes publicar tus checkpoints finales *y* intermedios en [Hugging Face Hub](https://hf.co), pero necesitarás una cuenta; puedes iniciar sesión en el hub vía el asistente o la pestaña Publishing. En cualquier caso, siempre puedes cambiar de opinión y habilitarlo o deshabilitarlo.

Si seleccionas publicar tu modelo, recuerda elegir `Private repo` si no quieres que tu modelo sea accesible al público en general.

<img width="508" height="370" alt="image" src="https://github.com/user-attachments/assets/8d2d282b-e66f-48a8-a40e-4e4ecc2d280b" />

Para compactar el historial de un modelo existente, abre **Publishing → Repository**, comprueba el ID completo y selecciona **Super-squash history…**. Escribe el ID completo para confirmar. El historial de la rama remota `main` se sustituye de inmediato por un único commit y se conservan los archivos actuales. **Esta acción es irreversible.** En instalaciones compartidas, solo los administradores pueden ejecutarla.

#### Frecuencia de checkpoints

En este ejemplo se guarda un checkpoint cada 100 pasos y se conservan los cinco más recientes. Puedes reanudar el entrenamiento desde un checkpoint guardado.

[![Intervalo de 100 pasos y límite de cinco checkpoints](screenshots/checkpoint-frequency.png)](screenshots/checkpoint-frequency.png)

#### Validaciones del modelo

Activa las validaciones, escribe un prompt y elige cuántos pasos de entrenamiento deben pasar entre muestras. Para usar varios prompts, añade una biblioteca en **Validations & Output** al terminar el asistente.

Para enviar imágenes intermedias a un webhook de tipo raw durante la validación, activa **Stream validation previews** y elige el intervalo en pasos de muestreo. Entre los modelos compatibles están HDiT+, DeepFloyd IF, Flux, SDXL y SD3.

[![Prompt de validación e intervalo entre vistas previas](screenshots/wizard-validation.png)](screenshots/wizard-validation.png)

Si un checkpoint tiene muestras guardadas, abre **Checkpoints**, selecciona el paso y pulsa una miniatura en **Validation Gallery** para verla a tamaño completo.

[![Galería de validación con una muestra de un lago alpino](screenshots/checkpoint-gallery.png)](screenshots/checkpoint-gallery.png)

Para scripts externos y acciones al guardar o subir un checkpoint, consulta las [opciones y ejemplos](../OPTIONS.es.md#-validation_external_script).

??? example "Usar imágenes de referencia en una biblioteca de prompts"

    En los modelos que aceptan imágenes de referencia, una biblioteca puede combinar indicaciones de texto e instrucciones de edición. El campo `image_path` de cada edición apunta a un archivo del worker. Las rutas relativas parten del directorio de la biblioteca.

    ```json
    {"landscape": "A snowy hill", "restyle": {"prompt": "Paint this in watercolor", "image_path": "images/hill.png"}}
    ```

#### Registro de estadísticas de entrenamiento

Elige **SimpleTuner (Local)** para guardar las métricas y las muestras de validación en el directorio de salida. Puedes verlas en **Metrics → Training Runs**. También puedes elegir un servicio externo o **None**.

[![Opciones de registro con SimpleTuner (Local) seleccionado](screenshots/wizard-logging.png)](screenshots/wizard-logging.png)

Nota: Ninguno de tus datos personales, logs de entrenamiento, captions o datos se envía **jamás** a los desarrolladores del proyecto SimpleTuner. El control de tus datos está en **tus** manos.

#### Configuración de datasets

Elige **Keep existing datasets** para conservar la configuración actual o **Create new dataset** para abrir el asistente de datasets.

<img width="508" height="290" alt="image" src="https://github.com/user-attachments/assets/b5a7f883-e180-4662-b84c-fff609c6b1df" />

##### Asistente de datasets

Si elegiste crear un nuevo dataset, verás el siguiente asistente, que te guiará para agregar un dataset local o en la nube.

<img width="508" height="332" alt="image" src="https://github.com/user-attachments/assets/c523930b-563e-4b5d-b104-8e7ce4658b2c" />

Elige el tipo de dataset y dónde se almacenan los datos. **Audio Dataset** aparece en modelos compatibles con audio. Para fragmentos de imágenes en TAR o Parquet, elige **webshart dataset**.

[![Tipos de dataset y opciones de almacenamiento, incluido webshart](screenshots/dataset-type.png)](screenshots/dataset-type.png)

En los ajustes de almacenamiento del dataset, los administradores autenticados pueden usar **Browse Cloudflare R2 buckets** para elegir un bucket de la jurisdicción correspondiente.

Para datos locales, abre **Browse directories**. Usa **Use Current** para la carpeta abierta o haz clic en una subcarpeta y confirma con **Select: nombre**. Aquí también puedes usar **New Folder** y **Upload**.

[![Selector de directorio local con la carpeta portraits seleccionada](screenshots/dataset-directory.png)](screenshots/dataset-directory.png)

Después de esto, se te guiará para configurar valores de resolución y recorte.

Cuando llegues al paso para configurar tus captions, **considera cuidadosamente** qué opción es la correcta.

Si solo quieres usar una palabra gatillo, esa sería la opción **Instance Prompt**.

<img width="1146" height="896" alt="image" src="https://github.com/user-attachments/assets/6252bf9a-5e68-41c6-8a95-906993f2f546" />

##### Opcional: subir un dataset desde tu navegador

Si tus imágenes y captions aún no están en la máquina, el asistente de datasets ahora incluye un botón **Upload** junto a **Browse directories**. Puedes:

- Crear una subcarpeta nueva en tu directorio de datasets configurado y subir archivos individuales o un ZIP (se aceptan imágenes más metadatos .txt/.jsonl/.csv).
- Dejar que SimpleTuner extraiga el ZIP en esa carpeta (dimensionado para backends locales; archivos muy grandes son rechazados).
- Seleccionar de inmediato la carpeta recién cargada en el navegador y continuar el asistente sin salir de la UI.

##### Editar la configuración de datos de un worker

En **Dataset**, el nombre del worker identifica la configuración de solo lectura. Pulsa **Pull locally** para copiarla al servidor.

[![Configuración de solo lectura de studio-gpu con el botón Pull locally](screenshots/worker-dataset-pull.png)](screenshots/worker-dataset-pull.png)

Pulsa **Enable local copy**, edita los datasets y guarda. Los cambios se aplican al siguiente entrenamiento. Los escaneos usan las credenciales del servidor y el entrenamiento remoto usa las del worker.

[![Copia local disponible con el botón Enable local copy](screenshots/worker-dataset-enable.png)](screenshots/worker-dataset-enable.png)

#### Tasa de aprendizaje, tamaño de batch y optimizador

Elige un ajuste predefinido para configurar a la vez el optimizador, la tasa de aprendizaje, el tamaño de lote y la acumulación de gradientes. Con **Manual configuration** puedes fijar cada valor.

[![Ajustes predefinidos con tasa de aprendizaje, tamaño de lote y acumulación de gradientes](screenshots/optimizer-presets.png)](screenshots/optimizer-presets.png)

##### Consideraciones de tamaño de batch multi-GPU { #multi-gpu-batch-size-considerations }

Al entrenar con múltiples GPUs, ten en cuenta que tu dataset debe soportar el **tamaño de batch efectivo**:

```
effective_batch_size = train_batch_size × num_gpus × gradient_accumulation_steps
```

Si tu dataset es más pequeño que este valor, SimpleTuner lanzará un error con guía específica. Puedes:

- Reducir el tamaño de batch
- Aumentar el valor `repeats` en la configuración del dataset
- Habilitar **Allow Dataset Oversubscription** en la configuración avanzada para ajustar automáticamente los repeats

Consulta [DATALOADER.md](../DATALOADER.md#multi-gpu-training-and-dataset-sizing) para más detalles sobre el dimensionamiento de datasets.

#### Presets de optimización de memoria

Abre **Model** y selecciona **Full Form**. En **Memory Optimisation**, elige **Load Presets**.

[![Botón Load Presets en la sección de memoria de Model](screenshots/model-memory-section.png)](screenshots/model-memory-section.png)

Selecciona un ajuste predefinido para tu modelo, pulsa **Apply to Form** y guarda el entorno con **Save**.

[![Ajuste Balanced de intercambio de bloques listo para aplicar](screenshots/memory-presets.png)](screenshots/memory-presets.png)

#### Revisar y guardar

Revisa el resumen. Usa **Edit** para cambiar una opción y **Finish** para aplicar los ajustes al entorno activo.

[![Resumen del asistente con los controles Edit y Finish](screenshots/wizard-review.png)](screenshots/wizard-review.png)

Abre **Environment → Configurations** para gestionar los ajustes guardados. Filtra la lista por **Model**, **Dataloader**, **Webhook** o **LyCORIS**. La etiqueta **Active** identifica el entorno que estás editando.

[![Configuraciones guardadas con monet-512 marcado como Active](screenshots/training-environments.png)](screenshots/training-environments.png)

En **Basic → Easy Mode**, revisa **Dataset and checkpoints**. Para completar los ajustes que faltan con los del entorno Default, cambia a **Full Form**, despliega **Advanced** en **Project Settings** y activa **Use environment defaults**.

[![Ajustes de datos y checkpoints en Easy Mode con el botón Full Form arriba](screenshots/basic-easy-mode.png)](screenshots/basic-easy-mode.png)

### Supervisar un entrenamiento

Despliega **Training Events** al pie de la página. Cuando lleguen registros de workers, elige un nombre en **Worker** para seguir esa máquina. Puedes plegar **Training Progress** con la flecha de su cabecera.

En la esquina inferior derecha de cada tarjeta de **Training Progress**, **ETA** indica el tiempo estimado que queda para los pasos de entrenamiento, sin contar la validación. Aparece junto a **Updated** cuando el entrenador envía la primera estimación.

Durante la validación, **Training step** indica qué paso del entrenamiento se está validando. **Validation step** y la barra de progreso muestran el avance de la generación de muestras.

La notificación de validación muestra los prompts completados, el total y el porcentaje global. Cada prompt se cuenta una vez por ejecución de adaptador cuando se completan todas sus resoluciones. El tiempo restante se estima a partir de los últimos cinco prompts completos, incluidas las rondas anteriores de la misma sesión. La cuenta atrás comienza cuando termina el primer prompt y continúa al reiniciarse los pasos de muestreo con otra resolución.

[![Eventos de validación filtrados por el worker studio-gpu](screenshots/training-events-worker.png)](screenshots/training-events-worker.png)

Abre una imagen de validación ya generada en **Training Events**. Las flechas recorren los resultados de ese paso de entrenamiento. Arrastra el control **Step** para comparar los pasos de la misma ejecución y del mismo worker que aún aparecen en el panel. El visor mantiene el mismo prompt y número de salida cuando están disponibles. Los pasos nuevos aparecen sin cambiar la imagen que estás viendo.

Para cambiar la longitud del historial, abre **Settings → Configuration → Training progress** y ajusta **Validation steps to keep**. De forma predeterminada, el servidor conserva los últimos 32 pasos entre todos los trabajos. Varios prompts del mismo trabajo, worker y paso cuentan como un solo paso. El servidor guarda hasta 500 eventos de salida, por lo que las ejecuciones con muchos prompts pueden mostrar menos pasos.

Al guardar un límite inferior, las muestras más antiguas desaparecen de inmediato de los controles deslizantes abiertos. Si caduca el paso actual, el visor cambia a otro paso disponible de la misma ejecución o se cierra. Al reiniciar el servidor se borra este historial en memoria. Los archivos guardados en disco siguen disponibles.

Para ver las imágenes guardadas, abre la [galería de validación](#validaciones-del-modelo) del checkpoint. En la terminal, `simpletuner monitor JOB_ID` muestra los registros, las validaciones y la configuración del dataset de ese trabajo.

### Apagar el servidor

Pulsa **Shutdown** para revisar qué trabajos se detendrán. **Stop local jobs** está marcado por defecto. Desmárcalo para que los entrenamientos locales continúen y el servidor se reconecte al reiniciar. Para detener también los entrenamientos remotos, marca **Stop worker jobs** antes de confirmar.

## Agentes { #notification-agents }

- **Conecta una herramienta de programación.** Como administrador, abre **Administration → Agents → Configuration** y selecciona **Set up an agent**. Elige una herramienta instalada en el servidor, inicia sesión en ella con la cuenta que ejecuta SimpleTuner si es necesario y pulsa **Continue → Enable agents**.

![Asistente de configuración con Codex seleccionado y el botón Continue disponible](screenshots/agents-setup.png)

- **Consulta tu entrenamiento.** Abre **Interact** y pregunta «¿Qué se está entrenando ahora?» o «Revisa las últimas imágenes de validación». Deja activado **Provide extra info to agent** para compartir el contexto del entorno seleccionado. El botón con el robot abre el chat desde otras páginas.

![Chat de Interact con una pregunta sobre el entrenamiento actual lista para enviar](screenshots/agents-interact.png)

- **Automatiza una tarea.** En **Templates** puedes revisar o crear instrucciones. Las ejecuciones automáticas están desactivadas por defecto. Antes de activar la plantilla de reparación, revisa sus instrucciones: puede modificar archivos y abrir un pull request.
- **Comprueba el resultado.** Abre **Runs → View log** para ver qué hizo la herramienta en ese trabajo.

Para usar el chat y gestionar plantillas desde la terminal, consulta la [guía de Agents](AGENTS_GUIDE.es.md).

## Métricas locales de entrenamiento

Abre **Metrics → Training Runs** y selecciona el entrenamiento en la lista. En este ejemplo, la gráfica muestra cómo cambió `train_loss` a lo largo de 100 pasos.

Cuando un worker reanuda el entrenamiento desde un punto de control de un trabajo anterior, la lista muestra una sola ejecución con el número de trabajos. La gráfica conserva las muestras originales hasta el punto de control y después usa las del trabajo reanudado. Si empiezas desde cero, se crea una ejecución independiente.

[![Entrenamiento Alpine lake LoRA seleccionado y pérdida por paso global](screenshots/metrics-training-run.png)](screenshots/metrics-training-run.png)

Consulta [Métricas locales de entrenamiento](LOCAL_METRICS.es.md) para obtener información sobre los informes sin conexión y la API de métricas.
