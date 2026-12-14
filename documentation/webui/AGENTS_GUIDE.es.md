# Agentes

SimpleTuner Agents ejecuta un asistente de programación en el servidor de SimpleTuner. Usa **Interact** para hacer preguntas, preparar configuraciones o resolver un problema en el chat. Usa **Runs** para aplicar una plantilla a un trabajo de entrenamiento, manualmente o en respuesta a un evento. Los ID de conversación y de ejecución autónoma son distintos.

En **Interact** o en el chat de la terminal, puedes pedir al agente que suba una rama y abra una solicitud de incorporación de cambios (pull request). Usa una copia local del repositorio e inicia sesión en Git y en la CLI de GitHub (`gh`) con la cuenta que ejecuta SimpleTuner. El chat usa esas credenciales guardadas y no hereda las variables `GH_TOKEN` ni `GITHUB_TOKEN` del servidor.

En **Agents → Interact**, pide que se despliegue y registre un worker con GPU. Indica el script de aprovisionamiento en un directorio de instrucciones configurado. El chat necesita permiso para administrar workers. El agente transfiere al host un archivo de registro válido durante diez minutos. El worker lo canjea directamente por su credencial y el chat informa de la conexión y de las GPU detectadas. [Registro desde el chat del agente](../experimental/server/WORKERS.es.md#chat-enrollment).

## Configurar la CLI { #setup }

Inicia `simpletuner server` si aún no está en marcha. Instala la CLI de programación en el servidor e inicia sesión con la cuenta que ejecuta SimpleTuner. Por ejemplo, si Codex ya está instalado y autenticado:

```bash
simpletuner agents config show
simpletuner agents config set --backend codex --enabled
simpletuner agents interact --metadata
```

`config set` solo cambia los ajustes indicados. Activar Agents no activa los disparadores de las plantillas. Usa `config set --model MODEL_ID` para elegir un modelo o deja el campo vacío para usar el predeterminado del backend, si lo admite. Ollama requiere un modelo y usa la CLI de Codex para las herramientas de programación. Enumera los modelos de Ollama en el servidor con `simpletuner agents config models`.

El cliente usa `http://localhost:8001` de forma predeterminada. Para un servidor remoto, configura `SIMPLETUNER_HOST` y `SIMPLETUNER_PORT`. Para HTTPS, configura `SIMPLETUNER_SSL_ENABLED=true` y proporciona una clave de API de administrador en `SIMPLETUNER_API_KEY`. El backend se ejecuta en el espacio de trabajo del servidor y conserva sus propios permisos de archivos y shell. Una ruta del cliente solo será accesible al agente si el servidor también puede leerla.

## Enviar un prompt { #prompt }

Usa `--prompt` para una petición corta y `--stdin` para una larga. `--json` devuelve un resultado en stdout con `reply`, `session_id` y `revision`. El progreso se envía a stderr. `--env` aporta el contexto de un entorno guardado **existente**. Añade `--include-datasets` para compartir el resumen de sus datos. Usa `--template ID` en el primer turno para adjuntar una plantilla como contexto.

```bash
simpletuner agents interact --env studio-portraits-sdxl \
  --prompt "¿Qué tasa de aprendizaje está guardada y de dónde procede ese valor?" --json

simpletuner agents interact --sessions
simpletuner agents interact --session "$SESSION_ID" --history
simpletuner agents interact --session "$SESSION_ID" --env studio-portraits-sdxl \
  --prompt "Muéstrame cómo quedaría al cambiar ese valor a 0.0001 sin guardarlo."
```

Asigna a `SESSION_ID` el valor devuelto por el primer turno o por `--sessions`. Repite `--env` si la consulta siguiente necesita la configuración guardada. Para esperar un evento pendiente, usa `--session "$SESSION_ID" --wait`. Para cancelar la espera sin detener el entrenamiento, usa `--session "$SESSION_ID" --cancel-wait`.

## Crear un entorno a partir de una carpeta de datos { #dataset-to-environment }

Este ejemplo convierte una carpeta de imágenes con sus descripciones `.txt` en un entorno LoRA de SDXL. Sustituye la ruta y el hardware por los que realmente puede usar el entrenador. Elige un nombre de entorno nuevo. Todavía no pases `--env`, ya que el entorno no existe.

```bash
simpletuner agents interact --stdin <<'PROMPT'
Crea un entorno guardado de SimpleTuner llamado studio-portraits-sdxl
para entrenar un LoRA estándar de SDXL base en una GPU CUDA de 24 GB.
Los datos están en /data/datasets/studio-portraits en el servidor.

Inspecciona las imágenes, sus dimensiones y los archivos .txt asociados.
Usa las descripciones de esos archivos donde existan. Si faltan, pregúntame
antes de elegir otra estrategia. Comprueba las opciones de esta versión
en la guía de SDXL y la referencia del cargador de datos.

Guarda config.json y multidatabackend.json completos en una subcarpeta nueva
del directorio de configuración activo del servidor. Enlaza el cargador
mediante data_backend_config e incluye el dataset de imágenes, una caché VAE
y una de embeddings de texto. Usa ajustes conservadores de LoRA, lote,
tasa de aprendizaje, checkpoints y validación, y una carpeta de salida propia.

No modifiques los datos, no sobrescribas entornos ni inicies el entrenamiento.
Valida lo que puedas sin ejecutar un trabajo. Indica qué archivos guardaste,
las rutas de datos y salida, qué debo revisar y qué no pudiste verificar.
Si no puedes leer los datos o escribir la configuración, explica el bloqueo
y entrega los archivos propuestos sin afirmar que quedaron guardados.
PROMPT
```

Si el agente pide más datos, continúa con el ID de sesión devuelto o abre esa sesión en el chat de terminal. Si solo pudo preparar un borrador, revísalo y guarda los archivos en el servidor. Una vez guardado el entorno, comprueba que SimpleTuner pueda cargarlo sin enviar un trabajo:

```bash
simpletuner jobs submit studio-portraits-sdxl --dry-run
```

Revisa el modelo efectivo, la estrategia de descripciones, las rutas de caché y salida, y el destino de ejecución. La prueba en seco comprueba la configuración guardada e informa sobre la programación. No recorre el dataset ni comprueba si el lote cabe en memoria. Consulta la [guía de SDXL](../quickstart/SDXL.es.md) y la [referencia del cargador de datos](../DATALOADER.es.md).

## Usar el chat en la terminal { #terminal-chat }

Ejecuta `simpletuner agents interact` en un terminal sin opciones de mensaje para abrir la TUI. Empieza con un entorno guardado o vuelve a una conversación que empezaste con un prompt individual:

```bash
simpletuner agents interact --env studio-portraits-sdxl --include-datasets
simpletuner agents interact --session "$SESSION_ID"
```

- Escribe un mensaje y pulsa **Enter**. Usa `/help` para consultar los comandos, `/sessions` para listar conversaciones, `/open ID` para retomar una y `/new` para iniciar otra.
- Usa `/envs` para listar entornos, `/env NAME` para elegir uno y `/datasets on` para incluir el contexto de sus datos. `/switch` acepta una sugerencia del agente solo en este chat. No cambia la selección de la WebUI.
- Usa `/fill` para responder un formulario campo por campo. En un campo de ruta de datos, usa `/browse FIELD [PATH]` para ver rutas autorizadas y `/more` para ver otra página.
- Usa `/reload` si otro cliente actualizó la conversación. Sal con `/quit` o **Ctrl+C**.

## Ejecutar un prompt reutilizable sobre un trabajo { #autonomous-runs }

Una plantilla contiene las instrucciones de una ejecución autónoma. Este ejemplo crea una plantilla de diagnóstico manual. Usa los ID que muestran los comandos de listado e inicio como `TEMPLATE_ID`, `JOB_ID` y `RUN_ID`.

```bash
cat > diagnosis.txt <<'PROMPT'
Inspecciona los registros de {job_id} en el entorno {config_name}.
Explica la primera causa respaldada por los registros y sugiere una comprobación.
No edites archivos, no reintentes el entrenamiento ni publiques nada.
PROMPT

simpletuner agents templates create diagnosis.txt --name Diagnosis
simpletuner agents templates list
simpletuner agents runs jobs --env studio-portraits-sdxl
simpletuner agents templates render "$TEMPLATE_ID" --env studio-portraits-sdxl --job "$JOB_ID"
simpletuner agents runs start --template "$TEMPLATE_ID" --job "$JOB_ID"
simpletuner agents runs show "$RUN_ID"
simpletuner agents runs log "$RUN_ID"
```

`templates render` previsualiza el prompt resuelto sin ejecutar el agente. Si solo cambias el prompt, se conservan los metadatos. `templates triggers` gestiona los eventos automáticos y sus umbrales. Para marcar un fallo concreto como visto, pasa el `failure_version` de `runs show` a `runs acknowledge "$RUN_ID" --version VERSION`.
Para crear o actualizar una plantilla, usa un archivo de texto UTF-8 o el JSON de `templates export`. Omite `--job` al previsualizar sin contexto de un trabajo. La previsualización funciona incluso con Agents desactivado y puede incluir rutas del servidor.

## Usar Agents en la WebUI { #webui }

Para configurar el agente y chatear, consulta [Agents en el tutorial de la WebUI](TUTORIAL.es.md#notification-agents).

- **Imágenes de validación.** Usa un modelo que admita imágenes. Tras las primeras cuatro, pide la página siguiente. Para explorar un checkpoint remoto, mantén conectado el worker principal.
- **Espera de eventos.** Pide al agente que espere un checkpoint o la validación de un trabajo concreto. Vuelve al chat para ver el resultado. Si cancelas la espera, el entrenamiento continúa.
- **Historial.** Abre **Runs → View log** para ver la salida de la herramienta. Al abrir los detalles de una ejecución fallida, esa actualización queda marcada como vista para todos los administradores. El historial y el archivo muestran hasta 10 ejecuciones por página, de la más reciente a la más antigua. **Clear history** elimina las ejecuciones completadas y fallidas del historial actual y borra permanentemente sus registros de sesión y la salida guardada.
- **Tiempo de espera del chat.** Cada actualización de la herramienta reinicia el plazo de 90 segundos de inactividad.
- **Fallos sin leer.** En **Runs**, selecciona **Mark all read** para marcar todos los fallos pendientes como leídos para todos los administradores.
