# Orquestación de workers

La orquestación de workers de SimpleTuner permite distribuir trabajos de entrenamiento entre múltiples máquinas con GPU. Los workers se registran con un orquestador central, reciben eventos de despacho en tiempo real y reportan estado de vuelta.

## Resumen

La arquitectura orquestador/worker permite:

- **Entrenamiento distribuido** - Ejecuta trabajos en cualquier máquina con GPUs, en cualquier lugar
- **Auto-descubrimiento** - Los workers se auto-registran con capacidades de GPU
- **Despacho en tiempo real** - Trabajos despachados vía SSE (Server-Sent Events)
- **Flota mixta** - Combina workers efímeros en la nube con máquinas on-prem persistentes
- **Tolerancia a fallos** - Trabajos huérfanos se reencolan automáticamente

## Tipos de worker

| Tipo | Ciclo de vida | Caso de uso |
|------|-----------|----------|
| **Ephemeral** | Se apaga tras completar el trabajo | Instancias spot en la nube (RunPod, Vast.ai) |
| **Persistent** | Permanece en línea entre trabajos | GPUs on-prem, instancias reservadas |
| **Peer** | Vinculado a un trabajo activo | Monitorizar otro nodo de una ejecución distribuida lanzada externamente |

## Inicio rápido

### 1. Iniciar el orquestador

Ejecuta el servidor de SimpleTuner en tu máquina central:

```bash
simpletuner server --host 0.0.0.0 --port 8001
```

Para producción, habilita SSL:

```bash
simpletuner server --host 0.0.0.0 --port 8001 --ssl
```

**Nombre de host público opcional.** Crea una cuenta de administrador en **Manage Users** e inicia sesión. Instala `cloudflared` desde Remote Access con Homebrew o APT, o sigue el enlace de instalación manual. En **GPU Workers → Remote access**, introduce un token de aprovisionamiento de Cloudflare y selecciona **Find zones and check access**. Elige la zona DNS, introduce un nombre de host libre y conecta el túnel. Limita el token a la cuenta y zona de destino con los permisos Cloudflare Tunnel Edit y DNS Edit. El token del conector se guarda cifrado. Guardar el token de aprovisionamiento es opcional.

El enlace **Create a scoped token** también preselecciona permisos opcionales para listar buckets de R2, aplicaciones de Access, certificados mTLS, suscripciones de la cuenta y trabajos de Logpush. Cloudflare requiere Logs Edit incluso para listar los trabajos de Logpush. Quita ese permiso al crear el token si no necesitas esa comprobación.

Una vez conectado, abre la WebUI desde el teléfono o copia el comando de registro de un nuevo worker. La URL sirve la WebUI y la API de workers, incluido el flujo de eventos. El entrenamiento distribuido sigue usando la red entre los equipos con GPU. Al desconectar, se detiene el conector local y se conservan el túnel y el registro DNS.

En **Check remote access**, **Check Access and routes** muestra la cobertura de Cloudflare Access para el inicio de sesión del navegador y el stream del worker. **Run connector diagnostics** comprueba el túnel y el origen local.

### 2. Crear un token de worker

**Vía Web UI:** GPU Workers → Add Worker → Create Worker

**Vía API:**

```bash
curl -s -X POST http://localhost:8001/api/admin/workers \
  -H "Authorization: Bearer $ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "gpu-worker-1",
    "worker_type": "persistent",
    "labels": {"location": "datacenter-a", "gpu_type": "a100"}
  }'
```

La respuesta incluye el token (solo se muestra una vez):

```json
{
  "worker_id": "w_abc123",
  "token": "wt_xxxxxxxxxxxx",
  "connection_command": "simpletuner worker --orchestrator-url https://orchestrator.example.com:8001 --worker-token wt_xxxxxxxxxxxx"
}
```

### Registro desde el chat del agente { #chat-enrollment }

Instala una versión con registro por archivo en ambos hosts. Transfiere el ticket como archivo privado (modo `0600`) a un directorio con permiso de escritura en el worker. Usa la dirección HTTPS del panel o un túnel SSH a una dirección HTTP de loopback. Conserva el archivo en el worker y usa el mismo comando al reiniciar. Si el ticket caduca antes de usarse, pide otro en el chat.

```bash
simpletuner worker --orchestrator-url https://panel.example.com --worker-token-file ./worker.credential
```

### 3. Iniciar el worker

En la máquina con GPU:

```bash
simpletuner worker \
  --orchestrator-url https://orchestrator.example.com:8001 \
  --worker-token wt_xxxxxxxxxxxx \
  --name gpu-worker-1 \
  --persistent
```

O vía variables de entorno:

```bash
export SIMPLETUNER_ORCHESTRATOR_URL=https://orchestrator.example.com:8001
export SIMPLETUNER_WORKER_TOKEN=wt_xxxxxxxxxxxx
export SIMPLETUNER_WORKER_NAME=gpu-worker-1
export SIMPLETUNER_WORKER_PERSISTENT=true

simpletuner worker
```

El worker:

1. Se conecta al orquestador
2. Reporta capacidades de GPU (auto-detectadas)
3. Entra al loop de despacho de trabajos
4. Envía heartbeats cada 30 segundos

### 4. Enviar trabajos a workers

En el entrenador, selecciona el entorno y pulsa **Run**. Para cambiar los hosts guardados solo en esta ejecución, elige **Change workers for this run**, selecciona los hosts en orden de rango y pulsa **Run on selected workers**.

**Vía API:**

```bash
curl -s -X POST http://localhost:8001/api/queue/submit \
  -H "Content-Type: application/json" \
  -d '{
    "config_name": "my-training-config",
    "target": "worker"
  }'
```

Opciones de destino:

| Destino | Comportamiento |
|--------|----------|
| `worker` | Despacha solo a workers remotos |
| `local` | Ejecuta en GPUs del orquestador |
| `auto` | Prefiere worker si hay disponible, hace fallback a local |

## Referencia CLI

```
simpletuner worker [OPTIONS]

OPTIONS:
  --orchestrator-url URL   Orchestrator panel URL (or SIMPLETUNER_ORCHESTRATOR_URL)
  --worker-token TOKEN     Authentication token (or SIMPLETUNER_WORKER_TOKEN)
  --name NAME              Worker name (default: hostname)
  --persistent             Stay online between jobs (default: ephemeral)
  --max-lifetime DURATION  Guarda un checkpoint y drena el worker tras este tiempo de actividad (implica --persistent)
  -v, --verbose            Enable debug logging
```

### Modo efímero vs persistente

**Ephemeral (default):**
- Al terminar el entrenamiento, el worker consulta la cola y se apaga si no hay más trabajos pendientes para él.
- Ideal para instancias spot en la nube que facturan por minuto
- El orquestador limpia workers efímeros offline tras 1 hora

**Persistent (`--persistent`):**
- El worker permanece en línea esperando nuevos trabajos
- Reconexion automática si cae la conexión
- Úsalo para GPUs on-prem o instancias reservadas

### Reinicios programados de workers { #scheduled-worker-restarts }

Si un supervisor reinicia tu host de GPU cada seis horas, inicia el worker con `--max-lifetime 5.9h`. El plazo se mide desde el inicio del proceso del worker, no desde su última conexión. La opción implica `--persistent`. SimpleTuner no reinicia el host.

Configura exactamente un destino externo compatible con S3 en los ajustes de publicación del trabajo. Al llegar al plazo, el worker deja de aceptar trabajos nuevos y solicita un checkpoint al terminar el siguiente paso de entrenamiento. El entrenamiento se pausa cuando se han subido el manifiesto y los archivos del checkpoint. Deja tiempo para la subida antes de que el supervisor detenga el worker. Cuando el supervisor inicia un proceso nuevo con la misma credencial y selección de GPU, el mismo trabajo reanuda desde ese checkpoint con su configuración de datos original. Si no se verifica un checkpoint, el trabajo falla en vez de empezar de nuevo.

Úsalo con trabajos en un único worker, incluso si usan varias GPU de ese host. No coordina reinicios entre varios workers.

## Ciclo de vida del worker

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  CONNECTING │ ──▶ │    IDLE     │ ──▶ │    BUSY     │
└─────────────┘     └─────────────┘     └─────────────┘
                           │                   │
                           │                   │
                           ▼                   ▼
                    ┌─────────────┐     ┌─────────────┐
                    │  DRAINING   │     │   OFFLINE   │
                    └─────────────┘     └─────────────┘
```

| Estado | Descripción |
|--------|-------------|
| `CONNECTING` | El worker establece conexión |
| `IDLE` | Listo para recibir trabajos |
| `BUSY` | Ejecutando un trabajo actualmente |
| `DRAINING` | El orquestador ha marcado el worker como en proceso de drenaje |
| `OFFLINE` | Desconectado (timeout de heartbeat) |

## Monitoreo de salud

El orquestador monitorea la salud de los workers:

- **Intervalo de heartbeat:** 30 segundos (worker → orquestador)
- **Umbral de timeout:** 120 segundos sin heartbeat normalmente, o 20 minutos si un worker persistente está ejecutando un trabajo
- **Loop de health check:** Corre cada 60 segundos en el orquestador

### Manejo de fallos

**Worker se va offline durante un trabajo:**

El plazo para reconectarse comienza con el último heartbeat o, si es posterior, cuando el orquestador sale de la suspensión o se reinicia. El trabajo sigue asignado durante ese plazo. Si se notifica un fallo de entrenamiento, se procesa de inmediato. Si se desconecta un worker individual, su trabajo puede volver a la cola una vez por defecto. Al regresar, puede recuperar un trabajo que siga ejecutando si continúa pendiente y asignado a él. Si se desconecta un miembro de un grupo multinodo durante el entrenamiento, el trabajo falla y se solicita la cancelación en los demás workers.

**Reinicio del orquestador:**

1. Los workers se reconectan automáticamente
2. Los workers reportan trabajos en progreso
3. El orquestador reconcilia estado y reanuda

## Matching de GPU

Los workers reportan capacidades de GPU al registrarse:

```json
{
  "name": "gpu-worker-1",
  "gpu_info": {
    "count": 2,
    "name": "NVIDIA A100-SXM4-80GB",
    "vram_gb": 80,
    "accelerator": "cuda"
  }
}
```

Los trabajos pueden especificar requisitos de GPU:

```bash
curl -s -X POST http://localhost:8001/api/queue/submit \
  -H "Content-Type: application/json" \
  -d '{
    "config_name": "my-config",
    "target": "worker",
    "worker_labels": {"gpu_type": "a100*"}
  }'
```

El scheduler empareja trabajos con workers basado en:

1. Requisitos de cantidad de GPU
2. Match de etiquetas (patrones glob soportados)
3. Disponibilidad del worker (estado IDLE)

## Lanzar un trabajo en varios workers

Para reutilizar un grupo, abre **Hardware** en el entorno. Cierra la introducción si aparece y usa **Worker selection & multi-node setup**. Marca los hosts, ordénalos con **Move up** y **Move down**, revisa las rutas de datos y salida compartida y pulsa **Save**. **Run** usa el grupo guardado. **Change workers for this run** cambia los hosts solo para esa ejecución. Si un host está ocupado, el grupo espera. Reconecta o reemplaza los hosts no disponibles. Las copias locales conservan el grupo y las exportaciones omiten los identificadores.

Filtra la lista por nombre, ID, dirección, GPU, proveedor, estado o destino de salida. Combina términos como `H200 busy` para acotar los resultados. Los workers ocultos conservan su selección y su rango. Para usar un worker de Vast.ai bajo demanda de forma individual, elige **Run**. Para comprobar si puede unirse a un grupo, conéctalo y pulsa **Refresh**.

Por defecto, los workers usan sus propias rutas de datos. Para datasets locales pequeños, selecciona **Local datasets → Copy from this server** en **Review worker launch**. Comprueba el tamaño por worker y elige cuántas horas o días conservar los archivos tras el entrenamiento. El valor predeterminado es un día. Cada worker asignado descarga los archivos multimedia y sus archivos `.txt` y `.caption`. Las demás rutas deben estar accesibles. **Test datasets** sigue comprobando las rutas originales.

Usa agentes actualizados en workers de tu propiedad y subcarpetas visibles del directorio de datasets configurado en el servidor. Los análisis incompletos y los enlaces simbólicos impiden la copia. Mantén el origen sin cambios hasta que todos los workers terminen la descarga. Reutilizar la copia reinicia el plazo. Las copias activas están protegidas. Los agentes desconectados eliminan las copias caducadas al reconectarse. Si eliminas una instancia, su copia puede perderse antes.

Para comprobar los datos antes de entrenar, selecciona uno o varios workers en **Hardware → Worker selection & multi-node setup** y pulsa **Test datasets**. La prueba usa la configuración guardada del entorno y comprueba cada host en el orden de rango mostrado. Guarda los cambios de los datos antes de realizar la prueba. El botón **Datasets → Test connection** realiza la prueba desde el orquestador.

También puedes ejecutar `simpletuner workers test-datasets ENV WORKER_ID [WORKER_ID ...]`. Añade `--format json` para usarlo en scripts. Si algún host falla o está indisponible, el comando devuelve un código de salida distinto de cero. El worker usa la copia administrada de la configuración de datos si está disponible y lee su propia configuración en caso contrario. Se comprueban el acceso al origen y los permisos de caché local, incluido el directorio padre existente más cercano para una caché nueva. Una prueba de solo lectura puede dejar sin comprobar la escritura en cachés remotas. La prueba no inicia el entrenamiento ni crea directorios de caché locales.

Las comprobaciones usan las variables de las rutas y los directorios de caché predeterminados del entrenador. En un lanzamiento distribuido, cada trabajador comprueba las rutas de todos sus rangos de GPU locales. Un grupo sin topología de lanzamiento distribuido puede comprobar rutas normales. Las que requieren un rango distribuido se indican como no disponibles.

Con todos los workers libres, **Test group** ejecuta una reducción colectiva NCCL en las GPU seleccionadas y muestra el resultado por host y rango. Usa la dirección y el puerto indicados sin cargar un modelo.

En **Run**, selecciona los hosts en orden de rango de máquina. El primero tendrá el rango 0. El trabajo espera hasta que todos estén libres. Cada host usa tantas GPU como el host del grupo que tenga menos. Training Progress muestra los workers juntos en orden de rango.

Por defecto, los workers deben tener el mismo modelo de GPU. Para combinar modelos CUDA como H100 y H200, activa **Allow mixed GPU models**. Guarda la opción en **Hardware** para este entorno o selecciónala en **Run** para un solo lanzamiento. Elige un tamaño de lote por GPU que quepa en el dispositivo de menor memoria y usa **Test group** para comprobar la conectividad NCCL.

Actualiza el agente en cada host. Los hosts deben poder comunicarse entre sí y resolver el nombre del host de rango 0. Antes de iniciar el agente, puedes definir `SIMPLETUNER_WORKER_ADDRESS` con un nombre o una IP accesible. Permite el tráfico del backend distribuido y el puerto `main_process_port` (29500 por defecto) en el rango 0. Las rutas de los datos deben ser accesibles desde todos los hosts. Con almacenamiento local por nodo, DDP reúne el checkpoint completo en el rango 0. Cópialo al `output_dir` de cada nodo antes de reanudar con la misma topología. FSDP y DeepSpeed requieren almacenamiento compartido para checkpoints fragmentados. [DDP / FSDP / DeepSpeed](../../DISTRIBUTED.es.md)

En **GPU Workers**, abre **Configure Worker** en el host que piensas usar como rango 0. Introduce un nombre de host o una dirección IP accesible desde los demás workers. El orquestador guarda esa dirección para las siguientes pruebas de grupo y ejecuciones multinodo. Vacía el campo para volver a usar la dirección que comunica el agente.

En **Training GPU IDs**, selecciona los dispositivos en el orden en que quieres que el worker los use. Los ID corresponden a los dispositivos CUDA visibles para ese agente. Borra la selección para restablecer los valores predeterminados. El grupo usa el mismo número de procesos en cada host y toma las primeras GPU asignadas hasta el mínimo disponible en el grupo. Si seleccionas workers remotos en **Hardware**, edita sus asignaciones en **GPU Workers**.

En **Configure Worker**, usa **GPU circuit breaker** para controlar el disyuntor de software en futuros arranques de ese worker. Por defecto está activado y se dispara con una lectura de ralentización de hardware. Aumenta **Consecutive hardware slowdown polls** para exigir lecturas consecutivas de `hw_slowdown` de la misma GPU a intervalos de cinco segundos. Con el disyuntor activado, el freno de potencia, el umbral de errores ECC y la temperatura cercana al apagado pueden dispararlo con la primera lectura. Usa un agente actualizado.

El botón **Remove worker** comprueba qué entornos guardados y trabajos de entrenamiento activos usan el worker. Si el worker no tiene asignaciones, marca la casilla de confirmación. Si el diálogo muestra un entorno o un trabajo, revísalo y escribe **DELETE** en mayúsculas. Eliminar un worker puede interrumpir el entrenamiento. Actualiza la selección de workers de los entornos indicados antes de volver a iniciarlos.

La pestaña **Checkpoints** sigue automáticamente el entorno de entrenamiento activo. Para una ejecución remota, sus tarjetas muestran los checkpoints del directorio de salida del worker principal (rango 0 en trabajos con varios nodos). La pestaña usa la ejecución activa si existe, o la última que empezó en ese entorno. El agente principal debe estar conectado. Puedes consultar ejecuciones remotas finalizadas mientras el worker conserve la configuración y el directorio de salida.

Los selectores de reanudación del modo fácil y del formulario completo usan la misma fuente de checkpoints que la pestaña **Checkpoints**. Antes de iniciar el entrenamiento, selecciona un worker o directorio compartido que tenga acceso al checkpoint. La selección no copia los archivos. Para consultar una ejecución concreta, pasa su `job_id` junto con `environment` a `GET /api/checkpoints`. En los trabajos locales y de worker, el inventario corresponde al directorio de salida registrado, que puede estar compartido con otras ejecuciones.

El orquestador guarda la configuración de datos del worker principal y elimina los campos de credenciales y los datos de autenticación de las URL. En **Job Queue**, selecciona un trabajo terminado y abre **Dataset configuration** para consultar su captura con el worker desconectado. Los trabajos antiguos sin captura pueden mostrar la configuración enviada al iniciar, si está disponible. El editor de datos usa la configuración local después de terminar la ejecución o al habilitar una copia local.

El historial de métricas conserva hasta 720 muestras de la última asignación de cada trabajo, con todas las muestras recientes y una selección de las antiguas. El orquestador guarda la primera muestra, guarda cambios como máximo una vez cada 30 segundos durante el entrenamiento y guarda las muestras restantes cuando el worker informa que el trabajo terminó, falló o se canceló. Una interrupción inesperada del servidor puede perder las últimas muestras pendientes. La pestaña de métricas muestra hasta 100 ejecuciones remotas con historial. El historial de cada trabajo se conserva hasta que se elimina su registro.


## Monitorizar otro nodo de un trabajo distribuido

Una vez asignado el trabajo, crea un token de par para cada nodo adicional. Usa el ID del trabajo que aparece en la cola del orquestador. Ejecuta el comando de conexión devuelto en ese nodo. Cada par aparece en Workers y envía sus propias métricas de GPU. El worker original controla el trabajo e informa del progreso. Eliminar un par detiene la monitorización de ese nodo.

```bash
curl -s -X POST http://localhost:8001/api/admin/workers \
  -H "Content-Type: application/json" \
  -d '{"name":"node-2","worker_type":"peer","job_id":"<job-id>"}'
```

## Etiquetas

Las etiquetas proporcionan selección flexible de workers:

**Asignar etiquetas al crear el worker:**

```bash
curl -s -X POST http://localhost:8001/api/admin/workers \
  -H "Content-Type: application/json" \
  -d '{
    "name": "worker-1",
    "labels": {
      "location": "us-west",
      "gpu_type": "a100",
      "team": "nlp"
    }
  }'
```

**Seleccionar workers por etiqueta:**

```bash
# Match workers with team=nlp
curl -s -X POST http://localhost:8001/api/queue/submit \
  -d '{"config_name": "my-config", "worker_labels": {"team": "nlp"}}'

# Match workers with gpu_type starting with "a100"
curl -s -X POST http://localhost:8001/api/queue/submit \
  -d '{"config_name": "my-config", "worker_labels": {"gpu_type": "a100*"}}'
```

## Operaciones de admin

### Listar workers

```bash
curl -s http://localhost:8001/api/admin/workers | jq
```

Respuesta:

```json
{
  "workers": [
    {
      "worker_id": "w_abc123",
      "name": "gpu-worker-1",
      "status": "idle",
      "worker_type": "persistent",
      "gpu_info": {"count": 2, "name": "A100"},
      "labels": {"location": "datacenter-a"},
      "provider": null,
      "current_job_id": null,
      "created_at": "2024-01-15T10:00:00Z",
      "connected_at": "2024-01-15T10:01:00Z",
      "connected": true,
      "last_heartbeat": "2024-01-15T10:30:00Z"
    }
  ],
  "total": 1
}
```

### Drenar un worker

Solicita el drenaje de este worker.

```bash
curl -s -X POST http://localhost:8001/api/admin/workers/w_abc123/drain
```

El drenaje permite que termine el trabajo actual e impide nuevas asignaciones individuales o de grupo. La pausa se mantiene tras los latidos, las reconexiones y los reinicios del orquestador. Usa **Resume scheduling** en GPU Workers o los comandos siguientes. Al reanudar, el host puede recibir trabajos cuando esté conectado y libre.

```bash
simpletuner workers drain WORKER_ID
simpletuner workers resume WORKER_ID
```

Usa los identificadores del inventario. El orden de la línea de comandos determina los rangos. La selección para una ejecución conserva el grupo guardado del entorno.

```bash
simpletuner workers list
simpletuner workers configure WORKER_A --address gpu-a.internal --gpu-ids 0 1
simpletuner workers test-group WORKER_A WORKER_B
simpletuner jobs submit ENV --worker WORKER_A --worker WORKER_B --dry-run
simpletuner jobs submit ENV --worker WORKER_A --worker WORKER_B
```

### Actualizar el código de un worker { #update-a-workers-source }

En **GPU Workers**, si el worker y el orquestador tienen copias limpias con árboles de Git idénticos, se muestra **Up to date** aunque los identificadores de commit difieran tras una fusión. **Needs update** indica que el worker tiene un commit anterior con contenido distinto o una versión anterior, o que su conexión no admite la galería de checkpoints. Pasa el cursor por el indicador para ver qué se ha comparado. **Different build** puede indicar un checkout más reciente o divergente. Si el worker está desconectado, la página muestra su último informe. Deja que termine el trabajo en curso antes de actualizar la instalación y reiniciar el worker. El indicador se actualiza al volver a conectarse.

En un worker persistente que administres, configura `SIMPLETUNER_WORKER_UPDATE_CHECKOUT` con su copia de trabajo Git exclusiva y limpia. Instala SimpleTuner en el entorno Python del worker con `python -m pip install -e .` desde esa copia y arranca el worker en modo persistente. Habilita esta opción únicamente si confías en que los administradores de workers del orquestador pueden elegir código del remoto `origin`.

Un administrador con el permiso `admin.workers` puede ejecutar:

```bash
simpletuner workers update WORKER_ID --branch BRANCH --expected-revision FULL_SHA
simpletuner workers revision WORKER_ID
```

La solicitud impide que el worker inactivo reciba nuevos trabajos, comprueba la revisión exacta de la rama indicada en `origin`, crea una rama local en ese commit o avanza la rama local existente sin combinar historiales y reemplaza el proceso con la misma invocación de Python. No instala dependencias. Se rechazan las copias con cambios locales, las ramas con commits locales exclusivos o en uso en otra copia de trabajo y los workers con trabajos asignados. El worker no vuelve a recibir trabajos de forma automática, sin importar el resultado.

Antes de reanudar la asignación con `simpletuner workers resume WORKER_ID`, verifica que `revision` coincida con el SHA esperado, que `connected` sea verdadero y que `session_id` difiera del valor que devolvió la actualización. Cambiar la copia de trabajo no demuestra que esté ejecutándose el nuevo proceso.

### Rotar token

Regenera el token de autenticación de un worker:

```bash
curl -s -X POST http://localhost:8001/api/admin/workers/w_abc123/token
```

El token anterior se invalida de inmediato. Actualiza el worker con el nuevo token.

### Eliminar un worker

```bash
curl -s -X DELETE http://localhost:8001/api/admin/workers/w_abc123
```

Un worker con entrenamiento asignado debe terminar primero, salvo que se fuerce el borrado. Un peer de monitorización puede eliminarse durante el trabajo.

## Seguridad

### Autenticación por token

- Los workers se autentican vía el header `X-Worker-Token`
- Los tokens se hashean con SHA-256 antes de almacenarse
- Las respuestas de creación y rotación devuelven el token en texto plano para registrar el agente.
- Rota tokens periódicamente por seguridad

### Seguridad de red

Para producción:

1. Usa el flag `--ssl` o termina TLS en un reverse proxy
2. Restringe registro de workers a redes confiables
3. Usa reglas de firewall para limitar acceso a endpoints `/api/workers/*`

### Registro de auditoría

Todas las acciones de workers se registran:

- Intentos de registro (éxito/fallo)
- Eventos de despacho de trabajos
- Transiciones de estado
- Rotaciones de tokens
- Operaciones de admin

Consulta [Audit Guide](AUDIT.md) para acceso a logs.

## Troubleshooting

### Worker no puede conectar

**"Connection refused"**
- Verifica URL y puerto del orquestador
- Revisa reglas de firewall para permitir conexiones entrantes
- Asegúrate de que el orquestador corre con `--host 0.0.0.0`

**"Invalid token"**
- El token pudo haberse rotado—solicita uno nuevo
- Revisa espacios en blanco en la cadena del token

**"SSL certificate verify failed"**
- Configura `SSL_CERT_FILE` en el worker con la ruta a un paquete de CA que valide el certificado del orquestador.

### Worker se va offline inesperadamente

**Heartbeats no recibidos**
- Revisa estabilidad de red entre worker y orquestador
- Busca agotamiento de recursos (CPU/memoria) en el worker

**Crash de proceso**
- Revisa logs del worker por excepciones de Python
- Verifica que los drivers de GPU funcionen (`nvidia-smi`)
- Asegura espacio en disco suficiente para entrenamiento

### Trabajos no se despachan a workers

**No hay workers idle**
- Revisa estado de workers en el panel admin
- Verifica que los workers estén conectados e IDLE
- Revisa mismatch de etiquetas entre trabajo y workers

**Requisitos de GPU no cumplidos**
- El trabajo requiere más GPUs que cualquier worker disponible
- Ajusta `--num_processes` en la configuración de entrenamiento

## Referencia de API

### Endpoints de worker (Worker → Orchestrator)

| Endpoint | Método | Descripción |
|----------|--------|-------------|
| `/api/workers/register` | POST | Registrar y reportar capacidades |
| `/api/workers/stream` | GET | Stream SSE para despacho de trabajos |
| `/api/workers/heartbeat` | POST | Keepalive periódico |
| `/api/workers/queue?worker_id={id}` | GET | Comprobar si un worker efímero debe seguir conectado para recibir trabajos en cola |
| `/api/workers/job/{id}/status` | POST | Reportar progreso de trabajo |
| `/api/workers/job/{id}/validation` | POST | Publicar resultados de validación |
| `/api/workers/job/{id}/datasets` | POST | Enviar la configuración de datasets del trabajo |
| `/api/workers/job/{id}/dataset-copy` | GET | Descargar los archivos de datos aprobados para una asignación activa |

### Endpoints de admin (requiere permiso `admin.workers`)

| Endpoint | Método | Descripción |
|----------|--------|-------------|
| `/api/admin/workers` | GET | Listar todos los workers |
| `/api/admin/workers` | POST | Crear token de worker |
| `/api/admin/workers/{id}` | PATCH | Configurar `gpu_ids` o `distributed_address_override` |
| `/api/admin/workers/{id}` | DELETE | Eliminar worker |
| `/api/admin/workers/{id}/drain` | POST | Drenar worker |
| `/api/admin/workers/{id}/resume` | POST | Reanudar la asignación de trabajos |
| `/api/admin/workers/{id}/token` | POST | Rotar token |

## Ver también

- [Enterprise Guide](ENTERPRISE.md) - SSO, cuotas, flujos de aprobación
- [Job Queue](../../JOB_QUEUE.md) - Scheduling de cola y prioridades
- [Cloud Training](../cloud/README.md) - Integración con proveedores cloud
- [API Tutorial](../../api/TUTORIAL.md) - Entrenamiento local vía REST API
