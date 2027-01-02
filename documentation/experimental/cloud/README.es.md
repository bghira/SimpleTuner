# Sistema de entrenamiento en la nube

> **Estado:** Experimental
>
> **Disponible en:** Web UI (pestaña Cloud)

El sistema de entrenamiento en la nube de SimpleTuner te permite ejecutar trabajos de entrenamiento en proveedores de GPU en la nube sin configurar infraestructura propia. El sistema está diseñado para ser extensible, permitiendo añadir múltiples proveedores con el tiempo.

## Visión general

El sistema de entrenamiento en la nube ofrece:

- **Seguimiento unificado de trabajos** - Rastrea trabajos locales y en la nube en un solo lugar
- **Empaquetado automático de datos** - Datasets locales se empaquetan y suben automáticamente
- **Entrega de resultados** - Los modelos entrenados pueden enviarse a HuggingFace, S3 o descargarse localmente
- **Seguimiento de costos** - Monitorea gasto y costos por proveedor con límites de gasto
- **Snapshots de configuración** - Opcionalmente versiona configs de entrenamiento con git

## Git Mirror · Cloudflare Artifacts {#git-mirror-artifacts}

1. En **Cloud → Cloudflare → Overview**, guarda el ID de cuenta y un token de API con **Artifacts Read and Edit**. Conserva los permisos que uses para R2 o Workers.
2. Activa **Git Mirror** en **Settings → Backups**. Abre Git Mirror, inicializa el repositorio local si hace falta y elige **Cloudflare Artifacts** en **Remote type**.
3. Indica el espacio de nombres y el nombre del repositorio. Marca **Create a new repository** solo para un destino nuevo. La conexión sustituye `origin` sin transferir commits.
4. Revisa la rama y el historial antes de compartirlos. Activa **Allow push/pull** para transferencias manuales o guarda **Auto-commit on save** y **Push after snapshot** para envíos automáticos. Cada transferencia usa un token temporal del repositorio. Si el envío falla, se conserva el commit local.

## Límites de gasto compartidos {#spending-limits}

En **Cloud**, abre **Replicate → Manage limit** o **Vast.ai → Configuration**. Un administrador puede fijar un límite en USD por proveedor para las últimas 24 horas, 7 días o 30 días. Todos los usuarios lo comparten. Las cuotas individuales también se aplican entre proveedores. Borrar el historial de trabajos conserva el gasto.

**Warn only** permite nuevos trabajos. **Block new spending** comprueba el gasto acumulado y las reservas antes de aceptar nuevos trabajos. SimpleTuner reserva el coste de la duración estimada de las predicciones de Replicate o un minuto si no hay historial. Para los alquileres reserva un minuto a la tarifa indicada. Los cargos de Vast sustituyen las estimaciones de los intervalos correspondientes de los recursos registrados.

Por defecto, el trabajo en curso continúa. Si activas el bloqueo, también puedes optar por cancelar predicciones o detener instancias gestionadas al alcanzar el límite de gasto acumulado. Podrías perder progreso. El almacenamiento puede seguir generando gastos. La supervisión requiere un servidor en marcha y acceso al proveedor. Los cargos tardíos y los trabajos largos pueden superar el límite.

## Desplegar un worker desde un grupo

Abre **Cloud → Worker Pools → Members** desde cualquiera de los proveedores. Da nombre al primer grupo o selecciona **New pool** para crear otro. Elige un host de confianza de Vast.ai o un perfil de hardware de Replicate y una versión de Advanced Trainer compatible con workers. Al añadir el primer miembro se guarda el grupo en tu cuenta. Puedes combinar proveedores. Conecta Remote Access y configura las credenciales de cada proveedor antes de iniciar el worker. Replicate inicia una predicción de hasta seis horas.

Elige **Pricing priority** para cada grupo. Los cambios se guardan automáticamente.

- **Lowest estimated total** (por defecto) suma la tarifa base por hora y el coste previsto de las transferencias.
- **Most GPU memory per dollar** divide la memoria total de todas las GPU entre el coste total estimado por hora. Por ejemplo, 80 GiB a 2 USD/h equivalen a 40 GiB·h/USD y superan a 24 GiB a 1 USD/h. La velocidad de entrenamiento depende de la carga de trabajo.
- **Lowest base rate** compara los precios por hora antes de las transferencias.
- **Lowest estimated transfer cost** compara el coste previsto de las subidas y descargas. La tarifa íntegra de Replicate cuenta como coste base. Sin tráfico, todas las estimaciones de transferencia son cero.

En caso de empate, se elige el total más bajo. El límite por hora parte del total estimado más bajo y siempre incluye las transferencias. Auméntalo para autorizar una oferta más cara. Cada despliegue conserva la prioridad aprobada para los reintentos.

1. En **Compare & start**, elige el grupo, la cantidad de GPU, la VRAM mínima por GPU y la duración mínima. Introduce el tráfico previsto para incluir el coste de red de Vast.ai. Replicate usa la tarifa configurada y admite hasta seis horas.
2. Selecciona **Compare offers** y fija el precio máximo estimado por hora y el tiempo de espera de conexión. **Start paid worker** autoriza las ofertas elegibles mostradas. El orquestador comprueba el precio y la disponibilidad antes de cada intento. Los costes de transferencia pueden variar.
3. Sigue el inicio en **Launch history**. Si se rechaza una oferta, se intenta la siguiente oferta aprobada por orden de prioridad. Si el worker no se conecta, SimpleTuner verifica que el alquiler haya terminado y omite ese miembro durante el despliegue. Si el resultado del inicio es incierto, se suspenden los reemplazos. Consulta al proveedor antes de volver a intentarlo.

**Cancel startup** detiene los intentos y libera el alquiler pendiente. Cerrar la ventana deja el proceso en marcha. Tras la conexión, elige **Run** y selecciona el worker en **GPU Workers**. Finaliza el alquiler en el proveedor. Los reemplazos solo cubren el inicio. Para usar un volumen local o alquilar solo almacenamiento, elige una oferta concreta de Vast.ai.

## Buscar GPU en Vast.ai

Abre **Cloud → Vast.ai → Find GPUs** y elige el número de GPU, la VRAM mínima por GPU y la duración mínima del alquiler. La búsqueda muestra hosts verificados bajo demanda compatibles con la imagen oficial de worker con CUDA 13.2. El precio estimado por hora corresponde a la instancia completa con 60 GB de disco, y la ventana indica cuánto tiempo está disponible el host.

Configura **Min download** y **Min upload** de forma independiente en Mbps. Deja un campo vacío o escribe cero para no exigir un mínimo en esa dirección. Los workers deben seguir cumpliendo los límites al desplegarse. La búsqueda en grupos excluye a los proveedores que no indican las velocidades solicitadas.

Introduce los TiB por hora previstos de descarga y subida desde la perspectiva de la instancia. La tabla suma ambos costes al precio base por hora. Deja ambas cantidades en cero para comparar los precios base.

Vast devuelve hasta 20 ofertas con los precios base más bajos. La tabla las ordena inicialmente por coste estimado por hora. Selecciona el encabezado de una columna para ordenar por ella y vuelve a seleccionarlo para invertir el orden. Combina el filtro de país con el cuadro de búsqueda para filtrar todas las páginas.

Expande una oferta para ver los identificadores del host y de la máquina, el plazo de alquiler y las tarifas de disco y red. **Add to pool** guarda el host. Elige un **Worker pool** para buscar solo en sus hosts de Vast.ai. Gestiona los miembros en **Worker Pools → Members**.

Marca ofertas en una o varias páginas, escribe el nombre de un grupo nuevo o elige uno existente y pulsa **Add selected to pool**. La casilla del encabezado solo selecciona la página actual. Las ofertas que no se hayan podido añadir quedan marcadas para volver a intentarlo.

Si tienes permiso para gestionar workers, ambas acciones también registran cada máquina seleccionada en **GPU Workers** para configurarla manualmente. Copia cada token nuevo antes de cerrar el diálogo. Añadir la misma máquina a otro grupo reutiliza tu worker y conserva su token. Ninguna de las dos acciones alquila instancias.

**Instances** muestra los alquileres actuales de la cuenta de Vast.ai conectada, incluidas las instancias detenidas. **Launch history** solo registra los workers iniciados desde grupos. Selecciona **Ban host** en una oferta o instancia, o elige un host conocido en **Host bans**. Indica el motivo para excluirlo de todos tus grupos y futuras búsquedas hasta que retires el bloqueo. Los alquileres existentes siguen activos.

Puedes buscar sin clave. **Configuration → Test access** verifica la clave activa. En una oferta, selecciona **Register GPU worker**. **Register only** crea un token para la [configuración manual](../../DOCKER.es.md). Con Remote Access conectado y una clave de Vast puedes iniciar una instancia de pago o marcar **Deploy storage only** para solicitar una instancia detenida con la imagen de entrenamiento. Es posible que la imagen de entrenamiento se descargue en el primer inicio. Se cobran el almacenamiento y las transferencias. Iníciala en Vast.ai cuando haya GPU disponibles. Deja abierto el diálogo para comprobar la conexión del worker. Cuando el worker esté listo, elige **Run** y selecciónalo en **GPU Workers**. Destruye la instancia en Vast.ai para dejar de pagar. Quitar el worker o bloquear el host mantiene los alquileres activos.

Para un worker independiente de Vast.ai, abre **GPU Workers → Configure Worker → Storage → Image profile**. Elige **Standard** o **Development**, revisa **Version** y confirma la acción disponible. Si la instancia ya no existe, **Save image** guarda el perfil para el siguiente alquiler. SimpleTuner pausa la asignación de trabajos durante el cambio y mantiene las pausas manuales. Si se perdió la configuración de conexión, detén la instancia, conecta Remote Access y selecciona **Repair worker** en el aviso de inicio fallido. Confirma el reemplazo del token y vuelve a enviar el trabajo cuando quieras. Antes de cualquiera de las dos acciones, guarda una copia de los archivos que estén fuera de los volúmenes adjuntos. Vast.ai puede recrear el contenedor.

Elige **Start paid GPU and run** para iniciar un worker detenido. Si Vast rechaza el inicio, SimpleTuner comprueba si hay una solicitud de GPU pendiente e intenta detenerla hasta que Vast lo confirme. Al vaciarse la cola, la GPU se detiene y se sigue cobrando el disco.

Para un worker independiente, SimpleTuner espera hasta 15 minutos a que Vast asigne los recursos y cargue el contenedor. Cuando Vast indica que está en ejecución, el worker tiene cinco minutos para conectarse. Si se agota cualquiera de los plazos, SimpleTuner marca los trabajos en espera como fallidos y solicita la detención. En **GPU Workers**, debajo de la tarifa por hora aparece el estado del contenedor. El worker muestra **stopping** hasta que Vast confirma la detención.

Si eliminaste la instancia, un inicio de pago puede volver a alquilar la misma máquina dentro de las tarifas guardadas de GPU y disco. Los workers antiguos y las tarifas más altas requieren un nuevo presupuesto. Revisa en el aviso el número de GPU, la imagen, el volumen y los costes. Elige **Recreate and run** para aprobar esos límites e iniciar el trabajo enviado. SimpleTuner vuelve a comprobar el precio antes de alquilar. El disco nuevo está vacío. El volumen guardado debe estar disponible para volver a conectarlo.

En **GPU Workers**, despliega una fila para ver la conexión y los cargos por hora. Las tarifas de Replicate son estimaciones. En una instancia independiente de Vast detenida, **Delete stopped instance** borra el disco de forma permanente y conserva el registro del worker. Los volúmenes alquilados por separado se siguen cobrando.

En la interfaz web, **Delete stopped instances** está activado de forma predeterminada para los nuevos registros de Vast. Cuando la cola se vacía, SimpleTuner solicita detener la instancia y programa su eliminación 15 minutos después. El orquestador comprueba el plazo al revisar el estado de los workers. Iniciar otro trabajo cancela el temporizador. Desmarca la casilla para conservar el disco entre trabajos. Los registros existentes no cambian.

Abre **Volumes** en la pestaña Vast.ai para listar, alquilar o eliminar volúmenes. SimpleTuner usa `VAST_API_KEY` si está configurada en el servidor. De lo contrario, usa la clave personal guardada en la pestaña Vast.ai. **Find GPUs on this host** limita la búsqueda a la misma máquina física. Al alquilar la GPU, vincula el volumen en Vast.ai y móntalo en `/workspace` para conservar el espacio de trabajo y la caché. Eliminar la instancia no detiene el cobro del volumen.

Para continuar en otra máquina, publica un checkpoint completo, con el manifiesto y el estado de entrenamiento, en Cloudflare R2. Usa `provider: s3`, `region: auto`, el bucket privado y el endpoint S3 de R2. Proporciona las claves S3 al worker y configura `resume_from_checkpoint` con la URI del checkpoint en el nuevo worker. Mantén el mismo modelo, la configuración del dataset y la topología de entrenamiento.

## Conceptos clave

Antes de usar entrenamiento en la nube, entiende estas tres cosas:

### 1. Qué pasa con tus datos

Cuando envías un trabajo en la nube:

1. **Se empaquetan los datasets** - Los datasets locales (`type: "local"`) se comprimen y verás un resumen
2. **Se suben al proveedor** - El zip va directamente al proveedor en la nube después de consentir
3. **Se ejecuta el entrenamiento** - Puede que el modelo tenga que descargarse antes de entrenar con tus muestras en GPUs de la nube
4. **Se eliminan los datos** - Tras el entrenamiento, los datos subidos se eliminan de los servidores del proveedor y se entrega tu modelo

**Notas de seguridad:**
- Tu token de API nunca sale de tu máquina
- Archivos sensibles (.env, .git, credenciales) se excluyen automáticamente
- Revisas y consientes subidas antes de cada trabajo

### 2. Cómo recibes los modelos entrenados

El entrenamiento produce un modelo que necesita un destino. Configura uno de:

| Destino | Configuración | Mejor para |
|-------------|-------|----------|
| **HuggingFace Hub** | Configura la variable de entorno `HF_TOKEN`, habilita en la pestaña Publishing | Compartir modelos, acceso fácil |
| **Descarga local** | **Cloud → Replicate → Job updates → Cloudflare Tunnel** | Privacidad, flujos locales |
| **Almacenamiento S3** | Configura endpoint en la pestaña Publishing | Acceso del equipo, archivo |

Consulta [Recibir modelos entrenados](TUTORIAL.md#receiving-trained-models) para la configuración paso a paso.

### 3. Modelo de costos

Replicate cobra por segundo de tiempo de GPU:

| Hardware | VRAM | Costo | LoRA típica (2000 pasos) |
|----------|------|------|---------------------------|
| L40S | 48GB | ~$3.50/hr | $5-15 |

**La facturación inicia** cuando comienza el entrenamiento y **se detiene** cuando termina o falla.

**Protégete:**
- Configura un límite de gasto en Cloud settings
- Se muestran estimaciones de costo antes de cada envío
- Cancela trabajos en ejecución en cualquier momento (pagas el tiempo usado)

Consulta [Costos](REPLICATE.md#costs) para precios y límites.

## Arquitectura

```
┌─────────────────────────────────────────────────────────────────┐
│                   Web UI (Cloud and Job Queue)                  │
├─────────────────────────────────────────────────────────────────┤
│ Cloud · Providers and spending │  Job Queue · Jobs and runtime  │
└─────────────────────────────────────────────────────────────────┘
                               │
                    ┌──────────┴──────────┐
                    │   Cloud API Routes  │
                    │   /api/cloud/*      │
                    └──────────┬──────────┘
                               │
         ┌─────────────────────┼─────────────────────┐
         │                     │                     │
┌────────▼────────┐   ┌────────▼────────┐   ┌────────▼────────┐
│    JobStore     │   │ Upload Service  │   │    Provider     │
│  (Persistence)  │   │ (Data Packaging)│   │   Clients       │
└─────────────────┘   └─────────────────┘   └─────────────────┘
                                                     │
                             ┌───────────────────────┤
                             │                       │
                   ┌─────────▼─────────┐   ┌─────────▼─────────┐
                   │     Replicate     │   │  SimpleTuner.io   │
                   │    Cog Client     │   │   (Coming Soon)   │
                   └───────────────────┘   └───────────────────┘
```

## Proveedores compatibles

| Proveedor | Estado | Funciones |
|----------|--------|----------|
| [Replicate](REPLICATE.md) | Compatible | Seguimiento de costos, logs en vivo, webhooks |
| [Orquestación de workers](../server/WORKERS.md) | Compatible | Workers distribuidos autoalojados, cualquier GPU |
| SimpleTuner.io | Próximamente | Servicio gestionado de entrenamiento por el equipo de SimpleTuner |

### Orquestación de workers

Para entrenamiento distribuido autoalojado en múltiples máquinas, consulta la [Guía de orquestación de workers](../server/WORKERS.md). Los workers pueden ejecutarse en:

- Servidores GPU on-premise
- VMs en la nube (cualquier proveedor)
- Instancias spot (RunPod, Vast.ai, Lambda Labs)

Los workers se registran con tu orquestador SimpleTuner y reciben trabajos automáticamente.

## Flujo de datos

### Enviar un trabajo

1. **Preparación de config** - Tu configuración de entrenamiento se serializa
2. **Empaquetado de datos** - Los datasets locales (con `type: "local"`) se comprimen
3. **Subida** - El zip se sube al hosting de archivos de Replicate
4. **Envío** - El trabajo se envía al proveedor en la nube
5. **Seguimiento** - El estado del trabajo se consulta y actualiza en tiempo real

### Recepción de resultados

Los resultados pueden entregarse vía:

1. **HuggingFace Hub** - Subir el modelo entrenado a tu cuenta de HuggingFace
2. **Almacenamiento compatible con S3** - Subir a cualquier endpoint S3 (AWS, MinIO, etc.)
3. **Descarga local** - SimpleTuner incluye un endpoint compatible con S3 para recibir subidas localmente

## Privacidad de datos y consentimiento

Cuando envías un trabajo en la nube, SimpleTuner puede subir:

- **Datasets de entrenamiento** - Imágenes/archivos de datasets con `type: "local"`
- **Configuración** - Tus parámetros de entrenamiento (tasa de aprendizaje, ajustes de modelo, etc.)
- **Captions/metadata** - Cualquier archivo de texto asociado a tus datasets

Los datos se suben directamente al proveedor de la nube (p. ej., hosting de archivos de Replicate). No pasan por los servidores de SimpleTuner.

### Ajustes de consentimiento

En la pestaña Cloud, puedes configurar el comportamiento de subida de datos:

| Ajuste | Comportamiento |
|---------|----------|
| **Always Ask** | Muestra un diálogo de confirmación listando datasets antes de cada subida |
| **Always Allow** | Omite confirmación para flujos confiables |
| **Never Upload** | Desactiva entrenamiento en la nube (solo local) |

## Endpoint S3 local

SimpleTuner incluye un endpoint compatible con S3 para recibir modelos entrenados:

```
PUT /api/cloud/storage/{bucket}/{key}
GET /api/cloud/storage/{bucket}/{key}
GET /api/cloud/storage/{bucket}  (list objects)
GET /api/cloud/storage  (list buckets)
```

Los archivos se guardan en `~/.simpletuner/cloud_outputs/` por defecto.

Puedes configurar las credenciales manualmente; si no lo haces, se generan credenciales efímeras automáticamente para cada trabajo de entrenamiento, lo cual es el enfoque recomendado.

Esto permite un modo de "solo descarga" donde:
1. Configuras una URL de webhook apuntando a tu instancia local de SimpleTuner
2. SimpleTuner autoconfigura los ajustes de publicación S3
3. Los modelos entrenados se suben de vuelta a tu máquina

En **Cloud → Replicate → Job updates**, abre **Cloudflare Tunnel** para conectar o reutilizar el túnel del orquestador. Pulsa **Use tunnel for Replicate** para guardar su URL pública. También puedes introducir el origen HTTPS de un servidor existente en **Public URL**. Pulsa **Save URL** para aplicar una dirección introducida manualmente.

## Añadir nuevos proveedores

El sistema en la nube está diseñado para ser extensible. Para añadir un nuevo proveedor:

1. Crea una nueva clase cliente implementando `CloudTrainerService`:

```python
from .base import CloudTrainerService, CloudJobInfo, CloudJobStatus

class NewProviderClient(CloudTrainerService):
    @property
    def provider_name(self) -> str:
        return "new_provider"

    @property
    def supports_cost_tracking(self) -> bool:
        return True  # or False

    @property
    def supports_live_logs(self) -> bool:
        return True  # or False

    async def validate_credentials(self) -> Dict[str, Any]:
        # Validate API key and return user info
        ...

    async def list_jobs(self, limit: int = 50) -> List[CloudJobInfo]:
        # List recent jobs from the provider
        ...

    async def run_job(self, config, dataloader, ...) -> CloudJobInfo:
        # Submit a new training job
        ...

    async def cancel_job(self, job_id: str) -> bool:
        # Cancel a running job
        ...

    async def get_job_logs(self, job_id: str) -> str:
        # Fetch logs for a job
        ...

    async def get_job_status(self, job_id: str) -> CloudJobInfo:
        # Get current status of a job
        ...
```

2. Registra el proveedor en las rutas de cloud
3. Añade elementos de UI para la nueva pestaña del proveedor

## Archivos y ubicaciones

El historial de trabajos, la cola y la configuración de los proveedores se guardan juntos en `<state root>/cloud/jobs.db`. Consulta [Ubicación de la base de datos](OPERATIONS_TUTORIAL.md#database-location) para conocer la ruta predeterminada en cada plataforma y cómo crear copias de seguridad.

| Ruta | Descripción |
|------|-------------|
| `~/.simpletuner/cloud_outputs/` | Almacenamiento del endpoint S3 local |

## Solución de problemas

### "REPLICATE_API_TOKEN not set"

Configura la variable de entorno antes de iniciar SimpleTuner:

```bash
export REPLICATE_API_TOKEN="r8_..."
simpletuner server
```

### Falla la subida de datos

- Comprueba tu conexión a Internet
- Verifica que existan las rutas de dataset
- Busca errores en la consola del navegador
- Asegúrate de tener créditos y permisos adecuados en el proveedor de la nube

### El webhook no recibe resultados

- Asegúrate de que tu instancia local sea accesible públicamente
- Comprueba que la URL del webhook sea correcta
- Verifica que las reglas de firewall permitan conexiones entrantes

## Limitaciones actuales

El sistema de entrenamiento en la nube está diseñado para **trabajos de entrenamiento de un solo disparo**. Las siguientes funciones no se soportan actualmente:

### Trabajos de flujo/pipeline (DAGs)

SimpleTuner no soporta dependencias entre trabajos o flujos multi-paso donde la salida de un trabajo alimenta otro. Cada trabajo es independiente y autocontenido.

**Si necesitas flujos:**
- Usa herramientas de orquestación externas (Airflow, Prefect, Dagster)
- Encadena trabajos vía la API REST desde tu pipeline
- Consulta [ENTERPRISE.md](../server/ENTERPRISE.md#external-orchestration-airflow) para un ejemplo de integración con Airflow

### Reanudar ejecuciones de entrenamiento

Para un trabajo en un worker gestionado, [solicita un checkpoint duradero](../../api/TUTORIAL.md#request-a-durable-worker-checkpoint) antes de una parada programada. Espera la confirmación de guardado y comprueba que el worker de reemplazo pueda leer el checkpoint completo. Configura `resume_from_checkpoint` con su URI e inicia el reemplazo con el mismo modelo, la misma configuración de datos y la misma topología de entrenamiento. Si el trabajo ya se interrumpió, usa un checkpoint completo guardado antes de la interrupción.

Los envíos directos a Replicate son trabajos independientes. Si se interrumpe una ejecución, envía un nuevo trabajo con una configuración de entrenamiento compatible y un checkpoint completo accesible para la nueva ejecución. La conmutación por error y la restauración automática requieren orquestación adicional.

## Ver también

### Entrenamiento en la nube

- [Tutorial de entrenamiento en la nube](TUTORIAL.md) - Guía de inicio
- [Integración con Replicate](REPLICATE.md) - Configuración del proveedor Replicate
- [Cola de trabajos](../../JOB_QUEUE.md) - Programación y concurrencia
- [Guía de operaciones](OPERATIONS_TUTORIAL.md) - Despliegue en producción

### Funciones multiusuario (aplica a local y nube)

- [Guía Enterprise](../server/ENTERPRISE.md) - SSO, aprobaciones y gobernanza
- [Autenticación externa](../server/EXTERNAL_AUTH.md) - Configuración OIDC y LDAP
- [Registro de auditoría](../server/AUDIT.md) - Logging de eventos de seguridad

### General

- [Tutorial de API local](../../api/TUTORIAL.md) - Entrenamiento local vía API REST
- [Documentación de datasets](../../DATALOADER.md) - Entender configs del dataloader
