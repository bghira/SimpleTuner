# Tutorial de entrenamiento en la nube

Esta guía recorre la ejecución de trabajos de entrenamiento de SimpleTuner en infraestructura GPU en la nube. Cubre los flujos de trabajo de la Web UI y la API REST.

## Requisitos previos

- SimpleTuner instalado y servidor en ejecución (ver el [tutorial de API local](../../api/TUTORIAL.md#start-the-server))
- Datasets preparados localmente con captions (los mismos [requisitos de dataset](../../api/TUTORIAL.md#optional-upload-datasets-over-the-api-local-backends) que el entrenamiento local)
- Una cuenta de proveedor en la nube (ver [Proveedores compatibles](#provider-setup))
- Para uso de API: un shell con `curl` y `jq`

## Configuración del proveedor {#provider-setup}

El entrenamiento en la nube requiere credenciales del proveedor elegido. Sigue la guía de configuración de tu proveedor:

| Proveedor | Guía de configuración |
|-----------|------------------------|
| Replicate | [REPLICATE.md](REPLICATE.md#quick-start) |

Tras completar la configuración del proveedor, vuelve aquí para enviar trabajos.

## Inicio rápido

Con tu proveedor configurado:

1. Abre `http://localhost:8001` y ve a la pestaña **Cloud**
2. Abre **Replicate → Account** para comprobar la clave de API.
3. Configura el trabajo en **Model**, **Training** y **Dataset**.
4. Elige **Run → Replicate**. Confirma el perfil de hardware guardado o elige otro para esta ejecución y pulsa **Continue**.
5. Revisa el coste estimado, los datos que se subirán y el destino del modelo. Elige **Submit Job** en el último paso del asistente o **Submit** en el modo Quick.

## Recepción de modelos entrenados

Cuando termina el entrenamiento, tu modelo necesita un destino. Configura uno antes de tu primer trabajo.

### Opción 1: HuggingFace Hub (Recomendado)

Publica directamente en tu cuenta de HuggingFace:

1. Obtén un [token de HuggingFace](https://huggingface.co/settings/tokens) con acceso de escritura
2. Configura la variable de entorno:
   ```bash
   export HF_TOKEN="hf_your_token_here"
   ```
3. En la pestaña **Publishing**, habilita "Push to Hub" y configura el nombre del repo

### Opción 2: Descarga local vía webhook

Haz que los modelos se suban de vuelta a tu máquina. Requiere exponer tu servidor a internet.

En **Cloud → Replicate → Job updates**, abre **Cloudflare Tunnel** para conectar o reutilizar el túnel del orquestador. Pulsa **Use tunnel for Replicate** para guardar su URL pública. También puedes introducir el origen HTTPS de un servidor existente en **Public URL**. Pulsa **Save URL** para aplicar una dirección introducida manualmente.

Los modelos se guardan en `~/.simpletuner/cloud_outputs/`

### Opción 3: S3 externo

Sube a cualquier endpoint compatible con S3 (AWS S3, MinIO, Backblaze B2, Cloudflare R2):

1. En la pestaña **Publishing**, configura los ajustes de S3
2. Proporciona endpoint, bucket, access key, secret key

## Flujo de la Web UI

### Enviar trabajos

1. Configura el trabajo en **Model**, **Training** y **Dataset**.
2. Elige **Run → Replicate**. Confirma el perfil de hardware guardado o elige otro para esta ejecución y pulsa **Continue**.
3. Durante la revisión puedes asignar un nombre a la ejecución para identificarla.
4. Revisa el coste estimado, los datos que se subirán y el destino del modelo. Elige **Submit Job** en el último paso del asistente o **Submit** en el modo Quick.

**Don’t ask again** usa el perfil predeterminado guardado en próximas ejecuciones y mantiene la revisión del trabajo. Para volver a confirmar el hardware, activa **Confirm hardware on Run** en **Cloud → Replicate → Training defaults**.

Para usar Vast.ai, [registra un worker de GPU de Vast.ai](README.md). Luego selecciónalo en **Run → GPU workers** y elige **Review worker launch**.

### Monitorear trabajos

Abre **Job Queue** para supervisar los trabajos locales y en la nube.

- **Indicador de estado**: Queued → Running → Completed/Failed
- **Progreso en vivo**: Paso de entrenamiento, valores de loss (cuando están disponibles)
- **Seguimiento de costos**: Costo estimado basado en tiempo de GPU

Haz clic en un trabajo para ver detalles:
- Snapshot de configuración del trabajo
- Logs en tiempo real (haz clic en **View Logs**)
- Acciones: Cancel, Delete (tras completarse)

### Panel de Replicate

Elige el modelo y la cantidad de GPU en **Training defaults**. El precio por hora incluye todas las GPU seleccionadas. El navegador recuerda la selección para futuras ejecuciones.

Revisa la configuración activa y los conjuntos de datos de entrenamiento. Abre **Model delivery** para revisar el destino o **Job updates** para definir la URL pública del webhook.

El pie muestra el gasto del período seleccionado. **Manage limit** controla un presupuesto compartido independiente. **Account** contiene las credenciales y la guía. **Billing** abre Replicate en otra pestaña.

## Flujo de trabajo de API

### Enviar un trabajo

```bash
curl -s -X POST 'http://localhost:8001/api/cloud/jobs/submit?provider=PROVIDER' \
  -H 'Content-Type: application/json' \
  -d '{
    "config_name_to_load": "my-training-config",
    "tracker_run_name": "api-test-run"
  }' | jq
```

Reemplaza `PROVIDER` con el nombre de tu proveedor (p. ej., `replicate`).

O envía con configuración inline:

```bash
curl -s -X POST 'http://localhost:8001/api/cloud/jobs/submit?provider=PROVIDER' \
  -H 'Content-Type: application/json' \
  -d '{
    "config": {
      "--model_family": "flux",
      "--model_type": "lora",
      "--pretrained_model_name_or_path": "black-forest-labs/FLUX.1-dev",
      "--output_dir": "/outputs/flux-lora",
      "--max_train_steps": 1000,
      "--lora_rank": 16
    },
    "dataloader_config": [
      {
        "id": "training-images",
        "type": "local",
        "dataset_type": "image",
        "instance_data_dir": "/data/datasets/my-dataset",
        "caption_strategy": "textfile",
        "resolution": 1024
      }
    ]
  }' | jq
```

### Monitorear estado del trabajo

```bash
# Get job details
curl -s http://localhost:8001/api/cloud/jobs/JOB_ID | jq

# List all jobs
curl -s 'http://localhost:8001/api/cloud/jobs?limit=10' | jq

# Sync status of active jobs from provider
curl -s 'http://localhost:8001/api/cloud/jobs?sync_active=true' | jq
```

### Obtener logs del trabajo

```bash
curl -s http://localhost:8001/api/cloud/jobs/JOB_ID/logs | jq '.logs'
```

### Cancelar un trabajo en ejecución

```bash
curl -s -X POST http://localhost:8001/api/cloud/jobs/JOB_ID/cancel | jq
```

### Eliminar un trabajo completado

```bash
curl -s -X DELETE http://localhost:8001/api/cloud/jobs/JOB_ID | jq
```

## Integración CI/CD

### Envío idempotente de trabajos

Evita trabajos duplicados con claves de idempotencia:

```bash
curl -s -X POST 'http://localhost:8001/api/cloud/jobs/submit?provider=PROVIDER' \
  -H 'Content-Type: application/json' \
  -d '{
    "config_name_to_load": "my-config",
    "idempotency_key": "ci-build-12345"
  }' | jq
```

Si la misma clave se envía nuevamente dentro de 24 horas, recibirás el trabajo existente en lugar de crear uno duplicado.

### Ejemplo de GitHub Actions

```yaml
name: Cloud Training

on:
  push:
    branches: [main]
    paths:
      - 'training-configs/**'

jobs:
  train:
    runs-on: ubuntu-latest
    env:
      SIMPLETUNER_URL: ${{ secrets.SIMPLETUNER_URL }}
      SIMPLETUNER_API_KEY: ${{ secrets.SIMPLETUNER_API_KEY }}
    steps:
      - uses: actions/checkout@v4

      - name: Submit Training Job
        run: |
          RESPONSE=$(curl -fsS -H "X-API-Key: $SIMPLETUNER_API_KEY" -X POST "$SIMPLETUNER_URL/api/cloud/jobs/submit?provider=replicate" \
            -H 'Content-Type: application/json' \
            -d '{
              "config_name_to_load": "production-lora",
              "idempotency_key": "gh-${{ github.run_id }}",
              "tracker_run_name": "gh-run-${{ github.run_number }}"
            }')

          if [ "$(jq -r '.status' <<< "$RESPONSE")" = "pending_approval" ]; then
            echo "pending_approval"
            exit 1
          fi
          JOB_ID=$(jq -er 'select(.success) | .job_id' <<< "$RESPONSE")
          echo "Submitted job: $JOB_ID"
          echo "JOB_ID=$JOB_ID" >> $GITHUB_ENV

      - name: Wait for Completion
        run: |
          while true; do
            STATUS=$(curl -fsS -H "X-API-Key: $SIMPLETUNER_API_KEY" "$SIMPLETUNER_URL/api/cloud/jobs/$JOB_ID" | jq -er '.job.status')
            echo "Job status: $STATUS"

            case $STATUS in
              completed) exit 0 ;;
              failed|cancelled) exit 1 ;;
              *) sleep 60 ;;
            esac
          done
```

### Autenticación con API key

Para pipelines automatizados, crea API keys en lugar de autenticación por sesión.

Abre **API Keys** en el menú de la cuenta para crear una clave. Para el ejemplo de la API, inicia sesión y guarda la cookie en `cookies.txt` como se indica en el [tutorial de la API](../../api/TUTORIAL.es.md).

**Vía API:**

```bash
curl -s -X POST 'http://localhost:8001/api/auth/api-keys' \
  -H 'Content-Type: application/json' \
  -b cookies.txt \
  -d '{
    "name": "ci-pipeline",
    "expires_days": 90,
    "scoped_permissions": ["job.submit", "job.view.own"]
  }'
```

La clave completa solo se devuelve una vez. Guárdala de forma segura.

**Uso de una API key:**

```bash
curl -s -X POST 'http://localhost:8001/api/cloud/jobs/submit?provider=PROVIDER' \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -d '{...}'
```

**Permisos con alcance:**

| Permiso | Descripción |
|---------|-------------|
| `job.submit` | Enviar nuevos trabajos |
| `job.view.own` | Ver trabajos propios |
| `job.cancel.own` | Cancelar trabajos propios |
| `job.view.all` | Ver todos los trabajos (admin) |

## Solución de problemas

Para problemas específicos del proveedor (credenciales, cola, hardware), consulta la documentación de tu proveedor:

- [Solución de problemas de Replicate](REPLICATE.md#troubleshooting)

### Problemas generales

**Falla la carga de datos**
- Verifica que las rutas de dataset existan y sean legibles
- Revisa el espacio en disco disponible para el empaquetado ZIP
- Busca errores en la consola del navegador o en la respuesta de la API

**El webhook no recibe eventos**
- Asegura que tu instancia local sea accesible públicamente (túnel en ejecución)
- Verifica que la URL del webhook sea correcta (incluye https://)
- Revisa la salida de terminal de SimpleTuner para errores de manejo de webhooks

## Referencia de API

### Endpoints agnósticos al proveedor

| Endpoint | Método | Descripción |
|----------|--------|-------------|
| `/api/cloud/jobs` | GET | Listar trabajos con filtros opcionales |
| `/api/cloud/jobs/submit` | POST | Enviar un nuevo trabajo de entrenamiento |
| `/api/cloud/jobs/sync` | POST | Sincronizar trabajos desde el proveedor |
| `/api/cloud/jobs/{id}` | GET | Obtener detalles del trabajo |
| `/api/cloud/jobs/{id}/logs` | GET | Obtener logs del trabajo |
| `/api/cloud/jobs/{id}/cancel` | POST | Cancelar un trabajo en ejecución |
| `/api/cloud/jobs/{id}` | DELETE | Eliminar un trabajo completado |
| `/api/cloud/metrics` | GET | Obtener métricas de trabajo y costo |
| `/api/cloud/cost-limit/status?provider=replicate` / `/api/cloud/cost-limit/status?provider=vast` | GET | Obtener estado actual del límite de costo |
| `/api/cloud/providers/{provider}/config` | PUT | Actualizar ajustes del proveedor |
| `/api/cloud/storage/{bucket}/{key}` | PUT | Endpoint de subida compatible con S3 |

Para endpoints específicos del proveedor, ver:
- [Referencia de API de Replicate](REPLICATE.md#api-reference)

Para detalles de esquema completo, consulta los docs OpenAPI en `http://localhost:8001/docs`.

## Ver también

- [README.md](README.md) – Descripción general de arquitectura y estado de proveedores
- [REPLICATE.md](REPLICATE.md) – Configuración y detalles del proveedor Replicate
- [ENTERPRISE.md](../server/ENTERPRISE.md) – SSO, aprobaciones y gobernanza
- [Tutorial completo de operaciones en la nube](OPERATIONS_TUTORIAL.md) – Despliegue en producción y monitoreo
- [Tutorial completo de API local](../../api/TUTORIAL.md) – Entrenamiento local completo vía API
- [Configuración del Dataloader](../../DATALOADER.md) – Referencia de configuración de datasets
