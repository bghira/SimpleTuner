# Integración con Replicate

Replicate es una plataforma en la nube para ejecutar modelos de ML. SimpleTuner usa el sistema de contenedores Cog de Replicate para ejecutar trabajos de entrenamiento en GPUs en la nube.

- **Modelo predeterminado:** `simpletuner/advanced-trainer-h100`
- **GPU predeterminada:** H100
- **Perfiles seleccionables:** `h100`, `h100-x2`, `h100-x4`, `h100-x8`, `l40s`, `l40s-x2`, `l40s-x4`, `l40s-x8`

## Inicio rápido

1. Crea una [cuenta de Replicate](https://replicate.com/signin) y obtén un [token de API](https://replicate.com/account/api-tokens)
2. Configura la variable de entorno:
   ```bash
   export REPLICATE_API_TOKEN="r8_your_token_here"
   simpletuner server
   ```
3. En **Cloud → Replicate**, haz clic en el icono del enchufe para probar la conexión con la API. Completa la configuración y elige el modelo y la cantidad de GPU predeterminados en **Training defaults**.
4. Elige **Run → Replicate**. Confirma el perfil de hardware guardado o elige otro para esta ejecución y pulsa **Continue**.
5. Revisa el coste estimado, los datos que se subirán y el destino del modelo. Elige **Submit Job** en el último paso del asistente o **Submit** en el modo Quick. SimpleTuner valida la configuración de entrenamiento seleccionada antes de subir los datos. Corrige los errores antes de volver a enviar el trabajo. Las advertencias permiten continuar.

Para usar una clave personal, guárdala con el proveedor **Replicate** en **Cloud → Replicate → Account → My API Credentials**. Si solo hay una clave activa, se usa automáticamente con cualquier nombre. Si tienes varias claves de Replicate, llama `api_token` a la que quieras usar. Si no hay una clave personal seleccionada, SimpleTuner puede seguir usando el token compartido del servidor.

## Flujo de datos

| Tipo de datos | Destino | Retención |
|--------------|---------|-----------|
| Imágenes de entrenamiento | Servidores de carga de Replicate (GCP) | Eliminadas después del trabajo |
| Configuración de entrenamiento | API de Replicate | Almacenada con metadatos del trabajo |
| Token de API | Entorno del servidor o formulario **Save & Connect** | Los tokens introducidos en el formulario se guardan en el archivo de secretos del servidor |
| Modelo entrenado | HuggingFace Hub, S3 o local | Bajo tu control |
| Logs del trabajo | Servidores de Replicate | 30 días |

**Límite de carga:** La API de carga de archivos de Replicate acepta archivos de hasta 100 MiB. SimpleTuner bloquea los envíos cuando el archivo empaquetado supera este límite.

<details>
<summary>Detalles de la ruta de datos</summary>

1. **Carga:** Imágenes locales → HTTPS POST → `api.replicate.com`
2. **Entrenamiento:** Replicate descarga los datos a una instancia GPU efímera
3. **Salida:** Modelo entrenado → Tu destino configurado
4. **Limpieza:** Replicate elimina los datos de entrenamiento tras completar el trabajo

Consulta la [documentación de seguridad de Replicate](https://replicate.com/docs/reference/security) para más detalles.

</details>

## Hardware y costos {#costs}

| Hardware | VRAM | Costo | Mejor para |
|----------|------|-------|------------|
| H100 | 80GB | Consulta los precios de Replicate | Modelos grandes, fine-tuning completo |
| L40S | 48GB | Consulta los precios de Replicate | Entrenamiento LoRA más pequeño |

**Don’t ask again** usa el perfil predeterminado guardado en próximas ejecuciones y mantiene la revisión del trabajo. Para volver a confirmar el hardware, activa **Confirm hardware on Run** en **Cloud → Replicate → Training defaults**.

También puedes elegir un perfil desde la CLI.

```bash
simpletuner cloud jobs submit my-config --hardware-profile h100-x4
```

### Costos típicos de entrenamiento

| Tipo de entrenamiento | Pasos | Tiempo | Costo |
|-----------------------|-------|--------|-------|
| LoRA (Flux) | 1000 | 30-60 min | $2-4 |
| LoRA (Flux) | 2000 | 1-2 horas | $4-8 |
| LoRA (SDXL) | 2000 | 45-90 min | $3-6 |
| Fine-tune completo | 5000+ | 4-12 horas | $15-50 |

### Protección de costos

La estimación usa la cantidad de GPU seleccionada y su tarifa. Al finalizar se usa el tiempo de predicción informado, si está disponible. Consulta los [límites de gasto compartidos](README.md#spending-limits) para configurar avisos, bloqueo y cancelación opcional.

## Entrega de resultados

### Opción 1: HuggingFace Hub (Recomendado)

1. Configura la variable de entorno `HF_TOKEN`
2. Pestaña Publishing → habilita "Push to Hub"
3. Configura `hub_model_id` (p. ej., `username/my-lora`)
   Si indicas solo el nombre, se usa la cuenta del token de publicación. Se respeta un `namespace/name` explícito.

### Opción 2: Descarga local vía webhook

En **Cloud → Replicate → Job updates**, abre **Cloudflare Tunnel** para conectar o reutilizar el túnel del orquestador. Pulsa **Use tunnel for Replicate** para guardar su URL pública. También puedes introducir el origen HTTPS de un servidor existente en **Public URL**. Pulsa **Save URL** para aplicar una dirección introducida manualmente.

Los modelos se descargan en `~/.simpletuner/cloud_outputs/`

### Opción 3: S3 externo

Configura la publicación en S3 en la pestaña Publishing (AWS S3, MinIO, Backblaze B2, etc.).

## Configuración de red {#network}

### Endpoints de API {#api-endpoints}

SimpleTuner se conecta a estos endpoints de Replicate:

| Destino | Propósito | Requerido |
|---------|-----------|-----------|
| `api.replicate.com` | Llamadas de API (envío de trabajos, estado) | Sí |
| `*.replicate.delivery` | Subidas/descargas de archivos | Sí |
| `www.replicatestatus.com` | API de página de estado | No (degrada de forma adecuada) |
| `api.replicate.com/v1/webhooks/default/secret` | Secreto de firma de webhook | Para las actualizaciones de predicción firmadas |

### IPs de origen de webhooks {#webhook-ips}

El orquestador verifica la firma de cada callback de predicción. Si también restringes las direcciones de origen, confirma los rangos de tu despliegue antes de activar la lista permitida. [Replicate](https://replicate.com/docs/topics/webhooks/verify-webhook)

### Reglas de firewall {#firewall}

**Saliente (SimpleTuner → Replicate):**

| Destino | Puerto | Propósito |
|---------|--------|-----------|
| `api.replicate.com` | 443 | Llamadas de API |
| `*.replicate.delivery` | 443 | Subidas/descargas de archivos |
| `replicate.com` | 443 | Metadatos de modelos |

## Despliegue en producción

En **Cloud → Replicate → Job updates**, abre **Cloudflare Tunnel** para conectar el orquestador o reutilizar su túnel activo. Selecciona **Use tunnel for Replicate** para guardar la URL pública. Si Cloudflare Access protege el dominio, permite las solicitudes de máquina a `/api/webhooks/replicate/prediction` y `/api/webhooks/replicate/probe`. El orquestador verifica la firma de Replicate en las actualizaciones. La sonda solo comprueba la conectividad.

Endpoint de webhook: **`POST /api/webhooks/replicate/prediction`**

Configura tu URL pública (sin ruta) en la pestaña Cloud. SimpleTuner agrega la ruta del webhook automáticamente.

Si gestionas un proxy inverso, reenvía las dos rutas anteriores al orquestador. Mantén los controles de acceso de la WebUI y del resto de la API. Para recibir los modelos localmente, reenvía también `PUT /api/cloud/storage/{bucket}/{key}` para que el trabajo pueda subirlos con su token.

<details>
<summary>Configuración de nginx</summary>

```nginx
upstream simpletuner {
    server 127.0.0.1:8080;
}

server {
    listen 443 ssl http2;
    server_name training.yourcompany.com;

    ssl_certificate     /etc/ssl/certs/training.crt;
    ssl_certificate_key /etc/ssl/private/training.key;

    location ~ ^/api/webhooks/replicate/(prediction|probe)$ {
        proxy_pass http://simpletuner;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }

    location / {
        allow 10.0.0.0/8;
        allow 172.16.0.0/12;
        allow 192.168.0.0/16;
        deny all;

        proxy_pass http://simpletuner;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

</details>

<details>
<summary>Configuración de Caddy</summary>

```caddyfile
training.yourcompany.com {
    @webhook path /api/webhooks/replicate/prediction /api/webhooks/replicate/probe
    handle @webhook {
        reverse_proxy localhost:8080
    }

    @internal remote_ip 10.0.0.0/8 172.16.0.0/12 192.168.0.0/16
    handle @internal {
        reverse_proxy localhost:8080
    }

    respond "Forbidden" 403
}
```

</details>

<details>
<summary>Configuración de Traefik (Docker)</summary>

```yaml
services:
  simpletuner:
    image: simpletuner:latest
    labels:
      - "traefik.enable=true"
      - "traefik.http.services.simpletuner.loadbalancer.server.port=8080"
      - "traefik.http.routers.webhook.rule=Host(`training.yourcompany.com`) && (Path(`/api/webhooks/replicate/prediction`) || Path(`/api/webhooks/replicate/probe`))"
      - "traefik.http.routers.webhook.tls=true"
```

</details>

## Eventos de webhook {#webhook-events}

SimpleTuner solicita `start` y `completed` para los callbacks de predicción gestionados. La entrega `completed` incluye el estado final de la predicción: `succeeded`, `failed` o `canceled`. [Replicate](https://replicate.com/docs/topics/webhooks/setup-webhook)

## Solución de problemas {#troubleshooting}

**"REPLICATE_API_TOKEN not set"**
- Exporta la variable: `export REPLICATE_API_TOKEN="r8_..."`
- Reinicia SimpleTuner después de configurarla

**"Invalid token" o falla la validación**
- El token debe comenzar con `r8_`
- Genera un nuevo token desde el [panel de Replicate](https://replicate.com/account/api-tokens)
- Verifica que no haya espacios o saltos de línea extra

**Trabajo atascado en "queued"**
- Replicate pone en cola los trabajos cuando las GPUs están ocupadas
- Revisa la [página de estado de Replicate](https://replicate.statuspage.io/)

**El entrenamiento falla con OOM**
- Reduce el tamaño de batch
- Habilita gradient checkpointing
- Usa LoRA en lugar de fine-tuning completo

**Webhook no recibe eventos**
- Verifica que el túnel esté ejecutándose y accesible
- Comprueba que la URL del webhook incluya `https://`
- Prueba manualmente: `curl -X POST https://your-url/api/webhooks/replicate/probe -d '{}'`

**Problemas de conexión a través del proxy**
```bash
# Test proxy connectivity to Replicate
curl -x http://proxy:8080 https://api.replicate.com/v1/account

# Check environment
env | grep -i proxy
```

## Referencia de API {#api-reference}

| Endpoint | Descripción |
|----------|-------------|
| `GET /api/cloud/providers/replicate/versions` | Listar versiones de modelo |
| `GET /api/cloud/providers/replicate/validate` | Validar credenciales |
| `GET /api/cloud/providers/replicate/billing` | Obtener saldo de crédito |
| `PUT /api/cloud/providers/replicate/token` | Guardar token de API |
| `DELETE /api/cloud/providers/replicate/token` | Eliminar token de API |
| `POST /api/cloud/jobs/submit` | Enviar trabajo de entrenamiento |
| `POST /api/webhooks/replicate/prediction` | Receptor de webhook |

## Enlaces

- [Documentación de Replicate](https://replicate.com/docs)
- [SimpleTuner en Replicate](https://replicate.com/simpletuner/advanced-trainer-h100)
- [Tokens de API de Replicate](https://replicate.com/account/api-tokens)
- [Página de estado de Replicate](https://replicate.statuspage.io/)
