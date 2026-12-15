# Guía empresarial

Este documento cubre el despliegue de SimpleTuner en entornos multiusuario con autenticación, flujos de aprobación y gestión de cuotas.

## 1. Despliegue e infraestructura

### Métodos de configuración

La mayoría de funciones empresariales pueden configurarse vía **Web UI** (panel de Administración) o **REST API**. Algunos ajustes de infraestructura requieren un archivo de configuración o variables de entorno.

| Función | Web UI | API | Archivo de config |
|---------|--------|-----|------------------|
| Proveedores OIDC/LDAP | ✓ | ✓ | ✓ |
| Usuarios y roles | ✓ | ✓ | |
| Reglas de aprobación | ✓ | ✓ | |
| Cuotas | ✓ | ✓ | |
| Notificaciones | ✓ | ✓ | |
| Bypass de red (proxies confiables) | | | ✓ |
| Sondeo de trabajos en background | | | ✓ |
| Ajustes de TLS | | | ✓ |

El **archivo de config** (`simpletuner-enterprise.yaml` o `.json`) solo se necesita para ajustes de infraestructura que deben conocerse al inicio. SimpleTuner busca en estas ubicaciones:

1. `$SIMPLETUNER_ENTERPRISE_CONFIG` (variable de entorno)
2. `./simpletuner-enterprise.yaml` (directorio actual)
3. `~/.config/simpletuner/enterprise.yaml`
4. `/etc/simpletuner/enterprise.yaml`

El archivo soporta interpolación de variables de entorno con la sintaxis `${VAR}`.

### Checklist de inicio rápido

1. Inicia SimpleTuner con `simpletuner server`.
2. Abre **Administration → Manage Users** para configurar los usuarios y el inicio de sesión. Define las cuotas en **Administration → Quotas**.
3.  **Health checks** (para producción):
    *   Liveness: `GET /api/cloud/health/live` (200 OK)
    *   Readiness: `GET /api/cloud/health/ready` (200 OK)
    *   Conexión con Replicate: `GET /api/cloud/health?include_replicate=true`

### Seguridad de red y bypass de autenticación

<details>
<summary>Configurar proxies confiables y bypass de red interna (archivo de config requerido)</summary>

En entornos corporativos (VPNs, VPC privadas), quizá quieras confiar en tráfico interno o delegar autenticación a un gateway.

**simpletuner-enterprise.yaml:**

```yaml
network:
  # Trust headers from your load balancer (e.g., AWS ALB, Nginx)
  trust_proxy_headers: true
  trusted_proxies:
    - "10.0.0.0/8"
    - "192.168.0.0/16"

  # Optional: Trust specific internal subnets to bypass login
  bypass_auth_for_internal: true
  internal_networks:
    - "10.10.0.0/16"  # VPN Clients

auth:
  # Always allow health checks without auth
  bypass_paths:
    - "/health"
    - "/api/cloud/health"
    - "/api/cloud/metrics/prometheus"
```

</details>

### Balanceador de carga y configuración TLS

SimpleTuner espera un reverse proxy upstream para terminación TLS.

<details>
<summary>Ejemplo de reverse proxy nginx</summary>

```nginx
server {
    listen 443 ssl http2;
    server_name trainer.internal;

    ssl_certificate /etc/ssl/certs/simpletuner.crt;
    ssl_certificate_key /etc/ssl/private/simpletuner.key;

    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # WebSocket support for real-time logs/SSE
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_read_timeout 86400;
    }
}
```

</details>

### Observabilidad (Prometheus y logging)

**Métricas:**
Scrapea `GET /api/cloud/metrics/prometheus` para insights operativos.
*   `simpletuner_jobs_active`: Profundidad de cola actual.
*   `simpletuner_cost_usd_total` — Gasto en USD durante los últimos 30 días (indicador de tipo gauge).
*   `simpletuner_uptime_seconds`: Disponibilidad.

**Logging:**
Configura `SIMPLETUNER_LOG_FORMAT=json` para ingesta en Splunk/Datadog/ELK.

<details>
<summary>Configuración de retención de datos</summary>

Configura períodos de retención para requisitos de cumplimiento vía variables de entorno:

| Variable | Default | Descripción |
|----------|---------|-------------|
| `SIMPLETUNER_JOB_RETENTION_DAYS` | 90 | Días para retener registros de trabajos completados |
| `SIMPLETUNER_AUDIT_RETENTION_DAYS` | 90 | Días para retener entradas de auditoría |

```bash
# SOC 2 / HIPAA: 1 year retention
export SIMPLETUNER_JOB_RETENTION_DAYS=365
export SIMPLETUNER_AUDIT_RETENTION_DAYS=365

# Disable automatic cleanup (manual management)
export SIMPLETUNER_JOB_RETENTION_DAYS=0
```

Establecer `0` deshabilita la limpieza automática. La limpieza corre diariamente.

</details>

---


## 2. Gestión de identidad y acceso (SSO)

SimpleTuner soporta OIDC (OpenID Connect) y LDAP para SSO con Okta, Azure AD, Keycloak y Active Directory.

### Configurar proveedores

**Vía Web UI:** Navega a **Administration → Manage Users → Auth Providers** para añadir y configurar proveedores.

**Vía API:** Ver el [API Cookbook](#4-api-cookbook) para ejemplos con curl.

<details>
<summary>Vía archivo de config (para flujos IaC/GitOps)</summary>

Agrega a tu `simpletuner-enterprise.yaml`:

```yaml
oidc:
  enabled: true
  provider: "okta"  # or "azure_ad", "google"

  client_id: "0oa1234567890abcdef"
  client_secret: "${OIDC_CLIENT_SECRET}"
  issuer_url: "https://your-org.okta.com/oauth2/default"

  scopes: ["openid", "email", "profile", "groups"]

  # Map Identity Provider groups to SimpleTuner Roles
  role_mapping:
    claim: "groups"
    admin_groups: ["ML-Platform-Admins"]
    user_groups: ["ML-Researchers"]
```

</details>

<details>
<summary>Validación de estado OAuth entre workers</summary>

Al usar autenticación OIDC en despliegues multi-worker (p. ej., detrás de un balanceador con múltiples workers Gunicorn), la validación de estado OAuth debe funcionar entre todos los workers. SimpleTuner lo maneja automáticamente guardando el estado OAuth en la base de datos.

**Cómo funciona:**

1. **Generación de estado**: Cuando un usuario inicia login OIDC, se genera un token de estado aleatorio criptográfico y se guarda en la base de datos con el nombre del proveedor, URI de redirección y expiración de 10 minutos.

2. **Validación de estado**: Cuando llega el callback (potencialmente a otro worker), se busca el estado y se consume de forma atómica (de un solo uso).

3. **Limpieza**: Los estados expirados se purgan automáticamente durante operaciones normales.

No se necesita configuración adicional. El almacenamiento del estado OAuth usa la misma base de datos que trabajos y usuarios.

**Troubleshooting de errores "Invalid OAuth state":**
1. Verifica si el callback llegó dentro de los 10 minutos desde el inicio de login
2. Verifica que todos los workers compartan la misma ruta de base de datos
3. Comprueba permisos de escritura en la base de datos
4. Busca errores "Failed to store OAuth state" en logs

</details>

### Gestión de usuarios y roles

SimpleTuner usa un sistema de roles jerárquico. Los usuarios pueden gestionarse vía `GET/POST /api/users`.

| Rol | Prioridad | Descripción |
|------|----------|-------------|
| **Viewer** | 0 | Acceso de solo lectura al historial y logs de trabajos. |
| **Researcher** | 10 | Acceso estándar. Puede enviar trabajos y gestionar sus propias API keys. |
| **Lead** | 50 | Puede aprobar trabajos pendientes y ver uso de recursos del equipo. |
| **Admin** | 100 | Acceso total al sistema, incluyendo gestión de usuarios y configuración de reglas. |

---


## 3. Gobernanza y operaciones

### Flujos de aprobación

Si un envío autenticado a Replicate mediante `POST /api/cloud/jobs/submit` coincide con una regla o una cuota `require_approval`, la respuesta contiene `status: "pending_approval"`. SimpleTuner cifra los datos del envío y deja la solicitud pendiente hasta 24 horas. Durante la espera no inicia predicciones ni mantiene reservada una plaza de ejecución.

Otra persona autorizada puede usar **Job Queue → Approvals** o la API indicada aquí. Las excepciones de cuota requieren un administrador. Al aprobar se vuelven a comprobar los permisos del solicitante, el precio, el hardware, las cuotas y el presupuesto compartido. Si aumenta la estimación, se requiere otra revisión. El rechazo o el vencimiento impiden el inicio.

```http
GET /api/approvals/requests?pending_only=true

POST /api/approvals/requests/{id}/approve
Content-Type: application/json

{}

POST /api/approvals/requests/{id}/reject
Content-Type: application/json

{"reason": "Over budget"}
```

<details>
<summary>Motor de reglas de aprobación</summary>

El motor evalúa los envíos contra reglas configuradas. Las reglas se procesan en orden de prioridad; la primera regla que coincide dispara el requisito de aprobación.

**Condiciones de regla disponibles:**

| Condición | Descripción |
|-----------|-------------|
| `cost_exceeds` | Dispara cuando el costo estimado supera el umbral (USD) |
| `hardware_type` | Coincide con tipo de hardware (patrón glob, p. ej., `a100*`) |
| `daily_jobs_exceed` | Dispara cuando el conteo diario de trabajos del usuario supera el umbral |
| `first_job` | Dispara para el primer trabajo del usuario |
| `config_pattern` | Coincide con patrones de nombre de config |
| `provider` | Coincide con nombre de proveedor específico |
| `user_level` | Se cumple cuando el usuario no tiene el nivel indicado |

**Ejemplo: requerir aprobación para trabajos sobre $50:**

```bash
curl -X POST http://localhost:8001/api/approvals/rules \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "high_cost",
    "condition": "cost_exceeds",
    "threshold": "50",
    "required_approver_level": "lead",
    "exempt_levels": ["admin"]
  }'
```

Las reglas pueden especificar `exempt_levels` para permitir que ciertos usuarios eviten aprobación, y `applies_to_provider`/`applies_to_level` para acotar reglas.

</details>

Usa la interfaz web, la CLI o la API para decidir. Las respuestas por correo no autorizan ejecuciones. Crear o reactivar un worker y adquirir volúmenes en Vast.ai pasa por controles de gasto fuera de este flujo. Para diagnosticar webhooks, usa la prueba directa. La prueba externa de Replicate puede generar cargos y requiere `job.submit`, `hardware_info.cpu.cost_per_second` configurado y permiso para gastar sin aprobación.

Un reintento de worker (`POST /api/cloud/jobs/{job_id}/retry`) usa el planificador de workers. Un reintento de Replicate por la API de envío aplica las mismas reglas de aprobación que un envío nuevo. Consulta los [reintentos](../cloud/IDEMPOTENCY_AND_QUOTAS.md) antes de cambiar de clave.

### Cola de trabajos y concurrencia

El scheduler gestiona el uso justo de recursos. Consulta su [documentación dedicada](../../JOB_QUEUE.md) para detalles.

*   **Prioridad:** Admins > Leads > Researchers > Viewers.
*   **Concurrencia:** Se aplican límites globales y por usuario.
    *   Actualiza límites vía UI: **Job Queue → Scheduler → Limits** (solo admin)
    *   Actualiza límites vía API: `POST /api/queue/concurrency` con `{"max_concurrent": 10, "user_max_concurrent": 3}`

### Sondeo de estado de trabajos (sin webhooks)

Para entornos seguros donde los webhooks públicos no son posibles, SimpleTuner incluye un poller en background.

Agrega a `simpletuner-enterprise.yaml`:

```yaml
background:
  job_status_polling:
    enabled: true
    interval_seconds: 30
```

Este servicio consulta la API del proveedor cada 30s y actualiza la base de datos local, emitiendo eventos en tiempo real a la UI vía SSE.

### Rotación de API keys

Gestiona credenciales de proveedores de nube de forma segura. Consulta **API Cookbook** para scripts de rotación y detalles específicos en la [documentación de Cloud Training](../cloud/README.md).

---


## 4. API Cookbook

<details>
<summary>Ejemplos de configuración OIDC/LDAP</summary>

**Keycloak (OIDC):**
```bash
curl -X POST http://localhost:8001/api/auth/external/providers \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "keycloak",
    "provider_type": "oidc",
    "enabled": true,
    "config": {
      "issuer": "https://keycloak.example.com/realms/ml-training",
      "client_id": "simpletuner",
      "client_secret": "your-client-secret",
      "scopes": ["openid", "email", "profile", "roles"],
      "roles_claim": "realm_access.roles"
    }
  }'
```

**LDAP / Active Directory:**
```bash
curl -X POST http://localhost:8001/api/auth/external/providers \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "corporate-ad",
    "provider_type": "ldap",
    "enabled": true,
    "level_mapping": {
      "CN=ML-Admins,OU=Groups,DC=corp,DC=com": ["admin"]
    },
    "config": {
      "server": "ldaps://ldap.corp.com:636",
      "base_dn": "DC=corp,DC=com",
      "bind_dn": "CN=svc-simpletuner,OU=Service Accounts,DC=corp,DC=com",
      "bind_password": "service-account-password",
      "user_search_filter": "(sAMAccountName={username})",
      "use_ssl": true
    }
  }'
```

</details>

<details>
<summary>Ejemplos de administración de usuarios</summary>

**Crear un Researcher:**
```bash
curl -X POST http://localhost:8001/api/users \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "email": "researcher@company.com",
    "username": "jsmith",
    "password": "secure_password_123",
    "level_names": ["researcher"]
  }'
```

**Conceder permiso personalizado:**
```bash
curl -X POST http://localhost:8001/api/users/123/permissions \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"permission_name": "admin.approve", "granted": true}'
```

</details>

<details>
<summary>Gestión de credenciales</summary>

SimpleTuner incluye gestión del ciclo de vida de credenciales para rastrear, rotar y auditar credenciales de API.

**Resolución de credenciales:** Al enviar trabajos, SimpleTuner revisa primero credenciales por usuario y luego hace fallback a credenciales globales (variables de entorno).

| Escenario | Por usuario | Global | Comportamiento |
|----------|------------|--------|----------------|
| **Clave org compartida** | ❌ | ✅ | Todos los usuarios comparten la API key de la org |
| **BYOK** | ✅ | ❌ | Cada usuario proporciona su propia key |
| **Híbrido** | Algunos | ✅ | Usuarios con key usan la suya, otros usan la global |

**Rotación:** Navega a **Administration → Manage Users → Users** → usuario → **Cloud Provider Credentials** → **Rotate**. Credenciales obsoletas (>90 días) muestran un badge de advertencia.

</details>

#### Orquestación externa {#external-orchestration-airflow}

<details>
<summary>Ejemplo de Airflow</summary>

```python
def submit_and_wait(job_config, provider="replicate", **context):
    resp = requests.post(
        "http://localhost:8001/api/cloud/jobs/submit",
        params={"provider": provider},
        json={**job_config, "idempotency_key": context["run_id"]},
        headers={"X-API-Key": TOKEN}
    )
    resp.raise_for_status()
    result = resp.json()
    if not result["success"]:
        raise RuntimeError(result["error"])
    if result["status"] == "pending_approval":
        return result
    job_id = result["job_id"]

    while True:
        status = requests.get(f"http://localhost:8001/api/cloud/jobs/{job_id}", headers={"X-API-Key": TOKEN})
        status.raise_for_status()
        state = status.json()["job"]["status"]
        if state in ("completed", "failed", "cancelled"):
            return status.json()
        time.sleep(30)
```

</details>

---


## 5. Troubleshooting

**Fallos de health check**
*   `503 Service Unavailable`: Revisa conectividad de base de datos.
*   `Degraded`: Normalmente significa que un componente opcional (como la API de un proveedor cloud) es inalcanzable o no está configurado.

**Problemas de autenticación**
*   **OIDC Redirect Loop:** Verifica que `issuer_url` coincida exactamente con lo que espera el proveedor (¡los trailing slashes importan!).
*   **Bypass de auth interno:** Revisa logs del servidor por "Auth bypassed for IP..." para confirmar que el balanceador pasa el `X-Real-IP` correcto.

**Actualizaciones de trabajos estancadas**
*   Si los webhooks están bloqueados, asegúrate de habilitar **Job Status Polling** en `simpletuner-enterprise.yaml`.
*   Revisa `GET /api/cloud/metrics/prometheus` para `simpletuner_jobs_active` y ver si el estado interno cree que hay trabajos en ejecución.

**Métricas faltantes**
*   Asegúrate de que tu scraper de Prometheus esté configurado para `/api/cloud/metrics/prometheus` y no solo `/metrics`.

---


## 6. Organizaciones y cuotas de equipo

SimpleTuner soporta organizaciones jerárquicas y equipos con enforcement de cuotas por techo.

### Jerarquía

```
Organization (quota ceiling)
    └── Team (quota ceiling, bounded by org)
         └── User (limit, bounded by team and org)
```

### Modelo de techo

Para cada tipo de cuota se usa primero el límite del usuario, después el del rol aplicable de mayor prioridad y por último el global. Los topes de organización y equipo se aplican a **cada miembro** entre todos los proveedores. Todos los bloqueos se mantienen. Con un aviso a los 10 USD y bloqueos de equipo a los 20 y 80 USD, se avisa a los 10 y se impide superar los 20. Fijar un tope de equipo superior al de la organización devuelve HTTP 400. Solo la organización puede configurar `local_gpus`, un total compartido con acción `block`.

Replicate y Vast.ai tienen cada uno un presupuesto en USD compartido por todos los usuarios para las últimas 24 horas, 7 días o 30 días. Se incluyen las reservas al admitir trabajo. Replicate usa la duración media de los trabajos completados con el mismo perfil en los últimos 90 días o un minuto si no hay historial. Los alquileres reservan un minuto. El gráfico diario asigna los cargos de trabajos finalizados a la fecha de finalización UTC y reparte los intervalos medidos entre días. Las ejecuciones largas y los cargos tardíos pueden superar el presupuesto.

<details>
<summary>Ejemplos de API</summary>

**Crear organización:**
```bash
curl -X POST http://localhost:8001/api/orgs \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "ML Research", "slug": "ml-research"}'
```

**Configurar techo de cuota de org:**
```bash
curl -X POST http://localhost:8001/api/orgs/1/quotas \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"quota_type": "concurrent_jobs", "limit_value": 100, "action": "block"}'
```

**Crear equipo:**
```bash
curl -X POST http://localhost:8001/api/orgs/1/teams \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "NLP Team", "slug": "nlp"}'
```

**Agregar usuario al equipo:**
```bash
curl -X POST http://localhost:8001/api/orgs/1/teams/1/members \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"user_id": 123, "role": "member"}'
```

</details>

### Acciones de cuota y límite de costo

`warn` y `notify` permiten nuevos gastos. `block` los rechaza. El trabajo en curso continúa salvo que un administrador active por separado `cost_limit_stop_running` para un límite de proveedor con bloqueo. Detenerlo puede causar pérdida de progreso y el almacenamiento puede seguir generando cargos. Solo las cuotas admiten `require_approval`. Si una operación no puede solicitar aprobación, superar esa cuota de gasto impide la compra.

Configura un canal y las preferencias de notificación. Cada 30 segundos aproximadamente, el servidor comprueba los umbrales del 80 % y el 100 %. Tras la entrega, el aviso solo se repite si el uso baja y vuelve a subir. Los administradores deben suscribirse. Las alertas del proveedor usan el gasto acumulado, por lo que una reserva puede bloquear la compra antes del aviso.

<details>
<summary>Configuración de límite de costo</summary>

Configura el límite de gastos compartido del proveedor en **Cloud → Replicate → Manage limit**, **Cloud → Vast.ai → Configuration** o mediante la API de configuración del proveedor.

```bash
curl -X PUT http://localhost:8001/api/cloud/providers/replicate/config \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "cost_limit_enabled": true,
    "cost_limit_amount": 500.00,
    "cost_limit_period": "monthly",
    "cost_limit_action": "block",
    "cost_limit_stop_running": false
  }'
```

Revisa estado: `GET /api/cloud/cost-limit/status?provider=replicate` / `GET /api/cloud/cost-limit/status?provider=vast`

</details>

---


## 7. Limitaciones

### Trabajos de workflow/pipeline (DAGs)

SimpleTuner no soporta dependencias entre trabajos ni flujos multi-paso donde la salida de un trabajo alimenta a otro. Cada trabajo en la nube es independiente.

**Enfoque recomendado:** Usa herramientas de orquestación externa como Airflow, Prefect o Dagster para encadenar trabajos vía la REST API. Consulta el [ejemplo de Airflow](#external-orchestration-airflow) en el API Cookbook.

### Reanudar ejecuciones de entrenamiento

Para un trabajo en un worker gestionado, [solicita un checkpoint duradero](../../api/TUTORIAL.md#request-a-durable-worker-checkpoint) antes de una parada programada. Espera la confirmación de guardado y comprueba que el worker de reemplazo pueda leer el checkpoint completo. Configura `resume_from_checkpoint` con su URI e inicia el reemplazo con el mismo modelo, la misma configuración de datos y la misma topología de entrenamiento. Si el trabajo ya se interrumpió, usa un checkpoint completo guardado antes de la interrupción.

Los envíos directos a Replicate son trabajos independientes. Si se interrumpe una ejecución, envía un nuevo trabajo con una configuración de entrenamiento compatible y un checkpoint completo accesible para la nueva ejecución. La conmutación por error y la restauración automática requieren orquestación adicional.

<details>
<summary>Referencia de features UI</summary>

| Feature | Ubicación UI | API |
|---------|-------------|-----|
| Organizations & Teams | Administration → Manage Users → Orgs | `/api/orgs` |
| Quotas | Administration → Quotas | `/api/quotas`, `/api/orgs/{id}/quotas`, `/api/orgs/{id}/teams/{team_id}/quotas` |
| OIDC/LDAP | Administration → Manage Users → Auth Providers | `/api/auth/external/providers` |
| Users | Administration → Manage Users → Users | `/api/users` |
| Audit Logs | Sidebar → Audit Log | `/api/audit` |
| Queue | Job Queue → Scheduler → Limits | `/api/queue/concurrency` |
| Approvals | Job Queue → Approvals | `/api/approvals/requests` |

La sección Administration es visible cuando no hay auth configurado (modo single-user) o el usuario tiene privilegios admin.

</details>

<details>
<summary>Flujo de onboarding empresarial</summary>

El panel Admin incluye un onboarding guiado que ayuda a configurar autenticación, organizaciones, equipos, cuotas y credenciales en orden.

| Paso | Feature |
|------|---------|
| 1 | Authentication (OIDC/LDAP) |
| 2 | Organization |
| 3 | Teams |
| 4 | Quotas |
| 5 | Credentials |

Cada paso puede completarse u omitirse. El estado persiste en localStorage del navegador.

</details>

---


## 8. Sistema de notificaciones

SimpleTuner incluye un sistema de notificaciones multicanal para estado de trabajos, aprobaciones, cuotas y eventos del sistema.

| Canal | Caso de uso |
|---------|----------|
| **Email** | Solicitudes de aprobación, finalización de trabajos (SMTP) |
| **Webhook** | Integración CI/CD (JSON + firmas HMAC) |
| **Slack** | Notificaciones de equipo (webhooks entrantes) |

Configura vía **Administration → Notifications** o API.

<details>
<summary>Tipos de eventos</summary>

| Categoría | Eventos |
|----------|--------|
| Approval | `approval.required`, `approval.granted`, `approval.rejected`, `approval.expired` |
| Job | `job.submitted`, `job.started`, `job.completed`, `job.failed`, `job.cancelled` |
| Quota | `quota.warning`, `quota.exceeded`, `cost.warning`, `cost.exceeded` |
| System | `system.provider_error`, `system.provider_degraded`, `system.webhook_failure` |
| Auth | `auth.login_failure`, `auth.new_device` |

</details>

<details>
<summary>Ejemplos de configuración de canal</summary>

**Email:**
```bash
curl -X POST http://localhost:8001/api/cloud/notifications/channels \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "channel_type": "email",
    "name": "Primary Email",
    "smtp_host": "smtp.gmail.com",
    "smtp_port": 587,
    "smtp_use_tls": true
  }'
```

**Slack:**
```bash
curl -X POST http://localhost:8001/api/cloud/notifications/channels \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "channel_type": "slack",
    "name": "Training Alerts",
    "webhook_url": "https://hooks.slack.com/services/T00/B00/xxxx"
  }'
```

**Webhook:** payloads firmados con HMAC-SHA256 (header `X-SimpleTuner-Signature`).

</details>

---


## 9. Reglas de recursos

Las reglas de recursos proporcionan control de acceso granular para configs, tipos de hardware y rutas de salida usando patrones glob.

| Tipo | Patrón de ejemplo |
|------|-------------------|
| `config` | `team-x-*`, `production-*` |
| `hardware` | `gpu-a100*`, `*-80gb` |
| `provider` | `replicate`, `runpod` |

Las reglas usan acciones **allow/deny** con lógica de "más permisivo gana". Configura vía **Administration → Manage Users → Rules**.

<details>
<summary>Ejemplos de reglas</summary>

**Aislamiento de equipo:** Researchers solo pueden usar configs que empiezan con "team-x-"
```
Level: researcher
Rules:
  - config: "team-x-*" → allow
  - config: "*" → deny
```

**Restricciones de hardware:** Researchers limitados a T4/V100, leads pueden usar cualquier hardware
```
Level: researcher → hardware: "gpu-t4*" allow, "gpu-v100*" allow
Level: lead → hardware: "*" allow
```

</details>

---


## 10. Matriz de permisos

<details>
<summary>Matriz completa de permisos</summary>

### Permisos de trabajos

| Permiso | Viewer | Researcher | Lead | Admin |
|------------|:------:|:----------:|:----:|:-----:|
| `job.submit` | | ✓ | ✓ | ✓ |
| `job.view.own` | ✓ | ✓ | ✓ | ✓ |
| `job.view.all` | | | ✓ | ✓ |
| `job.cancel.own` | | ✓ | ✓ | ✓ |
| `job.cancel.all` | | | | ✓ |
| `job.priority.high` | | | ✓ | ✓ |
| `job.bypass.queue` | | | | ✓ |
| `job.bypass.approval` | | | | ✓ |

### Permisos de config

| Permiso | Viewer | Researcher | Lead | Admin |
|------------|:------:|:----------:|:----:|:-----:|
| `config.view` | ✓ | ✓ | ✓ | ✓ |
| `config.create` | | ✓ | ✓ | ✓ |
| `config.edit.own` | | ✓ | ✓ | ✓ |
| `config.edit.all` | | | | ✓ |

### Permisos de admin

| Permiso | Viewer | Researcher | Lead | Admin |
|------------|:------:|:----------:|:----:|:-----:|
| `admin.users` | | | | ✓ |
| `admin.approve` | | | ✓ | ✓ |
| `admin.audit` | | | ✓ | ✓ |
| `admin.config` | | | | ✓ |
| `queue.approve` | | | ✓ | ✓ |
| `queue.manage` | | | | ✓ |

### Permisos de org/equipo

| Permiso | Viewer | Researcher | Lead | Admin |
|------------|:------:|:----------:|:----:|:-----:|
| `org.view` | | | ✓ | ✓ |
| `org.create` | | | | ✓ |
| `team.view` | | | ✓ | ✓ |
| `team.create` | | | ✓ | ✓ |
| `team.manage.members` | | | ✓ | ✓ |

</details>

**Overrides de permisos:** Usuarios individuales pueden tener permisos otorgados o denegados vía **Administration → Manage Users → Users → Permission Overrides**.
