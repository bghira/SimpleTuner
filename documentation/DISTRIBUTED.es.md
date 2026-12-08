# Entrenamiento distribuido (multi-nodo)

Este documento contiene notas* sobre cómo configurar un clúster 4-way de 8xH100 para usar con SimpleTuner.

> *Esta guía no contiene instrucciones completas de instalación de extremo a extremo. En su lugar, sirven como consideraciones al seguir el documento [INSTALL](INSTALL.md) o una de las [guías de quickstart](QUICKSTART.md).

## Backend de almacenamiento

DDP multinodo también puede guardar checkpoints en discos locales. El rango 0 reúne los archivos de cada rango y publica el checkpoint completo en su `output_dir`. Antes de reanudar con la misma topología, copia todo ese directorio de checkpoint al `output_dir` de cada nodo. Los checkpoints fragmentados de FSDP y DeepSpeed requieren almacenamiento compartido.

Cuando los latentes del VAE se precalculan, todos los ranks deben poder leer el `cache_dir_vae` de cada dataset. Por defecto se guarda dentro de `output_dir`. Si usas una ruta personalizada, emplea almacenamiento compartido como NFS o un backend de caché compartido como S3 configurado mediante `image_embeds`. Con `vae_cache_ondemand`, cada rank codifica durante el entrenamiento los latentes que necesita.

Los embeddings de texto y de imágenes de condicionamiento precalculados también necesitan almacenamiento legible por todos los ranks cuando se habilitan sus cachés.


### Ejemplo NFS en Ubuntu

Un ejemplo básico de almacenamiento para comenzar.

#### En el nodo "master" que escribirá los checkpoints

**1. Instalar paquetes de servidor NFS**

```bash
sudo apt update
sudo apt install nfs-kernel-server
```

**2. Configurar el export de NFS**

Edita el archivo de exports de NFS para compartir el directorio:

```bash
sudo nano /etc/exports
```

Agrega la siguiente línea al final del archivo (reemplaza `slave_ip` con la IP real de tu máquina slave):

```
~/simpletuner/output slave_ip(rw,sync,no_subtree_check)
```

*Si quieres permitir múltiples slaves o toda una subred, puedes usar:*

```
~/simpletuner/output subnet_ip/24(rw,sync,no_subtree_check)
```

**3. Exportar el directorio compartido**

```bash
sudo exportfs -a
```

**4. Reiniciar el servidor NFS**

```bash
sudo systemctl restart nfs-kernel-server
```

**5. Verificar el estado del servidor NFS**

```bash
sudo systemctl status nfs-kernel-server
```

---

#### En los nodos slave que envían el optimizador y otros estados

**1. Instalar paquetes de cliente NFS**

```bash
sudo apt update
sudo apt install nfs-common
```

**2. Crear el directorio de montaje**

Asegúrate de que el directorio existe (ya debería existir según tu configuración):

```bash
sudo mkdir -p ~/simpletuner/output
```

*Nota:* Si el directorio contiene datos, haz un respaldo, ya que montar ocultará los contenidos existentes.

**3. Montar el share NFS**

Monta el directorio compartido del master en el directorio local del slave (reemplaza `master_ip` con la IP del master):

```bash
sudo mount master_ip:~/simpletuner/output ~/simpletuner/output
```

**4. Verificar el montaje**

Comprueba que el montaje sea exitoso:

```bash
mount | grep ~/simpletuner/output
```

**5. Probar acceso de escritura**

Crea un archivo de prueba para asegurar que tienes permisos de escritura:

```bash
touch ~/simpletuner/output/test_file_from_slave.txt
```

Luego, revisa en la máquina master si el archivo aparece en `~/simpletuner/output`.

**6. Hacer persistente el montaje**

Para asegurar que el montaje persista entre reinicios, agrégalo al archivo `/etc/fstab`:

```bash
sudo nano /etc/fstab
```

Agrega la siguiente línea al final:

```
master_ip:~/simpletuner/output ~/simpletuner/output nfs defaults 0 0
```

---

#### **Consideraciones adicionales:**

- **Permisos de usuario:** Asegúrate de que el usuario `ubuntu` tenga el mismo UID y GID en ambas máquinas para que los permisos de archivos sean consistentes. Puedes comprobar UIDs con `id ubuntu`.

- **Ajustes de firewall:** Si tienes un firewall habilitado, asegúrate de permitir tráfico NFS. En la máquina master:

  ```bash
  sudo ufw allow from slave_ip to any port nfs
  ```

- **Sincronizar relojes:** Es buena práctica tener los relojes de ambos sistemas sincronizados, especialmente en setups distribuidos. Usa `ntp` o `systemd-timesyncd`.

- **Probar checkpoints de DeepSpeed:** Ejecuta un trabajo pequeño de DeepSpeed para confirmar que los checkpoints se escriben correctamente en el directorio del master.


## Configuración del dataloader

Los datasets muy grandes pueden ser un desafío para gestionar eficientemente. SimpleTuner fragmentará automáticamente los datasets entre nodos y distribuirá el preprocesamiento en cada GPU disponible del clúster, mientras usa colas asíncronas e hilos para mantener el throughput.

### Tamaño de dataset para entrenamiento multi-GPU

Al entrenar con múltiples GPUs o nodos, tu dataset debe contener suficientes muestras para satisfacer el **tamaño efectivo de batch**:

```
effective_batch_size = train_batch_size × num_gpus × gradient_accumulation_steps
```

**Cálculos de ejemplo:**

| Configuración | Cálculo | Tamaño efectivo de batch |
|--------------|---------|--------------------------|
| 1 nodo, 8 GPUs, batch_size=4, grad_accum=1 | 4 × 8 × 1 | 32 muestras |
| 2 nodos, 16 GPUs, batch_size=8, grad_accum=2 | 8 × 16 × 2 | 256 muestras |
| 4 nodos, 32 GPUs, batch_size=8, grad_accum=1 | 8 × 32 × 1 | 256 muestras |

Cada bucket de relación de aspecto en tu dataset debe contener al menos ese número de muestras (considerando `repeats`) o el entrenamiento fallará con un mensaje de error detallado.

#### Soluciones para datasets pequeños

Si tu dataset es más pequeño que el tamaño efectivo de batch:

1. **Reduce el batch size** - Baja `train_batch_size` para reducir requerimientos de memoria
2. **Reduce el número de GPUs** - Entrena con menos GPUs (aunque esto ralentiza el entrenamiento)
3. **Aumenta repeats** - Configura `repeats` en tu [configuración de dataloader](DATALOADER.md#repeats)
4. **Habilita sobresuscripción automática** - Usa `--allow_dataset_oversubscription` para ajustar repeats automáticamente

El flag `--allow_dataset_oversubscription` (documentado en [OPTIONS.md](OPTIONS.md#--allow_dataset_oversubscription)) calculará y aplicará automáticamente los repeats mínimos requeridos para tu configuración, haciéndolo ideal para prototipos o experimentos con datasets pequeños.

En el entrenamiento solo con audio, cada grupo de duración también se reparte entre los ranks de paralelismo de datos. Los ranks de paralelismo de contexto de una misma réplica comparten su parte. Si la preparación del VAE elimina muestras del índice, los ranks vuelven a repartirse las muestras guardadas antes de entrenar.

En una captura Parquet indexada de Webshart con muestreo nativo, cada rank abre una vista de membresía preparada y lee lotes de referencias. La geometría de los recortes compatibles se guarda en disco por shard. Mantén esta caché en almacenamiento accesible para los ranks que la abren y conserva los objetos de origen y el manifiesto. Para reanudar desde un checkpoint, usa las mismas reglas del dataset, semilla, política de muestreo, número de ranks, tamaños de lote y parámetros de acumulación. La precarga almacena lotes temporalmente y el checkpoint guarda cuáles consumió el entrenamiento.

Con `shard_local` en orden secuencial, los ranks de paralelismo de datos recorren las mismas ventanas y cada rank recibe su parte del lote. El muestreador nativo arrastra los buckets de aspecto incompletos a la siguiente ventana. Al reanudar, se abre la ventana guardada y se continúa desde el último lote consumido.

### Escaneo/descubrimiento lento de imágenes

El backend **discovery** actualmente restringe la recolección de datos de buckets de aspecto a un solo nodo. Esto puede tomar un tiempo **extremadamente** largo con datasets muy grandes, ya que cada imagen debe leerse desde el almacenamiento para obtener su geometría.

Para evitar este problema, debe usarse el [metadata_backend parquet](DATALOADER.md#parquet-caption-strategy-json-lines-datasets), permitiéndote preprocesar tus datos de cualquier forma accesible para ti. Como se describe en la sección enlazada, la tabla parquet contiene las columnas `filename`, `width`, `height` y `caption` para ayudar a ordenar rápidamente y de forma eficiente los datos en sus buckets correspondientes.


### Ajuste de caché y arranque de Webshart { #webshart-cache-and-startup }

Mantén una caché persistente en el SSD o NVMe local de cada worker. Guarda ahí el catálogo de Webshart, los metadatos de los textos, la geometría y los shards descargados. Los ranks de un host pueden compartir el directorio de cada dataset si reutilizan los mismos shards físicos. Guarda los checkpoints en el almacenamiento compartido del trabajo distribuido. En H200 se usaron ventanas secuenciales compartidas para DataComp y shards exclusivos por rank para ciertos datasets. En el host L40S se usaron ventanas secuenciales compartidas para la mayoría de los datasets, incluidos los pares de edición.

#### Cargar bajo demanda un dataset indexado

Instala la misma versión de Webshart en cada worker. Parte de un índice con las dimensiones y los textos de las imágenes. En TAR, `source` apunta a los shards de imágenes y `metadata` a su índice Webshart. Para Parquet con imágenes embebidas, usa `"format": "parquet"` y apunta `source` al dataset del Hub o al prefijo S3. Indica `webshart.manifest` si la captura tiene un manifiesto aparte y configura `webshart.columns` si los nombres de las columnas son distintos. Configura las credenciales en cada worker, por ejemplo `HF_TOKEN` para fuentes con acceso restringido del Hub o `AWS_PROFILE` para un endpoint S3. Consulta la [referencia del dataloader](DATALOADER.md#webshart-datasets) para ver las opciones de origen.

Define `WEBSHART_CACHE_ROOT` en el entorno de cada worker con la ruta del disco local, por ejemplo `/mnt/nvme/webshart`. Este `multidatabackend.json` usa TAR del Hub con metadatos en un índice separado. Sustituye los IDs de los repositorios y dimensiona la caché según tus shards. Usa `webshart.caption_key` para seleccionar un campo concreto, por ejemplo `json_label` para prompts estructurados.

```json
[
  {
    "id": "training-images",
    "type": "webshart",
    "dataset_type": "image",
    "source": "your-org/image-shards",
    "metadata": "your-org/image-shard-index",
    "metadata_backend": "webshart",
    "caption_strategy": "webshart",
    "resolution": 512,
    "resolution_type": "pixel_area",
    "crop": false,
    "vae_cache_disable": true,
    "text_embeds": "online-text",
    "webshart": {
      "format": "tar",
      "cache_dir": "{env:WEBSHART_CACHE_ROOT}/training-images",
      "sampling_policy": "shard_local",
      "sampling_order": "sequential",
      "shard_cache_gb": 128,
      "parallel_downloads": 4
    }
  },
  {
    "id": "online-text",
    "type": "local",
    "dataset_type": "text_embeds",
    "default": true,
    "cache_dir": "{env:WEBSHART_CACHE_ROOT}/online-text",
    "text_cache_encode_only": true
  }
]
```

En la configuración del entrenador, usa un `max_train_steps` positivo y `data_backend_sampling: "uniform"` para que un dataset de imágenes compatible pueda empezar sin caché y preparar una ventana de shards cada vez. El backend de texto del ejemplo codifica solo los lotes seleccionados. En modelos latentes, `vae_cache_disable` hace lo mismo para la codificación VAE. Los modelos en espacio de píxeles trabajan directamente sobre los píxeles. La codificación en línea reduce el trabajo previo y el espacio para artefactos a cambio de cómputo y memoria durante el entrenamiento.

Busca `Preparing Webshart geometry as training opens shard windows` en el registro de arranque. El entrenador abre el catálogo y lee los metadatos de las ventanas por las que pasa. Las opciones que requieren una vista completa, como la ponderación automática, la validación basada en el dataset o ciertos datasets emparejados, usan preparación indexada. Se puede reutilizar un índice preparado compatible. Mantén activada la detección de relaciones de aspecto durante el arranque en frío. Al reanudar, conserva la revisión de origen, el muestreo, la distribución de los ranks y los tamaños de lote. Deja `max_num_samples` sin configurar para preparar por ventanas. Para validar sin una vista completa del dataset, usa `validation_prompt_library` en lugar de `validation_using_datasets`. Con un recuento de filas físicas en el catálogo, las épocas estrictas también admiten ventanas. Consulta las [reglas de muestreo](DATALOADER.es.md#webshart-datasets).

#### Dimensionar por separado la caché de disco y la precarga

1. **Estima la demanda por host.** Obtén del manifiesto o del listado de objetos los tamaños comprimidos de los shards. Con `shard_local` y orden secuencial, los ranks leen partes de las mismas ventanas. Con `rank_shard_local`, cuenta la unión de los shards asignados a los ranks de datos del host. Esta política requiere al menos un shard por rank de datos. Empieza con un directorio compartido por host. Si usas `{global_rank}` u órdenes de shards independientes por rank, dimensiona cada caché y cuenta las descargas duplicadas.
2. **Dimensiona según la reutilización.** Si cabe el inventario asignado, mantenlo en caché. Photo Aesthetics ocupaba entre 87 y 95 GiB por host H200, así que se asignaron 96 GiB para alojarlo. Si el dataset es mayor, calcula los shards distintos que necesitan la ventana activa, los buckets de aspecto pendientes y la ventana siguiente. Divide el total de bytes entre `1024^3` para obtener GiB. Suma los límites de los distintos directorios del nodo. Reserva espacio extra para shards bloqueados, descargas temporales, catálogo, geometría, copias Parquet reempaquetadas y checkpoints si comparten disco.
3. **Limita la precarga.** `SIMPLETUNER_WEBSHART_PREFILL_GIB` limita, en el entorno del worker, la precarga especulativa de cada dataset Webshart por separado de `webshart.shard_cache_gb`. La ventana activa aún puede precargarse si cabe, incluso con un presupuesto de `0`. En el L40S, los tres TAR más grandes de DALL·E sumaban unos 28,2 GiB. Un límite de 29 GiB cubrió los shards activos, pendientes y próximos en una caché de 128 GiB. Usa tus propias mediciones para elegir los valores. Ajusta `parallel_downloads` o `SIMPLETUNER_WEBSHART_PREFILL_DOWNLOADS`, que solo controla las descargas en segundo plano, para que los shards lleguen a tiempo. Las descargas concurrentes pueden competir con las lecturas activas y ocupar más espacio temporal. El límite en bytes requiere una versión de Webshart compatible con `sequential_prefill(max_bytes=...)`.
4. **Compara las lecturas en frío y en caliente.** Mide el crecimiento o las expulsiones de la caché por dataset, los bytes remotos y el tiempo de lote del rank más lento. Usa `SIMPLETUNER_LOG_LEVEL=DEBUG` para registrar el número de shards, la espera para adquirirlos y los tiempos de lectura de imágenes. El tamaño en disco omite el tráfico directo por rangos. Si se siguen descargando los mismos shards, reduce la cantidad de shards por lote o la precarga especulativa antes de ampliar la caché. En ambos entrenamientos, aplicar solo a LAION un recorte cuadrado centrado de 512 px redujo los lotes observados a un shard. Úsalo cuando sea aceptable perder el encuadre original.

La caché de shards completos reduce las lecturas remotas repetidas cuando los lotes los reutilizan. Cada fallo en frío cuesta una descarga completa y espacio local. Configura `shard_cache_gb: 0` para leer rangos indexados si la reutilización es baja o los shards son demasiado grandes. Los lotes dispersos de Parquet pueden usar lecturas por rango aun con la caché de shards activa. Para ajustar una sola caché al reanudar, configura `SIMPLETUNER_WEBSHART_SHARD_CACHE_GIB='{"training-images": 96}'` en el entorno del worker con el ID real del dataset. El límite cambia y el checkpoint del muestreador se conserva. Los cambios de recorte o de política de muestreo alteran la distribución del dataset y deben probarse en un entrenamiento nuevo.

### Espacio de almacenamiento

Los datasets enormes, especialmente al usar el encoder de texto T5-XXL, consumirán cantidades enormes de espacio para los datos originales, los image embeds y los text embeds.

#### Almacenamiento en la nube

Usando un proveedor como Cloudflare R2, se pueden generar datasets extremadamente grandes con costos de almacenamiento muy bajos.

Consulta la [guía de configuración del dataloader](DATALOADER.md#local-cache-with-cloud-dataset) para un ejemplo de cómo configurar el tipo `aws` en `multidatabackend.json`

- Los datos de imagen pueden almacenarse localmente o vía S3
  - Si las imágenes están en S3, la velocidad de preprocesamiento se reduce según el ancho de banda de red
  - Si las imágenes se almacenan localmente, esto no aprovecha el throughput de NVMe durante el **entrenamiento**
- Los image embeds y text embeds pueden almacenarse por separado en almacenamiento local o en la nube
  - Colocar embeds en almacenamiento en la nube reduce muy poco la tasa de entrenamiento, ya que se obtienen en paralelo

Idealmente, todas las imágenes y todos los embeds se mantienen simplemente en un bucket de almacenamiento en la nube. Esto simplifica enormemente el riesgo de problemas durante el preprocesamiento y la reanudación del entrenamiento.

#### Codificación VAE bajo demanda

Para datasets grandes donde almacenar latentes VAE cacheados es impráctico por restricciones de almacenamiento o acceso lento a almacenamiento compartido, puedes usar `--vae_cache_disable`. Esto desactiva la caché VAE por completo, forzando al VAE a codificar imágenes al vuelo durante el entrenamiento.

Esto aumenta la carga de cómputo de GPU pero reduce significativamente los requisitos de almacenamiento y el I/O de red para latentes cacheados.

#### Preservar cachés de escaneo del filesystem

Si tus datasets son tan grandes que escanear imágenes nuevas se convierte en un cuello de botella, agregar `preserve_data_backend_cache=true` a cada entrada de configuración del dataloader evitará que el backend se escanee buscando nuevas imágenes.

**Nota** que entonces deberías usar el tipo de backend `image_embeds` ([más información aquí](DATALOADER.md#local-cache-with-cloud-dataset)) para permitir que estas listas de caché vivan por separado en caso de que tu trabajo de preprocesamiento se interrumpa. Esto evitará que la **lista de imágenes** se vuelva a escanear al inicio.

#### Compresión de datos

La compresión de datos debe habilitarse añadiendo lo siguiente a `config.json`:

```json
{
    ...
    "--compress_disk_cache": true,
    ...
}
```

Esto usará gzip en línea para reducir la cantidad de espacio en disco redundante consumido por los text embeds e image embeds bastante grandes.

## Configurar vía 🤗 Accelerate

Al usar `accelerate config` (`~/.cache/huggingface/accelerate/default_config.yaml`) para desplegar SimpleTuner, estas opciones tendrán prioridad sobre el contenido de `config/config.env`

Un ejemplo de default_config de Accelerate que no incluye DeepSpeed:

```yaml
# this should be updated on EACH node.
machine_rank: 0
# Everything below here is the same on EACH node.
compute_environment: LOCAL_MACHINE
debug: false
distributed_type: MULTI_GPU
downcast_bf16: 'no'
dynamo_config:
  dynamo_backend: NO
enable_cpu_affinity: false
main_process_ip: 10.0.0.100
main_process_port: 8080
main_training_function: main
mixed_precision: bf16
num_machines: 4
num_processes: 32
rdzv_backend: static
same_network: false
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
```

### DeepSpeed

Este documento no entra en tanto detalle como la [página dedicada](DEEPSPEED.md).

Al optimizar el entrenamiento con DeepSpeed para multi-nodo, usar el nivel ZeRO más bajo posible es **esencial**.

Por ejemplo, una GPU NVIDIA de 80G puede entrenar Flux con ZeRO nivel 1 offload, minimizando sustancialmente el overhead.

Agregando las siguientes líneas

```yaml
# Update this from MULTI_GPU to DEEPSPEED
distributed_type: DEEPSPEED
deepspeed_config:
  deepspeed_multinode_launcher: standard
  gradient_accumulation_steps: 1
  gradient_clipping: 0.01
  zero3_init_flag: false
  zero_stage: 1
```

### Optimización con torch compile

Para rendimiento extra (con el inconveniente de problemas de compatibilidad) puedes habilitar torch compile agregando las siguientes líneas en el yaml de cada nodo:

```yaml
dynamo_config:
  # Update this from NO to INDUCTOR
  dynamo_backend: INDUCTOR
  dynamo_mode: max-autotune
  dynamo_use_dynamic: false
  dynamo_use_fullgraph: false
```

## Rendimiento esperado

- 4 nodos H100 SXM5 conectados vía red local
- 1TB de memoria por nodo
- Caché de entrenamiento transmitida desde backend de datos compartido compatible con S3 (Cloudflare R2) en la misma región
- Batch size de **8** por acelerador, y **sin** pasos de acumulación de gradiente
  - El tamaño efectivo total de batch es **256**
- Resolución a 1024px con data bucketing habilitado
- **Velocidad**: 15 segundos por paso con datos 1024x1024 al entrenar Flux.1-dev (12B) full-rank

Batch sizes más bajos, menor resolución, y habilitar torch compile pueden llevar la velocidad a **iteraciones por segundo**:

- Reducir resolución a 512px y deshabilitar data bucketing (solo recortes cuadrados)
- Cambiar DeepSpeed de AdamW a optimizador Lion fused
- Habilitar torch compile con max-autotune
- **Velocidad**: 2 iteraciones por segundo

## Monitoreo de salud de GPU

SimpleTuner incluye monitoreo automático de salud de GPU para detectar fallos de hardware tempranamente, lo cual es especialmente importante en entrenamiento distribuido donde un fallo de una sola GPU puede desperdiciar tiempo de cómputo y dinero en todo el clúster.

### Circuit Breaker de GPU

El **circuit breaker de GPU** está siempre habilitado y monitorea:

- **Errores ECC** - Detecta errores de memoria incorregibles (importante para GPUs A100/H100)
- **Temperatura** - Alerta al acercarse al umbral de apagado térmico
- **Throttling** - Detecta ralentización de hardware por problemas térmicos o de potencia
- **Errores CUDA** - Captura errores de runtime durante el entrenamiento

Cuando se detecta un fallo de GPU:

1. Se emite un webhook `gpu.fault` (si los webhooks están configurados)
2. El circuito se abre para prevenir más entrenamiento en hardware defectuoso
3. El entrenamiento termina limpiamente para que los orquestadores puedan terminar la instancia

### Configuración de webhooks

Configura webhooks en tu `config.json` para recibir alertas de fallos de GPU:

```json
{
  "--webhook_config": "config/webhooks.json"
}
```

Ejemplo de `webhooks.json` para alertas de Discord:

```json
{
  "webhook_url": "https://discord.com/api/webhooks/...",
  "webhook_type": "discord"
}
```

### Consideraciones multi-nodo

En entrenamiento multi-nodo:

- Cada nodo ejecuta su propio monitor de salud de GPU
- Un fallo de GPU en cualquier nodo disparará un webhook desde ese nodo
- El trabajo de entrenamiento fallará en todos los nodos debido al fallo de comunicación distribuida
- Los orquestadores deben monitorear fallos desde cualquier nodo en el clúster

Ver [Infraestructura de resiliencia](experimental/cloud/RESILIENCE.es.md#gpu-circuit-breaker) para formato detallado del payload del webhook y acceso programático.

## Advertencias del entrenamiento distribuido

- Cada nodo debe tener el mismo número de aceleradores disponibles
- Solo LoRA/LyCORIS puede cuantizarse, por lo que el entrenamiento distribuido de modelos completos requiere DeepSpeed
- Esta es una operación de muy alto costo, y tamaños de batch altos pueden ralentizar más de lo deseado, requiriendo escalar el número de GPUs en el clúster. Debe considerarse un balance cuidadoso del presupuesto.
- (DeepSpeed) Las validaciones podrían necesitar deshabilitarse al entrenar con DeepSpeed ZeRO 3
- (DeepSpeed) El guardado de modelos termina creando copias fragmentadas extrañas cuando se guarda con ZeRO nivel 3, pero los niveles 1 y 2 funcionan como se espera
- (DeepSpeed) Se vuelve requerido usar optimizadores basados en CPU de DeepSpeed ya que gestiona el sharding y offload de los estados del optimizador.
