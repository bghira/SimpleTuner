# Docker para SimpleTuner

Esta configuración de Docker proporciona un entorno integral para ejecutar SimpleTuner en varias plataformas, incluyendo Runpod, Vast.ai y otros hosts compatibles con Docker. Está optimizada para facilidad de uso y robustez, integrando herramientas y librerías esenciales para proyectos de machine learning.

## Descargar y ejecutar la imagen publicada

Estos comandos descargan la imagen de CUDA 13.2 e inician la interfaz web en un equipo Linux x86-64 con acceso a la GPU NVIDIA desde Docker.

```bash
docker pull ghcr.io/bghira/simpletuner:5.2.0-cu132-vast.1
docker run --gpus all -p 127.0.0.1:8001:8001 ghcr.io/bghira/simpletuner:5.2.0-cu132-vast.1
```

Abre [la interfaz web](http://localhost:8001) en el equipo que ejecuta Docker. Consulta las etiquetas publicadas en [GitHub Container Registry](https://ghcr.io/bghira/simpletuner).

Elige **Development** al registrar un trabajador de Vast.ai o en **GPU Workers → Configure Worker → Storage → Image profile**. Comprueba la versión antes de confirmar. Reconstruir el contenedor borra los archivos fuera de los volúmenes montados. Si la instancia ya no existe, la selección se aplicará al próximo alquiler.

`ghcr.io/bghira/simpletuner-devel:5.2.0-cu132-vast.1` — Ambos repositorios ofrecen la misma imagen completa para esta primera etiqueta. Las versiones posteriores usan una imagen estándar más pequeña.

## Funcionalidades del contenedor

- Standard incluye el compilador CUDA para las extensiones de entrenamiento. Development añade Nsight Systems, Nsight Compute, CUDA-GDB y Compute Sanitizer.
- Git, Git LFS, FFmpeg, SSH y el compilador necesario para las extensiones CUDA.
- Python 3.12 y las mismas dependencias PyTorch para CUDA 13.2 que el extra CUDA del proyecto. La compilación instala el checkout actual.
- Las credenciales de Hugging Face y W&B se leen de las variables de entorno al ejecutar el contenedor.

## Primeros pasos

### Soporte de Windows OS vía WSL (Experimental)

La siguiente guía se probó en una distro WSL2 con Dockerengine instalado.


### 1. Construir el contenedor

Clona el repositorio y navega al directorio que contiene el Dockerfile. Construye la imagen de Docker usando:

```bash
docker build --platform linux/amd64 -t simpletuner .
docker build --platform linux/amd64 --build-arg IMAGE_VARIANT=devel -t simpletuner-devel .
```

### 2. Ejecutar el contenedor

Para ejecutar el contenedor con soporte GPU, ejecuta:

```bash
docker run --gpus all -it -p 22:22 -p 127.0.0.1:8001:8001 simpletuner
```

El contenedor inicia la WebUI en el puerto 8001. Abre `http://localhost:8001` en el host de Docker. El puerto 22 permite el acceso SSH si se ha configurado una clave pública.

### 3. Variables de entorno

Para facilitar la integración con herramientas externas, el contenedor soporta variables de entorno para tokens de Huggingface y WandB. Pásalas en tiempo de ejecución de la siguiente manera:

```bash
docker run --gpus all -e HF_TOKEN='your_token' -e WANDB_API_KEY='your_token' -it -p 22:22 -p 127.0.0.1:8001:8001 simpletuner
```

### 4. Volúmenes de datos

Para almacenamiento persistente y compartir datos entre el host y el contenedor, monta un volumen de datos:

```bash
docker run --gpus all -v /path/on/host:/workspace -it -p 22:22 -p 127.0.0.1:8001:8001 simpletuner
```

### 5. Acceso SSH

La imagen solo inicia SSH en modo servidor y si proporcionas una clave pública. Usa `SSH_PUBLIC_KEY` en Vast.ai o `PUBLIC_KEY` en Runpod. Para los comandos manuales, configura las credenciales en esa sesión cuando las necesites.

### 6. Usar SimpleTuner

SimpleTuner está preinstalado y listo para usar. Puedes ejecutar comandos de entrenamiento directamente:

```bash
simpletuner configure
simpletuner train
```

Para configuración y setup, consulta la [documentación de instalación](INSTALL.md) y las [guías de quickstart](QUICKSTART.md).

### Ejecutar la imagen como worker de GPU

Proporciona la URL del orquestador y la credencial del worker en el entorno del contenedor. El worker se ejecuta en primer plano sin iniciar la interfaz web ni SSH. Necesita acceso saliente al orquestador, pero no un puerto de entrada.

```bash
docker run --rm --gpus all --shm-size=16g \
  -e SIMPLETUNER_ORCHESTRATOR_URL \
  -e SIMPLETUNER_WORKER_TOKEN \
  simpletuner simpletuner worker
```

En Vast.ai, elige el modo Entrypoint y usa `simpletuner worker` como comando del contenedor. Los modos SSH y Jupyter reemplazan el punto de entrada de la imagen. En Runpod, usa el mismo comando en la plantilla del Pod.

Para alquilar almacenamiento en una máquina concreta, abre **GPU Workers → Configure Worker → Storage**. Vast.ai empieza a cobrar al confirmar. Para un trabajador gestionado, SimpleTuner guarda el volumen nuevo para la próxima instancia de reemplazo en esa máquina. También puedes seleccionar un volumen existente sin conectar. Reiniciar la instancia o reconstruir el contenedor conserva los montajes actuales. Quitar la selección mantiene el cobro. Elimina los volúmenes que ya no uses en **Vast.ai → Volumes**.

En la interfaz web, abre **Vast.ai → Volumes**, busca GPU en la máquina del volumen y activa **Store dataset copies and training caches on this volume** al desplegar el trabajador. Se usará la imagen 5.2.0. Al iniciar el entrenamiento, elige **Copy from this server** para transferir archivos locales. El trabajador usa la carpeta `simpletuner-data` de `/workspace` para las copias autorizadas y las rutas de caché local predeterminadas y relativas de los conjuntos de datos gestionados. Las rutas absolutas, el almacenamiento remoto y la configuración de salida se mantienen. El trabajador elimina las copias caducadas durante la limpieza. Las cachés persisten al borrar la instancia. Comprueba el espacio de ambos discos. Vast cobra el volumen por separado hasta que lo elimines.

Usa un host NVIDIA cuyo controlador sea compatible con CUDA 13.2. Prueba la imagen en la GPU de destino antes de adoptarla como opción predeterminada del proveedor.

## Configuración adicional

### Scripts y configuraciones personalizadas

Si deseas añadir scripts de inicio personalizados o modificar configuraciones, extiende el script de entrada (`docker-start.sh`) para ajustarlo a tus necesidades.

Si alguna capacidad no puede lograrse mediante esta configuración, por favor abre un issue.

### Docker Compose

El archivo `docker-compose.yml` del repositorio inicia la WebUI en el puerto 8001 y expone SSH en el puerto 2222 del host. Monta `./config`, `./datasets` y `./output` en `/workspace/simpletuner`. Ejecuta los comandos desde la raíz del repositorio.

```bash
docker compose up -d
docker compose exec simpletuner /bin/bash
```

> ⚠️ ¡Por favor, ten cuidado al manejar tus tokens de WandB y Hugging Face! Se recomienda no commitarlos ni siquiera a un repositorio privado para evitar filtraciones. Para casos de uso en producción, se recomienda almacenamiento de gestión de claves, pero está fuera del alcance de esta guía.
---

## Solución de problemas

### Desajuste de versión de CUDA

**Síntoma**: La aplicación no utiliza la GPU, o aparecen errores relacionados con librerías CUDA al intentar ejecutar tareas aceleradas por GPU.

**Causa**: Este problema puede ocurrir si la versión de CUDA instalada dentro del contenedor Docker no coincide con la versión del driver CUDA disponible en la máquina host.

**Solución**:
1. **Verifica la versión del driver CUDA en el host**: Determina la versión del driver CUDA instalado en la máquina host ejecutando:
   ```bash
   nvidia-smi
   ```
   Este comando mostrará la versión de CUDA en la parte superior derecha de la salida.

2. **Ajusta la versión de CUDA del contenedor**: Asegúrate de que la versión del toolkit CUDA en tu imagen Docker sea compatible con el driver CUDA del host. NVIDIA suele permitir compatibilidad hacia adelante, pero consulta la matriz de compatibilidad específica en el sitio de NVIDIA.

### Problemas de conexión SSH

**Síntoma**: No se puede conectar al contenedor vía SSH.

**Causa**: Configuración incorrecta de claves SSH o el servicio SSH no inicia correctamente.

**Solución**:
1. **Verifica la configuración SSH**: Asegúrate de que la clave pública SSH se haya agregado correctamente en `~/.ssh/authorized_keys` dentro del contenedor. También verifica que el servicio SSH esté en ejecución entrando al contenedor y ejecutando:
   ```bash
   service ssh status
   ```
2. **Puertos expuestos**: Confirma que el puerto SSH (22) esté expuesto y mapeado correctamente al iniciar el contenedor, como se muestra en las instrucciones de ejecución:
   ```bash
   docker run --gpus all -it -p 22:22 -p 127.0.0.1:8001:8001 simpletuner
   ```

### Consejos generales

- **Logs y salida**: Revisa los logs y la salida del contenedor para mensajes de error o advertencia que puedan aportar más contexto.
- **Documentación y foros**: Consulta la documentación de Docker y NVIDIA CUDA para consejos de troubleshooting más detallados. Foros de la comunidad y issue trackers relacionados con el software o dependencias específicas también pueden ser recursos valiosos.
