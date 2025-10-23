# 🚀 GPU Benchmark CLI

Herramienta ligera para medir el rendimiento de tu dispositivo (GPU o CPU) usando CuPy/NumPy y una salida bonita con Rich. Ideal para pruebas rápidas de throughput en multiplicación de matrices, operaciones vectoriales, ancho de banda de memoria, operaciones intensivas y FFT.

## 🔎 ¿Qué hace?

- Detecta si hay GPU disponible (usa CuPy). Si no, cae a modo CPU con NumPy.
- Ejecuta una batería de benchmarks:
	- Multiplicación de matrices (2048x2048) → GFLOPS
	- Operaciones vectoriales (50M elementos) → tiempo
	- Ancho de banda de memoria (1 GB) → GB/s
	- Operaciones computacionalmente intensivas (10M x 100) → tiempo
	- FFT (16M puntos) → tiempo
- Muestra información del sistema y resultados con tablas y paneles (biblioteca `rich`).

## 🧰 Requisitos

- Python (el `pyproject.toml` indica `>=3.13`, aunque el código es compatible con versiones modernas de Python 3.10+ en la mayoría de los casos).
- CUDA (si quieres ejecutar en GPU). Instala la versión de CuPy que coincide con tu versión de CUDA.
- Dependencias (mínimas): `rich`, `numpy`, `cupy-cuda12x` (opcional), `pillow`, `pycuda`.

- Gestor de paquetes: UV (se usa en este proyecto). Ver sección "Instalación" abajo para comandos.

Puedes ver las dependencias en `pyproject.toml`.

## 🛠️ Instalación (PowerShell)

Este proyecto utiliza UV como gestor de paquetes para instalar dependencias definidas en `pyproject.toml`. A continuación se muestran instrucciones recomendadas. Si prefieres, mantengo la alternativa con `pip` más abajo.

Recomendado: crear un entorno virtual antes de instalar paquetes.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
# Instala UV (si no lo tienes). Dependiendo de tu entorno, puedes usar pip/pipx o el instalador oficial de UV.
pip install uv

# Instalar dependencias desde pyproject.toml usando UV
uv install

# Ejecutar el script dentro del entorno administrado por UV
uv run python main.py
```

Notas sobre UV (asunción): para actualizar este README he asumido que el flujo básico de UV en este proyecto es `uv install` para sincronizar/instalar las dependencias desde `pyproject.toml` y `uv run <comando>` para ejecutar comandos dentro del entorno que UV gestiona. Si tu instalación de UV usa otros comandos (por ejemplo `uv sync` o `uv shell`), reemplázalos aquí.

Alternativa con pip (si no usas UV):

```powershell
# (opcional) activar entorno virtual
pip install rich numpy pillow pycuda
# Instala CuPy según tu versión de CUDA (opcional):
# Para CUDA 12.x
pip install cupy-cuda12x
# O para CUDA 11.x
# pip install cupy-cuda11x
```

## ▶️ Uso

En tu PowerShell activado en el entorno virtual: 

```powershell
python main.py
```

No hay argumentos de línea de comandos por defecto; los parámetros (tamaños y repeticiones) están definidos en `main.py` y se pueden ajustar editando el archivo.

## 🧾 Ejemplo de salida

La herramienta muestra: información del sistema, información de la GPU (si existe), una barra de progreso durante las pruebas y una tabla con los resultados y un score final.

## ⚙️ Detalles técnicos

- Detección de GPU: intenta importar `cupy` y consulta `cp.cuda.Device(0)`. Si falla, queda en modo CPU.
- Sincronización: cuando se usa GPU, las llamadas usan `xp.cuda.Stream.null.synchronize()` para medir tiempos reales.
- Cálculo de GFLOPS (matrices): se usa la fórmula aproximada 2 * n^3 / tiempo.

## 🧪 Consideraciones y troubleshooting

- Si obtienes errores al instalar CuPy, verifica tu versión de CUDA y controladores. Revisa la documentación oficial de CuPy para la versión correcta.
- En equipos con memoria limitada, las pruebas (especialmente matrices de 2048x2048 y vectores grandes) pueden consumir mucha RAM/VRAM. Reduce tamaños en `main.py` si hay OOM.
- Windows: asegúrate de ejecutar PowerShell como usuario con permisos y tener Microsoft Visual C++ redistributables si alguna rueda binaria lo requiere.
