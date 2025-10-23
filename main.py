#!/usr/bin/env python3
"""
Punto de entrada para GPU Benchmark CLI
"""

import platform
import sys

from src.benchmark import GPUBenchmark
from src.display import display_gpu_info, display_results, display_system_info
from src.utils import print_final_message, safe_import, save_benchmark_report

# Importar numpy y cupy para pasar a display_system_info
np = safe_import("numpy", install_hint="pip install numpy")
try:
    cp = safe_import("cupy")
    GPU_AVAILABLE = True
except SystemExit:
    cp = None
    GPU_AVAILABLE = False
except ImportError:
    cp = None
    GPU_AVAILABLE = False


def main():
    from rich import box
    from rich.console import Console
    from rich.panel import Panel
    from rich.text import Text

    console = Console()
    console.clear()
    # Banner
    banner = Text("GPU BENCHMARK CLI", style="bold magenta", justify="center")
    console.print(Panel(banner, border_style="magenta", box=box.DOUBLE))
    console.print("\n")
    # Información del sistema
    display_system_info(np, cp, GPU_AVAILABLE)
    # Crear instancia del benchmark
    benchmark = GPUBenchmark()
    # Detectar GPU
    console.print("\n[bold cyan]Detectando dispositivo...[/bold cyan]")
    has_gpu = benchmark.detect_gpu()
    if not has_gpu:
        console.print("\n[yellow]💡 Para usar GPU instala CuPy:[/yellow]")
        console.print("[yellow]   pip install cupy-cuda12x  # Para CUDA 12.x[/yellow]")
        console.print(
            "[yellow]   pip install cupy-cuda11x  # Para CUDA 11.x[/yellow]\n"
        )
    display_gpu_info(benchmark.gpu_info)
    # Ejecutar benchmarks
    console.print("\n[bold cyan]Iniciando benchmarks...[/bold cyan]")
    results = benchmark.run_full_benchmark()
    # Calcular score
    score = benchmark.calculate_score()
    # Mostrar resultados
    display_results(results, score)

    # Recopilar información relevante para el reporte
    report_data = {
        "system": {
            "os": f"{platform.system()} {platform.release()}",
            "arch": platform.machine(),
            "python": platform.python_version(),
            "numpy_version": getattr(np, "__version__", None),
            "cupy_version": getattr(cp, "__version__", None) if GPU_AVAILABLE else None,
        },
        "gpu_info": benchmark.gpu_info,
        "results": results,
        "score": score,
        "gpu_used": has_gpu,
    }
    save_benchmark_report(report_data)

    print_final_message(has_gpu)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[yellow]⚠ Benchmark interrumpido por el usuario[/yellow]")
        sys.exit(0)
    except Exception as e:
        print(f"\n[red]✗ Error: {e}[/red]")
        import traceback

        print(f"[red]{traceback.format_exc()}[/red]")
        sys.exit(1)
