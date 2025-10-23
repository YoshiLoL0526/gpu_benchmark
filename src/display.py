"""
Módulo de presentación y formateo de resultados
"""

import platform

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

console = Console()


def display_system_info(np, cp, GPU_AVAILABLE):
    info_text = Text()
    info_text.append("Sistema Operativo: ", style="bold cyan")
    info_text.append(f"{platform.system()} {platform.release()}\n")
    info_text.append("Arquitectura: ", style="bold cyan")
    info_text.append(f"{platform.machine()}\n")
    info_text.append("Python: ", style="bold cyan")
    import sys

    info_text.append(f"{platform.python_version()}\n")
    info_text.append("NumPy: ", style="bold cyan")
    info_text.append(f"{np.__version__}\n")
    if GPU_AVAILABLE:
        info_text.append("CuPy: ", style="bold cyan")
        info_text.append(f"{cp.__version__} ✓\n", style="green")
    else:
        info_text.append("CuPy: ", style="bold cyan")
        info_text.append("No instalado\n", style="yellow")
    panel = Panel(
        info_text,
        title="[bold yellow]Información del Sistema[/bold yellow]",
        border_style="yellow",
        box=box.ROUNDED,
    )
    console.print(panel)


def display_gpu_info(gpu_info):
    info_text = Text()
    info_text.append("Dispositivo: ", style="bold green")
    info_text.append(f"{gpu_info['name']}\n")
    info_text.append("Memoria: ", style="bold green")
    info_text.append(f"{gpu_info['memory']}\n")
    info_text.append("Compute Capability: ", style="bold green")
    info_text.append(f"{gpu_info['compute']}\n")
    info_text.append("Backend: ", style="bold green")
    info_text.append(f"{gpu_info['backend']}\n")
    panel = Panel(
        info_text,
        title="[bold green]Información del Dispositivo[/bold green]",
        border_style="green",
        box=box.ROUNDED,
    )
    console.print(panel)


def display_results(results, score):
    table = Table(
        title="[bold magenta]Resultados del Benchmark[/bold magenta]",
        box=box.DOUBLE_EDGE,
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Prueba", style="cyan", justify="left", width=40)
    table.add_column("Resultado", style="green", justify="right", width=15)
    table.add_column("Unidad", style="yellow", justify="left", width=15)
    table.add_row(
        "Multiplicación de Matrices (2048x2048)",
        f"{results['matrix_mult'] * 1000:.2f}",
        "ms",
    )
    table.add_row("  └─ Rendimiento", f"{results['matrix_gflops']:.2f}", "GFLOPS")
    table.add_row(
        "Operaciones Vectoriales (50M elem)",
        f"{results['vector_ops'] * 1000:.2f}",
        "ms",
    )
    table.add_row(
        "Ancho de Banda de Memoria (1GB)", f"{results['memory_bw']:.2f}", "GB/s"
    )
    table.add_row(
        "Cálculos Intensivos (10M x 100)", f"{results['compute']:.4f}", "segundos"
    )
    table.add_row("FFT (16M puntos)", f"{results['fft'] * 1000:.2f}", "ms")
    table.add_row(
        "[bold]SCORE TOTAL[/bold]",
        f"[bold]{score:,}[/bold]",
        "[bold]puntos[/bold]",
        style="bold magenta",
    )
    console.print("\n")
    console.print(table)
