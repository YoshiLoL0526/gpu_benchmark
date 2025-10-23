"""
Módulo de utilidades generales para GPU Benchmark
"""

import sys

from rich.console import Console

console = Console()


def safe_import(module_name, install_hint=None):
    try:
        return __import__(module_name)
    except ImportError:
        if install_hint:
            console.print(
                f"[yellow]Error: Se requiere la librería '{module_name}'. Instálala con: {install_hint}[/yellow]"
            )
        else:
            console.print(
                f"[yellow]Error: Se requiere la librería '{module_name}'.[/yellow]"
            )
        sys.exit(1)


def print_final_message(has_gpu):
    from rich.panel import Panel
    from rich.text import Text

    if has_gpu:
        final_msg = Text("✓ Benchmark GPU completado exitosamente", style="bold green")
    else:
        final_msg = Text("✓ Benchmark CPU completado", style="bold yellow")
    console.print(Panel(final_msg, border_style="green" if has_gpu else "yellow"))
    if not has_gpu:
        console.print(
            "\n[dim]Nota: Los resultados en CPU son significativamente más lentos que en GPU[/dim]"
        )


def save_benchmark_report(data: dict, filename: str = "benchmark_report.json"):
    import json
    from datetime import datetime

    try:
        data = dict(data)  # Asegura que sea serializable
        data["timestamp"] = datetime.now().isoformat()
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
        console.print(f"[green]✓ Reporte guardado en [bold]{filename}[/bold][/green]")
    except Exception as e:
        console.print(f"[red]✗ Error al guardar el reporte: {e}[/red]")
