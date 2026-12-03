"""Punto de entrada CLI y selector de la interfaz Green Cloud."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from interfaz import Parametros, ResultadoSimulacion


def ejecutar_simulacion(parametros: Parametros) -> ResultadoSimulacion:
    """Compatibilidad pública con el ejecutor central de la interfaz."""
    from interfaz import ejecutar_simulacion_real

    return ejecutar_simulacion_real(parametros)


def main(argv: list[str] | None = None) -> int:
    """Abre la GUI con --gui; en otro caso ejecuta e informa la simulación."""
    parser = argparse.ArgumentParser(
        description="Green Cloud: optimización académica de recursos Cloud."
    )
    parser.add_argument(
        "--gui", action="store_true", help="Abrir la interfaz gráfica de escritorio."
    )
    argumentos = parser.parse_args(argv)
    if argumentos.gui:
        from interfaz import ejecutar_simulacion_real, iniciar_interfaz

        return iniciar_interfaz(ejecutor=ejecutar_simulacion_real)

    from graficas import exportar_todas_figuras
    from interfaz import Parametros, ejecutar_simulacion_real, etiquetas_resultado_final

    resultado = ejecutar_simulacion_real(Parametros())
    print("Green Cloud: resultados de la simulación")
    motivo = resultado.resultados["motivo_terminacion"]
    etiquetas = etiquetas_resultado_final(motivo)
    for clave, valor in resultado.resultados.items():
        print(f"{etiquetas.get(clave, clave)}: {valor}")
    if motivo != "convergencia":
        print("Convergencia no alcanzada.")
    rutas = exportar_todas_figuras(resultado.figuras, "latex/figuras", dpi=300)
    for ruta in rutas.values():
        print(f"Gráfica exportada: {ruta.resolve()}")

    from matplotlib import pyplot as plt

    plt.close("all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
