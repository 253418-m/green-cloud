"""Pruebas del punto de entrada y su integración con el ejecutor real."""

import importlib
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from interfaz import Parametros


class TestEstructuraMain(unittest.TestCase):
    def test_modulo_importable(self) -> None:
        modulo = importlib.import_module("main")
        self.assertTrue(callable(modulo.main))

    def test_cli_ejecuta_simulacion_y_exporta_a_300_dpi(self) -> None:
        from main import main

        salida = io.StringIO()
        with patch(
            "graficas.exportar_todas_figuras",
            return_value={"superficie": Path("latex/figuras/superficie_3d.png")},
        ) as exportar, redirect_stdout(salida):
            self.assertEqual(main([]), 0)
        self.assertIn("costo_inicial: 5400.0", salida.getvalue())
        self.assertIn("estado_critico: Sí: CPU/Red > Umbral", salida.getvalue())
        self.assertIn("Gráfica exportada:", salida.getvalue())
        figuras, carpeta = exportar.call_args.args
        self.assertEqual(set(figuras), {"superficie", "curvas", "convergencia"})
        self.assertEqual(carpeta, "latex/figuras")
        self.assertEqual(exportar.call_args.kwargs, {"dpi": 300})

    def test_gui_se_inicia_solo_con_argumento(self) -> None:
        from interfaz import ejecutar_simulacion_real
        from main import main

        with patch("interfaz.iniciar_interfaz", return_value=0) as iniciar:
            self.assertEqual(main(["--gui"]), 0)
        iniciar.assert_called_once_with(ejecutor=ejecutar_simulacion_real)

    def test_help_no_inicia_la_interfaz(self) -> None:
        from main import main

        salida = io.StringIO()
        with patch("interfaz.iniciar_interfaz") as iniciar, redirect_stdout(salida):
            with self.assertRaises(SystemExit) as salida_sistema:
                main(["--help"])
        self.assertEqual(salida_sistema.exception.code, 0)
        self.assertIn("usage:", salida.getvalue())
        iniciar.assert_not_called()

    def test_ejecutor_integra_beta_y_entrega_resultados(self) -> None:
        from main import ejecutar_simulacion

        with patch("graficas.generar_todas_las_figuras", return_value={}) as generar:
            resultado_beta_cero = ejecutar_simulacion(Parametros(beta=0.0))
            resultado_beta_uno = ejecutar_simulacion(Parametros(beta=1.0))

        self.assertEqual(resultado_beta_cero.resultados["costo_inicial"], 2090.0)
        self.assertEqual(resultado_beta_uno.resultados["costo_inicial"], 5400.0)
        self.assertNotEqual(
            resultado_beta_cero.resultados["derivada_x"],
            resultado_beta_uno.resultados["derivada_x"],
        )
        self.assertEqual(
            set(resultado_beta_uno.resultados),
            {
                "costo_inicial", "derivada_x", "derivada_y", "gradiente",
                "norma_gradiente", "vector_unitario", "derivada_direccional",
                "estado_critico", "punto_minimo", "costo_minimo", "iteraciones",
                "motivo_terminacion",
            },
        )
        self.assertEqual(resultado_beta_uno.resultados["estado_critico"], "Sí: CPU/Red > Umbral")
        costo_con_beta = generar.call_args.args[0]
        self.assertEqual(costo_con_beta(80, 70), 5400.0)
        self.assertEqual(
            generar.call_args.kwargs,
            {
                "p0": (80.0, 70.0),
                "vector_v": (3.0, 4.0),
                "label_alpha1": "alpha=0.2",
                "label_alpha2": "alpha=0.5",
            },
        )

    def test_ejecutor_produce_las_tres_figuras_reales(self) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from main import ejecutar_simulacion

        resultado = ejecutar_simulacion(Parametros())
        try:
            self.assertEqual(
                set(resultado.figuras), {"superficie", "curvas", "convergencia"}
            )
            self.assertTrue(all(figura.axes for figura in resultado.figuras.values()))
            self.assertEqual(resultado.resultados["costo_inicial"], 5400.0)
        finally:
            for figura in resultado.figuras.values():
                plt.close(figura)
