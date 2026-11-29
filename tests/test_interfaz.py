"""Validaciones de la GUI que funcionan también sin pantalla."""

import importlib
import unittest

from interfaz import Parametros, textos_predeterminados, validar_parametros


class TestValidacionInterfaz(unittest.TestCase):
    def setUp(self) -> None:
        self.entradas = textos_predeterminados()

    def test_importacion_y_predeterminados(self) -> None:
        self.assertIsNotNone(importlib.import_module("interfaz"))
        self.assertEqual(validar_parametros(self.entradas), Parametros())
        self.assertEqual((self.entradas["x0"], self.entradas["y0"]), ("80.0", "70.0"))
        self.assertEqual(
            self.entradas,
            {
                "x0": "80.0", "y0": "70.0", "vx": "3.0", "vy": "4.0",
                "h": "0.001", "alpha_1": "0.2", "alpha_2": "0.5",
                "beta": "1.0", "tolerancia": "1e-06",
                "max_iteraciones": "1000", "umbral_critico": "75.0",
            },
        )

    def test_limites_inclusivos_del_dominio(self) -> None:
        for campo in ("x0", "y0", "umbral_critico"):
            for valor in ("0", "100"):
                with self.subTest(campo=campo, valor=valor):
                    entradas = dict(self.entradas, **{campo: valor})
                    self.assertEqual(getattr(validar_parametros(entradas), campo), float(valor))

    def test_numeros_invalidos_y_no_finitos(self) -> None:
        etiquetas = {"tolerancia": "Tolerancia", "max_iteraciones": "Máximo de iteraciones",
                     "umbral_critico": "Umbral crítico"}
        for campo in self.entradas:
            for valor in ("", "abc", "NaN", "inf", "-inf"):
                with self.subTest(campo=campo, valor=valor):
                    entradas = dict(self.entradas, **{campo: valor})
                    with self.assertRaises(ValueError) as error:
                        validar_parametros(entradas)
                    self.assertIn(etiquetas.get(campo, campo), str(error.exception))

    def test_rangos_y_signos(self) -> None:
        casos = {
            "x0": ("-0.1", "100.1"), "y0": ("-1", "101"),
            "umbral_critico": ("-1", "101"), "h": ("0", "-1"),
            "alpha_1": ("0", "-0.1"), "alpha_2": ("0", "-1"),
            "tolerancia": ("0", "-1"), "beta": ("-0.1",),
            "max_iteraciones": ("0", "-1", "1.5"),
        }
        for campo, valores in casos.items():
            for valor in valores:
                with self.subTest(campo=campo, valor=valor):
                    with self.assertRaises(ValueError):
                        validar_parametros(dict(self.entradas, **{campo: valor}))

    def test_vector_nulo(self) -> None:
        with self.assertRaisesRegex(ValueError, "vector"):
            validar_parametros(dict(self.entradas, vx="0", vy="0"))

    def test_iteraciones_grandes_no_provocan_error_no_controlado(self) -> None:
        entradas = dict(self.entradas, max_iteraciones="9" * 400)
        self.assertEqual(validar_parametros(entradas).max_iteraciones, int("9" * 400))

    def test_copia_para_restablecimiento(self) -> None:
        copia = textos_predeterminados()
        copia["x0"] = "4"
        self.assertEqual(textos_predeterminados()["x0"], "80.0")

    def test_ejecutor_real_funciona_sin_pantalla(self) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from interfaz import ejecutar_simulacion_real

        resultado = ejecutar_simulacion_real(Parametros())
        try:
            self.assertEqual(
                set(resultado.resultados),
                {
                    "costo_inicial", "derivada_x", "derivada_y", "gradiente",
                    "norma_gradiente", "vector_unitario", "derivada_direccional",
                    "estado_critico", "punto_minimo", "costo_minimo", "iteraciones",
                    "motivo_terminacion",
                },
            )
            self.assertEqual(
                set(resultado.figuras), {"superficie", "curvas", "convergencia"}
            )
            self.assertEqual(resultado.resultados["costo_inicial"], 5400.0)
            self.assertEqual(
                resultado.resultados["estado_critico"], "Sí: CPU/Red > Umbral"
            )
            self.assertAlmostEqual(resultado.resultados["gradiente"][0], 74.0)
            self.assertAlmostEqual(resultado.resultados["gradiente"][1], 96.0)
            self.assertTrue(all(figura.axes for figura in resultado.figuras.values()))
        finally:
            for figura in resultado.figuras.values():
                plt.close(figura)


class TestVentanaSiHayPantalla(unittest.TestCase):
    def test_formulario_y_restablecimiento(self) -> None:
        try:
            import tkinter as tk
        except ImportError as error:
            self.skipTest(f"Tkinter no disponible: {error}")
        try:
            raiz = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Entorno gráfico no disponible: {error}")
        try:
            from interfaz import InterfazGreenCloud

            raiz.withdraw()
            app = InterfazGreenCloud(raiz)
            raiz.update_idletasks()
            self.assertEqual(len(app.variables), 11)
            self.assertEqual(len(app.valores_resultado), 12)
            self.assertEqual(len(app.marcos_figura), 3)
            self.assertEqual(len(app.metricas), 3)
            self.assertEqual(
                tuple(titulo for _, titulo in app.PESTANAS),
                (
                    "Superficie 3D y Trayectoria",
                    "Curvas de Nivel y Campo Gradiente",
                    "Convergencia (alpha1 vs alpha2)",
                ),
            )
            self.assertEqual(
                app.estado_ambiental.get(),
                "Alerta: Estado Crítico (CPU/Red > Umbral)",
            )
            app.mostrar_resultados({
                "costo_minimo": 42.5,
                "iteraciones": 18,
                "motivo_terminacion": "convergencia",
            })
            self.assertEqual(app.metricas["costo_minimo"].get(), "42.5")
            self.assertEqual(app.metricas["iteraciones"].get(), "18")
            self.assertEqual(app.metricas["convergencia"].get(), "Sí")
            app.variables["x0"].set("75")
            self.assertEqual(app.estado_ambiental.get(), "Estado Operativo Normal")
            self.assertEqual(app.metricas["costo_minimo"].get(), "—")
            app.mostrar_resultados({"costo_minimo": 12, "iteraciones": 3})
            app.restablecer()
            self.assertEqual(app.variables["x0"].get(), "80.0")
            self.assertEqual(app.metricas["costo_minimo"].get(), "—")
            self.assertEqual(
                app.estado_ambiental.get(),
                "Alerta: Estado Crítico (CPU/Red > Umbral)",
            )
            app.ejecutar()
            self.assertIn("pendiente", app.estado.get())
        finally:
            raiz.destroy()

    def test_ejecutor_renderiza_tres_figuras_e_invalida_resultados(self) -> None:
        try:
            import tkinter as tk
        except ImportError as error:
            self.skipTest(f"Tkinter no disponible: {error}")
        try:
            raiz = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Entorno gráfico no disponible: {error}")
        try:
            from interfaz import InterfazGreenCloud
            from interfaz import ejecutar_simulacion_real

            raiz.geometry("1360x980")
            app = InterfazGreenCloud(raiz, ejecutor=ejecutar_simulacion_real)
            raiz.update()
            app.ejecutar()
            raiz.update()
            self.assertEqual(set(app.figuras), {"superficie", "curvas", "convergencia"})
            self.assertGreaterEqual(app.frame_detalle.winfo_height(), 140)
            self.assertLessEqual(
                app.canvas_panel_principal.bbox("all")[3],
                app.canvas_panel_principal.winfo_height(),
            )
            opciones_detalle = app.contenido_panel_principal.grid_rowconfigure(4)
            opciones_graficas = app.contenido_panel_principal.grid_rowconfigure(5)
            self.assertEqual(opciones_detalle["minsize"], 140)
            self.assertEqual(opciones_graficas["weight"], 1)
            self.assertTrue(app.canvas_panel_principal.winfo_exists())
            self.assertEqual(app.valores_resultado["costo_inicial"].get(), "5400.0")
            self.assertEqual(app.metricas["costo_minimo"].get(), app.valores_resultado["costo_minimo"].get())
            exportadas = []
            app.exportador = lambda _figura, destino: exportadas.append(destino) or destino
            app.exportar()
            self.assertEqual(
                [ruta.name for ruta in exportadas],
                ["superficie_3d.png", "curvas_nivel.png", "convergencia.png"],
            )
            self.assertIn("300 dpi", app.estado.get())
            raiz.geometry("1050x720")
            raiz.update()
            self.assertLess(
                app.canvas_panel_principal.yview()[1],
                1.0,
            )
            app.variables["beta"].set("0")
            self.assertFalse(app.figuras)
            self.assertEqual(app.valores_resultado["costo_inicial"].get(), "—")
            self.assertEqual(app.metricas["costo_minimo"].get(), "—")
        finally:
            raiz.destroy()
