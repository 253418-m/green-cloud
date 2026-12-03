"""Validaciones de la GUI que funcionan también sin pantalla."""

import importlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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

    def test_formato_compacto_conserva_valores_pequenos(self) -> None:
        from interfaz import _formatear_resultado

        casos = (
            (5400.0, "5400"),
            (42.5000001, "42.5"),
            (1.23456789, "1.234568"),
            (0.000001, "0.000001"),
            (1.23456789e-9, "1.234568e-9"),
            (-0.0, "0"),
            (1e12, "1e12"),
            ((-12.34567891, 0.000000125), "(-12.345679, 1.25e-7)"),
            ([0.6, 0.8], "(0.6, 0.8)"),
            (18, "18"),
            ("convergencia", "convergencia"),
            (None, "—"),
        )
        for dato, esperado in casos:
            with self.subTest(dato=dato):
                self.assertEqual(_formatear_resultado(dato), esperado)

    def test_ejecutor_real_funciona_sin_pantalla(self) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from interfaz import ejecutar_simulacion_real

        resultado = ejecutar_simulacion_real(Parametros(alpha_1=0.137, alpha_2=0.409))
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
            leyenda = resultado.figuras["convergencia"].axes[0].get_legend()
            etiquetas = [texto.get_text() for texto in leyenda.get_texts()]
            self.assertEqual(etiquetas[:2], ["alpha=0.137", "alpha=0.409"])
            self.assertTrue(etiquetas[2].startswith("Final alpha=0.137: "))
            self.assertTrue(etiquetas[3].startswith("Final alpha=0.409: "))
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
                    "Superficie 3D",
                    "Curvas de nivel",
                    "Convergencia",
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

            app = InterfazGreenCloud(raiz, ejecutor=ejecutar_simulacion_real)
            raiz.update()
            app.ejecutar()
            raiz.update()
            self.assertEqual(set(app.figuras), {"superficie", "curvas", "convergencia"})
            self.assertEqual(app.valores_resultado["costo_inicial"].get(), "5400")
            self.assertEqual(app.valores_resultado["gradiente"].get(), "(74, 96)")
            self.assertEqual(app.valores_resultado["vector_unitario"].get(), "(0.6, 0.8)")
            self.assertEqual(app.metricas["costo_minimo"].get(), app.valores_resultado["costo_minimo"].get())
            exportadas = []
            app.exportador = lambda _figura, destino: exportadas.append(destino) or destino
            app.exportar()
            self.assertEqual(
                [ruta.name for ruta in exportadas],
                ["superficie_3d.png", "curvas_nivel.png", "convergencia.png"],
            )
            self.assertIn("300 dpi", app.estado.get())
            app.exportador = None
            figura = app.figuras["superficie"]
            tamano_pantalla = tuple(figura.get_size_inches())
            self.assertNotEqual(tamano_pantalla, (6.0, 3.6))

            tamanos_exportados = []

            def guardar_tamanos(figuras, _destino, *, dpi):
                tamanos_exportados.extend(tuple(f.get_size_inches()) for f in figuras.values())

            with patch("graficas.exportar_todas_figuras", side_effect=guardar_tamanos) as exportar:
                app.exportar()
                destino = Path(__file__).resolve().parents[1] / "latex" / "figuras"
                exportar.assert_called_once_with(app.figuras, destino, dpi=300)
            self.assertEqual(tamanos_exportados, [(6.0, 3.6)] * 3)
            self.assertEqual(tuple(figura.get_size_inches()), tamano_pantalla)
            self.assertIn("300 dpi", app.estado.get())

            # La rueda se dirige por coordenadas de pantalla. Mantener la ventana
            # al frente evita que otra aplicación intercepte el punto de prueba.
            raiz.attributes("-topmost", True)
            tamanos = ["1360x980", "1050x720"]
            if raiz.tk.call("tk", "windowingsystem") == "win32":
                tamanos.append("zoomed")
            for tamano in tamanos:
                with self.subTest(tamano=tamano):
                    if tamano == "zoomed":
                        raiz.state(tamano)
                    else:
                        raiz.geometry(f"{tamano}+0+0")
                    raiz.update()
                    self._comprobar_visibilidad(app)

            app.variables["beta"].set("0")
            self.assertFalse(app.figuras)
            self.assertTrue(app.boton_exportar.instate(["disabled"]))
            self.assertEqual(app.valores_resultado["costo_inicial"].get(), "—")
            self.assertEqual(app.metricas["costo_minimo"].get(), "—")
        finally:
            raiz.destroy()

    def _comprobar_visibilidad(self, app) -> None:
        raiz = app.raiz
        panel = app.canvas_panel_principal
        alerta = app.etiqueta_estado_ambiental
        titulo = alerta.master.grid_slaves(row=0)[0]
        for etiqueta in (titulo, alerta):
            self.assertTrue(etiqueta.winfo_viewable())
            self.assertGreaterEqual(etiqueta.winfo_width(), etiqueta.winfo_reqwidth())
            self.assertLessEqual(etiqueta.winfo_rooty() + etiqueta.winfo_height(), panel.winfo_rooty())

        panel.yview_moveto(0)
        raiz.update()
        detalle = app.frame_detalle
        self.assertGreaterEqual(detalle.winfo_rooty(), panel.winfo_rooty())
        self.assertLessEqual(detalle.winfo_rooty() + detalle.winfo_height(),
                             panel.winfo_rooty() + panel.winfo_height())
        if panel.bbox("all")[3] > panel.winfo_height():
            detalle.event_generate("<MouseWheel>", delta=-120, rootx=detalle.winfo_rootx() + 10,
                                   rooty=detalle.winfo_rooty() + 10)
            self.assertGreater(panel.yview()[0], 0)
            panel.yview_moveto(1)
            raiz.update()
        self.assertEqual(panel.yview()[1], 1)
        self.assertTrue(alerta.winfo_viewable())

        self.assertGreaterEqual(app.boton_exportar.winfo_width(), app.boton_exportar.winfo_reqwidth())
        formulario = app.canvas_parametros
        interior = formulario.winfo_children()[0]
        entradas = {
            str(widget.cget("textvariable")): widget
            for grupo in interior.winfo_children()
            for widget in grupo.winfo_children()
            if widget.winfo_class() == "TEntry"
        }
        for nombre in ("beta", "umbral_critico"):
            entrada = entradas[str(app.variables[nombre])]
            entrada.event_generate("<FocusIn>")
            raiz.update()
            self.assertGreaterEqual(entrada.winfo_width(), entrada.winfo_reqwidth())
            self.assertGreaterEqual(entrada.winfo_rooty(), formulario.winfo_rooty())
            self.assertLessEqual(entrada.winfo_rooty() + entrada.winfo_height(),
                                 formulario.winfo_rooty() + formulario.winfo_height())

        pestanas = app.marcos_figura["superficie"].master
        for clave, figura in app.figuras.items():
            with self.subTest(figura=clave):
                marco = app.marcos_figura[clave]
                pestanas.select(marco)
                raiz.update()
                lienzo = figura.canvas.get_tk_widget()
                self.assertTrue(lienzo.winfo_viewable())
                self.assertGreater(lienzo.winfo_width(), 0.9 * panel.winfo_width())
                self.assertGreaterEqual(pestanas.winfo_rooty(), panel.winfo_rooty())
                self.assertLessEqual(marco.winfo_rooty() + marco.winfo_height(),
                                     panel.winfo_rooty() + panel.winfo_height())
                self.assertAlmostEqual(figura.bbox.width, lienzo.winfo_width(), delta=1)
                self.assertAlmostEqual(figura.bbox.height, lienzo.winfo_height(), delta=1)
                renderizador = figura.canvas.get_renderer()
                x0, y0, x1, y1 = figura.get_tightbbox(renderizador).transformed(
                    figura.dpi_scale_trans
                ).extents
                self.assertGreaterEqual(min(x0, y0), 0)
                self.assertLessEqual(x1, figura.bbox.width)
                self.assertLessEqual(y1, figura.bbox.height)
                eje = figura.axes[0]
                if clave == "curvas":
                    self.assertAlmostEqual(eje.bbox.width, eje.bbox.height, delta=1)
                elif clave == "convergencia":
                    self.assertGreater(eje.bbox.width, eje.bbox.height)


class TestVentanaRegresiones(unittest.TestCase):
    def setUp(self) -> None:
        try:
            import tkinter as tk
        except ImportError as error:
            self.skipTest(f"Tkinter no disponible: {error}")
        try:
            raiz = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Entorno gráfico no disponible: {error}")

        from interfaz import InterfazGreenCloud, ejecutar_simulacion_real

        raiz.withdraw()
        self.app = InterfazGreenCloud(raiz, ejecutor=ejecutar_simulacion_real)
        self.addCleanup(self.app.cerrar)
        self.addCleanup(raiz.update_idletasks)

    def test_presentacion_de_convergencia_y_paros_sin_minimo(self) -> None:
        app = self.app
        app.ejecutar()
        self.assertEqual(app.etiquetas_finales["punto_minimo"].cget("text"), "Punto mínimo estimado")
        self.assertEqual(app.etiquetas_finales["costo_minimo"].cget("text"), "Costo mínimo estimado")
        for campo, valor, motivo, punto, costo in (
            ("max_iteraciones", "1", "max_iteraciones", "(65.2, 50.8)", "2922.86"),
            ("alpha_1", "0.9", "fuera_dominio", "(80, 70)", "5400"),
        ):
            with self.subTest(motivo=motivo):
                app.raiz.update_idletasks()
                app.restablecer()
                app.variables[campo].set(valor)
                app.ejecutar()
                self.assertEqual(app.etiquetas_finales["punto_minimo"].cget("text"), "Punto final calculado")
                self.assertEqual(app.etiquetas_finales["costo_minimo"].cget("text"), "Costo en el punto final")
                self.assertEqual(app.valores_resultado["punto_minimo"].get(), punto)
                self.assertAlmostEqual(float(app.valores_resultado["costo_minimo"].get()), float(costo), places=2)
                self.assertEqual(app.valores_resultado["motivo_terminacion"].get(), motivo)
                self.assertIn(f"Convergencia no alcanzada ({motivo})", app.estado.get())

    def test_exporta_al_destino_informado_desde_dos_directorios(self) -> None:
        self.app.ejecutar()
        directorio_original = Path.cwd()
        with tempfile.TemporaryDirectory() as temporal:
            proyecto = Path(temporal) / "proyecto"
            proyecto.mkdir()
            destino = proyecto / "latex" / "figuras"
            with patch("interfaz.__file__", str(proyecto / "interfaz.py")):
                try:
                    for nombre in ("uno", "dos"):
                        otro_directorio = Path(temporal) / nombre
                        otro_directorio.mkdir()
                        os.chdir(otro_directorio)
                        self.app.exportar()
                        self.assertEqual(self.app.estado.get(), f"Gráficas exportadas a {destino} (300 dpi).")
                        self.assertFalse((otro_directorio / "latex").exists())
                        for archivo in self.app.NOMBRES_EXPORTACION.values():
                            ruta = destino / archivo
                            self.assertEqual(ruta.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
                            ruta.unlink()
                finally:
                    os.chdir(directorio_original)

    def test_error_de_escritura_no_informa_exito(self) -> None:
        self.app.ejecutar()
        with (
            patch("graficas.exportar_todas_figuras", side_effect=PermissionError("sin acceso")),
            patch("tkinter.messagebox.showerror") as mostrar_error,
        ):
            self.app.exportar()
        self.assertIn("Error al exportar gráficas: sin acceso", self.app.estado.get())
        mostrar_error.assert_called_once()
