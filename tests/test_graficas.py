"""Pruebas de generación y exportación de las gráficas científicas."""

import struct
import tempfile
import unittest
import zlib
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.quiver import Quiver

from calculo_vectorial import costo_objetivo, gradiente_numerico
from graficas import (
    exportar_figura,
    exportar_todas_figuras,
    generar_todas_las_figuras,
    graficar_convergencia,
    graficar_curvas_nivel,
    graficar_superficie,
)


def _historial(xy: tuple[tuple[float, float], ...], motivo: str = "convergencia") -> list[dict]:
    historial = [
        {"iteracion": indice, "x": x, "y": y, "costo": costo_objetivo(x, y)}
        for indice, (x, y) in enumerate(xy)
    ]
    historial[-1]["motivo_terminacion"] = motivo
    historial[-1]["convergio"] = motivo == "convergencia"
    return historial


def _dpi_png(ruta: Path) -> tuple[float, float]:
    """Lee la resolución física del chunk pHYs estándar de PNG."""
    datos = ruta.read_bytes()
    posicion = 8
    while posicion < len(datos):
        longitud = struct.unpack(">I", datos[posicion:posicion + 4])[0]
        tipo = datos[posicion + 4:posicion + 8]
        contenido = datos[posicion + 8:posicion + 8 + longitud]
        if tipo == b"pHYs":
            pixeles_x, pixeles_y, unidad = struct.unpack(">IIB", contenido)
            if unidad == 1:
                return pixeles_x * 0.0254, pixeles_y * 0.0254
        posicion += longitud + 12
    raise AssertionError("El PNG no contiene metadatos de resolución pHYs")


class TestGraficas(unittest.TestCase):
    def setUp(self) -> None:
        self.historial_1 = _historial(((80.0, 70.0), (65.0, 55.0), (50.0, 45.0)))
        self.historial_2 = _historial(
            ((80.0, 70.0), (60.0, 50.0), (45.0, 40.0)), "max_iteraciones"
        )
        self.p0 = (80.0, 70.0)
        self.vector_v = (3.0, 4.0)

    def _assert_figure(self, figura: Figure) -> None:
        self.assertIsInstance(figura, Figure)
        self.assertTrue(figura.axes)

    def _assert_300_dpi(self, ruta: Path) -> None:
        for dpi in _dpi_png(ruta):
            self.assertAlmostEqual(dpi, 300.0, delta=0.001)

    def test_graficar_superficie_crea_figura_con_ejes_etiquetados(self) -> None:
        figura = graficar_superficie(costo_objetivo, self.historial_1, self.p0)
        try:
            self._assert_figure(figura)
            eje = figura.axes[0]
            self.assertEqual(eje.get_xlabel(), "CPU (%)")
            self.assertEqual(eje.get_ylabel(), "Ancho de Banda (%)")
            self.assertEqual(eje.get_zlabel(), "Costo C_beta(x,y)")
            self.assertEqual(len(eje.lines[0].get_data_3d()[2]), len(self.historial_1))
            self.assertEqual(
                list(eje.lines[0].get_data_3d()[2]),
                [registro["costo"] for registro in self.historial_1],
            )
        finally:
            plt.close(figura)

    def test_graficar_curvas_nivel_crea_figura(self) -> None:
        figura = graficar_curvas_nivel(
            costo_objetivo, self.historial_1, self.p0, self.vector_v
        )
        try:
            self._assert_figure(figura)
            self.assertEqual(figura.axes[0].get_xlabel(), "CPU (%)")
            self.assertEqual(figura.axes[0].get_ylabel(), "Ancho de Banda (%)")
            self.assertEqual(len(figura.axes), 2)  # Eje principal y barra de color.
            etiquetas = [texto.get_text() for texto in figura.axes[0].get_legend().get_texts()]
            self.assertIn("Gradiente", etiquetas)
            self.assertIn("Dirección unitaria", etiquetas)
            self.assertIn("Tangente local", etiquetas)
        finally:
            plt.close(figura)

    def test_superficie_separa_etiquetas_barra_y_leyenda_al_rotar(self) -> None:
        figura = graficar_superficie(costo_objetivo, self.historial_1, self.p0)
        self.addCleanup(plt.close, figura)
        eje, barra = figura.axes
        vistas = ((30, -60), (25, 30), (45, 120), (15, -135), (60, -30),
                  (15, 140), (30, -90), (80, 45))
        for ancho, alto, dpi in ((6, 3.6, 300), (598 / 106.25, 303 / 106.25, 106.25)):
            figura.set_size_inches(ancho, alto)
            figura.set_dpi(dpi)
            for elevacion, azimut in vistas:
                with self.subTest(ancho=ancho, elevacion=elevacion, azimut=azimut):
                    eje.view_init(elev=elevacion, azim=azimut)
                    figura.canvas.draw()
                    render = figura.canvas.get_renderer()
                    elementos = {
                        "CPU": eje.xaxis.label.get_window_extent(render),
                        "Ancho de banda": eje.yaxis.label.get_window_extent(render),
                        "Costo": eje.zaxis.label.get_window_extent(render),
                        "barra": barra.get_tightbbox(render),
                        "leyenda": eje.get_legend().get_window_extent(render),
                        "titulo": eje.title.get_window_extent(render),
                    }
                    for nombre, caja in elementos.items():
                        self.assertGreaterEqual(min(caja.x0, caja.y0), 0, nombre)
                        self.assertLessEqual(caja.x1, figura.bbox.width, nombre)
                        self.assertLessEqual(caja.y1, figura.bbox.height, nombre)
                    self.assertGreater(elementos["barra"].x0 - elementos["Costo"].x1, dpi / 12)
                    for (nombre, caja), (otro, segunda) in combinations(elementos.items(), 2):
                        self.assertFalse(caja.overlaps(segunda), (nombre, otro))

                    inferior, superior = eje.get_zlim()
                    marcas = [marca.label1.get_window_extent(render) for marca in eje.zaxis.get_major_ticks()
                              if inferior <= marca.get_loc() <= superior]
                    self.assertTrue(marcas)
                    for primera, segunda in combinations(marcas, 2):
                        self.assertFalse(primera.overlaps(segunda))

    def test_curvas_conservan_escala_limites_y_separacion_al_redimensionar(self) -> None:
        figura = graficar_curvas_nivel(costo_objetivo, self.historial_1, self.p0, self.vector_v)
        self.addCleanup(plt.close, figura)
        eje, barra = figura.axes
        for tamano in ((6, 3.6), (9, 3.1), (14, 3.6)):
            with self.subTest(tamano=tamano):
                figura.set_size_inches(tamano)
                figura.canvas.draw()
                self.assertEqual(eje.get_aspect(), 1)
                self.assertEqual(eje.get_adjustable(), "box")
                self.assertEqual(eje.get_xlim(), (0, 100))
                self.assertEqual(eje.get_ylim(), (0, 100))
                origen, x, y = eje.transData.transform(((0, 0), (1, 0), (0, 1)))
                self.assertAlmostEqual(x[0] - origen[0], y[1] - origen[1])
                render = figura.canvas.get_renderer()
                caja_barra = barra.get_tightbbox(render)
                caja_leyenda = eje.get_legend().get_window_extent(render)
                self.assertLess(caja_barra.x1, caja_leyenda.x0)
                centro = (eje.get_tightbbox(render).x0 + caja_leyenda.x1) / 2
                self.assertAlmostEqual(centro, figura.bbox.width / 2, delta=figura.dpi * 0.2)

    def test_curvas_representan_gradiente_y_direcciones_en_coordenadas_de_datos(self) -> None:
        figura = graficar_curvas_nivel(costo_objetivo, self.historial_1, self.p0, self.vector_v)
        self.addCleanup(plt.close, figura)
        flechas = {
            coleccion.get_label(): coleccion
            for coleccion in figura.axes[0].collections if isinstance(coleccion, Quiver)
        }
        self.assertEqual(set(flechas), {"Gradiente", "Tangente local", "Dirección unitaria"})
        for flecha in flechas.values():
            self.assertEqual(flecha.angles, "xy")
            self.assertEqual(flecha.scale_units, "xy")
            self.assertGreater(flecha.scale, 0)
        campo = flechas["Gradiente"]
        gradientes = [gradiente_numerico(costo_objetivo, x, y, 0.001)
                      for x, y in campo.get_offsets()]
        np.testing.assert_allclose(np.column_stack((campo.U, campo.V)), gradientes)
        self.assertAlmostEqual(np.hypot(campo.U, campo.V).max() / campo.scale, 8)
        flecha = flechas["Tangente local"]
        tangente = np.array([flecha.U[0], flecha.V[0]]) / flecha.scale
        np.testing.assert_allclose(flecha.get_offsets(), [self.p0])
        self.assertAlmostEqual(np.linalg.norm(tangente), 12)
        self.assertAlmostEqual(tangente @ gradiente_numerico(costo_objetivo, *self.p0, 0.001), 0)
        flecha = flechas["Dirección unitaria"]
        np.testing.assert_allclose(flecha.get_offsets(), [self.p0])
        np.testing.assert_allclose([flecha.U[0], flecha.V[0]], np.array([0.6, 0.8]) * 12 * flecha.scale)

    def test_graficar_convergencia_crea_figura_y_marca_terminacion(self) -> None:
        figura = graficar_convergencia(self.historial_1, self.historial_2)
        try:
            self._assert_figure(figura)
            eje = figura.axes[0]
            self.assertEqual(eje.get_xlabel(), "Iteración")
            self.assertEqual(eje.get_ylabel(), "Costo C_beta(x,y)")
            etiquetas = [texto.get_text() for texto in eje.get_legend().get_texts()]
            self.assertTrue(any("convergencia" in etiqueta for etiqueta in etiquetas))
            self.assertTrue(any("max_iteraciones" in etiqueta for etiqueta in etiquetas))
        finally:
            plt.close(figura)

    def test_generar_todas_las_figuras_devuelve_claves_de_interfaz(self) -> None:
        figuras = generar_todas_las_figuras(
            costo_objetivo, self.historial_1, self.historial_2, self.p0, self.vector_v
        )
        try:
            self.assertEqual(set(figuras), {"superficie", "curvas", "convergencia"})
            for figura in figuras.values():
                self._assert_figure(figura)
        finally:
            for figura in figuras.values():
                plt.close(figura)

    def test_figuras_usan_dimensiones_compactas_para_pantalla(self) -> None:
        figuras = generar_todas_las_figuras(
            costo_objetivo, self.historial_1, self.historial_2, self.p0, self.vector_v
        )
        try:
            for figura in figuras.values():
                self.assertEqual(tuple(figura.get_size_inches()), (6.0, 3.6))
                self.assertEqual(figura.dpi, 85)
        finally:
            for figura in figuras.values():
                plt.close(figura)

    def test_exportar_figura_crea_directorios_y_png_a_300_dpi(self) -> None:
        figura = graficar_convergencia(self.historial_1, self.historial_2)
        try:
            with tempfile.TemporaryDirectory() as temporal:
                destino = Path(temporal) / "subcarpeta" / "prueba.png"
                resultado = exportar_figura(figura, destino)
                self.assertEqual(resultado, destino)
                self.assertTrue(destino.is_file())
                self._assert_300_dpi(destino)
        finally:
            plt.close(figura)

    def test_exportar_todas_figuras_usa_nombres_estables_y_300_dpi(self) -> None:
        figuras = generar_todas_las_figuras(
            costo_objetivo, self.historial_1, self.historial_2, self.p0, self.vector_v
        )
        try:
            figuras["superficie"].axes[0].view_init(elev=60, azim=-30)
            with tempfile.TemporaryDirectory() as temporal:
                rutas = exportar_todas_figuras(figuras, temporal)
                self.assertEqual(
                    {clave: ruta.name for clave, ruta in rutas.items()},
                    {
                        "superficie": "superficie_3d.png",
                        "curvas": "curvas_nivel.png",
                        "convergencia": "convergencia.png",
                    },
                )
                for ruta in rutas.values():
                    self.assertTrue(ruta.is_file())
                    self._assert_300_dpi(ruta)
                    pixeles = plt.imread(ruta)[:, :, :3]
                    for borde in (pixeles[0], pixeles[-1], pixeles[:, 0], pixeles[:, -1]):
                        self.assertTrue(np.all(borde > 0.98), ruta.name)
        finally:
            for figura in figuras.values():
                plt.close(figura)

    def test_rechaza_nan_en_costo_y_historial(self) -> None:
        with self.assertRaisesRegex(ValueError, "NaN"):
            graficar_superficie(lambda x, y: float("nan"), self.historial_1)
        historial_invalido = [dict(self.historial_1[0], costo=float("nan"))]
        with self.assertRaisesRegex(ValueError, "NaN"):
            graficar_curvas_nivel(costo_objetivo, historial_invalido)


if __name__ == "__main__":
    unittest.main()
