"""Interfaz de escritorio y orquestación de simulaciones Green Cloud."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Mapping

if TYPE_CHECKING:
    from matplotlib.figure import Figure


@dataclass(frozen=True)
class Parametros:
    x0: float = 80.0
    y0: float = 70.0
    vx: float = 3.0
    vy: float = 4.0
    h: float = 0.001
    alpha_1: float = 0.2
    alpha_2: float = 0.5
    beta: float = 1.0
    tolerancia: float = 0.000001
    max_iteraciones: int = 1000
    umbral_critico: float = 75.0


PREDETERMINADOS = Parametros()


@dataclass(frozen=True)
class ResultadoSimulacion:
    """Resultados numéricos y figuras generados por una simulación."""
    resultados: Mapping[str, object]
    figuras: Mapping[str, Figure]


def textos_predeterminados() -> dict[str, str]:
    """Devuelve una copia editable de los valores iniciales propuestos."""
    return {nombre: str(valor) for nombre, valor in vars(PREDETERMINADOS).items()}


def validar_parametros(entradas: Mapping[str, str]) -> Parametros:
    """Convierte y valida el formulario sin necesitar una ventana Tk."""
    etiquetas = {
        "x0": "Utilización CPU x0", "y0": "Utilización ancho de banda y0",
        "vx": "Componente vx", "vy": "Componente vy", "h": "Paso h",
        "alpha_1": "Tasa alpha_1", "alpha_2": "Tasa alpha_2",
        "beta": "Ponderación ambiental beta", "tolerancia": "Tolerancia",
        "max_iteraciones": "Máximo de iteraciones", "umbral_critico": "Umbral crítico",
    }
    valores: dict[str, float | int] = {}
    for nombre, etiqueta in etiquetas.items():
        texto = entradas.get(nombre, "")
        if not isinstance(texto, str) or not texto.strip():
            raise ValueError(f"{etiqueta}: introduce un valor.")
        try:
            if nombre == "max_iteraciones":
                if not texto.strip().isdigit():
                    raise ValueError
                valor: float | int = int(texto.strip())
            else:
                valor = float(texto.strip())
        except (ValueError, OverflowError):
            tipo = "un entero positivo" if nombre == "max_iteraciones" else "un número válido"
            raise ValueError(f"{etiqueta}: introduce {tipo}.") from None
        if nombre != "max_iteraciones" and not math.isfinite(valor):
            raise ValueError(f"{etiqueta}: el valor debe ser finito.")
        valores[nombre] = valor
    for nombre in ("x0", "y0", "umbral_critico"):
        if not 0 <= valores[nombre] <= 100:
            raise ValueError(f"{etiquetas[nombre]}: debe estar entre 0 y 100.")
    for nombre in ("h", "alpha_1", "alpha_2", "tolerancia", "max_iteraciones"):
        if valores[nombre] <= 0:
            raise ValueError(f"{etiquetas[nombre]}: debe ser mayor que cero.")
    if valores["beta"] < 0:
        raise ValueError(f"{etiquetas['beta']}: debe ser mayor o igual a cero.")
    if valores["vx"] == 0 and valores["vy"] == 0:
        raise ValueError("Dirección: el vector (vx, vy) no puede ser (0, 0).")
    return Parametros(**valores)


def ejecutar_simulacion_real(params: Parametros) -> ResultadoSimulacion:
    """Calcula métricas, optimizaciones y figuras para los parámetros indicados."""
    from calculo_vectorial import (
        costo_objetivo,
        descenso_gradiente,
        derivada_direccional,
        derivada_parcial,
        gradiente_numerico,
        normalizar_vector,
    )
    from graficas import generar_todas_las_figuras

    p0 = (params.x0, params.y0)
    vector_v = (params.vx, params.vy)
    fn = lambda x, y: costo_objetivo(x, y, beta=params.beta)

    historial_alpha1 = descenso_gradiente(
        fn, p0, params.alpha_1, params.h,
        params.max_iteraciones, params.tolerancia,
    )
    historial_alpha2 = descenso_gradiente(
        fn, p0, params.alpha_2, params.h,
        params.max_iteraciones, params.tolerancia,
    )
    gradiente = gradiente_numerico(fn, *p0, params.h)
    norma_gradiente = math.hypot(*gradiente)
    vector_unitario = normalizar_vector(vector_v)
    registro_final = historial_alpha1[-1]
    es_critico = (
        params.x0 > params.umbral_critico
        or params.y0 > params.umbral_critico
    )
    resultados = {
        "costo_inicial": fn(*p0),
        "derivada_x": derivada_parcial(fn, *p0, "x", params.h),
        "derivada_y": derivada_parcial(fn, *p0, "y", params.h),
        "gradiente": tuple(float(componente) for componente in gradiente),
        "norma_gradiente": norma_gradiente,
        "vector_unitario": tuple(float(componente) for componente in vector_unitario),
        "derivada_direccional": derivada_direccional(
            fn, p0, vector_v, h=params.h
        ),
        "estado_critico": "Sí: CPU/Red > Umbral" if es_critico else "Normal",
        "punto_minimo": (registro_final["x"], registro_final["y"]),
        "costo_minimo": registro_final["costo"],
        "iteraciones": registro_final["iteracion"],
        "motivo_terminacion": registro_final["motivo_terminacion"],
    }
    figuras = generar_todas_las_figuras(
        fn,
        historial_alpha1,
        historial_alpha2,
        p0=p0,
        vector_v=vector_v,
        label_alpha1=f"alpha={params.alpha_1}",
        label_alpha2=f"alpha={params.alpha_2}",
        h=params.h,
    )
    return ResultadoSimulacion(resultados=resultados, figuras=figuras)


ResultadoEjecutor = Callable[[Parametros], ResultadoSimulacion]
Exportador = Callable[["Figure", Path], Path]


def etiquetas_resultado_final(motivo: object) -> dict[str, str]:
    """Traduce las claves históricas a etiquetas según el motivo de paro."""
    if motivo == "convergencia":
        # El objetivo cuadrático es estrictamente convexo para beta >= 0.
        return {
            "punto_minimo": "Punto mínimo estimado",
            "costo_minimo": "Costo mínimo estimado",
        }
    return {
        "punto_minimo": "Punto final calculado",
        "costo_minimo": "Costo en el punto final",
    }


def _formatear_resultado(dato: object) -> str:
    if dato is None:
        return "—"
    if isinstance(dato, (tuple, list)):
        return f"({', '.join(_formatear_resultado(valor) for valor in dato)})"
    if not isinstance(dato, Real) or isinstance(dato, Integral):
        return str(dato)
    if dato == 0:
        return "0"
    if math.isfinite(dato) and (abs(dato) < 1e-6 or abs(dato) >= 1e9):
        mantisa, exponente = f"{dato:.6e}".split("e")
        return f"{mantisa.rstrip('0').rstrip('.')}e{int(exponente)}"
    return f"{dato:.6f}".rstrip("0").rstrip(".")


class InterfazGreenCloud:
    """Construye la ventana y presenta datos recibidos del motor externo."""

    GRUPOS = (
        ("Carga inicial", (("x0", "Utilización CPU x0 (%)"), ("y0", "Ancho de banda y0 (%)"))),
        ("Dirección", (("vx", "Componente vx"), ("vy", "Componente vy"))),
        ("Configuración numérica", (("h", "Paso h"), ("alpha_1", "Tasa alpha_1"),
                                    ("alpha_2", "Tasa alpha_2"), ("tolerancia", "Tolerancia"),
                                    ("max_iteraciones", "Máximo de iteraciones"))),
        ("Modelo", (("beta", "Ponderación ambiental beta"),
                    ("umbral_critico", "Umbral crítico (%)"))),
    )
    RESULTADOS = (
        ("costo_inicial", "Costo inicial"),
        ("derivada_x", "Derivada parcial x"),
        ("derivada_y", "Derivada parcial y"),
        ("gradiente", "Vector gradiente"),
        ("norma_gradiente", "Norma gradiente"),
        ("vector_unitario", "Vector unitario"),
        ("derivada_direccional", "Derivada direccional"),
        ("estado_critico", "Estado crítico"),
        ("punto_minimo", "Punto final calculado"),
        ("costo_minimo", "Costo en el punto final"),
        ("iteraciones", "Iteraciones ejecutadas"),
        ("motivo_terminacion", "Motivo de terminación"),
    )
    PESTANAS = (
        ("superficie", "Superficie 3D"),
        ("curvas", "Curvas de nivel"),
        ("convergencia", "Convergencia"),
    )
    NOMBRES_EXPORTACION = {
        "superficie": "superficie_3d.png",
        "curvas": "curvas_nivel.png",
        "convergencia": "convergencia.png",
    }

    def __init__(self, raiz, ejecutor: ResultadoEjecutor | None = None,
                 exportador: Exportador | None = None) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.raiz = raiz
        self.ejecutor = ejecutor
        self.exportador = exportador
        self.variables = {nombre: tk.StringVar(raiz, value=valor)
                          for nombre, valor in textos_predeterminados().items()}
        self.etiquetas_finales = {}
        self.valores_resultado: dict[str, tk.StringVar] = {}
        self.metricas: dict[str, tk.StringVar] = {}
        self.marcos_figura: dict[str, ttk.Frame] = {}
        self.figuras: dict[str, Figure] = {}
        self._tamanos_figura: dict[str, tuple[float, float]] = {}
        self._rect_superficie: tuple[float, float, float, float] | None = None
        self.estado = tk.StringVar(raiz, value="Listo para configurar la simulación.")
        self.estado_ambiental = tk.StringVar(raiz, value="Estado Operativo Normal")
        self._suspender_invalidacion = False
        raiz.title("Green Cloud | Simulador de Optimización")
        raiz.geometry("1360x980")
        raiz.minsize(1050, 720)
        self._estilos(ttk)
        self._construir(tk, ttk)
        self._actualizar_estado_ambiental()
        for variable in self.variables.values():
            variable.trace_add("write", self._entradas_cambiaron)
        raiz.protocol("WM_DELETE_WINDOW", self.cerrar)

    def _estilos(self, ttk) -> None:
        estilo = ttk.Style(self.raiz)
        if "clam" in estilo.theme_names():
            estilo.theme_use("clam")
        estilo.configure(".", font=("Segoe UI", 10))
        estilo.configure("Fondo.TFrame", background="#f3f6f4")
        estilo.configure("Principal.TFrame", background="#f3f6f4")
        estilo.configure("Sidebar.TFrame", background="#153a30")
        estilo.configure("Cabecera.TFrame", background="#102f27")
        estilo.configure("Marca.TLabel", background="#102f27", foreground="white",
                         font=("Segoe UI", 21, "bold"))
        estilo.configure("Subtitulo.TLabel", background="#102f27", foreground="#c7ded3",
                         font=("Segoe UI", 10))
        estilo.configure("Seccion.TLabel", background="#f3f6f4", foreground="#173b30",
                         font=("Segoe UI", 16, "bold"))
        estilo.configure("Descripcion.TLabel", background="#f3f6f4", foreground="#66756e",
                         font=("Segoe UI", 9))
        estilo.configure("AlertaCritica.TLabel", background="#fde9e7", foreground="#a52820",
                         font=("Segoe UI", 10, "bold"), padding=(12, 9))
        estilo.configure("AlertaNormal.TLabel", background="#e4f3e8", foreground="#21633c",
                         font=("Segoe UI", 10, "bold"), padding=(12, 9))
        estilo.configure("AlertaNeutra.TLabel", background="#edf0ee", foreground="#56645d",
                         font=("Segoe UI", 10, "bold"), padding=(12, 9))
        estilo.configure("Sidebar.TLabel", background="#153a30", foreground="#edf5f0")
        estilo.configure("SidebarTitulo.TLabel", background="#153a30", foreground="white",
                         font=("Segoe UI", 15, "bold"))
        estilo.configure("SidebarAyuda.TLabel", background="#153a30", foreground="#b8d0c3",
                         font=("Segoe UI", 9))
        estilo.configure("Sidebar.TLabelframe", background="#153a30", bordercolor="#376253",
                         relief="solid", borderwidth=1)
        estilo.configure("Sidebar.TLabelframe.Label", background="#153a30",
                         foreground="#bce4ce", font=("Segoe UI", 9, "bold"))
        estilo.configure("Sidebar.TEntry", padding=(7, 6), fieldbackground="#f8fbf9",
                         foreground="#183b30")
        estilo.configure("Accion.TButton", font=("Segoe UI", 10, "bold"),
                         padding=(10, 9), background="#39a66b", foreground="white")
        estilo.map("Accion.TButton",
                   background=[("active", "#2d8e5a"), ("disabled", "#779486")],
                   foreground=[("disabled", "#e7eee9")])
        estilo.configure("Secundario.TButton", padding=(8, 7))
        estilo.configure("Tarjeta.TFrame", background="white", relief="solid",
                         borderwidth=1, bordercolor="#dce5df")
        estilo.configure("TarjetaTitulo.TLabel", background="white", foreground="#65756c",
                         font=("Segoe UI", 9, "bold"))
        estilo.configure("TarjetaValor.TLabel", background="white", foreground="#176b4e",
                         font=("Segoe UI", 18, "bold"))
        estilo.configure("Resultados.TLabelframe", background="#f3f6f4",
                         bordercolor="#dce5df", relief="solid", borderwidth=1)
        estilo.configure("Resultados.TLabelframe.Label", background="#f3f6f4",
                         foreground="#173b30", font=("Segoe UI", 10, "bold"))
        estilo.configure("ResultadoNombre.TLabel", background="#f3f6f4",
                         foreground="#65756c", font=("Segoe UI", 9))
        estilo.configure("ResultadoValor.TLabel", background="#f3f6f4",
                         foreground="#176b4e", font=("Segoe UI", 9, "bold"))
        estilo.configure("TNotebook", background="#f3f6f4", borderwidth=0, tabmargins=(0, 5, 0, 0))
        estilo.configure("TNotebook.Tab", padding=(16, 9), font=("Segoe UI", 9, "bold"))
        estilo.map("TNotebook.Tab", background=[("selected", "white")],
                   foreground=[("selected", "#176b4e"), ("!selected", "#52665b")])
        estilo.configure("Estado.TLabel", background="#e4eee8", foreground="#244c3b",
                         padding=(14, 8), font=("Segoe UI", 9))

    def _construir(self, tk, ttk) -> None:
        raiz = self.raiz
        raiz.configure(background="#f3f6f4")
        raiz.rowconfigure(1, weight=1)
        raiz.columnconfigure(0, weight=1)
        cabecera = ttk.Frame(raiz, style="Cabecera.TFrame", padding=(24, 14))
        cabecera.grid(row=0, column=0, sticky="ew")
        ttk.Label(cabecera, text="Green Cloud", style="Marca.TLabel").pack(anchor="w")
        ttk.Label(
            cabecera,
            text="Optimización de costo y huella de carbono · Simulador académico",
            style="Subtitulo.TLabel",
        ).pack(anchor="w", pady=(2, 0))
        cuerpo = ttk.Frame(raiz, style="Fondo.TFrame")
        cuerpo.grid(row=1, column=0, sticky="nsew")
        cuerpo.rowconfigure(0, weight=1)
        cuerpo.columnconfigure(1, weight=1)
        configuracion = ttk.Frame(cuerpo, style="Sidebar.TFrame", padding=16)
        configuracion.grid(row=0, column=0, sticky="nsew")
        presentacion = ttk.Frame(cuerpo, style="Principal.TFrame", padding=(22, 12, 22, 10))
        presentacion.grid(row=0, column=1, sticky="nsew")
        self.canvas_parametros = self._panel_configuracion(configuracion, tk, ttk)
        self._panel_presentacion(presentacion, tk, ttk)
        for evento in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            raiz.bind(evento, self._desplazar_con_rueda, add="+")
        ttk.Label(raiz, textvariable=self.estado, style="Estado.TLabel", anchor="w").grid(
            row=2, column=0, sticky="ew")

    def _zona_desplazable(self, padre, fila, tk, ttk, *, fondo, estilo):
        padre.rowconfigure(fila, weight=1)
        lienzo = tk.Canvas(padre, background=fondo, highlightthickness=0, width=1, height=1)
        barra = ttk.Scrollbar(padre, orient="vertical", command=lienzo.yview)
        lienzo.configure(yscrollcommand=barra.set)
        lienzo.grid(row=fila, column=0, sticky="nsew")
        barra.grid(row=fila, column=1, sticky="ns")
        interior = ttk.Frame(lienzo, style=estilo)
        ventana = lienzo.create_window((0, 0), window=interior, anchor="nw")
        interior.bind("<Configure>", lambda _e: lienzo.configure(scrollregion=lienzo.bbox(ventana)))
        lienzo.bind("<Configure>", lambda e: lienzo.itemconfigure(ventana, width=e.width))
        return lienzo, interior

    def _desplazar_con_rueda(self, evento) -> None:
        widget = self.raiz.winfo_containing(evento.x_root, evento.y_root)
        while widget is not None:
            if widget in (self.canvas_parametros, self.canvas_panel_principal):
                if evento.num in (4, 5):
                    pasos = -1 if evento.num == 4 else 1
                elif evento.delta:
                    pasos = -int(evento.delta / 120) or (-1 if evento.delta > 0 else 1)
                else:
                    return
                widget.yview_scroll(pasos, "units")
                return
            widget = widget.master

    def _panel_configuracion(self, padre, tk, ttk):
        padre.columnconfigure(0, weight=1)
        ttk.Label(padre, text="Parámetros", style="SidebarTitulo.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(
            padre,
            text="Define el punto de partida y el método de optimización.",
            style="SidebarAyuda.TLabel",
            wraplength=275,
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(3, 12))
        lienzo, interior = self._zona_desplazable(
            padre, 2, tk, ttk, fondo="#153a30", estilo="Sidebar.TFrame"
        )
        ancho_etiqueta = self.raiz.winfo_pixels("1.25i")
        for indice, (titulo, campos) in enumerate(self.GRUPOS):
            grupo = ttk.LabelFrame(interior, text=titulo, style="Sidebar.TLabelframe",
                                   padding=(10, 7))
            grupo.grid(row=indice, column=0, sticky="ew", padx=(0, 5), pady=(0, 9))
            grupo.columnconfigure(1, weight=1)
            for fila, (nombre, etiqueta) in enumerate(campos):
                ttk.Label(grupo, text=etiqueta, style="Sidebar.TLabel",
                          wraplength=ancho_etiqueta).grid(
                    row=fila, column=0, sticky="w", pady=4)
                entrada = ttk.Entry(grupo, textvariable=self.variables[nombre], width=12,
                                    style="Sidebar.TEntry", takefocus=True)
                entrada.grid(row=fila, column=1, sticky="ew", padx=(8, 0), pady=3)
                entrada.bind("<FocusIn>", lambda e: self._revelar_entrada(lienzo, e.widget))
        interior.columnconfigure(0, weight=1)
        interior.bind("<Configure>",
                      lambda _e: lienzo.configure(width=interior.winfo_reqwidth()), add="+")
        botones = ttk.Frame(padre, style="Sidebar.TFrame")
        botones.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(12, 0))
        botones.columnconfigure((0, 1), weight=1)
        ttk.Button(botones, text="Ejecutar simulación", style="Accion.TButton",
                   command=self.ejecutar).grid(row=0, column=0, columnspan=2, sticky="ew", pady=4)
        ttk.Button(botones, text="Restablecer", style="Secundario.TButton",
                   command=self.restablecer).grid(
            row=1, column=0, columnspan=2, sticky="ew", pady=4)
        self.boton_exportar = ttk.Button(
            botones, text="Exportar gráficas (300 dpi)", command=self.exportar
        )
        self.boton_exportar.grid(row=2, column=0, sticky="ew", padx=(0, 4), pady=4)
        self.boton_exportar.state(["disabled"])
        ttk.Button(botones, text="Salir", command=self.cerrar).grid(
            row=2, column=1, sticky="ew", padx=(4, 0), pady=4)
        return lienzo

    @staticmethod
    def _revelar_entrada(lienzo, entrada) -> None:
        y = entrada.winfo_rooty() - lienzo.winfo_rooty()
        final = y + entrada.winfo_height()
        visible = lienzo.winfo_height()
        if y < 0 or final > visible:
            desplazamiento = y if y < 0 else final - visible
            lienzo.yview_moveto((lienzo.canvasy(0) + desplazamiento) / lienzo.bbox("all")[3])

    def _panel_presentacion(self, padre, tk, ttk) -> None:
        padre.columnconfigure(0, weight=1)
        ttk.Label(padre, text="Panel de análisis", style="Seccion.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(
            padre,
            text="Explora el comportamiento del modelo y el avance de la optimización.",
            style="Descripcion.TLabel",
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 8))
        self.etiqueta_estado_ambiental = ttk.Label(
            padre,
            textvariable=self.estado_ambiental,
            style="AlertaNormal.TLabel",
            anchor="w",
        )
        self.etiqueta_estado_ambiental.grid(
            row=2, column=0, columnspan=2, sticky="ew", pady=(0, 10)
        )
        self.canvas_panel_principal, contenido = self._zona_desplazable(
            padre, 3, tk, ttk, fondo="#f3f6f4", estilo="Principal.TFrame"
        )
        self.contenido_panel_principal = contenido
        contenido.columnconfigure(0, weight=1)

        tarjetas = ttk.Frame(contenido, style="Principal.TFrame")
        tarjetas.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        for columna, (clave, titulo) in enumerate((
            ("costo_minimo", "COSTO FINAL"),
            ("iteraciones", "ITERACIONES USADAS"),
            ("convergencia", "CONVERGENCIA"),
        )):
            tarjetas.columnconfigure(columna, weight=1, uniform="metricas")
            tarjeta = ttk.Frame(tarjetas, style="Tarjeta.TFrame", padding=(12, 7))
            tarjeta.grid(row=0, column=columna, sticky="ew", padx=(0 if columna == 0 else 8, 0))
            ttk.Label(tarjeta, text=titulo, style="TarjetaTitulo.TLabel").pack(anchor="w")
            variable = tk.StringVar(self.raiz, value="—")
            self.metricas[clave] = variable
            valor = ttk.Label(tarjeta, textvariable=variable, style="TarjetaValor.TLabel")
            valor.pack(fill="x", pady=(3, 0))
            valor.bind("<Configure>", lambda e: e.widget.configure(wraplength=e.width))

        resultados = ttk.LabelFrame(
            contenido, text="Detalle de resultados", style="Resultados.TLabelframe", padding=8
        )
        resultados.grid(row=1, column=0, sticky="ew")
        self.frame_detalle = resultados
        celdas = []
        for clave, etiqueta in self.RESULTADOS:
            celda = ttk.Frame(resultados, style="Principal.TFrame")
            celdas.append(celda)
            nombre = ttk.Label(celda, text=etiqueta, style="ResultadoNombre.TLabel")
            if clave in ("punto_minimo", "costo_minimo"):
                self.etiquetas_finales[clave] = nombre
            nombre.pack(fill="x")
            variable = tk.StringVar(self.raiz, value="—")
            self.valores_resultado[clave] = variable
            valor = ttk.Label(celda, textvariable=variable, style="ResultadoValor.TLabel")
            valor.pack(fill="x")
            for etiqueta_celda in (nombre, valor):
                etiqueta_celda.bind("<Configure>", lambda e: e.widget.configure(wraplength=e.width))

        def distribuir_resultados(ancho):
            columnas = 4 if ancho >= self.raiz.winfo_pixels("6.25i") else 3
            filas = math.ceil(len(celdas) / columnas)
            resultados.columnconfigure(tuple(range(columnas)), weight=1, uniform="resultados")
            if columnas == 3:
                resultados.columnconfigure(3, weight=0, uniform="")
            for indice, celda in enumerate(celdas):
                columna, fila = divmod(indice, filas)
                celda.grid(row=fila, column=columna, sticky="new", padx=5, pady=2)

        distribuir_resultados(0)
        resultados.bind("<Configure>", lambda e: distribuir_resultados(e.width))
        pestanas = ttk.Notebook(contenido, width=1, height=1)
        pestanas.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        for clave, titulo in self.PESTANAS:
            marco = ttk.Frame(pestanas, padding=10, style="Fondo.TFrame")
            marco.rowconfigure(0, weight=1)
            marco.columnconfigure(0, weight=1)
            pestanas.add(marco, text=titulo)
            ttk.Label(marco, text="Ejecuta una simulación para visualizar esta gráfica.",
                      anchor="center", style="Descripcion.TLabel").grid(
                row=0, column=0, sticky="nsew")
            self.marcos_figura[clave] = marco

        def ajustar_altura_graficas(_evento):
            # La petición del Notebook se mantiene independiente de los lienzos TkAgg.
            alto_borde = pestanas.winfo_reqheight() - int(pestanas.cget("height"))
            alto_disponible = self.canvas_panel_principal.winfo_height() - alto_borde
            alto_preferido = max(self.raiz.winfo_pixels("3.35i"), alto_disponible - pestanas.winfo_y())
            alto = max(self.raiz.winfo_pixels("2.5i"), min(alto_preferido, alto_disponible))
            if alto != int(pestanas.cget("height")):
                pestanas.configure(height=alto)

        self.canvas_panel_principal.bind("<Configure>", ajustar_altura_graficas, add="+")
        pestanas.bind("<Configure>", ajustar_altura_graficas)

    def restablecer(self) -> None:
        self._suspender_invalidacion = True
        try:
            for nombre, texto in textos_predeterminados().items():
                self.variables[nombre].set(texto)
        finally:
            self._suspender_invalidacion = False
        self._invalidar_resultados()
        self.estado.set("Parámetros restablecidos.")

    def _entradas_cambiaron(self, *_args) -> None:
        if self._suspender_invalidacion:
            return
        self._invalidar_resultados()
        self.estado.set("Parámetros modificados. Ejecute para actualizar resultados.")

    def _invalidar_resultados(self) -> None:
        self.mostrar_resultados({})
        self._limpiar_figuras()
        self._actualizar_estado_ambiental()

    def _actualizar_estado_ambiental(self) -> None:
        try:
            parametros = validar_parametros(
                {nombre: variable.get() for nombre, variable in self.variables.items()}
            )
        except ValueError:
            self.estado_ambiental.set("Revisa los parámetros para evaluar el estado.")
            self.etiqueta_estado_ambiental.configure(style="AlertaNeutra.TLabel")
            return
        critico = (
            parametros.x0 > parametros.umbral_critico
            or parametros.y0 > parametros.umbral_critico
        )
        if critico:
            self.estado_ambiental.set("Alerta: Estado Crítico (CPU/Red > Umbral)")
            self.etiqueta_estado_ambiental.configure(style="AlertaCritica.TLabel")
        else:
            self.estado_ambiental.set("Estado Operativo Normal")
            self.etiqueta_estado_ambiental.configure(style="AlertaNormal.TLabel")

    def _limpiar_figuras(self) -> None:
        from tkinter import ttk

        tenia_figuras = bool(self.figuras)
        for marco in self.marcos_figura.values():
            for hijo in marco.winfo_children():
                hijo.destroy()
        if tenia_figuras:
            from matplotlib import pyplot as plt

            for figura in self.figuras.values():
                plt.close(figura)
        self.figuras.clear()
        self._tamanos_figura.clear()
        for marco in self.marcos_figura.values():
            ttk.Label(
                marco,
                text="Ejecuta una simulación para visualizar esta gráfica.",
                anchor="center",
                style="Descripcion.TLabel",
            ).grid(row=0, column=0, sticky="nsew")
        self.boton_exportar.state(["disabled"])

    def cerrar(self) -> None:
        self._limpiar_figuras()
        self.raiz.destroy()

    def ejecutar(self) -> None:
        try:
            parametros = validar_parametros(
                {nombre: variable.get() for nombre, variable in self.variables.items()}
            )
        except ValueError as error:
            self.estado.set(f"Parámetros inválidos: {error}")
            from tkinter import messagebox

            messagebox.showerror("Parámetros inválidos", str(error), parent=self.raiz)
            return
        self.estado.set("Parámetros válidos.")
        self.mostrar_resultados({})
        self._limpiar_figuras()
        if self.ejecutor is None:
            self.estado.set("Motor matemático pendiente. No se ejecutó la simulación.")
            return
        try:
            resultado = self.ejecutor(parametros)
            if not isinstance(resultado, ResultadoSimulacion):
                raise TypeError("El motor debe devolver ResultadoSimulacion.")
            self.mostrar_resultados(resultado.resultados)
            for clave, figura in resultado.figuras.items():
                self.mostrar_figura(clave, figura)
            self.canvas_panel_principal.yview_moveto(0)
        except Exception as error:
            self.mostrar_resultados({})
            self._limpiar_figuras()
            self.estado.set(f"Error de ejecución: {error}")
            from tkinter import messagebox

            messagebox.showerror("Error de simulación", str(error), parent=self.raiz)
            return
        motivo = resultado.resultados.get("motivo_terminacion")
        if motivo is not None and motivo != "convergencia":
            self.estado.set(f"Convergencia no alcanzada ({motivo}).")
        else:
            self.estado.set("Simulación finalizada.")

    def mostrar_resultados(self, resultados: Mapping[str, object]) -> None:
        """Muestra únicamente datos recibidos de una ejecución real."""
        for clave, etiqueta in etiquetas_resultado_final(
            resultados.get("motivo_terminacion")
        ).items():
            self.etiquetas_finales[clave].configure(text=etiqueta)
        for clave, variable in self.valores_resultado.items():
            variable.set(_formatear_resultado(resultados.get(clave)))
        for clave in ("costo_minimo", "iteraciones"):
            self.metricas[clave].set(self.valores_resultado[clave].get())
        convergio = resultados.get("convergio")
        if isinstance(convergio, bool):
            etiqueta_convergencia = "Sí" if convergio else "No"
        elif resultados.get("motivo_terminacion") is not None:
            etiqueta_convergencia = (
                "Sí" if resultados["motivo_terminacion"] == "convergencia" else "No"
            )
        else:
            etiqueta_convergencia = "—"
        self.metricas["convergencia"].set(etiqueta_convergencia)
        estado_critico = resultados.get("estado_critico")
        if isinstance(estado_critico, str):
            es_critico = estado_critico != "Normal"
            self.estado_ambiental.set(
                "Alerta: Estado Crítico (CPU/Red > Umbral)"
                if es_critico else "Estado Operativo Normal"
            )
            self.etiqueta_estado_ambiental.configure(
                style="AlertaCritica.TLabel" if es_critico else "AlertaNormal.TLabel"
            )
        elif isinstance(estado_critico, bool):
            self.estado_ambiental.set(
                "Alerta: Estado Crítico (CPU/Red > Umbral)"
                if estado_critico else "Estado Operativo Normal"
            )
            self.etiqueta_estado_ambiental.configure(
                style="AlertaCritica.TLabel" if estado_critico else "AlertaNormal.TLabel"
            )
        else:
            self._actualizar_estado_ambiental()

    def mostrar_figura(self, pestana: str, figura: Figure, *, barra: bool = True) -> None:
        """Incrusta una figura existente, reemplazando el lienzo anterior."""
        from matplotlib.figure import Figure as FigureReal
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.layout_engine import PlaceHolderLayoutEngine, TightLayoutEngine
        from matplotlib import pyplot as plt

        if pestana not in self.marcos_figura:
            raise ValueError(f"Pestaña desconocida: {pestana}.")
        if not isinstance(figura, FigureReal):
            raise TypeError("Se requiere una figura Matplotlib real.")
        marco = self.marcos_figura[pestana]
        anterior = self.figuras.get(pestana)
        for hijo in marco.winfo_children():
            hijo.destroy()
        if anterior is not figura:
            self._tamanos_figura[pestana] = tuple(figura.get_size_inches())
        plt.close(figura)
        distribucion = figura.get_layout_engine()
        if (distribucion is None or isinstance(distribucion, PlaceHolderLayoutEngine)) and all(
            eje.get_axes_locator() is None for eje in figura.axes
        ):
            figura.set_layout_engine("tight")
            distribucion = figura.get_layout_engine()
        lienzo = FigureCanvasTkAgg(figura, master=marco)
        widget = lienzo.get_tk_widget()
        widget.grid(row=0, column=0, sticky="nsew")

        def sincronizar_dpi(evento):
            # TkAgg actualiza el DPI al mostrar la pestaña, aunque grid no cambie el tamaño.
            ancho, alto = evento.widget.winfo_width(), evento.widget.winfo_height()
            evento.widget.event_generate("<Configure>", width=ancho, height=alto)

        widget.bind("<Map>", sincronizar_dpi, add="+")
        if (pestana == "superficie" and figura.axes and figura.axes[0].name == "3d"
                and isinstance(distribucion, TightLayoutEngine)):
            if anterior is not figura:
                self._rect_superficie = distribucion.get()["rect"]

            def ajustar_superficie(evento):
                # Centra la superficie y su barra de color, reservando espacio para los ejes.
                margen = max(0, (1 - 1.4 * evento.height / evento.width) / 2)
                distribucion.set(rect=(margen, 0.04, 1 - margen, 1))

            widget.bind("<Configure>", ajustar_superficie, add="+")
        elif pestana == "superficie":
            self._rect_superficie = None
        if barra:
            herramientas = NavigationToolbar2Tk(lienzo, marco, pack_toolbar=False)
            herramientas.update()
            herramientas.grid(row=1, column=0, sticky="ew")
        lienzo.draw_idle()
        self.figuras[pestana] = figura
        self.boton_exportar.state(["!disabled"])

    def exportar(self) -> None:
        if not self.figuras:
            self.estado.set("Exportación pendiente: no hay figuras disponibles.")
            return
        destino = Path(__file__).resolve().parent / "latex" / "figuras"
        tamanos_pantalla = {
            clave: figura.get_size_inches() for clave, figura in self.figuras.items()
        }
        superficie = self.figuras.get("superficie")
        distribucion = superficie.get_layout_engine() if superficie is not None else None
        rect_pantalla = None
        try:
            # TkAgg cambia el tamaño físico al ajustar el lienzo a la ventana.
            for clave, figura in self.figuras.items():
                figura.set_size_inches(self._tamanos_figura[clave], forward=False)
            if distribucion is not None and self._rect_superficie is not None:
                rect_pantalla = distribucion.get()["rect"]
                distribucion.set(rect=self._rect_superficie)
            if self.exportador is None:
                from graficas import exportar_todas_figuras

                exportar_todas_figuras(self.figuras, destino, dpi=300)
            else:
                faltantes = self.NOMBRES_EXPORTACION.keys() - self.figuras.keys()
                if faltantes:
                    raise ValueError(
                        f"Faltan gráficas requeridas: {', '.join(sorted(faltantes))}"
                    )
                destino.mkdir(parents=True, exist_ok=True)
                for clave, nombre in self.NOMBRES_EXPORTACION.items():
                    self.exportador(self.figuras[clave], destino / nombre)
        except Exception as error:
            self.estado.set(f"Error al exportar gráficas: {error}")
            from tkinter import messagebox

            messagebox.showerror("Error de exportación", str(error), parent=self.raiz)
            return
        finally:
            if rect_pantalla is not None:
                distribucion.set(rect=rect_pantalla)
            for clave, figura in self.figuras.items():
                figura.set_size_inches(tamanos_pantalla[clave], forward=False)
                figura.canvas.draw_idle()
        self.estado.set(f"Gráficas exportadas a {destino} (300 dpi).")


def iniciar_interfaz(ejecutor: ResultadoEjecutor | None = None,
                     exportador: Exportador | None = None) -> int:
    """Abre la aplicación solo al llamarse explícitamente."""
    try:
        import tkinter as tk
    except ImportError:
        print("No se pudo iniciar Green Cloud: Tkinter no está disponible.")
        return 1
    try:
        raiz = tk.Tk()
    except tk.TclError as error:
        print(f"No se pudo abrir la interfaz gráfica: {error}")
        return 1
    try:
        InterfazGreenCloud(raiz, ejecutor=ejecutor, exportador=exportador)
    except Exception as error:
        raiz.destroy()
        print(f"No se pudo iniciar la interfaz: {error}")
        return 1
    raiz.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(iniciar_interfaz())
