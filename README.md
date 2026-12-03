# Green Cloud — Optimización de recursos en servidores Cloud

Proyecto final de Cálculo Vectorial de la Universidad Politécnica de Chiapas, Ingeniería en Tecnologías de la Información e Innovación Digital. La opción C estudia la optimización de recursos en servidores Cloud. El objetivo es analizar cómo cambia el costo al modificar la utilización de CPU y ancho de banda y aplicar descenso del gradiente para encontrar una configuración de menor costo.

El modelo y sus coeficientes son sintéticos y tienen fines académicos.

## Funcionalidades

El motor matemático implementa derivadas parciales mediante diferencias finitas, gradiente, normalización, derivada direccional, verificación de su acotación, dirección tangente a curvas de nivel y descenso del gradiente. Se comparan dos tasas de aprendizaje.

La CLI ejecuta la simulación predeterminada, imprime sus resultados y exporta tres figuras. La interfaz gráfica adaptable permite configurar los parámetros, ejecutar, consultar métricas y gráficas, restablecer valores y exportar. Al cambiar un parámetro invalida los resultados anteriores. La verificación de acotación y la función de dirección tangente están disponibles en el motor. La tangente también aparece en la gráfica de curvas de nivel.

## Modelo matemático

Las variables $x$ e $y$ representan porcentajes de utilización de CPU y ancho de banda, con $x,y \in [0,100]$. La ponderación ambiental cumple $\beta\geq 0$:

$$C_{\mathrm{elec}}(x,y)=1000+0.3x^2+0.5y^2+0.1xy-20x-32y$$

$$E(x,y)=0.2x^2+0.3y^2+0.1xy$$

$$C_\beta(x,y)=C_{\mathrm{elec}}(x,y)+\beta E(x,y)$$

Los coeficientes son parámetros sintéticos del modelo, sin unidades físicas calibradas. Las derivadas parciales indican el cambio local del objetivo al variar una coordenada y mantener fija la otra. En el interior, la derivada parcial en $x$ se aproxima por

$$\frac{\partial f}{\partial x}(x,y)\approx\frac{f(x+h,y)-f(x-h,y)}{2h}$$

Se utiliza la fórmula análoga para $y$. En las fronteras se emplean diferencias unilaterales de segundo orden cuando el paso permite evaluar puntos dentro del dominio.

$$\nabla f=(\partial f/\partial x,\partial f/\partial y),\quad
D_{\mathbf u}f=\nabla f\cdot\mathbf u,\quad
\mathbf u=\frac{\mathbf v}{\lVert\mathbf v\rVert}$$

El gradiente apunta hacia el mayor incremento local y su norma mide su intensidad. La derivada direccional mide el cambio local en la dirección elegida. Para una dirección unitaria, $-\lVert\nabla f\rVert\leq D_{\mathbf u}f\leq\lVert\nabla f\rVert$. La dirección tangente se obtiene normalizando $(-f_y,f_x)$ para un gradiente no nulo. Su derivada direccional es cero en el punto de tangencia, por lo que el cambio de primer orden es nulo. Un paso rectilíneo finito puede cambiar el costo. Al seguir la curva de nivel, el costo se mantiene constante.

El descenso utiliza el gradiente numérico:

$$\mathbf p_{k+1}=\mathbf p_k-\alpha\nabla C_\beta(\mathbf p_k)$$

El historial comienza en la iteración cero. Los motivos de terminación son convergencia, máximo de iteraciones, salida del dominio y divergencia. Una propuesta fuera del dominio no se evalúa ni se registra. La divergencia se declara tras tres aumentos consecutivos del costo superiores al margen numérico; valores no finitos o pasos sin resolución generan errores.

## Tecnologías y estructura

La ejecución se verificó con Python 3.13.14, NumPy 2.5.5 y Matplotlib 3.11.2. `requirements.txt` declara NumPy y Matplotlib sin fijar versiones; Tkinter, ttk y unittest forman parte de la biblioteca estándar, aunque Tkinter puede requerir un paquete del sistema. No hay una versión mínima de Python declarada ni una matriz de compatibilidad verificada.

```text
green-cloud/
├── main.py                  # CLI y selección de GUI
├── interfaz.py              # parámetros, orquestación y ventana
├── calculo_vectorial.py     # modelo y métodos numéricos
├── graficas.py              # figuras científicas y exportación
├── requirements.txt         # dependencias Python
├── README_GRAFICAS.md       # detalles de visualización
├── tests/                   # pruebas del motor, gráficas, interfaz y CLI
└── latex/
    ├── reporte_final.tex    # fuente del informe
    ├── reporte_final.pdf    # informe
    ├── referencias.bib
    └── figuras/             # figuras del informe y destino de PNG
```

`main.py` invoca el ejecutor de `interfaz.py`, que utiliza `calculo_vectorial.py` para las métricas y los historiales y `graficas.py` para crear las figuras. La interfaz presenta los resultados y embebe las figuras de Matplotlib.

## Instalación y ejecución

En Windows PowerShell, con Python y Tkinter disponibles:

```console
git clone https://github.com/253418-m/green-cloud.git
cd green-cloud
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
python main.py --gui
python main.py --help
```

En Linux y macOS, crea y activa el entorno con `python3 -m venv .venv` y `source .venv/bin/activate`; después utiliza los comandos `python` anteriores. La creación del entorno y la instalación desde cero no se verificaron durante esta auditoría; se utilizó el entorno existente.

Ejecuta los comandos desde la raíz del proyecto. La CLI usa los parámetros predeterminados e imprime los resultados. Consulta las rutas de exportación en la sección de gráficas. La opción `--gui` abre la interfaz configurable; también se puede iniciar con `python interfaz.py`. La GUI valida las entradas, muestra errores y permite ejecutar, restablecer, exportar y salir. `--help` muestra las opciones y termina sin simular.

## Parámetros

Todos los números deben ser finitos. La CLI emplea estos valores predeterminados.

| Parámetro | Significado | Predeterminado | Restricción |
| --- | --- | --- | --- |
| `x0` | CPU inicial (%) | 80 | [0, 100] |
| `y0` | Ancho de banda inicial (%) | 70 | [0, 100] |
| `vx`, `vy` | Componentes de la dirección | 3, 4 | Vector no nulo |
| `h` | Paso de diferencias finitas para el cálculo, el campo de gradientes y la tangente | 0.001 | Positivo y compatible con el dominio y la precisión |
| `alpha_1`, `alpha_2` | Tasas de aprendizaje | 0.2, 0.5 | Positivas |
| `beta` | Ponderación ambiental | 1 | No negativa |
| `tolerancia` | Umbral de norma del gradiente | 0.000001 | Positiva |
| `max_iteraciones` | Máximo de actualizaciones | 1000 | Entero positivo |
| `umbral_critico` | Umbral de alerta CPU o red (%) | 75 | [0, 100] |

La alerta es crítica cuando alguna utilización inicial supera estrictamente el umbral. El umbral solo afecta la alerta. La ponderación `beta` cambia el objetivo y las gráficas. El vector de dirección afecta la derivada direccional y su flecha. El mismo `h` se utiliza en el cálculo numérico, el descenso, el campo de gradientes y la tangente. Las tasas, la tolerancia y el máximo de iteraciones determinan los historiales.

El punto final y las métricas de optimización corresponden a `alpha_1`. La gráfica de convergencia compara ambos historiales. La CLI y la GUI muestran «Punto mínimo estimado» y «Costo mínimo estimado» si el descenso converge. En los demás casos muestran «Punto final calculado», «Costo en el punto final» y «Convergencia no alcanzada», además de las iteraciones y el motivo de terminación.

## Ejemplo con valores predeterminados

Una ejecución del motor con `Parametros()` produjo estos valores redondeados:

| Resultado | Valor |
| --- | --- |
| Punto inicial | (80, 70) |
| Costo inicial | 5400 |
| Derivadas parciales | (74, 96) |
| Gradiente y norma | (74, 96), 121.210561 |
| Vector unitario | (0.6, 0.8) |
| Derivada direccional | 121.2 |
| Estado crítico | Sí: CPU inicial 80 > 75 |
| Punto final con `alpha_1` | (16.410257, 17.948718) |
| Costo final | 548.717949 |
| Iteraciones y motivo | 85, convergencia |
| Reducción de costo | 89.838557 % |

La reducción es $(C_{inicial}-C_{final})/C_{inicial}\times100$. Para $\beta=1$, el mínimo analítico interior es $(640/39, 700/39)$ y el punto calculado lo aproxima. Esta reducción corresponde a la función objetivo sintética, no a un ahorro económico o energético medido. Los resultados dependen de los parámetros y la precisión numérica.

## Gráficas científicas

- **[Superficie 3D y trayectoria](latex/figuras/superficie_3d.png)**: CPU y red son los ejes horizontales; la altura y el color representan el objetivo. Rojo indica el inicio, verde el final y negro la trayectoria de la primera tasa.
- **[Curvas de nivel y campo gradiente](latex/figuras/curvas_nivel.png)**: el color y las curvas representan el objetivo sobre CPU y red. Incluye trayectoria negra, inicio rojo, gradientes blancos, tangente naranja y dirección unitaria cian; los ejes mantienen escala 1:1 entre 0 y 100.
- **[Convergencia](latex/figuras/convergencia.png)** compara el objetivo frente a la iteración para ambas tasas y marca sus motivos de terminación.

La CLI exporta automáticamente a `latex/figuras` respecto al directorio de trabajo e informa la ruta absoluta de cada archivo. La GUI guarda en `latex/figuras` dentro del proyecto e informa esa ruta absoluta, aunque se inicie desde otra carpeta. Ambas exportan a 300 dpi y pueden sobrescribir los PNG enlazados arriba. Consulta [README_GRAFICAS.md](README_GRAFICAS.md) para más detalles sobre la visualización.

## Pruebas

Desde la raíz:

```console
python -m unittest discover -s tests -v
```

La ejecución local en PowerShell de Windows confirmó 80 pruebas exitosas, 0 fallidas y 0 omitidas. Las pruebas gráficas pueden omitirse cuando Tkinter o una pantalla no están disponibles.

## Alcance y limitaciones

Las funciones representan un ejemplo académico sin mediciones reales de infraestructura, precios ni emisiones. El descenso depende de la tasa y la tolerancia, puede divergir o terminar al intentar salir del dominio y no proyecta el paso sobre sus fronteras. Las diferencias finitas dependen de un paso válido y de la precisión numérica. Los resultados no constituyen una validación en producción.

## Reporte técnico

La [fuente LaTeX](latex/reporte_final.tex) incorpora las correcciones sobre la orquestación en `interfaz.py` y la interpretación local de la tangente. El [PDF disponible](latex/reporte_final.pdf) corresponde a la compilación anterior. Para regenerarlo, ejecuta `pdflatex -halt-on-error reporte_final.tex` dos veces desde `latex/`, con las figuras en `figuras/` y los paquetes declarados en la fuente.

## Integrantes

Según el reporte: Miguel Ángel Ramírez Molina, Alexander Arroyo Ruiz, Alessandra De Los Santos Beltrán y Aíko Yamileth Del Valle Gutiérrez.

## Referencias

El reporte incluye una bibliografía manual. [referencias.bib](latex/referencias.bib) conserva las mismas fuentes en formato BibTeX.
