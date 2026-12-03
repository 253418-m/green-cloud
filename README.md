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

El gradiente apunta hacia el mayor incremento local y su norma mide su intensidad; la derivada direccional mide el cambio local en la dirección elegida. Para una dirección unitaria, $-\lVert\nabla f\rVert\leq D_{\mathbf u}f\leq\lVert\nabla f\rVert$. La dirección tangente se obtiene normalizando $(-f_y,f_x)$ para un gradiente no nulo. El descenso utiliza el gradiente numérico:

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

En Linux y macOS, crea y activa el entorno con `python3 -m venv .venv` y `source .venv/bin/activate`; después utiliza los comandos `python` anteriores. La creación del entorno y la instalación desde cero no se verificaron durante esta auditoría; se utilizó el entorno existente. La CLI ejecuta los valores predeterminados, imprime los resultados y exporta PNG a `latex/figuras`, ruta relativa al directorio de trabajo. Ejecuta el comando desde la raíz. La exportación sobrescribe archivos con los mismos nombres. La opción `--gui` abre la interfaz configurable; también se puede iniciar con `python interfaz.py`. La GUI valida las entradas, muestra errores y permite ejecutar, restablecer, exportar y salir. `--help` muestra las opciones y termina sin simular.

## Parámetros

Todos los números deben ser finitos. La CLI emplea estos valores predeterminados.

| Parámetro | Significado | Predeterminado | Restricción |
| --- | --- | --- | --- |
| `x0` | CPU inicial (%) | 80 | [0, 100] |
| `y0` | Ancho de banda inicial (%) | 70 | [0, 100] |
| `vx`, `vy` | Componentes de la dirección | 3, 4 | Vector no nulo |
| `h` | Paso de diferencias finitas | 0.001 | Positivo y compatible con el dominio y la precisión |
| `alpha_1`, `alpha_2` | Tasas de aprendizaje | 0.2, 0.5 | Positivas |
| `beta` | Ponderación ambiental | 1 | No negativa |
| `tolerancia` | Umbral de norma del gradiente | 0.000001 | Positiva |
| `max_iteraciones` | Máximo de actualizaciones | 1000 | Entero positivo |
| `umbral_critico` | Umbral de alerta CPU o red (%) | 75 | [0, 100] |

La alerta es crítica cuando alguna utilización inicial supera estrictamente el umbral y no modifica el descenso. `beta` cambia el objetivo y las gráficas; el vector de dirección afecta la derivada direccional y su flecha; `h` afecta las derivadas y el descenso, mientras que el campo dibujado usa un paso fijo de 0.001. Las tasas, tolerancia y máximo determinan los historiales. El punto final y las métricas corresponden a `alpha_1`; la gráfica compara ambos historiales. Aunque la aplicación los llama «mínimo», son el último punto y costo registrados: si el descenso no converge no se garantiza que sean un mínimo.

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

La CLI exporta automáticamente y la GUI ofrece un botón de exportación a 300 dpi. Ambas usan una ruta relativa al directorio de trabajo. La GUI informa una ruta basada en la ubicación del programa, que puede diferir del destino real si se inicia desde otro directorio. Los nombres son `superficie_3d.png`, `curvas_nivel.png` y `convergencia.png`. Consulta [README_GRAFICAS.md](README_GRAFICAS.md) para detalles de visualización.

## Pruebas

Desde la raíz:

```console
python -m unittest discover -s tests -v
```

La ejecución local en PowerShell de Windows confirmó 75 pruebas exitosas, 0 fallidas y 0 omitidas. Las pruebas gráficas pueden omitirse cuando Tkinter o una pantalla no están disponibles.

## Alcance y limitaciones

Las funciones representan un ejemplo académico sin mediciones reales de infraestructura, precios ni emisiones. El descenso depende de la tasa y la tolerancia, puede divergir o terminar al intentar salir del dominio y no proyecta el paso sobre sus fronteras. Las diferencias finitas dependen de un paso válido y de la precisión numérica. Los resultados no constituyen una validación en producción.

## Reporte técnico

Consulta el [reporte final en PDF](latex/reporte_final.pdf), su [fuente LaTeX](latex/reporte_final.tex) y las [referencias BibTeX](latex/referencias.bib). El documento incluye las figuras enlazadas arriba y una bibliografía manual; BibTeX conserva las mismas fuentes. Para compilarlo se requiere una distribución LaTeX con los paquetes declarados: desde `latex/`, ejecuta `pdflatex reporte_final.tex` dos veces. La compilación no se verificó en esta auditoría.

Una semblanza opcional del informe menciona `simulacion.py`, archivo que no existe en esta versión: la orquestación está en `interfaz.py`.

## Integrantes

Según el reporte: Miguel Ángel Ramírez Molina, Alexander Arroyo Ruiz, Alessandra De Los Santos Beltrán y Aíko Yamileth Del Valle Gutiérrez.

## Referencias

Las referencias completas están en el [reporte](latex/reporte_final.pdf) y en [referencias.bib](latex/referencias.bib).
