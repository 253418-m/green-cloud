# Green Cloud — Optimización de recursos en servidores Cloud

Proyecto final de Cálculo Vectorial de la Universidad Politécnica de Chiapas, Ingeniería en Tecnologías de la Información e Innovación Digital. La opción C estudia la optimización de recursos en servidores Cloud. El objetivo es analizar cómo cambia el costo al modificar la utilización de CPU y ancho de banda y aplicar descenso del gradiente para encontrar una configuración de menor costo.

El modelo y sus coeficientes son sintéticos y tienen fines académicos. La entrega está prevista para el 3 de diciembre de 2026.

## Funcionalidades

El motor matemático implementa derivadas parciales mediante diferencias finitas, gradiente, normalización, derivada direccional, verificación de su acotación, dirección tangente a curvas de nivel y descenso del gradiente. Se comparan dos tasas de aprendizaje.

La CLI ejecuta la simulación predeterminada, imprime sus resultados y exporta tres figuras. La interfaz gráfica adaptable permite configurar los parámetros, ejecutar, consultar métricas y gráficas, restablecer valores y exportar. Al cambiar un parámetro invalida los resultados anteriores. La verificación de acotación y la función de dirección tangente están disponibles en el motor. La tangente también aparece en la gráfica de curvas de nivel.

## Modelo matemático

Las variables $x$ e $y$ representan porcentajes de utilización de CPU y ancho de banda, con $x,y \in [0,100]$. La ponderación ambiental cumple $\beta\geq 0$:

$$C_{\mathrm{elec}}(x,y)=1000+0.3x^2+0.5y^2+0.1xy-20x-32y$$

$$E(x,y)=0.2x^2+0.3y^2+0.1xy$$

$$C_\beta(x,y)=C_{\mathrm{elec}}(x,y)+\beta E(x,y)$$

En el interior, la derivada parcial en $x$ se aproxima por

$$\frac{\partial f}{\partial x}(x,y)\approx\frac{f(x+h,y)-f(x-h,y)}{2h}$$

Se utiliza la fórmula análoga para $y$. En las fronteras se emplean diferencias unilaterales de segundo orden cuando el paso permite evaluar puntos dentro del dominio.

$$\nabla f=(\partial f/\partial x,\partial f/\partial y),\quad
D_{\mathbf u}f=\nabla f\cdot\mathbf u,\quad
\mathbf u=\frac{\mathbf v}{\lVert\mathbf v\rVert}$$

Para una dirección unitaria, $-\lVert\nabla f\rVert\leq D_{\mathbf u}f\leq\lVert\nabla f\rVert$. La dirección tangente se obtiene normalizando $(-f_y,f_x)$ para un gradiente no nulo. Su derivada direccional es cero: el cambio instantáneo de primer orden es nulo. Un paso recto finito puede cambiar el costo. Seguir la curva de nivel lo mantiene constante. El descenso utiliza el gradiente numérico:

$$\mathbf p_{k+1}=\mathbf p_k-\alpha\nabla C_\beta(\mathbf p_k)$$

El historial comienza en la iteración cero. Los motivos de terminación son convergencia, máximo de iteraciones, salida del dominio y divergencia. Una propuesta fuera del dominio no se evalúa ni se registra.

## Tecnologías y estructura

El proyecto utiliza Python 3.13, NumPy, Matplotlib, Tkinter, ttk y unittest.

```text
green-cloud/
├── main.py                  # CLI y selección de GUI
├── interfaz.py              # parámetros, orquestación y ventana
├── calculo_vectorial.py     # modelo y métodos numéricos
├── graficas.py              # figuras científicas y exportación
├── requirements.txt         # dependencias Python
├── README_GRAFICAS.md       # detalles de visualización
├── tests/                   # pruebas del motor, gráficas, interfaz y CLI
├── docs/                    # documento local del docente, si está disponible
└── latex/
    ├── referencias.bib
    └── figuras/             # destino de PNG
```

`main.py` invoca el ejecutor de `interfaz.py`, que utiliza `calculo_vectorial.py` para las métricas y los historiales y `graficas.py` para crear las figuras. La interfaz presenta los resultados y embebe las figuras de Matplotlib.

## Instalación y ejecución

En Windows, con Python y Tkinter disponibles:

```console
git clone https://github.com/253418-m/green-cloud.git
cd green-cloud
py -m pip install -r requirements.txt
py main.py
py main.py --gui
py main.py --help
```

Donde el lanzador sea `python`, sustituye `py` por `python`. La CLI ejecuta los valores predeterminados, imprime los resultados y exporta PNG a `latex/figuras`, ruta relativa al directorio de trabajo. Ejecuta el comando desde la raíz. La exportación sobrescribe archivos con los mismos nombres. La opción `--gui` abre la interfaz configurable. `--help` muestra las opciones y termina sin simular.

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

La alerta es crítica cuando alguna utilización inicial supera el umbral. El punto final y las métricas de optimización corresponden a `alpha_1`; la gráfica compara ambos historiales. La CLI y la GUI muestran «Punto mínimo estimado» y «Costo mínimo estimado» si el descenso converge. En los demás casos muestran «Punto final calculado», «Costo en el punto final» y «Convergencia no alcanzada», además de las iteraciones y el motivo de terminación.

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
| Punto final con `alpha_1` | (16.410257, 17.948718) |
| Costo final | 548.717949 |
| Iteraciones y motivo | 85, convergencia |
| Reducción de costo | 89.838557 % |

La reducción es $(C_{inicial}-C_{final})/C_{inicial}\times100$. Los resultados dependen de los parámetros y la precisión numérica.

## Gráficas científicas

- **Superficie 3D y trayectoria** muestra la función objetivo, el punto inicial, el punto final y el recorrido de la primera tasa.
- **Curvas de nivel y campo gradiente** incluye trayectoria, punto inicial, tangente y dirección unitaria. Sus ejes mantienen escala 1:1 entre 0 y 100.
- **Convergencia** compara el costo de ambos historiales y sus motivos de terminación.

La CLI exporta automáticamente a `latex/figuras` respecto al directorio de trabajo e informa las rutas de los archivos. El botón de la GUI exporta al directorio `latex/figuras` del proyecto e informa su ruta absoluta, incluso si la aplicación arrancó desde otro directorio. Ambas exportan a 300 dpi y pueden sobrescribir los PNG existentes. Los nombres son `superficie_3d.png`, `curvas_nivel.png` y `convergencia.png`. Consulta [README_GRAFICAS.md](README_GRAFICAS.md) para detalles de visualización.

## Pruebas

Desde la raíz:

```console
py -m unittest discover -s tests -v
```

La ejecución local en PowerShell de Windows confirmó 80 pruebas exitosas, 0 fallidas y 0 omitidas. Las pruebas gráficas pueden omitirse cuando Tkinter o una pantalla no están disponibles.

## Alcance y limitaciones

Las funciones representan un ejemplo académico sin mediciones reales de infraestructura, precios ni emisiones. El descenso depende de la tasa y la tolerancia, puede divergir o terminar al intentar salir del dominio y no proyecta el paso sobre sus fronteras. Las diferencias finitas dependen de un paso válido y de la precisión numérica. Los resultados no constituyen una validación en producción.

## Reporte técnico

El [reporte en LaTeX](latex/reporte_final.tex) describe la orquestación en `interfaz.py` y la interpretación local de la tangente. El [PDF disponible](latex/reporte_final.pdf) corresponde a la compilación anterior. Para regenerarlo, ejecuta `pdflatex -halt-on-error reporte_final.tex` dos veces desde `latex/`, con las figuras en `figuras/`.
