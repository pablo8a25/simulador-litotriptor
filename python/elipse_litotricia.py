"""
elipse_litotricia.py
====================
Modelo geométrico del reflector elipsoidal del litotriptor Dornier HM3.

El litotriptor rompe cálculos renales con ondas de choque:
  - En el foco F1 salta una chispa (electrodo) que produce la onda.
  - La onda rebota en el reflector (una parte de la elipse).
  - Por la propiedad de reflexión de la elipse, toda la onda llega al
    otro foco F2, donde está el cálculo renal (dentro del paciente).

El programa:
  1. Dibuja la elipse x²/a² + y²/b² = 1 con sus elementos.
  2. Deja cambiar a, b y el número de rayos con sliders.
  3. Traza rayos desde F1, los refleja con la ley de reflexión
     (usando el vector normal) y muestra que llegan a F2.
  4. Comprueba que PF1 + PF2 = 2a para cada rayo.

Cómo ejecutarlo:   python elipse_litotricia.py
Librerías:         numpy y matplotlib
"""

# ----------------------------------------------------------------------
# 1. IMPORTACIONES
# ----------------------------------------------------------------------
from pathlib import Path  # viene con Python; sirve para manejar carpetas

import numpy as np  # cálculos con números y vectores
import matplotlib.pyplot as plt  # gráficas
from matplotlib.widgets import Slider, Button  # sliders y botones
from matplotlib.transforms import Bbox  # rectángulo para recortar al guardar


# ----------------------------------------------------------------------
# 2. CONSTANTES (valores del Dornier HM3)
# ----------------------------------------------------------------------
A_HM3 = 13.8  # semieje mayor en cm
B_HM3 = 7.75  # semieje menor en cm
RAYOS_INICIALES = 8  # cuántos rayos se dibujan al empezar

# Carpeta donde está este archivo: ahí se guardan las imágenes PNG
CARPETA = Path(__file__).parent


# ----------------------------------------------------------------------
# 3. FUNCIONES DE CÁLCULO (solo matemáticas, no dibujan nada)
# ----------------------------------------------------------------------
def calcular_elementos(a, b):
    """Calcula todos los elementos de la elipse x²/a² + y²/b² = 1.

    Devuelve un diccionario con los resultados.
    Si b >= a ya no es una elipse horizontal, y devuelve None.
    """
    if b >= a:
        return None

    c = np.sqrt(a**2 - b**2)  # distancia del centro a cada foco

    return {
        "a": a,
        "b": b,
        "c": c,
        "e": c / a,  # excentricidad
        "F1": np.array([-c, 0.0]),  # foco izquierdo: electrodo
        "F2": np.array([c, 0.0]),  # foco derecho: cálculo renal
        "V1": np.array([-a, 0.0]),  # vértice izquierdo
        "V2": np.array([a, 0.0]),  # vértice derecho
        "B1": np.array([0.0, b]),  # covértice de arriba
        "B2": np.array([0.0, -b]),  # covértice de abajo
        "directriz": a**2 / c,  # las directrices son x = ± a²/c
        "lado_recto": 2 * b**2 / a,  # longitud del lado recto
    }


def punto_de_choque(a, b, foco, angulo):
    """Encuentra el punto P donde un rayo que sale del foco choca con la elipse.

    El rayo es:  (x, y) = foco + s * (cos(angulo), sin(angulo)),  con s >= 0.
    Se reemplaza en x²/a² + y²/b² = 1 y queda una ecuación cuadrática
    A*s² + B*s + C = 0. Su raíz positiva es la distancia hasta P.
    """
    ux, uy = np.cos(angulo), np.sin(angulo)  # dirección del rayo (vector unitario)
    fx, fy = foco

    A = ux**2 / a**2 + uy**2 / b**2
    B = 2 * (fx * ux / a**2 + fy * uy / b**2)
    C = fx**2 / a**2 + fy**2 / b**2 - 1  # es negativo porque el foco está dentro

    # Fórmula general; con "+" sale la raíz positiva (hacia adelante)
    s = (-B + np.sqrt(B**2 - 4 * A * C)) / (2 * A)

    return np.array([fx + s * ux, fy + s * uy])


def vector_normal(a, b, punto):
    """Vector normal unitario a la elipse en un punto.

    Es el gradiente de F(x, y) = x²/a² + y²/b², o sea (2x/a², 2y/b²),
    dividido entre su longitud para que mida 1.
    """
    x, y = punto
    normal = np.array([2 * x / a**2, 2 * y / b**2])
    return normal / np.linalg.norm(normal)


def reflejar_rayo(direccion, normal):
    """Ley de reflexión:  r = d - 2 (d · n) n

    d = dirección del rayo que llega (unitario)
    n = normal unitaria en el punto de choque
    r = dirección del rayo reflejado
    """
    return direccion - 2 * np.dot(direccion, normal) * normal


def trazar_rayos(elem, n_rayos):
    """Lanza n_rayos desde F1 hacia el reflector y calcula sus reflexiones.

    Devuelve una lista; cada rayo es un diccionario con sus datos.
    """
    a, b, c = elem["a"], elem["b"], elem["c"]
    F1, F2 = elem["F1"], elem["F2"]

    # El reflector es la mitad izquierda (x <= 0). Visto desde F1, esa
    # mitad empieza en el covértice (0, b), que está en el ángulo
    # atan2(b, c), y termina en el covértice (0, -b), en 360° - ese ángulo.
    angulo_borde = np.arctan2(b, c)
    abertura = 2 * np.pi - 2 * angulo_borde

    rayos = []
    for k in range(n_rayos):
        # Ángulos repartidos de forma pareja dentro de la abertura
        angulo = angulo_borde + abertura * (k + 0.5) / n_rayos

        P = punto_de_choque(a, b, F1, angulo)  # dónde choca

        d = (P - F1) / np.linalg.norm(P - F1)  # dirección de llegada
        n = vector_normal(a, b, P)  # normal en P
        r = reflejar_rayo(d, n)  # dirección de salida

        # Avanzamos por el rayo reflejado hasta el punto más cercano a F2
        # (proyección de P->F2 sobre r). Si la reflexión es correcta,
        # ese punto ES F2 y la distancia "fallo" da prácticamente 0.
        s = np.dot(F2 - P, r)
        fin = P + s * r
        fallo = np.linalg.norm(fin - F2)

        PF1 = np.linalg.norm(P - F1)
        PF2 = np.linalg.norm(P - F2)

        rayos.append({
            "P": P,
            "normal": n,
            "fin": fin,
            "PF1": PF1,
            "PF2": PF2,
            "suma": PF1 + PF2,
            "fallo": fallo,
        })
    return rayos


# ----------------------------------------------------------------------
# 4. FUNCIONES DE TEXTO (arman los textos que se muestran)
# ----------------------------------------------------------------------
def numero_corto(x):
    """Escribe un número sin ceros sobrantes: 190.4400 -> '190.44'."""
    return f"{x:.4f}".rstrip("0").rstrip(".")


def crear_ecuacion(a, b):
    """Ecuación canónica con los números actuales (formato matemático)."""
    return (r"$\frac{x^2}{" + numero_corto(a**2) + r"} + \frac{y^2}{"
            + numero_corto(b**2) + r"} = 1$")


def crear_texto_elementos(elem):
    """Texto con todos los elementos de la elipse."""
    a, b, c = elem["a"], elem["b"], elem["c"]
    lineas = [
        "ELEMENTOS DE LA ELIPSE",
        f"a = {a:.2f} cm      b = {b:.2f} cm",
        f"c = √(a² - b²) = {c:.2f} cm",
        f"e = c / a = {elem['e']:.3f}",
        f"Focos:       F1 = ({-c:.2f}, 0)  electrodo",
        f"             F2 = ({c:.2f}, 0)   cálculo",
        f"Vértices:    V1 = ({-a:.2f}, 0)",
        f"             V2 = ({a:.2f}, 0)",
        f"Covértices:  B1 = (0, {b:.2f})",
        f"             B2 = (0, {-b:.2f})",
        f"Directrices: x = ±a²/c = ±{elem['directriz']:.2f} cm",
        f"Lado recto:  2b²/a = {elem['lado_recto']:.2f} cm",
    ]
    return "\n".join(lineas)


def crear_texto_tabla(a, rayos):
    """Tabla que comprueba PF1 + PF2 = 2a para cada rayo."""
    lineas = [
        f"COMPROBACIÓN: PF1 + PF2 = 2a = {2 * a:.3f} cm",
        "Rayo     PF1      PF2   PF1+PF2  fallo a F2",
    ]
    for i, rayo in enumerate(rayos, start=1):
        lineas.append(
            f"{i:>4} {rayo['PF1']:8.3f} {rayo['PF2']:8.3f} "
            f"{rayo['suma']:8.3f}   {rayo['fallo']:.1e}"
        )
    lineas.append("(fallo a F2 = distancia entre el rayo")
    lineas.append(" reflejado y F2; 0 = llega exacto)")
    return "\n".join(lineas)


def imprimir_tabla(a, b, rayos):
    """Muestra la tabla de rayos en la consola (terminal)."""
    print()
    print(f"=== Elipse con a = {a:.2f} cm y b = {b:.2f} cm ===")
    print(crear_texto_tabla(a, rayos))


# ----------------------------------------------------------------------
# 5. FUNCIONES DE DIBUJO (cada una dibuja una parte de la gráfica)
# ----------------------------------------------------------------------
def poner_etiqueta(ax, punto, texto, dx, dy):
    """Escribe un texto cerca de un punto, corrido (dx, dy) en puntos de pantalla."""
    ax.annotate(texto, xy=punto, xytext=(dx, dy), textcoords="offset points",
                fontsize=9, ha="center", va="center", zorder=6,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))


def dibujar_elipse(ax, a, b):
    """Dibuja la elipse con ecuaciones paramétricas x = a cos t, y = b sin t."""
    # Reflector real: mitad izquierda (t entre 90° y 270°), línea gruesa
    t = np.linspace(np.pi / 2, 3 * np.pi / 2, 300)
    ax.plot(a * np.cos(t), b * np.sin(t), color="navy", linewidth=4,
            label="Reflector real", zorder=3)

    # Resto de la elipse: mitad derecha (t entre -90° y 90°), punteada
    t = np.linspace(-np.pi / 2, np.pi / 2, 300)
    ax.plot(a * np.cos(t), b * np.sin(t), color="navy", linewidth=1.5,
            linestyle="--", label="Resto de la elipse", zorder=3)


def dibujar_elementos(ax, elem):
    """Marca focos, vértices, covértices, directrices y lado recto."""
    a, b, c = elem["a"], elem["b"], elem["c"]
    d = elem["directriz"]
    medio_lado = elem["lado_recto"] / 2  # = b²/a

    # Directrices: rectas verticales punteadas x = -a²/c y x = a²/c
    ax.axvline(-d, color="green", linestyle=":", linewidth=1.8, label="Directrices")
    ax.axvline(d, color="green", linestyle=":", linewidth=1.8)
    for x in (-d, d):
        ax.text(x, 1.35 * b, f"x = {x:.2f}", color="green", fontsize=9,
                ha="center", clip_on=True,
                bbox=dict(fc="white", ec="none", alpha=0.85))

    # Lado recto: segmentos verticales que pasan por cada foco
    for x in (-c, c):
        ax.plot([x, x], [-medio_lado, medio_lado], color="purple", linewidth=2.5,
                zorder=4, label="Lado recto" if x > 0 else None)
    poner_etiqueta(ax, (c, medio_lado), f"lado recto\n{elem['lado_recto']:.2f} cm", 32, 14)

    # Focos (puntos rojos)
    # (F1 se etiqueta un poco a la izquierda y F2 a la derecha, para que
    #  los textos no se encimen cuando los focos quedan muy juntos)
    for nombre, texto, dx in (("F1", "F1 (electrodo)", -30), ("F2", "F2 (cálculo)", 30)):
        ax.plot(*elem[nombre], "o", color="red", markersize=10,
                markeredgecolor="black", zorder=7)
        poner_etiqueta(ax, elem[nombre], texto, dx, -16)

    # Vértices (cuadrados negros)
    ax.plot([-a, a], [0, 0], "s", color="black", markersize=7, zorder=7)
    poner_etiqueta(ax, elem["V1"], "V1", -14, 12)
    poner_etiqueta(ax, elem["V2"], "V2", 14, 12)

    # Covértices (rombos negros)
    ax.plot([0, 0], [b, -b], "D", color="black", markersize=7, zorder=7)
    poner_etiqueta(ax, elem["B1"], "B1", 0, 13)
    poner_etiqueta(ax, elem["B2"], "B2", 0, -13)


def dibujar_rayos(ax, elem, rayos):
    """Dibuja cada rayo: F1 -> P (incidente), normal en P y P -> F2 (reflejado)."""
    F1 = elem["F1"]
    largo_normal = 0.12 * elem["a"]  # tamaño del segmento que muestra la normal

    for i, rayo in enumerate(rayos):
        P, fin, n = rayo["P"], rayo["fin"], rayo["normal"]
        primero = (i == 0)  # solo el primero se anota en la leyenda

        # Rayo incidente: de F1 a P
        ax.plot([F1[0], P[0]], [F1[1], P[1]], color="orange", linewidth=1.3,
                label="Rayo incidente" if primero else None, zorder=2)

        # Rayo reflejado: de P en la dirección calculada con la normal
        ax.plot([P[0], fin[0]], [P[1], fin[1]], color="crimson", linewidth=1.3,
                label="Rayo reflejado" if primero else None, zorder=2)

        # Normal en P (apunta hacia adentro de la elipse)
        punta = P - largo_normal * n
        ax.plot([P[0], punta[0]], [P[1], punta[1]], color="gray", linewidth=1,
                label="Normal" if primero else None, zorder=2)

        # Punto de choque
        ax.plot(*P, "o", color="orange", markersize=4, zorder=5)


def ajustar_ejes(ax, elem):
    """Título, nombres de ejes, cuadrícula, límites y misma escala en x e y."""
    a, b = elem["a"], elem["b"]

    # Que se vean la elipse y las directrices (pero sin alejarse demasiado
    # cuando la directriz queda muy lejos, por ejemplo si c es muy pequeño)
    limite_x = min(1.12 * max(a, elem["directriz"]), 2.5 * a)
    ax.set_xlim(-limite_x, limite_x)
    ax.set_ylim(-1.8 * b, 1.6 * b)

    # Si las directrices quedaron por fuera de la vista, se avisa con un texto
    if elem["directriz"] > limite_x:
        ax.text(0.02, 0.97, f"Directrices fuera de la vista: x = ±{elem['directriz']:.2f}",
                color="green", fontsize=9, va="top", transform=ax.transAxes)

    ax.set_aspect("equal")  # 1 cm en x mide lo mismo que 1 cm en y
    ax.grid(True, alpha=0.4)
    ax.axhline(0, color="black", linewidth=0.6)  # eje x
    ax.axvline(0, color="black", linewidth=0.6)  # eje y
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")
    ax.set_title(f"Reflector elipsoidal del litotriptor (a = {a:.2f} cm, b = {b:.2f} cm)",
                 fontsize=11)
    ax.legend(loc="lower center", ncol=4, fontsize=7.5, framealpha=0.9)


def escribir_informacion(ax_info, elem, rayos):
    """Escribe en el panel derecho: elementos, ecuación y tabla de rayos."""
    ax_info.text(0, 1, crear_texto_elementos(elem), family="monospace",
                 fontsize=8.5, va="top", transform=ax_info.transAxes)
    ax_info.text(0, 0.61, "Ecuación:  " + crear_ecuacion(elem["a"], elem["b"]),
                 fontsize=12, va="center", transform=ax_info.transAxes)
    ax_info.text(0, 0.54, crear_texto_tabla(elem["a"], rayos), family="monospace",
                 fontsize=7.5, va="top", transform=ax_info.transAxes)


def mostrar_aviso(ax, ax_info, a, b):
    """Se usa cuando b >= a: en vez de fallar, muestra un mensaje."""
    mensaje = (f"Atención: b = {b:.2f} es mayor o igual que a = {a:.2f}.\n\n"
               "Para esta elipse (eje mayor sobre el eje x)\n"
               "se necesita b < a. Mueve los sliders.")
    ax.text(0.5, 0.5, mensaje, ha="center", va="center", fontsize=12, color="darkred",
            transform=ax.transAxes,
            bbox=dict(boxstyle="round", fc="mistyrose", ec="darkred"))
    ax.set_xticks([])
    ax.set_yticks([])
    ax_info.text(0, 1, "No se pueden calcular\nlos elementos (b >= a).",
                 fontsize=11, color="darkred", va="top", transform=ax_info.transAxes)


def dibujar_todo(ax, ax_info, a, b, n_rayos):
    """Borra la gráfica y la vuelve a dibujar con los valores actuales."""
    ax.clear()
    ax_info.clear()
    ax_info.axis("off")  # el panel de texto no necesita ejes

    elem = calcular_elementos(a, b)
    if elem is None:  # b >= a
        mostrar_aviso(ax, ax_info, a, b)
        return None

    rayos = trazar_rayos(elem, n_rayos)

    dibujar_elipse(ax, a, b)
    dibujar_elementos(ax, elem)
    dibujar_rayos(ax, elem, rayos)
    ajustar_ejes(ax, elem)
    escribir_informacion(ax_info, elem, rayos)
    return rayos


def guardar_figura(fig, ruta):
    """Guarda la figura en PNG de alta resolución (300 dpi).

    Se recorta la franja de abajo (sliders y botones) y el borde blanco de
    la derecha, para que la imagen del informe solo tenga la gráfica y los datos.
    """
    ancho, alto = fig.get_size_inches()
    zona = Bbox.from_bounds(0, 0.20 * alto, 0.88 * ancho, 0.80 * alto)  # x, y, ancho, alto
    fig.savefig(ruta, dpi=300, bbox_inches=zona, facecolor="white")
    return ruta


# ----------------------------------------------------------------------
# 6. INTERFAZ: figura, sliders y botones
# ----------------------------------------------------------------------
def construir_interfaz():
    """Crea la ventana con la gráfica, el panel de datos, sliders y botones."""
    fig = plt.figure(figsize=(13, 7.5))

    # Rectángulos [izquierda, abajo, ancho, alto] en fracciones de la ventana
    ax = fig.add_axes([0.05, 0.25, 0.55, 0.70])  # gráfica
    ax_info = fig.add_axes([0.63, 0.25, 0.36, 0.72])  # panel de datos

    # Sliders
    slider_a = Slider(fig.add_axes([0.10, 0.15, 0.45, 0.03]), "a (cm)",
                      5.0, 20.0, valinit=A_HM3, valstep=0.05, valfmt="%.2f")
    slider_b = Slider(fig.add_axes([0.10, 0.10, 0.45, 0.03]), "b (cm)",
                      2.0, 18.0, valinit=B_HM3, valstep=0.05, valfmt="%.2f")
    slider_n = Slider(fig.add_axes([0.10, 0.05, 0.45, 0.03]), "N.º rayos",
                      1, 20, valinit=RAYOS_INICIALES, valstep=1, valfmt="%d")

    # Botones
    boton_hm3 = Button(fig.add_axes([0.65, 0.09, 0.15, 0.07]), "Valores HM3")
    boton_guardar = Button(fig.add_axes([0.82, 0.09, 0.15, 0.07]), "Guardar PNG")

    # Texto pequeño para avisar cuando se guarda una imagen
    mensaje = fig.text(0.65, 0.04, "", fontsize=9, color="darkgreen")

    # --- Funciones que se ejecutan cuando el usuario toca algo ---
    def al_mover_slider(valor):
        """Cualquier slider que se mueva vuelve a dibujar todo."""
        dibujar_todo(ax, ax_info, slider_a.val, slider_b.val, int(slider_n.val))
        mensaje.set_text("")
        fig.canvas.draw_idle()  # pide a matplotlib que refresque la ventana

    def al_pulsar_hm3(evento):
        """Devuelve los sliders a sus valores iniciales (los del HM3)."""
        slider_a.reset()
        slider_b.reset()
        slider_n.reset()

    def al_pulsar_guardar(evento):
        """Guarda la figura actual como PNG en la carpeta del programa."""
        a, b = slider_a.val, slider_b.val
        ruta = CARPETA / f"elipse_a{a:.2f}_b{b:.2f}.png"
        guardar_figura(fig, ruta)
        mensaje.set_text(f"Guardada: {ruta.name}")
        fig.canvas.draw_idle()
        print(f"\nFigura guardada en: {ruta}")
        elem = calcular_elementos(a, b)
        if elem is not None:
            imprimir_tabla(a, b, trazar_rayos(elem, int(slider_n.val)))

    # Conectar cada control con su función
    slider_a.on_changed(al_mover_slider)
    slider_b.on_changed(al_mover_slider)
    slider_n.on_changed(al_mover_slider)
    boton_hm3.on_clicked(al_pulsar_hm3)
    boton_guardar.on_clicked(al_pulsar_guardar)

    # Primer dibujo con los valores del HM3
    rayos = dibujar_todo(ax, ax_info, A_HM3, B_HM3, RAYOS_INICIALES)
    imprimir_tabla(A_HM3, B_HM3, rayos)

    # Se devuelven los controles para que Python no los borre de la memoria
    # (si se borran, los sliders dejan de responder)
    controles = {
        "a": slider_a, "b": slider_b, "n": slider_n,
        "hm3": boton_hm3, "guardar": boton_guardar,
    }
    return fig, controles


# ----------------------------------------------------------------------
# 7. PROGRAMA PRINCIPAL
# ----------------------------------------------------------------------
def main():
    fig, controles = construir_interfaz()
    plt.show()  # abre la ventana y espera a que el usuario la cierre


if __name__ == "__main__":
    main()
