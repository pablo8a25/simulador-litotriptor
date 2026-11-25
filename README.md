# Simulador del litotriptor Dornier HM3

**Ver en línea:** https://pablo8a25.github.io/simulador-litotriptor/

El litotriptor rompe cálculos renales con ondas de choque. Su reflector es parte de una elipse: la chispa nace en el foco F1 y, por la propiedad de reflexión de la elipse, toda la onda se concentra en el foco F2, donde está el cálculo.

## Qué hace

- Dibuja la elipse x²/a² + y²/b² = 1 con focos, vértices, covértices, directrices y lado recto, como un plano técnico.
- Controles para cambiar a, b y el número de rayos (valores reales del HM3: a = 13,8 cm, b = 7,75 cm).
- Traza los rayos desde F1, los refleja con la ley de reflexión `r = d − 2(d·n)n` y comprueba que llegan a F2.
- Comprueba que PF1 + PF2 = 2a para cada rayo.
- **Onda de choque animada:** el frente sale de F1, rebota y se cierra sobre F2 como un círculo de radio 2a − s. Todos los rayos llegan juntos.

## Archivos

| Archivo | Qué es |
|---|---|
| `index.html` | Simulador web interactivo |
| `python/elipse_litotricia.py` | Programa original en Python (numpy + matplotlib) |
| `python/captura_python.png` | Resultado del programa en Python |

Trabajo en grupo de la clase de Geometría analítica (Universidad EIA, 2026). El simulador web y el programa en Python los hizo Pablo Ortiz Ochoa, trabajando con IA (Claude); sus compañeros prepararon la presentación con estos resultados.
