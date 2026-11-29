# Inventario de datasets

Fecha: 2026-11-29. Versión machine-readable: `research/inventory/datasets.json`.

## Resumen

| Dataset | Cámara | Tamaño | Etiquetas útiles | Licencia | Encaje con nuestro caso |
|---|---|---|---|---|---|
| **PadelTracker100** | Broadcast TV (se mueve), 1080p30 | 2 partidos, ~100k fotogramas | Pelota (bbox), pose COCO-17, **posición en metros de los 4 jugadores por fotograma**, tipo de golpe | Etiquetas **CC-BY-4.0**. **Vídeos no incluidos** (YouTube / WPT) | Medio: buen preentrenamiento, mala similitud de dominio |
| **PadelVic** | **Fija** (6 m y 7,5 m) + 2 a nivel de pista | 1 partido, 4 cámaras, 4K a 50/60 fps + mocap de 1 jugador + sintéticos | Mocap (BVH), GT sintética. **Sin etiquetas de pelota** | "Sólo investigación", licencia "CC-BY-like" pendiente | **Alto** en dominio (cámara fija elevada). Uso limitado a investigación |
| **Decorte / Play Sports** | **Fija** | 5 h 28 min con audio | Golpes (completo), jugador que golpea (parcial) | Por verificar | Alto para audio y golpes |
| Tesis de Calvanese (WPT) | Broadcast 25 fps | 5 vídeos | Pelota | No publicado | — |
| WASB-SBDT | Varios deportes | — | Pelota | Por verificar | Sin pádel; útil para preentrenar |
| **Nuestra cámara** | **Fija, la real** | 0 (por grabar) | Por etiquetar en CVAT | Propia (consentimiento de los jugadores) | **Máximo**: es la única fuente válida para el test final |

## PadelTracker100 (verificado)

- **Registro:** Zenodo `10.5281/zenodo.17020011` (2025-02-06). Versión anterior: `10.5281/zenodo.14653706`
  (2025-01-15), del mismo concept `14653705`.
- **Autores:** Bada-Nerín, R. et al. (11 autores). Licencia: **CC-BY-4.0** [API de Zenodo].
- **Ficheros:**
  - `labels.zip`: 69,7 MB, sha256 `5d278d17…331b46`;
  - `scripts.zip`;
  - un notebook de exploración.
- **Origen:** finales del World Padel Tour Barcelona 2022, femenina (`FinalF_1`) y masculina (`FinalM_1`).
  Vídeos en YouTube: `Mdq42o4jdg0` y `tCuZ6i-aVbY`.
- **Descargado y analizado por nosotros:**

| Fichero | FinalF_1 | FinalM_1 |
|---|---|---|
| `*_ball.json` (COCO) | 45 934 imágenes, 37 905 bboxes de pelota | 53 888 imágenes, 19 386 bboxes |
| Ancho del bbox de pelota | mediana 10,2 px (4–21) | mediana 10,0 px (3,6–28) |
| `*_pose.json` (COCO-17) | 183 744 anotaciones | 215 173 anotaciones |
| `*_homography.json` | homografía y posiciones de jugadores **en metros por fotograma** | ídem |
| `*_shots.csv` (`;`) | 20 100 fotogramas; 7 502 con golpe | 20 035; 5 748 con golpe |
| Clases de golpe | Forehand 2 336, Smash 2 020, Backhand 1 730, Serve 843, Other 548, Dropshot 25 | Backhand 1 649, Forehand 1 528, Smash 1 204, Serve 891, Other 410, Dropshot 66 |

- **Hallazgos:**
  1. Las categorías `Wall`, `shot-event`, `serve-event`… **están declaradas pero vacías**: 0 anotaciones.
     **No hay etiquetas de botes, paredes ni puntos.**
  2. La atribución `occluded` nunca está marcada: 0 de 57 291. No se puede evaluar el comportamiento en oclusión.
  3. La homografía cambia en cada fotograma: es una **cámara de TV que se mueve**. Es otro dominio respecto a una
     cámara fija de club.
  4. Sólo hay 2 partidos: un split por partido deja **un único partido de test**. Las métricas tendrán varianza
     alta.
  5. "Dropshot" está muy poco representado: 25 y 66 ejemplos.
- **Uso recomendado:**
  - preentrenamiento de pelota y pose;
  - **ground truth de posiciones para benchmark de tracking** (B-02);
  - clasificación de golpes gruesa.
- **Split recomendado:** entrenar y validar con un partido (validación por bloques de rally, no por fotograma),
  testear con el otro, y repetir invirtiéndolos.
- **Riesgo legal:** las etiquetas son CC-BY. Los **fotogramas** salen de una emisión con derechos. Para uso
  personal de investigación hay que descargarlos uno mismo. No redistribuir los fotogramas ni los modelos
  entrenados con ellos sin revisar los derechos.

## PadelVic (verificado)

- **Repositorio:** https://github.com/UPC-ViRVIG/PadelVic (último commit 2024-01-27).
- **Licencia, literal:** *"This dataset can be used only for research purposes. More details on the CC-BY-like
  license coming soon."* Todavía no ha llegado. **No hay derecho de uso comercial.**
- **Cámaras:**

| Cámara | Altura | Dispositivo | Resolución publicada | fps | Tamaño |
|---|---|---|---|---|---|
| Principal | 6 m | Panasonic AG-UX180 | 3626×1960 | 50 | 5,2 GB |
| Secundaria | 7,5 m | GoPro Hero9 | 2806×1870 | 60 | 5,2 GB |
| Pista 1 | 1,45 m | Samsung S22+ | 1920×1080 | 60 | 3,2 GB |
| Pista 2 | 1,45 m | iPhone 13 Pro Max | 1920×1080 | 60 | 3,2 GB |

- **Contenido adicional:** mocap Xsens de un jugador (BVH, 183 MB) y clips sintéticos con posiciones GT en CSV.
- **Uso recomendado:**
  - benchmark de detección y tracking de jugadores **en cámara fija**;
  - validación del punto de apoyo contra el mocap (T-006);
  - benchmark de pelota tras etiquetar un subconjunto en CVAT.
  Todo en régimen de investigación, sin pesos derivados en el SaaS.

## Dataset de Decorte et al. (CVPRW 2024)

- **Contenido** [paper]: 5 h 28 min de partidos de Play Sports desde **cámara fija**, con resúmenes de highlights y
  2 partidos completos. Anotaciones de golpe (completas) y de qué jugador golpea (parciales).
- **Enlace del paper:** `https://cloud.ilabt.imec.be/index.php/s/TFimLDWno6W9ED3`. **No descargado ni
  verificado**, y licencia sin confirmar (T-103).
- **Valor:** es el único dataset con **audio + cámara fija + golpes**, ideal para B-05.

## Nuestro dataset (a crear)

Es imprescindible: ninguno de los anteriores es nuestra pista, nuestra cámara ni nuestra iluminación. Propuesta
inicial (T-120, T-121):
- **Volumen:** ≥ 3 partidos en ≥ 2 sesiones distintas (luz de día y artificial), a la resolución y fps reales de
  la cámara IP, con audio si la cámara lo permite.
- **Etiquetado en CVAT:**
  - pelota como punto y su visibilidad (visible / ocluida / fuera);
  - jugadores como bbox con ID P1–P4;
  - eventos: golpe, bote, pared, red, inicio y fin de punto, ganador.
- **Split:** por partido y sesión. Un partido entero queda reservado como test y no se toca hasta el final.
- **Privacidad:** consentimiento de los 4 jugadores; los datos se guardan sólo en el Mac y el PC propios; sin
  subidas a terceros.
