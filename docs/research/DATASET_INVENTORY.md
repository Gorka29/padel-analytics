# Inventario de datasets

Fecha: 2026-11-29. Versión machine-readable: `research/inventory/datasets.json`.

## Resumen

| Dataset | Cámara | Tamaño | Etiquetas útiles | Licencia | Encaje con nuestro caso |
|---|---|---|---|---|---|
| **PadelTracker100** | Broadcast TV (se mueve), 1080p30 | 2 partidos, ~100k fotogramas | Pelota (bbox), pose COCO-17, **posición en metros de los 4 jugadores por fotograma**, tipo de golpe | Etiquetas **CC-BY-4.0**. **Vídeos no incluidos** (YouTube / WPT) | Medio: buen preentrenamiento, mala similitud de dominio |
| **PadelVic** | **Fija** (6 m y 7,5 m) + 2 a nivel de pista | 1 partido, 4 cámaras, 4K a 50/60 fps + mocap de 1 jugador + sintéticos | Mocap (BVH), GT sintética. **Sin etiquetas de pelota** | "Sólo investigación", licencia "CC-BY-like" pendiente | **Alto** en dominio (cámara fija elevada). Uso limitado a investigación |
| **Decorte / Play Sports** | Broadcast, plano general fijo por torneo, 1080p25 | 99 rallies, 55,5 min, 11 torneos, con audio (2,24 GB) | 2377 golpes (ventanas), jugador que golpea (~320). **Sin pelota** | **Ninguna declarada** (T-103); derechos de Play Sports | Alto para audio y golpes; sólo investigación |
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
- **Según el paper** (Data in Brief 65, 112546; leído el 2026-12-08 por texto pegado, T-106, nivel [A]):
  - dos clips recortados a la cámara principal de vídeos de ~3 h: `FinalF_1` 25:31 (45 934 fotogramas) y
    `FinalM_1` 29:58 (53 953), a 30 fps exactos. «2 partidos» son en realidad 2 clips (~55 min en total) de dos
    finales con jugadores distintos: el split por partido es también por jugadores;
  - cámara a 7,6 m de altura y 15,5 m detrás de los cristales (teleobjetivo lejano, perspectiva muy plana frente a
    una cámara de club);
  - pelota semiautomática (3000 fotogramas a mano + YOLOv8 en 3 rondas + revisión que sólo retira falsos
    positivos); IoU entre anotadores 0,677 (pelota) y 0,826 (jugadores). Presencia de pelota: 82,5 % en F y
    35,8 % en M (el paper da 64,19 % y 64,91 % para los vacíos de M; correcto 64,19 %);
  - posición = media de los dos tobillos proyectada con una homografía marcada a mano; la malla cubre de la red a
    cerca de la línea de saque contraria; ejes y origen de `location_m` no declarados; sin error declarado;
  - golpes etiquetados en ventanas alrededor del golpe (sirven para tipo, no para instante); keypoints de cabeza
    excluidos de la revisión de pose;
  - el paper cita la versión 14653706 del dataset; la vigente es 17020011.
  - **Pendiente:** T-234 (convención de `location_m`, fracción fuera de `extent`, reconciliación de 37 904/37 905,
    19 320/19 386 y 53 953/53 888, instantes del recorte) y T-235 (auditoría manual de la GT de pelota).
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

Verificado en T-103 (2026-11-29). Detalle, tamaños y hashes en `research/inventory/datasets.json`.

- **Contenido** [E]: el enlace del paper (`https://cloud.ilabt.imec.be/index.php/s/TFimLDWno6W9ED3`) tiene
  **99 rallies** de resúmenes de highlights de **11 torneos de 2023** (55,5 min de rally, 2,24 GB) y `metadata/`.
  - Vídeo: MP4 H.264 **1920×1080 a 25 fps** con **audio AAC mono 48 kHz**, marcador tapado.
  - Cámara: plano general de la retransmisión, **fijo dentro de cada torneo** (una homografía por torneo) y
    distinto entre torneos. No es nuestra cámara, pero sí el mismo tipo de vista que necesitamos.
- **Anotaciones** [E]: 2377 ventanas de golpe (inicio/fin en s) en los 99 rallies; ~320 golpes con el jugador
  que golpea (t1p1…t2p2); inicio/fin de cada rally en el vídeo original. **No hay pelota ni botes.**
- **Discrepancia** [A]/[E]: el paper anuncia 5 h 28 min con 2 partidos completos «con comentarios»; el enlace
  sólo tiene los 99 rallies.
- **Licencia** [C]: **no hay ninguna declarada**, ni en el README del enlace, ni en el repositorio
  `robbedec/datasets` (sin `LICENSE`, commit d580b18), ni en el paper, que sólo dice que se publica «gracias
  a la cooperación de Play Sports». Publicado no es lo mismo que licenciado: los derechos de las imágenes son
  de la emisión.
  - **Decidido (T-153, ADR-006, 2026-11-30):** fase personal, evaluación e investigación sin redistribuir
    (B-05); los modelos entrenados con él, `research_only`; producto o SaaS, no sin permiso escrito (T-107).
- **Split:** por torneo (cámara, sala y audio distintos), nunca por rally ni por fotograma.
- **Valor:** sigue siendo el único dataset público con **audio + plano fijo + golpes anotados**, ideal para B-05.

## Nuestro dataset (a crear)

Es imprescindible: ninguno de los anteriores es nuestra pista, nuestra cámara ni nuestra iluminación. Propuesta
inicial (T-120, T-121):
- **Volumen:** ≥ 3 partidos en ≥ 2 sesiones distintas (luz de día y artificial), a la resolución y fps reales de
  la cámara IP, con audio si la cámara lo permite.
- **Etiquetado en CVAT:**
  - pelota como punto y su visibilidad (visible / ocluida / fuera);
  - jugadores como bbox con ID P1–P4;
  - eventos: golpe, bote, pared, red, inicio y fin de punto, ganador.
  - Especificación completa (esquema de etiquetas, casos difíciles y conversión a GT):
    [CVAT_LABELING_SPEC.md](CVAT_LABELING_SPEC.md). El ganador del punto queda fuera de la primera versión.
- **Split:** por partido y sesión. Un partido entero queda reservado como test y no se toca hasta el final.
- **Privacidad:** consentimiento de los 4 jugadores; los datos se guardan en el Mac propio y, para procesarlos,
  en el volumen del pod de RunPod (ADR-015, autorizado por el usuario el 2026-11-30; el consentimiento lo
  menciona); ninguna otra subida a terceros.
- **Mientras el club no tenga cámara** (T-100 bloqueada): la prueba del MVP se graba con un móvil (T-204).
  Sus resultados son provisionales; el test final `OWN-cam` se repite con la cámara del club.
