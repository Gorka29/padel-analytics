# Inventario de datasets

Fecha: 2026-11-29. Versión machine-readable: `research/inventory/datasets.json`.

## Resumen

| Dataset | Cámara | Tamaño | Etiquetas útiles | Licencia | Encaje con nuestro caso |
|---|---|---|---|---|---|
| **PadelTracker100** | Broadcast TV (una única H por clip en las etiquetas, T-234), 1080p30 | 2 partidos, ~100k fotogramas | Pelota (bbox), pose COCO-17, **posición en metros de los 4 jugadores por fotograma**, tipo de golpe | Etiquetas **CC-BY-4.0**. Vídeos: **sólo en la versión 14653706** de Zenodo, ya recortados a los clips etiquetados (YouTube privado desde 2026-12-17) | Medio: buen preentrenamiento, mala similitud de dominio |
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
  Vídeos en YouTube: `Mdq42o4jdg0` y `tCuZ6i-aVbY`, **privados** al comprobarlo el 2026-12-17. Los clips recortados
  están dentro de `padel-data-labels.zip` de la versión 14653706: ver «Vídeos de la versión 14653706» más abajo.
- **Descargado y analizado por nosotros:**

| Fichero | FinalF_1 | FinalM_1 |
|---|---|---|
| `*_ball.json` (COCO) | 45 934 imágenes, 37 905 bboxes de pelota | 53 888 imágenes, 19 386 bboxes |
| Ancho del bbox de pelota | mediana 10,2 px (4–21) | mediana 10,0 px (3,6–28) |
| `*_pose.json` (COCO-17) | 183 744 anotaciones | 215 173 anotaciones |
| `*_homography.json` | **una única `H`** por clip (medido en T-234) y posiciones de jugadores en metros por fotograma | ídem |
| `*_shots.csv` (`;`) | 20 100 fotogramas; 7 502 con golpe | 20 035; 5 748 con golpe |
| Clases de golpe | Forehand 2 336, Smash 2 020, Backhand 1 730, Serve 843, Other 548, Dropshot 25 | Backhand 1 649, Forehand 1 528, Smash 1 204, Serve 891, Other 410, Dropshot 66 |

- **Hallazgos:**
  1. Las categorías `Wall`, `shot-event`, `serve-event`… **están declaradas pero vacías**: 0 anotaciones.
     **No hay etiquetas de botes, paredes ni puntos.**
  2. La atribución `occluded` nunca está marcada: 0 de 57 291. No se puede evaluar el comportamiento en oclusión.
  3. ~~La homografía cambia en cada fotograma~~ **Corregido en T-234:** hay **una única `H` por clip** (una sola
     matriz en las 91 868 y 107 776 entradas; `distinct_H = 1`). Sigue siendo una cámara de TV (otro dominio
     respecto a una cámara fija de club), pero las etiquetas no demuestran que se mueva: o es fija o la `H` no se
     actualizó. A 2026-12-09 (T-234), sin vídeo, no se podía distinguir; con los clips de 14653706 (2026-12-17) se puede
     mirar, sin hacer todavía.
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
    positivos); IoU entre anotadores 0,677 (pelota) y 0,826 (jugadores). Presencia de pelota en el
    rango etiquetado: 82,5 % en F (el clip entero) y 90,2 % en M (fotogramas [0, 21473): 19 320 de 21 408 imágenes).
    El 35,8 % de M que se deduce del paper (19 320/53 953; da 64,19 % y 64,91 % para los vacíos de M; correcto
    64,19 %) no es presencia real: las etiquetas de M se acaban en el fotograma 21472 (11,93 min) y los 32 480
    siguientes no tienen ninguna caja (corregido por el PO el 2026-12-20, aprobado por el usuario);
  - posición = media de los dos tobillos proyectada con una homografía marcada a mano; la malla cubre de la red a
    cerca de la línea de saque contraria; ejes y origen de `location_m` no declarados; sin error declarado;
  - golpes etiquetados en ventanas alrededor del golpe (sirven para tipo, no para instante); keypoints de cabeza
    excluidos de la revisión de pose;
  - el paper cita la versión 14653706 del dataset; la vigente es 17020011.
  - **Pendiente:** T-235 (auditoría manual de la GT de pelota).
- **Auditoría T-234** (`scripts/research/pt100_fetch.py` y `pt100_audit.py`; cifras en el bloque `audit_t234` de
  `research/inventory/datasets.json`, copia literal de la salida del script; sin vídeo ni GPU):
  - **Datos verificados:** el SHA-256 de `labels.zip` coincide con el de este inventario. `scripts.zip`: 2 596 bytes,
    sha256 `b05e9abb…ebaf92`; notebook: 39 161 bytes, sha256 `ade4d687…398055`. Licencia de ambos: la del registro
    (`cc-by-4.0`, API de Zenodo); no traen `LICENSE` ni cabecera de licencia (evidencia sólo de registro) y no se
    reutiliza código suyo.
  - **Esquema real** de `*_homography.json`: lista `homography` con, por entrada, `H` (3×3), `extent` (4 valores),
    `image_id`, `file_name`, `location_m` y `location_px_raw` (diccionarios por identificador de anotación, 2
    valores). **Cada `image_id` aparece dos veces** (91 868 entradas = 45 933 imágenes en F; 107 776 = 53 887 en M;
    las dos copias son idénticas salvo una imagen por clip con 4 entradas no idénticas) y la `image_id` 1
    (`frame_000000`) no tiene entrada. Hay una **única `H` por clip** y `extent = [0, 10, 0, 20]` en todas las entradas.
    Jugadores por fotograma (F): 3 en 9, 4 en 45 907, 5 en 17; (M): 2 en 8, 3 en 367, 4 en 53 508, 5 en 4.
  - **(a) Convención de `location_m`** (deducida de `H`; las dos finales coinciden):
    - `H` va **imagen → `location_m`** (la inversa de `H` aplicada a `location_m` reparte los jugadores por la imagen;
      `H` aplicada a `location_px_raw` reproduce `location_m` con residuo mediano 0,004 m y p95 0,006 m [C]; a los
      tobillos COCO 15/16 de la pose, mediana 0,040 m (F) y 0,041 m (M), p95 0,177 m y 0,197 m [C]).
    - `location_m = (x, y)` con `x` en metros hacia la **derecha** de la imagen y `y` **creciendo hacia la cámara**
      (el jugador de abajo en la imagen tiene `y` ≈ 18). Nuestra convención es `p_ours = A·p_pt + b` con
      `A = [[1, 0], [0, −1]]` (`x` igual, `y` invertida; `det A = −1`: PT100 es levógiro respecto al nuestro).
      Acuerdo de `A` por fotograma: 100 % en F y en M, sin tramos discrepantes; `|d_down[largo]| ≥ 3·|d_down[ancho]|`
      en el 100 %. Ancho de `x` (p0,5–p99,5): 8,74 m (F) y 9,00 m (M): escala en metros.
    - **Origen:** `b_x = 0` (centro lateral estimado 5,05 m y 4,93 m: canónico). `b_y` **no canónico** [D]: la red
      deducida de la separación 2+2 está en `y_pt` ≈ 9,04 m (F, separa el 99,98 % de fotogramas) y 9,45 m (M, 99,1 %),
      es decir `b_y` = 19,04 m (F) y 19,45 m (M), a 0,96 m y 0,55 m del canónico 20 m (umbral 0,5 m); la mediana del
      punto medio del hueco 2+2 da `y_pt` 9,50 m y 9,44 m. Con ese `b_y` estimado el 99,08 % (F) y el 99,17 % (M) de las
      posiciones caen en [0,10]×[0,20]; con `b_y = 20` (el que corresponde a `extent`), 99,45 % y 98,78 %. Los dos
      cumplen ≥ 95 %. **Queda sin resolver, sin vídeo, si el `y` de PT100 tiene la red en 10 m o desplazada ~0,5–1 m**
      (la incertidumbre del origen en `y` es de ese orden; el sentido y la escala no).
    - **`extent`** está en metros (`[0, 10, 0, 20]` = x0, x1, y0, y1): la malla declarada es la pista entera,
      lateral a lateral y fondo a fondo (con `b_y = 20` coincide con los fondos y laterales). No coincide con la
      frase del paper («de la red a cerca de la línea de saque contraria»); sólo se mide el `extent` del fichero.
  - **(b) Fuera de `extent`:** 1 018 de 183 740 posiciones en F (0,55 %) y 2 621 de 215 169 en M (1,22 %), sin
    posiciones no finitas. Con `b_y = 20` las posiciones fuera de pista son exactamente las de fuera de `extent`.
  - **(c) Reconciliación de conteos:**

| Cifra del paper | En los ficheros | Causa |
|---|---|---|
| Pelota F 37 904 | 37 905 cajas en 37 904 imágenes con pelota (1 imagen con 2 cajas) | el paper cuenta fotogramas con pelota: 37 904/45 934 = 82,52 % |
| Pelota M 19 320 | 19 386 cajas en 19 320 imágenes con pelota (61 imágenes con ≥ 2 cajas: 56 con 2 y 5 con ≥ 3; 5 cajas duplicadas idénticas) | el paper cuenta fotogramas con pelota: 19 320/53 953 = 35,81 % |
| Fotogramas M 53 953 | 53 888 imágenes; índices 0–53 952 con **65 huecos**, ninguno con jugadores en homografía ni en pose | los 65 fotogramas no tienen etiquetas de jugador; por las etiquetas no se distingue «sin jugador» de «descartado» |
| Fotogramas F 45 934 | 45 934 imágenes, índices 0–45 933, sin huecos | coincide |

  - **(d) Recorte de los vídeos:** `scripts.zip` tiene 6 ficheros (`extract_frames.py`, `train_yolo_bboxes.py`,
    `train_yolo_pose.py`, `ball.yaml`, `pose.yaml`, `person.yaml`). `extract_frames.py` recorre un vídeo con OpenCV y
    guarda todos los fotogramas a partir del índice 10 200 (continuación de una extracción previa); su ejemplo usa un
    vídeo con otro nombre (`..._FinalF_2`) y no contiene instantes de inicio ni de fin, ni los identificadores de
    YouTube, ni `ffmpeg`/`yt-dlp`. El notebook sólo da las **duraciones** de los clips (1 531,13 s = 45 934
    fotogramas y 1 798,43 s = 53 953 a 30 fps, coherentes con el paper), no dónde empiezan dentro del vídeo de
    YouTube. **Alineación etiqueta↔vídeo no reproducible sin los instantes de corte** desde los vídeos de YouTube.
    Con los clips ya recortados de la versión 14653706 (abajo, 2026-12-17): resuelto en recuento de fotogramas; la
    alineación se comprueba en T-140.
  - **(e) Versiones de Zenodo** (API):

| Versión | Ficheros (tamaño) | Licencia |
|---|---|---|
| 14653706 (la que cita el paper) | `padel-data-labels.zip` (7 143 110 555 B), notebook (39 161 B) | `cc-by-4.0` |
| 17020011 (vigente) | `labels.zip` (69 739 976 B), `scripts.zip` (2 596 B), notebook (39 161 B) | `cc-by-4.0` |

  Difieren en contenido: sí (el notebook es idéntico, mismo md5; `padel-data-labels.zip` no tiene par por checksum en la
  nueva y `labels.zip`/`scripts.zip` no lo tienen en la vieja). A 2026-12-09 (T-234) no se descargó nada de 14653706:
  si `labels.zip` es un subconjunto del zip de 7,1 GB no se podía saber sin descargarlo (descargado el 2026-12-17,
  abajo; la comparación queda para T-140).
- **Vídeos de la versión 14653706** (2026-12-17, descargado por el usuario a `pc3080`, en `C:\padel\datasets\pt100\`,
  fuera del repo). `padel-data-labels.zip` (7 143 110 555 B, md5 `8711f5d584f602fba1dcb745c2ba70a6`, igual al de
  Zenodo) contiene 11 entradas: `2022_BCN_FinalF_1.mp4` (2 900 087 494 B), `2022_BCN_FinalM_1.mp4`
  (4 270 535 398 B), `2022_BCN_FinalF_1_sample.mp4` (30 354 509 B, 407 fotogramas), `.gitkeep` y `labels/` con
  `*_ball.json`, `*_pose.json` y `*_shots.csv` de los dos clips (sin `*_homography.json`). Medido con OpenCV en el PC:
  FinalF_1 **45 934** fotogramas y FinalM_1 **53 953**, los dos a 30,0 fps y 1920×1080, **los mismos recuentos que
  las etiquetas** (índices 0–45 933 y 0–53 952): son los clips ya recortados, sin instantes de corte que buscar.
  Coincide el recuento; la alineación (que las cajas caigan sobre la pelota) no está comprobada.
  SHA-256 completos (`Get-FileHash` en `pc3080`, 2026-12-17), para que T-140 verifique que usa los mismos ficheros:

| Fichero | SHA-256 |
|---|---|
| `padel-data-labels.zip` | `6e8cf27ed38ce7fccb35085392bec7830d506405548364785908453c100aa9ca` |
| `2022_BCN_FinalF_1.mp4` | `ae0df5e0c3852d087f2972087198d1170f63b48edd3f2e92e5c917d9b66b93ad` |
| `2022_BCN_FinalM_1.mp4` | `1ec35c94ce13ad7f1a53fb75e303973500bb86a3c515b35c31d142590f096caa` |
| `2022_BCN_FinalF_1_sample.mp4` | `6f9e0959f07d021f42f9d68eb6fcea041f6b16bff68a5bee058ef55c628ca990` |

  **Comparación y alineación medidas en T-140 (2026-12-18, `pc3080`; cifras en `benchmarks/b03/data_check.json` y
  `gt_check_*.json`):**
  - Los tres tipos de etiqueta que están en las dos versiones (`*_ball.json`, `*_pose.json`, `*_shots.csv`) son
    **idénticos byte a byte** (mismo SHA-256: F `*_ball.json` `e2de44ab…1cafc6`, M `069bccb3…3f7d92`); `*_homography.json`
    sólo está en 17020011. Se usa la GT de 17020011 (la regla de elección da igual al ser idénticas).
  - Vídeos: SHA-256 igual a la tabla de arriba, 1920×1080, 30,0 fps y **45 934 y 53 953 fotogramas por decodificación
    secuencial completa** con OpenCV.
  - Alineación (`b03 check-gt`: pico de la doble diferencia temporal dentro de la caja GT ampliada 3 px, con control de
    desfase): F `hit(0)` = 0,803 y `med(0)` = 3,48 px con 300 fotogramas (10 tramos de 30), y los desfases ±1, ±2, ±5, ±15 dan
    `hit` ≤ 0,15 y `med` ≥ 18 px; M `hit(0)` = 0,808 y `med(0)` = 3,52 px con **120** fotogramas: los tramos 4–9 del clip M
    no tienen ningún fotograma con pelota etiquetada en `t−2`, `t` y `t+2` y movimiento ≥ 12 px, así que la comprobación de M
    sólo cubre el primer 40 % del clip. Los dos clips pasan los umbrales (fijados antes de medir).
  Uso: sólo investigación (fotogramas de TV con derechos); nada al repo y modelos `research_only` (`LICENSE_AUDIT.md`).
- **Tramo de la GT de pelota sin cajas (T-290, 2026-12-23).** Regla `labeled-range/v1` (un extremo de clip con ≥ 900
  fotogramas seguidos sin caja es «sin etiqueta»; sólo mira las etiquetas y la longitud del clip), aplicada a los
  `*_ball.json` de 17020011:
  - `FinalM_1`: rango etiquetado `[0, 21473)`; **32 480** fotogramas fuera del rango (todos con imagen, ninguna caja),
    que no son vacíos ni puntos; dentro, 19 259 con punto, 2 088 vacíos, 61 ambiguos y 65 sin imagen.
  - `FinalF_1`: el clip entero `[0, 45934)`, 0 excluidos (37 903 con punto, 8 030 vacíos, 1 ambiguo).
  - Versionado en `PT100-z17020011-FM@v2` (manifiesto y `gt_check_*_v2.json`). Las etiquetas no se tocan.
- **Uso recomendado:**
  - preentrenamiento de pelota y pose;
  - **ground truth de posiciones para benchmark de tracking** (B-02);
  - clasificación de golpes gruesa.
- **Split recomendado:** entrenar y validar con un partido (validación por bloques de rally, no por fotograma),
  testear con el otro, y repetir invirtiéndolos.
- **Riesgo legal:** las etiquetas son CC-BY. Los **fotogramas** salen de una emisión con derechos. Para uso
  personal de investigación hay que descargarlos uno mismo. No redistribuir los fotogramas ni los modelos
  entrenados con ellos sin revisar los derechos.
- **Dónde puede estar (T-140, 2026-12-20):** en el Mac y el PC propios (ADR-032). En el volumen privado de RunPod, sólo el
  partido F, para entrenar y evaluar, sin redistribuir, con borrado al terminar y como tarde a los 30 días. Lo de RunPod **no
  tiene efecto hasta el `HUMAN-DECISION` del usuario** (enmienda de ADR-015).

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
