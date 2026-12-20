# Hallazgos de investigación — Fase 0

Fecha: 2026-11-29. Resumen ejecutivo de `REPOSITORY_AUDIT.md`, `CAPABILITY_MATRIX.md`, `MODEL_COMPARISON.md`,
`DATASET_INVENTORY.md` y `LICENSE_AUDIT.md`.

## Los 10 hallazgos que cambian decisiones

1. **No hay base directa reutilizable.** Las tres candidatas P0 públicas fallan por motivos distintos:
   - Padex: broadcast, offline, GPL-3.0.
   - PadelTracker: sin licencia, métricas con fuga.
   - padel-cv-pipeline: sin licencia y con pesos NC-SA.
   - CVZone: auditado en T-101 (2026-12-12); las condiciones de CV Academy impiden reutilizarlo (sólo uso
     personal no comercial, sin modificar ni redistribuir).
2. **10 de los 15 repos públicos no tienen licencia alguna** (11 contando PadelVic, sólo investigación). Legalmente no podemos reutilizar ni su código ni sus pesos.
3. **No existe ningún peso público de pelota de pádel con licencia utilizable.** Entrenar el nuestro es inevitable.
4. **Las métricas de pelota publicadas no son fiables ni comparables:**
   - PadelTracker (mAP 0,91) y la tesis de la UPC (93 %) mezclan fotogramas del mismo partido en train y test.
   - El único resultado con split honesto (padel_analyzer, P = R = 0,64 a 15 px) usa 52 etiquetas.
5. **El dominio importa más que la arquitectura.** Casi todo el trabajo previo es **broadcast del WPT**, con
   cámara móvil, zoom y cortes. Nuestro caso es una **cámara IP fija de club**: otra óptica, otra altura y otra
   luz. Sólo PadelVic y el dataset de Decorte son de cámara fija.
6. **PadelTracker100 aporta más de lo que se usa:** posiciones en metros de los 4 jugadores por fotograma, que
   sirven de ground truth de tracking, más pose y tipos de golpe. Pero **no tiene botes, paredes ni puntos**, y
   los vídeos hay que obtenerlos aparte.
7. **El audio es la vía más barata y fiable para detectar golpes** (F1 = 0,92 en el paper de Decorte, con cámara
   fija). Hay que comprobar si la cámara IP del club graba audio sincronizado.
8. **El tiempo real con RTSP está casi sin resolver.** Sólo padel_analyzer tiene un modo en vivo que acepta una
   URL RTSP (`cv2.VideoCapture`), sin cifras de latencia ni de fotogramas perdidos. Padex funciona a unos 5 fps
   en Apple Silicon [A]. La ingesta robusta y causal es territorio propio.
9. **El marcador automático sólo es realista con revisión humana.** padel_analyzer, el único que lo implementa,
   propone cada punto con su evidencia y un humano lo confirma.
10. **Licencias:** Ultralytics (AGPL) es aceptable ahora e inaceptable en un SaaS sin licencia. RF-DETR
    (Apache-2.0) es la alternativa limpia. Diseñar con la interfaz de detector intercambiable desde el día 1.

## Componentes que sí aprovecharemos (candidatos, pendientes de benchmark)

| Necesidad | Componente | Licencia | Estado |
|---|---|---|---|
| Detección de jugadores | RF-DETR (S/M) y YOLO11/26 como comparación | Apache / AGPL | B-01 |
| Tracking | `roboflow/trackers` (ByteTrack/OC-SORT) frente a nuestro asignador geométrico | Apache / propio | B-02 |
| Pelota (entrenamiento y evaluación) | WASB-SBDT | MIT | B-03 |
| Trayectorias parabólicas | `ball_tracking_padel/trajectories` | MIT (atribución) | Portar tras B-03 |
| Utilidades de vídeo y anotación | `supervision`, OpenCV, FFmpeg | MIT / Apache / LGPL | — |
| Datos de pelota, pose y golpes | PadelTracker100 (etiquetas) | CC-BY-4.0 | Preentrenamiento |
| Datos de cámara fija | PadelVic | Investigación | Sólo benchmark |
| Ideas de diseño (sin copiar código) | padel_analyzer: registro de modelos con evidencia, split por rally, revisión humana del marcador. Padex: interfaces por estrategia, esquemas | — | — |

## Preguntas abiertas que bloquean decisiones

| # | Pregunta | Quién | Tarea |
|---|---|---|---|
| Q1 | ¿Qué cámara IP exactamente? Resolución, fps, códec, **audio**, altura y posición, RTSP | Usuario | T-100 |
| Q2 | Acceso a CVZone: ficheros y condiciones de uso. **Respondida en T-101: sólo uso personal no comercial, sin modificar ni redistribuir; opción A descartada** | Usuario | T-101 |
| Q3 | ¿Nos interesa pedir licencia a padel_analyzer? | Usuario | T-102 |
| Q4 | Licencia real del dataset de Decorte / Play Sports. **Respondida en T-103: no hay ninguna declarada**; queda decidir el uso (T-153) | Investigación → Usuario | T-103 → T-153 |
| Q5 | ¿La RTX 3080 es de 10 o de 12 GB? ¿Hay Tailscale y SSH ya funcionando en WSL2? | Usuario | T-160 |
| Q6 | ¿Hay consentimiento de los jugadores para grabar y etiquetar? | Usuario | T-120 |

## Qué no se ha podido verificar en esta fase

- **Nada ejecutado:** ni código ni pesos de terceros. Sin GPU en el entorno de auditoría.
- **Paper de PadelTracker100** (PMC12926558) y **posts de Reddit** (PadelOptic, Padel Video Analyzer): ya no
  pendientes. Siguen bloqueados para herramientas automáticas, pero el usuario pegó el texto y se leyeron el
  2026-12-08 (T-106, nivel [A]). Del paper: la GT de pelota es semiautomática (IoU entre anotadores 0,677 con cajas
  de ~10 px, suelo de ruido estimado en ~2 px [D], posible sesgo a favor de detectores tipo YOLO), la presencia de
  pelota es alta en los dos partidos (82,5 % en F y 90,2 % en M, en el rango etiquetado; el 35,8 % de M que se deduce
  del paper, citado antes aquí como «muy distinta entre partidos», sale de contar como vacíos los 32 480 fotogramas
  posteriores al 21472, sin ninguna etiqueta de pelota; corregido por el PO el 2026-12-20, aprobado por el usuario),
  `location_m` no documenta ejes y supone el
  tobillo a altura 0 (no sirve para calibrar esa altura, T-039), y los golpes son ventanas (no dan el instante,
  T-141). De Reddit: ninguna cifra utilizable (91 % sin protocolo; F1 0,95 in-sample); confirman la calibración
  manual, el audio como vía de golpes y que el fin de punto necesita revisión humana (hallazgo 9). Pendiente: T-234
  (convención de `location_m` y conteos) y T-235 (auditoría manual de la GT de pelota).
- **CVZone:** de pago. Resuelto en T-101 (2026-12-12): el usuario aportó el zip y las condiciones; código
  auditado sin ejecutar (`docs/ANALISIS_CVZONE.md`), no reutilizable (ver Q2).
