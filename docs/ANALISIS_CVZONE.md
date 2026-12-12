# Análisis del proyecto «Padel Analysis with YOLO» (CVZone)

Fecha: 2026-11-29. Material revisado: el código del curso de CV Academy (unos 5.300 líneas
de Python en 58 ficheros, más la guía HTML con sus métricas). No se revisaron los pesos
(`models/ball_yolo11n.pt`, `models/yolo11n.pt`) ni el vídeo. **No se ha ejecutado nada**:
todo lo que sigue sale de leer el código y las cifras que publica la propia guía.
Aquí no se copia código del curso, solo se describen sus ideas.

## 1. Resumen

Es un curso didáctico muy cuidado, pero **no sirve como base para hacer un fork**. Resuelve
un problema distinto al nuestro: analiza **retransmisiones de TV** con cortes de cámara, no
una cámara fija. Además está escrito como scripts sueltos para principiantes, sin tests ni
paquete. En cambio, tiene **varias ideas valiosas y ya medidas** que conviene incorporar a
nuestro backlog, sobre todo **detectar los golpes por el sonido** y **los dos datasets
públicos de pelota**.

**Recomendación:** seguir con nuestra base y usar este proyecto como referencia. Se
reimplementan las ideas útiles con nuestros tests sobre el simulador, sin copiar el código.

## 2. Licencia y condiciones

- El zip **no incluye fichero de licencia**. Por defecto, eso significa «todos los derechos
  reservados»: no se puede redistribuir el código ni meterlo en nuestro repositorio. Las ideas
  y algoritmos sí pueden reimplementarse.
- **Condiciones de CV Academy (leídas 2026-12-12, T-101):** conceden sólo una licencia de
  visualización personal, no comercial y temporal (descargar y ver los materiales). Prohíben
  modificarlos, copiarlos, usarlos con fines comerciales o en exhibición pública,
  descompilarlos, quitar avisos de copyright y transferirlos o replicarlos en otro servidor.
  La licencia termina si se incumple y obliga a destruir las copias.
  Conclusión: nada del zip (código, pesos ni vídeo) entra en el repositorio ni en el pipeline;
  el zip sólo se usa para consulta personal en la máquina del usuario y no se ejecuta ni se
  sube a RunPod ni a ningún otro servidor.
- **Ultralytics (YOLO) tiene licencia AGPL-3.0.** Afecta tanto a sus modelos como a los
  nuestros, porque nuestra arquitectura también usa YOLO. Para uso personal no hay
  problema. Para el **SaaS** habrá que comprar la licencia Enterprise de Ultralytics,
  publicar el código o usar otro detector. Esto debería entrar en el ADR de T-060.
- Los datasets de pelota son de Roboflow Universe (`padel-ball`, 11.936 imágenes, y
  `detection-balls`, 2.689). Cada uno tiene su propia licencia, a menudo CC BY 4.0, que
  hay que comprobar antes de usarlos.

## 3. Qué hace (pipeline)

| Fase | Qué hace | Resultado que publica la guía (sobre su único vídeo) |
|---|---|---|
| 1 Básico | YOLO11n detecta personas (`imgsz=1280`); filtra por pies dentro de la pista; elimina cajas duplicadas; distingue si la toma es la cámara principal (huella en gris de la pista); homografía con las 4 esquinas | 4 jugadores en el 87 % de los fotogramas de cámara principal |
| 2 Identidad | BoT-SORT sin compensación de movimiento; 4 números fijos con algoritmo húngaro; parejas por lado de la red; cambio de lado por color de camiseta en LAB tras cada corte; compañeros por histogramas de color de 5 partes del cuerpo + mitad lateral | 37/37 puntos con equipos correctos; 65/65 comprobaciones de nombres correctas tras un corte |
| 3 Estadísticas de jugador | Suavizado exponencial + filtro de saltos; distancia; velocidad en ventana de 0,5 s; mapas de calor de 25 cm; red/fondo; regiones (demasiado cerca / ideal / fondo); «la cuerda» (separación lateral entre compañeros y si se mueven juntos); modo de pareja ataque/defensa/mixto | Sin validación numérica (sin ground truth) |
| 4 Pelota y golpes | YOLO11n entrenado con 2 datasets de Roboflow; Kalman de 6 estados (posición, velocidad, aceleración) en píxeles; **golpes por sonido** (chasquido por encima de 6 kHz) + pelota cerca del jugador + turnos de pareja; cambios bruscos de dirección como plan B sin sonido; inicio y fin de rally por reglas de tiempo | Pelota: mAP50 0,685, P 75 % / R 70 %, encontrada en ~62 % de los fotogramas de rally. Golpes: 19/20 en un rally revisado. Rallies: 36/41 puntos exactos |

Funciona **en línea** (fotograma a fotograma, con ~0,8 s de retraso), así que valdría para
directo.

## 4. Calidad del código

**A favor:**
- Muy legible y bien comentado. Cada decisión está justificada y medida en la guía.
- Lógica de tiempo real bien pensada: el sonido se lee solo hasta el fotograma actual.
- Medidas de rendimiento concretas (por ejemplo, quitar la compensación de movimiento de
  BoT-SORT ahorra un tercio del tiempo sin cambiar resultados).

**En contra:**
- **Sin tests.** Todas las métricas son conteos a mano sobre **un solo vídeo** (resúmenes de
  TV). Los umbrales (80 px, 60 px/fotograma, 25 dB…) están ajustados a esa resolución y esa
  retransmisión, así que es probable que no se generalicen.
- Todo está en **píxeles** en la parte de pelota: el Kalman y los cambios de dirección
  dependen de la resolución y de la perspectiva.
- Homografía con **solo 4 esquinas** (`getPerspectiveTransform`), sin aprovechar más puntos.
  Los pies se toman del borde inferior de la caja, no de los keypoints.
- Scripts sueltos, rutas relativas, `device=0` fijo y Windows como plataforma principal.
  Detección y análisis van mezclados en el mismo bucle, así que no se puede reanalizar sin
  volver a pasar el vídeo.
- Gran parte de la complejidad existe por los **cortes de TV** (detectar la cámara
  principal, recuperar identidades tras cada corte, detectar partido nuevo). Con nuestra
  cámara fija esos problemas casi desaparecen.
- La propia guía reconoce que no detecta winners ni errores y que no ha podido probar la
  detección del saque.

## 5. Comparación con nuestro proyecto

| Aspecto | CVZone | Nosotros | Mejor |
|---|---|---|---|
| Escenario | TV con cortes | Cámara fija por pista | Nosotros (es el producto que queremos) |
| Calibración | 4 esquinas | DLT normalizado con ≥4 puntos con nombre | Nosotros |
| Identidad de jugadores | Muy trabajada tras cortes (color en LAB, histogramas por partes del cuerpo) | Húngaro + predicción + embedding de apariencia + penalización por cruzar la red | Empate. Lo suyo, más probado con datos reales; lo nuestro, mejor planteado para cámara fija |
| Estadísticas de jugador | Implementadas | En el backlog (T-010…T-014) | Ellos, de momento. Sus métricas tácticas (cuerda, regiones) son buenas ideas |
| Detector de pelota | Entrenado (mAP50 0,685) | Ninguno aún (T-031, T-042) | Ellos |
| Eventos de pelota | Cambios bruscos con ajuste a ambos lados, sin usar el fotograma del contacto | Polinomios + clasificación (2º bote mal clasificado, ver T-003) | Por comprobar en el simulador |
| Golpes | **Sonido** + posición + turnos | Solo trayectoria | Ellos, claramente |
| Puntos y rallies | Reglas de tiempo medidas | T-022 sin empezar | Ellos, de momento |
| Tests | Ninguno | Simulador con ground truth exacto + gate | Nosotros |
| Arquitectura (detect/analyze, jobs, SaaS) | No existe | Diseñada | Nosotros |

## 6. Ideas a incorporar (por valor)

1. **Golpes por audio.** Es la idea más valiosa: el chasquido de la pala (subida ≥25 dB por
   encima de 6 kHz y caída en pocos ms) dice *cuándo* hubo golpe, la pelota cerca de un
   jugador dice *quién* y los turnos de pareja resuelven los casos dudosos. Exige que la
   cámara IP tenga **micrófono** (decisión de hardware) y que el formato de detecciones
   incluya el audio o los eventos de audio.
2. **Datasets públicos de pelota** (Roboflow `padel-ball` + `detection-balls`) para
   preentrenar el detector antes de etiquetar nuestros partidos. Reduce el coste de T-040 a
   T-042. Su resultado publicado (mAP50 0,685; pelota en el 62 % de fotogramas) es sólo una
   **referencia cualitativa no verificada**, no una línea base medida ni la meta.
3. **Ajuste de cambios de dirección a ambos lados del contacto, excluyendo el fotograma del
   contacto**, con comprobación de suavidad y ángulo mínimo. Es candidata directa para
   arreglar T-003; se puede validar en nuestro simulador.
4. **Métricas tácticas:** regiones respecto a la red (<2,25 m / 2,25–5,5 m / >5,5 m), la
   **cuerda** (separación lateral 2,75–5,5 m y porcentaje de desplazamientos conjuntos) y
   el modo de pareja ataque/defensa/mixto. Amplían T-013 y T-014. Los umbrales son
   heurísticas de entrenador y deberían ser configurables.
5. **Reglas de fin de rally** con datos: huecos entre golpes de 1,3 s típicos y por debajo de
   3,1 s el 95 % de las veces. Fin tras 2,5 s sin golpe y 1 s sin pelota, o tras 5 s sin
   golpe. Útil como punto de partida para T-022.
6. **Apariencia por partes del cuerpo** (histogramas HSV de cabeza, camiseta, pantalón,
   piernas y zapatillas, enmascarando el azul de la pista). Es un buen descriptor barato
   para nuestro coste de apariencia sin necesitar un modelo de re-id.
7. **Detalles prácticos:** BoT-SORT sin compensación de movimiento con cámara fija;
   inferencia a 1280 px para la pelota lejana; no desplazar el tono en el aumento de datos
   (el amarillo es una pista clave); ruido de los pies de unos 13 cm por fotograma.

## 7. Tareas propuestas para el backlog (pendientes de tu aprobación)

- **T-006** — Añadir una sección de licencias al ADR: Ultralytics AGPL-3.0, alternativas
  para el SaaS y licencias de los datasets (deps: —) #human
- **T-024** — Detector de cambios de dirección con ajuste a ambos lados del contacto
  (idea de CVZone) comparado con el actual sobre `padel.sim`; quedarse el mejor. Cierra el
  fallo del 2º bote (deps: T-003)
- **T-025** — Métricas tácticas: regiones respecto a la red, la cuerda y el modo de pareja,
  con umbrales configurables y tests en el simulador (deps: T-013, T-014)
- **T-026** — Reglas de inicio y fin de rally por tiempo como base de T-022, con tests
  sintéticos (deps: T-020)
- **T-036** — Audio: extraer eventos de chasquido de pala del vídeo o del stream a
  `detections.jsonl`, con test sobre audio sintético (deps: T-005, T-032). Requiere
  confirmar que la cámara tiene micrófono #human
- **T-037** — Golpes por fusión de audio, trayectoria y turnos, comparado con solo
  trayectoria (deps: T-021, T-036)
- **T-045** — Preentrenar el detector de pelota con los datasets de Roboflow (comprobar
  licencias) y medirlo con nuestros datos; la cifra de CVZone (mAP50 0,685) es sólo una
  referencia cualitativa no verificada, no una línea base medida (deps: T-041) #gpu

## 8. Prueba en el simulador: detector de cambios de dirección (idea 3)

Script: `scripts/experiments/compare_kinks.py 1.0 4.0` (reimplementación propia de la idea, no
su código). Se usaron 200 trayectorias aleatorias de 2 s a 30 fps con ruido de 1 px. Solo
cuentan los eventos con un cambio de velocidad de al menos 4 m/s. Un evento cuenta como
acierto si se localiza a ±2 fotogramas; aquí no se mide la clasificación.

| Pérdidas de detección | Método | Recall total | Botes | Paredes | Falsos positivos | Error temporal |
|---|---|---|---|---|---|---|
| 0 % | Nuestro | 66,3 % | 57 % | 89 % | 48 | 0,31 fot. |
| 0 % | Idea CVZone | 68,2 % | 66 % | 84 % | 50 | 0,64 fot. |
| 10 % | Nuestro | 65,2 % | 55 % | 88 % | 44 | 0,38 fot. |
| 10 % | Idea CVZone | 68,7 % | 66 % | 85 % | 67 | 0,73 fot. |
| 30 % | Nuestro | 62,8 % | 50 % | 88 % | 37 | 0,53 fot. |
| 30 % | Idea CVZone | 61,5 % | 56 % | 80 % | 97 | 0,94 fot. |

(Regenerada en T-001 con la nueva `Camera.default()`; la primera medición, con la pose antigua,
daba cifras 1–2 puntos distintas y las mismas conclusiones.)

Conclusiones:
- La idea de CVZone **detecta más botes** (+9 a +11 puntos con pocas pérdidas), pero tiene **peor
  precisión temporal**, más falsos positivos y algo peor en paredes. Además, se degrada con
  un 30 % de pérdidas.
- **Ninguno de los dos se acerca al objetivo de T-003** (botes ≥ 95 %). El problema es más
  de fondo que elegir entre los dos métodos. Lo más prometedor parece combinarlos (el ajuste
  a ambos lados para proponer candidatos y nuestro refinado para fijar el instante),
  revisando además las trayectorias de prueba, que son exigentes: hasta 25 m/s y varios
  rebotes en 2 s.

## 9. Pendiente

- Resuelto en T-101 (2026-12-12): los términos de CV Academy no permiten usar sus pesos
  (`ball_yolo11n.pt`) fuera de la visualización personal ni replicarlos en otro servidor
  (RunPod lo es), así que no se prueban en GPU ni sobre vídeo de nuestra cámara.
