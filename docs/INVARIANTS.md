# Invariantes

Reglas que todo diseño, commit y revisión debe conservar. Las mantiene el Tech Lead (los diseños las cumplen), el
revisor adversarial las recorre una por una y el revisor de PR comprueba el diff contra ellas. Cada punto es
corto, comprobable y dice dónde vive en el código.

Formato: **nombre** — regla — dónde — por qué — cómo se ve una violación.

## Geometría y unidades

- **Sistema de coordenadas de pista** — metros, `x∈[0,10]` ancho, `y∈[0,20]` largo, red en `y=10`, `y<10` = mitad
  cercana a la cámara. — `src/padel/court.py` (`in_court`, `side_of`, `zone_of`). — Todo el análisis lo comparte.
  — Violación: un `y` en píxeles, ejes cambiados o una red en otro sitio.
- **Imagen** — píxeles `(u, v)`, `v` hacia abajo; la homografía va de imagen a pista (`fit_homography`,
  `apply_homography`). — Violación: mezclar `(v, u)` o aplicar la inversa sin decirlo.
- **Distorsión de la lente** — con `CourtCalibration.k1 ≠ 0` (modelo de división de un parámetro, T-269, ADR-031)
  las homografías (`H_img2court`, `H_court2img`) y la cámara de `camera()` viven en el espacio de imagen SIN
  distorsión; un píxel real (clic, detección, dibujo) sólo pasa a pista y vuelve por `to_court`/`to_image` o por
  `undistort_points`/`distort_points` de `court.py`, la única implementación del modelo (la usa también `padel.sim`).
  Con `k1 = 0` (o un `calib.json` sin `k1`) todo es bit a bit igual que antes de T-269. El análisis quita la
  distorsión **una sola vez, a la entrada** (T-270, ADR-033): `tracking.lens_input.prepare(frames, calib, image_size)`
  comprueba la resolución (calibración y detecciones distintas → `ValueError` con los dos tamaños, también con
  `k1 = 0`), lleva pelota, keypoints y cajas al espacio sin distorsión (un punto fuera del dominio es una pérdida
  contada: pelota `None`, keypoint `(nan, nan, 0)`, persona descartada; nunca un valor inventado) y devuelve la
  **vista** (`CourtCalibration.undistorted()`: misma `H`, `k1 = 0`, `lens` con el marco del fotograma; no se guarda);
  con `k1 = 0` devuelve los mismos objetos. Tracker, `track_ball` y juez de saque rechazan (`ValueError`) una
  calibración con `k1 ≠ 0`. El tracker decide los bordes recortados en píxeles reales (lados fijados al marco) y su
  plantilla pasa por la misma transformación que la caja observada; `meas_noise_px` es de píxeles reales. Los píxeles
  que salen del análisis (cajas de `PlayerTrack`, `uv` de la pelota, `bounce_uv`) están en ese espacio de análisis.
  — `src/padel/court.py`, `src/padel/tracking/lens_input.py`, `tracking/players.py`. —
  Violación: aplicar `H_img2court` o `camera()` a un píxel real con `k1 ≠ 0`, una segunda copia de la fórmula, un
  `calib.json` sin `k1` que cambie alguna salida, un `k1 ≠ 0` sin `image_size`, quitar la distorsión dos veces (la
  original en vez de la vista tras `prepare`), un borde de imagen decidido en el espacio sin distorsión o un `NaN` de
  la lente convertido en posición.
- **Cámara ajustada con puntos de altura** — `camera()` supone el punto principal en el centro salvo que la calibración
  traiga `pinhole`, ajustada con los clics del suelo y los de altura conocida (T-047, ADR-040). La homografía nunca
  cambia por esos puntos. Si la regla de aceptación falla (rango, pose, rms, incertidumbre del punto principal o
  dependencia de un solo clic: quitar cualquiera no puede dejarlo indeterminado ni moverlo más de 6 px), se
  avisa con el motivo y `camera()` es la de siempre; la regla no lee la verdad del simulador. Sin puntos de altura todo
  es bit a bit igual, también el `calib.json`. `pinhole` y `H_img2court` salen de los mismos clics: quien cambie la
  homografía no conserva la cámara (`refine_calibration` la rechaza con `ok=False`). No se combina con `k1 ≠ 0`. —
  `src/padel/court.py`, `src/padel/court_lines.py`. — Violación: usar una cámara rechazada, un rechazo sin aviso, una `H`
  nueva con la `pinhole` vieja, comprobar la incertidumbre con una pseudoinversa sin mirar antes el rango,
  dar por bueno un ajuste sin redundancia porque su rms es bajo, o citar el
  reglamento como fuente de unas alturas sin haberlo comprobado.
- **Unidades explícitas** — distancias en m, tiempos en s, velocidades en m/s internamente (km/h sólo al
  presentar); fotograma ≠ tiempo: la conversión usa el `timestamp` o el fps real del vídeo. — Violación: dividir
  por 30 a fuego, sumar px con m, comparar s con fotogramas.
- **Sin 3D de la pelota en el aire** — con una cámara sólo los botes (suelo) y los golpes (≈ posición del jugador)
  dan coordenadas reales; la velocidad es "horizontal media estimada" entre eventos. —
  `src/padel/tracking/ball.py`, `ball_events.py`. — Violación: una "velocidad 3D" o una altura presentadas como
  medidas.
- **Refinado de la calibración y cámara movida** — el refinado por líneas sólo usa las líneas pintadas del suelo
  (nunca la red) y, si una guarda falla (líneas insuficientes o mal condicionadas, fracción de muestras aceptadas
  baja o cambio en el suelo por encima del tope), devuelve la calibración de entrada intacta con `ok=False` y el
  motivo, nunca una a medias; no muta la de entrada. Con distorsión (`k1 ≠ 0`, T-271, ADR-034) las muestras siguen
  las líneas curvas (`distort_points` de la `H` sin distorsión) y se miden en píxeles reales; el ajuste es en el
  espacio sin distorsión con el residuo expresado en píxeles reales y **reajusta `k1` junto con la homografía sólo si
  la calibración de entrada lo trae ≠ 0** (con `k1 = 0` el camino de T-111, bit a bit, sin liberar `k1`); un `k1` de
  entrada o reajustado en la cota (`|k1| > K1_BOUND − 0,001`, `K1_BOUND = 0,9` de `court.py`) falla cerrado; el
  cambio en el suelo (paro y tope) se mide a través de la imagen real con los dos `k1`; la calibración devuelta lleva
  `H` y `k1` del mismo ajuste. El monitor de cámara movida usa las mismas muestras curvas y nunca cambia `k1`. Las
  imágenes son píxeles reales: una vista sin distorsión (T-270) no es una entrada válida. El aviso de cámara movida
  mide contra su propia referencia (sus
  primeras comprobaciones), con periodo en segundos sobre `t` real, y avisa una vez por evento. En estos módulos el
  centro del píxel (fila `i`, columna `j`) está en `(u, v) = (j, i)`. Consumen imágenes: lado detect/calibración; no
  los importan `analytics` ni `tracking`, y no importan `padel.sim`. — `src/padel/court_lines.py`; T-111, T-271. —
  Violación: devolver una homografía refinada con una guarda fallida, un periodo en fotogramas, un aviso por
  comprobación en vez de por evento, muestrear con medio píxel de desplazamiento o leer la verdad del simulador;
  con lente: muestras rectas, liberar `k1` con `k1 = 0` de entrada, devolver la `H` nueva con el `k1` viejo (o al
  revés), un `ok` con `k1` en la cota, un monitor que reajusta `k1` o una copia de la fórmula de la lente fuera de
  `court.py`.
- **Golpes y velocidad de golpe** — un golpe es del jugador más cercano a la posición del evento en su instante, en su
  misma mitad y dentro de un radio configurable; si no hay ninguno queda «sin asignar» y se cuenta, nunca se reparte a
  la fuerza, y la asignación nunca lee el `player` que traiga el evento. Su velocidad es la «velocidad horizontal media
  estimada» (declarada así en la salida): distancia en el suelo entre la posición del jugador que golpea y el evento
  inmediato siguiente (bote o pared con posición, o golpe asignado: su jugador), dividida por el tiempo entre ambos;
  cualquier otro siguiente (sin posición, sin asignar, otro tipo, `dt` menor que el mínimo o ninguno) da `None`, nunca
  0. La posición de un jugador en un instante sale de `SmoothedTrack` sin cruzar cortes ni extrapolar. —
  `src/padel/analytics/shots.py`; T-021. — Violación: «velocidad de salida» o 3D, un golpe asignado por alternancia o
  al más cercano fuera del radio, saltar un evento sin posición para medir hasta el siguiente, o una velocidad 0 donde
  no hay dato.

## Jugadores

- **Identidades estables** — P1, P2 = pareja T1 (empieza en la mitad cercana); P3, P4 = pareja T2; las parejas no
  cambian con el cambio de lado. Con `team_fix=True` (**apagada por defecto**, T-306, ADR-042) una mezcla 2-2 sostenida
  `team_fix_s` segundos se deshace hacia atrás intercambiando a dos rivales, y sólo si los dos tienen un hueco cerrado
  hace poco: la posición sola nunca basta. La corrección deja coherentes posiciones, cajas y `side_changes` de
  `result()`, y se anota en `team_fixes` con su corte y con `sure`, que es un indicio y no una garantía.
  `team_fix` no altera ninguna asignación: sin correcciones, la salida es idéntica a la apagada; con ellas, lo es antes
  del menor `cut_frame`. Con `team_fix=False` no se ejecuta nada de esto. Encenderla por defecto lo decide el usuario con el partido real (T-306
  (g)). Entre compañeros, el lado (T-312) es un paso posterior y aparte: ver «Lado de los compañeros». —
  `src/padel/types.py` (`team_of`, `partner_of`), `tracking/players.py`. —
  Violación: reasignar IDs por posición tras un cambio de lado, corregir sin hueco en los dos rivales, una corrección sin
  anotar, presentar `sure` como garantía o una salida distinta con `team_fix=False`.
- **Lado de los compañeros** — `review_sides` (T-312, ADR-044) es una función pura posterior al tracker y a la ropa que
  **supone** que cada pareja conserva su lado; no es una prueba de identidad. No cambia ninguna asignación, nunca es un
  parámetro de `PlayerTracker`, decide cada pareja sin mirar a la otra y nunca intercambia a dos rivales. Sólo intercambia
  dos nombres si los lados salen cambiados de forma sostenida (segundos de evidencia, nunca un fotograma suelto ni una jugada
  corta en medio del vídeo) y ese tramo empieza en una duda y acaba en otra posterior o con el vídeo. **Límite declarado:** en
  los dos extremos del vídeo una jugada corta sí puede cambiarlos. Al principio, desde `REF_S` netos se aprende como
  referencia y, si la vuelta queda tapada por una duda, se intercambia todo lo que sigue; al final, el tramo sólo necesita unos
  11 s netos y una duda al empezar. **Con un comienzo dudoso se calla** (T-315, ADR-047): si había algo que corregir, esa pareja sale
  idéntica a la entrada y con una sola anotación propia (`unclear_start`), distinta de «no se sabe»; el comienzo dudoso sólo quita
  correcciones, nunca añade una. Es duda que los dos estén muy juntos, o un hueco que
  pueda explicar un cruce de nombres: el otro nombre apareció donde se perdió o volvió el que falta, o faltaron los dos, cada
  uno más de `GAP_S` segundos, y les dio tiempo a cruzarse. Que falte uno con el otro a la vista en su sitio no es duda, aunque
  al otro se le pierda algún fotograma suelto. Un cambio visto sin duda conserva los nombres. Sin lados claros, «no se sabe» y nada cambia. Lo que la ropa asegura no se toca: la corrección que
  lo contradiga se descarta entera y se anota. Lo que el usuario indique a mano manda sobre la suposición. Cada decisión
  queda anotada y ninguna se presenta como segura. Sin correcciones, la salida es idéntica a la de entrada; con ellas,
  posiciones, cajas y `side_changes` salen coherentes. Desde T-318 (ADR-049), **sólo en vídeos de 20 minutos o menos**
  (`SHORT_MAX_S`, duración total con el último periodo incluido), un cambio cuyo cruce se vio entero tras un tramo de `SWITCH_S` netos o más
  no se atribuye a una duda que quede a `SEEN_COST_S` segundos de evidencia o más. No es un cruce visto un signo que cambia por lo indicado a mano, ni un
  movimiento que nadie puede andar y que acaba donde podía estar el compañero (contando lo que pudo andar desde que se le vio) o excede lo andable en más de `SEEN_HARD_M`; otro paso largo es ruido. Ese paso sólo
  quita correcciones, nunca añade una. Las semillas 9500–9539 y 9800–9839 (ensayos de T-318) están gastadas: nadie las vuelve a ejecutar ni elige nada con sus salidas. Si
  tras un `real` conservado así saldría una corrección, la pareja entera se calla (`unknown`). En los de más de 20, decisiones y salida son las de
  antes de T-318 y un cambio visto con una duda cerca aún se puede corregir en falso; eso se declara.
  No se ofrece en `padel analyze` hasta que el informe avise de cada
  corrección supuesta y se pueda indicar un cambio a mano; entonces, apagada por defecto, y encenderla la decide el usuario.
  Tampoco se ofrece mientras SC15 (a) de `docs/designs/T-312.md` siga incumplido (una referencia aprendida con los nombres
  cambiados deshace su vuelta correcta y empeora lo que daba el tracker), salvo decisión expresa del usuario. Las semillas
  600–619 están gastadas: nadie las vuelve a ejecutar y no prueban ningún cambio de la regla, que necesita otra reserva. El
  partido real nunca ajusta nada. La reserva de T-315, 8200–8219, está gastada (QA la
  midió una vez, el 2026-12-31): criterio (a) INCUMPLIDO en (d1) con un 5 % de detecciones perdidas y 2 px, 3 de 35 parejas
  (máximo 2), aceptado por el usuario; lo arregla T-318, hasta 20 minutos. Nadie la vuelve a ejecutar ni prueba ningún cambio de la regla. —
  `src/padel/tracking/sides.py`; T-312, T-315, ADR-044, ADR-047. —
  Violación: corregir un tramo con un extremo a la vista, callar por un comienzo dudoso sin anotarlo o anotarlo como «no se sabe», tomar cualquier hueco por duda, un corte que no sea anterior a su fin, una corrección sin anotar o presentada como segura, cambiar un
  nombre asegurado por la ropa, tocar a la otra pareja, leer puntos, `sure` o `sim_truth`, umbrales en fotogramas, ofrecer la
  opción sin el aviso o con SC15 (a) incumplido sin decisión expresa del usuario, o una constante tocada tras ver la reserva o el partido real.
- **Posición en el suelo** — la posición de un jugador es su punto de apoyo (pies/tobillos) proyectado con la
  homografía, nunca el centro de la caja. `ground_position` sólo lee la detección, la calibración y la cámara (nunca
  `padel.sim`, `sim_truth` ni el estado del tracker). Los supuestos de cuerpo (`BODY_DEPTH`, proporción
  `PERSON_WIDTH/PERSON_HEIGHT`, `ANKLE_HEIGHT`, ganancia y tope de la fusión) son constantes de `tracking/players.py`.
  El suelo se proyecta siempre con la homografía, y de la cámara recuperada sólo se usan la dirección vertical y el
  centro óptico. La fusión de la altura del tobillo con la base del bbox está **apagada por defecto**
  (`fuse_bbox_base=False`); encenderla exige medida con datos reales (T-039). — `tracking/players.py`; T-007, T-038. —
  Violación: usar el centro de la bbox; leer la altura del tobillo o el fondo del cuerpo del simulador; proyectar el
  suelo con `cam.project`; una salida distinta con dos tobillos fiables y la configuración por defecto; elegir el lado
  de la pala (o del brazo extendido) con una constante.
- **Apariencia opcional en el tracker** — sin descriptores (`embedding`) el tracker es el geométrico y no ejecuta ningún
  camino de apariencia; la apariencia sólo desempata (coste añadido tras la puerta y la prueba de clutter) y corrige
  intercambios entre compañeros. Con la configuración por defecto (`swap_geo=False`, `team_fix=False`) es el único
  corrector de intercambios **dentro del tracker** (la ropa de T-307 es un paso posterior y no pasa por aquí: ver «Ropa
  tras un cruce»); si `swap_geo`, corrige después de la corrección geométrica (T-253, más abajo). Si
  `team_fix` corrige a dos rivales (T-306), sus prototipos y `n_emb` vuelven a la copia del corte (o a la última anterior), nunca se intercambian,
  las copias posteriores al corte se actualizan con la corrección, y los episodios abiertos de las dos parejas se cierran sin decidir; el prototipo de una identidad sólo aprende de asociaciones aisladas; descriptores no
  informativos no cambian nada. Con corrección retroactiva, la salida definitiva es `result()`, no lo que devuelve
  `update()`. Los umbrales del episodio de intercambio van en segundos (las observaciones mínimas se derivan del periodo
  medido en `fd.t`), y un track perdido más de `max_missing_s` no bloquea el aprendizaje de otro (T-243), salvo un rival
  que se perdió tapado (`occluded`): mientras no se le vuelva a asignar una detección, nadie de la otra pareja aprende a
  menos de `appearance_iso_m` de donde se le vio, porque esa caja puede tener a dos personas (T-250). En cambio sí
  mantiene abierto el episodio con su compañero hasta que reaparece. Pasados `swap_lost_learn_s` desde la última
  asignación del compañero ausente, su pareja vuelve a aprender, pero el episodio decide con los prototipos copiados
  al abrirse y, si intercambia, los restaura: lo aprendido en la ausencia nunca entra en la evidencia del episodio ni
  sobrevive a un intercambio (T-249). Mientras el episodio está abierto, la puerta de separación de prototipos
  (`_weight_eff`) usa para esa pareja la copia de apertura: lo aprendido en la ausencia no apaga la apariencia del
  resto del tracker (T-254). (Cerrar el episodio por la ausencia, sin evidencia, dejaba sin corregir el
  intercambio geométrico: `origin` 362 → 2698, revisión de T-243). En un fotograma con descriptores, una detección sin descriptor recibe en cada fila el coste neutro (la
  mediana de la fila sobre las que sí lo traen), ni premio ni castigo; un aprendizaje que dejaría el prototipo con norma
  ≈ 0 no se hace (T-243). Con dos compañeros (ninguno ausente) a menos de `appearance_mate_neutral_m` que se disputan dos detecciones
  admisibles a menos de esa distancia entre sí, la apariencia no decide entre ellos: sus dos filas de coste son iguales
  y entre ellos sólo corrige el episodio. Con una sola detección para los dos, la apariencia sí decide quién se la queda
  (el episodio no tiene evidencia para corregirlo) (T-247). —
  `tracking/players.py`, T-009, T-243, T-247. — Violación: actualizar el prototipo con una asignación
  ambigua, que la apariencia saque una detección de la puerta o de la prueba de clutter, una salida distinta sin
  descriptores, un mínimo de evidencia en fotogramas fijos, un track perdido que bloquea el aprendizaje de otro por su
  posición congelada sin ser un rival ocluido, aprender a menos de `appearance_iso_m` de donde se vio por última vez a un rival que se perdió ocluido, conservar tras una corrección de `team_fix` lo aprendido del rival desde el corte, cerrar sin decidir el episodio de un compañero que sólo está ausente (salvo por una corrección de `team_fix`), coste de apariencia 0 (premio) a una detección sin descriptor, un prototipo con NaN o filas de apariencia distintas para dos compañeros juntos que se disputan dos detecciones solapadas, o filas iguales cuando sólo hay una detección para los dos.
- **Ropa tras un cruce** — **apagada por defecto** en `detect` (`clothing=False`) y en `padel analyze` (`--clothing`);
  apagada, `detections.jsonl` y los ficheros del análisis son idénticos byte a byte, también `analyze_params.json`: la
  opción nunca es un parámetro de `PlayerTracker`. Encendida, enciende `team_fix` y revisa la salida del tracker con una
  función pura posterior (`review_clothing`), que no cambia ninguna asignación ni lee `sure`. El descriptor es color de
  torso y pantalón **relativo al suelo de al lado**, sin modelo; si no se puede medir es `None`, nunca ceros ni NaN, y se
  calcula en el lado detect sobre las cajas redondeadas como en el fichero. Sólo cambia nombres lo que la ropa asegura: la
  pareja y cada par de compañeros se deciden por separado, con margen sobre su error típico **y** un mínimo absoluto; lo
  demás es «no se sabe» y queda lo de T-306 (o, si cambia la pareja entera, la convención P1 ↔ P3, P2 ↔ P4, anotada como
  no sabida). La referencia sólo crece con tramos asegurados del todo. Cada episodio con hueco queda anotado; con
  `ref_after_gap` «asegurada» quiere decir «la misma persona que en la referencia», no el nombre del principio del vídeo.
  Posiciones, cajas y `side_changes` salen coherentes. Las semillas 500–519 son de QA y las respuestas del usuario sobre el
  partido real nunca ajustan nada. Encenderla por defecto lo decide el usuario. — `src/padel/detection/clothing.py`,
  `src/padel/tracking/clothing.py`; T-307, ADR-043. — Violación: color sin referir al suelo (asegura a dos personas
  vestidas igual con luz desigual), un nombre cambiado sin asegurar la pareja, una convención presentada como medida,
  callar `ref_after_gap`, `analyze` que abre el vídeo, una clave nueva con la opción apagada o una constante tocada tras
  la pasada real.
- **Trayectorias suavizadas** — las estadísticas de jugador (F1, T-011 en adelante) leen `SmoothedTrack`, no
  `PlayerTrack` crudo. El suavizado sólo rellena huecos de hasta `max_gap_s` (en segundos, con `t` real) con
  observación a ambos lados y dentro del mismo tramo, y los marca en `interpolated`; nunca extrapola antes del primer ni
  después del último observado; un hueco largo o un salto imposible corta el tramo (`segments`) y queda NaN. Un tramo
  de hasta `max_gap_s` con salto imposible a ambos lados (atípico del detector) se descarta como ausente, nunca sale
  como observado. Nada se suma ni se interpola a través de un corte. — `src/padel/tracking/smoothing.py`; T-010. —
  Violación: rellenar un hueco de 1 s, una posición antes de que arranque el tracker, un fotograma rellenado sin marca,
  un atípico de un fotograma entre dos saltos devuelto tal cual, o una distancia que cruza un corte de tramo.
- **Estadísticas de movimiento** — distancia y velocidades de jugador son horizontales en el suelo (m, m/s),
  estimadas del punto de apoyo suavizado, por tramo y con ventana en segundos sobre `t` real. La distancia sólo suma
  con la puerta de parada abierta y la salida declara el umbral (`gate_speed`) y la ventana; máx. y p95 sólo cuentan
  fotogramas en movimiento con ventana completa; el tiempo es la suma de `t_fin − t_ini` por tramo; una estadística
  sin datos es `None`. — `src/padel/analytics/movement.py`; T-011. — Violación: una distancia o una velocidad máx.
  sin puerta declarada, un jugador parado con velocidad máx. de su ruido, una ventana en fotogramas fijos, una media
  con `N·dt` o una «velocidad 3D».
- **Corrección geométrica de intercambios entre compañeros** — **apagada por defecto** (`swap_geo=False`): con la
  configuración por defecto no se ejecuta ningún camino geométrico nuevo y la salida es la de antes de T-253. Encenderla
  por defecto exige medida sobre movimiento real (B-02, T-259), no el banco sintético. **Si `swap_geo`**: al cerrarse
  un episodio entre compañeros (con o sin descriptores) la geometría decide primero, sólo con posiciones registradas:
  intercambia las etiquetas desde el punto de cambio cuya continuidad de posición y velocidad (estado ajustado a cada
  lado, ventana en segundos) mejora en al menos `swap_geo_margin`, y sólo si los dos estaban separados al principio y
  al final de la ventana (cota inferior a `swap_geo_sep_sigma`·σ). Si no distingue, se abstiene. Después la apariencia
  decide igual que antes sobre su evidencia reetiquetada. Sin descriptores, el camino es `_update_geo_episodes` y no
  llama a ningún método de apariencia. Un intercambio geométrico restaura los prototipos como T-249. Sus límites
  conocidos (semillas peor fuera de F3b) están fijados como techos por celda en un test. — `tracking/players.py`,
  T-253, ADR-025. — Violación: cambiar la salida con la configuración por defecto, encenderla por defecto sin B-02,
  subir un techo de la batería «límites conocidos» sin decisión del PO, intercambiar con los dos juntos en un extremo
  de la ventana (paradas, «coinciden»), ventanas o mínimos en fotogramas fijos, saltarse la decisión de apariencia
  tras una corrección geométrica, o usar posiciones interpoladas o predichas como medidas.
- **Cobertura de pareja** — la cobertura de una pareja es el área (m²) del casco convexo literal de las posiciones
  suavizadas (punto de apoyo) de los dos compañeros en el periodo; la separación sólo se mide en fotogramas con
  posición de los dos. Con ruido de detección el casco se sobrestima (toma el punto más exterior en cada dirección):
  la salida lo declara (`area_bias`) y se presenta como cobertura aproximada. Cambiar la definición (casco de
  posiciones filtradas, cuantiles) o corregir el sesgo exige decisión del PO y medida. — `src/padel/analytics/pairs.py`;
  T-013. — Violación: presentar el área como medida exacta, un casco calculado en silencio sobre posiciones filtradas
  o recortadas, o una separación con un compañero ausente.
- **Posicionamiento de pareja** — el estado de una pareja en un fotograma sale de `zone_of` de los dos (vía
  `zone_labels`): `attack` (los dos en `net`), `defense` (los dos en `defense`), `mixed` en otro caso, y sin dato si a
  alguno le falta posición. Una transición exige que el estado nuevo dure ≥ `min_dwell_s` (segundos con `t` real,
  declarado en la salida) y su instante es el primer fotograma de ese estado; lo más corto suma al estado vigente,
  así que el tiempo por estado casa con la lista de transiciones. Los fotogramas sin dato se cuentan aparte, no suman
  a ningún estado ni a la permanencia y son transparentes: un hueco no crea ni borra una transición. Cambiar la regla
  (banda espacial en los límites, filtro de mayoría) es decisión del PO. — `src/padel/analytics/positioning.py`;
  T-014. — Violación: una permanencia en fotogramas fijos, fronteras de zona copiadas, un hueco que parte un estado en
  dos transiciones, fotogramas sin dato sumados a un estado o a la permanencia, o un tiempo por estado contado con el
  estado crudo mientras las transiciones usan el confirmado.
- **Métricas tácticas de pareja** — la región de un jugador sale de su distancia a la red `d = |y − NET_Y|` con
  umbrales `near_m`/`far_m` (no de `zone_of`: son otra partición y se nombran distinto, `too_close`/`ideal`/`back`); la
  cuerda es `|xₐ − x_b|` sólo en fotogramas con posición de los dos; un desplazamiento conjunto exige que los dos
  tengan velocidad lateral `≥ joint_speed` en el mismo sentido, con la velocidad de T-011 (recta en ventana en
  segundos sobre `t` real, por tramo, sin cruzar cortes; un tramo de un fotograma no tiene velocidad y se cuenta
  aparte). Los fotogramas sin posición (o sin velocidad) no suman a ninguna región, estado de cuerda ni conjunto y se
  cuentan; un porcentaje sin denominador es `None`. Todos los umbrales salen en la salida. El modo de pareja se copia
  de `pair_positioning` sin recalcular. Con máscara de juego (T-321) sólo suman sus fotogramas, con el peso del vídeo
  entero, y cada racha es un tramo aparte para la velocidad: nada de la pausa cambia una cifra de juego. —
  `src/padel/analytics/tactics.py`; T-025, T-321. — Violación: regiones con
  `zone_of` o umbrales a fuego, una separación o un conjunto con un compañero ausente, una velocidad por diferencia
  entre tramos o que cruza el hueco entre dos puntos, ventana en fotogramas fijos, un 0 % donde no hay dato o un modo
  recalculado.

## Pelota y rallies

- **Segmentación de rallies** — un rally lo abre un golpe válido (pelota vista en la fracción configurada de la
  ventana posterior) y lo cierran sólo las reglas de tiempo configurables («`no_hit_s` sin golpe y `no_ball_s` sin
  pelota» o «`max_no_hit_s` sin golpe»), en segundos sobre `t` real; el fin se fecha con el primer evento que cierra
  tras el último golpe o, sin él, con un desfase declarado en `RallyRules`, y se recorta a `[inicio, cierre]`. La
  salida declara la regla que cerró y la evidencia del fin (nunca una causa de punto ni un ganador, que son de T-022).
  Un golpe inferido (cambio de mitad) se cuenta aparte y nunca sale como golpe detectado; un evento de mitad
  desconocida no se reparte a una mitad. — `src/padel/analytics/rallies.py`; T-026. — Violación: fechar el fin con el
  instante de cierre o con la última pelota vista, umbrales en fotogramas, sumar golpes inferidos a `n_hits` o leer
  `sim_truth`.
- **Arrastre del aire en el modelo de arcos** — **apagado por defecto** (`EventParams().drag_k == 0`): con la
  configuración por defecto el ajuste de la cadena de arcos es el de sólo gravedad, por el núcleo de antes de T-027, y
  la salida de `track_ball` no cambia. Encendido, k es una constante conocida que vive en `padel.court`
  (`BALL_DRAG_K`), la rapidez por tramo y su c son hipótesis internas del ajuste (nunca se publican como velocidad 3D)
  y no se añaden incógnitas al BIC. Encenderlo por defecto exige medida con vídeo real y la robustez a k desconocido
  (decisión del PO). — `src/padel/tracking/ball_events.py`, `_chain_kernel.py`; T-027, ADR-028. — Violación: cambiar
  la salida con `EventParams()`, leer k de `padel.sim` o de `sim_truth`, publicar ŝ o c, encenderlo por defecto sin
  esa medida, o tocar `fit_chain_kernel` para el arrastre.
- **Detección de puntos** — por defecto un punto es un segmento de `segment_rallies` (mismo inicio, cierre y recuento; los
  puntos no cambian la segmentación; única excepción, la opción de «Puntos desde saques»); su fin, causa y
  mitad que pierde salen sólo de los eventos de `[start, closed_at]` con la regla de la lista cerrada que lo decide y su evidencia (`observed` / `extrapolated` / `inferred` / `none`). Pierde la
  mitad de los dos botes (doble bote), la mitad donde cae la pelota junto a la red (red), la contraria a la pared
  (pared directa) o la del último golpe (fuera); la pareja sale de la entrada «qué pareja ocupa cada mitad», nunca de
  `player`. Con una ambigüedad declarada (un solo bote del receptor, fin sin eventos ni pelota, `no_hit_long` sin
  candidato, eventos incoherentes) o mitad o pareja desconocida, el ganador es `unknown`, nunca se adivina. Los
  supuestos físicos (restitución, cota de altura del golpe, caída desde la red) sólo eligen entre hipótesis de fecha y
  nunca salen como medidas; la presencia de pelota sólo desempata «fuera» frente a «pérdida», nunca fecha un fin. El
  punto lleva su último golpe tal como lo reprodujo la detección (`last_hit_t` sólo si es un golpe detectado y válido,
  `None` si es inferido; `last_hit_half` su mitad), sin que eso cambie segmentos, fines, causas, ganadores ni reglas. —
  `src/padel/analytics/points.py`; T-022, T-267. — Violación: un ganador emitido en una ambigüedad declarada, una
  altura o velocidad 3D en la salida, un fin fechado con la última pelota vista, umbrales en fotogramas, cambiar los
  segmentos de T-026, un `last_hit_t` de un golpe inferido o leer `sim_truth`.
- **Winners y errores** — la atribución de un punto sale sólo de la causa, la pareja ganadora, la mitad que pierde y
  el último golpe de T-022 y del jugador que T-021 asigna a ese golpe, con la tabla cerrada `KIND_OF_CAUSE`
  (`double_bounce` → winner del último golpeador; `net`, `out`, `direct_wall` → error del último golpeador). Con
  punto `unknown`, último golpe inferido, mitad del golpe o pareja del jugador que no casan con la causa, golpes
  simultáneos de jugadores distintos o golpe sin jugador, el punto queda «sin atribuir» con un motivo de la lista
  cerrada `UNATTRIBUTED_REASONS`, nunca con un compañero elegido; `n_points = n_attributed + Σ unattributed`. Los no
  atribuidos no suman a nadie y el total de una pareja es la suma de sus dos jugadores. Entradas de eventos distintos
  (golpe de T-022 que no está en los golpes de T-021) fallan cerradas. Error forzado / no forzado no se distingue. —
  `src/padel/analytics/winners.py`; T-267. — Violación: adivinar el jugador de un golpe inferido, atribuir un punto
  `unknown`, corregir la pareja ante un `team_mismatch`, leer `BallEvent.player`, `padel.sim` o `sim_truth`, un no
  atribuido que suma, o un total de pareja distinto de la suma de sus jugadores.
- **Marcador propuesto y revisión humana** — el marcador es una propuesta (ADR-009): se recalcula entero desde el JSON
  de puntos de T-022 (`points_to_dict`), el formato declarado y las correcciones de una persona, sin RNG ni reloj
  (misma entrada, mismos bytes). Un punto con ganador `unknown` o con regla de `LOW_CONFIDENCE_RULES` queda «a revisar»
  con un motivo de la lista cerrada; un `unknown` sin corregir no suma a nadie. Sólo una corrección (pareja o anular,
  validada contra el índice y el inicio del punto; falla cerrada) cambia un ganador. Los cambios de lado del tracker
  sólo se comparan con los que pide el reglamento FIP y se señalan como incoherencias: nunca cambian un ganador, un
  juego ni el marcador. Ningún punto suma tras el final del partido; un set se cierra sólo 6-x (x ≤ 4), 7-5 o 7-6 (o
  super tie-break a ≥ 10 con diferencia 2). — `src/padel/analytics/score.py`; T-023, ADR-009. — Violación: un ganador
  adivinado o deducido del lado esperado, un `unknown` que suma, una corrección aplicada a un punto con otro inicio o
  a medias, un marcador que cambia al pasar `side_changes`, un punto que suma tras el final o leer `sim_truth`.
- **Juez de línea del saque** — el bote del saque es el primer contacto de la cadena balística (`track_ball` con los
  `params` recibidos, sin encender nada) en la ventana `[t_golpe + delta_s, t_golpe + delta_s + window_s]` (segundos
  sobre `t` real), y sólo si ese primer contacto es un bote; si es pared, libre o no hay, «sin datos» (nunca se salta
  al bote siguiente ni se juzga el bote previo). La posición sale del píxel del bote con la homografía. El cuadro es el
  diagonal al sacador; líneas con llamada, la de saque y la central (ancho 0, la línea es dentro); un bote en la mitad
  del sacador es «red», sin banda; la pared lateral no tiene llamada. «Dudoso» ⇔ el rectángulo de bandas alrededor del
  bote corta el borde del cuadro. Las bandas (mitad del receptor × línea) son el p99 del error medido en simulación en
  semillas distintas de las de evaluación, van declaradas en la salida y un test las recalcula; nunca se eligen para
  pasar un criterio. Sin calibración, sin golpe o sin bote: «sin datos» con motivo de la lista cerrada, nunca una
  excepción. No importa `padel.sim` ni lee `sim_truth`. Las semillas 2000–2999 son de reserva: sólo las lee
  `scripts/experiments/serve_judge_eval.py reserve` (criterio (b′)), ningún test, banda, umbral ni parámetro se fija
  con ellas y su resultado no se repite tras cambiar lo medido. — `src/padel/analytics/serve_judge.py`, `ServiceBox` en
  `src/padel/court.py`; T-263. — Violación: juzgar con el fotograma más cercano, saltar un primer contacto que no es
  bote, una ventana en fotogramas, una banda a mano o medida en las semillas de evaluación, una excepción por falta de
  calibración, encender el arrastre del modelo desde el juez, o leer o ajustar algo con las semillas de reserva fuera
  de `reserve`.
- **Detector de saques** — un saque sale de la colocación y el movimiento de los jugadores, leídos como un conjunto de
  pies en metros por fotograma, sin identidad (`ground_position`, nunca P1–P4 ni `sim_truth`): formación, calma
  previa, quietud y ruptura (≥ 2 jugadores, o el sacador que sale y vuelve). Las filas que unen pies entre fotogramas
  sólo sirven para promediar: no son P1–P4 ni se publican. Los cuatro están quietos bajo un mismo umbral; dos reglas
  apagadas por defecto (escalas a 1,0) dan más margen al sacador o a los restadores, nunca a los dos en un mismo
  fotograma ni al compañero, y sólo donde no hay ningún armado normal al alcance de una ruptura: no alargan ni
  sustituyen a un armado normal. Con los saques no pasa lo mismo: un candidato relajado puede dejar en refractario a un
  saque estricto posterior, así que encenderlas no sólo añade saques. Apagadas la salida es la de siempre (T-303). Un
  perfil real sólo las enciende si una medida ciega en otro partido cumple la regla fijada antes de medir. La pelota sólo fecha y confirma: un golpe vale junto al
  sacador en formación, y un golpe lejano suelto no veta un saque visto en los jugadores (quietud y ruptura), con o
  sin golpe propio; sí descarta al que sólo tiene golpe y formación, que además exige
  pelota vista después. Sola emite (evidencia `ball`) únicamente si
  faltan jugadores en la ventana. Primero y segundo se emparejan desde el último saque de la tanda: una emisión falsa
  delante no parte el punto; de tres enlazados entre sí sobra el de evidencia más débil, y si es el de en medio se
  descarta. Umbrales y
  ventanas en segundos sobre `t`; salida determinista (instante, fotograma, mitad, lado, `first`/`first_fault`/
  `second`, punto, evidencia, confianza) e independiente del orden de los pies; sin jugadores ni eventos, o sin
  duración, `no_data` con motivo de `NO_DATA_REASONS`, nunca «0 saques». No cambia T-022 ni T-026, y en
  `padel analyze` sólo entra con `--points-from serves` (T-301), apagada por defecto. Valores por
  defecto ajustados sólo con los partidos 10–19 de la fase previa al saque (`build_match(preserve=True)`, apagada por defecto y sin cambiar nada con `preserve=False`); el perfil real
  sólo con marcas de antes del corte, versionado antes de medir, y la medida real se escribe una vez. —
  `src/padel/analytics/serves.py`, `src/padel/sim_serve_phase.py`, `src/padel/bench/serves_real.py`,
  `serve_marks.py`; T-300. — Violación: leer `player` de un evento o una identidad de jugador, un umbral en
  fotogramas, emitir sólo con pelota con jugadores presentes, `ok` con 0 saques sin datos, un parámetro elegido con
  los partidos 0–9 o con el tramo de medir, `build_match` distinto con `preserve=False`, o un tiempo de marca de PT100
  en la salida.
- **Puntos desde saques** — opción apagada por defecto (`padel analyze --points-from serves`); sin ella los tres ficheros
  son idénticos byte a byte. Un punto por `Serve.point`: empieza en su primer saque y su fin y su ganador se buscan entre
  el último y el primer saque del punto siguiente. Los fragmentos de `segment_rallies` de esa ventana se unen mientras no
  haya entre ellos una parada de los jugadores; un hueco sin jugadores conocidos no es una parada ni permite unir, y se
  declara. Causa y mitad que pierde salen sólo de `detect_points`; la parada fecha un fin sin evidencia de pelota
  (`end_source = "players_stop"`), nunca da un ganador. Sin datos de saques, «sin datos» con motivo: nunca se cae a los
  puntos de T-026. Valores por defecto ajustados con los partidos 10–19 entre las combinaciones que no reparten ningún punto
  con primer saque fallado entre dos emitidos en 10–19 y 30–149; el perfil real, sólo con marcas de antes del corte, versionado antes de medir, y la medida real se escribe una vez. Hacerla la de por defecto exige la regla (c) de
  T-301. — `src/padel/analytics/serve_points.py`, `src/padel/bench/serve_points_real.py`; T-301. — Violación: la rapidez 0
  de un hueco leída como parada, un ganador deducido de la parada, puntos de T-026 rellenando un tramo sin saques, una
  salida por defecto distinta, o un valor elegido con los partidos 0–9 o con el tramo de medir.
- **Golpes por fusión de audio y trayectoria** — `fuse_hits` toma los eventos de `track_ball` y un `OnsetTrack` que
  sólo lleva números: instantes en tiempo de vídeo y una puntuación. Quien lo monta resta el preámbulo o aplica el
  `start_time`. `tracking` no importa `padel.audio` ni `padel.sim*`. Con `onsets=None` devuelve `list(events)` con los
  mismos objetos; si no hay ningún onset útil, la salida es idéntica. El audio nunca decide solo: todo golpe que la
  fusión crea o mueve pasa, en su instante, las puertas visuales con detecciones reales (nunca interpoladas): al menos
  `min_side` a cada lado en `side_s`, un cambio de velocidad con el máximo a ≤ `kink_tol_s` del onset alineado, y el
  rayo de la pelota a ≤ `max_ray_m` de la columna vertical de un jugador de la misma mitad que la pelota
  (`side_ok`: el corte del rayo a `hit_height_m` queda en la mitad del jugador elegido). Además, ningún golpe, bote o pared de entrada
  puede quedar a menos de `contact_guard_s`, y la secuencia de parejas tiene que alternar. Esa secuencia se elige por
  programación dinámica: un golpe sin pareja o un hueco mayor que `turn_reset_s` la reinicia.
  `2·side_s` < 1 s, así que una ventana de 1 s sin pelota nunca recibe un golpe nuevo. La fusión nunca borra un evento
  de entrada ni toca botes, paredes u `other`, y un movimiento no cruza otro evento. Con audio, todo evento de entrada
  que no mueve sale como el mismo objeto: la identidad separa lo que decide la fusión (creado o movido) de lo heredado,
  y es lo que cuenta el umbral cero de T-037 (d). No lee `BallEvent.player` de la
  entrada ni compara el nivel de un onset con el de otros golpes: el simulador no atenúa con la distancia. El micrófono
  se supone en el centro óptico y la propagación se calcula hasta el jugador a `hit_height_m`; son hipótesis internas
  y no se publica nada en 3D. Ventanas y tolerancias van en segundos sobre `t` real. Las semillas 20–39 del escenario
  de T-037 son la reserva de QA: sólo las lee `scripts/experiments/hit_fusion_eval.py reserve`, salvo las pruebas de
  alineación y huella del audio, que no miden la fusión. —
  `src/padel/tracking/hit_fusion.py`, `src/padel/sim_audio.py` (`neighbor`); T-037, ADR-038. — Violación: un golpe
  creado o movido sin detecciones reales a los dos lados; rescatar o afinar sin comprobar la mitad del jugador; que `onsets=None` cambie un evento; borrar un golpe de
  `track_ball`; copiar un evento de entrada que no se mueve (rompe la identidad); un umbral por nivel relativo; `import padel.audio` en `tracking`; parámetros ajustados con las
  semillas 20–39; o `side_s ≥ 0,5`.

## Datos y etapas

- **detect / analyze separados** — `detect` (GPU) produce `detections.jsonl`; `analyze` (CPU) sólo lo consume. El
  análisis se itera sin volver a pasar el vídeo. — `src/padel/detections_io.py`. — Violación: el análisis abre el
  vídeo o importa el detector.
- **Formato de `detections.jsonl` compatible** — campos nuevos opcionales; nunca se renombra ni se quita uno sin
  migración y test. — `detections_io.py`, `tests/test_detections_io.py`.
- **Contrato de detectores y paso detect** — jugadores y pelota se inyectan por separado (`PlayerDetector`,
  `BallDetector`) y declaran `pixel_format`; el paso decodifica una sola vez y entrega imágenes de sólo lectura. Un
  resultado por fotograma pedido, en orden, en píxeles del fotograma recibido y sin valores no finitos; no depende del
  tamaño del lote (salvo redondeo de la inferencia). K de keypoints y D de descriptor son constantes en la pasada y
  `track_id` cabe en int64: lo que se escribe lo lee `read_detection_columns`. Un detector con estado lo reinicia cuando
  el centro recibido no es el siguiente al último. La ventana de la pelota es impar y centrada, y en los bordes del
  vídeo repite el fotograma más cercano (el `index` repetido lo delata). El lector nunca va más de B + W fotogramas por delante. La salida es atómica:
  ante un fallo del detector, un vídeo cortado (`VideoReader.truncated`) o una interrupción no se escribe ni se toca la
  ruta de salida. Sólo se admiten vídeos cuyo final se puede comprobar (`VideoReader.end_checkable`: MP4/MOV, Matroska y
  AVI cerrado); el resto (MPEG-TS, FLV, RTSP) se rechaza antes de detectar. Límite: un corte exacto entre fragmentos
  deja un fichero bien formado y no se detecta. Tampoco se detecta un fichero de tamaño completo dañado por dentro
  (zonas a cero): pueden salir menos registros y, tras el hueco, `frame` y `t` quedan adelantados. —
  `src/padel/detection/detect.py`, `src/padel/video.py`; T-030,
  ADR-006. — Violación: un adaptador que abre el vídeo para detectar por su cuenta, un resultado atribuido a otro fotograma de la ventana, cargar el vídeo
  entero, un `detections.jsonl` corto de un vídeo cortado sin error, o filtrar detecciones en el paso.
- **Orden `padel analyze`** — la cadena es la declarada en `docs/designs/T-033.md` (lector columnar, `prepare` una
  vez, tracker, suavizado, `track_ball` sólo si hay alguna pelota, `sides` del tracker, `match_report`) con los
  defaults de cada módulo; todo parámetro de la cadena que el esquema del informe no admite está en
  `analyze_params.json` (por introspección), sin hora, host, rutas ni `header.meta`; misma entrada, mismos bytes en
  los tres ficheros; ante un error no queda ninguno. — `src/padel/analyze.py`, `cli.py`; T-033. — Violación: un
  parámetro de un módulo que no sale en `analyze_params.json`, leer `header.meta`, una ruta absoluta en la salida,
  quitar la distorsión dos veces, un `report.json` escrito con `analyze_params.json` ausente, o importar
  `padel.video`/`padel.detection`/`padel.sim` desde `analyze.py`.
- **Cortes de vídeo por rally** — los clips los hace una etapa de exportación (`padel.clips`) fuera de
  `analytics`/`tracking`, que lee rallies ya segmentados (JSON de `rallies_to_dict` o informe validado) y el vídeo;
  `analytics` nunca importa `padel.clips` ni `padel.video`. Fotograma de un instante = `floor(t·fps + ½)` con el fps
  exacto del vídeo (`Fraction`; sin ffprobe, el `--fps` del usuario), nunca uno a fuego ni el derivado de `t`; márgenes
  en segundos; rango inclusivo recortado a `[0, n − 1]` y declarado (`clipped_start`/`clipped_end`, `null` si no se
  conoce `n`). Se re-codifica con búsqueda de entrada a medio fotograma y `-frames:v` exacto, argv en lista sin shell;
  el recuento de cada clip se comprueba contra el índice y ante un fallo no queda ni índice ni clips de esa ejecución.
  Nombres `rally_NNN.mp4` por orden de inicio; `clips.json` sin hora, host ni ruta de salida (misma entrada, mismos
  bytes) y con la orden exacta de cada clip; sin ffmpeg se escribe el plan (`cut: false`) y el comando acaba en error.
  — `src/padel/clips.py`, `video.py` (`count_frames`), `docs/architecture/rally_clips.md`; T-264, ADR-030. —
  Violación: `-c copy`, un fps a fuego o tomado del informe, un clip cuyo número de fotogramas no casa con su índice,
  `cut: true` sin todos los clips, la ruta de salida o la hora en el índice, o `analytics` que abre vídeo.
- **Jugadas destacadas por gesto** — el gesto (brazos en V sostenidos) sale sólo de los keypoints de cada persona, con
  ventanas en segundos y en proporción a su torso y sus hombros; no depende del orden de la lista ni del tracker. Una
  muñeca sin confianza es «desconocido», nunca un brazo abajo ni arriba. Quien está fuera de la pista no marca. Se marca
  el último punto de T-022 con `end` anterior al inicio del gesto y dentro del plazo; con un rally en curso, sin punto
  anterior o fuera de plazo no se marca nada y sale el motivo. Varios gestos tras un punto son un destacado. El jugador
  es informativo y `null` sin mayoría clara. Sin keypoints, sin brazos medibles o sin puntos calculados, `no_data` con
  motivo, nunca «0 destacados». Los cortes se planifican con todos los puntos y se filtran después, así que conservan el
  número original. Umbrales ajustados sólo con los partidos 10–19; las cifras son de simulación hasta T-280. —
  `src/padel/analytics/gestures.py`, `src/padel/highlights.py`; T-279. — Violación: `analytics` que importa
  `padel.clips`, una lista vacía donde no hay datos, comparar el gesto con `closed_at`, un clip renumerado, elegir un
  jugador sin mayoría, o un umbral tocado tras ver los partidos 0–9.
- **Revisión humana de puntos en vídeo real** — detector, umbral, calibración, márgenes, tolerancias y reglas de la hoja
  se fijan y versionan antes de generar los puntos, y los parámetros del análisis son los de por defecto. La puntuación
  (`padel.bench.points_review`, CPU, sin vídeo) toma los datos del sistema de `points.json` y del CSV sólo el id y las
  columnas de la persona; una hoja no válida da error con la fila y ninguna cifra. En las dos variantes TP + FP = cortes
  y TP + FN = puntos reales, con los mismos totales, comprobado en el código. Toda cifra lleva la etiqueta del detector
  usado. Una hoja existente nunca se sobrescribe. Los cortes sólo salen de un informe cuyas detecciones, calibración y
  parámetros se han comprobado (SHA-256 y valores por defecto), con etiquetas alineadas con el vídeo y fps constante; la
  procedencia va en `points.json` y en la puntuación. Las clases por corte nunca van en el JSON agregado. Con datos `research_only`, vídeo, fotogramas, cortes, detecciones,
  informe y hoja viven en `runs/` y ningún agente los abre ni los vuelca en su salida. — `benchmarks/points/`,
  `src/padel/bench/points_review.py`, `points_real.py`; T-294. — Violación: cambiar una tolerancia o un parámetro tras
  ver los puntos, una cifra de una hoja con filas sin marcar, regenerar la hoja sobre la del usuario, cortar con un
  informe de otras detecciones u otra calibración, o un tiempo o una clase por punto de PT100 en el diario o en el repo.
- **Golpes por audio** — `padel.audio` es del lado detect aunque corra en CPU: decodifica con el binario `ffmpeg`
  (ADR-014, argv en lista) y `analytics`/`tracking` nunca lo importan. Tiempo del audio = tiempo del vídeo (0 = primer
  fotograma, con el `start_time` de los streams aplicado); STFT, refractarios y ventanas en segundos, convertidos con la
  frecuencia de muestreo. Un clip sin audio es un error con causa (sus golpes, FN contados), nunca un array vacío. La
  métrica de ventanas (`padel.bench.windows`) empareja uno a uno con cardinalidad máxima y por rally. Con datos
  externos, umbrales, refractarios y pesos sólo se eligen con los grupos de entrenamiento (en Decorte, el torneo); lo
  entrenado con Decorte es `research_only` y vive fuera del árbol versionado. `padel.audio` no importa `padel.sim` ni
  `padel.sim_audio`. — `src/padel/audio/`, `src/padel/bench/windows.py`; T-141, ADR-035. — Violación: `analytics` que
  importa `padel.audio`, un refractario en muestras o fotogramas fijos, un desfase de stream ignorado, un clip sin
  audio que se salta en silencio, un emparejamiento voraz o entre rallies, un umbral elegido con el torneo de test o
  un modelo o etiqueta de Decorte en el repo.
- **Verdad de simulación aparte** — la verdad terreno de un rally simulado viaja en `meta["sim_truth"]` de
  `detections.jsonl` (`Rally.to_meta()`) y sólo la leen tests y scripts de evaluación; el análisis nunca la lee ni
  se ramifica por su presencia. — `src/padel/sim.py`, T-020. — Violación: un módulo de `src/padel/` (fuera de
  `sim.py`) que consulta `sim_truth`, o una métrica que mejora porque el análisis vio la verdad.
- **NaN y huecos** — una detección perdida es un hueco explícito (None/NaN) que se interpola o se marca; nunca un
  cero ni un valor inventado. — Violación: `np.nan_to_num` silencioso, rellenar con (0, 0).
- **Benchmarks con manifiesto congelado** — un resultado `valid` exige un manifiesto `benchmarks/manifests/<set>@<version>.json` que `verify` acepta (SHA-256 de vídeo y etiquetas, clips y rangos),
  con control pHash hecho (`phash` no nulo), sin la misma unidad (partido/sesión) ni el mismo vídeo en dos splits,
  y con el GT puntuado entre sus etiquetas. Un manifiesto congelado nunca se sobrescribe: un cambio es versión
  nueva. Un clip sin vídeo (`video: null`, conjunto sólo de etiquetas) sólo se congela con `--no-phash`, así que
  ningún resultado sobre él es `valid` (ADR-021). — `src/padel/bench/manifest.py`, `phash.py`, `cli.py`; ADR-008. —
  Violación: `valid` sin `--manifest`, con `phash: null`, un clip sin vídeo congelado con pHash o un `video` que
  apunta a un fichero de etiquetas, o reescribir un manifiesto existente con otro contenido.
- **Estados de `bench run` y `bench score`** — los dos comandos comparten estados, prioridad y textos de motivo
  (ADR-019: mismo hecho, mismo estado; `bench score` sin `--manifest` es `incomplete`, con un manifiesto que no
  verifica o un GT ajeno al split es `invalid_manifest`, con árbol sucio es `invalid_environment`). Prioridad `invalid_leak` > `invalid_manifest` > `invalid_environment` (árbol con
  cambios sin commit) > `incomplete` (falta un campo obligatorio de entorno o el pHash) > `valid`; todos los
  motivos van a `notes` y el resultado de `bench run` guarda el `sha256` del manifiesto usado. Un resultado no `valid` se
  escribe igual y no se usa para decidir, salvo una comparación pareada de configuraciones con resultados `incomplete`
  sólo por falta de pHash, mismo commit, manifiesto y entradas por SHA-256, regla escrita antes de medir y nunca como
  línea base (ADR-027, T-259). Motivos (ADR-018): `invalid_leak` también si `model.trained_on` nombra
  un clip, unidad, vídeo o el conjunto/split evaluado; `invalid_environment` también si el SHA-256 de los pesos no
  casa con el declarado o con su `model_card`; `incomplete` también con `--host pc3080|runpod` sin GPU detectada,
  `--host` fuera de `KNOWN_HOSTS`, `kind = model` con `trained_on` vacío (entradas en blanco incluidas),
  split distinto de `test` o pesos sin ficha válida. Un adaptador que emite coordenadas no finitas o no numéricas
  aborta (código 2, sin resultado), igual que un `trained_on` que no sea tupla/lista de `str`. `manifest.sha256` es el hash de los bytes leídos y evaluados (una sola lectura). Un adaptador
  `kind = "reference"` nunca es `checks.baseline_eligible`. — `src/padel/bench/result.py` (`decide_status`,
  `validate_result`, `git_checks`), `run.py`, `cli.py`; ADR-017, ADR-018, ADR-019. — Violación: estados
  distintos en `bench run` y `bench score` para el mismo motivo, `valid` con `git.dirty` verdadero, sin
  `manifest.sha256`, con un obligatorio ausente, con fuga por `trained_on`, sobre `train`/`val`, con pesos que no
  casan con su ficha o con una referencia elegible como baseline, o decidir con un resultado no `valid` fuera de las
  condiciones de ADR-027.
- **Selección sin test en benchmarks entrenados** — checkpoint, umbrales y parámetros de postproceso de un modelo
  entrenado para un benchmark se fijan sólo con la validación declarada, tomada del split `train` del manifiesto; el
  código de entrenamiento rechaza clips del split `test` antes de leer nada y el resultado guarda la huella (SHA-256)
  de los índices de entrenamiento y validación, que la puntuación vuelve a comprobar. Las constantes que no se
  aprenden (p. ej. las del tracker) se fijan antes de medir. — `padel.bench.b03`, `padel.detection.ball_train`;
  T-140, ADR-039. — Violación: elegir época, umbral o constante mirando el test, o un índice de test en
  entrenamiento o validación.
- **Tramo sin etiquetar de la GT de pelota** — en PT100, un extremo de clip con ≥ `LABEL_GAP` (900) fotogramas seguidos
  sin caja es «sin etiqueta» (regla `labeled-range/v1`): ni vacío ni punto, fuera de entrenamiento, validación y nota
  principal, y contado. El rango lo calcula sólo `labeled_range`, de las etiquetas y la longitud del clip; un hueco
  interior así o un clip sin cajas es un error. La regla va en el manifiesto (`label_rule`, rango por clip), en los
  `gt_check` y en cada resultado; `score` rechaza sin escribir nada una mezcla de versiones, y con un manifiesto sin
  regla rotula la nota «clip entero, sin labeled-range/v1». `train` y `predict --split val` rechazan un clip cuyo
  rango no es el clip entero. — `src/padel/bench/pt100_ball.py`, `manifest.py`, `b03_range.py`, `b03_cli.py`; T-290,
  ADR-039. — Violación: un rango escrito a mano o que depende de las predicciones, contar esos fotogramas como vacíos
  en la nota principal, una tabla con filas de dos reglas sin decirlo o reescribir un fichero v1.
- **Entorno nunca inventado** — lo que no se puede medir del entorno (GPU, driver, CUDA, cuDNN, TensorRT, deps,
  pesos) se guarda como `null` explícito; sin GPU detectada no se consulta nada más; CUDA no se deduce de la
  cabecera de `nvidia-smi`. Torch sólo se importa (perezoso) en `src/padel/detection/runtime.py`. —
  `src/padel/bench/env.py`; ADR-017. — Violación: un valor por defecto, una cadena vacía o una versión
  supuesta en lugar de `null`.
- **Visor de benchmark de detección** — la clase de cada fotograma («no vista», «falso positivo», «error grande»,
  acierto, sin pelota, no evaluado) la decide sólo `padel.bench.viewer`, con `ball.ball_distances` y `d ≤ τ`, sobre
  los fotogramas de la GT alineados como `bench score`; a cada τ, «no vista» + «error grande» = Σ FN y «falso
  positivo» + «error grande» = Σ FP de `ball_counts`, exactos. Las τ se fijan al generar; la página
  (`web/bench_viewer/`) sólo presenta el JSON: no clasifica ni calcula distancias (JS sólo calcula posiciones de
  dibujo y el fotograma visible, con `t = fotograma/fps` de la cabecera y el centro de píxel en `(u, v) = (j, i)`), se
  abre desde `file://` sin red (sin `http(s)://`, `fetch`, XHR, WebSocket, `sendBeacon`, módulos ES) y no tiene
  `<img>`, `<canvas>` ni `data:` de imagen. El JSON sólo lleva coordenadas, clases y recuentos (esquema cerrado
  `padel-bench-viewer/v1`), nunca píxeles, rutas absolutas, hora ni host, y se escribe fuera del árbol versionado o
  en una ruta que git ignora (sin git, o con un fichero seguido, se rechaza: falla cerrado). Python no abre el vídeo ni
  lee `sim_truth`. Un solo lector de `*_ball.json` de PT100 en `src/`: hasta mergear T-140, el privado
  `viewer._read_pt100_ball`; desde ese merge, sólo `padel.bench.pt100_ball.load_ball` (el PR que lo mergea quita la
  copia del visor y `tests/test_bench_viewer_pt100.py` pasa sin tocarlo). — `src/padel/bench/viewer.py`,
  `web/bench_viewer/`; T-273, ADR-037. — Violación: una clase calculada en JS, una regla distinta de `d ≤ τ` o sin
  normalizar a 1080p, un recuento que no casa con `ball_counts`, una miniatura o un `data:image` en la salida o en la
  página, una salida escrita en una ruta seguida o no ignorada del repo, una ruta absoluta en el JSON, o dos lectores
  de `*_ball.json` en `main` tras mergear T-140.
- **Colapso de validación en entrenamientos de benchmark** — una época cuya validación da `val_f1_8px` 0 o nulo después
  de alguna con `val_f1_8px` > 0 es un colapso: se guarda en el estado y en `train_status.json` (`val_collapse`: época,
  última buena, tipo), se etiqueta en MLflow (`val_collapse_epoch`) y se escribe en el registro; el entrenamiento para
  con ese motivo (`stop_reason` «colapso de validación…», nunca sólo «parada temprana»), no suma a la paciencia, sale
  con código 3 y la tanda no predice ni puntúa ese modelo. Si ningún umbral da predicciones, el umbral elegido es
  `null` (con su motivo), nunca el más alto de la rejilla. Un marcador de tanda con `saltado` nunca cuenta como hecho
  y sólo `b03 reset-job` lo borra (también en el PC: nada se borra a mano). — `padel.detection.ball_loop`
  (`close_epoch`), `ball_train`, `padel.bench.b03` (`choose_thresholds`), `b03_batch`; T-286. — Violación: una época
  vacía sumada a `bad`, un umbral 0,95 sin ninguna predicción, un `stop_reason` de parada temprana con un colapso en las
  curvas, un paso `saltado` presentado como `already_done` o una nota de test de un entrenamiento colapsado.
- **Reanudar se prueba con el estado final** — una prueba de que un proceso cortado y reanudado equivale a uno seguido
  compara lo que queda **después** de reanudar (en un entrenamiento: modelo con BatchNorm, optimizador, escalador, época
  y paso del `ckpt` final, además de los pesos exportados, que pueden ser de una época anterior al corte), exige valores
  finitos y las mismas claves, y tiene un test en el CI que estropea cada componente y exige que falle. El avance de
  `predict` (`.part`) lleva en su cabecera pesos, código, caché, dispositivo y versiones de torch y CUDA; con cualquiera
  distinto avisa y empieza de cero. — `padel.detection.ball_selftest` (`compare_checkpoints`), `ball_predict`
  (`predict_test`, `load_part`); T-292, ADR-039. — Violación: comparar sólo los pesos de la mejor época, un NaN o un
  fotograma repetido que pasa la comparación, aflojar 1e-6 o mezclar en un `.part` dos entornos.

## Dependencias y GPU

- **Núcleo ligero** — `numpy`/`scipy` en el núcleo; OpenCV y torch sólo en `src/padel/detection/`, importados de
  forma perezosa; sus tests llevan `@pytest.mark.gpu`. — Violación: `import torch` en la cabecera de un módulo.
- **Licencias** — nada AGPL, NC, PML o sin licencia en el camino de producción sin decisión del usuario
  (`docs/research/LICENSE_AUDIT.md`, ADR-006). Pesos y datasets con procedencia y SHA-256. — Comprobación:
  `scripts/harness/license_gate.py` (cierre transitivo de `[project.dependencies]`; extras sólo avisan), que el
  CI corre en cada push/PR sin argumentos y sin tragar su código de salida (`tests/test_ci_workflow.py`, T-208);
  excepciones sólo en `research/inventory/license_exceptions.json`, con motivo y decididas por una persona. —
  Violación: una excepción añadida por un agente o un modo «sólo avisar» para producción.
- **Oráculo TrackEval sólo en tests** — TrackEval (oficial, MIT) vive sólo en el extra opcional `[bench]`, por URL
  git fijada a un SHA de 40 hex; nunca en `[project.dependencies]`, nunca el fork de PyPI, nunca importado desde
  `src/` (`tests/test_trackeval_crosscheck.py`, SC7). Las métricas de `padel.bench.tracking` coinciden con él a 1e-6
  (tolerancia fija, no se sube): el gate rápido las compara con la referencia congelada
  `tests/data/trackeval_t136.json` y el CI, con `.[bench]` instalado y `PADEL_REQUIRE_TRACKEVAL=1`
  (`tests/test_ci_workflow.py`, T1–T2), recalcula con TrackEval y no salta los tests vivos. Los alias de numpy que
  TrackEval necesita (`np.float`, `np.int`) sólo se ponen en `tests/trackeval_oracle.py`, si faltan, y se quitan al
  terminar. — T-136, ADR-010. — Violación: `trackeval` en `[project.dependencies]`, el fork de PyPI, `import trackeval`
  en `src/`, un pin que no sea un SHA de 40, subir la tolerancia o saltar el test vivo en el CI.
- **Un trabajo de GPU a la vez** — todo trabajo de GPU del host (pod de RunPod, ADR-015) pasa por `padel.gpuq`;
  sólo el worker con `flock` sobre `gpu.lock` mueve trabajos a o desde `running/`, y cada trabajo corre en su
  propio grupo de procesos para poder pararlo entero. Su comando no empieza hasta que `proc.json` está escrito con
  la identidad del proceso (hora de arranque y, en Linux, `boot_id`), y la recuperación de huérfanos sólo señala
  un pgid/pid cuya identidad coincide con la grabada. En el PC `pc3080` no hay `gpuq` (ADR-032): un trabajo a la
  vez lo garantiza el cerrojo del agente (`agent.lock`, ver «Runner de `pc3080`»). — `src/padel/gpuq/`, ADR-016,
  `scripts/pipeline/pc3080_agent.py`. — Violación: lanzar un
  entrenamiento a mano junto a la cola, cambiar el estado de un trabajo en ejecución sin el lock, un `Popen` sin
  `start_new_session` o enviar una señal a un pid/pgid leído de disco sin verificar su identidad.
- **Runner de `pc3080`** — el bucle sólo llega al PC por `scripts/pipeline/pc3080.py` o, para medidas de CPU, por
  `pc3080_cpu.py` (ver «Medidas de CPU en el Linux de `pc3080`»), nunca por `ssh` directo. En `pc3080.py`: `ssh`/`scp` con argv en lista y `shell=False`, una llamada por orden y sin reintentos; PC inaccesible, conexión
  cortada o cerrojo tomado ⇒ código 75 con `blocked:` y el motivo. La orden remota sólo lleva fichas seguras
  (`[A-Za-z0-9_.:\\/=+@-]`, sin comillas: igual en `cmd` y PowerShell); argv de la orden y rutas de datos viajan en
  `job.json` y el agente los ejecuta en lista. El usuario va sólo en `-o User="…"`. Sólo se ejecuta `padel bench|detect`
  (lista cerrada, comprobada en el Mac y en el PC). El código viaja como `git bundle` de `HEAD` y la orden sólo corre
  con el repo del PC en ese SHA y `status --porcelain` vacío; nunca se instala nada sin `--install`. Ningún valor de
  la configuración (host, usuario, rutas, clave) sale por la salida ni a un fichero del repo: se redacta. Un trabajo a
  la vez por el cerrojo del agente. `send-data` (T-289) sube un solo fichero a una ruta relativa de `PC3080_DATA`,
  comprobada en el Mac antes de conectar y otra vez en el PC; el agente verifica el SHA-256 antes de darle su nombre
  final y nunca sobrescribe un fichero distinto. `get-data` (T-294) trae un solo fichero de una ruta relativa de
  `PC3080_DATA` a `runs/` del Mac: sólo lee del PC, exige el SHA-256 esperado antes de darle su nombre final y tampoco
  sobrescribe. — `scripts/pipeline/pc3080.py`, `pc3080_agent.py`; T-272, ADR-032. — Violación:
  citar la orden remota con `shlex.quote`, un reintento, ejecutar una orden fuera de la lista, `user@host` con el
  usuario, una ruta del PC o el usuario en la salida, o ejecutar con el árbol del PC sucio o en otro SHA.
- **Medidas de CPU en el Linux de `pc3080`** — `scripts/pipeline/pc3080_cpu.py` sólo lanza lo que está en su lista cerrada
  (hoy, `sides_eval.py dev` con semillas 0–19; nunca una reserva ni un ensayo), comprobada en el Mac y en el PC, con el
  `HEAD` exacto, el árbol limpio y las mismas versiones que el Mac. Sin horario, por decisión del usuario
  (2026-12-31) que vale sólo para estas medidas de CPU, no para la GPU ni para otros trabajos. La duración máxima se declara
  siempre. Un supervisor en el PC conserva `agent.lock` hasta escribir el resultado y corta la medida entera al cumplirse la
  duración, aunque el Mac esté apagado. Sin resultado íntegro, nunca sale 0. Mismas reglas de fichas seguras, un solo
  intento y redacción que el runner. — `pc3080_cpu_agent.py`; T-319, ADR-050. — Violación: lanzar sin duración o con una por
  defecto, cortar desde el Mac, invocar esta falta de horario para un trabajo de GPU, un proceso desacoplado sin el cerrojo,
  relanzar tras un corte, usar GPU o `sudo`, o instalar algo en el PC.
- **El presupuesto de GPU falla cerrado** — `gpuq` sólo ejecuta un trabajo si hay tarifa (€/h), presupuesto
  diario (€) y tope total (€, `GPUQ_TOTAL_BUDGET_EUR`, T-285) configurados y válidos y si su coste máximo
  (`max_gpu_minutes` más un sondeo y la gracia de parada) cabe en lo que queda del total, del día y, si lo hay, de la
  semana. El total suma el `eur` de **todas** las filas de `ledger.csv` (histórico incluido) y nunca se reinicia; se
  comprueba antes que el diario. Todo trabajo ejecutado, también el interrumpido, deja su fila en `ledger.csv`. Un
  registro perdido no pone el gasto a cero: con `ledger.csv` ausente, vacío o sólo con la cabecera y algún trabajo en
  `done/`, `failed/` o `cancelled/` con `gpu_minutes` > 0, no numérico o sin `result.json` legible, el worker no
  reclama nada (`budget_not_configured`, motivo `ledger`); los que no gastaron (`gpu_minutes` = 0: cancelado en
  pendiente, `invalid_spec`, `spawn_error`) no cuentan. El ledger sólo mide minutos de trabajo (no el pod ocioso, el
  arranque ni la preparación): los topes se configuran por debajo del máximo aprobado. — `src/padel/gpuq/`
  (`config.py`, `ledger.py` `fits`/`summarize`, `queue.py` `Queue.spent`), ADR-015, ADR-016. — Violación: un valor por
  defecto de tarifa, presupuesto o total en el código (también un `Spent.total` con valor por defecto), ejecutar sin
  configuración «para probar», un total que sólo suma una ventana o se reinicia, leer el gasto sin pasar por
  `Queue.spent` (y saltarse la comprobación del ledger perdido), un cierre que no anota el gasto o una excepción al
  parar el grupo (`EPERM` de `killpg`) que deja el trabajo en `running/` (T-239).
- **Transporte remoto sin shell local** — `gpuq remote` (y `padel bench b03 pod-send-labels`, que usa su `Remote`) llama a `ssh`/`rsync` con argv en lista y `shell=False`; la
  orden remota se construye con `shlex.join`/`shlex.quote`, una llamada por orden y sin reintentos; ni la API key de
  RunPod ni `TS_AUTHKEY` aparecen en logs, URL, `repr` ni en el entorno de un trabajo o de un proceso que arranque
  `docker/runpod_start.sh` (a `autostop` le llega por stdin). El cliente de la API no sigue redirecciones y `fetch`
  usa `--safe-links` (T-218). — `src/padel/gpuq/remote.py`,
  `runpod.py`, `worker.py` (`SECRET_ENV`); ADR-020. — Violación: una f-string con una ruta en la orden remota,
  `shell=True`, un bucle de reintentos o la clave en un mensaje de error.
- **Claves de host SSH del pod** — la imagen (`docker/Dockerfile.gpu`) sale sin claves de host: se borran en el mismo
  `RUN` que instala `openssh-server` y nada las regenera en el build. `runpod_start.sh` reutiliza las guardadas en
  `$REMOTE_DIR/ssh_host_keys/` (instaladas en `/etc/ssh` con modo 600, todo o nada) o, si no hay, genera unas nuevas,
  las guarda y las instala; nunca guarda las del contenedor ni imprime una privada. Un fallo avisa sin impedir
  arrancar: sin claves, `sshd` arranca con unas temporales y su fallo no aborta el script (sin `autostop` el pod
  cobraría). — `docker/Dockerfile.gpu`, `docker/runpod_start.sh` (`setup_host_keys`, `ensure_host_keys`); T-226,
  T-256. — Violación: `ssh-keygen` o claves en una capa de la imagen, un `rm` en un `RUN` posterior al que instala (la
  privada sigue en la capa anterior), copiar al volumen las claves del contenedor, un `cat` de una clave o un fallo de
  claves o de `sshd` que aborta el arranque bajo `set -e`.
- **Parada por inactividad** — `gpuq autostop` sólo para el pod con `gpu.lock` tomado y tras comprobar de nuevo que
  no hay trabajo en `running/`, pendientes reclamables ni marcador de actividad vigente; no mueve trabajos. Un
  marcador siempre caduca (plazo del pod, no del marcador) y el ilegible o futuro cuenta como ausente. Sólo se da por parado con un `GET` 2xx
  cuyo `status` está en la lista cerrada de estados de parado (`EXITED`); lo demás es en marcha y se reintenta sin
  abandonar con el lock suelto. Antes de cada `POST` queda `stop_requested_at` en `autostop.json` (si no se puede
  escribir, se para igual) y sólo otra solicitud lo sustituye (T-225). — `src/padel/gpuq/autostop.py`, `activity.py`, `runpod.py`; ADR-020. — Violación: llamar a la API de
  parada sin el lock o con un trabajo en curso, dar por parado un 2xx del `POST` o registrar el JSON del pod.
- **Retención de grabaciones propias** — las grabaciones propias (`LicenseRef-padel-own`) se borran del volumen del
  pod a los 7 días de subirlas, contados desde `upload.json` (hora del pod), nunca desde el `mtime`; el barrido sólo
  borra dentro de `own_dir`, no sigue enlaces y conserva los resultados derivados. El plazo es constante (ADR-015).
  — `src/padel/gpuq/retention.py`; ADR-015, ADR-020. — Violación: borrar por `mtime`, un `rmtree` que sigue un
  enlace o sale de `own_dir`, o un plazo configurable.
- **Código de terceros** — nunca se ejecuta código de clones de investigación ni se cargan sus pickles fuera de un
  sandbox aprobado. Lo aplica `guard_bash.py`, con la regla de investigación de T-152: considera clon cualquier ruta
  bajo `/tmp`, `/var/folders` o `$TMPDIR` que esté fuera del repo, y en ese clon deniega intérpretes,
  instalaciones o builds y la carga de pickles o pesos. Leer el clon (`cat`, `grep`, `git log`) sigue permitido. —
  ADR-007, `researcher.md`. — Violación: un hook que importa código editable por el agente, una excepción que deja
  pasar `torch.load` de un clon, o un script que aplica `scripts/harness/guard_drafts/` sin una persona.
- **Carga de pesos** — todo peso de modelo se carga con `padel.model_card.load_weights` y su ficha
  `<pesos>.card.json`; el modo producción es el de defecto y el de investigación se pide explícitamente. —
  `src/padel/model_card.py`, ADR-013. En producción sólo se aceptan los formatos de
  `padel.model_card.SAFE_WEIGHT_SUFFIXES` (`.onnx`, `.safetensors`; causa `unsafe_format`, antes de leer bytes;
  T-202, ADR-007) y el adaptador elige el cargador por esa extensión. — Violación: un adaptador que abre
  `.onnx`/`.safetensors`/`.pt` por su cuenta, que usa `torch.load`/`pickle` sobre los bytes de `load_weights`, o
  una variable de entorno que cambia el modo por defecto.

## Tests

- **TDD con ground truth** — cada cambio de comportamiento trae un test contra `padel.sim` que falla sin el
  cambio, con métrica y umbral; nada de tests que sólo comprueban que "no peta". — `tests/`, `src/padel/sim.py`.
- **El gate no se rodea** — ningún test se borra, se salta ni se marca `xfail` para pasar; una tolerancia sólo se
  amplía con justificación medida en el diseño.
- **Topes de reloj real con margen** — en un test con reloj real, el tope de tiempo de un trabajo o de una espera
  que no es lo que el test prueba es al menos 10× la duración medida de lo que acota (en `gpuq`, el tope de un
  trabajo cuenta desde antes del lanzamiento: lanzador, identidad del proceso e intérprete entran en lo que
  acota, medido con carga; T-232); un test que sí prueba el
  tope fuerza la condición (latencia o reloj inyectados) en vez de depender de la velocidad de la máquina. —
  `tests/test_gpuq_*.py`, `tests/gpuq_helpers.py` (`minute_s=0.1`). — Un gate que falla al azar enseña a
  reintentar (T-209). — Violación: `job("--sleep", "0.05", minutes=1)` con `minute_s=0.1` esperando `done/`, o
  `job("--sleep", "0.1", minutes=2)` (tope 0,2 s) en un test de presupuesto que espera `done/` (T-232).
  Excepción: el tope general por test (`timeout` de `pyproject.toml`, T-304) no llega a 10×, porque debe saltar antes
  que el del job para nombrar el test colgado; se mantiene ≥ 1,5× el test más lento medido en CI. Un test que lo
  supera falla: ni se salta ni se le sube el tope sin pasar por el TL.
- **Tests aislados entre procesos** — el gate corre en paralelo (`pytest-xdist`, ADR-024): un test escribe sólo en
  `tmp_path` o en nombres únicos, no abre puertos fijos, no depende del orden ni de que otro test haya corrido en el
  mismo proceso, y un pool propio se dimensiona con los núcleos que le tocan (`PYTEST_XDIST_WORKER_COUNT`). —
  `tests/`, `pyproject.toml` (`addopts`); T-257. — Violación: escribir en `ROOT` o en `/tmp/<nombre fijo>`, un
  `ProcessPoolExecutor(os.cpu_count())` en un test, o `-n 0`/`-p no:xdist` en una orden del gate para esquivar un
  fallo en paralelo.
- **Los trozos del CI suman la suite entera** — el CI reparte los tests con `PADEL_SHARD=k/n`: cada test cae en un
  trozo exacto, la matriz lleva los `n` trozos, un valor mal escrito es un error y sin la variable corre todo. Los
  checks requeridos `test (3.x)` sólo pasan si todos los trozos acaban en `success`, y hay un solo run por cabeza de
  PR (`push` sólo en `main`). La orden y el entorno de los trozos son exactos (nada de `-k`, `|| true` ni
  `PYTEST_ADDOPTS`), y `ship_pr.py` ignora un `PADEL_SHARD` heredado. — `.github/workflows/ci.yml`,
  `tests/conftest.py`, `tests/test_ci_workflow.py`, `scripts/harness/ship_pr.py`; T-304, ADR-041. — Violación: quitar un
  trozo de la matriz, `test` sin `if: always()` (un trozo rojo lo deja en `skipped`),
  o volver a lanzar `push` en las ramas (su verde taparía al `pull_request` en curso). Límite conocido: el contrato no
  ve un `GITHUB_ENV` con el nombre construido, `GITHUB_PATH`, un `pytest.ini` escrito por un paso ni un `--co` en
  `addopts`; eso lo tiene que ver quien revise el PR.
- **Fotos simuladas coherentes con los pasos recogidos** — en los tests del repartidor (`fake_snapshot.py`), mientras
  un carril sigue en curso la foto simulada refleja los pasos ya recogidos: con varios carriles en paralelo, la foto
  siguiente llega con el primer paso recogido (`after_steps` del primero), y un elemento cuyo paso ya se recogió sólo
  reaparece si el test prueba su relanzamiento. — `tests/test_harness_lanes.py`, `tests/fakes/fake_snapshot.py`. —
  Si no, el repartidor relanza con razón lo que la foto sigue ofreciendo y el test falla según la carga (T-242). —
  Violación: `[_snap([("21", ["T-1", "T-2"])]), {**IDLE, "after_steps": 2}]` con los dos pasos en paralelo.
- **Cifras reales** — las métricas del diario (`docs/progress/`), PR y ROADMAP salen de una orden ejecutada y reproducible; si no
  se ha medido, se dice "no medido".

## Proceso

- Commits `T-XXX: …` en la rama de la tarea; el diario de cada tarea va en `docs/progress/T-XXX.md` y sólo crece (el histórico `docs/PROGRESS.md` ya no se escribe); ROADMAP en su formato.
- Ningún secreto en el repo: el fichero de configuración remota y los `.env*` nunca se leen ni se versionan.
- Las guardas (`.claude/settings.json`, `scripts/harness/hooks/`) sólo las cambia una persona.
- **Veredicto de revisión ligado a cabeza y huella** — un `PR-REVIEW` vale para la cabeza que nombra y, si lleva
  la línea final `pr-meta-sha256:` (la escribe sólo `post_pr_comment.py`; `validate_comment` la rechaza en el
  cuerpo de cualquier rol), para ese título y cuerpo: si cambian con la misma cabeza, la foto vuelve a pedir la
  revisión (fila 14) y no sugiere merge; cada par `(cabeza, huella)` con CHANGES-REQUESTED cuenta como una ronda
  para `sprint.maxReviewRounds`. Un veredicto sin huella se trata como hoy. Título y cuerpo nunca salen en la
  foto, sólo su huella comparada. — `scripts/harness/harnesslib.py`, `post_pr_comment.py`, `pr_meta.py`; T-252. —
  Violación: relanzar por `updatedAt` u horas, contar rondas sólo por cabeza (bucle sin tope revisor ↔ autor),
  o aceptar la línea de huella escrita por el revisor o por texto del PR.
- **Bloqueo del sprint** — `.harness/sprint.lock` se lee para decidir y se escribe o borra sólo bajo `flock` de
  `.harness/sprint.lock.flock` (que nunca se borra), y sólo cambia por temporal + `os.replace`; quien simula otra
  ejecución en un test usa la misma exclusión. Única excepción: `clear_lane_lock` del repartidor borra el de los
  carriles sin mirar dueño. — `scripts/harness/sprint_lock.py`, T-231. — Violación: leer-comprobar-escribir sin la
  exclusión, `write_text` directo sobre el bloqueo o `fcntl.lockf` en lugar de `flock`.
- **Plazo de un paso del repartidor** — un paso se corta (INT y KILL tras `KILL_GRACE`) cuando lleva `ITER_TIMEOUT`
  s sin progreso (el log del paso crece o cambia el estado git del carril, leído con `--no-optional-locks`) y
  siempre al llegar a `STEP_MAX`; la decisión es `lanes_core.step_cut` (pura). Un corte con progreso comprometido
  (el SHA de la rama de la tarea cambió durante el paso) no cuenta para `MAX_FAILS`, sino para `MAX_CUTS`; uno sin él,
  como cualquier fallo. El repartidor nunca borra ni mueve `refs/heads/task/*` y no sube nada (sólo `ship_pr.py`). —
  `scripts/harness/lanes_run.py` (`reap`, `wait`, `finish`), `lanes_core.py`; T-246, ADR-023. — Violación: un plazo
  contado desde el arranque sin mirar el progreso, un paso sin tope absoluto, un `git status` del carril que toma
  `index.lock`, o apartar por «2 fallos con la misma huella» una tarea cuyos cortes comprometieron trabajo.

- **Decisión humana sólo de una persona** — un `HUMAN-DECISION <sha>` reinicia la cuenta de `QA-FAIL` y de rondas
  de revisión de la fila 4 (cuentan sólo los marcadores posteriores) únicamente si su autor está en
  `repo.humanAccounts` y su cuerpo no lleva la línea `harness-role:` que `post_pr_comment.py` añade a todo comentario
  de un rol; `validate_comment` rechaza `HUMAN-DECISION` en cualquier línea y para cualquier rol, y la línea
  `harness-role:` escrita a mano. Sin `repo.humanAccounts` no reinicia nada. La decisión no aprueba nada: los gates de
  `merge_pr.py` no la leen. Defensa en la guarda de Bash (T-261; borrador en `guard_drafts/`, activa sólo cuando una
  persona la aplica): `check_gh_write` deniega toda escritura REST con `gh api`, toda mutación GraphQL,
  `gh issue comment`, `gh alias set|import` y cualquier `gh api` con expansión de la shell o no analizable; las
  escrituras en GitHub van sólo por los scripts del harness. Límite conocido: no cierra los caminos por código (un
  script que llama a la API), que piden una credencial o firma que el agente no tenga. — `scripts/harness/harnesslib.py`,
  `post_pr_comment.py`, `guard_bash.py` (`check_gh_write`); T-260, T-261, ADR-026. — Violación:
  aceptar la decisión por la cuenta sola (equipo y dueño son la misma), dejar que un rol la publique, que reinicie
  `qaFailAtHead`/`verdictAtHead`, o que una orden Bash escriba en GitHub con `gh api` o `gh issue comment`.
- **El sprint no se para con trabajo en el backlog** — si todas las tareas abiertas del sprint esperan a una persona
  (PR `needs-human`, etiqueta bloqueante, apartadas por el repartidor o dependencias que nadie avanza) y hay elegibles
  sin `#human`/`#hold`, la foto sugiere la fila 22c (`po extend`) antes que la 22b o aparcar. — `harnesslib.decide`,
  `snapshot.py --parked`; T-260, ADR-026. — Violación: que el repartidor se aparque con candidatas elegibles, o que
  la 22c meta tareas `#human`/`#hold`.
- **Una tarea apartada vuelve sola cuando cambia su huella** — el repartidor compara en cada foto la huella de hoy de
  cada tarea apartada sin PR con la guardada, aunque la foto no la ofrezca (`--parked` la esconde); si es distinta, la
  suelta con sus contadores a cero y no toca las demás. Con PR, la compara cuando una fila la ofrece. Una huella
  desconocida, una foto fallida o un git que no puede leer las ramas no sueltan nada. Excepción: si falla el `git show`
  que lee el diseño dentro de la foto, el diseño desaparece de ella, la huella cambia y la apartada puede soltarse
  (`MAX_FAILS` sesiones como mucho si todas fallan igual). El `--parked` de un carril no incluye la tarea que lanza. — `scripts/harness/lanes_core.py` (`item_fingerprints`, `changed_parked`), `lanes_run.py` (`dispatch`,
  `launch`); T-322. — Violación: esconder una tarea en la foto sin comprobar aparte si ha cambiado, soltar todas a la
  vez, o lanzar una barrera 22b/22c con la foto que aún daba por apartada a la que vuelve.

## Colocación de golpes

- **Colocación de golpes** — la colocación de un golpe asignado por T-021 es el primer bote con posición tras él (en
  el orden de los eventos) si ocurre en la mitad contraria a la del golpeador y antes de cualquier golpe, pared u otro
  contacto; si no, «sin colocación» con un motivo de la lista cerrada `NO_PLACEMENT_REASONS`, nunca una posición
  inventada. Jugador y posición al golpear se copian del `ShotReport` de `shot_stats` para los mismos eventos (no se
  reasigna; `shots` de otros eventos falla cerrado); no lee `BallEvent.player`, `side` ni `wall`. Celda =
  `zone_of` × lateral (x < 5 / x ≥ 5, vista desde la cámara) del bote; cruzado/paralelo compara el lateral del bote
  con el del jugador al golpear. Por jugador, celdas + motivos = golpes asignados; los sin asignar se cuentan aparte.
  Sin alturas, velocidades ni recorte a la pista o por rallies. — `src/padel/analytics/placement.py`; T-277. —
  Violación: saltar una pared o un golpe para buscar un bote posterior, una colocación en la mitad del golpeador, una
  asignación recalculada o leída del evento, un golpe sin asignar repartido a un jugador, cambiar la definición sin
  decisión del PO, o importar `padel.sim` / leer `sim_truth`.

## Cambios radicales (los decide el usuario, nunca un agente)

- Una dependencia de ejecución nueva o un modelo/peso nuevo en producción.
- Cambiar el sistema de coordenadas, el formato de `detections.jsonl` sin compatibilidad o la separación
  detect/analyze.
- Un servicio externo, coste de GPU cloud o infraestructura de pago.
- Cualquier paso hacia multi-tenant/SaaS (Fase 6).

## Informe de partido

- **Informe de partido** — el informe llama a los módulos de estadística y copia su `to_dict()` (o `asdict`) tal cual
  en su sitio, sin recalcular ni redondear; los parámetros declarados son los que devuelve cada módulo, y la única
  cifra derivada es la declarada en el esquema (`zone_pct`). Lleva `schema_version` («MAYOR.MENOR»: añadir un campo o
  un motivo sube la menor; quitar, renombrar o cambiar significado o unidad, la mayor) y nada de hora de reloj, rutas
  ni host: misma entrada, mismos bytes. Se serializa con `allow_nan=False`; un NaN de un módulo es un error, nunca un
  `null`. Una sección sin datos (jugador ausente todo el partido, sin eventos de pelota) es `null`, nunca ceros, y todo
  `null` fuera de los registros de golpe (que siguen la regla de T-021) y de los registros de punto (`/points/points/`,
  que siguen la de T-022/T-267) tiene una entrada en `missing` con un motivo de la lista cerrada `REASONS`. El informe
  se escribe siempre en la última versión; `validate_report` acepta las de `SUPPORTED_SCHEMA_VERSIONS`, cada una
  contra su propio esquema (un informe ya escrito sigue siendo legible). El Markdown se genera sólo desde el JSON:
  un `null` es «—» en los detalles técnicos y «Sin dato» con su motivo en la parte principal, velocidades de jugador
  «en el suelo», de pelota «horizontal media estimada», cobertura «aproximada» con su nota de sobrestimación. La
  sección de winners y errores (T-276) copia `winners_errors` y los recuentos de `points` tal cual, sin ningún total
  ni resta calculados (tampoco en el reproductor); con `points` `null` o en un informe 1.0 dice «No disponibles: …» con
  el motivo de `missing` (o el del esquema) y no enseña tabla ni ceros; sin pelota la sección no sale y lo dice una
  sola frase. La tabla de tiempos por mitad y zona (T-284, en «Detalles técnicos») copia `occupancy.zones_s` tal cual («—» con
  `occupancy` `null`), sin sumar mitades ni zonas, rotulada como partido entero con pausas. El **mapa de juego** (T-305,
  esquema 1.2: `/play`, `/players/P/play`) va plegado en una mitad (20 × 20 celdas): el tiempo de la mitad lejana pasa
  a la cercana girado 180° por celda, `(ix, iy) → (19 − ix, 39 − iy)`, y sólo cuentan, con todo su peso y una sola
  vez, los fotogramas cuyo `t` está en `[start, end]` de algún punto. El informe declara la fuente (`rallies`,
  `serves` o `marks`), los puntos y los segundos dentro y fuera; con puntos automáticos, Markdown y página avisan. Sin
  puntos o sin posición dentro de ellos el mapa es `null` con motivo, nunca ceros ni el del partido entero. No
  sustituye a `occupancy` ni a `zone_pct`, que siguen siendo del partido entero, y las marcas del usuario no cambian
  `points` ni los winners ni dejan sus tiempos en la salida. **Cifras de sólo juego** (T-308, esquema 1.3:
  `/players/P/play/movement` y `zone_pct`, `/teams/T/play`): salen de los mismos módulos con la máscara de juego de T-305;
  la distancia de juego más la de fuera es la del partido entero, y los estados de pareja se confirman punto a punto, sin
  transición entre dos puntos. Las del partido entero no cambian. Con puntos, la vista principal enseña sólo las de juego;
  si son automáticos, con el aviso de que faltan puntos y se cuelan pausas. Sin puntos, las del partido entero con el
  aviso de que incluyen las pausas. Golpes, rallies y winners no cambian de ámbito: con puntos, página, Markdown y resumen
  dicen que golpes y rallies cuentan todo el vídeo y, con marcas, que los puntos detectados, los winners y los errores no
  salen de ellas. **Fiabilidad** (`/reliability`, `reliability.py`): tiempo sin posición por jugador y
  tiempo con las parejas mezcladas, en el partido y en el juego, con sus límites en `meta.params.reliability`; avisa el
  bloque del ámbito que se enseña. Quien pasa el límite sale marcado con su pareja; con las parejas mezcladas salen
  marcados los cuatro y toda cifra de pareja es «No fiable» en Markdown y página, mientras el JSON la conserva. Ámbito,
  avisos, marcas y etiquetas los decide sólo `report_view.py`. **Resumen de arriba** (T-310, `## Resumen`,
  `report_view.summary`): una o dos frases, tras los avisos, sobre quién recorrió más distancia y qué pareja atacó más, con
  las cifras y decimales de la tabla y su ámbito. A ≤ 5 % del máximo (distancia) o ≤ 5 puntos (ataque) salen como
  parecidos, sin ganador y en orden P1–P4. Si a un comparado le falta la cifra o está marcado, o el informe es anterior a
  1.3, la frase dice que no se puede saber y por qué, sin nombrar ganador. **Nombres** (`/names`): los cuatro o ninguno, con las
  reglas del perfil (una sola función); van en el informe y su Markdown, escapados, y nunca en `analyze_params.json`, en
  la salida de la orden ni en el repo. **Táctica** (T-321, esquema 1.4: `tactics` en `/players/P`, `/teams/T` y sus `play`,
  `/meta/params/tactics`): copia de `tactical_stats` del partido entero y de juego, sin `mode` (es `positioning`). Va en la
  sección propia `## Táctica`, con el ámbito, las marcas y el «No fiable» de las demás cifras. La pista tiene dos divisiones
  con nombres distintos: red / transición / fondo (4 y 7 m, T-012) y demasiado cerca / zona ideal / lejos de la red (2,25 y
  5,5 m); «fondo» es sólo la primera, y «a lo ancho» distingue la separación de la cuerda de la de T-013. Las notas dicen los
  límites leídos del informe y que son reglas orientativas. Un informe 1.3 conserva todo lo que enseñaba, sin la sección y
  con el aviso de lo que no trae. —
  `src/padel/analytics/report.py`, `report_md.py`, `report_view.py`, `reliability.py`,
  `play_map.py`, `docs/architecture/match_report.md`; T-015, T-276, T-284, T-305, T-308, T-310, T-321. — Violación: «fondo» con
  dos significados, un límite táctico escrito a mano en un texto en vez de leído del informe, un informe 1.3 sin sus nombres,
  su ámbito o su resumen, un ganador en el
  resumen con un comparado sin cifra, marcado o a menos del margen, una cifra de juego con tiempo de pausa o mezclada con otra del partido entero sin decirlo, una cifra marcada sin su aviso, una cifra de
  pareja con las parejas mezcladas, un límite que no está en `meta.params`, un espejo simple en vez
  del giro, tiempo de pausa en el mapa de juego, una fuente de puntos sin declarar o supuesta, una cifra recalculada o
  redondeada en el JSON, `NaN`/`Infinity` o un NaN convertido en `null`, un `null` sin motivo, un 0 donde no hay dato,
  la hora o una ruta en el informe, un campo quitado sin subir la versión mayor, un informe de una versión soportada
  que deja de validar, o un Markdown que lee los módulos en vez del JSON.
- **Perfil acumulado de jugador** — el perfil sólo lee informes de partido JSON que pasan `validate_report` (nunca
  los módulos de estadística) y una correspondencia completa P1–P4 → nombre por partido (falta, sobra o se repite
  un id o un nombre: error, nunca se adivina ni se normaliza un nombre). Copia cada valor del informe tal cual a la
  evolución; sólo deriva totales (métricas aditivas, `fsum` de los partidos con dato), medias por partido
  (`total / n_matches_with`) y recuentos. Un `null` del informe sigue siendo `null` con el `reason` del informe, no
  cuenta en totales ni medias y se declara `n_matches_with`; sin ningún dato, total y media son `null`, nunca 0.
  Sin rutas, hora ni host (procedencia por SHA-256 de los bytes del informe); misma entrada, mismos bytes;
  `allow_nan=False`. El Markdown sale sólo del JSON del perfil con las reglas de presentación del informe. —
  `src/padel/analytics/profile.py`, `profile_md.py`, `docs/architecture/player_profile.md`; T-265. — Violación:
  recalcular una cifra de partido, un `null` contado como 0 o fuera de `n_matches_with`, una media ponderada sin
  decirlo, un id sin correspondencia que se salta en silencio, el mismo informe sumado dos veces o una ruta del
  manifiesto en la salida.
- **Clasificación semanal** — sólo lee informes JSON validados y un manifiesto con el inicio de cada partido, con las
  comprobaciones del perfil (una sola función). El inicio lo da el usuario con desfase UTC; nunca sale de la fecha del
  fichero ni del reloj. La semana es la ISO del inicio en la zona IANA declarada en la salida, también si el partido
  acaba en la siguiente. Metros y winners, cada uno con total y ritmo; los metros son del partido entero y el Markdown lo
  dice. Un partido sin dato (`null`, sección que no existe en su versión o, en el ritmo, denominador 0) no suma ni al
  numerador ni al denominador, y cada fila lleva sus partidos con dato. Cada jugador de la semana sale una vez por tabla:
  con puesto, por debajo del mínimo (sin valor) o sin dato. Los puestos comparan el valor del JSON sin redondear (1, 1,
  3; en el empate, por nombre). El orden del manifiesto no cambia ningún byte. Sin rutas ni hora de ejecución. Ni
  velocidades ni «golpe más fuerte» sin decisión del PO y un error medido en vídeo real. Los datos con nombres reales no
  se versionan. — `src/padel/analytics/ranking.py`, `ranking_md.py`; T-281. — Violación: un inicio sin desfase aceptado,
  una semana calculada en UTC o con el año natural, un 0 donde no hay dato, un ritmo que cuenta los puntos de un partido
  sin winners, un empate decidido por la cifra redondeada, o un jugador que desaparece de una tabla sin decirlo.
- **Resumen en texto del partido** — el resumen sale sólo con plantillas (sin LLM ni red, ADR-004) del JSON del informe
  ya validado (`validate_report`, versiones de `SUPPORTED_SCHEMA_VERSIONS`), nunca de los módulos de estadística ni de
  `padel.sim`. Cada número del texto es una hoja numérica del informe con los decimales que declara su plantilla
  (`DECIMALS`, coma decimal, redondeo de `format` de Python) o un recuento de la lista cerrada `DERIVED` (puntos
  ganados por pareja y sin ganador según `points`, número de rallies); ninguna otra aritmética. Cada frase declara el
  origen de sus números (`Sentence.values`). Una sección ausente (`null` o, en 1.0, sin clave) quita su frase y una
  cifra `null` su cláusula: nunca «—», «None», «nan» ni una frase a medias. La única velocidad es la de la pelota, con
  «velocidad horizontal media estimada» en la misma frase; las de jugador no salen. Recorre `PLAYER_IDS`/`TEAMS` y
  las listas en su orden: el mismo informe (también releído con las claves ordenadas) da los mismos bytes. Distancia,
  estados y separación son las del ámbito de `report_view` (T-308), con el mismo aviso que la página: de juego si hay
  puntos, del partido entero si no los hay o el informe es anterior a 1.3. Toda frase con una cifra de un jugador o una
  pareja marcados lo dice; con las parejas mezcladas no sale ninguna cifra de pareja y una frase dice por qué. —
  `src/padel/analytics/match_summary.py`, `report_view.py`, `docs/architecture/match_report.md`; T-268, T-308. —
  Violación: una cifra marcada sin aviso, un aviso distinto del de la página, un porcentaje,
  una resta o una duración calculados en el texto, un número sin origen declarado, una frase de velocidad sin
  «horizontal media estimada», un hueco o «—» por un `null`, un texto que cambia con el orden de las claves o un
  import de un módulo de estadística.
- **Reproductor web del informe** — la página sólo lee el JSON del informe (nunca recalcula una cifra ni lee los
  módulos) y lo presenta como `report_markdown`: mismas cabeceras, rótulos y frases fijas, decimales de `DECIMALS`,
  coma decimal, «—» ⇔ `null` y el redondeo de `format` de Python (mitad al par en empates exactos, no el de
  `toFixed`). Se abre desde `file://` sin red: sus ficheros no contienen `http://` ni `https://`, ni `fetch`, XHR,
  WebSocket, `sendBeacon` o módulos ES; informe y vídeo entran por selector de fichero. Con un informe no válido
  (JSON roto, `schema_version` fuera de 1.x, sección obligatoria ausente) enseña un error y ninguna tabla, sin
  errores en la consola. Tiempo del informe = tiempo del vídeo. Los tests de navegador llevan `@pytest.mark.e2e` y
  nunca se saltan si falta Chromium. **Vista principal y detalles** (T-308): primero avisos, el resumen de `report_view.summary` (T-310; JS
  sólo compara para elegir la frase, no enseña el resultado), los cuatro jugadores, las parejas y la táctica (T-321, desde 1.4,
  con sus notas a la vista); después la pelota; lo técnico, plegado y cerrado en `#technical`. La paridad con el Markdown es de cifras,
  rótulos, avisos y marcas, no de forma: donde el Markdown pone una tabla, la página puede poner tarjetas. En la vista
  principal un `null` es «Sin dato» con su motivo, y «—» queda para lo técnico. Fuera de lo plegado, cada cifra lleva
  rótulo y unidad y no sale ninguna palabra de la lista técnica (un test la fija). Desde 360 px de ancho, en claro y en
  oscuro, la página no se desplaza a lo ancho ni corta texto: letra ≥ 14 px, contraste ≥ 4,5:1 y controles ≥ 44 px. Los
  nombres entran sólo como texto (`textContent`), nunca como HTML. Las notas del mapa y de las cifras de jugador pueden ir en
  un segundo plegable, `#map-help` (T-310), sin palabras técnicas; quedan a la vista la leyenda, que las dos mitades van
  juntas abajo y que distancia y velocidades son estimadas. Avisos, marcas y «Sin dato de…» nunca se pliegan. Con un
  informe cargado los selectores de fichero se recogen tras un botón; sin informe o con un error están a la vista. **Excepción declarada: vistas gráficas** (T-284, T-305, ADR-036; hoy sólo el mapa
  de calor de `players.P.play.map.grid_s`), que no están en el Markdown y siguen estas reglas: sólo leen el JSON; cada
  valor dibujado se expone en el DOM tal cual (`data-s = String(v)`, sin redondear); todo texto con una cifra es una
  hoja del JSON con `formatNumber` y los decimales declarados en un bloque de constantes de la página
  (`<map-constants>`); un extremo de escala se **elige** entre los valores (comparando), nunca se calcula (suma,
  media, percentil); JS sólo calcula posiciones de dibujo y colores, que no se enseñan como cifras, con una rampa en
  la que a más valor el color nunca es más claro; la escala del mapa es común a los cuatro y logarítmica entre el menor
  valor > 0 y el mayor (T-310), y por no ser proporcional la leyenda enseña también colores intermedios, cada uno el de
  una celda que existe y con sus segundos; una celda con 0 no se pinta y un `null` sale «No disponibles» con su
  motivo de `missing`, nunca como un dibujo vacío; el mapa de calor dibuja la pista entera (10 × 20 m, `x = 0` a la
  izquierda) con las 8 líneas de `COURT_LINES` (un test del gate compara las coordenadas), el calor ya plegado del
  informe en la mitad de abajo y ninguna celda en la de arriba. Las líneas van por encima, contrastan ≥ 3:1 con
  cualquier color de la escala en tema claro y oscuro y no tapan los segundos de una celda. Una nota, que puede ir en `#map-help`, dice que las dos
  mitades van juntas y giradas en la de abajo, que la de arriba vacía no es «0 s», que sólo cuenta el juego y de dónde
  salen los puntos. El giro y el filtro los hace Python, la página nunca pliega, gira ni refleja. Un informe anterior a
  1.4 enseña lo que trae y dice qué le falta (en 1.0 y 1.1, también el mapa). — `web/report_player/`,
  `tests/test_report_player_static.py`, `tests/test_report_player_e2e.py`; T-053, T-284, T-305, T-308, T-310, T-321, ADR-029, ADR-036. —
  Violación: una frase del resumen distinta de la del Markdown, un aviso o una marca plegados, una leyenda sin colores
  intermedios cuando hay valores para ellos, un nombre insertado como HTML, un aviso o una marca que no está en el Markdown, una palabra técnica fuera de
  lo plegado, una cifra calculada en JS, `toFixed` a secas, una URL http(s) o un CDN (también la URI del espacio de
  nombres SVG), una tabla a medias o de un informe anterior junto a un error, un `console.error` ante un informe malo,
  `playwright` en `dependencies`; en una vista gráfica: un `data-s` redondeado o recalculado, un extremo de leyenda
  que no es un valor del JSON, un color que aclara con más tiempo, una pista vacía para un jugador sin datos, una
  mitad plegada o girada en JS, celdas en la mitad de arriba, una línea que no está en `COURT_LINES` o que se pierde
  sobre el calor, o el mapa del partido entero (`occupancy.grid_s`) dibujado en lugar del de juego.
