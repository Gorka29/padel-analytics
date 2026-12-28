# Informe de partido (esquema v1.3)

Implementación: `src/padel/analytics/report.py` (`match_report`, `validate_report`, `report_json`, `SCHEMA`,
`REASONS`) y `src/padel/analytics/report_md.py` (`report_markdown`). Tarea T-015; diseño en `docs/designs/T-015.md`.
La CLI que lo escribe a disco (`padel analyze`) es T-033.

El informe **agrega, no recalcula**: llama una vez a `player_movement` (T-011), `player_occupancy` (T-012),
`partner_stats` (T-013), `pair_positioning` (T-014) y, si se le pasan eventos de pelota, `shot_stats` (T-021) y
`segment_rallies` (T-026) y, con además `sides`, `detect_points` (T-022) y `attribute_points` (T-267), y copia su
salida tal cual (mismas claves, mismos floats, sin redondear). La única cifra derivada es el % por zona:
`players.P.zone_pct` y, sólo juego, `players.P.play.zone_pct`.
Sin hora de reloj, rutas, host ni commit: misma entrada, mismos bytes (`report_json`: `sort_keys`,
`allow_nan=False`, sangría de 2, `\n` final).

## Versión del esquema

`SCHEMA_VERSION = "1.3"` (`schema_version` en el informe, formato `MAYOR.MENOR`). Añadir un campo o un motivo nuevo
sube la menor; quitar o renombrar un campo, o cambiar su significado o su unidad, sube la mayor. La procedencia
(fichero de detecciones, calibración, suavizado, commit) la añadirá T-033 como bloque nuevo con versión menor.

**1.1 (T-267)** añade `points`, `players.P.winners_errors`, `teams.T.winners_errors`, `meta.params.points` y el motivo
`no_sides`. **1.2 (T-305)** añade `play`, `players.P.play`, `meta.params.play` y los motivos `no_points` y
`no_play_position`. **1.3 (T-308)** añade `names`, `players.P.play.{movement,zone_pct}`, `teams.T.play`, `reliability`,
`meta.params.reliability` y los motivos `no_names` y `no_four_players`.
`SUPPORTED_SCHEMA_VERSIONS = ("1.0", "1.1", "1.2", "1.3")`: `validate_report` valida cada informe contra el esquema de
**su** versión (cada anterior es el siguiente sin sus claves ni sus motivos), así que los informes 1.0, 1.1 y 1.2 ya
escritos siguen siendo válidos y entran en el perfil acumulado (T-265) y en el resumen en texto; `match_report` siempre
escribe 1.3. Un informe con las claves de otra versión es inválido; una versión no soportada (p. ej. «2.0») falla en
`/schema_version`.

## Estructura

| Ruta | Contenido | Origen |
|---|---|---|
| `schema_version`, `kind` | `"1.3"`, `"padel.match_report"` | constantes |
| `meta` | `n_frames`, `frame_first`, `frame_last`, `t_start_s`, `t_end_s`, `period_s` (mediana de `diff(t)`), `fps` (= 1/`period_s`, derivado de `t`), `duration_s` (= `t_end_s - t_start_s + period_s`) | `SmoothedTrack` |
| `meta.params` | parámetros usados, tal como los declara cada módulo: `movement`, `occupancy`, `partners`, `positioning`, `shots`, `rallies` y `points` (`{"rules": PointRules}`; `null` sin eventos, presencia o `sides`) | salida de cada módulo |
| `players.P1`…`P4` | `team`, `presence.n_frames`, `movement`, `occupancy`, `zone_pct`, `shots`, `winners_errors` (`{winners, errors}`) | T-011, T-012, T-021, T-267 |
| `teams.T1`, `T2` | `players`, `partners`, `positioning`, `winners_errors` (suma de sus dos jugadores) | T-013, T-014, T-267 |
| `ball.shots` | `n_hits`, `n_unassigned`, `shots` (registros de golpe) | T-021 |
| `ball.rallies` | `rallies` | T-026 |
| `points` | `points` (un registro por punto: `point` = `Point.to_dict()` con `last_hit_t`/`last_hit_half`, `player`, `kind` = `winner`\|`error`, `reason`), `n_points`, `n_attributed`, `unattributed` (motivo → n, todas las claves con ceros); `n_points = n_attributed + Σ unattributed` | T-022, T-267 |
| `play` | `source` (`rallies`, `serves` o `marks`), `n_points`, `inside_s`, `outside_s` (segundos de vídeo dentro y fuera de los puntos; los tres `null` si no hay puntos calculables) | T-305 |
| `players.P.play` | `inside_s`, `outside_s` (segundos con posición del jugador) y `map` (`grid_s` 20 × 20 y `zones_s` `{net, transition, defense}`) o `null` | T-305 |
| `meta.params.play` | `cell_m`, `nx`, `ny` (siempre) | T-305 |
| `names` | `{P1, P2, P3, P4}` (los cuatro) o `null` | `match_report(names=…)`, T-308 |
| `players.P.play.movement`, `zone_pct` | como `players.P.movement` y `zone_pct`, sólo tiempo de juego; `null` si `play.map` es `null` | T-011 con la máscara de juego; T-308 |
| `teams.T.play` | `{partners, positioning}` con la forma de las del partido, sólo tiempo de juego, o `null` | T-013, T-014 con la máscara de juego; T-308 |
| `reliability` | `match` y `play` (`null` sin puntos): `total_s`, `checked_s`, `mixed_s`, `mixed_pct`, `mixed` y por jugador `no_position_s`, `no_position_pct`, `low` | `reliability.py`, T-308 |
| `meta.params.reliability` | `mixed_run_s`, `mixed_pct`, `no_position_pct` (siempre) | T-308 |
| `missing` | lista `{path, reason}` ordenada por `path` | informe |

Unidades: metros, segundos, m/s (internos); km/h sólo los de golpes (T-021). Las velocidades de jugador son
horizontales en el suelo; la de la pelota es «velocidad horizontal media estimada» (no de salida, no 3D).
`occupied_s` (T-012), `time_s` (T-011) y `total_s` (T-014) son magnitudes distintas y no se mezclan.

`zone_pct[z] = 100 * (zones_s.near[z] + zones_s.far[z]) / occupied_s` para `z` en `net`, `transition`, `defense`;
suman 100.

El esquema completo (campo a campo, con su `description`) es `report.SCHEMA`, un subconjunto de JSON Schema:
`type` (`object`, `array`, `string`, `number`, `integer`, `boolean`, `null` o lista), `properties` (todas
obligatorias) con `additionalProperties: false`, `items`, `enum`, `const` y `description`; ninguna otra palabra
clave. `number` = `float` de Python finito (no `int`, no `bool`); `integer` = `int` que no es `bool`.
`validate_report` lo recorre y comprueba además las reglas de `missing`.

## Mapa de juego (T-305)

`padel.analytics.play_map` cuenta sólo el tiempo de los puntos: el fotograma `k` entra, con todo su peso (el de T-012)
y una sola vez, si `start <= t[k] <= end` en algún punto. La rejilla se pliega en una mitad: la celda `(ix, iy)` de la
mitad lejana (`iy >= 20`) pasa a `(19 - ix, 39 - iy)`, un giro de 180° (la derecha del jugador sigue siendo su
derecha), y queda en 20 × 20 celdas de 0,5 m con la fila 0 en el fondo y la 19 pegada a la red. `n_points` cuenta los
puntos con al menos un fotograma.

Fuentes (`play.source`): `rallies` (por defecto: los puntos de la sección `points`; si no se puede calcular, el mapa
tampoco, con su mismo motivo), `serves` (`padel analyze --points-from serves`) y `marks` (`--play-marks FICHERO`, el
formato de `padel.bench.serve_marks.read_marks`, con los tiempos sobre el `t` de las detecciones). Las marcas mandan sólo
en el tiempo de juego: no cambian `points` ni los winners, y ni sus tiempos ni su ruta salen en la salida
(`analyze_params.json` guarda la fuente y el SHA-256 del fichero). Con `serves` o `marks` hay mapa aunque falte la
pelota.

`occupancy` y `zone_pct` no cambian: siguen siendo del partido entero, pausas incluidas, y por mitad real.

**Lo que vale el mapa es lo que valgan los puntos.** Un punto perdido quita juego y uno falso mete pausa. Referencia
medida en vídeo real para `serves` (T-301, tramo de medir de `FinalM_1`, con los jugadores de las etiquetas y no del
detector, y un detector de pelota provisional): precisión 63,2 % y recall 75,4 %. No va en el informe de cada partido.

## Sólo juego y fiabilidad (T-308)

**Sólo juego.** Un fotograma es de juego si `play_map.play_frames` lo dice (la misma regla que el mapa). La distancia es
la suma por fotograma de la integral de T-011 (cada uno pesa la mitad de sus dos intervalos vecinos, sin salir del
tramo), con velocidad y puerta calculadas sobre la trayectoria completa: juego + fuera = partido entero. Máxima y p95,
sólo muestras de T-011 en fotogramas de juego. Separación y cobertura, los fotogramas de juego con los dos y el casco de
los puntos de juego. La histéresis de T-014 se aplica por separado en cada racha de juego: entre dos puntos no hay
transición. `play.zone_pct[z] = 100 * play.map.zones_s[z] / play.inside_s`. Las cifras del partido entero no cambian.

**Fiabilidad.** Cada bloque de `reliability` mide un ámbito con los pesos del vídeo. *Sin posición*: tiempo del ámbito
fuera de los tramos del jugador. *Parejas mezcladas*: fotogramas con los cuatro localizados en los que en cada mitad hay
uno de cada pareja, en rachas de al menos `mixed_run_s` (5 s) medidas sobre el vídeo entero saltando los fotogramas sin
los cuatro. `mixed` si `mixed_s` pasa del `mixed_pct` (5 %) de `checked_s`; `low` si el jugador está sin posición más
del `no_position_pct` (20 %) de `total_s`. Justo en el límite no avisa. No ve un reparto 3-1, dos compañeros cambiados
ni las dos parejas enteras, y los límites no salen de datos: son decisiones de presentación.

## Datos que faltan: `null` con motivo

Todo `null` del informe tiene una entrada en `missing` con `path` = JSON Pointer (RFC 6901) y un `reason` de la
lista cerrada siguiente. Excepción: los registros de golpe (`/ball/shots/shots/*`) conservan la semántica de T-021
(`player = null` = sin asignar, `speed_ms = null` con su `next_kind` y `dt_s`) y los registros de punto
(`/points/points/*`) la de T-022/T-267 (`reason` es `null` ⇔ `player` y `kind` no lo son; `loser_half`, `last_hit_t` y
`last_hit_half` `null` como en T-022; la lista cerrada de motivos de «sin atribuir» es `winners.UNATTRIBUTED_REASONS`).

| Código | Dónde | Cuándo |
|---|---|---|
| `player_absent` | `/players/P/{movement,occupancy,zone_pct,shots,winners_errors}`, `/teams/T/{partners,positioning,winners_errors}` | `P` (o un jugador de `T`) sin ningún fotograma con posición. Tiene prioridad sobre `no_ball_events` (un ausente no tiene golpes asignados: su 0 no sería dato). `/points` y `/meta/params/points` no dependen de ausencias |
| `no_ball_events` | `/ball/shots`, `/ball/rallies`, `/points`, `/meta/params/{shots,rallies,points}`, `/players/P/{shots,winners_errors}`, `/teams/T/winners_errors` | `events is None` |
| `no_ball_presence` | `/ball/rallies`, `/points`, `/meta/params/{rallies,points}`, `/players/P/winners_errors`, `/teams/T/winners_errors` | hay `events` pero no `ball_seen` |
| `no_sides` | `/points`, `/meta/params/points`, `/players/P/winners_errors`, `/teams/T/winners_errors` | hay `events` y `ball_seen` pero no `sides` (qué pareja ocupa la mitad cercana). Sólo en 1.1 |
| `no_names` | `/names` | `match_report` sin `names` |
| `no_four_players` | `/reliability/{match,play}/mixed_pct` | nunca están los cuatro localizados a la vez |
| `no_points` | `/players/P/play/{map,movement,zone_pct}`, `/teams/T/play`, `/reliability/play` | hay puntos calculables pero son 0 (`inside_s` 0,0 medido y `outside_s` con su valor) |
| `no_play_position` | `/players/P/play/{map,movement,zone_pct}`, `/teams/T/play` | el jugador no tiene ningún fotograma con posición dentro de los puntos |
| `no_time` | `/players/P/movement/mean_speed`, `/players/P/zone_pct/*` | tiempo igual a 0 |
| `no_moving_samples` | `/players/P/movement/{max_speed,p95_speed}` | `n_speed_samples == 0` |
| `no_common_frames` | `/teams/T/partners/separation/{mean_m,median_m,min_m,max_m}` | ningún fotograma con los dos |
| `no_pair_data` | `/teams/T/positioning/pct/*` | `data_s == 0` |
| `no_shot_speed` | `/players/P/shots/{mean,max}_speed_{ms,kmh}` | `n_with_speed == 0` |

En `/play/{n_points,inside_s,outside_s}` y `/players/P/play`, con fuente `rallies` y sin puntos calculables, el motivo
es el de `/points` (`no_ball_events`, `no_ball_presence` o `no_sides`); `player_absent` tiene prioridad en
`/players/P/play`. `/teams/T/play` toma, en este orden, `player_absent`, el motivo de los puntos, `no_points` o
`no_play_position` (uno de los dos no tiene posición de juego); `/reliability/play`, el de los puntos o `no_points`.

`events=[]` no es «sin eventos»: las secciones existen con 0 golpes y 0 rallies. Un jugador visto sólo una parte no es
ausente: sus cifras son las del módulo. Un NaN o infinito de un módulo hace fallar `match_report` con `ValueError`;
nunca se convierte en `null`.

## Markdown (`report_markdown`)

Sólo lee el dict del informe. Números con coma decimal, sin separador de miles; `null` -> «—». Decimales
(`report_md.DECIMALS`):

| Tabla | Columna | Valor del JSON | Decimales |
|---|---|---|---|
| Jugadores | Distancia (m) | `players.P.movement.distance_m` | 1 |
| Jugadores | Vel. media / máx. en el suelo (m/s) | `movement.mean_speed` / `max_speed` | 2 |
| Jugadores | Red / Transición / Fondo (%) | `players.P.zone_pct.*` | 1 |
| Jugadores | Tiempo por mitad y zona (s) | `players.P.occupancy.zones_s.{near,far}.{net,transition,defense}` (clave `zones_s`) | 1 |
| Parejas | Separación media (m) | `teams.T.partners.separation.mean_m` | 2 |
| Parejas | Cobertura aprox. (m²) | `teams.T.partners.area_m2` | 1 |
| Parejas | Ataque / Mixto / Defensa (%) | `teams.T.positioning.pct.*` | 1 |
| Parejas | Transiciones | `len(teams.T.positioning.transitions)` | entero |
| Golpes | Golpes / Con velocidad | `players.P.shots.n_shots` / `n_with_speed` | entero |
| Golpes | media / máx. (km/h) | `players.P.shots.mean_speed_kmh` / `max_speed_kmh` | 1 |
| Rallies | Rallies | `len(ball.rallies.rallies)` | entero |
| Winners y errores | Winners / Errores | `players.P.winners_errors.*`, `teams.T.winners_errors.*` | entero |

**Tiempo por mitad y zona (T-284) y tiempo de juego (T-305).** Dentro de `## Jugadores`, tras la tabla de jugadores y
su nota, se insertan, separados por una línea vacía:

1. `report_md.ZONES_CAPTION`: la tabla que sigue es del partido entero, pausas incluidas.
2. La tabla `report_md.ZONES_HEADER`, con una fila por jugador (orden del informe) y 6 columnas en el orden de
   `report_md.ZONES_KEYS` (cerca/lejos x red/transición/fondo): cada celda es `occupancy.zones_s[mitad][zona]` con 1
   decimal; con `occupancy` `null`, «—» x 6.
3. La nota de juego (`report_md.play_note`): `PLAY_CAPTION`, origen (`PLAY_SOURCE_LABELS`), número de puntos, segundos de
   vídeo dentro y fuera y, con `rallies` o `serves`, `PLAY_AUTO`.
4. La tabla `report_md.PLAY_HEADER`: juego en red, transición y fondo (`play.map.zones_s`) y segundos dentro y fuera de
   los puntos (`players.P.play.{inside_s,outside_s}`), con `DECIMALS["play_s"]` = 1.
5. Una línea `Pn: …` por jugador sin mapa, con la frase de `PLAY_UNAVAILABLE` de su motivo (sin frase, `ValueError`).

Sin puntos calculables (`play.n_points` `null`), los bloques 3 a 5 son un solo párrafo (motivo, origen y `PLAY_AUTO`),
sin tabla. En un informe 1.0 o 1.1, un solo párrafo: `PLAY_OLD_SCHEMA`. El Markdown no dibuja el mapa. Fuera de este
bloque es el de antes, byte a byte (`_t015_markdown`, que escribe la versión del informe, y `_we_section`).

La cabecera usa `meta` (`duration_s` y `fps` con 2 decimales). Notas: velocidades de jugador «horizontales en el
suelo» con la puerta de parada de `meta.params.movement.gate_speed`; cobertura «aproximada» que «se sobrestima»
(`area_bias == "overestimate"`); una transición exige `min_dwell_s`. Sin eventos: `## Golpes` con «Sin eventos de
pelota: golpes y rallies no disponibles.»; con golpes pero sin presencia: `## Rallies` con «No disponibles: falta la
presencia de pelota por fotograma.».

**Winners y errores (T-276).** Sección `## Winners y errores`, siempre la última (también sin eventos de pelota). Con
`points`: tabla `Jugador o pareja | Winners | Errores` con 6 filas (P1–P4, T1, T2; «—» en las dos celdas si
`winners_errors` es `null`) y una nota «Puntos detectados: N; atribuidos a un jugador: N; sin atribuir por motivo:
<motivo n, …>|ninguno.» con los motivos > 0 en el orden de `report_md.UNATTRIBUTED_LABELS`, más la definición de
winner y error y la advertencia de que no se distingue forzado de no forzado y de que los puntos sin atribuir no suman
a nadie. No hay ningún total de «sin atribuir» ni resta: cada cifra es una del JSON. Sin `points`, una sola línea y ni
tabla ni ceros: «No disponibles: sin eventos de pelota.», «No disponibles: falta la presencia de pelota por
fotograma.» o «No disponibles: no se indicó qué pareja ocupa cada mitad de la pista.» (motivo de `/points` en
`missing`; un motivo sin frase es `ValueError`), y «No disponibles: el informe es de esquema 1.0, anterior a winners y
errores.» para un informe 1.0. El resto del Markdown es el de antes, byte a byte (`_t015_markdown`).

## Resumen en texto (`match_summary`)

`padel.analytics.match_summary` (T-268) escribe el partido en español con plantillas fijas (sin LLM ni red). Sólo lee
el dict del informe validado (1.0, 1.1 o 1.2) y recorre jugadores en `PLAYER_IDS` y parejas en `TEAMS`, así que el texto de
`json.loads(report_json(r))` es idéntico al de `r`. API: `summary_sentences(r)` (`Sentence(key, text, values)`, con el
origen `Value(source, decimals)` de cada número en orden de aparición) y `summary_text(r)` (una frase por línea).

**Qué número sale.** (i) una hoja numérica del informe con los decimales de `DECIMALS` (`duration_s` 1,
`rally_start_s` 1, `distance_m` 1, `positioning_pct` 1, `separation_mean_m` 2, `speed_kmh` 1; coma decimal, sin
separador de miles; enteros tal cual) o (ii) uno de los recuentos de la lista cerrada `DERIVED`: `#points_won/T1`,
`#points_won/T2`, `#points_unknown` (registros de `points.points` por `point.winner`) y `#n_rallies`
(`len(ball.rallies.rallies)`). Ninguna otra aritmética.

| Key | Sale si | Contenido |
|---|---|---|
| `header` | siempre | duración analizada |
| `result` | `points` presente | puntos ganados por pareja, jugados, «(n sin ganador conocido)», quién ganó más o «empate»; sin puntos: «No se detectó ningún punto.» |
| `players_we` | `points` con `n_points > 0` y algún `winners_errors` | jugador(es) con más winners y con más errores (o «Ningún jugador tiene … atribuidos.») |
| `rallies` | `ball.rallies` presente | nº de rallies y el más largo (más `n_hits`; empate: el que empieza antes) o «No se detectó ningún rally.» |
| `distance` | algún `movement` presente | distancia por jugador con dato y el de mayor distancia |
| `team_T1`, `team_T2` | alguna cláusula | puntos ganados con winners propios y errores del rival («el resto, sin atribuir a un jugador»), posicionamiento y separación media |
| `speed` | algún `shots.max_speed_kmh` | golpe de mayor «velocidad horizontal media estimada» (no es velocidad de salida) |

**Omisión.** Sección `null` o ausente (informe 1.0 no tiene `points` ni `winners_errors`) -> no sale su frase; cifra
`null` -> no sale su cláusula; sin cláusulas -> no sale la frase. No se lee `missing`. Nunca «—», «None» ni frases a
medias. Las velocidades de jugador no salen (el informe las rotula «en el suelo»). Los máximos se eligen con el valor
sin redondear: dos cifras iguales a la vista pueden nombrar sólo al mayor. Un informe válido donde una pareja tiene
más winners propios + errores del rival que puntos ganados es incoherente: `ValueError`.

## Ver el informe en el navegador

`web/report_player/index.html` (T-053, ADR-029) es una página estática: se abre con doble clic (`file://`), sin
servidor ni red. Elige el informe JSON (`schema_version` 1.x) y, si quieres, el vídeo del partido. La página enseña
las tablas Jugadores, Parejas y Golpes con las mismas cabeceras, notas, decimales, coma decimal y «—» que
`report_markdown`, la sección «Winners y errores» (misma tabla y misma nota, o la frase «No disponibles: …»; una
clave desconocida en `/points/unattributed` es un error visible) y una lista de rallies: pulsar una fila lleva el vídeo al inicio del rally y la fila del rally en
curso queda marcada. En «Jugadores» enseña además la tabla de tiempos por mitad y zona (misma que el Markdown), la nota
y la tabla de tiempo de juego, y el **mapa de calor** de cada jugador (T-284 y T-305, ADR-036): `play.map.grid_s`, sólo
tiempo de juego y ya plegado en Python, dibujado como rejilla CSS de `<div>` (sin SVG ni canvas) sobre la **pista
entera** de 10 x 20 m, en la mitad de abajo (fila 0 en el fondo, fila 19 pegada a la red). La mitad de arriba no lleva
celdas, sólo líneas: que esté vacía no significa 0 s. Las 8 líneas son las de `padel.court.COURT_LINES` (la red es la
quinta), con núcleo blanco y borde negro para verse sobre toda la escala, y no tapan el puntero. Cada celda expone su
valor (`data-s`, el de `grid_s` tal cual, y su `title` con 2 decimales); una celda de 0 s no se pinta. La leyenda da el
menor valor > 0 y el mayor de los mapas de los cuatro jugadores (escala común, elegidos sin aritmética) y el color más
oscuro es más tiempo. Un jugador sin mapa sale con la frase de su motivo (sin pista). Un informe 1.0 o 1.1 no tiene mapa:
sale `PLAY_OLD_SCHEMA`, sin leyenda ni figuras. La página rechaza (error visible, sin tablas a medias) un 1.2 sin los
campos de juego, una rejilla que no mide `ny` x `nx` o con un valor no numérico o negativo, una fuente o un motivo que no
conoce, o una rejilla que no encaja con las medidas de la pista. El tiempo del informe es el del vídeo (sin desfase configurable). No recalcula nada: un informe
no válido (JSON roto, esquema distinto de 1.x o sección ausente) da un mensaje de error y ninguna tabla. Tests:
`tests/test_report_player_static.py` (gate) y `tests/test_report_player_e2e.py` (`.venv/bin/pytest -m e2e`, extra
`e2e`).
