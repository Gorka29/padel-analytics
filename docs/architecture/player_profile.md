# Perfil acumulado por jugador

Implementación: `src/padel/analytics/profile.py` (`METRICS`, `MatchInput`, `player_profiles`, `profile_json`,
`load_manifest`) y `src/padel/analytics/profile_md.py` (`profile_markdown`, `DECIMALS`). Tarea T-265; diseño en
`docs/designs/T-265.md`; invariante «Perfil acumulado de jugador» en `docs/INVARIANTS.md`.

El perfil **sólo lee el JSON del informe de partido** (T-015, `schema_version` «1.0», validado con
`validate_report`): no llama a los módulos de estadística ni recalcula una cifra de partido. Copia cada valor del
informe a la evolución y sólo deriva totales, medias por partido y recuentos. No hay hora, rutas ni host: misma
entrada, mismos bytes (`sort_keys`, `allow_nan=False`, `ensure_ascii=False`, sangría 2, `\n` final).

## Entrada

Manifiesto JSON (las rutas son relativas al directorio del manifiesto y nunca pasan a la salida):

```json
{"matches": [{"label": "m0", "report": "informes/m0.json", "players": {"P1": "Ana", "P2": "Bea", "P3": "Carla", "P4": "Dani"}}]}
```

- `label`: etiqueta única del partido; el orden de la lista es el orden de la evolución (el informe no lleva fecha).
- `players`: correspondencia **completa** P1–P4 → nombre en cada partido (también del jugador ausente todo el partido).
  Falta o sobra un id, o un nombre vacío, con espacios en los extremos, con `|` o caracteres de control (saltos de línea, tabuladores…) o repetido en el
  partido: `ValueError` con la etiqueta y el id o nombre. Las etiquetas también rechazan `|` y caracteres de control
  (romperían la tabla o crearían secciones falsas en el Markdown). Los nombres no se normalizan: «Ana» y «ana» son jugadores distintos.
- Se rechazan: lista vacía, etiqueta vacía o repetida, el mismo informe dos veces (mismo SHA-256), JSON ilegible o con
  `NaN`/`Infinity`, informe que no pasa `validate_report` o con otra `schema_version`.

## Métricas (tabla cerrada `METRICS`)

| Clave | Origen en el informe | Agregado | Unidad |
|---|---|---|---|
| `distance_m` | `/players/{pid}/movement/distance_m` | total + media | m |
| `time_s` | `/players/{pid}/movement/time_s` | total + media | s |
| `mean_speed`, `max_speed` | `/players/{pid}/movement/…` | media | m/s (en el suelo) |
| `zone_pct_net`, `zone_pct_transition`, `zone_pct_defense` | `/players/{pid}/zone_pct/…` | media | % |
| `n_shots` | `/players/{pid}/shots/n_shots` | total + media | golpes |
| `points_played` | `len(/ball/rallies/rallies)` | total + media | puntos |

`points_played` es el número de rallies segmentados (un punto es un segmento de `segment_rallies`); es la misma cifra
para los cuatro jugadores del partido. El informe 1.0 no lleva marcador: no hay «puntos ganados».

## Salida JSON (`kind = "padel.player_profile"`, `schema_version = "1.0"`)

`matches` (etiqueta, `report_sha256` de los bytes del informe, versión del informe, correspondencia), `metrics`
(origen, agregado, unidad, descripción) y `players.<nombre>`: `n_matches`, `matches` (partido, `pid`, `team`,
`partner`) y `metrics.<clave>` con `by_match` (`{match, value, reason}`), `n_matches_with`, `mean_per_match` y,
sólo en las métricas aditivas, `total`.

Reglas de `null`:

- El valor de cada partido se copia tal cual. Un `null` del informe sigue siendo `null` y lleva su `reason` (el de la
  entrada de `missing` cuyo `path` es el prefijo más largo del origen: `player_absent`, `no_ball_events`,
  `no_ball_presence`, `no_time`…); `reason` es `null` si y sólo si `value` no es `null`.
- Un `null` no cuenta en totales ni medias y no suma a `n_matches_with`.
- `total` = `math.fsum` de los partidos con dato (suma entera en las enteras); `mean_per_match` = `total /
  n_matches_with`. Sin ningún dato, ambos son `null`, nunca 0.
- La media por partido es aritmética de los valores por partido, también para velocidades y porcentajes de zona; no
  está ponderada por tiempo. Un jugador visto sólo parte del partido aporta la cifra del informe sin corregir.
- Límites: el perfil confía en el P-id del informe (un intercambio de identidades del tracker mezcla las cifras de
  los compañeros) y no detecta una correspondencia equivocada entre partidos; la tabla de evolución enseña P-id,
  pareja y compañero por partido para revisarla. Informes con parámetros distintos (`meta.params`) se agregan igual.

## Markdown

`profile_markdown(profile, player=None)` sólo lee el dict del perfil. Cabecera `# Perfil de jugadores`, nota sobre
las medias y una sección `## <nombre>` por jugador (orden de nombre) con «Partidos: n», la tabla resumen (`Métrica |
Total | Media por partido | Partidos con dato`, «k de n», «no aplica» en el total de las medias) y la evolución
(`Partido | Jugador | Pareja | Compañero | <métricas>`). Decimales en `profile_md.DECIMALS` (distancia y tiempo 1,
velocidades 2, zonas 1, medias de métricas enteras 1; enteros tal cual), coma decimal, «—» ⇔ `null`. Con
`player="Ana"` sólo la cabecera y la sección de Ana; un nombre desconocido es `ValueError`.

## CLI

```
padel profile MANIFEST --json perfil.json --md perfil.md
```

Calcula perfil y Markdown en memoria y sólo entonces escribe los dos ficheros (temporal + `os.replace`). Ante
`ValueError`/`OSError` imprime `error: <mensaje>` en stderr, sale con 2 y no deja ninguno (si el segundo `os.replace` falla, se borra el JSON recién creado; un JSON previo ya
sobrescrito no se restaura). `--json` y `--md` deben ser rutas distintas (si no, error y código 2 sin calcular). Los datos de personas
(manifiesto, perfil) no se versionan.
