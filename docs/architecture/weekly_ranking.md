# Clasificación semanal de jugadores

Implementación: `src/padel/analytics/ranking.py` (`RankedMatch`, `weekly_ranking`, `ranking_json`,
`load_ranking_manifest`) y `src/padel/analytics/ranking_md.py` (`ranking_markdown`, `DECIMALS`). Tarea T-281; diseño en
`docs/designs/T-281.md`; invariante «Clasificación semanal» en `docs/INVARIANTS.md`.

Sólo lee el JSON del informe de partido, con las comprobaciones del perfil (`profile.check_matches`,
`player_profile.md`): no llama a los módulos de estadística, no cambia el informe y no usa la red.

## Privacidad

El manifiesto, los informes y la salida llevan nombres de personas: guárdalos en `runs/`, que git ignora. No se suben
al repo. Los ejemplos de este documento y los tests usan nombres inventados.

## Entrada

Manifiesto propio (las rutas son relativas a su directorio, sólo para leer, y nunca pasan a la salida):

```json
{"matches": [{"label": "m0", "start": "2026-06-07T23:59+02:00", "report": "informes/m0.json",
              "players": {"P1": "Ana", "P2": "Bea", "P3": "Carla", "P4": "Dani"}}]}
```

- Claves exactas. `label` y `players` siguen las reglas del manifiesto del perfil.
- `start`: la hora en que empieza el partido, `AAAA-MM-DDTHH:MM[:SS]` seguido de `Z` o `±HH:MM`. Obligatoria y con
  desfase. Nunca se usa la fecha del fichero ni el reloj. El desfase puede ser distinto del de la zona: cuenta el
  instante.
- Errores (con la etiqueta del partido y sin escribir nada): falta la hora, sin desfase, ilegible o fuera de rango;
  informe repetido (mismo SHA-256), ilegible o que no pasa `validate_report`; jugador sin correspondencia; clave de
  más o de menos; lista vacía; zona desconocida; `min_matches` menor que 1.
- La zona es un nombre IANA exacto de `zoneinfo.available_timezones()` («Europe/madrid» se rechaza). Si la máquina no
  tiene base de zonas horarias, el error lo dice.

## Reglas

- **Semana**: la ISO (lunes a domingo) del inicio pasado a la zona, con el año ISO (`2027-01-03` es `2026-W53`). Un
  partido cuenta en la semana en que empieza. Sólo salen las semanas con algún partido.
- **Tablas** de cada semana, con los jugadores que juegan en ella:

| Tabla | Valor | Partido con dato | Mínimo |
|---|---|---|---|
| `distance_total` (m) | suma de `movement.distance_m` | con distancia | no |
| `distance_rate` (metros por hora con posición) | `3600 · Σ distance_m / Σ time_s` | ídem y `time_s > 0` | sí |
| `winners_total` | suma de `winners_errors.winners` | con winners | no |
| `winners_rate` (por cada 100 puntos detectados) | `100 · Σ winners / Σ points.n_points` | ídem y `n_points > 0` | sí |

- Un `null`, una sección que no existe en su versión (winners y puntos en 1.0) o, en un ritmo, un denominador 0 no
  suman ni al numerador ni al denominador. Un 0 medido es un dato.
- Cada jugador de la semana sale en exactamente una lista por tabla: `rows`, `below_min` (tiene dato pero en menos
  partidos que `min_matches`, sin valor) o `no_data`.
- **Puestos**: se compara el valor del JSON sin redondear; los empatados comparten puesto y el siguiente se salta
  (1, 1, 3); dentro del empate, por nombre.

## Salida

JSON `kind = "padel.weekly_ranking"`, `schema_version = "1.0"`: `params` (`timezone`, `min_matches`), `tables` (unidad,
descripción, `uses_min_matches`), `players` (nombre y `n_matches` totales) y `weeks[]` (`week`, `first_day`,
`last_day`, `matches[]` con `label`, `start` en la zona, `report_sha256`, `report_schema_version`, `players`; y
`tables`). Canónico (`sort_keys`, `allow_nan=False`, sangría 2, `\n` final), sin rutas, host ni hora de ejecución: el
orden del manifiesto no cambia ningún byte.

El Markdown sale sólo de ese dict: notas fijas, nombres con sus partidos y, por semana, sus partidos y las cuatro
tablas. Metros, metros por hora y winners por 100 puntos con 1 decimal y coma; enteros tal cual.

## CLI

```
padel ranking MANIFEST --json clasificacion.json --md clasificacion.md [--tz Europe/Madrid] [--min-matches 2]
```

Calcula todo en memoria y después escribe como `padel profile`. Código 0 bien; 2 ante un error de entrada o con
`--json` y `--md` iguales (no escribe nada). La salida normal son recuentos y las dos rutas, sin nombres.

## Límites

- Los metros son los del partido entero (T-011), con las pausas; la página del informe enseña los de sólo juego cuando
  hay puntos (T-308), así que las cifras pueden diferir.
- No usa los avisos de fiabilidad del informe. Un jugador fuera de cámara o con pérdidas tiene un total corto.
- Los winners sin atribuir no suman a nadie, pero sus puntos sí están en el denominador.
- Confía en el P-id del informe y en el nombre del manifiesto: un intercambio de identidades mezcla cifras, y dos
  grafías son dos personas.
- Dos informes distintos del mismo vídeo tienen SHA-256 distinto: no se detecta y el partido cuenta dos veces.
