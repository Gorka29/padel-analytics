# Sprint 14 — cierre

## 2026-12-07 — Cierre (PO)

- **Fechas:** 2026-12-07 → 2026-12-14. Se cierra el 2026-12-07, antes de tiempo, porque no le queda ninguna tarea
  abierta: la única, T-224, volvió a `[~]` tras la parada definitiva de su ronda 3.
- **Objetivo:** encontrar en la ronda 3 de T-224 una guarda HIGH-2 que permitiera entregar las semicajas de borde. Había
  como mucho 3 candidatas fijadas en el diseño antes de ver cifras, y la parada era definitiva si ninguna cumplía.
  **No cumplido:** se aplicó la regla de parada tal como estaba escrita. Todas las cifras son de `padel.sim`; ninguna
  sale de vídeo real.
- **Hecho:** nada entra en `src/`. Lo que se mergeó es la evidencia de la parada:
  - **T-224, ronda 3, paso 1** (PR #68, merge b4a7da7; QA-PASS y PR-REVIEW APPROVED sobre b5e928a). Incluye el diseño
    de la ronda 3 (d485dcb) y la precriba de las guardas G1/G2/G3 con un script versionado,
    `scripts/experiments/ball_events_edge_probe.py`, que carga `ball_events.py` de `cf3740b`. Tres ejecuciones dieron
    la misma salida byte a byte. Cifras de `docs/progress/T-224.md`:

    | Guarda | Rechaza (de 22 casos HIGH-2) | E1 / E2 | Semicajas de SC1 perdidas (de 43) | Umbral de la precriba |
    |---|---|---|---|---|
    | G1 (contraste, un pico libre) | 22 | pierde / pierde | 27 | ≥ 20/22, E1 y E2 intactos, ≤ 21/43 |
    | G2 (hasta dos picos libres) | 22 | pierde / pierde | 43 | ídem |
    | G3 (proximidad pura) | 22 | pierde / pierde | 43 | ídem |

    - Antes de cribar se reprodujo la referencia de la ronda 1: los 22 casos HIGH-2, E1 = `[(-1, 6)]`, E2 = `[(52, 59)]`
      y 43 semicajas en las 72 series de SC1. Cuadra exactamente.
    - Las tres guardas rechazan todo, también lo bueno. Ninguna discrimina. HIGH-1 (i=245/392/612) queda sin
      semicajas, pero sólo por eso.
    - Diagnóstico del diario, que no se usó para seleccionar: en E1 y E2 siempre hay picos GLR reales a 2–24 f del
      borde. El propio escalón de la semicaja, desplazado ±1 f, sigue entrando por `p − 1` (E1: D = 11,7 < 25). Corregirlo
      sería una cuarta candidata o un reajuste, y el diseño los prohíbe.
- **No hecho:**
  - **T-224:** `[~]` definitivo. Ya no hay más rondas autónomas y sólo se retoma con vídeo real (T-120). Los pasos 2–4
    del diseño (el «antes» completo y la medida de (a)–(f)) no se hicieron porque no había mecanismo que medir.
    `src/` y `tests/` quedan iguales que `main`. El código de la V1, que cumplía (a) con 136 → 58 y 125 → 82 eventos de
    más, sigue en `cf3740b`.
  - **T-216:** sigue `[~]`. Se cerraba cuando se resolvieran T-222, T-223 y T-224, y T-224 queda pendiente de datos
    reales.
- **Sin verificar:** la reserva 36–47 no se ha tocado. La precriba usa los 22 casos y las 43 semicajas ya vistos de
  0–23, y el diario declara ese sobreajuste.
- **CI:** `main` está en verde en b4a7da7 (`ci`, success).
- **Lecciones:**
  - La parada definitiva escrita de antemano cortó la tarea en un paso, sin gastar la medida completa. Es la segunda vez
    que funciona (la primera fue en la ronda 2).
  - Las tres guardas fallan por la misma razón: con contactos reales cerca del borde no hay señal local que separe una
    semicaja buena de una que anula datos reales. Es el aviso de que el límite está en el simulador, no en la guarda,
    y por eso T-224 espera a tener vídeo real.

## Siguiente sprint: no se abre

No hay sprint 15. Ninguna tarea del ROADMAP es elegible sin intervención del usuario:

- `backlog.py next` sale con código 1.
- Todas las `[ ]` sin etiqueta dependen de tareas sin hacer que llevan `#human`, `#gpu`, `#data` o `#hold`:
  - T-009 depende de T-132 `#data`.
  - T-047 depende de T-100 `[~]` `#human`.
- El resto lleva etiquetas bloqueantes, y no se ha permitido ninguna con `--allow`.

Hay trabajo autónomo listo, con texto y criterio medible: son las tres altas de «Pendientes de alta» bajo T-219 en el
ROADMAP.

- **T-230**, control negativo del suelo `burst_cap_min_valid`. Depende de T-219 `[x]`.
- **T-228**, grado 3. Depende de T-219 `[x]`.
- **T-229**, cajas de 3 f entre outliers. Depende de T-228.

No pueden entrar en el ROADMAP mientras no tengan incidencia de Jira. Si se añaden sin ella,
`test_real_map_matches_roadmap` pone el gate en rojo.

Cuando entren, el próximo sprint sería T-230 → T-228 → T-229, en ese orden. T-230 es la más corta y protege lo que
ya está en `main` (T-219). T-228 y T-229 son el resto del diseño de T-219.

`docs/harness/sprint.json` se queda como está: sprint 14, cerrado. Abrir un sprint 15 vacío no cambiaría nada, y el
PO no puede borrar el fichero porque `git rm` pide aprobación en el bucle. La foto seguirá proponiendo la fila 22
(`po review`). Mientras no cambie nada de lo de abajo, ese paso termina como `blocked` sin abrir PR, porque este
cierre ya está hecho; así el repartidor se aparca y avisa.

## Para el usuario

- **Desbloquear el trabajo autónomo (Jira).** Hay que crear las incidencias de T-228, T-229 y T-230: por ejemplo, con
  `/sync-jira` en una rama que las dé de alta en el ROADMAP con el texto de «Pendientes de alta». También se puede
  decidir que `test_real_map_matches_roadmap` deje de exigir una incidencia por tarea. Sigue pendiente confirmar que
  SCRUM-123 corresponde a T-231.
- **Descongelar `#hold`** (decisión del usuario: `#hold` significa «congelada hasta la baseline técnica»). Con
  `--allow hold` o quitando la etiqueta, hay tareas sin GPU ni datos y con todas sus dependencias en `[x]`:
  - T-010: suavizado de trayectorias de jugadores.
  - T-020: simulador de rallies completos.
  - T-027: robustez de los eventos de pelota a arrastre, lente y cámara.
  - T-029: lectura columnar de `detections.jsonl`.
  - T-034: herramienta de calibración.
  - T-038: punto de apoyo con cuerpos y cámaras realistas.

  Si se descongelan, el PO propone el sprint T-020 → T-010 → T-029: rallies simulados, base de F1/F2 y lectura de
  partidos enteros.
- **Acciones del usuario que siguen abiertas:**
  - T-227: mover el pod al Network Volume. Así se verifican T-225 y T-226 en un pod real.
  - T-162: evidencias (1)–(4).
  - T-221: repetir la prueba pasadas 12 h.
  - T-204 y T-120: grabar partidos. T-120 es la que reabre T-224.
