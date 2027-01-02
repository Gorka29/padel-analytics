# Sprint 28 — cierre

## 2027-01-02 — Cierre (PO)

- **Fechas:** 2026-12-25 → 2027-01-01. Se cierra vencido, con `main` en verde (99c54e4) y sin PR abiertos.
- **Objetivo:** conseguir lo que faltaba del usuario para tener trabajo y arreglar los eventos de pelota con la cámara descentrada (T-047).
  **Cumplido:** el usuario dio claves y decisiones, y T-047 está en `main`. El sprint creció mucho: empezó con una tarea y acabó con 25.
- **Balance:** 20 de 25 tareas en `[x]` y 5 en `[ ]` (T-318, T-314, T-313, T-316 y T-134). T-317 entró y salió: está apartada con `#hold`.

Las cifras salen de `docs/progress/T-XXX.md`. «Simulación» es `padel.sim`: no dice cómo irá en un partido real.

### Hecho: saques y puntos

**En vídeo real, ni el detector de saques ni los puntos que salen de él son fiables todavía.** Las cifras reales son de dos partidos de televisión,
con los jugadores tomados de las etiquetas y no de un detector; T-294, T-301 y la fila con pelota de T-300 usan un detector de pelota provisional.

- **T-294** (PR #258): la cadena entera en un partido real (`FinalM_1`). Salen 107 puntos y 107 cortes. Cuántos son correctos lo dirá la revisión
  del usuario (T-295).
- **T-300** (PR #261): detector de saques. En simulación cumple. En `FinalM_1` es «no usable» (pedía 90 % y 90 %).
- **T-301** (PR #264): un punto entre dos saques. En simulación cumple. En real no (pedía 85 % y 85 %), y queda tras una opción apagada. Frente a
  T-294 sólo mejora con claridad el inicio a ±1 s: 22 de 57 frente a 0 de 57.
- **T-302** (PR #265): por qué falla. La primera causa de los saques perdidos es exigir que los jugadores estén quietos: 12 de 30.
- **T-303** (PR #268): dos reglas de quietud, medidas a ciegas en `FinalF_1`. No recuperan ningún saque y añaden falsos: quedan apagadas.

| Medida real | Encuentra (recall) | Acierta (precisión) |
|---|---|---|
| T-300, saques, `FinalM_1`, jugadores y pelota | 27/57 = 47,4 % | 27/67 = 40,3 % |
| T-300, saques, `FinalM_1`, sólo jugadores | 32/57 = 56,1 % | 32/67 = 47,8 % |
| T-301, puntos, `FinalM_1` | 43/57 = 75,4 % | 43/68 = 63,2 % |
| T-303, saques, `FinalF_1`, sin las reglas → con ellas | 60,5 → 60,5 % | 45,5 → 42,2 % |

### Hecho: quién es quién

- **T-306** (PR #277): deshace la mezcla de las dos parejas. En el partido real de prueba, el tiempo mezclado baja de 2179 a 143 s. Que una pareja
  esté junta no prueba que lleve sus nombres. El usuario bajó un umbral de 18–19 a 16 de 20 antes de la reserva, que dio 18 de 20. Apagada por defecto.
- **T-307** (PR #287): ropa para saber quién es quién. En simulación, 20 de 20. **En los 19 clips reales no cambió nada,** ni a mejor ni a peor. Causa
  probable: un jugador se cambió de ropa. Apagada por defecto.
- **T-312** (PR #294): lado de cada jugador, sólo la función. Cumple en 0–19. En la reserva, con detecciones perdidas, el máximo llega al 97,91 % (tope
  15 %): incumplido, y nadie puede usar aún la función.
- **T-315** (PR #305): aprender bien el lado al principio. Los comienzos dudosos ya no empeoran a nadie (0 de 40). **Entró con un criterio incumplido
  que el usuario aceptó:** 3 de 35 parejas estropeadas (tope 2). Lo arregla T-318.

### Hecho: lo que ve el usuario

- **T-305** (PR #274): mapa de calor sólo con tiempo de juego, sobre la pista entera. Su test duraba más de lo previsto (31,1 s frente a 20) y el
  Tech Lead subió el tope a 40.
- **T-308** (PR #282): informe con nombres, sólo juego y avisos de lo que no es fiable. La distancia de juego se desvía un 2,97 % de media (máximo
  4,83 %) en los partidos 0–9. En los 10–19, 1 jugador de 40 pasa del 5 %.
- **T-310** (PR #290): mapas más grandes y con contraste (300 × 600 px en escritorio; antes 160 × 320) y resumen al principio.
- **T-281** (PR #298): clasificación semanal en local.
- **T-279** (PR #300): jugadas destacadas por brazos en V. En simulación, 60 de 60 gestos y 0 falsos. Sin probar en vídeo real (T-280).

### Hecho: cámara, medidas y herramientas

- **T-047** (PR #257): punto principal y focal con puntos de altura conocida. Con la cámara descentrada, los botes detectados pasan de un 77–81 % a un
  100 % en el peor caso de las semillas 0–4. Límite: con las alturas mal medidas 10 cm puede empeorar una cámara que estaba bien.
- **T-245** (PR #302): los falsos del tracker en PT100 salen de poses con 0 o 1 tobillos visibles. El orden frente a ByteTrack no cambia con ninguna semilla.
- **T-304** (PR #269): el CI ya no se corta. El peor de 10 intentos tardó 10:07; el límite era 20 minutos.
- **T-319** (PR #309): medidas largas en el Linux del PC, con salida idéntica a la del Mac. El usuario subió el tope de tiempo de sus tests de 20 a 35 s.
- **T-320** (PR #315): arreglado el test que fallaba a ratos: 0 fallos en 2000 ejecuciones con carga, en cada versión de Python. Una comprobación
  intermedia (SC18) no se cumplió y consta así.
- **T-322** (PR #320): el repartidor retoma solo una tarea apartada cuando cambia lo que la bloqueaba. No se ha probado con el repartidor real.

### No hecho y por qué

- **T-318:** programada en su rama (46cc6bf), no en `main`. Su ensayo no cumplió dos cosas: 3 parejas rotas (tope 2), y un máximo del 99,09 % (tope
  15 %) que la regla de `main` ya daba igual. El usuario aprobó cambiar el segundo límite y repetir con semillas nuevas (PR #321). Falta rehacer el diseño.
- **T-314 y T-313:** tienen diseño `listo`, pero esperan a T-318 y, la segunda, también a T-314.
- **T-316:** el código está hecho en su rama (be6c88a). Falta revisar las licencias, porque la sesión no puede leer las páginas oficiales.
- **T-134:** espera a que el usuario decida de dónde salen las etiquetas de jugadores.
- **T-317** (fuera de la lista): su ensayo no cumple; 12 de 40 parejas sin corregir más de un 25 % del tiempo (tope 6) y un máximo del 15,18 % (tope 15).
  El usuario la apartó.

### Lecciones

- **Lo que cumple en simulación puede no servir en real.** Pasó con los saques, los puntos y la ropa. Medir una sola vez y con datos reservados lo ha enseñado.
- **Cumplir en las semillas 0–19 tampoco basta.** T-312, T-315, T-317 y T-318 cumplían ahí y fallaron con semillas nuevas.
- **Un sprint de 25 tareas no es un plan.** El 29 tiene cinco, y lo nuevo que se descubra va al backlog salvo que el usuario lo pida.

### Propuestas de los diarios que no se dan de alta ahora

Cada alta necesita clave de Jira y el visto bueno del usuario.

- **Puntos y saques:** ganador desconocido en 30 de 43 puntos y fin que sale pronto (T-301); el segundo jugador que se mueve tarde, 19 de 30 saques
  perdidos en `FinalF_1` (T-303). Validarlas pide otro partido marcado.
- **Perfil y clasificación:** `--json` y `--md` pueden sobrescribir un fichero de entrada (T-281).
- **Repartidor:** distinguir «el fichero no existe» de «git falló» (T-322) y comprobar el entorno del carril en cada paso (T-304).

## Sprint 29 — plan

- **Fechas:** 2027-01-02 → 2027-01-09.
- **Objetivo:** que el informe diga bien quién es quién y enseñe algo más útil del juego.

| # | Tarea | Por qué | Cuándo empieza |
|---|---|---|---|
| 1 | T-318 | La más urgente: sin ella no empiezan las dos siguientes | Ya: rehacer el diseño |
| 2 | T-314 | Es la que permite usar el lado en los partidos | Con T-318 en `main` |
| 3 | T-313 | No confundir a una pareja con la otra | Con T-314 en `main` |
| 4 | T-316 | Entregar lo ya hecho; queda `[~]`, con las licencias pendientes | Ya, en paralelo |
| 5 | T-321 | Táctica en el informe; mejor antes de programar T-314 | Ya, en paralelo |

- **Las tres primeras las pidió el usuario** («Haz la 318, 313 y 314»). El orden, y añadir T-316 y T-321, lo decide el PO.
- **Puede que T-313 no quepa:** van una detrás de otra, con medidas largas y una reserva cada una.
- **Fuera, aunque se podrían empezar:** T-250 y T-251. Mejoran una función del tracker que está apagada. Si el equipo se queda sin trabajo, son las primeras.
- **T-134 sale** porque espera al usuario. T-317 sigue apartada.

## Para el usuario

1. **El máximo del 15 % en T-314.** La regla de hoy lo pasa en algunos partidos simulados: deja a un jugador con los nombres cambiados casi todo el
   partido. Hay que decidir qué se hace antes de que QA gaste su reserva y antes de usar la opción en tus partidos.
2. **¿Tú y tu compañero cambiáis de lado dentro de un partido?** Si es que sí, ¿apuntarías el minuto? Hace falta antes de ofrecerte la opción de T-314 y
   para retomar T-317.
3. **T-316:** permitir que el equipo lea `github.com`, `raw.githubusercontent.com`, `kaiyangzhou.github.io` y `www.image-net.org`, para revisar licencias.
4. **T-134:** de dónde salen las etiquetas de jugadores. El PO recomienda etiquetar un tramo a mano en CVAT.
5. **T-295:** rellenar la hoja de los 107 cortes de T-294 y decir cuándo está terminada. Las marcas de puntos que ya hiciste no la sustituyen.
6. **Grabar la prueba de cámara (T-204) y partidos propios (T-120).** Es lo que permitirá medir con tus vídeos.
