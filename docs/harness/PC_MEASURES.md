# Medidas largas de CPU en el PC (T-319, ADR-050)

Para que una medida de horas no ocupe el Mac: se lanza en el Linux (WSL 2) del PC `pc3080` y se recoge después. Sólo CPU,
sin GPU, sin datos ni vídeo. A cualquier hora, siempre con una duración máxima.

## Uso

```bash
.venv/bin/python scripts/pipeline/pc3080_cpu.py launch --minutes 90 -- scripts/experiments/sides_eval.py dev --scenario a --seeds 0-9
.venv/bin/python scripts/pipeline/pc3080_cpu.py status RUN_ID
.venv/bin/python scripts/pipeline/pc3080_cpu.py fetch RUN_ID
.venv/bin/python scripts/pipeline/pc3080_cpu.py diag RUN_ID
```

- **Antes:** commit de todo (árbol limpio, sin ficheros sin seguimiento). Se mide el `HEAD` exacto, aunque no esté subido.
- **`--minutes`:** obligatorio. Declara una duración ajustada: no hay orden para cancelar, y una medida colgada retiene el PC,
  también para la GPU, hasta agotarla. Al cumplirse la corta el propio PC, aunque el Mac esté apagado; la preparación
  también gasta de ella.
- **`launch`** imprime el `run_id` y sale cuando la medida ha arrancado: un 0 significa que arrancó, no que vaya a acabar. La
  conexión puede cortarse: la medida sigue y nunca se relanza. Si sale 75 sin saber si arrancó, consulta con `status`.
  Queda en `runs/pc3080-cpu/<run_id>/launch.json`.
- **`diag`**, tras un 82 inesperado: enseña qué dejó la ejecución en el PC (resultado, cerrojo, traza del supervisor y
  errores), sin datos privados y sin tocar la medida. El propio 82 ya dice si hubo resultado y, si lo hubo, su motivo.
  Acaba con `procesos en Linux: N`, los de esa medida vivos ahora mismo (puede encender el Linux). Si dice «no se pudo
  comprobar», no es un 0, y `diag` sale con 70. Sólo cuenta en ejecuciones
  que dejaron `linux.json` y si el Linux no se ha reiniciado desde entonces; lo demás de `diag` vale siempre.
- **`fetch`** deja `stdout.txt`, `stderr.txt` y `result.json` (SHA, versiones, código, duración) en
  `runs/pc3080-cpu/<run_id>/`. Se puede repetir. Una medida cortada no trae salida parcial. Si avisa de que una salida no es
  idéntica byte a byte, es que se han sustituido datos privados del PC.
- **Lista cerrada:** sólo `scripts/experiments/sides_eval.py dev` con `--scenario`, `--seeds` (0-19), `--fps` y `--workers`
  (1-16). Las reservas y los ensayos, de momento, sólo en el Mac.
- **Una a la vez,** también frente a `pc3080.py`: el cerrojo es el mismo.

## Códigos de salida

| Código | Significado | ¿Se lanzó? |
|---|---|---|
| 0 | `launch`: arrancada. `status`/`fetch`: terminada con código 0 y salida completa | sí |
| 1–69 | código real de la medida (si es otro, sale 1 y el mensaje dice el real) | sí |
| 70 | fallo de preparación (git, sincronización, duración agotada antes de arrancar) | no |
| 75 | PC apagado, inaccesible o conexión perdida | el mensaje dice si se sabe |
| 76 | ocupado | no |
| 78 | configuración, falta la duración, argumento u orden no permitida, árbol sucio | no |
| 79 | versiones distintas de Python, numpy, scipy, numba o llvmlite (dice cuáles) | no |
| 80 | cortada por tiempo: hay que repetirla entera | sí |
| 81 | en curso | sí |
| 82 | apagón, proceso muerto, salida incompleta o identificador sin arranque: repetirla entera | el mensaje lo dice |

Con 75, 76 o 79 se puede hacer en el Mac.

## Una vez, y lo hace una persona

- `configs/remote.env`: las claves de `pc3080.py` más `PC3080_WSL_PYTHON`, el Python del venv de Linux relativo a la carpeta
  personal de Linux.
- En ese venv, las mismas versiones que en el Mac. La orden no instala nada.
