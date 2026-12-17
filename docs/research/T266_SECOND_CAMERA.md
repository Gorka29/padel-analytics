# T-266 — Segunda cámara en el fondo opuesto (estudio simulado con `padel.sim`)

Todas las cifras son de **simulación**: salen de la salida estándar del script, sin retocar, y no son medidas de un
partido real. El estudio no cambia el pipeline, `src/` ni `detections.jsonl`.

- Orden: `.venv/bin/python scripts/research/t266_two_cameras.py` (≈ 44 s en CPU en la máquina del desarrollador; el tiempo depende de la máquina; dos ejecuciones dan la misma salida
  byte a byte).
- Commit del script que produjo la salida: `35da2a5` (`T-266: tablas (a), (b), (c) y extras E1-E3 del estudio`).
- `SIM_VERSION` = 1; semillas 0–9 de `simulate_rally` (los rallies de T-020), 30 fps, 3402 fotogramas, 2915 en vuelo libre.
- Diseño: `docs/designs/T-266.md`.

## Supuestos

- **Segunda cámara**: giro de 180° de la primera alrededor de la vertical por (5; 10) (`opposite`): misma `K`, misma
  altura. Con `default` queda en (5; 23; 6); con `corner`, en (11,5; 24; 6,5). Cada cámara se calibra como en T-038
  (puntos de referencia → `CourtCalibration` → `camera()`); las `P` de la triangulación son las de la calibración, no
  las verdaderas.
- **Cámaras** (las «realistas» de T-038): `default`, `corner`, `roll+5`, `roll-5`; (c) sólo con `default` y `corner`.
- **Jugadores**: cuerpo volumétrico de T-038 (1,8 × 0,7 m, fondo 0,3 m, pala de 0,6 m con el lado sorteado por
  jugador), ruido de 1 px en el bbox y en los keypoints después de proyectar. Filas: tobillos a 5, 8 y 11 cm, y sólo
  bbox. `ground_position` con su configuración por defecto (fusión apagada). «Mitad lejana» = `y` verdadera > 10.
- **2 cámaras (a)**: se elige la cámara cuyo centro recuperado está más cerca de la posición estimada con la cámara 1
  (si es `None`, la de la 2); si la elegida no da posición se usa la otra. Columna «oráculo»: la misma regla con la `y`
  verdadera (sólo para comparar).
- **Oclusión (b)**: la define el estudio (el simulador no la modela): el jugador `p` está ocluido en una vista si un
  jugador más cercano a esa cámara tapa al menos τ (0,30 y 0,50) del área de su bbox sin recortar. «Pies tras la
  malla» = el segmento cámara→tobillo cruza la red (dentro de la pista y por debajo de 0,88 m); la red es malla, no
  oclusión total.
- **Pelota (c)**: sólo fotogramas en vuelo libre (parábola exacta; sin golpe, bote ni pared en la ventana); la vista 2
  se retrasa Δ y la posición en t + Δ se calcula con la parábola exacta; ruido gaussiano de σ px por coordenada en las
  dos vistas; DLT de dos vistas. Regla de lectura fijada antes de medir (no es umbral de la tarea): **útil** si el p95
  de ‖e‖ ≤ 20 cm, **inútil** si la mediana > 20 cm, **limitada** en otro caso.
- **Extras (no son el criterio)**: E1, Δ uniforme en [0, 33,3) ms por fotograma (reloj sin sincronizar); E2, clics de
  calibración con 1 px de ruido, Δ = 0; E3, Δ = 20 ms conocido y compensado interpolando linealmente entre las dos
  observaciones de la cámara 2.

## Salida del script (copiada tal cual)

```
T-266: segunda cámara en el fondo opuesto, simulada con padel.sim
SIM_VERSION 1; semillas 0-9; 30 fps; 3402 fotogramas; cámaras: default, corner, roll+5, roll-5 (la 2 es siempre opposite(cámara 1))

== (a) Punto de apoyo de los jugadores de la mitad lejana (y > 10), cm; ruido 1 px ==
cada fila: n fotogramas-jugador | 1 cámara (mediana p95) | 2 cámaras por estimación | oráculo (verdad) | None c1 / c2 / ambas | recurre a la otra | % elegida cámara 2
default  tobillos 5 cm  n= 6804 | 1c   9.56   20.72 | 2c   3.76    8.16 | or   3.76    8.16 | None    0/   0/   0 | recurre    0 | cám2 100.0 %
default  tobillos 8 cm  n= 6804 | 1c   4.76   13.16 | 2c   1.52    4.32 | or   1.52    4.32 | None    0/   0/   0 | recurre    0 | cám2 100.0 %
  control (default, tobillos 8 cm): mitad cercana con la cámara 1 (n=6804)   1.54    4.18 | mitad lejana con la cámara 2 sola (n=6804)   1.52    4.32
default  tobillos 11 cm n= 6804 | 1c   9.69   21.26 | 2c   3.82    8.32 | or   3.82    8.32 | None    0/   0/   0 | recurre    0 | cám2 100.0 %
default  sólo bbox      n= 6804 | 1c  30.21   39.17 | 2c  27.27   32.80 | or  27.27   32.80 | None    0/   0/   0 | recurre    0 | cám2 100.0 %
corner   tobillos 5 cm  n= 6804 | 1c   9.81   22.81 | 2c   5.06   10.42 | or   5.06   10.42 | None    0/   0/   0 | recurre    0 | cám2  99.8 %
corner   tobillos 8 cm  n= 6804 | 1c   5.58   15.29 | 2c   2.24    6.00 | or   2.24    6.00 | None    0/   0/   0 | recurre    0 | cám2  99.9 %
corner   tobillos 11 cm n= 6804 | 1c   9.94   22.69 | 2c   5.11   10.60 | or   5.11   10.62 | None    0/   0/   0 | recurre    0 | cám2 100.0 %
corner   sólo bbox      n= 6804 | 1c  25.13   35.06 | 2c  20.40   26.06 | or  20.41   26.06 | None    0/   0/   0 | recurre    0 | cám2  99.9 %
roll+5   tobillos 5 cm  n= 6804 | 1c   9.32   20.65 | 2c   3.78    8.22 | or   3.78    8.22 | None    0/   0/   0 | recurre    0 | cám2 100.0 %
roll+5   tobillos 8 cm  n= 6804 | 1c   4.70   13.33 | 2c   1.54    4.28 | or   1.54    4.28 | None    0/   0/   0 | recurre    0 | cám2 100.0 %
roll+5   tobillos 11 cm n= 6804 | 1c   9.53   20.94 | 2c   3.81    8.44 | or   3.81    8.44 | None    0/   0/   0 | recurre    0 | cám2 100.0 %
roll+5   sólo bbox      n= 6804 | 1c  28.50   35.73 | 2c  25.54   30.86 | or  25.54   30.86 | None    0/   0/   0 | recurre    0 | cám2 100.0 %
roll-5   tobillos 5 cm  n= 6804 | 1c   9.40   20.48 | 2c   3.74    8.15 | or   3.74    8.15 | None    0/   0/   0 | recurre    0 | cám2 100.0 %
roll-5   tobillos 8 cm  n= 6804 | 1c   4.68   12.78 | 2c   1.54    4.17 | or   1.54    4.17 | None    0/   0/   0 | recurre    0 | cám2 100.0 %
roll-5   tobillos 11 cm n= 6804 | 1c   9.59   21.16 | 2c   3.76    8.34 | or   3.76    8.34 | None    0/   0/   0 | recurre    0 | cám2 100.0 %
roll-5   sólo bbox      n= 6804 | 1c  28.34   36.03 | 2c  26.13   30.45 | or  26.13   30.45 | None    0/   0/   0 | recurre    0 | cám2 100.0 %

== (b) Oclusión entre jugadores (bbox sin recortar, cuerpo de T-038, sin ruido) ==
fracción de fotogramas con algún jugador ocluido: cámara 1 (= una sola cámara) | cámara 2 | en al menos una vista | el MISMO jugador en las dos vistas
default  tau=0.30 todos los fotogramas    N= 3402 (quitados    0) | c1 12.52 % | c2 10.64 % | alguna vista 16.61 % | mismo jugador en ambas  0.00 %
default  tau=0.30 sin compañeros < 0,3 m  N= 3367 (quitados   35) | c1 11.73 % | c2  9.83 % | alguna vista 15.86 % | mismo jugador en ambas  0.00 %
default  tau=0.50 todos los fotogramas    N= 3402 (quitados    0) | c1  5.58 % | c2  4.26 % | alguna vista  7.35 % | mismo jugador en ambas  0.00 %
default  tau=0.50 sin compañeros < 0,3 m  N= 3367 (quitados   35) | c1  4.75 % | c2  3.42 % | alguna vista  6.53 % | mismo jugador en ambas  0.00 %
default  pies tras la malla de la red, mitad lejana  (n= 6804) | vista 1  1.41 % | vista 2  0.00 %
default  pies tras la malla de la red, mitad cercana (n= 6804) | vista 1  0.00 % | vista 2  1.35 %
corner   tau=0.30 todos los fotogramas    N= 3402 (quitados    0) | c1 14.67 % | c2 10.58 % | alguna vista 17.37 % | mismo jugador en ambas  0.00 %
corner   tau=0.30 sin compañeros < 0,3 m  N= 3367 (quitados   35) | c1 13.78 % | c2  9.65 % | alguna vista 16.51 % | mismo jugador en ambas  0.00 %
corner   tau=0.50 todos los fotogramas    N= 3402 (quitados    0) | c1  9.52 % | c2  4.79 % | alguna vista 10.67 % | mismo jugador en ambas  0.00 %
corner   tau=0.50 sin compañeros < 0,3 m  N= 3367 (quitados   35) | c1  8.58 % | c2  3.80 % | alguna vista  9.74 % | mismo jugador en ambas  0.00 %
corner   pies tras la malla de la red, mitad lejana  (n= 6804) | vista 1  1.40 % | vista 2  0.00 %
corner   pies tras la malla de la red, mitad cercana (n= 6804) | vista 1  0.00 % | vista 2  1.34 %
roll+5   tau=0.30 todos los fotogramas    N= 3402 (quitados    0) | c1 12.08 % | c2 10.88 % | alguna vista 16.99 % | mismo jugador en ambas  0.00 %
roll+5   tau=0.30 sin compañeros < 0,3 m  N= 3367 (quitados   35) | c1 11.29 % | c2 10.07 % | alguna vista 16.25 % | mismo jugador en ambas  0.00 %
roll+5   tau=0.50 todos los fotogramas    N= 3402 (quitados    0) | c1  6.17 % | c2  4.53 % | alguna vista  8.08 % | mismo jugador en ambas  0.00 %
roll+5   tau=0.50 sin compañeros < 0,3 m  N= 3367 (quitados   35) | c1  5.35 % | c2  3.65 % | alguna vista  7.25 % | mismo jugador en ambas  0.00 %
roll+5   pies tras la malla de la red, mitad lejana  (n= 6804) | vista 1  1.41 % | vista 2  0.00 %
roll+5   pies tras la malla de la red, mitad cercana (n= 6804) | vista 1  0.00 % | vista 2  1.35 %
roll-5   tau=0.30 todos los fotogramas    N= 3402 (quitados    0) | c1 14.05 % | c2 10.93 % | alguna vista 18.40 % | mismo jugador en ambas  0.00 %
roll-5   tau=0.30 sin compañeros < 0,3 m  N= 3367 (quitados   35) | c1 13.28 % | c2 10.13 % | alguna vista 17.67 % | mismo jugador en ambas  0.00 %
roll-5   tau=0.50 todos los fotogramas    N= 3402 (quitados    0) | c1  5.79 % | c2  4.44 % | alguna vista  7.64 % | mismo jugador en ambas  0.00 %
roll-5   tau=0.50 sin compañeros < 0,3 m  N= 3367 (quitados   35) | c1  4.96 % | c2  3.56 % | alguna vista  6.80 % | mismo jugador en ambas  0.00 %
roll-5   pies tras la malla de la red, mitad lejana  (n= 6804) | vista 1  1.41 % | vista 2  0.00 %
roll-5   pies tras la malla de la red, mitad cercana (n= 6804) | vista 1  0.00 % | vista 2  1.35 %

== (c) Pelota en el aire por triangulación (DLT de dos vistas, P de la calibración) ==
fotogramas 3402, en vuelo 2915; excluidos (fotogramas k ∈ [1, n−2]): evento 431, z<=0 36, residuo 0
‖v_k‖ (m/s) de los fotogramas en vuelo: mediana 10.26, p95 19.11 (el desfase mueve la pelota ≈ ‖v‖·Δ)
celda | n visibles en las dos vistas / en vuelo | ‖e‖ y componentes |e_x|, |e_y|, |e_z| (cm: mediana p95) | veredicto (útil: p95 ≤ 20 cm; inútil: mediana > 20 cm)
corner σ=1 px Δ= 0 ms          n= 2912/ 2915 | |e|   4.25   10.53 | |ex|   1.86    5.66 | |ey|   2.79    8.95 | |ez|   1.30    3.96 | útil
corner σ=1 px Δ= 5 ms          n= 2912/ 2915 | |e|   5.64   13.22 | |ex|   2.08    6.42 | |ey|   3.99   12.02 | |ez|   1.49    4.65 | útil
corner σ=1 px Δ=20 ms          n= 2911/ 2915 | |e|  13.80   33.73 | |ex|   4.46   13.43 | |ey|  10.19   31.99 | |ez|   3.30    8.82 | limitada
corner σ=2 px Δ= 0 ms          n= 2912/ 2915 | |e|   8.54   20.62 | |ex|   3.71   10.77 | |ey|   5.56   18.10 | |ez|   2.67    8.21 | limitada
corner σ=2 px Δ= 5 ms          n= 2912/ 2915 | |e|   9.45   22.34 | |ex|   3.93   11.38 | |ey|   6.32   19.61 | |ez|   2.73    8.41 | limitada
corner σ=2 px Δ=20 ms          n= 2911/ 2915 | |e|  16.19   38.52 | |ex|   5.62   16.85 | |ey|  12.06   36.00 | |ez|   3.92   11.31 | limitada
default σ=1 px Δ= 0 ms         n= 2906/ 2915 | |e|   3.39    7.94 | |ex|   1.07    3.19 | |ey|   2.33    7.44 | |ez|   1.15    3.59 | útil
default σ=1 px Δ= 5 ms         n= 2905/ 2915 | |e|   4.68   10.85 | |ex|   1.24    3.88 | |ey|   3.56   10.30 | |ez|   1.38    4.07 | útil
default σ=1 px Δ=20 ms         n= 2905/ 2915 | |e|  12.58   31.73 | |ex|   3.19    9.86 | |ey|  10.36   30.18 | |ez|   3.65    9.62 | limitada
default σ=2 px Δ= 0 ms         n= 2906/ 2915 | |e|   6.63   15.82 | |ex|   2.10    6.12 | |ey|   4.49   14.65 | |ez|   2.33    6.70 | útil
default σ=2 px Δ= 5 ms         n= 2905/ 2915 | |e|   7.63   17.39 | |ex|   2.22    6.58 | |ey|   5.31   16.56 | |ez|   2.29    7.38 | útil
default σ=2 px Δ=20 ms         n= 2905/ 2915 | |e|  14.28   34.39 | |ex|   3.67   11.39 | |ey|  11.25   32.77 | |ez|   4.19   11.51 | limitada

Desglose de ‖e‖ por zona de y verdadera (cm: mediana p95 [n])
corner   σ=1 Δ= 0 | [0,5)   3.75    8.41 [ 432] | [5,10)   4.55   10.79 [ 956] | [10,15)   4.39   11.20 [ 992] | [15,20]   4.22    9.21 [ 532]
corner   σ=1 Δ= 5 | [0,5)   4.22    9.75 [ 432] | [5,10)   5.12   12.10 [ 956] | [10,15)   6.42   14.47 [ 992] | [15,20]   6.63   13.51 [ 532]
corner   σ=1 Δ=20 | [0,5)   8.86   18.20 [ 432] | [5,10)  10.59   23.76 [ 956] | [10,15)  18.36   35.33 [ 992] | [15,20]  20.30   39.42 [ 531]
corner   σ=2 Δ= 0 | [0,5)   7.87   17.00 [ 432] | [5,10)   9.24   22.12 [ 956] | [10,15)   8.87   21.83 [ 992] | [15,20]   7.64   17.33 [ 532]
corner   σ=2 Δ= 5 | [0,5)   7.89   17.91 [ 432] | [5,10)   9.42   21.16 [ 956] | [10,15)  10.12   24.63 [ 992] | [15,20]   9.90   21.59 [ 532]
corner   σ=2 Δ=20 | [0,5)  11.16   24.60 [ 432] | [5,10)  13.81   30.43 [ 956] | [10,15)  19.21   41.76 [ 992] | [15,20]  21.69   43.74 [ 531]
default  σ=1 Δ= 0 | [0,5)   3.20    7.32 [ 432] | [5,10)   3.52    8.52 [ 956] | [10,15)   3.46    8.14 [ 992] | [15,20]   3.20    6.76 [ 526]
default  σ=1 Δ= 5 | [0,5)   3.42    8.72 [ 432] | [5,10)   4.03    9.70 [ 956] | [10,15)   5.25   11.41 [ 992] | [15,20]   5.65   11.68 [ 525]
default  σ=1 Δ=20 | [0,5)   7.72   18.32 [ 432] | [5,10)   8.95   21.76 [ 956] | [10,15)  17.90   33.76 [ 992] | [15,20]  19.92   37.66 [ 525]
default  σ=2 Δ= 0 | [0,5)   5.75   13.11 [ 432] | [5,10)   7.35   17.27 [ 956] | [10,15)   6.85   16.58 [ 992] | [15,20]   6.29   13.52 [ 526]
default  σ=2 Δ= 5 | [0,5)   6.51   14.74 [ 432] | [5,10)   7.46   17.52 [ 956] | [10,15)   8.09   19.51 [ 992] | [15,20]   7.95   14.56 [ 525]
default  σ=2 Δ=20 | [0,5)   9.37   22.11 [ 432] | [5,10)  10.58   26.30 [ 956] | [10,15)  18.24   37.68 [ 992] | [15,20]  19.78   38.81 [ 525]

Desglose de ‖e‖ por ángulo entre rayos β = ∠(X−C1, X−C2) en grados (cm: mediana p95 [n])
corner   σ=1 Δ= 0 | [0,120)   3.58    8.02 [ 268] | [120,150)   4.22   10.19 [2318] | [150,165)   5.38   14.17 [ 326] | [165,180]    nan     nan [   0]
corner   σ=1 Δ= 5 | [0,120)   4.75    9.83 [ 268] | [120,150)   5.73   13.02 [2318] | [150,165)   5.75   16.01 [ 326] | [165,180]    nan     nan [   0]
corner   σ=1 Δ=20 | [0,120)  11.82   27.14 [ 267] | [120,150)  14.58   34.58 [2318] | [150,165)  10.41   28.04 [ 326] | [165,180]    nan     nan [   0]
corner   σ=2 Δ= 0 | [0,120)   7.26   15.26 [ 268] | [120,150)   8.49   20.06 [2318] | [150,165)  10.42   27.43 [ 326] | [165,180]    nan     nan [   0]
corner   σ=2 Δ= 5 | [0,120)   8.16   16.48 [ 268] | [120,150)   9.55   22.14 [2318] | [150,165)  10.42   27.07 [ 326] | [165,180]    nan     nan [   0]
corner   σ=2 Δ=20 | [0,120)  13.08   28.79 [ 267] | [120,150)  16.79   39.45 [2318] | [150,165)  14.61   34.89 [ 326] | [165,180]    nan     nan [   0]
default  σ=1 Δ= 0 | [0,120)   3.18    6.50 [ 544] | [120,150)   3.41    7.74 [2100] | [150,165)   4.10   10.33 [ 262] | [165,180]    nan     nan [   0]
default  σ=1 Δ= 5 | [0,120)   4.61    9.85 [ 543] | [120,150)   4.72   10.89 [2100] | [150,165)   4.46   11.42 [ 262] | [165,180]    nan     nan [   0]
default  σ=1 Δ=20 | [0,120)  13.95   32.80 [ 543] | [120,150)  12.55   32.09 [2100] | [150,165)   9.27   25.08 [ 262] | [165,180]    nan     nan [   0]
default  σ=2 Δ= 0 | [0,120)   5.94   13.00 [ 544] | [120,150)   6.72   15.53 [2100] | [150,165)   8.10   23.21 [ 262] | [165,180]    nan     nan [   0]
default  σ=2 Δ= 5 | [0,120)   7.32   14.37 [ 543] | [120,150)   7.64   17.20 [2100] | [150,165)   8.67   22.54 [ 262] | [165,180]    nan     nan [   0]
default  σ=2 Δ=20 | [0,120)  14.69   33.82 [ 543] | [120,150)  14.42   34.67 [2100] | [150,165)  10.88   30.62 [ 262] | [165,180]    nan     nan [   0]

Extras (no son el criterio), σ = 1 px
default E1 Δ ~ U[0, 33,3) ms   n= 2905/ 2915 | |e|   9.35   36.01 | |ex|   2.35    9.78 | |ey|   7.47   33.61 | |ez|   2.65   10.66 | limitada
default E2 clics de calibración con 1 px, Δ=0 n= 2906/ 2915 | |e|   3.99    9.50 | |ex|   1.33    4.01 | |ey|   2.70    8.80 | |ez|   1.27    3.99 | útil
default E3 Δ=20 ms sin compensar n= 2905/ 2915 | |e|  12.46   31.76 | |ex|   3.15    9.78 | |ey|  10.33   29.99 | |ez|   3.74    9.64 | limitada
default E3 Δ=20 ms conocido, interpolado n= 2905/ 2915 | |e|   2.94    6.98 | |ex|   0.90    2.78 | |ey|   2.04    6.47 | |ez|   1.00    3.04 | útil
  default: calibraciones E2 fallidas: 0
corner E1 Δ ~ U[0, 33,3) ms    n= 2911/ 2915 | |e|  10.48   35.92 | |ex|   3.49   14.04 | |ey|   7.50   33.75 | |ez|   2.60    9.36 | limitada
corner E2 clics de calibración con 1 px, Δ=0 n= 2912/ 2915 | |e|   5.94   12.68 | |ex|   2.77    8.37 | |ey|   3.49   10.79 | |ez|   1.52    4.67 | útil
corner E3 Δ=20 ms sin compensar n= 2911/ 2915 | |e|  14.26   33.73 | |ex|   4.63   13.80 | |ey|  10.58   31.94 | |ez|   3.36    8.85 | limitada
corner E3 Δ=20 ms conocido, interpolado n= 2911/ 2915 | |e|   3.78    9.45 | |ex|   1.61    4.89 | |ey|   2.54    8.22 | |ez|   1.15    3.63 | útil
  corner: calibraciones E2 fallidas: 0

Veredicto por Δ (σ = 1 px y σ = 2 px; regla: útil si p95 ≤ 20 cm, inútil si mediana > 20 cm)
Δ= 0 ms | default σ=1: útil (med 3.4, p95 7.9 cm) | default σ=2: útil (med 6.6, p95 15.8 cm) | corner σ=1: útil (med 4.3, p95 10.5 cm) | corner σ=2: limitada (med 8.5, p95 20.6 cm)
Δ= 5 ms | default σ=1: útil (med 4.7, p95 10.9 cm) | default σ=2: útil (med 7.6, p95 17.4 cm) | corner σ=1: útil (med 5.6, p95 13.2 cm) | corner σ=2: limitada (med 9.4, p95 22.3 cm)
Δ=20 ms | default σ=1: limitada (med 12.6, p95 31.7 cm) | default σ=2: limitada (med 14.3, p95 34.4 cm) | corner σ=1: limitada (med 13.8, p95 33.7 cm) | corner σ=2: limitada (med 16.2, p95 38.5 cm)
```

## Lectura

**(a) Punto de apoyo en la mitad lejana.** Con tobillos a la altura supuesta (8 cm) la cámara más cercana baja el
error en `default` de mediana 4,76 cm y p95 13,16 cm (una cámara) a 1,52 y 4,32 cm; en `corner`, de 5,58 / 15,29 a
2,24 / 6,00 cm; en `roll±5`, de 4,70 / 13,33 y 4,68 / 12,78 a 1,54 / 4,28 y 1,54 / 4,17 cm. Con el tobillo a 5 u 11 cm
la mejora es de la misma proporción (≈ 9,6 → 3,8 cm de mediana en `default`). El control sale como debía: la mitad
cercana con la cámara 1 (1,54 / 4,18 cm) es casi igual a la mitad lejana con la cámara 2 (1,52 / 4,32 cm). Con sólo el
bbox casi no hay ganancia (`default` 30,21 → 27,27 cm de mediana): el error está dominado por la pala y el fondo del
cuerpo, no por la distancia. No hubo ningún `None` (ni con una ni con dos cámaras) y la estimación coincide con el
oráculo salvo décimas de cm en `corner`, así que en esta geometría, sin pérdidas de detección ni oclusión en (a), elegir
con la posición estimada basta (no se midió con detecciones perdidas ni con el jugador tapado). En valores absolutos, con una
cámara la mitad lejana ya está por debajo de ~5 cm de mediana si la altura del tobillo es la supuesta: la segunda
cámara aporta centímetros, no un cambio cualitativo.

**(b) Oclusión.** Con una sola cámara, algún jugador queda ocluido (τ = 0,30) en 12,52 % de los fotogramas en `default`
(14,67 % en `corner`, 12,08 % y 14,05 % con alabeo ±5°); con τ = 0,50, 5,58 %. Con las dos cámaras, el 16,61 % de los
fotogramas tiene algún jugador ocluido en al menos una vista (cada cámara añade sus propias oclusiones), pero **el
mismo jugador no está ocluido en las dos vistas en ningún fotograma** (0,00 % en las cuatro cámaras, con τ = 0,30 y
0,50, con y sin los 35 fotogramas de compañeros a < 0,3 m): el jugador tapado en una vista siempre tiene otra vista
despejada en esta simulación. Los pies tras la malla de la red afectan al 1,41 % de los fotogramas-jugador de la mitad
lejana en la vista 1 (y al 1,35 % de los de la cercana en la vista 2), y a 0 % en la vista de su propio lado. Este
estudio mide que la información existe en alguna vista, no que el pipeline sepa elegirla (haría falta un criterio de
fusión por oclusión, que no se ha medido).

**(c) Pelota en el aire.** Con las dos cámaras sincronizadas (Δ = 0) y 1 px de ruido el error 3D es de mediana 3,39 cm
y p95 7,94 cm en `default` (4,25 / 10,53 cm en `corner`); con 2 px, 6,63 / 15,82 cm (8,54 / 20,62 cm). El error
dominante es el de `y` (el eje entre cámaras). Con 5 ms de desfase apenas cambia (4,68 / 10,85 cm; 5,64 / 13,22 cm
en `corner`); con 20 ms sube a 12,58 / 31,73 cm (13,80 / 33,73 cm), con velocidades mediana 10,26 m/s y p95 19,11 m/s
(el desfase mueve la pelota ≈ ‖v‖·Δ). Según la regla fijada antes de medir, **ningún desfase hace inútil la
triangulación** (la mediana no pasa de 16,19 cm en ninguna celda); 0 y 5 ms son «útil» con 1 px en las dos cámaras y
con 2 px en `default`, y 20 ms es «limitada» en las cuatro combinaciones. No hay fotogramas con β ≥ 165° (la pelota no
se acerca a la recta entre los centros), así que ese caso degenerado no aparece. Extras: con el reloj sin sincronizar
dentro de un fotograma (E1) la mediana es 9,35 cm y el p95 36,01 cm en `default` (limitada); clics de calibración
con 1 px de ruido (E2) dan 3,99 / 9,50 cm (`default`) y 5,94 / 12,68 cm (`corner`), es decir, la calibración no es el
cuello de botella; y si el desfase de 20 ms se conoce y se compensa interpolando (E3) el error baja de 12,46 / 31,76
cm a 2,94 / 6,98 cm en `default` (de 14,26 / 33,73 a 3,78 / 9,45 cm en `corner`).

## Limitaciones

- Todo es simulación: pinhole sin distorsión y punto principal en el centro; no hay reflejos en el cristal, pelotas
  de pistas vecinas, luz ni desenfoque. La triangulación es **optimista** por eso.
- La pelota siempre se detecta si está en imagen (no se modelan pérdidas ni falsos positivos); sin arrastre del aire
  (la parábola es exacta); reloj sin deriva ni fps distintos entre cámaras.
- La oclusión la define este estudio (caja contra caja sin recortar, un solo tapador, τ = 0,30/0,50); el simulador
  no la modela. El simulador solapa compañeros hasta 0 m; por eso se dan las cifras sin ellos (35 fotogramas).
- No hay jugadores fuera de pista ni detecciones perdidas de jugadores (0 `None`).
- La pelota 3D sólo se mide en vuelo libre (2915 de 3402 fotogramas); botes y golpes quedan fuera.
- Sólo Δ ≥ 0 (el signo no cambia la magnitud).

## Recomendación

1. **Apoyo de jugadores**: la segunda cámara reduce el error de la mitad lejana de ~4,8 a ~1,5 cm de mediana, pero
   la cámara única ya está bajo los 5 cm con tobillos a la altura supuesta. Por sí solo no justifica comprar hardware.
2. **Oclusión**: es el beneficio más claro (12,5 % de los fotogramas con algún jugador tapado ≥ 30 % con una cámara;
   0 % en que el mismo jugador esté tapado en las dos), pero hace falta una regla de fusión que no se ha medido.
3. **Pelota 3D**: la posición 3D en el aire con error de 3–5 cm de mediana sólo existe con dos cámaras. Sirve si el
   desfase entre cámaras es ≤ 5 ms (útil) o se conoce y se compensa (E3, ≈ 3 cm con 20 ms); con el reloj libre (E1)
   queda en «limitada» (mediana 9,35 cm, p95 36,01 cm) y con 20 ms sin compensar también (12,58 / 31,73 cm). Sólo se
   midieron Δ = 0, 5 y 20 ms: ≤ 5 ms sale «útil»; por encima, habría que compensar con marcas de tiempo conocidas (E3),
   lo que es un **supuesto no medido** (E3 supone el Δ exacto; la precisión de reloj necesaria no se ha estudiado).
4. **Decisión**: adoptar una segunda cámara cambia el producto (hoy no se publican alturas 3D de la pelota con una
   cámara, ADR-002): es una decisión del usuario con su propio ADR. Antes de comprar, validar con un clip real de dos
   cámaras la sincronización, los reflejos en el cristal y las pelotas de otras pistas, que el simulador no cubre.
