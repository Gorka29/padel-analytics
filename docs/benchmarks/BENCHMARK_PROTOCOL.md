# Protocolo común de benchmarks

Objetivo: que **cualquier** modelo o pipeline (nuestro, de terceros o de CVZone) se evalúe con los mismos clips,
la misma división de datos y las mismas métricas, y que el resultado sea reproducible por commit.

## 1. Conjuntos de evaluación

| ID | Fuente | Dominio | Uso | Licencia |
|---|---|---|---|---|
| `S0-synthetic` | `padel.sim` | Sintético exacto | Tests de lógica (tracking, eventos). Nunca para elegir modelos de percepción | Propia |
| `PT100-F` / `PT100-M` | PadelTracker100, finales femenina y masculina | Broadcast 1080p30 | Pelota, pose, posiciones (GT de tracking), golpes. **Train con uno, test con el otro, y al revés** | Etiquetas CC-BY-4.0; vídeo con derechos del WPT |
| `PV-main` | PadelVic, Panasonic a 6 m | **Fija** 50 fps | Jugadores (y pelota tras etiquetar ~2 000 fotogramas en CVAT) | Sólo investigación |
| `PV-gopro` | PadelVic, GoPro a 7,5 m | **Fija** 60 fps | Generalización entre cámaras del mismo partido | Sólo investigación |
| `DEC-audio` | Decorte / Play Sports | **Fija** + audio | Golpes por audio y visión | Por verificar (T-103) |
| `OWN-cam` | **Nuestra cámara** | **El dominio real** | **Test final y decisivo** de todos los componentes | Propia (con consentimiento) |

**Regla de decisión:** una decisión de modelo se toma con `OWN-cam`. Mientras no exista, se toma provisionalmente
con `PV-main`, y nunca sólo con PT100.

## 2. Divisiones (anti-fuga)

1. **Unidad de división: partido completo y, dentro de él, sesión o pista.** Nunca fotogramas sueltos.
2. **Manifiesto congelado** por split: `benchmarks/manifests/<set>@<version>.json`, con la lista de clips y
   rangos de fotogramas y el SHA-256 de cada fichero de vídeo y etiquetas. Un benchmark que no coincide con el
   manifiesto **no cuenta**.
3. **Control de casi-duplicados:** hash perceptual (pHash) de los fotogramas muestreados. Se rechaza el split si
   un fotograma de test está a distancia de Hamming ≤ 6 de uno de train. Es relevante para el material de
   highlights.
   Herramienta (T-131, `padel.bench.manifest`/`phash`): una *spec* JSON (`padel-bench-spec/v1`) describe los clips;
   `padel bench manifest freeze --spec S --root R` escribe `benchmarks/manifests/<set>@<version>.json`
   (`padel-bench-manifest/v1`: SHA-256 de vídeos y etiquetas, rangos, unidad y split, resultado del pHash de 64
   bits; sin fecha ni rutas absolutas; nunca se sobrescribe, un cambio es versión nueva) y rechaza la misma
   unidad o el mismo vídeo en dos splits y los pares a Hamming ≤ 6. `padel bench manifest verify --manifest M
   --spec S --root R` comprueba el conjunto; `padel bench score --manifest M --spec S --data-root R` sólo da
   `valid` si `verify` lo acepta, el manifiesto trae pHash, el dataset coincide y el GT es una etiqueta del split.
4. **El test de `OWN-cam` no se mira** durante el desarrollo: sólo se usa en evaluaciones etiquetadas como
   `release`.

## 3. Métricas por componente

Se aplica cada métrica sólo donde tiene sentido.

| Componente | Métricas | Tolerancias / definición |
|---|---|---|
| Detección de jugadores | Precision, Recall, F1, mAP@0,5, mAP@0,5:0,95 | IoU estándar COCO. Desglose por mitad cercana y lejana |
| Tracking P1–P4 | **HOTA**, **IDF1**, MOTA, **ID switches**, fragmentaciones | TrackEval (MIT). Con PT100: emparejamiento en coordenadas de pista con umbral de 0,5 m |
| Posición en pista | Error medio y p95 en metros del punto de apoyo | Frente a GT de PT100 (homografía por fotograma) y mocap de PadelVic |
| Pelota (detección) | Precision, Recall, F1 **a 4, 8 y 15 px** (normalizados a 1080p) + AP | Un TP por fotograma y GT. Fotogramas sin pelota visible: una predicción es FP |
| Pelota (posición) | Error medio y mediano en px; % < 5 px | Sólo sobre TP |
| Eventos (golpe, bote, pared) | P/R/F1 con **tolerancia temporal ±2 fotogramas (≈±67 ms a 30 fps)**; error temporal medio; error espacial del bote en metros | Emparejamiento húngaro en el tiempo |
| Segmentación de puntos | P/R de inicio y fin con ±0,5 s; IoU temporal de rally; ganador correcto (%) | — |
| Rendimiento | FPS sostenidos; latencia por fotograma **p50/p95/p99**; tiempo total; fotogramas descartados (modo RTSP) | Medido tras 30 s de calentamiento, con tiempos de reloj monotónico por etapa |
| Recursos | VRAM pico y media; utilización GPU / CPU (%); RAM pico | `nvidia-smi` a 1 Hz y `psutil` a 1 Hz |
| Coste | Minutos de GPU × tarifa (€/h) declarada para el host | Para RunPod: tarifa del día anotada en el resultado |

## 4. Ejecución

- **Entrada única:** `padel bench run --suite <suite.yaml> --model <ref> --host <mac|pc3080|runpod>` (T-130).
- **Suite:** lista de (conjunto@versión, componente, métricas, tolerancias). Versionada en
  `benchmarks/suites/`.
- **Adaptadores** para modelos de terceros: convierten su salida a nuestro `detections.jsonl`. **Nunca** se
  modifica su código de inferencia para "ayudarle".
- **Entorno registrado:** commit, `pip freeze` o lockfile, versiones de CUDA, cuDNN, TensorRT y driver, modelo de
  GPU, hash de los pesos, semillas.
- **Repeticiones:** latencia con 3 repeticiones (mediana); entrenamiento con ≥ 2 semillas si se compara una
  diferencia < 3 puntos de F1.
- **Intervalos:** F1 y recall con IC del 95 % por bootstrap **por rally**, no por fotograma.

## 5. Formato del resultado

`benchmarks/results/<fecha>_<suite>_<modelo>_<host>.json` + run de MLflow:

```json
{
  "schema": "padel-bench-result/v1",
  "suite": "ball@v1", "dataset": "PV-main@v1", "split": "test",
  "model": {"name": "wasb-padel", "weights_sha256": "…", "license": "MIT", "trained_on": ["PT100-F"]},
  "host": {"name": "pc3080", "gpu": "RTX 3080 10GB", "driver": "…", "cuda": "…", "trt": "…"},
  "git": {"sha": "…", "dirty": false},
  "metrics": {"f1@8px": {"value": 0.0, "ci95": [0.0, 0.0]}, "latency_ms": {"p50": 0, "p95": 0, "p99": 0}},
  "status": "valid | invalid_manifest | incomplete",
  "notes": ""
}
```

## 6. Reglas anti-fabricación

- **Sin fichero de resultado no hay cifra.** Los documentos citan resultados por ruta o run de MLflow.
- Las cifras de terceros se citan como **publicadas** con su fuente y nunca se mezclan en la misma tabla que las
  medidas sin marcarlo.
- Un resultado con manifiesto no coincidente, entorno incompleto o fuga detectada se guarda con
  `status: invalid_*` y no se usa para decidir.
- El gate de regresión compara contra `benchmarks/baselines/<suite>.json`. Una caída por encima del umbral de la
  suite bloquea la fusión.
