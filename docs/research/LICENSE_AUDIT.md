# Auditoría de licencias

Fecha: 2026-11-29, actualizado 2026-12-14. **Esto no es asesoramiento jurídico.** Es un inventario técnico para decidir qué podemos usar
y cuándo consultar a un profesional (antes de cualquier uso comercial).

## Regla de trabajo

| Licencia | Fase personal (no distribuimos ni ofrecemos un servicio a terceros) | Fase SaaS (servicio en red a clubes) |
|---|---|---|
| MIT, BSD, Apache-2.0 | ✅ Usar, conservando avisos | ✅ Usar, conservando avisos (Apache: NOTICE y patentes) |
| GPL-3.0 (Padex) | ✅ Usar y estudiar | ⚠️ Un SaaS sin distribuir binarios no activa la GPL; distribuir un agente edge o un instalador sí. Mejor no copiar código; reimplementar desde las ideas. |
| AGPL-3.0 (Ultralytics, BoxMOT) | ✅ | ❌ Salvo publicar todo el código del servicio o comprar licencia Enterprise de Ultralytics |
| CC BY-NC-SA 4.0 (familia Joao) | ✅ Sólo estudio personal | ❌ Prohibido el uso comercial |
| "Sólo investigación" (PadelVic) | ✅ Investigación | ❌ Sin derecho comercial ni para modelos que se desplieguen comercialmente (consultar) |
| **Sin licencia** (10 de 15 repos; 11 con PadelVic) | 👁️ Leer para aprender; no copiar código ni usar pesos | ❌ |
| PML 1.0 (RF-DETR `[plus]`) | Evitar | ❌ Evitar |
| TensorRT (propietaria NVIDIA) | ✅ Uso | ✅ Uso; ⚠️ redistribuir librerías tiene condiciones |
| Emisiones de TV (vídeos de PadelTracker100) | ✅ Investigación personal no comercial con permiso escrito de los autores (2026-12-14), sujeto a derechos de terceros | ❌ No redistribuir vídeos ni fotogramas; revisar modelos entrenados con ellos |

### Permiso escrito de los autores de PadelTracker100 (2026-12-14)

Los autores de PadelTracker100 respondieron por correo al usuario el 2026-12-14 (el correo lo conserva el usuario; no se versiona). Resumen de lo que permiten, para este proyecto personal y no comercial de análisis automático de partidos de pádel:

- usar el dataset, incluidas las anotaciones de pelota;
- usar los vídeos correspondientes, **sujeto a los derechos de terceros que apliquen**, para evaluar detectores, reetiquetar a mano, desarrollar modelos y analizar rendimiento;
- condición: no redistribuir los vídeos ni los fotogramas originales sin los permisos correspondientes (coincide con la regla de este documento: sólo se versionan agregados);
- piden citar su paper y su dataset en cualquier publicación o resultado derivado, y les interesa ver los resultados agregados del proyecto.

No cubre: uso comercial ni el SaaS (hace falta otro permiso, y los derechos de emisión de TV son de terceros), ni redistribuir vídeos, fotogramas, recortes o etiquetas por fotograma derivadas de los vídeos. Los pesos entrenados o afinados con esos vídeos siguen siendo `research_only`: no se redistribuyen ni se usan en el producto (regla de T-140 y del resto de este documento); el permiso de «desarrollar modelos» no cambia eso.

Procedencia (trazable sin versionar el correo):

- Dataset al que se refiere: PadelTracker100, Zenodo `10.5281/zenodo.17020011` (Bada-Nerín, R. et al.), paper PMC12926558 (`DATASET_INVENTORY.md`).
- Remitente: uno de los autores del paper y del dataset; **nombre pendiente de que lo anote el usuario** (no consta en el repo).
- Asunto o identificador del hilo y sha256 del `.eml` que guarda el usuario: **pendientes de que los aporte el usuario**. No se versionan direcciones de correo.
- Obligación de citar: pendiente de alta como tarea en el backlog (necesita su clave de Jira).

## Inventario

| Componente | Licencia verificada | Fuente | Puede formar parte del producto |
|---|---|---|---|
| padex | GPL-3.0 | LICENSE | Referencia; copia sólo si aceptamos GPL |
| padeltracker (+ `padel_ball_best.pt`) | Ninguna; pesos derivados de AGPL | árbol del repo | No |
| padel-cv-pipeline | Ninguna (badge MIT sin fichero) | árbol del repo | No |
| padel_analyzer | Ninguna | árbol del repo | No (pedir licencia: T-102) |
| ball_tracking_padel | MIT © 2023 Michele Calvanese | LICENSE | **Sí** (ajuste de trayectorias) |
| joao-padel_analytics | CC BY-NC-SA 4.0 | LICENSE | No |
| padelytics-ai-system, muneebsaddal-… | Ninguna + código idéntico (por hash) a un repo NC-SA | hashes git | No |
| yashsakhuja, shaylesh121, simrangupta, andresgilvicente | Ninguna | árbol del repo | No |
| WASB-SBDT | MIT © 2023 NTT Communications, salvo `models/unet2d*.py` (derivados de milesial/Pytorch-UNet, **GPL-3.0**) | LICENSE + cabeceras (T-105) | **Sí** el código MIT; no copiar `unet2d*`. **Pesos: sin licencia** (Google Drive, entrenados con vídeo de terceros): sólo fase personal |
| PadelVic | "Research only" | README | Sólo I+D |
| PadelTracker100 (etiquetas) | CC-BY-4.0 + permiso escrito de los autores (2026-12-14, ver arriba: «Permiso escrito de los autores de PadelTracker100») | API de Zenodo; correo de los autores | Sí, con atribución (las etiquetas; no los vídeos) |
| Decorte / Play Sports (T-103) | Ninguna declarada; derechos de Play Sports | README, repo y paper | No. Sólo investigación personal sin redistribuir; modelos `research_only`; producto sólo con permiso escrito (T-107). **Decidido en ADR-006** (T-153) |
| ultralytics 8.4.220 | AGPL-3.0 | PyPI | Fase personal sí (extra `gpu`, detrás de `Detector`); SaaS no sin Enterprise. **Decidido en ADR-006** (T-153, 2026-11-30); pesos afinados desde ella: `base_weights` AGPL-3.0, producción los rechaza |
| rfdetr 1.12.1 (N/S/M/L, Seg, Keypoint) | Apache-2.0 (código [C]); pesos Apache-2.0 sólo según el README [A] | LICENSE + README (T-105) | **Sí**, sin instalar `rfdetr_plus` |
| rfdetr[plus] (A/F/P/XL/2XL) | PML 1.0 | README | No |
| supervision 0.32.3 | MIT | PyPI | Sí |
| trackers 2.7.1 | Apache-2.0; partes adaptadas de OC-SORT, BoT-SORT, Deep-OC-SORT y TrackEval (MIT, sin sus textos) | LICENSE + cabeceras (T-105) | Sí, sin el extra `reid` |
| reid 0.1.0 (extra de trackers) | Apache-2.0 (código); encoder por defecto entrenado con MOT17 (**CC BY-NC-SA 3.0**) | README + catálogo (T-105) | **No** sus pesos por defecto |
| trackeval 1.0.dev1 (repo oficial JonathonLuiten/TrackEval fijado por SHA `12c8791b303e0a0b50f753af204249e622d0281a`, no el fork de PyPI `kovalp/TrackEval`) | MIT © 2020 Jonathon Luiten | LICENSE instalado + clasificador MIT + `direct_url.json` (T-136, 2026-12-21) | Sí, pero sólo como oráculo de tests en el extra `[bench]`: nunca en `[project.dependencies]` ni importado desde `src/` |
| ByteTrack | MIT | LICENSE | Sí |
| BoT-SORT | MIT | LICENSE | Sí |
| boxmot 26.0.0 | AGPL-3.0 | PyPI | No (SaaS) |
| opencv-python 5.1 | Apache-2.0 | PyPI | Sí |
| sahi 0.14.1 | MIT | PyPI | Sí |
| onnxruntime(-gpu) 1.32 | MIT | PyPI | Sí |
| torch 2.15 | BSD / Apache | PyPI | Sí |
| numba 0.68 + llvmlite 0.50 | BSD-2-Clause; llvmlite: BSD-2-Clause y Apache-2.0 con excepción LLVM | PyPI (`pip show`) | Sí (dependencia del núcleo desde T-028) |
| tensorrt 11.5 | Propietaria | PyPI | Uso sí; redistribución condicionada |
| mlflow 3.18 | Apache-2.0 | PyPI | Sí (herramienta interna) |
| cvzone 2.0 | MIT | PyPI | Sí (la librería; **no** el curso de pago) |
| CVAT | MIT | LICENSE | Sí (herramienta interna) |
| FFmpeg | LGPL-2.1+ (GPL con ciertos codecs) | conocido; **verificar el build concreto** | Sí, enlazando o como proceso aparte |
| CVZone, proyecto de pádel | Propietaria (Terms of Use de CV Academy): sólo visualización personal, no comercial y temporal (descargar y ver); prohíbe modificar, copiar, uso comercial, exhibición pública, descompilar, quitar avisos de copyright y transferir o replicar en otro servidor; la licencia termina si se incumple y obliga a destruir las copias | Terms of Use de CV Academy aportados por el usuario (T-101), leídos 2026-12-12; copia no versionada, sin URL ni versión registradas | **No** (ni código, ni pesos, ni vídeo; sólo ideas reimplementadas por nosotros). El zip del usuario, que está fuera del repo, sólo se usa para consulta personal en la máquina del usuario; no se ejecuta ni se sube a RunPod ni a ningún otro servidor |

## Implicaciones para la arquitectura

1. **Núcleo con licencia permisiva:** nuestro código + MIT/BSD/Apache. Los componentes AGPL (Ultralytics) quedan
   **detrás de una interfaz `Detector`**, para poder cambiarlos por RF-DETR sin tocar el resto. Ya es así en el
   diseño: `detection/` está aislado.
2. **Procedencia de pesos:** cada modelo entrenado se registra en MLflow con los datasets, sus licencias y el
   commit. Un modelo entrenado con PadelVic o con fotogramas de TV se marca `research_only` y el pipeline de
   producción lo rechaza (T-150; ficha `.card.json` y
   `padel.model_card.load_weights`, ver ADR-013 en `docs/architecture/DECISIONS.md`).
3. **Formatos seguros:** los pesos de terceros sólo se cargan en sandbox y se convierten a ONNX o safetensors
   antes de usarse fuera del sandbox. En producción `padel.model_card.load_weights` sólo acepta las extensiones
   <!-- safe-formats:begin -->`.onnx`, `.safetensors`<!-- safe-formats:end --> (sin distinguir mayúsculas; lista
   blanca `SAFE_WEIGHT_SUFFIXES`, un test exige que coincidan); cualquier otra (`.pt`, `.pth`, `.pkl`, `.bin`,
   `.ckpt` o sin extensión) se rechaza con la causa `unsafe_format` antes de leer el fichero (T-202, ADR-007).
4. Antes del SaaS: revisión legal (Ultralytics, Padex si se copia algo, origen de todos los datos y
   consentimientos).

## Licencias permitidas para datasets y pesos (T-203)

La lista la aplica `padel.model_card.load_weights` en modo producción (ADR-013) y falla cerrado: la licencia de cada
dataset de la ficha se compara tras normalizar (mayúsculas, espacios y `_` a `-`, sin espacios extremos; un texto no
ASCII nunca pasa). Hoy se aplica a los datasets; T-200 la reutilizará para los pesos base. La fuente de verdad es la
constante `ALLOWED_LICENSES` del código y un test del gate rápido (`tests/test_license_audit_sync.py`) exige que esta
lista coincida con ella. Cambiar la lista es cambiar ambos en el mismo commit, y ampliar lo permitido es decisión del
usuario (invariante «Licencias»).

<!-- allowed-licenses:begin -->
- `CC-BY-4.0` — datos con atribución.
- `CC0-1.0` — dominio público.
- `MIT`
- `Apache-2.0` — conservar NOTICE.
- `BSD-2-Clause`
- `BSD-3-Clause`
- `LicenseRef-padel-own` — grabaciones propias (ver abajo).
<!-- allowed-licenses:end -->

**`LicenseRef-padel-own`** es un identificador SPDX `LicenseRef-` propio (no una licencia pública) para los vídeos
que grabamos nosotros de nuestros partidos con el consentimiento de los jugadores, y sus etiquetas propias. Vale en la
fase personal; **no** cubre fotogramas de TV, PadelVic ni vídeos de terceros. Antes del SaaS hay que revisar los
consentimientos (Implicaciones, punto 4); si el usuario prefiere que los datos propios exijan decisión explícita, se
quita de la lista (código y documento).

**Qué no está:** NC, ShareAlike, «sólo investigación», AGPL, y licencia vacía o desconocida: se rechazan
(`dataset_license`; para pesos base, la causa que añada T-200).

## Gate automático (T-151)

`.venv/bin/python scripts/harness/license_gate.py` (necesita el extra `dev`; sin red) comprueba el cierre
transitivo de `[project.dependencies]` («producción») con `pip-licenses`, y mira `License-Expression` y los
clasificadores cuando el campo `License` está vacío, es `UNKNOWN` o es un texto largo. Cada término de la
licencia se clasifica por reglas en este orden: `agpl`, `nc`, `pml`, `unknown`, `gpl` (LGPL no cuenta), `permissive`
(MIT, BSD, Apache, ISC, PSF, Zlib, 0BSD, CC0, Unlicense, MPL-2.0, LGPL, LLVM-exception, HPND) y `unrecognized`. Con
`OR` vale el término más favorable; con `AND`/`WITH`, el peor. En producción sólo pasa `permissive` (falla cerrado:
una licencia no reconocida se añade al patrón o pide excepción). Los extras (`gpu`, `mlops`, `dev`, `e2e`, `bench`) sólo emiten
`AVISO`; Ultralytics sale con la nota de ADR-006 (aceptada en T-153: sólo fase personal). Código de salida: 0 bien, 1 paquete prohibido, 2
fallo de la herramienta.

Limitación: el cierre se evalúa con los marcadores del entorno actual (`marker.evaluate`, `license_gate.py`
líneas 196 y 237), así que no audita dependencias que sólo se instalan en otras plataformas o versiones de Python.

Excepciones: `research/inventory/license_exceptions.json`. Cada una exige `package`, `license` (debe coincidir con
la del paquete instalado), `reason` y `decided_by`; añadirla es **decisión humana**. Hoy no hay ninguna.

## Dependencias de desarrollo (T-257)

`pytest-xdist` (3.9.0 instalada; rango `>=3.6,<4`) entra en el extra `dev` para correr el gate de tests en paralelo
(ADR-024). Licencia MIT. Trae `execnet` (2.1.2, MIT) como única dependencia nueva (el resto, `pytest` y `pluggy`,
ya estaba). No es dependencia de ejecución: no entra en `[project.dependencies]` ni en la imagen de producción.
Revisión del 2026-12-13 con `.venv/bin/python scripts/harness/license_gate.py`: salida 0; `pytest-xdist` y
`execnet` salen `OK` (`extra:dev`, MIT) y el único aviso sigue siendo el de Ultralytics (ADR-006).

`pytest-timeout` (2.4.0 instalada; rango `>=2.3,<3`; T-304) entra en el extra `dev` como tope por test. Licencia MIT
(campo `License: MIT`, clasificador «OSI Approved :: MIT License» y `LICENSE` instalado). Sólo requiere
`pytest>=7`, ya presente: no trae paquetes nuevos. Fuera de `[project.dependencies]` y de la imagen de producción.
Revisión del 2026-12-27 con `license_gate.py`: salida 0, con un `AVISO` nuevo:

```
pytest-timeout | 2.4.0 | DFSG approved; MIT License | pip-licenses | extra:dev | AVISO
AVISO pytest-timeout DFSG approved; MIT License (unrecognized)
```

El aviso no refleja otra licencia: pip-licenses une los clasificadores con `;`, el gate lee `;` como `AND` y no
reconoce «DFSG approved», que no es una licencia sino la marca de las directrices de Debian.

## Dependencias de pruebas e2e (T-053)

Extra nuevo `e2e = ["playwright>=1.49,<2"]` para los tests de navegador del reproductor web del informe
(`tests/test_report_player_e2e.py`, `@pytest.mark.e2e`, fuera del gate). No entra en `[project.dependencies]` ni en
`dev`, y `license_gate.EXTRAS` lo lista.

| Componente | Versión | Licencia | Notas |
|---|---|---|---|
| `playwright` (Python) | 1.66.0 | Apache-2.0 | La rueda trae el driver de Playwright y un Node.js empaquetado (el driver y Node.js van con sus propias licencias permisivas en la rueda; sólo se usan en local para pruebas) |
| `greenlet` | 3.5.6 | MIT AND PSF-2.0 | Dependencia de `playwright` |
| Chromium (`playwright install chromium`) | 160.0.8195.19 | Mezcla de licencias de Chromium (BSD-3-Clause y licencias de terceros de Chromium) | Se descarga fuera del repo; sólo local, no se redistribuye ni se versiona |

Salida real de `.venv/bin/python scripts/harness/license_gate.py` (código de salida 0), líneas del extra:

```
greenlet | 3.5.6 | MIT AND PSF-2.0 | pip-licenses | extra:e2e | OK
playwright | 1.66.0 | Apache-2.0 | pip-licenses | extra:e2e | OK
AVISO ultralytics - (-) ADR-006 aceptada (T-153): AGPL sólo en la fase personal; fuera del SaaS salvo licencia Enterprise
```

El resto de la salida (producción: `llvmlite`, `numba`, `numpy`, `scipy`, todos `OK`; extras `gpu`/`mlops` «no
instalado»; extra `dev` `OK`) no cambia. Revisión de `license-auditor` del 2026-12-16: OK.
`playwright` 1.66.0 (Apache-2.0) y `greenlet` 3.5.6 (MIT AND PSF-2.0) confirmados en los metadatos; la rueda trae
Node.js (MIT) y el driver (Apache-2.0) con sus avisos; la salida de `license_gate.py` reproducida es real.

## Dependencias de benchmark (T-136)

Extra nuevo `bench = ["trackeval @ git+https://github.com/JonathonLuiten/TrackEval.git@<sha40>"]` (decisión del
usuario 2026-12-12, opción A) para comparar `padel.bench.tracking` con TrackEval. Es un oráculo de tests: queda fuera
de `[project.dependencies]`, de `dev` y de la imagen de producción, `src/` no lo importa y `license_gate.EXTRAS` lo
lista. Veredicto de `license-auditor` (2026-12-21): permitido, sólo en `[bench]`.

| Componente | Versión | Licencia | Notas |
|---|---|---|---|
| `trackeval` (repo oficial JonathonLuiten/TrackEval, commit `12c8791b303e0a0b50f753af204249e622d0281a`) | 1.0.dev1 | MIT © 2020 Jonathon Luiten | Campo `License` de los metadatos vacío; la licencia sale del `LICENSE` instalado y del clasificador MIT. Requiere sólo `numpy` y `scipy` (ya auditados): sin paquetes nuevos |

Los tests ponen y retiran en memoria `np.float = float` y `np.int = int` (numpy 2 los quitó); no se edita ni se copia
código de TrackEval. Si algún día se copia, hay que conservar el aviso de copyright. Procedencia: repositorio
oficial, commit fijado (`direct_url.json`: `commit_id` = `requested_revision`); no es el fork de PyPI
`kovalp/TrackEval`. Sin pesos ni datos. No es asesoría legal.

Línea real de `license_gate.py` en el CI del PR #230 (`test (3.11)` y `test (3.13)`):

```
trackeval | 1.0.dev1 | MIT License | pip-licenses | extra:bench | OK
```
