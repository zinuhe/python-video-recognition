# video-recognition

Detecta personas y animales en videos locales con YOLO (100 % local).

Flujo: extraer un fotograma cada N segundos (OpenCV) → YOLO11 en cada
fotograma → (opcional) los fotogramas dudosos van a un modelo de visión en
Ollama → agregar por video → JSON con las etiquetas.

## Uso

```bash
uv sync
uv run video-recognition ~/Videos/carpeta -o results/salida.json
```

La primera ejecución descarga los pesos `yolo11n.pt` (~5 MB). En Apple
Silicon usa `mps` automáticamente.

Opciones principales:

| Opción | Por defecto | Qué hace |
|---|---|---|
| `--every` | 1.0 | segundos entre fotogramas muestreados |
| `--model` | `yolo11n.pt` | pesos de YOLO (`yolo11s/m/l/x.pt` son más precisos y lentos) |
| `--low` | 0.3 | se ignoran detecciones por debajo |
| `--high` | 0.7 | confianza que cuenta como segura |
| `--min-seconds` | 5 | segundos seguidos que el sujeto debe verse claramente |
| `--max-gap` | 2 | segundos sin verlo que se toleran dentro de esa racha |
| `--vision` | apagado | manda los fotogramas dudosos al modelo de visión |
| `--vision-model` | `qwen3-vl:8b-instruct` | modelo de Ollama |
| `--vision-timeout` | 120 | segundos máximos de espera por fotograma |
| `--vision-empty` | apagado | manda también los fotogramas donde YOLO no vio nada |

## Cascada con modelo de visión

Requiere Ollama corriendo (`ollama-up`) y el modelo descargado
(`ollama pull qwen3-vl:8b-instruct`). Usa la variante **instruct**: la normal
(`qwen3-vl:8b`) es la variante "thinking", razona ~2.600 caracteres por
fotograma aunque se le pida que no, y tarda 3–5 veces más. Un fotograma es dudoso si alguna etiqueta tiene
confianza entre `--low` y `--high`. En esos fotogramas manda lo que diga el
modelo de visión: lo que ve cuenta como confirmado y lo que no ve se descarta.
Puede nombrar animales que YOLO no conoce (por ejemplo `squirrel`).

```bash
uv run video-recognition ~/Videos/carpeta --vision -o results/salida.json
```

Cuesta segundos por fotograma consultado, frente a milisegundos de YOLO
(`qwen3-vl:8b` thinking: 7–14 s).

Si Ollama no contesta en `--vision-timeout`, ese fotograma queda sin
revisar. Con 3 fallos seguidos el programa se detiene, conserva los videos ya
procesados y termina con código 2.

## Regla: lista white o descartado

Un video va a **white** si una persona o un animal se ve **claramente** durante
al menos `--min-seconds` (5) **seguidos**. La racha cuenta por categoría
(persona o animal), no por especie: una misma ardilla puede ser "bird" para
YOLO en un fotograma y "squirrel" para el modelo de visión en el siguiente.
Una persona y un animal no se suman. Claramente significa YOLO con
confianza ≥ `--high`, o el modelo de visión confirmándolo en un fotograma
dudoso; lo que solo se ve dudoso nunca cuenta. Huecos de hasta `--max-gap` (2)
segundos sin verlo no cortan la racha (alguien que pasa detrás de un árbol).
Todo lo demás va a **discarded**.

## Salida

Un JSON con `settings` (los umbrales usados), `complete` / `stopped` (si se
procesaron todos los videos o por qué se detuvo), `white`, `discarded` y
`errors` (videos que no se pudieron leer). Con `-o` se reescribe después de
cada video, así que una interrupción pierde como mucho el video en curso. Por video: `categories` (las que cumplieron la
regla), `category_runs` (racha más larga de cada categoría y dónde empieza),
`labels` (especies de las categorías presentes: fotogramas confirmados, su
propia racha, confianza máxima de YOLO y cuántos confirmó el modelo de
visión), `candidates` (todo lo demás que se vio),
`doubtful_frames_s` y `vision_checks` (qué respondió el modelo de visión).

## Próximos pasos

- Calibrar `--high`/`--low` con videos reales etiquetados a mano.
- Comparar `qwen3-vl`, `gemma3` y `llama3.2-vision` en los casos dudosos.
- Opción para mover/copiar videos a carpetas por etiqueta.
