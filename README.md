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
| `--min-frames` | 2 | fotogramas seguros necesarios para etiquetar el video |
| `--vision` | apagado | manda los fotogramas dudosos al modelo de visión |
| `--vision-model` | `qwen3-vl:8b` | modelo de Ollama |
| `--vision-empty` | apagado | manda también los fotogramas donde YOLO no vio nada |

## Cascada con modelo de visión

Requiere Ollama corriendo (`ollama-up`) y el modelo descargado
(`ollama pull qwen3-vl:8b`). Un fotograma es dudoso si alguna etiqueta tiene
confianza entre `--low` y `--high`. En esos fotogramas manda lo que diga el
modelo de visión: lo que ve cuenta como confirmado y lo que no ve se descarta.
Puede nombrar animales que YOLO no conoce (por ejemplo `squirrel`).

```bash
uv run video-recognition ~/Videos/carpeta --vision -o results/salida.json
```

Cuesta unos 2–5 s por fotograma consultado, frente a milisegundos de YOLO.

## Salida

Por video: `categories` (`person`, `animal`), `labels` (clase YOLO con
fotogramas seguros, confianza máxima y primer segundo visto),
`candidates` (vistas pero con pocos fotogramas seguros) y
`doubtful_frames_s` (fotogramas con confianza entre `--low` y `--high`) y
`vision_checks` (qué respondió el modelo de visión en cada fotograma
consultado). En `labels`, `vision_frames` dice cuántos fotogramas confirmó
el modelo de visión.

## Próximos pasos

- Calibrar `--high`/`--low`/`--min-frames` con videos reales etiquetados a mano.
- Comparar `qwen3-vl`, `gemma3` y `llama3.2-vision` en los casos dudosos.
- Opción para mover/copiar videos a carpetas por etiqueta.
