# video-recognition

Detecta personas y animales en videos locales con YOLO (100 % local).

Flujo: extraer un fotograma cada N segundos (OpenCV) → YOLO11 en cada
fotograma → agregar por video → JSON con las etiquetas.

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

## Salida

Por video: `categories` (`person`, `animal`), `labels` (clase YOLO con
fotogramas seguros, confianza máxima y primer segundo visto),
`candidates` (vistas pero con pocos fotogramas seguros) y
`doubtful_frames_s` (fotogramas con confianza entre `--low` y `--high`:
los que revisaría un modelo de visión en la cascada).

## Próximos pasos

- Calibrar `--high`/`--low`/`--min-frames` con videos reales etiquetados a mano.
- Cascada: mandar `doubtful_frames_s` a un modelo de visión vía Ollama.
- Opción para mover/copiar videos a carpetas por etiqueta.
