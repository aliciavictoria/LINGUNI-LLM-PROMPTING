# Resolución de problemas de la Olimpiada Lingüística mediante LLMs

Código del Trabajo de Fin de Grado (TFG) en Ingeniería Informática.  
**Autora:** Alicja Wiktoria Hyska  
**Universidad de Alicante**, Escuela Politécnica Superior — 2025–2026

---

## Descripción

Este proyecto evalúa la capacidad de los modelos de lenguaje de gran escala (LLMs) para resolver puzzles de la Olimpiada Lingüística Internacional (IOL) usando razonamiento inductivo a partir de los ejemplos del enunciado, sin conocimiento previo de la lengua.

Se implementan y comparan seis estrategias de prompting (M0–M5) sobre algunos puzzles de traducción del benchmark Linguini, con tres modelos: Llama-3.1-8B, Llama-3.3-70B y GPT-OSS-120B.

---

## Archivos

| Archivo | Descripción |
|---|---|
| `experiment_runner.py` | Motor principal: construye los prompts para cada metodología (M0–M5), hace las llamadas a la API y guarda las respuestas en `raw_logs/` |
| `rescore_from_raw.py` | Lee los logs crudos y recalcula las métricas (chrF++, BLEU, TER) en caso de hacer algún cambio en la extracción, sin volver a llamar a la API |

---

## Requisitos

- Python 3.10 o superior

```bash
pip install sacrebleu requests
```

---

## Obtener el dataset

Los puzzles de Linguini **no se incluyen** en este repositorio para evitar la fuga de datos.

El benchmark está disponible en:  
**https://github.com/facebookresearch/linguini/tree/main**

Los puzzles están en un solo archivo formato JSON dentro del compimido `dataset.zip`. Una vez descargado, se debe acceder a los problemas (el zip contiene una contraseña que está puesta en el README del repsitorio), y extraer los puzzles que se quieren evaluar, todos en documentos JSON separados (nombre: linguini_IdDelPuzzle). A continuación, hay que copiarlos a una carpeta `puzzles/` en el directorio de este proyecto.

### Puzzles usados en el proyecto

Para el experimento principal (dirección lengua → inglés) se seleccionaron 11 puzzles de 10 familias lingüísticas distintas:

| ID | Lengua | Familia |
|---|---|---|
| `linguini_012018020100` | Hakhun | Sino-tibetana |
| `linguini_012022030100` | Ngemba | Niger-Congo |
| `linguini_012019010100` | Yonggom | Trans-Nueva Guinea |
| `linguini_012015040100` | Warlpiri | Pama-Nyungan |
| `linguini_012023020100` | Apurinã | Arawakan |
| `linguini_012023030100` | Coastal Marind | Anim |
| `linguini_012012010200` | Dyirbal | Pama-Nyungan |
| `linguini_012016030100` | Kunuz Nubian | Nilo-Sahariana |
| `linguini_012008050100` | Inuktitut | Eskaleut |
| `linguini_012005010100` | Tzeltal | Maya |
| `linguini_012006010100` | Lakota | Siouan |

Para los experimentos complementarios (dirección inglés → lengua):

| ID | Lengua |
|---|---|
| `linguini_012018020200` | Hakhun EN→ |
| `linguini_012019010200` | Yonggom EN→ |
| `linguini_012022030200` | N\|uuki EN→ |

La estructura de carpetas debe quedar así:

```
puzzles/
├── linguini_012018020100.json
├── linguini_012022030100.json
└── ...
```

---

## Configurar las claves de API

Los modelos se acceden a través de APIs externas. Exporta las claves antes de ejecutar:

```bash
export GROQ_API_KEY="tu_clave"        # Llama-3.1-8B y Llama-3.3-70B
export SAMBANOVA_API_KEY="tu_clave"   # Llama-3.3-70B (para más cuota, ya que este modelo tienen el número de tokens diarios muy reducido)
export OPENROUTER_API_KEY="tu_clave"  # GPT-OSS-120B
```

Dónde conseguirlas (acceso gratuito):
- Groq: https://console.groq.com
- SambaNova: https://sambanova.ai
- OpenRouter: https://openrouter.ai

---

## Uso

### 1. Ejecutar un experimento

```python
import os
import experiment_runner as runner

runner.run_experiment(
    puzzle_path      = "puzzles/linguini_012018020100.json",
    model_key        = "gpt-oss-120b-openrouter",
    api_keys         = {
        "groq":       os.getenv("GROQ_API_KEY", ""),
        "sambanova":  os.getenv("SAMBANOVA_API_KEY", ""),
        "openrouter": os.getenv("OPENROUTER_API_KEY", ""),
    },
    strategies       = (0, 1, 2, 3, 4, 5),  # M0 a M5
    output_dir       = "results",
    human_resolution = runner.HUMAN_RESOLUTION_HAKHUN,
)
```

Los modelos disponibles son:

| model_key | API key necesaria |
|---|---|
| `llama-3.1-8b-groq` | `GROQ_API_KEY` |
| `llama-3.3-70b-groq` | `GROQ_API_KEY` |
| `llama-3.3-70b-sambanova` | `SAMBANOVA_API_KEY` |
| `gpt-oss-120b-openrouter` | `OPENROUTER_API_KEY` |

> **Nota:** Hakhun es el puzzle cuyo razonamiento humano se usa en M4. Para ese puzzle hay que pasar `human_resolution=""` para evitar data leakage. El script principal ya lo gestiona automáticamente.

Las respuestas del modelo se guardan en `raw_logs/` antes de procesarlas. Si la ejecución se interrumpe, se puede retomar — el runner detecta qué estrategias ya están completadas.

### 2. Calcular métricas

```bash
python3 rescore_from_raw.py \
    raw_logs/linguini_012018020100_gpt-oss-120b-openrouter.jsonl \
    --puzzle puzzles/linguini_012018020100.json \
    --out results/
```

También se puede procesar todos los logs de un modelo de golpe:

```bash
for f in raw_logs/linguini_*_gpt*.jsonl; do
    pid=$(basename "$f" | grep -oE 'linguini_[0-9]+')
    python3 rescore_from_raw.py "$f" \
        --puzzle "puzzles/${pid}.json" \
        --out results/
done
```

---

## Normalización de métricas

Algunos puzzles incluyen marcadores de número gramatical (`(sg)`, `(pl)`) en las referencias que son anotaciones del dataset, no inglés natural. La función `normalizar_referencia()` de `experiment_runner.py` los elimina de hipótesis y referencias antes de calcular chrF++. Esta normalización se aplica automáticamente al usar `rescore_from_raw.py`.

---

## Reproducibilidad

Los experimentos usan temperatura 0 por defecto. Los modelos accedidos por API pueden actualizarse con el tiempo, así que los resultados pueden variar ligeramente respecto a los de la memoria.

Todas las respuestas quedan guardadas en `raw_logs/*.jsonl` antes de cualquier procesamiento. Esto permite recalcular las métricas con `rescore_from_raw.py` sin repetir las llamadas a la API.
