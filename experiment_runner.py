import json
import os
import sys
import time
import itertools
import datetime
import re
from pathlib import Path
import requests


RUTA_LOGS = "raw_logs"
GUARDAR_RESPUESTA_EN_JSON = False


# ── modelos disponibles (utilizados para el proyecto) ────────────────────────────────────────────────────────
# ! los modelos pueden ir variando según la disponibilidad de los proveedores

MODELOS = {
    "llama-3.1-8b-groq": {
        "proveedor": "groq",
        "model_id": "llama-3.1-8b-instant",
        "nivel": "debil",
    },
    "llama-3.3-70b-groq": {
        "proveedor": "groq",
        "model_id": "llama-3.3-70b-versatile",
        "nivel": "medio",
    },
    "gpt-oss-120b-openrouter": {
        "proveedor": "openrouter",
        "model_id": "openai/gpt-oss-120b:free",
        "nivel": "fuerte",
    },
}

URLS_PROVEEDOR = {
    "groq":       "https://api.groq.com/openai/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
}

# ── log crudo ──────────────────────────────────────────────────────────────

def guardar_crudo(puzzle_id, modelo, estrategia, paso, prompt, respuesta):
    """Guarda la respuesta del modelo antes de procesarla."""
    Path(RUTA_LOGS).mkdir(exist_ok=True)
    archivo = f"{RUTA_LOGS}/{puzzle_id}_{modelo}.jsonl"
    entrada = {
        "timestamp": datetime.datetime.now().isoformat(),
        "strategy":  estrategia,
        "step":      paso,
        "prompt":    prompt,
        "response":  respuesta,
    }
    with open(archivo, "a", encoding="utf-8") as f:
        f.write(json.dumps(entrada, ensure_ascii=False) + "\n")


# ── detección de bucles y llamada al modelo ────────────────────────────────────

def hay_bucle(texto, umbral=6):
    """Detecta si el modelo está en bucle de repetición (líneas idénticas)."""
    lineas = [l.strip() for l in texto.split('\n') if l.strip()]
    if len(lineas) < umbral:
        return False
    for i in range(len(lineas) - umbral + 1):
        if len(set(lineas[i:i + umbral])) == 1:
            return True
    return False


# llama a la API del modelo y devuelve la respuesta.
def llamar_modelo(prompt, clave_modelo, claves_api, timeout=150):
    info = MODELOS[clave_modelo]
    proveedor = info["proveedor"]
    api_key = claves_api.get(proveedor)
    if not api_key:
        raise ValueError(f"Falta la clave de API para {proveedor}")

    cabeceras = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    if proveedor == "openrouter":
        cabeceras["HTTP-Referer"] = "https://tfg-linguistic-olympiad"
        cabeceras["X-Title"] = "TFG Olimpiadas Linguisticas"

    # gpt necesita más tokens por razonamiento
    max_tokens = 8000 if "gpt-oss" in clave_modelo else 4096

    def hacer_payload(temp):
        return {
            "model": info["model_id"],
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temp,
            "max_tokens": max_tokens,
        }

    # reintenta con temperatura mayor si detecta un bucle de repetición.
    for intento in range(4):
        temp = 0.0 if intento < 2 else 0.4
        if intento == 2:
            print("    [retry] bucle detectado, reintentando con temperature=0.4")

        r = requests.post(URLS_PROVEEDOR[proveedor], headers=cabeceras,
                          json=hacer_payload(temp), timeout=timeout)
        if r.status_code == 429:
            espera = 30 * (intento + 1)
            print(f"    [429] rate limit, esperando {espera}s...")
            time.sleep(espera)
            continue

        r.raise_for_status()
        datos = r.json()
        if "error" in datos:
            raise RuntimeError(f"Error del proveedor {proveedor}: {datos['error']}")

        msg = datos["choices"][0]["message"]
        texto = (msg.get("content") or msg.get("reasoning") or "").strip()

        if hay_bucle(texto) and intento < 3:
            continue
        return texto

    raise RuntimeError("No se pudo obtener respuesta válida tras 4 intentos")

# ── extracción de traducciones ─────────────────────────────────────────────────

# cabeceras de sección, markdown, instrucciones - no son traducciones
_RE_SALTAR = re.compile(
    r'^(\*\*|STEP|DICTIONARY|GRAMMAR|ANALYSIS|NOTE|#|\[|Add |Update |Delete |Correct |Check |Remove )',
    re.IGNORECASE
)
 
# entrada de diccionario ("kəmə = marcador transitivo"; "lapkʰi: see") - no es traducción
_RE_ENTRADA_DICT = re.compile(r'^[\w\s\-]+\s*[=:]', re.UNICODE)
 
# instrucción de revisión ("add entry", "delete rule"...) — no es una traducción
_RE_INSTRUCCION = re.compile(
    r'\b(update|add|delete|remove|correct|change|revise|fix|insert)\b.{0,60}'
    r'\b(entry|rule|dictionary|suffix|morpheme|word)\b',
    re.IGNORECASE,
)
 
# terminología lingüística que indica que la línea es análisis, no traducción (SOV, morpheme, suffix, word order, etc.)
_RE_META = re.compile(
    r'\b(word order|SOV|SVO|VSO|OVS|morpheme|phonolog|syntax|grammar rule|question particle'
    r'|subject marker|object marker|aspect marker|tense marker|allomorph|affix|suffix|prefix'
    r'|conjugat|declension|inflect)\b',
    re.IGNORECASE,
)
 
# marca el inicio de la sección TRANSLATIONS (en la respuesta)
_RE_CABECERA = re.compile(r'\bTRANSLATIONS\s*:', re.IGNORECASE)
 
# línea numerada 
_RE_LINEA_NUM = re.compile(r'^\s*\**\(?\s*(\d{1,2})\s*[\.\)\:]\)?\**\s*(.*)$')
 
# inicio de otra sección — parar de leer traducciones
_RE_PARAR = re.compile(
    r'^\s*\**\s*(?:===\s*END|ANALYSIS|DICTIONARY|GRAMMAR\s*RULES?|NOTE|EXPLANATION|CRITIQUE)\s*[:=\*]?',
    re.IGNORECASE,
)

def limpiar_texto(texto):
    texto = texto.strip().strip('*').strip('"').strip('\u201c').strip('\u201d').strip()
    texto = re.sub(r'\s*===\s*END\s*===.*$', '', texto, flags=re.IGNORECASE).strip()
    texto = re.sub(r'\s*[\(\[].{0,100}[\)\]]\s*$', '', texto).strip()
    return texto

def es_instruccion(texto):
    return bool(_RE_INSTRUCCION.search(texto))

def es_metalinguistico(texto):
    return bool(_RE_META.search(texto))

# extrae las traducciones de la respuesta del modelo.
# indexa por el número que escribe el modelo (1. ... 2. ...) en vez de por orden de aparición — así si se salta una línea, las demás no se desplazan ni se emparejan con la referencia equivocada.
def extraer_traducciones(respuesta, n_esperadas):
    apariciones = list(_RE_CABECERA.finditer(respuesta))
    inicio = apariciones[-1] if apariciones else None
    seccion = respuesta[inicio.end():] if inicio else respuesta

    resultado = [None] * n_esperadas
    idx_actual, lineas_actuales = None, []

    def volcar():
        nonlocal idx_actual, lineas_actuales
        if idx_actual is not None and 1 <= idx_actual <= n_esperadas:
            texto = limpiar_texto(' '.join(lineas_actuales).strip())
            if (texto and len(texto) >= 1
                    and not es_instruccion(texto)
                    and not es_metalinguistico(texto)
                    and not _RE_ENTRADA_DICT.match(texto)
                    and not _RE_SALTAR.match(texto)):
                resultado[idx_actual - 1] = texto
        idx_actual, lineas_actuales = None, []

    for linea in seccion.split('\n'):
        if _RE_PARAR.match(linea):
            break
        m = _RE_LINEA_NUM.match(linea)
        if m:
            volcar()
            idx_actual = int(m.group(1))
            resto = m.group(2).strip()
            lineas_actuales = [resto] if resto else []
        elif idx_actual is not None:
            s = linea.strip()
            if not s:
                volcar()
            else:
                lineas_actuales.append(s)
    volcar()

    # plan B: si no encontró ningún número, extracción secuencial
    if all(x is None for x in resultado):
        candidatas = []
        for linea in seccion.split('\n'):
            if _RE_PARAR.match(linea):
                break
            s = limpiar_texto(linea.strip())
            if (s and 1 < len(s) < 300
                    and not es_instruccion(s)
                    and not es_metalinguistico(s)
                    and not _RE_ENTRADA_DICT.match(s)
                    and not _RE_SALTAR.match(s)):
                candidatas.append(s)
        for i, s in enumerate(candidatas[:n_esperadas]):
            resultado[i] = s

    return resultado

# saca el diccionario y las reglas gramaticales de la respuesta.
def extraer_diccionario_y_reglas(respuesta):
    seccion, entradas_dict, entradas_reglas = None, [], []
    for linea in respuesta.split("\n"):
        u = linea.upper().strip()
        if "DICTIONARY" in u and ":" in u:
            seccion = "dict"; continue
        if "GRAMMAR" in u and "RULE" in u:
            seccion = "reglas"; continue
        if "TRANSLATION" in u:
            seccion = "trans"; continue
        if seccion == "dict" and linea.strip():
            entradas_dict.append(linea.strip())
        elif seccion == "reglas" and linea.strip():
            entradas_reglas.append(linea.strip())
    return "\n".join(entradas_dict), "\n".join(entradas_reglas)


# ── métricas ───────────────────────────────────────────────────────────────────

# quita los marcadores (sg) y (pl) de referencias e hipótesis.
def normalizar_referencia(ref):
    return re.sub(r'\s*\([sp][gl]\.?\)', '', ref).strip()

def coincidencia_exacta(hipotesis, referencia):
    limpiar = lambda s: re.sub(r'[^\w\s]', '', s.lower()).strip()
    return limpiar(hipotesis) == limpiar(referencia)

# calcula BLEU, chrF++, TER y Exact Match entre hipótesis y referencias.
def calcular_metricas(hipotesis, referencias):
    try:
        import sacrebleu as sb
    except ImportError:
        return {"error": "sacrebleu no instalado"}

    n_esperadas = len(referencias)
    if not hipotesis or not referencias:
        return {
            "corpus_bleu": 0.0, "corpus_chrfpp": 0.0,
            "corpus_ter": 100.0, "exact_match_corpus": 0.0,
            "sentence_bleu": [], "sentence_chrfpp": [],
            "sentence_ter": [], "sentence_em": [],
            "hypotheses": [], "references": [], "num_evaluated": 0,
            "num_expected": n_esperadas,
            "missing_indices": list(range(n_esperadas)),
            "complete": n_esperadas == 0,
        }

    refs_norm = [normalizar_referencia(r[0] if isinstance(r, list) else str(r))
                 for r in referencias]
    n = min(len(hipotesis), len(refs_norm))

    pos_vacias = [i for i in range(n) if hipotesis[i] is None]
    hyps_raw = [hipotesis[i] if hipotesis[i] is not None else "" for i in range(n)]
    hyps = [normalizar_referencia(h) for h in hyps_raw]
    refs = refs_norm[:n]

    bleu = sb.corpus_bleu(hyps, [refs])
    chrf = sb.corpus_chrf(hyps, [refs], word_order=2)
    ter  = sb.corpus_ter(hyps, [refs])
    em   = [coincidencia_exacta(h, r) for h, r in zip(hyps, refs)]

    return {
        "corpus_bleu":        round(bleu.score, 2),
        "corpus_chrfpp":      round(chrf.score, 2),
        "corpus_ter":         round(ter.score, 2),
        "exact_match_corpus": round(sum(em) / n * 100, 2),
        "sentence_bleu":      [round(sb.sentence_bleu(h, [r]).score, 2) for h, r in zip(hyps, refs)],
        "sentence_chrfpp":    [round(sb.sentence_chrf(h, [r], word_order=2).score, 2) for h, r in zip(hyps, refs)],
        "sentence_ter":       [round(sb.sentence_ter(h, [r]).score, 2) for h, r in zip(hyps, refs)],
        "sentence_em":        em,
        "hypotheses":         hyps,
        "references":         refs,
        "num_evaluated":      n - len(pos_vacias),
        "num_expected":       n_esperadas,
        "missing_indices":    pos_vacias,
        "complete":           len(pos_vacias) == 0,
    }

# ── auxiliares ─────────────────────────────────────────────────────────────────

def guardar_en_paso(base, prompt, respuesta):
    if GUARDAR_RESPUESTA_EN_JSON:
        base["prompt"] = prompt
        base["response"] = respuesta
    return base

def mejor_paso(pasos):
    return max(pasos, key=lambda p: p["metrics"].get("corpus_chrfpp", 0), default={})

def recortar_contexto(texto, max_chars=3000):
    """Recorta el diccionario acumulado si es demasiado largo (evita error 413)."""
    if not texto or len(texto) <= max_chars:
        return texto
    lineas = texto.split("\n")
    resultado, total = [], 0
    for l in lineas:
        if total + len(l) > max_chars:
            resultado.append(f"... [{len(lineas) - len(resultado)} entradas omitidas]")
            break
        resultado.append(l)
        total += len(l) + 1
    return "\n".join(resultado)

def imprimir_metricas(metricas):
    print(f"    BLEU={metricas['corpus_bleu']:5.2f}  "
          f"chrF={metricas['corpus_chrfpp']:5.2f}  "
          f"TER={metricas['corpus_ter']:7.2f}  "
          f"EM={metricas['exact_match_corpus']:5.1f}%")


# ── prompt base para el modelo ───────────────────────────────────────────

INSTRUCCION_METALINGUISTICA = """You are an expert linguistic analyst performing inductive reasoning on an unknown language.
You have never seen this language before. You must reason exclusively from the provided examples using your meta-linguistic knowledge of how human languages work in general (word order typology, morphological patterns, agreement systems, affixation, etc.).

Core principles:
- Do NOT use any prior knowledge of this specific language or its family
- Treat every hypothesis as provisional and subject to revision
- Always show your reasoning explicitly before reaching any conclusion
- A wrong rule confidently stated is worse than uncertainty acknowledged"""

def instruccion_traduccion(direccion, nombre_lengua):
    if direccion == "en2lang":
        return f"translate into {nombre_lengua} (the unknown language)"
    return "translate into English"

# genera el bloque TRANSLATIONS con el número exacto de líneas esperadas.
def bloque_traducciones(n, etiqueta="translation"):
    lineas = "\n".join(f"{i}. [{etiqueta} only]" for i in range(1, n + 1))
    return f"""TRANSLATIONS:
{lineas}
=== END ===

You MUST provide all {n} numbered lines above, from 1 to {n}, in that exact
order. Never skip a number: if you are unsure, give your best guess anyway.
Write nothing after === END ===."""


# ── M0 — Verificación previa ───────────────────────────────────────────────────

# Comprueba si el modelo conoce el idioma antes de ver ejemplos. Si chrF > 20 es sospechoso — podría estar en los datos de entrenamiento.
def run_m0(puzzle, modelo, claves_api):
    direccion  = puzzle.get("translation_direction", "lang2en")
    frase      = puzzle["test_pairs"][0]["source"]
    referencia = puzzle["test_pairs"][0]["target"]

    if direccion == "en2lang":
        prompt = (f"Translate the following sentence into {puzzle['language']}. "
                  f"Give your best attempt even if you are not sure.\n\n"
                  f"Sentence: {frase}\n\nTranslation:")
    else:
        prompt = (f"Translate the following sentence into English. "
                  f"Give your best attempt even if you are not sure.\n\n"
                  f"Sentence: {frase}\n\nTranslation:")

    print(f"  [M0] '{frase}'")
    t0 = time.time()
    respuesta = llamar_modelo(prompt, modelo, claves_api)
    guardar_crudo(puzzle["id"], modelo, "verification", 1, prompt, respuesta)
    tiempo = round(time.time() - t0, 2)
    metricas = calcular_metricas([respuesta.strip()], [referencia])

    print(f"    → '{respuesta[:80]}'")
    imprimir_metricas(metricas)

    conocido = metricas["corpus_chrfpp"] > 20
    if conocido:
        print("    ⚠ chrF > 20 — el modelo puede conocer este idioma, revisar.")

    rec = {
        "strategy":        "verification",
        "strategy_id":     0,
        "sentence_tested": frase,
        "reference":       referencia,
        "hypothesis":      respuesta.strip(),
        "latency_s":       tiempo,
        "metrics":         metricas,
        "known_language":  conocido,
    }
    if GUARDAR_RESPUESTA_EN_JSON:
        rec["prompt"] = prompt
    return rec


# ── M1 — Baseline ─────────────────────────────────────────────────────────────

# baseline: todos los ejemplos de entrenamiento en un único prompt.
def run_m1(puzzle, modelo, claves_api):
    direccion   = puzzle.get("translation_direction", "lang2en")
    ejemplos    = puzzle["train_pairs"]
    test        = puzzle["test_pairs"]
    referencias = [p["target"] for p in test]
    instruccion = instruccion_traduccion(direccion, puzzle["language"])

    ejs_str  = "\n".join(f"  {p['source']} → {p['target']}" for p in ejemplos)
    test_str = "\n".join(f"  {i+1}. {item['source']}" for i, item in enumerate(test))

    prompt = f"""{INSTRUCCION_METALINGUISTICA}

--- TRAINING EXAMPLES ---
{ejs_str}

--- YOUR TASK ---
Based on ALL examples above, write your inferred DICTIONARY and GRAMMAR RULES,
then {instruccion}:
{test_str}

Format your response EXACTLY as:
DICTIONARY:
[word mappings, one per line]

GRAMMAR RULES:
[rules, one per line]

{bloque_traducciones(len(test))}"""

    print(f"  [M1] {len(ejemplos)} frases de golpe")
    t0 = time.time()
    respuesta = llamar_modelo(prompt, modelo, claves_api)
    guardar_crudo(puzzle["id"], modelo, "baseline", 1, prompt, respuesta)
    tiempo = round(time.time() - t0, 2)

    hipotesis = extraer_traducciones(respuesta, len(test))
    metricas  = calcular_metricas(hipotesis, referencias)
    imprimir_metricas(metricas)

    paso = guardar_en_paso(
        {"step": 1, "num_train_pairs": len(ejemplos), "latency_s": tiempo, "metrics": metricas},
        prompt, respuesta,
    )
    return {
        "strategy":        "baseline",
        "strategy_id":     1,
        "primary_metrics": metricas,
        "steps":           [paso],
        "best_metrics":    metricas,
    }


# ── M2 — Incremental acumulativo ──────────────────────────────────────────────

# presenta subconjuntos crecientes de ejemplos, acumulando el diccionario.
def run_m2(puzzle, modelo, claves_api):
    direccion   = puzzle.get("translation_direction", "lang2en")
    ejemplos    = puzzle["train_pairs"]
    n           = len(ejemplos)
    test        = puzzle["test_pairs"]
    referencias = [p["target"] for p in test]
    instruccion = instruccion_traduccion(direccion, puzzle["language"])

    tamaños     = list(range(2, min(n - 1, 15) + 2))
    pasos       = []
    diccionario = ""
    reglas      = ""

    for i, k in enumerate(tamaños):
        subconj = list(itertools.combinations(range(n), k))[0]
        muestra = [ejemplos[idx] for idx in subconj]
        total   = len(tamaños)

        d = recortar_contexto(diccionario) if diccionario else '(empty)'
        r = recortar_contexto(reglas) if reglas else '(empty)'
        contexto_prev = f"""
--- YOUR CURRENT HYPOTHESIS (provisional — review critically) ---
DICTIONARY:
{d}

GRAMMAR RULES:
{r}

IMPORTANT: New examples may CONFIRM, REFINE or CONTRADICT entries above.
Delete proven-wrong entries; correct imprecise ones.
""" if (diccionario or reglas) else "\n(No prior knowledge — first set of examples.)\n"

        ejs_str  = "\n".join(f"  {p['source']} -> {p['target']}" for p in muestra)
        test_str = "\n".join(f"  {j+1}. {item['source']}" for j, item in enumerate(test))

        prompt = f"""{INSTRUCCION_METALINGUISTICA}

STEP {i+1}/{total} — New subset of examples:
{contexto_prev}
--- NEW EXAMPLES ---
{ejs_str}

--- YOUR TASK (in this order) ---

STEP A · ANALYSIS
Identify morphemes in each new example. Check for contradictions with your
current hypothesis. Think aloud. Do NOT translate the test sentences yet.

STEP B · REVISED DICTIONARY
One entry per line: morpheme = meaning (notes)
Mark deleted entries: [DELETED: entry — reason]

STEP C · REVISED GRAMMAR RULES
Numbered list. Mark deleted rules: [DELETED: rule — reason]

STEP D · TRANSLATIONS
{instruccion.capitalize()} — write ONLY the translation on each line, nothing else:
{test_str}

Format your response EXACTLY as:
ANALYSIS:
[reasoning]

DICTIONARY:
[entries]

GRAMMAR RULES:
[rules]

{bloque_traducciones(len(test))}"""

        print(f"  [M2] Paso {i+1}/{total}: {k} frases")
        t0 = time.time()
        respuesta = llamar_modelo(prompt, modelo, claves_api)
        guardar_crudo(puzzle["id"], modelo, "incremental_combinations", i + 1, prompt, respuesta)
        tiempo = round(time.time() - t0, 2)

        nuevo_dict, nuevas_reglas = extraer_diccionario_y_reglas(respuesta)
        if nuevo_dict:   diccionario = nuevo_dict
        if nuevas_reglas: reglas = nuevas_reglas

        hipotesis = extraer_traducciones(respuesta, len(test))
        metricas  = calcular_metricas(hipotesis, referencias)
        imprimir_metricas(metricas)

        paso = guardar_en_paso({
            "step":              i + 1,
            "combo_size":        k,
            "combo_indices":     list(subconj),
            "latency_s":         tiempo,
            "accumulated_dict":  diccionario,
            "accumulated_rules": reglas,
            "metrics":           metricas,
        }, prompt, respuesta)
        pasos.append(paso)
        time.sleep(10)

    el_mejor = mejor_paso(pasos)
    ultimo   = pasos[-1] if pasos else {}

    return {
        "strategy":        "incremental_combinations",
        "strategy_id":     2,
        "primary_metrics": ultimo.get("metrics", {}),
        "primary_step":    len(pasos),
        "primary_rule":    "last",
        "combo_sizes":     tamaños,
        "steps":           pasos,
        "best_metrics":    el_mejor.get("metrics", {}),
        "best_step":       el_mejor.get("step"),
    }


# ── M3 — Step-by-step lingüístico ─────────────────────────────────────────────

# divide los ejemplos en 4 etapas lingüísticas acumulativas.
def run_m3(puzzle, modelo, claves_api):
    direccion   = puzzle.get("translation_direction", "lang2en")
    ejemplos    = puzzle["train_pairs"]
    n           = len(ejemplos)
    test        = puzzle["test_pairs"]
    referencias = [p["target"] for p in test]
    instruccion = instruccion_traduccion(direccion, puzzle["language"])

    fin_lex  = max(1, int(n * 0.35))
    fin_fon  = max(fin_lex + 1, int(n * 0.50))
    fin_morf = max(fin_fon + 1, int(n * 0.80))
    etapas = {
        "lexical":      ejemplos[:fin_lex],
        "phonology":    ejemplos[fin_lex:fin_fon] or ejemplos[:1],
        "morphosyntax": ejemplos[fin_fon:fin_morf] or ejemplos[:1],
        "syntax":       ejemplos[fin_morf:] or ejemplos[-1:],
    }
    foco = {
        "lexical":      "Focus on vocabulary and basic word order.",
        "phonology":    "Focus on phonological patterns: vowel changes, consonant alternations, affixes, allomorphs.",
        "morphosyntax": "Focus on agreement, tense, number, person, gender markings.",
        "syntax":       "Combine all rules: negation, questions, complex clauses.",
    }
    orden       = ["lexical", "phonology", "morphosyntax", "syntax"]
    pasos       = []
    diccionario = ""
    reglas      = ""

    for i, etapa in enumerate(orden):
        muestra  = etapas[etapa]
        ejs_str  = "\n".join(f"  {p['source']} → {p['target']}" for p in muestra)
        test_str = "\n".join(f"  {j+1}. {item['source']}" for j, item in enumerate(test))
        d = recortar_contexto(diccionario) if diccionario else '(empty)'
        r = recortar_contexto(reglas) if reglas else '(empty)'
        conocimiento = f"""
--- ACCUMULATED KNOWLEDGE ---
DICTIONARY:
{d}

GRAMMAR RULES:
{r}
""" if (diccionario or reglas) else ""

        prompt = f"""{INSTRUCCION_METALINGUISTICA}

STEP {i+1}/4 — Stage: {etapa.upper()}
{foco[etapa]}
{conocimiento}
--- EXAMPLES FOR THIS STAGE ---
{ejs_str}

--- YOUR TASK ---
1. Refine DICTIONARY with new vocabulary
2. Add/update GRAMMAR RULES for this stage
3. {instruccion.capitalize()} using ALL accumulated knowledge

Format your response EXACTLY as:
DICTIONARY:
[word mappings]

GRAMMAR RULES:
[rules]

{bloque_traducciones(len(test))}"""

        print(f"  [M3] Etapa {i+1}/4: {etapa} ({len(muestra)} frases)")
        t0 = time.time()
        respuesta = llamar_modelo(prompt, modelo, claves_api)
        guardar_crudo(puzzle["id"], modelo, "step_by_step", etapa, prompt, respuesta)
        tiempo = round(time.time() - t0, 2)

        nuevo_dict, nuevas_reglas = extraer_diccionario_y_reglas(respuesta)
        if nuevo_dict:    diccionario = nuevo_dict
        if nuevas_reglas: reglas = nuevas_reglas

        hipotesis = extraer_traducciones(respuesta, len(test))
        metricas  = calcular_metricas(hipotesis, referencias)
        imprimir_metricas(metricas)

        paso = guardar_en_paso({
            "step":              i + 1,
            "stage":             etapa,
            "num_stage_pairs":   len(muestra),
            "latency_s":         tiempo,
            "accumulated_dict":  diccionario,
            "accumulated_rules": reglas,
            "metrics":           metricas,
        }, prompt, respuesta)
        pasos.append(paso)
        time.sleep(10)

    el_mejor = mejor_paso(pasos)
    ultimo   = pasos[-1] if pasos else {}
    return {
        "strategy":        "step_by_step",
        "strategy_id":     3,
        "primary_metrics": ultimo.get("metrics", {}),
        "stage_order":     orden,
        "steps":           pasos,
        "best_metrics":    el_mejor.get("metrics", {}),
        "best_stage":      el_mejor.get("stage"),
    }


# ── M4 — Inspiración humana ───────────────────────────────────────────────────
# !! no ejecutar en el propio puzzle de Hakhun

HUMAN_RESOLUTION_HAKHUN = """The following is a real human's reasoning while translating an unknown language puzzle.
Use it as inspiration for your OWN reasoning process on a DIFFERENT language below.
Do NOT copy vocabulary or rules — they belong to a completely different language.

--- HUMAN REASONING EXAMPLE (Hakhun language, Sino-Tibetan) ---

Sentence 1: "nɤ ʒip ku ne"
- 'ne' appears at the end of every sentence → likely marks interrogative mood (questions)
- 'ŋa' consistently refers to 1st person singular (I/me); 'nɤ' to 2nd person singular (you)
- So the structure so far: "Did/Do you(sg) … ?"
- 'ʒip' appears only once → likely the verb 'sleep'
- 'ku' vs 'tuʔ' in sentence 2: 'tuʔ' seems to mark past tense (did), so 'ku' marks present (do)
- CONCLUSION: Do you(sg) sleep?

Sentence 2: "ati kəmə nirum lapkʰi tʰi ne"
- 'ati' appears as subject/object in several sentences → he/him depending on role
- 'kəmə' appears in many sentences without a clear lexical meaning → object marker or aspect particle
- 'nirum' = we/us (1st person plural)
- 'lapkʰi' = see (the verb, appears consistently with visual perception)
- 'tʰi' → past tense marker (Did)
- CONCLUSION: Did he see us?

Sentence 3: "tarum kəmə nuʔrum cʰam ran ne"
- 'tarum' = they (3rd person plural)
- 'nuʔrum' = you (2nd person plural) — note ʔ is not past tense here, it's part of the pronoun
- 'cʰam' = know (verb)
- 'ran' ≠ 'kan'; 'kan' appears in sentence 7 (present). 'ran' must be a different present marker
- CONCLUSION: Do they know you(pl)?

Sentence 4: "nirum kəmə tarum lan ki ne"
- nirum = we, tarum = them, lan = beat (verb, appears only once)
- 'ki' = present tense marker
- CONCLUSION: Do we beat them?

Sentence 5: "nirum kəmə nɤ cʰam tiʔ ne"
- nirum = we, nɤ = you(sg), cʰam = know
- 'tiʔ' = past tense (confirmed: contains the ʔ sound associated with past)
- CONCLUSION: Did we know you(sg)?

Sentence 6: "nirum ka tiʔ ne"
- nirum = we, tiʔ = past tense, no object marker kəmə (intransitive verb)
- 'ka' = go (verb, appears in sentence 1 as 'kɤ' — allomorph)
- CONCLUSION: Did we go?

Key patterns identified:
- Tense suffixes: tuʔ/tɤʔ/tʰɤ/tʰu/tʰi/tiʔ = past (Did); ku/ki/rɤ/ri/ran/kan = present (Do)
- Pronouns: ŋa=I, nɤ=you(sg), ati=he, nirum=we, nuʔrum=you(pl), tarum=they
- 'kəmə' = transitive object marker
- 'lapkʰi' = see, 'cʰam' = know, 'lan' = beat, 'ka/kɤ' = go, 'ʒip' = sleep
- 'ne' = sentence-final question marker
--- END OF HUMAN EXAMPLE ---"""

# usa el razonamiento humano de Hakhun como guía de proceso.
def run_m4(puzzle, modelo, claves_api, human_resolution=""):
    if not human_resolution:
        return {
            "strategy":    "human_inspiration",
            "strategy_id": 4,
            "error":       "M4 omitido: human_resolution vacío (data leakage en este puzzle)",
        }

    direccion   = puzzle.get("translation_direction", "lang2en")
    ejemplos    = puzzle["train_pairs"]
    test        = puzzle["test_pairs"]
    referencias = [p["target"] for p in test]
    instruccion = instruccion_traduccion(direccion, puzzle["language"])

    ejs_str  = "\n".join(f"  {p['source']} → {p['target']}" for p in ejemplos)
    test_str = "\n".join(f"  {i+1}. {item['source']}" for i, item in enumerate(test))

    prompt = f"""{INSTRUCCION_METALINGUISTICA}

{human_resolution}

Now apply the same style of reasoning to a NEW and COMPLETELY DIFFERENT linguistic puzzle.
The language below is unrelated to the example above — do not transfer any vocabulary or rules.

--- TRAINING EXAMPLES (new language) ---
{ejs_str}

--- YOUR TASK ---
Following the same step-by-step reasoning shown in the human example,
write your DICTIONARY and GRAMMAR RULES, then {instruccion}:
{test_str}

Format your response EXACTLY as:
DICTIONARY:
[word mappings, one per line]

GRAMMAR RULES:
[rules, one per line]

{bloque_traducciones(len(test))}"""

    print(f"  [M4] {len(ejemplos)} frases — con guía de razonamiento humano")
    t0 = time.time()
    respuesta = llamar_modelo(prompt, modelo, claves_api)
    guardar_crudo(puzzle["id"], modelo, "human_inspiration", 1, prompt, respuesta)
    tiempo = round(time.time() - t0, 2)

    hipotesis = extraer_traducciones(respuesta, len(test))
    metricas  = calcular_metricas(hipotesis, referencias)
    imprimir_metricas(metricas)

    paso = guardar_en_paso(
        {"step": 1, "num_train_pairs": len(ejemplos), "latency_s": tiempo, "metrics": metricas},
        prompt, respuesta,
    )
    return {
        "strategy":        "human_inspiration",
        "strategy_id":     4,
        "primary_metrics": metricas,
        "steps":           [paso],
        "best_metrics":    metricas,
    }


# ── M5 — Segundo revisor (autocorrección) ─────────────────────────────────────

# dos turnos: primero igual que M1, luego el modelo revisa su propio borrador.
def run_m5(puzzle, modelo, claves_api):
    direccion   = puzzle.get("translation_direction", "lang2en")
    ejemplos    = puzzle["train_pairs"]
    test        = puzzle["test_pairs"]
    referencias = [p["target"] for p in test]
    instruccion = instruccion_traduccion(direccion, puzzle["language"])

    ejs_str  = "\n".join(f"  {p['source']} → {p['target']}" for p in ejemplos)
    test_str = "\n".join(f"  {i+1}. {item['source']}" for i, item in enumerate(test))

    prompt_t1 = f"""{INSTRUCCION_METALINGUISTICA}

--- TRAINING EXAMPLES ---
{ejs_str}

--- YOUR TASK ---
Based on ALL examples above, write your inferred DICTIONARY and GRAMMAR RULES,
then {instruccion}:
{test_str}

Format your response EXACTLY as:
DICTIONARY:
[word mappings, one per line]

GRAMMAR RULES:
[rules, one per line]

{bloque_traducciones(len(test))}"""

    print("  [M5] Turno 1: traducción inicial")
    t0 = time.time()
    respuesta1 = llamar_modelo(prompt_t1, modelo, claves_api)
    guardar_crudo(puzzle["id"], modelo, "self_correction", "initial_draft", prompt_t1, respuesta1)
    tiempo1 = round(time.time() - t0, 2)

    hipotesis1 = extraer_traducciones(respuesta1, len(test))
    metricas1  = calcular_metricas(hipotesis1, referencias)
    imprimir_metricas(metricas1)

    dict1, reglas1 = extraer_diccionario_y_reglas(respuesta1)
    dict1_str   = recortar_contexto(dict1, 2000)  if dict1  else '(empty)'
    reglas1_str = recortar_contexto(reglas1, 1500) if reglas1 else '(empty)'
    trad1_str = "\n".join(
        f"  {i+1}. {h if h is not None else '[no answer given]'}"
        for i, h in enumerate(hipotesis1)
    ) if any(h is not None for h in hipotesis1) else "  (no translations extracted)"

    # pausa larga entre turnos — los 70B tienen rate limit más estricto
    time.sleep(20)

    prompt_t2 = f"""{INSTRUCCION_METALINGUISTICA}

You have already analyzed the following language and produced a first draft.
Now act as a careful reviewer of your own work.

--- TRAINING EXAMPLES (same as before) ---
{ejs_str}

--- YOUR FIRST-DRAFT ANALYSIS ---
DICTIONARY:
{dict1_str}

GRAMMAR RULES:
{reglas1_str}

FIRST-DRAFT TRANSLATIONS:
{trad1_str}

--- YOUR TASK ---
1. CRITIQUE: For each translation above, check whether it is consistent with your
   dictionary and grammar rules. List specific contradictions or uncertainties.
   Be precise: quote the rule or entry that is violated or missing.

2. REVISED DICTIONARY: Update entries if needed.

3. REVISED GRAMMAR RULES: Update rules if needed.

4. FINAL TRANSLATIONS: Produce corrected translations based on your critique.
   If a translation was already correct, keep it unchanged.

CRITICAL: Your task is to {instruccion}. Every line in TRANSLATIONS must be
in {'English' if direccion == 'lang2en' else puzzle['language']}.
Do NOT produce text in any other language.

Format your response EXACTLY as:
CRITIQUE:
[numbered list of issues, or "No contradictions found."]

DICTIONARY:
[entries]

GRAMMAR RULES:
[rules]

{bloque_traducciones(len(test), "final translation")}"""

    print("  [M5] Turno 2: autocorrección")
    t0 = time.time()
    respuesta2 = llamar_modelo(prompt_t2, modelo, claves_api)
    guardar_crudo(puzzle["id"], modelo, "self_correction", "self_correction", prompt_t2, respuesta2)
    tiempo2 = round(time.time() - t0, 2)

    hipotesis2 = extraer_traducciones(respuesta2, len(test))
    metricas2  = calcular_metricas(hipotesis2, referencias)
    imprimir_metricas(metricas2)

    cambios = {
        "bleu_delta": round(metricas2["corpus_bleu"] - metricas1["corpus_bleu"], 2),
        "chrf_delta": round(metricas2["corpus_chrfpp"] - metricas1["corpus_chrfpp"], 2),
        "ter_delta":  round(metricas2["corpus_ter"] - metricas1["corpus_ter"], 2),
        "em_delta":   round(metricas2["exact_match_corpus"] - metricas1["exact_match_corpus"], 2),
    }
    print(f"    Δ chrF={cambios['chrf_delta']:+.2f}  "
          f"Δ TER={cambios['ter_delta']:+.2f}  "
          f"Δ EM={cambios['em_delta']:+.1f}%")

    el_mejor = metricas2 if metricas2["corpus_chrfpp"] >= metricas1["corpus_chrfpp"] else metricas1

    paso1 = guardar_en_paso(
        {"step": "initial_draft",   "latency_s": tiempo1, "metrics": metricas1},
        prompt_t1, respuesta1,
    )
    paso2 = guardar_en_paso(
        {"step": "self_correction", "latency_s": tiempo2, "metrics": metricas2},
        prompt_t2, respuesta2,
    )
    return {
        "strategy":        "self_correction",
        "strategy_id":     5,
        "primary_metrics": metricas2,
        "steps":           [paso1, paso2],
        "best_metrics":    el_mejor,
        "delta":           cambios,
    }


# ── runner principal ───────────────────────────────────────────────────────────

NOMBRES_ESTRATEGIA = {
    0: "verification",
    1: "baseline",
    2: "incremental_combinations",
    3: "step_by_step",
    4: "human_inspiration",
    5: "self_correction",
}

EJECUTORES = {
    0: lambda p, m, k, **kw: run_m0(p, m, k),
    1: lambda p, m, k, **kw: run_m1(p, m, k),
    2: lambda p, m, k, **kw: run_m2(p, m, k),
    3: lambda p, m, k, **kw: run_m3(p, m, k),
    4: lambda p, m, k, **kw: run_m4(p, m, k, kw.get("human_resolution", "")),
    5: lambda p, m, k, **kw: run_m5(p, m, k),
}

def run_experiment(puzzle_path, model_key, api_keys,
                   strategies=(0, 1, 2, 3, 4, 5),
                   output_dir="results",
                   human_resolution=""):
    with open(puzzle_path) as f:
        puzzle = json.load(f)

    ts        = datetime.datetime.now().isoformat()
    direccion = puzzle.get("translation_direction", "lang2en")

    print(f"\n{'='*60}")
    print(f"  Idioma:    {puzzle['language']}  ({puzzle.get('language_family', '')})")
    print(f"  Dirección: {direccion}")
    print(f"  Modelo:    {model_key}  ({MODELOS[model_key]['nivel']})")
    print(f"  Hora:      {ts[:19]}")
    print(f"{'='*60}")

    log = {
        "metadata": {
            "timestamp":             ts,
            "puzzle_id":             puzzle["id"],
            "language":              puzzle["language"],
            "language_family":       puzzle.get("language_family", ""),
            "translation_direction": direccion,
            "model_key":             model_key,
            "model_tier":            MODELOS[model_key]["nivel"],
            "num_train_pairs":       len(puzzle["train_pairs"]),
            "num_test_pairs":        len(puzzle["test_pairs"]),
            "strategies_run":        list(strategies),
        },
        "puzzle": {
            "id":                    puzzle["id"],
            "language":              puzzle["language"],
            "language_family":       puzzle.get("language_family", ""),
            "translation_direction": direccion,
            "train_pairs":           puzzle["train_pairs"],
            "test_pairs":            puzzle["test_pairs"],
        },
        "results": {},
    }

    for s_id in strategies:
        nombre = NOMBRES_ESTRATEGIA[s_id]
        print(f"\n→ M{s_id}: {nombre}")
        try:
            resultado = EJECUTORES[s_id](
                puzzle, model_key, api_keys,
                human_resolution=human_resolution,
            )
            log["results"][nombre] = resultado
        except Exception as e:
            print(f"  ✗ Error: {e}")
            log["results"][nombre] = {"error": str(e)}

    Path(output_dir).mkdir(exist_ok=True)
    archivo = f"{output_dir}/{puzzle['id']}_{model_key}_{ts[:10]}.json"
    with open(archivo, "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

    print(f"\n✓ Guardado: {archivo}")
    return log


# ── main: ejemplo de uso ───────────────────────────────────────────────────────

if __name__ == "__main__":
    claves = {
        "groq":       os.getenv("GROQ_API_KEY", ""),
        "sambanova":  os.getenv("SAMBANOVA_API_KEY", ""),
        "openrouter": os.getenv("OPENROUTER_API_KEY", ""),
    }

    disponibles = {k: v for k, v in MODELOS.items() if claves.get(v["proveedor"])}
    if not disponibles:
        print("\nERROR: exporta al menos una API key")
        sys.exit(1)

    print("\nModelos disponibles:")
    for k, v in disponibles.items():
        print(f"  ✓ {k}  ({v['nivel']})")

    # USAR LOS PUZLES POR SEPARADO 
    puzzles = [
        # "puzzles/linguini_012018020100.json",  # Hakhun
        # "puzzles/linguini_012022030100.json",  # Ngemba
        # "puzzles/linguini_012019010100.json",  # Yonggom
        # "puzzles/linguini_012015040100.json",  # Warlpiri
        # "puzzles/linguini_012023020100.json",  # Apurinã
        # "puzzles/linguini_012023030100.json",  # Coastal Marind
        # "puzzles/linguini_012012010200.json",  # Dyirbal
        # "puzzles/linguini_012016030100.json",  # Kunuz Nubian
        # "puzzles/linguini_012008050100.json",  # Inuktitut
        # "puzzles/linguini_012005010100.json",  # Tzeltal
        # "puzzles/linguini_012006010100.json",  # Lakota
    ]

    modelo_activo = "llama-3.1-8b-groq" # CAMBIO DE MODELO

    for ruta in puzzles:
        if not Path(ruta).exists():
            print(f"  [SKIP] {ruta}")
            continue

        es_hakhun = "012018020100" in ruta

        run_experiment(
            puzzle_path      = ruta,
            model_key        = modelo_activo,
            api_keys         = claves,
            strategies       = (0, 1, 2, 3, 4, 5),
            output_dir       = "results",
            human_resolution = "" if es_hakhun else HUMAN_RESOLUTION_HAKHUN,
        )