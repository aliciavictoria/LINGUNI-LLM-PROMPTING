import json
import argparse
import datetime
from pathlib import Path

# importar desde el runner (que contiene las funciones)
from experiment_runner import extraer_traducciones, calcular_metricas

# qué paso se usa como resultado principal
PASO_PRINCIPAL = {
    "incremental_combinations": "last",
    "step_by_step":             "last",
    "self_correction":          "last",
}

# lee el archivo .jsonl y devuelve una lista de registros.
def leer_log(ruta_jsonl):
    registros = []
    with open(ruta_jsonl, encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            if linea:
                registros.append(json.loads(linea))
    return registros

# calcula las métricas de cada estrategia a partir de los logs crudos.
def calcular(registros, puzzle):
    test        = puzzle["test_pairs"]
    referencias = [p["target"] for p in test]
    n_test      = len(test)

    por_estrategia = {}
    for r in registros:
        por_estrategia.setdefault(r["strategy"], []).append(r)

    resultados = {}

    for estrategia, lista in por_estrategia.items():

        # metodologia 0: verificación (un solo paso)
        if estrategia == "verification":
            r   = lista[0]
            ref = test[0]["target"]
            hip = r["response"].strip()
            metricas = calcular_metricas([hip], [ref])
            resultados[estrategia] = {
                "strategy":       "verification",
                "strategy_id":    0,
                "reference":      ref,
                "hypothesis":     hip,
                "metrics":        metricas,
                "known_language": metricas.get("corpus_chrfpp", 0) > 20,
            }
            continue

        # resto de metodologías
        pasos = []
        for r in lista:
            hipotesis = extraer_traducciones(r["response"], n_test)
            metricas  = calcular_metricas(hipotesis, referencias)
            pasos.append({
                "step":     r["step"],
                "metrics":  metricas,
                "complete": metricas.get("complete", False),
            })

        el_mejor = max(pasos, key=lambda p: p["metrics"].get("corpus_chrfpp", 0))
        ultimo   = pasos[-1]

        # resultado principal es el último paso 
        regla     = PASO_PRINCIPAL.get(estrategia, "last")
        principal = ultimo if regla == "last" else el_mejor

        resultados[estrategia] = {
            "strategy":           estrategia,
            "steps":              pasos,
            "primary_metrics":    principal["metrics"],
            "primary_step":       principal["step"],
            "primary_rule":       regla,
            "best_metrics":       el_mejor["metrics"],
            "best_step":          el_mejor["step"],
            "all_steps_complete": all(p["complete"] for p in pasos),
        }

    return resultados


def main():
    parser = argparse.ArgumentParser(
        description="Calcula métricas a partir de los logs crudos del runner."
    )
    parser.add_argument("raw_jsonl", help="ruta al archivo .jsonl de raw_logs/")
    parser.add_argument("--puzzle",  required=True, help="ruta al JSON del puzzle")
    parser.add_argument("--out",     default="resultados", help="carpeta de salida")
    args = parser.parse_args()

    with open(args.puzzle, encoding="utf-8") as f:
        puzzle = json.load(f)

    registros = leer_log(args.raw_jsonl)

    nombre       = Path(args.raw_jsonl).stem
    prefijo      = puzzle["id"] + "_"
    clave_modelo = nombre[len(prefijo):] if nombre.startswith(prefijo) else nombre

    resultados = calcular(registros, puzzle)

    log = {
        "metadata": {
            "calculado_en":          datetime.datetime.now().isoformat(),
            "puzzle_id":             puzzle["id"],
            "language":              puzzle.get("language"),
            "translation_direction": puzzle.get("translation_direction"),
            "model_key":             clave_modelo,
            "num_test_pairs":        len(puzzle["test_pairs"]),
            "source_raw_log":        args.raw_jsonl,
        },
        "results": resultados,
    }

    Path(args.out).mkdir(exist_ok=True)
    archivo = f"{args.out}/{puzzle['id']}_{clave_modelo}_rescored.json"
    with open(archivo, "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

    print(f"\n✓ Guardado: {archivo}\n")
    print(f"{'Estrategia':28s}  {'chrF++ principal':>16s}  {'chrF++ mejor':>14s}  Estado")
    print("-" * 75)
    for nombre_est, res in resultados.items():
        if nombre_est == "verification":
            m      = res["metrics"]
            estado = "⚠ CONOCIDO" if res["known_language"] else "✓ desconocido"
            print(f"{'verification':28s}  {m.get('corpus_chrfpp', 0):16.2f}  {'—':>14s}  {estado}")
        else:
            mp     = res["primary_metrics"]
            mb     = res["best_metrics"]
            estado = "✓ completo" if res["all_steps_complete"] else "⚠ algún paso incompleto"
            print(f"{nombre_est:28s}  {mp.get('corpus_chrfpp', 0):16.2f}  "
                  f"{mb.get('corpus_chrfpp', 0):14.2f}  {estado}")


if __name__ == "__main__":
    main()