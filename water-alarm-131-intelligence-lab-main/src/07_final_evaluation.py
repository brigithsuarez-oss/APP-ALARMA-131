import csv
import json
import math
import hashlib
from pathlib import Path

import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

for folder in [TABLES, FIGURES, REPORTS]:
    folder.mkdir(parents=True, exist_ok=True)

CHAMPION = "M2_Umbral_29__Regla"
K = 29

print("=" * 80)
print("WATER ALARM 131 - EVALUACION FINAL")
print("=" * 80)

# ============================================================
# 1. CONFIGURACION CONGELADA
# ============================================================

with (MODELS / "ml_config.json").open(
    encoding="utf-8"
) as f:

    config = json.load(f)

assert config["test_evaluado"] is False

assert (
    config["mejor_modelo_validacion"]["modelo"]
    == "M2_Umbral_29"
)

assert len(config["modelos"]) == 8

def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

manifest = {
    "modelo_principal": CHAMPION,
    "umbral_dias": K,
    "criterio_seleccion": "F1 validacion y parsimonia",
    "politica_faltantes": "Sin alerta del baseline si falta racha",
    "reentrenamiento": False,
    "reajuste_umbrales": False,
    "comparaciones_secundarias": config["modelos"],
    "hash_config": sha256(MODELS / "ml_config.json"),
    "hash_modelos": {
        m["archivo"]: sha256(MODELS / m["archivo"])
        for m in config["modelos"]
    }
}

manifest_path = MODELS / "final_evaluation_manifest.json"

if manifest_path.exists():

    with manifest_path.open(encoding="utf-8") as f:
        anterior = json.load(f)

    assert anterior == manifest, (
        "La configuracion congelada ha cambiado"
    )

else:

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=4)

print("\n1. CONFIGURACION FINAL")
print(f"Modelo principal: {CHAMPION}")
print(f"Umbral congelado: {K} dias")
print("Reentrenamiento: NO")
print("Reajuste de umbrales: NO")
print("Configuracion registrada: OK")

# ============================================================
# 2. CARGA DEL TEST
# ============================================================

test_path = DATA / "alarma_131_test.csv"

with test_path.open(
    encoding="utf-8-sig", newline=""
) as f:

    test = list(csv.DictReader(f))

y = np.array([
    int(r["objetivo"]) for r in test
])

assert len(test) == 5275
assert y.sum() == 12

assert all(
    r["split"] == "test" for r in test
)

assert all(
    "2025-11-01" <= r["fecha_objetivo"] <= "2025-12-31"
    for r in test
)

assert len({
    (r["contador"], r["fecha_objetivo"])
    for r in test
}) == len(test)

print("\n2. DATASET DE TEST")
print("-" * 80)

print(f"Observaciones: {len(test):,}")
print(f"Positivos: {y.sum()}")
print(f"Negativos: {len(test) - y.sum():,}")
print(f"Prevalencia: {y.mean():.4%}")

print(
    "Fecha inicial:",
    min(r["fecha_objetivo"] for r in test)
)

print(
    "Fecha final:",
    max(r["fecha_objetivo"] for r in test)
)

# ============================================================
# 3. INTERVALOS DE CONFIANZA DE WILSON
# ============================================================

def wilson(k, n, z=1.95996398454):

    if n == 0:
        return None, None

    p = k / n

    denominador = 1 + z**2 / n

    centro = (
        p + z**2 / (2 * n)
    ) / denominador

    margen = (
        z * math.sqrt(
            p * (1 - p) / n
            + z**2 / (4 * n**2)
        )
    ) / denominador

    return (
        max(0.0, centro - margen),
        min(1.0, centro + margen)
    )

# ============================================================
# 4. METRICAS
# ============================================================

def evaluar(nombre, scores, corte):

    scores = np.asarray(scores, dtype=float)

    assert len(scores) == len(y)
    assert np.isfinite(scores).all()

    pred = (scores >= corte).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    tn, fp, fn, tp = map(
        int, [tn, fp, fn, tp]
    )

    recall_inf, recall_sup = wilson(
        tp, tp + fn
    )

    precision_inf, precision_sup = wilson(
        tp, tp + fp
    )

    resultado = {
        "modelo": nombre,
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(
            precision_score(y, pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y, pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y, pred, zero_division=0)
        ),
        "average_precision": float(
            average_precision_score(y, scores)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        ),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "corte": float(corte),
        "recall_ic95_inf": recall_inf,
        "recall_ic95_sup": recall_sup,
        "precision_ic95_inf": precision_inf,
        "precision_ic95_sup": precision_sup,
        "alertas_emitidas": tp + fp,
        "falsas_alertas_por_1000": 1000 * fp / len(y)
    }

    return resultado, pred

resultados = []
predicciones = {}
puntajes = {}

# ============================================================
# 5. MODELO PRINCIPAL
# ============================================================

scores_base = np.array([
    int(
        r["racha_cero"] != ""
        and float(r["racha_cero"]) >= K
    )
    for r in test
], dtype=float)

base, pred_base = evaluar(
    CHAMPION,
    scores_base,
    0.5
)

resultados.append(base)
predicciones[CHAMPION] = pred_base
puntajes[CHAMPION] = scores_base

# ============================================================
# 6. MODELOS SECUNDARIOS
# ============================================================

print("\n3. EVALUACION DE MODELOS CONGELADOS")
print("-" * 80)

for m in config["modelos"]:

    nombre = (
        m["modelo"] + "__" + m["conjunto"]
    )

    columnas = m["features"]

    assert not {
        "objetivo",
        "fecha_objetivo",
        "fecha_prediccion",
        "split",
        "contador",
        "zona"
    }.intersection(columnas)

    X = np.array([
        [
            float(r[c]) if r[c] != "" else np.nan
            for c in columnas
        ]
        for r in test
    ], dtype=float)

    modelo = joblib.load(
        MODELS / m["archivo"]
    )

    scores = modelo.predict_proba(X)[:, 1]

    resultado, pred = evaluar(
        nombre,
        scores,
        m["corte"]
    )

    resultados.append(resultado)

    predicciones[nombre] = pred
    puntajes[nombre] = scores

    print(
        f"{nombre:43} | "
        f"F1={resultado['f1']:.4f} | "
        f"TP={resultado['tp']:2} | "
        f"FP={resultado['fp']:3} | "
        f"FN={resultado['fn']:2}"
    )

# ============================================================
# 7. RESULTADOS PRINCIPALES
# ============================================================

print("\n4. RESULTADO FINAL DEL MODELO PRINCIPAL")
print("-" * 80)

print(f"Modelo: {CHAMPION}")
print(f"Accuracy: {base['accuracy']:.4%}")
print(f"Precision: {base['precision']:.4%}")
print(f"Recall: {base['recall']:.4%}")
print(f"F1: {base['f1']:.4f}")
print(f"Average Precision: {base['average_precision']:.4f}")
print(f"Balanced Accuracy: {base['balanced_accuracy']:.4%}")

print("\nMATRIZ DE CONFUSION")

print(f"TN={base['tn']:,} | FP={base['fp']}")
print(f"FN={base['fn']} | TP={base['tp']}")

print("\nINTERVALOS DE WILSON - 95%")

for metrica in ["recall", "precision"]:

    inferior = base[f"{metrica}_ic95_inf"]
    superior = base[f"{metrica}_ic95_sup"]

    if inferior is not None:

        print(
            f"{metrica}: "
            f"[{inferior:.4%}, {superior:.4%}]"
        )

    else:

        print(f"{metrica}: NO ESTIMABLE")

print(
    "\nNota: intervalos binomiales descriptivos."
    "\nNo corrigen dependencia entre observaciones."
)

# ============================================================
# 8. COMPARACION VALIDACION VS TEST
# ============================================================

print("\n5. GENERALIZACION TEMPORAL")
print("-" * 80)

with (TABLES / "ml_ranking_validacion.csv").open(
    encoding="utf-8-sig", newline=""
) as f:

    validacion = {
        r["modelo"] + "__" + r["conjunto"]: r
        for r in csv.DictReader(f)
    }

comparacion = []

for r in resultados:

    anterior = validacion[r["modelo"]]

    f1_val = float(anterior["f1"])
    ap_val = float(anterior["average_precision"])

    comparacion.append({
        "modelo": r["modelo"],
        "f1_validacion": f1_val,
        "f1_test": r["f1"],
        "delta_f1": r["f1"] - f1_val,
        "ap_validacion": ap_val,
        "ap_test": r["average_precision"],
        "delta_ap": r["average_precision"] - ap_val
    })

    print(
        f"{r['modelo']:43} | "
        f"Val={f1_val:.4f} | "
        f"Test={r['f1']:.4f} | "
        f"Delta={r['f1'] - f1_val:+.4f}"
    )

# ============================================================
# 9. DIAGNOSTICO INDIVIDUAL
# ============================================================

print("\n6. DIAGNOSTICO DEL MODELO PRINCIPAL")
print("-" * 80)

errores = []
detalle = []

for i, r in enumerate(test):

    real = int(y[i])
    pred = int(pred_base[i])

    if real == 1 and pred == 1:
        estado = "TP"

    elif real == 0 and pred == 1:
        estado = "FP"

    elif real == 1 and pred == 0:
        estado = "FN"

    else:
        estado = "TN"

    registro = {
        "contador": r["contador"],
        "zona": r["zona"],
        "fecha_prediccion": r["fecha_prediccion"],
        "fecha_objetivo": r["fecha_objetivo"],
        "racha_cero": r["racha_cero"],
        "racha_inicio_conocido": r["racha_inicio_conocido"],
        "consumo_t": r["consumo_t"],
        "objetivo": real,
        "prediccion": pred,
        "estado": estado
    }

    detalle.append(registro)

    if estado in ["FP", "FN"]:

        errores.append(registro)

        print(
            f"{estado} | "
            f"{r['contador']} | "
            f"{r['zona']} | "
            f"{r['fecha_objetivo']} | "
            f"Racha={r['racha_cero'] or 'FALTANTE'}"
        )

if not errores:
    print("No se encontraron errores de clasificacion.")

faltantes = [
    r for r in test
    if r["racha_cero"] == ""
]

print(f"\nObservaciones sin racha: {len(faltantes)}")

print(
    "Nuevas alarmas sin racha:",
    sum(int(r["objetivo"]) for r in faltantes)
)

# ============================================================
# 10. RESULTADOS POR ZONA
# ============================================================

print("\n7. RENDIMIENTO POR ZONA")
print("-" * 80)

zonas = []

for zona in sorted({
    r["zona"] for r in test
}):

    idx = np.array([
        i for i, r in enumerate(test)
        if r["zona"] == zona
    ])

    tn, fp, fn, tp = confusion_matrix(
        y[idx],
        pred_base[idx],
        labels=[0, 1]
    ).ravel()

    n = len(idx)

    registro = {
        "zona": zona,
        "observaciones": n,
        "alarmas_reales": int(tp + fn),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": (
            float(tp / (tp + fp))
            if tp + fp else None
        ),
        "recall": (
            float(tp / (tp + fn))
            if tp + fn else None
        )
    }

    zonas.append(registro)

    print(
        f"{zona} | N={n:,} | "
        f"Alarmas={tp + fn} | "
        f"TP={tp} | FP={fp} | FN={fn}"
    )

# ============================================================
# 11. EXPORTACION
# ============================================================

def guardar(nombre, filas, columnas=None):

    if columnas is None:
        columnas = list(filas[0].keys())

    with (TABLES / nombre).open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=columnas
        )

        writer.writeheader()
        writer.writerows(filas)

    print("Generado:", nombre)

print("\n8. EXPORTACION")

guardar(
    "final_resultados_test.csv",
    resultados
)

guardar(
    "final_validacion_vs_test.csv",
    comparacion
)

guardar(
    "final_predicciones_principal.csv",
    detalle
)

guardar(
    "final_errores_principal.csv",
    errores,
    columnas=list(detalle[0].keys())
)

guardar(
    "final_resultados_zonas.csv",
    zonas
)

predicciones_completas = []

for nombre, pred in predicciones.items():

    for i, r in enumerate(test):

        predicciones_completas.append({
            "modelo": nombre,
            "contador": r["contador"],
            "fecha_objetivo": r["fecha_objetivo"],
            "zona": r["zona"],
            "objetivo": int(y[i]),
            "prediccion": int(pred[i]),
            "score": float(puntajes[nombre][i])
        })

guardar(
    "final_predicciones_todos_modelos.csv",
    predicciones_completas
)

with (REPORTS / "evaluacion_final.json").open(
    "w", encoding="utf-8"
) as f:

    json.dump({
        "test_evaluado": True,
        "modelo_principal": CHAMPION,
        "hash_test": sha256(test_path),
        "observaciones_test": len(test),
        "positivos_test": int(y.sum()),
        "resultado_principal": base,
        "resultados_secundarios": resultados[1:],
        "comparacion_temporal": comparacion,
        "reentrenamiento": False,
        "reajuste_umbrales": False
    }, f, indent=4)

# ============================================================
# 12. VISUALIZACIONES
# ============================================================

try:

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

except ImportError:

    print("Matplotlib no disponible.")

else:

    matriz = [
        [base["tn"], base["fp"]],
        [base["fn"], base["tp"]]
    ]

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.imshow(
        np.log1p(matriz),
        cmap="Blues"
    )

    for i in range(2):

        for j in range(2):

            ax.text(
                j, i,
                f"{matriz[i][j]:,}",
                ha="center",
                va="center",
                fontsize=20,
                color=(
                    "white"
                    if matriz[i][j] > 100
                    else "black"
                )
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Sin alerta", "Alerta"])
    ax.set_yticklabels(["Sin alarma", "Alarma"])

    ax.set_xlabel("Prediccion")
    ax.set_ylabel("Observacion real")

    ax.set_title(
        "Matriz de confusion - Test final"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES / "08_matriz_confusion_test.png",
        dpi=220
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 8))

    posiciones = np.arange(len(comparacion))

    ax.barh(
        posiciones - 0.18,
        [r["f1_validacion"] for r in comparacion],
        height=0.36,
        label="Validacion"
    )

    ax.barh(
        posiciones + 0.18,
        [r["f1_test"] for r in comparacion],
        height=0.36,
        label="Test"
    )

    ax.set_yticks(posiciones)

    ax.set_yticklabels([
        r["modelo"] for r in comparacion
    ])

    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1-Score")
    ax.set_title("Generalizacion temporal de modelos")

    ax.grid(axis="x", alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES / "09_validacion_vs_test.png",
        dpi=220
    )

    plt.close(fig)

# ============================================================
# 13. VALIDACIONES FINALES
# ============================================================

print("\n9. VALIDACIONES INTERNAS")
print("-" * 80)

assert len(resultados) == 9

assert sum(
    r["observaciones"] for r in zonas
) == len(test)

assert sum(
    r["alarmas_reales"] for r in zonas
) == int(y.sum())

for r in resultados:

    assert (
        r["tn"] + r["fp"]
        + r["fn"] + r["tp"]
        == len(test)
    )

    assert r["tp"] + r["fn"] == 12

assert len(errores) == base["fp"] + base["fn"]

assert len(predicciones_completas) == 9 * len(test)

print("Configuracion congelada: OK")
print("Matrices de confusion: OK")
print("Conservacion de observaciones: OK")
print("Conservacion de alarmas: OK")
print("Resultados por zona: OK")
print("Predicciones exportadas: OK")

print("\n" + "=" * 80)
print("EVALUACION FINAL COMPLETADA")
print("=" * 80)
