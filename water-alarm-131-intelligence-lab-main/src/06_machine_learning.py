import csv
import json
from pathlib import Path

try:
    import numpy as np
    import joblib

    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import (
        RandomForestClassifier,
        GradientBoostingClassifier
    )
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        average_precision_score,
        balanced_accuracy_score,
        confusion_matrix,
        precision_recall_curve
    )
    from sklearn.utils.class_weight import compute_sample_weight

except ImportError as e:
    raise SystemExit(
        f"Libreria no disponible: {e}\n"
        "No se ha instalado ni descargado nada."
    )

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
MODELS = ROOT / "models"

for folder in [TABLES, FIGURES, MODELS]:
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42

print("=" * 80)
print("WATER ALARM 131 - MACHINE LEARNING LAB")
print("=" * 80)

# ============================================================
# 1. CARGA DE DATOS
# ============================================================

def cargar(nombre):

    path = DATA / f"alarma_131_{nombre}.csv"

    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

train = cargar("train")
val = cargar("validation")

y_train = np.array(
    [int(r["objetivo"]) for r in train]
)

y_val = np.array(
    [int(r["objetivo"]) for r in val]
)

fechas_train = np.array(
    [r["fecha_objetivo"] for r in train]
)

assert len(train) == 19650
assert len(val) == 5700

assert y_train.sum() == 39
assert y_val.sum() == 12

assert max(fechas_train) < min(
    r["fecha_objetivo"] for r in val
)

print("\n1. PARTICIONES")
print(f"Train: {len(train):,}")
print(f"Validation: {len(val):,}")
print("Test: RESERVADO")

# ============================================================
# 2. CONJUNTOS DE CARACTERISTICAS
# ============================================================

features_racha = [
    "racha_cero",
    "racha_inicio_conocido",
    "consumo_faltante_t"
]

features_historial = features_racha + [
    "consumo_t"
]

for lag in [1, 2, 3, 7, 14, 21, 30]:

    features_historial.append(
        f"lag_{lag}d"
    )

for w in [3, 7, 14, 21, 30]:

    for variable in [
        "media",
        "std",
        "min",
        "max",
        "ceros",
        "validos",
        "faltantes",
        "prop_ceros"
    ]:

        features_historial.append(
            f"{variable}_{w}d"
        )

conjuntos = {
    "A_Racha": features_racha,
    "B_Historial": features_historial
}

prohibidas = {
    "objetivo",
    "fecha_objetivo",
    "fecha_prediccion",
    "split",
    "contador",
    "zona"
}

for nombre, columnas in conjuntos.items():

    assert not prohibidas.intersection(columnas)
    assert len(columnas) == len(set(columnas))

    assert all(
        c in train[0] for c in columnas
    )

    print(
        f"{nombre}: "
        f"{len(columnas)} caracteristicas"
    )

def matriz(filas, columnas):

    return np.array([
        [
            float(r[c]) if r[c] != "" else np.nan
            for c in columnas
        ]
        for r in filas
    ], dtype=float)

# ============================================================
# 3. DEFINICION DE MODELOS
# ============================================================

def construir_modelo(nombre):

    pasos = [
        (
            "imputacion",
            SimpleImputer(
                strategy="median",
                add_indicator=True
            )
        )
    ]

    if nombre == "M7_Logistic":

        pasos.append(
            ("escalado", StandardScaler())
        )

        estimador = LogisticRegression(
            C=0.1,
            class_weight="balanced",
            max_iter=3000,
            random_state=SEED
        )

    elif nombre == "M8_DecisionTree":

        estimador = DecisionTreeClassifier(
            max_depth=3,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=SEED
        )

    elif nombre == "M9_RandomForest":

        estimador = RandomForestClassifier(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=SEED,
            n_jobs=-1
        )

    elif nombre == "M10_GradientBoosting":

        estimador = GradientBoostingClassifier(
            n_estimators=60,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=15,
            random_state=SEED
        )

    else:

        raise ValueError(nombre)

    pasos.append(("modelo", estimador))

    return Pipeline(pasos)

def ajustar(modelo, nombre, X, y):

    if nombre == "M10_GradientBoosting":

        pesos = compute_sample_weight(
            class_weight="balanced",
            y=y
        )

        modelo.fit(
            X,
            y,
            modelo__sample_weight=pesos
        )

    else:

        modelo.fit(X, y)

    return modelo

nombres_modelos = [
    "M7_Logistic",
    "M8_DecisionTree",
    "M9_RandomForest",
    "M10_GradientBoosting"
]

# ============================================================
# 4. METRICAS
# ============================================================

def evaluar(y, scores, corte):

    pred = (scores >= corte).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(
            accuracy_score(y, pred)
        ),
        "precision": float(
            precision_score(
                y, pred, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y, pred, zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y, pred, zero_division=0
            )
        ),
        "average_precision": float(
            average_precision_score(y, scores)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "corte": float(corte)
    }

def elegir_corte(y, scores):

    precision, recall, cortes = (
        precision_recall_curve(y, scores)
    )

    precision = precision[:-1]
    recall = recall[:-1]

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0
    )

    indice = max(
        range(len(cortes)),
        key=lambda i: (
            f1[i],
            recall[i],
            precision[i],
            cortes[i]
        )
    )

    return float(cortes[indice])

# ============================================================
# 5. VALIDACION TEMPORAL INTERNA
# Exclusivamente dentro del entrenamiento.
# ============================================================

periodos = [
    ("2025-04-01", "2025-06-01"),
    ("2025-06-01", "2025-07-01"),
    ("2025-07-01", "2025-09-01")
]

folds = []

print("\n2. VALIDACION TEMPORAL INTERNA")
print("-" * 80)

for inicio, fin in periodos:

    idx_fit = np.where(
        fechas_train < inicio
    )[0]

    idx_oof = np.where(
        (fechas_train >= inicio)
        & (fechas_train < fin)
    )[0]

    if len(idx_fit) == 0 or len(idx_oof) == 0:
        continue

    if len(np.unique(y_train[idx_fit])) < 2:
        continue

    assert max(fechas_train[idx_fit]) < min(
        fechas_train[idx_oof]
    )

    folds.append((idx_fit, idx_oof))

    print(
        f"{inicio} -> {fin} (exclusivo) | "
        f"Fit={len(idx_fit):,} | "
        f"Positivos fit={y_train[idx_fit].sum()} | "
        f"OOF={len(idx_oof):,} | "
        f"Positivos OOF={y_train[idx_oof].sum()}"
    )

assert folds, "No existen folds temporales validos"

# ============================================================
# 6. BASELINE DE 29 DIAS
# ============================================================

resultados = []
predicciones_val = {}

scores_base = np.array([
    int(
        r["racha_cero"] != ""
        and float(r["racha_cero"]) >= 29
    )
    for r in val
], dtype=float)

base = evaluar(
    y_val, scores_base, 0.5
)

resultados.append({
    "modelo": "M2_Umbral_29",
    "conjunto": "Regla",
    "n_features": 1,
    **base
})

predicciones_val["M2_Umbral_29__Regla"] = (
    scores_base >= 0.5
).astype(int)

assert base["tp"] == 12
assert base["fp"] == 1

# ============================================================
# 7. ENTRENAMIENTO Y ABLACION
# ============================================================

print("\n3. ENTRENAMIENTO DE MODELOS")
print("-" * 80)

configuraciones = []

for conjunto, columnas in conjuntos.items():

    X_train = matriz(train, columnas)
    X_val = matriz(val, columnas)

    for nombre in nombres_modelos:

        print(
            f"\nEntrenando {nombre} | {conjunto}",
            flush=True
        )

        oof_scores = np.full(
            len(train), np.nan
        )

        for idx_fit, idx_oof in folds:

            modelo = construir_modelo(nombre)

            ajustar(
                modelo,
                nombre,
                X_train[idx_fit],
                y_train[idx_fit]
            )

            oof_scores[idx_oof] = (
                modelo.predict_proba(
                    X_train[idx_oof]
                )[:, 1]
            )

        mascara = np.isfinite(oof_scores)

        y_oof = y_train[mascara]
        scores_oof = oof_scores[mascara]

        assert len(np.unique(y_oof)) == 2

        corte = elegir_corte(
            y_oof,
            scores_oof
        )

        m_oof = evaluar(
            y_oof,
            scores_oof,
            corte
        )

        # Reajuste con todo el entrenamiento.

        modelo_final = construir_modelo(nombre)

        ajustar(
            modelo_final,
            nombre,
            X_train,
            y_train
        )

        scores_val = modelo_final.predict_proba(
            X_val
        )[:, 1]

        m_val = evaluar(
            y_val,
            scores_val,
            corte
        )

        identificador = f"{nombre}__{conjunto}"

        archivo = f"{identificador}.joblib"

        joblib.dump(
            modelo_final,
            MODELS / archivo
        )

        resultados.append({
            "modelo": nombre,
            "conjunto": conjunto,
            "n_features": len(columnas),
            **m_val
        })

        predicciones_val[identificador] = (
            scores_val >= corte
        ).astype(int)

        configuraciones.append({
            "modelo": nombre,
            "conjunto": conjunto,
            "features": columnas,
            "archivo": archivo,
            "corte": corte,
            "oof_observaciones": int(mascara.sum()),
            "oof_positivos": int(y_oof.sum()),
            "oof_f1": m_oof["f1"],
            "oof_ap": m_oof["average_precision"]
        })

        print(f"Corte OOF: {corte:.6f}")
        print(f"F1 OOF: {m_oof['f1']:.4f}")

        print(
            f"Validation F1: {m_val['f1']:.4f} | "
            f"AP: {m_val['average_precision']:.4f}"
        )

        print(
            f"TP={m_val['tp']} | "
            f"FP={m_val['fp']} | "
            f"FN={m_val['fn']}"
        )

# ============================================================
# 8. RANKING DE MODELOS
# ============================================================

ranking = sorted(
    resultados,
    key=lambda r: (
        -r["f1"],
        -r["recall"],
        r["fp"],
        r["n_features"],
        r["modelo"]
    )
)

print("\n4. RANKING FINAL - VALIDACION")
print("-" * 115)

print(
    f"{'MODELO':25} "
    f"{'FEATURES':15} "
    f"{'PRECISION':>10} "
    f"{'RECALL':>8} "
    f"{'F1':>8} "
    f"{'AP':>8} "
    f"{'TP':>4} "
    f"{'FP':>4} "
    f"{'FN':>4}"
)

for r in ranking:

    print(
        f"{r['modelo']:25} "
        f"{r['conjunto']:15} "
        f"{r['precision']:10.4f} "
        f"{r['recall']:8.4f} "
        f"{r['f1']:8.4f} "
        f"{r['average_precision']:8.4f} "
        f"{r['tp']:4} "
        f"{r['fp']:4} "
        f"{r['fn']:4}"
    )

mejor = ranking[0]

print("\n5. MEJOR MODELO")
print("-" * 80)

print(f"Modelo: {mejor['modelo']}")
print(f"Caracteristicas: {mejor['conjunto']}")
print(f"Precision: {mejor['precision']:.4%}")
print(f"Recall: {mejor['recall']:.4%}")
print(f"F1: {mejor['f1']:.4f}")
print(f"AP: {mejor['average_precision']:.4f}")

print(
    f"Diferencia F1 respecto al baseline: "
    f"{mejor['f1'] - base['f1']:+.4f}"
)

# ============================================================
# 9. ANALISIS DE ABLACION
# ============================================================

print("\n6. ANALISIS DE ABLACION")
print("-" * 80)

ablacion = []

for nombre in nombres_modelos:

    a = next(
        r for r in resultados
        if r["modelo"] == nombre
        and r["conjunto"] == "A_Racha"
    )

    b = next(
        r for r in resultados
        if r["modelo"] == nombre
        and r["conjunto"] == "B_Historial"
    )

    diferencia = b["f1"] - a["f1"]

    ablacion.append({
        "modelo": nombre,
        "f1_racha": a["f1"],
        "f1_historial": b["f1"],
        "delta_f1": diferencia,
        "ap_racha": a["average_precision"],
        "ap_historial": b["average_precision"]
    })

    print(
        f"{nombre:25} | "
        f"Racha={a['f1']:.4f} | "
        f"Historial={b['f1']:.4f} | "
        f"Delta={diferencia:+.4f}"
    )

# ============================================================
# 10. EXPORTACION
# ============================================================

def guardar(nombre, filas):

    with (TABLES / nombre).open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(filas[0].keys())
        )

        writer.writeheader()
        writer.writerows(filas)

    print("Generado:", nombre)

guardar("ml_ranking_validacion.csv", ranking)
guardar("ml_ablacion.csv", ablacion)

errores = []

for identificador, pred in predicciones_val.items():

    for i in np.where(pred != y_val)[0]:

        r = val[i]

        errores.append({
            "modelo": identificador,
            "contador": r["contador"],
            "fecha_objetivo": r["fecha_objetivo"],
            "racha_cero": r["racha_cero"],
            "objetivo": int(y_val[i]),
            "prediccion": int(pred[i])
        })

if errores:

    guardar(
        "ml_errores_validacion.csv",
        errores
    )

with (MODELS / "ml_config.json").open(
    "w", encoding="utf-8"
) as f:

    json.dump({
        "random_seed": SEED,
        "mejor_modelo_validacion": mejor,
        "modelos": configuraciones,
        "test_evaluado": False
    }, f, indent=4)

# ============================================================
# 11. FIGURAS
# ============================================================

try:

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

except ImportError:

    print("Matplotlib no disponible.")

else:

    orden = ranking[::-1]

    etiquetas = [
        r["modelo"] + " / " + r["conjunto"]
        for r in orden
    ]

    fig, ax = plt.subplots(figsize=(12, 8))

    ax.barh(
        etiquetas,
        [r["f1"] for r in orden],
        color=[
            "seagreen"
            if r["modelo"] == "M2_Umbral_29"
            else "steelblue"
            for r in orden
        ]
    )

    ax.axvline(
        base["f1"],
        color="darkred",
        linestyle="--",
        label="Baseline 29 dias"
    )

    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1-Score")
    ax.set_title(
        "Comparacion de modelos - Validacion temporal"
    )

    ax.legend()
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        FIGURES / "06_ml_comparacion.png",
        dpi=220
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))

    x = np.arange(len(ablacion))

    ax.bar(
        x - 0.18,
        [r["f1_racha"] for r in ablacion],
        width=0.36,
        label="Racha"
    )

    ax.bar(
        x + 0.18,
        [r["f1_historial"] for r in ablacion],
        width=0.36,
        label="Historial"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [r["modelo"] for r in ablacion],
        rotation=20
    )

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1-Score")
    ax.set_title("Estudio de ablacion")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES / "07_ml_ablacion.png",
        dpi=220
    )

    plt.close(fig)

# ============================================================
# 12. VALIDACIONES
# ============================================================

print("\n7. VALIDACIONES INTERNAS")
print("-" * 80)

assert len(resultados) == 9
assert len(configuraciones) == 8

for r in resultados:

    assert (
        r["tp"] + r["tn"]
        + r["fp"] + r["fn"]
        == len(val)
    )

    assert r["tp"] + r["fn"] == 12

print("Ocho modelos ML entrenados: OK")
print("Matrices de confusion: OK")
print("Variables objetivo excluidas: OK")
print("Validacion temporal interna: OK")
print("Ablacion de caracteristicas: OK")
print("Test reservado: OK")

print("\n" + "=" * 80)
print("MACHINE LEARNING LAB COMPLETADO")
print("=" * 80)
