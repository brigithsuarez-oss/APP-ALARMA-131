import csv
import json

from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TABLES = ROOT / "outputs" / "tables"
MODELS = ROOT / "models"

TABLES.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

print("=" * 75)
print("WATER ALARM 131 - MODELOS MATEMATICOS BASELINE")
print("=" * 75)

# ============================================================
# 1. CARGA DE DATOS
# ============================================================

def cargar(nombre):

    ruta = DATA / f"alarma_131_{nombre}.csv"

    with ruta.open(encoding="utf-8-sig", newline="") as f:
        filas = list(csv.DictReader(f))

    for r in filas:

        r["objetivo"] = int(r["objetivo"])

        r["racha_cero"] = (
            int(float(r["racha_cero"]))
            if r["racha_cero"] != ""
            else None
        )

        r["racha_inicio_conocido"] = int(
            r["racha_inicio_conocido"]
        )

    return filas

train = cargar("train")
validation = cargar("validation")

assert len(train) == 19650
assert len(validation) == 5700

assert sum(r["objetivo"] for r in train) == 39
assert sum(r["objetivo"] for r in validation) == 12

assert max(
    r["fecha_objetivo"] for r in train
) < min(
    r["fecha_objetivo"] for r in validation
)

print("\n1. PARTICIONES DISPONIBLES")
print(f"Train: {len(train):,}")
print(f"Validation: {len(validation):,}")
print("Test: RESERVADO - NO UTILIZADO")

# ============================================================
# 2. METRICAS DE CLASIFICACION
# ============================================================

def division(a, b):
    return a / b if b else 0.0

def metricas(y, pred):

    assert len(y) == len(pred)

    tp = sum(a == 1 and b == 1 for a, b in zip(y, pred))
    tn = sum(a == 0 and b == 0 for a, b in zip(y, pred))
    fp = sum(a == 0 and b == 1 for a, b in zip(y, pred))
    fn = sum(a == 1 and b == 0 for a, b in zip(y, pred))

    precision = division(tp, tp + fp)
    recall = division(tp, tp + fn)
    specificity = division(tn, tn + fp)

    f1 = division(
        2 * precision * recall,
        precision + recall
    )

    return {
        "accuracy": division(tp + tn, len(y)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "balanced_accuracy": (recall + specificity) / 2,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "alertas_emitidas": tp + fp,
        "falsas_alertas_por_1000": 1000 * division(fp, len(y))
    }

def average_precision(y, scores):

    grupos = defaultdict(lambda: [0, 0])

    for etiqueta, score in zip(y, scores):

        grupos[score][0] += 1
        grupos[score][1] += etiqueta

    positivos = sum(y)

    if positivos == 0:
        return 0.0

    tp = 0
    total = 0
    recall_anterior = 0.0
    ap = 0.0

    for score in sorted(grupos, reverse=True):

        n, casos = grupos[score]

        total += n
        tp += casos

        recall = tp / positivos
        precision = tp / total

        ap += (recall - recall_anterior) * precision

        recall_anterior = recall

    return ap

y_train = [r["objetivo"] for r in train]
y_val = [r["objetivo"] for r in validation]

# ============================================================
# 3. MODELOS DETERMINISTAS
# ============================================================

def modelo_umbral(filas, k, exacto=False, conocido=False):

    predicciones = []

    for r in filas:

        x = r["racha_cero"]

        if x is None:
            predicciones.append(0)
            continue

        if conocido and not r["racha_inicio_conocido"]:
            predicciones.append(0)
            continue

        alarma = int(x == k) if exacto else int(x >= k)

        predicciones.append(alarma)

    return predicciones

# ============================================================
# 4. BUSQUEDA DEL UMBRAL OPTIMO - SOLO TRAIN
# ============================================================

print("\n2. OPTIMIZACION DE UMBRALES EN TRAIN")
print("-" * 75)

busqueda = []

for conocido in [False, True]:

    for k in range(1, 32):

        pred = modelo_umbral(
            train,
            k,
            conocido=conocido
        )

        m = metricas(y_train, pred)

        busqueda.append({
            "umbral": k,
            "requiere_inicio_conocido": int(conocido),
            **m
        })

busqueda.sort(
    key=lambda r: (
        -r["f1"],
        -r["recall"],
        r["fp"],
        r["requiere_inicio_conocido"],
        r["umbral"]
    )
)

optimo = busqueda[0]

K_OPTIMO = optimo["umbral"]
CONOCIDO_OPTIMO = bool(
    optimo["requiere_inicio_conocido"]
)

print(f"Umbral optimo: {K_OPTIMO} dias")
print(f"Requiere inicio conocido: {CONOCIDO_OPTIMO}")
print(f"F1 train: {optimo['f1']:.4f}")
print(f"Precision train: {optimo['precision']:.4f}")
print(f"Recall train: {optimo['recall']:.4f}")

# ============================================================
# 5. MODELO PROBABILISTICO EMPIRICO
# ============================================================

print("\n3. MODELO PROBABILISTICO")
print("-" * 75)

prevalencia = sum(y_train) / len(y_train)

ALPHA = 5.0

def clave_riesgo(r):

    return (
        r["racha_cero"],
        r["racha_inicio_conocido"]
    )

frecuencias = defaultdict(lambda: [0, 0])

for r in train:

    clave = clave_riesgo(r)

    frecuencias[clave][0] += 1
    frecuencias[clave][1] += r["objetivo"]

probabilidades = {}

for clave, (n, casos) in frecuencias.items():

    probabilidades[clave] = (
        casos + ALPHA * prevalencia
    ) / (n + ALPHA)

def scores_empiricos(filas):

    return [
        probabilidades.get(
            clave_riesgo(r),
            prevalencia
        )
        for r in filas
    ]

scores_train = scores_empiricos(train)
scores_val = scores_empiricos(validation)

candidatos = sorted(set(scores_train))

seleccion = []

for corte in candidatos:

    pred = [
        int(p >= corte)
        for p in scores_train
    ]

    m = metricas(y_train, pred)

    seleccion.append({
        "corte": corte,
        **m
    })

seleccion.sort(
    key=lambda r: (
        -r["f1"],
        -r["recall"],
        r["fp"],
        -r["corte"]
    )
)

CORTE_OPTIMO = seleccion[0]["corte"]

print(f"Prevalencia train: {prevalencia:.6%}")
print(f"Parametro de suavizado: {ALPHA}")
print(f"Corte probabilistico optimo: {CORTE_OPTIMO:.6f}")
print(f"AP train: {average_precision(y_train, scores_train):.4f}")

# ============================================================
# 6. REGISTRO DE MODELOS
# ============================================================

modelos = {
    "M0_Mayoritaria": lambda filas: [0] * len(filas),

    "M1_Umbral_28": lambda filas:
        modelo_umbral(filas, 28),

    "M2_Umbral_29": lambda filas:
        modelo_umbral(filas, 29),

    "M3_Umbral_30": lambda filas:
        modelo_umbral(filas, 30),

    "M4_Exactamente_29": lambda filas:
        modelo_umbral(filas, 29, exacto=True),

    "M5_Umbral_Optimizado": lambda filas:
        modelo_umbral(
            filas,
            K_OPTIMO,
            conocido=CONOCIDO_OPTIMO
        ),

    "M6_Riesgo_Empirico": lambda filas: [
        int(p >= CORTE_OPTIMO)
        for p in scores_empiricos(filas)
    ]
}

# ============================================================
# 7. EVALUACION
# ============================================================

resultados = []

for nombre_split, filas in [
    ("train", train),
    ("validation", validation)
]:

    print(f"\n4. RESULTADOS - {nombre_split.upper()}")
    print("-" * 95)

    y = [r["objetivo"] for r in filas]

    print(
        f"{'MODELO':25} "
        f"{'PRECISION':>10} "
        f"{'RECALL':>10} "
        f"{'F1':>8} "
        f"{'TP':>5} "
        f"{'FP':>5} "
        f"{'FN':>5}"
    )

    for nombre, modelo in modelos.items():

        pred = modelo(filas)

        m = metricas(y, pred)

        if nombre == "M6_Riesgo_Empirico":
            scores = scores_empiricos(filas)
        else:
            scores = pred

        ap = average_precision(y, scores)

        resultados.append({
            "modelo": nombre,
            "split": nombre_split,
            **m,
            "average_precision": ap
        })

        print(
            f"{nombre:25} "
            f"{m['precision']:10.4f} "
            f"{m['recall']:10.4f} "
            f"{m['f1']:8.4f} "
            f"{m['tp']:5} "
            f"{m['fp']:5} "
            f"{m['fn']:5}"
        )

# ============================================================
# 8. MODELO CON MAYOR F1 EN VALIDACION
# ============================================================

ranking = sorted(
    [
        r for r in resultados
        if r["split"] == "validation"
    ],
    key=lambda r: (
        -r["f1"],
        -r["recall"],
        r["fp"]
    )
)

mejor = ranking[0]

print("\n5. MEJOR BASELINE EN VALIDACION")
print("-" * 75)

print(f"Modelo: {mejor['modelo']}")
print(f"Accuracy: {mejor['accuracy']:.4%}")
print(f"Precision: {mejor['precision']:.4%}")
print(f"Recall: {mejor['recall']:.4%}")
print(f"F1: {mejor['f1']:.4f}")
print(f"Average Precision: {mejor['average_precision']:.4f}")

print("\nMATRIZ DE CONFUSION")

print(
    f"TN={mejor['tn']:,} | "
    f"FP={mejor['fp']:,}"
)

print(
    f"FN={mejor['fn']:,} | "
    f"TP={mejor['tp']:,}"
)

print(
    f"Falsas alertas por 1000 observaciones: "
    f"{mejor['falsas_alertas_por_1000']:.4f}"
)

# ============================================================
# 9. EXPORTACION
# ============================================================

def guardar(nombre, filas):

    ruta = TABLES / nombre

    with ruta.open("w", encoding="utf-8-sig", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(filas[0].keys())
        )

        writer.writeheader()
        writer.writerows(filas)

    print("Generado:", ruta.name)

print("\n6. EXPORTACION DE RESULTADOS")

guardar("baseline_busqueda_umbrales.csv", busqueda)
guardar("baseline_resultados.csv", resultados)
guardar("baseline_ranking_validacion.csv", ranking)

config = {
    "umbral_optimo_train": K_OPTIMO,
    "requiere_inicio_conocido": CONOCIDO_OPTIMO,
    "corte_probabilistico_train": CORTE_OPTIMO,
    "alpha": ALPHA,
    "prevalencia_train": prevalencia,
    "mejor_baseline_validacion": mejor["modelo"],
    "test_evaluado": False,
    "probabilidades": [
        {
            "racha_cero": clave[0],
            "inicio_conocido": clave[1],
            "observaciones": frecuencias[clave][0],
            "casos": frecuencias[clave][1],
            "probabilidad": valor
        }
        for clave, valor in probabilidades.items()
    ]
}

with (MODELS / "baseline_config.json").open(
    "w", encoding="utf-8"
) as f:

    json.dump(config, f, indent=4)

# ============================================================
# 10. AUDITORIA DE VALIDACIONES
# ============================================================

print("\n7. VALIDACIONES INTERNAS")
print("-" * 75)

for r in resultados:

    n = (
        len(train)
        if r["split"] == "train"
        else len(validation)
    )

    assert r["tp"] + r["tn"] + r["fp"] + r["fn"] == n

assert len(resultados) == 14

assert average_precision(
    [0, 1],
    [0.0, 1.0]
) == 1.0

assert average_precision(
    [0, 1],
    [0.5, 0.5]
) == 0.5

print("Matrices de confusion: OK")
print("Calculo de Average Precision: OK")
print("Separacion cronologica: OK")
print("Ajuste de umbrales solo en entrenamiento: OK")
print("Test reservado: OK")

print("\n" + "=" * 75)
print("MODELOS MATEMATICOS BASELINE COMPLETADOS")
print("=" * 75)
