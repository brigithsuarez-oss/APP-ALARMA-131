import csv
import json
import hashlib
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

for folder in [TABLES, FIGURES, REPORTS]:
    folder.mkdir(parents=True, exist_ok=True)

K = 29
B = 5000
SEED = 42

print("=" * 80)
print("WATER ALARM 131 - ROBUSTEZ E INCERTIDUMBRE")
print("=" * 80)

# 1. VERIFICACION DEL MODELO CONGELADO

with (REPORTS / "evaluacion_final.json").open(
    encoding="utf-8"
) as f:
    final = json.load(f)

with (MODELS / "final_evaluation_manifest.json").open(
    encoding="utf-8"
) as f:
    manifest = json.load(f)

assert final["test_evaluado"] is True
assert final["modelo_principal"] == "M2_Umbral_29__Regla"
assert final["reentrenamiento"] is False
assert final["reajuste_umbrales"] is False
assert manifest["umbral_dias"] == K

with (DATA / "alarma_131_test.csv").open("rb") as f:
    hash_test = hashlib.file_digest(f, "sha256").hexdigest()

assert hash_test == final["hash_test"]

def cargar(split):
    path = DATA / ("alarma_131_" + split + ".csv")

    with path.open(encoding="utf-8-sig", newline="") as f:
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

        assert r["split"] == split

    return filas

datasets = dict(
    (s, cargar(s))
    for s in ["train", "validation", "test"]
)

assert len(datasets["train"]) == 19650
assert len(datasets["validation"]) == 5700
assert len(datasets["test"]) == 5275

def guardar(nombre, filas):
    with (TABLES / nombre).open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(filas[0].keys())
        )
        writer.writeheader()
        writer.writerows(filas)

    print("Generado:", nombre)

# 2. MODELO PRINCIPAL

def predecir(r, k=K):
    x = r["racha_cero"]
    return int(x is not None and x >= k)

def confusion(filas, k=K):
    tn = fp = fn = tp = 0

    for r in filas:
        real = r["objetivo"]
        pred = predecir(r, k)

        if real == 1 and pred == 1:
            tp += 1
        elif real == 1:
            fn += 1
        elif pred == 1:
            fp += 1
        else:
            tn += 1

    return tn, fp, fn, tp

def div(a, b):
    return a / b if b else 0.0

def metricas(tn, fp, fn, tp):
    return dict(
        accuracy=div(tn + tp, tn + fp + fn + tp),
        precision=div(tp, tp + fp),
        recall=div(tp, tp + fn),
        f1=div(2 * tp, 2 * tp + fp + fn),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp)
    )

referencias = dict(
    train=(19607, 4, 9, 30),
    validation=(5687, 1, 0, 12),
    test=(5263, 0, 0, 12)
)

print("\n1. REPRODUCCION DEL MODELO PRINCIPAL")
print("-" * 80)

for nombre, filas in datasets.items():
    matriz = confusion(filas)

    assert matriz == referencias[nombre]

    m = metricas(*matriz)

    print(
        "%-12s | F1=%.4f | TP=%d | FP=%d | FN=%d"
        % (nombre, m["f1"], m["tp"], m["fp"], m["fn"])
    )

# 3. BOOTSTRAP AGRUPADO POR CONTADOR

print("\n2. BOOTSTRAP AGRUPADO POR CONTADOR")
print("-" * 80)

rng = np.random.default_rng(SEED)

resultados_bootstrap = []
distribuciones = dict()

for nombre, filas in datasets.items():

    grupos = defaultdict(list)

    for r in filas:
        grupos[r["contador"]].append(r)

    matrices = np.array([
        confusion(grupos[c])
        for c in sorted(grupos)
    ], dtype=np.int64)

    M = len(matrices)

    contadores_positivos = int(
        np.sum(matrices[:, 2] + matrices[:, 3] > 0)
    )

    indices = rng.integers(0, M, size=(B, M))
    muestras = matrices[indices].sum(axis=1)

    tn, fp, fn, tp = muestras.T

    recall = np.full(B, np.nan)
    precision = np.full(B, np.nan)
    f1 = np.full(B, np.nan)

    np.divide(
        tp, tp + fn,
        out=recall,
        where=(tp + fn) > 0
    )

    np.divide(
        tp, tp + fp,
        out=precision,
        where=(tp + fp) > 0
    )

    np.divide(
        2 * tp, 2 * tp + fp + fn,
        out=f1,
        where=(2 * tp + fp + fn) > 0
    )

    print("\n" + nombre.upper())
    print("Contadores:", M)
    print("Contadores con eventos:", contadores_positivos)
    print("Replicaciones:", B)

    distribuciones[nombre] = f1[np.isfinite(f1)]

    for etiqueta, valores in [
        ("precision", precision),
        ("recall", recall),
        ("f1", f1)
    ]:

        validos = valores[np.isfinite(valores)]

        inferior, mediana, superior = np.quantile(
            validos, [0.025, 0.5, 0.975]
        )

        degenerado = bool(np.isclose(inferior, superior))

        resultados_bootstrap.append(dict(
            split=nombre,
            metrica=etiqueta,
            contadores=M,
            contadores_con_eventos=contadores_positivos,
            replicaciones=B,
            replicaciones_validas=len(validos),
            replicaciones_indefinidas=B-len(validos),
            media=float(np.mean(validos)),
            mediana=float(mediana),
            ic95_inferior=float(inferior),
            ic95_superior=float(superior),
            intervalo_degenerado=degenerado
        ))

        print(
            "%-10s | Mediana=%.4f | IC95=[%.4f, %.4f] | Validas=%d"
            % (
                etiqueta, mediana, inferior,
                superior, len(validos)
            )
        )

        if degenerado:
            print(
                "  ADVERTENCIA: intervalo degenerado."
                " No implica incertidumbre futura nula."
            )

guardar(
    "robustez_bootstrap_contadores.csv",
    resultados_bootstrap
)

# 4. SENSIBILIDAD DEL UMBRAL

print("\n3. SENSIBILIDAD DEL UMBRAL - TRAIN")
print("-" * 80)

sensibilidad = []

for k in range(20, 32):

    m = metricas(*confusion(datasets["train"], k))

    registro = dict(umbral=k)
    registro.update(m)
    sensibilidad.append(registro)

    marca = "MODELO PRINCIPAL" if k == K else ""

    print(
        "K=%2d | Precision=%.4f | Recall=%.4f | F1=%.4f | FP=%d | FN=%d | %s"
        % (
            k, m["precision"], m["recall"],
            m["f1"], m["fp"], m["fn"], marca
        )
    )

guardar(
    "robustez_sensibilidad_umbral_train.csv",
    sensibilidad
)

# 5. DIAGNOSTICO DE FALSOS NEGATIVOS

print("\n4. DIAGNOSTICO DE FALSOS NEGATIVOS - TRAIN")
print("-" * 80)

falsos_negativos = []
categorias = Counter()

for r in datasets["train"]:

    if r["objetivo"] != 1 or predecir(r) != 0:
        continue

    racha = r["racha_cero"]

    if racha is None:
        categoria = "consumo_faltante"

    elif not r["racha_inicio_conocido"]:
        categoria = "inicio_racha_incierto"

    elif racha >= 28:
        categoria = "cercano_al_umbral"

    else:
        categoria = "alarma_anticipada_al_umbral"

    categorias[categoria] += 1

    registro = dict(
        contador=r["contador"],
        zona=r["zona"],
        fecha_prediccion=r["fecha_prediccion"],
        fecha_objetivo=r["fecha_objetivo"],
        racha_cero=racha,
        inicio_conocido=r["racha_inicio_conocido"],
        consumo_t=r["consumo_t"],
        ceros_30d=r["ceros_30d"],
        validos_30d=r["validos_30d"],
        faltantes_30d=r["faltantes_30d"],
        categoria_descriptiva=categoria
    )

    falsos_negativos.append(registro)

    print(
        "%s | %s | Racha=%s | Inicio conocido=%d | %s"
        % (
            r["contador"], r["fecha_objetivo"],
            racha, r["racha_inicio_conocido"],
            categoria
        )
    )

assert len(falsos_negativos) == 9

print("\nCATEGORIAS DE ERRORES")

for categoria, cantidad in categorias.most_common():
    print(categoria + ":", cantidad)

guardar(
    "robustez_falsos_negativos_train.csv",
    falsos_negativos
)

# 6. COBERTURA DEL MODELO

print("\n5. COBERTURA DEL MODELO")
print("-" * 80)

cobertura = []

for nombre, filas in datasets.items():

    evaluables = [
        r for r in filas
        if r["racha_cero"] is not None
    ]

    faltantes = [
        r for r in filas
        if r["racha_cero"] is None
    ]

    positivos_faltantes = sum(
        r["objetivo"] for r in faltantes
    )

    inicio_incierto = sum(
        not r["racha_inicio_conocido"]
        for r in evaluables
    )

    m = metricas(*confusion(evaluables))

    porcentaje = 100 * len(evaluables) / len(filas)

    cobertura.append(dict(
        split=nombre,
        observaciones=len(filas),
        evaluables=len(evaluables),
        sin_racha=len(faltantes),
        cobertura_pct=porcentaje,
        positivos_sin_racha=positivos_faltantes,
        inicio_incierto=inicio_incierto,
        f1_casos_evaluables=m["f1"]
    ))

    print(
        "%-12s | Cobertura=%.4f%% | Sin racha=%d | Positivos sin racha=%d | F1=%.4f"
        % (
            nombre, porcentaje, len(faltantes),
            positivos_faltantes, m["f1"]
        )
    )

guardar("robustez_cobertura.csv", cobertura)

# 7. POLITICA OPERATIVA

print("\n6. POLITICA OPERATIVA")
print("-" * 80)

def estado_operativo(r):

    racha = r["racha_cero"]

    if racha is None:
        return "DATOS_INSUFICIENTES"

    if racha >= K:
        return "ALERTA_PREVENTIVA"

    if not r["racha_inicio_conocido"]:
        return "HISTORIAL_INCIERTO"

    if racha >= 25:
        return "VIGILANCIA"

    return "SIN_ALERTA_131"

politica = []

for nombre, filas in datasets.items():

    estados = Counter(
        estado_operativo(r) for r in filas
    )

    print("\n" + nombre.upper())

    for estado, cantidad in sorted(estados.items()):

        porcentaje = 100 * cantidad / len(filas)

        print(
            "%-24s | N=%6d | %.4f%%"
            % (estado, cantidad, porcentaje)
        )

        politica.append(dict(
            split=nombre,
            estado=estado,
            observaciones=cantidad,
            porcentaje=porcentaje
        ))

    assert sum(estados.values()) == len(filas)

    assert estados["ALERTA_PREVENTIVA"] == sum(
        predecir(r) for r in filas
    )

guardar("robustez_politica_operativa.csv", politica)

# 8. FIGURAS CIENTIFICAS

print("\n7. GENERACION DE FIGURAS")
print("-" * 80)

fig, ax = plt.subplots(figsize=(11, 6))

for metrica, color in [
    ("precision", "steelblue"),
    ("recall", "darkorange"),
    ("f1", "seagreen")
]:

    ax.plot(
        [r["umbral"] for r in sensibilidad],
        [r[metrica] for r in sensibilidad],
        marker="o",
        label=metrica,
        color=color
    )

ax.axvline(
    K,
    color="darkred",
    linestyle="--",
    label="Umbral congelado: 29"
)

ax.set_xticks(range(20, 32))
ax.set_ylim(0, 1.05)
ax.set_xlabel("Umbral de dias sin consumo")
ax.set_ylabel("Rendimiento")
ax.set_title("Sensibilidad del modelo - Entrenamiento")
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "10_sensibilidad_umbral.png",
    dpi=220
)

plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 6))

for posicion, nombre in enumerate(datasets):

    valores = distribuciones[nombre]

    inferior, mediana, superior = np.quantile(
        valores, [0.025, 0.5, 0.975]
    )

    ax.errorbar(
        mediana,
        posicion,
        xerr=[
            [mediana - inferior],
            [superior - mediana]
        ],
        fmt="o",
        capsize=6,
        markersize=8
    )

ax.set_yticks(range(len(datasets)))
ax.set_yticklabels(list(datasets))
ax.set_xlim(0, 1.05)
ax.set_xlabel("F1-Score")
ax.set_title("Bootstrap agrupado por contador - IC95")
ax.grid(axis="x", alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "11_bootstrap_contadores.png",
    dpi=220
)

plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 6))

ax.bar(
    [r["split"] for r in cobertura],
    [r["cobertura_pct"] for r in cobertura],
    color=["steelblue", "darkorange", "seagreen"]
)

ax.set_ylim(0, 105)
ax.set_ylabel("Cobertura (%)")
ax.set_title("Disponibilidad de la racha de consumo")

for i, r in enumerate(cobertura):
    ax.text(
        i, r["cobertura_pct"] + 1,
        "%.2f%%" % r["cobertura_pct"],
        ha="center"
    )

ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURES / "12_cobertura_modelo.png",
    dpi=220
)

plt.close(fig)

print("Tres figuras generadas correctamente.")

# 9. REPORTE CIENTIFICO

reporte = dict(
    modelo_principal="M2_Umbral_29",
    umbral=K,
    bootstrap_replicaciones=B,
    semilla=SEED,
    unidad_remuestreo="contador",
    bootstrap=resultados_bootstrap,
    cobertura=cobertura,
    categorias_falsos_negativos_train=dict(categorias),
    reentrenamiento=False,
    reajuste_umbral=False,
    validacion_externa=False,
    significado_oficial_alarma_confirmado=False,
    hash_test_verificado=True
)

with (REPORTS / "robustez_modelo.json").open(
    "w", encoding="utf-8"
) as f:

    json.dump(reporte, f, indent=4)

# 10. VALIDACIONES FINALES

print("\n8. VALIDACIONES INTERNAS")
print("-" * 80)

assert K == 29
assert len(resultados_bootstrap) == 9
assert len(sensibilidad) == 12
assert len(cobertura) == 3
assert len(falsos_negativos) == 9

assert confusion(datasets["test"]) == (
    5263, 0, 0, 12
)

assert sum(categorias.values()) == 9

for r in resultados_bootstrap:

    assert (
        r["replicaciones_validas"]
        + r["replicaciones_indefinidas"]
        == B
    )

    assert (
        0 <= r["ic95_inferior"]
        <= r["mediana"]
        <= r["ic95_superior"]
        <= 1
    )

print("Reproduccion del modelo original: OK")
print("Integridad del dataset test: OK")
print("Bootstrap agrupado: OK")
print("Sensibilidad exclusivamente en train: OK")
print("Diagnostico de errores: OK")
print("Politica operativa: OK")
print("Cobertura del modelo: OK")
print("Modelo congelado sin modificaciones: OK")
print("Reporte cientifico: OK")

print("\n" + "=" * 80)
print("ROBUSTEZ E INCERTIDUMBRE COMPLETADAS")
print("=" * 80)
