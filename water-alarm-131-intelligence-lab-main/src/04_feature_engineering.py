import csv
import math
import statistics

from pathlib import Path
from datetime import date, timedelta
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "consumo_agua_diario.csv"
OUTPUT = ROOT / "data" / "alarma_131_predictivo.csv"
TABLES = ROOT / "outputs" / "tables"

WINDOWS = [3, 7, 14, 21, 30]

TRAIN_END = date(2025, 8, 31)
VALID_END = date(2025, 10, 31)

def guardar(path, rows):
    if not rows:
        raise ValueError("No existen observaciones para guardar")

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

def split_temporal(fecha):
    if fecha <= TRAIN_END:
        return "train"

    if fecha <= VALID_END:
        return "validation"

    return "test"

def formato(valor):
    return "" if valor is None else valor

print("=" * 75)
print("WATER ALARM 131 - INGENIERIA DE CARACTERISTICAS")
print("=" * 75)

# ============================================================
# 1. CARGA DEL DATASET DIARIO
# ============================================================

with DATA.open(encoding="utf-8-sig", newline="") as f:
    datos = list(csv.DictReader(f))

por_contador = defaultdict(list)

for r in datos:

    r["fecha"] = date.fromisoformat(r["fecha"])
    r["alarma_131"] = int(r["alarma_131"])

    r["consumo_total"] = (
        float(r["consumo_total"])
        if r["consumo_total"] != ""
        else None
    )

    por_contador[r["contador"]].append(r)

print(f"\nObservaciones originales: {len(datos):,}")
print(f"Contadores: {len(por_contador)}")

# ============================================================
# 2. INGENIERIA DE CARACTERISTICAS
# ============================================================

resultados = []

excluidos_alarma_activa = 0
excluidos_sin_dia_siguiente = 0

for contador, filas in sorted(por_contador.items()):

    filas.sort(key=lambda r: r["fecha"])

    historial = {}

    racha = 0
    inicio_conocido = False

    for i, actual in enumerate(filas):

        fecha = actual["fecha"]
        consumo = actual["consumo_total"]

        if i == 0 or fecha - filas[i-1]["fecha"] != timedelta(days=1):
            racha = 0
            inicio_conocido = False

        historial[fecha] = consumo

        if consumo is None:

            racha = 0
            inicio_conocido = False
            racha_actual = None

        elif consumo == 0:

            racha += 1
            racha_actual = racha

        else:

            racha = 0
            inicio_conocido = True
            racha_actual = 0

        # El objetivo necesita un dia siguiente observado.

        if i + 1 == len(filas):

            excluidos_sin_dia_siguiente += 1
            continue

        siguiente = filas[i+1]

        if siguiente["fecha"] - fecha != timedelta(days=1):

            excluidos_sin_dia_siguiente += 1
            continue

        # Estudiamos aparicion de alarmas.
        # Excluimos los dias que ya tienen codigo 131.

        if actual["alarma_131"] == 1:

            excluidos_alarma_activa += 1
            continue

        row = {
            "contador": contador,
            "zona": actual["zona"],
            "fecha_prediccion": fecha.isoformat(),
            "fecha_objetivo": siguiente["fecha"].isoformat(),
            "split": split_temporal(siguiente["fecha"]),
            "consumo_t": formato(consumo),
            "consumo_faltante_t": int(consumo is None),
            "racha_cero": formato(racha_actual),
            "racha_inicio_conocido": int(inicio_conocido),
            "dia_semana": fecha.weekday(),
            "mes": fecha.month,
            "dia_semana_sin": math.sin(
                2 * math.pi * fecha.weekday() / 7
            ),
            "dia_semana_cos": math.cos(
                2 * math.pi * fecha.weekday() / 7
            ),
            "mes_sin": math.sin(
                2 * math.pi * (fecha.month - 1) / 12
            ),
            "mes_cos": math.cos(
                2 * math.pi * (fecha.month - 1) / 12
            )
        }

        # Retardos: informacion exclusivamente pasada.

        for lag in [1, 2, 3, 7, 14, 21, 30]:

            valor = historial.get(
                fecha - timedelta(days=lag)
            )

            row[f"lag_{lag}d"] = formato(valor)

        # Ventanas temporales retrospectivas.

        for w in WINDOWS:

            valores = [
                historial.get(fecha - timedelta(days=k))
                for k in range(w)
            ]

            validos = [
                v for v in valores if v is not None
            ]

            n_validos = len(validos)
            n_ceros = sum(v == 0 for v in validos)

            row[f"media_{w}d"] = (
                statistics.mean(validos)
                if validos else ""
            )

            row[f"std_{w}d"] = (
                statistics.pstdev(validos)
                if validos else ""
            )

            row[f"min_{w}d"] = (
                min(validos) if validos else ""
            )

            row[f"max_{w}d"] = (
                max(validos) if validos else ""
            )

            row[f"ceros_{w}d"] = n_ceros
            row[f"validos_{w}d"] = n_validos
            row[f"faltantes_{w}d"] = w - n_validos

            row[f"prop_ceros_{w}d"] = (
                n_ceros / n_validos
                if n_validos else ""
            )

        # La unica informacion futura es la etiqueta.

        row["objetivo"] = siguiente["alarma_131"]

        resultados.append(row)

resultados.sort(
    key=lambda r: (
        r["fecha_objetivo"],
        r["contador"]
    )
)

guardar(OUTPUT, resultados)

print("\n1. DATASET PREDICTIVO")
print("-" * 75)

total = len(resultados)
positivos = sum(r["objetivo"] for r in resultados)
negativos = total - positivos

print(f"Observaciones predictivas: {total:,}")
print(f"Columnas totales: {len(resultados[0])}")
print(f"Nuevas alarmas: {positivos:,}")
print(f"Casos negativos: {negativos:,}")
print(f"Prevalencia: {positivos / total:.4%}")
print(f"Excluidos por alarma activa: {excluidos_alarma_activa:,}")
print(f"Excluidos sin dia siguiente: {excluidos_sin_dia_siguiente:,}")

# ============================================================
# 3. DIVISION TEMPORAL
# ============================================================

print("\n2. DIVISION TEMPORAL")
print("-" * 75)

resumen_split = []

for nombre in ["train", "validation", "test"]:

    filas = [
        r for r in resultados
        if r["split"] == nombre
    ]

    n = len(filas)
    casos = sum(r["objetivo"] for r in filas)

    if not filas:
        raise ValueError(f"Particion vacia: {nombre}")

    prevalencia = casos / n

    resumen_split.append({
        "split": nombre,
        "fecha_inicial": min(
            r["fecha_objetivo"] for r in filas
        ),
        "fecha_final": max(
            r["fecha_objetivo"] for r in filas
        ),
        "observaciones": n,
        "positivos": casos,
        "negativos": n - casos,
        "prevalencia_pct": 100 * prevalencia
    })

    print(
        f"{nombre.upper():12} | "
        f"N={n:6,} | "
        f"Positivos={casos:3} | "
        f"Prevalencia={prevalencia:.4%}"
    )

    guardar(
        ROOT / "data" / f"alarma_131_{nombre}.csv",
        filas
    )

guardar(
    TABLES / "feature_resumen_split.csv",
    resumen_split
)

# ============================================================
# 4. INVESTIGACION DEL UMBRAL DE INACTIVIDAD
# Solo entrenamiento.
# ============================================================

print("\n3. RIESGO POR RACHA EXACTA - TRAIN")
print("-" * 75)

rachas = defaultdict(lambda: [0, 0])

for r in resultados:

    if r["split"] != "train":
        continue

    if r["racha_cero"] == "":
        continue

    if not r["racha_inicio_conocido"]:
        continue

    k = int(r["racha_cero"])

    rachas[k][0] += 1
    rachas[k][1] += r["objetivo"]

tabla = []

for k, (n, casos) in sorted(rachas.items()):

    riesgo = casos / n

    tabla.append({
        "dias_sin_consumo": k,
        "observaciones": n,
        "nuevas_alarmas": casos,
        "riesgo_pct": 100 * riesgo
    })

    print(
        f"Racha={k:3} dias | "
        f"N={n:6,} | "
        f"Alarmas={casos:3} | "
        f"Riesgo={riesgo:7.3%}"
    )

guardar(
    TABLES / "feature_riesgo_racha_exacta_train.csv",
    tabla
)

# ============================================================
# 5. AUDITORIA DE VARIABLES FALTANTES
# Solo entrenamiento.
# ============================================================

print("\n4. VARIABLES CON DATOS FALTANTES - TRAIN")
print("-" * 75)

train = [
    r for r in resultados
    if r["split"] == "train"
]

faltantes = []

for columna in resultados[0]:

    n = sum(
        r[columna] == "" for r in train
    )

    if n:

        faltantes.append({
            "variable": columna,
            "faltantes": n,
            "porcentaje": 100 * n / len(train)
        })

faltantes.sort(
    key=lambda r: r["faltantes"],
    reverse=True
)

for r in faltantes[:15]:

    print(
        f"{r['variable']:25} | "
        f"N={r['faltantes']:6,} | "
        f"{r['porcentaje']:.2f}%"
    )

if faltantes:

    guardar(
        TABLES / "feature_datos_faltantes_train.csv",
        faltantes
    )

# ============================================================
# 6. VALIDACIONES CIENTIFICAS
# ============================================================

print("\n5. VALIDACIONES INTERNAS")
print("-" * 75)

assert total == 30625
assert positivos == 63

assert (
    total
    + excluidos_alarma_activa
    + excluidos_sin_dia_siguiente
    == len(datos)
)

assert len({
    (r["contador"], r["fecha_objetivo"])
    for r in resultados
}) == total

for r in resultados:

    f0 = date.fromisoformat(
        r["fecha_prediccion"]
    )

    f1 = date.fromisoformat(
        r["fecha_objetivo"]
    )

    assert f1 - f0 == timedelta(days=1)
    assert r["split"] == split_temporal(f1)

    for w in WINDOWS:

        assert (
            r[f"validos_{w}d"]
            + r[f"faltantes_{w}d"]
            == w
        )

        assert (
            r[f"ceros_{w}d"]
            <= r[f"validos_{w}d"]
        )

assert max(
    r["fecha_objetivo"]
    for r in resultados if r["split"] == "train"
) < min(
    r["fecha_objetivo"]
    for r in resultados if r["split"] == "validation"
)

assert max(
    r["fecha_objetivo"]
    for r in resultados if r["split"] == "validation"
) < min(
    r["fecha_objetivo"]
    for r in resultados if r["split"] == "test"
)

print("Conservacion de observaciones: OK")
print("Conservacion de nuevas alarmas: OK")
print("Ausencia de duplicados: OK")
print("Horizonte de un dia calendario: OK")
print("Separacion cronologica: OK")
print("Consistencia de ventanas: OK")

# ============================================================
# 7. VISUALIZACION DEL UMBRAL
# ============================================================

try:

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

except ImportError:

    print("\nMatplotlib no disponible.")

else:

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(
        [r["dias_sin_consumo"] for r in tabla],
        [r["riesgo_pct"] for r in tabla],
        color="steelblue",
        edgecolor="black"
    )

    ax.set_title(
        "Riesgo de nueva alarma 131 por inactividad - Train"
    )

    ax.set_xlabel("Dias consecutivos sin consumo")
    ax.set_ylabel("Probabilidad empirica (%)")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        ROOT / "outputs" / "figures" /
        "05_riesgo_racha_exacta_train.png",
        dpi=220
    )

    plt.close(fig)

print("\nArchivo generado:", OUTPUT)

print("\n" + "=" * 75)
print("INGENIERIA DE CARACTERISTICAS COMPLETADA")
print("=" * 75)
