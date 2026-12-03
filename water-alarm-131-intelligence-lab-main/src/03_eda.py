import csv
import statistics
from pathlib import Path
from datetime import date, timedelta
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "consumo_agua_diario.csv"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"

TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

def porcentaje(a, b):
    return 100 * a / b if b else 0

def guardar(nombre, datos):
    if not datos:
        return

    ruta = TABLES / nombre

    with ruta.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(datos[0].keys())
        )
        writer.writeheader()
        writer.writerows(datos)

    print("Generado:", ruta.name)

with DATA.open(encoding="utf-8-sig", newline="") as f:
    datos = list(csv.DictReader(f))

for r in datos:
    r["fecha"] = date.fromisoformat(r["fecha"])
    r["alarma_131"] = int(r["alarma_131"])

    r["consumo_total"] = (
        float(r["consumo_total"])
        if r["consumo_total"] != ""
        else None
    )

por_contador = defaultdict(list)
por_mes = defaultdict(list)

for r in datos:
    por_contador[r["contador"]].append(r)
    por_mes[r["fecha"].strftime("%Y-%m")].append(r)

print("=" * 75)
print("WATER ALARM 131 - ANALISIS EXPLORATORIO")
print("=" * 75)

# ============================================================
# 1. DISTRIBUCION MENSUAL
# ============================================================

print("\n1. DISTRIBUCION MENSUAL")
print("-" * 75)

mensual = []

for mes, filas in sorted(por_mes.items()):

    total = len(filas)
    alarmas = sum(r["alarma_131"] for r in filas)

    incidencia = porcentaje(alarmas, total)

    mensual.append({
        "mes": mes,
        "observaciones": total,
        "alarmas_131": alarmas,
        "incidencia_pct": incidencia
    })

    print(
        f"{mes} | Dias={total:5,} | "
        f"Alarmas={alarmas:4,} | "
        f"Incidencia={incidencia:6.2f}%"
    )

guardar("eda_distribucion_mensual.csv", mensual)

# ============================================================
# 2. ANALISIS POR CONTADOR
# ============================================================

print("\n2. CONTADORES CON MAYOR INCIDENCIA")
print("-" * 75)

ranking = []

for contador, filas in por_contador.items():

    total = len(filas)
    alarmas = sum(r["alarma_131"] for r in filas)

    validos = [
        r for r in filas
        if r["consumo_total"] is not None
    ]

    ceros = sum(
        r["consumo_total"] == 0
        for r in validos
    )

    ranking.append({
        "contador": contador,
        "zona": filas[0]["zona"],
        "dias_observados": total,
        "dias_alarma": alarmas,
        "incidencia_pct": porcentaje(alarmas, total),
        "dias_consumo_valido": len(validos),
        "dias_consumo_cero": ceros,
        "consumo_cero_pct": porcentaje(ceros, len(validos))
    })

ranking.sort(
    key=lambda r: r["incidencia_pct"],
    reverse=True
)

for r in ranking[:15]:

    print(
        f"{r['contador']} | {r['zona']} | "
        f"Alarmas={r['dias_alarma']:3} | "
        f"Incidencia={r['incidencia_pct']:6.2f}%"
    )

guardar("eda_ranking_contadores.csv", ranking)

# ============================================================
# 3. EPISODIOS CONSECUTIVOS DE ALARMA
# ============================================================

print("\n3. EPISODIOS DE ALARMA 131")
print("-" * 75)

episodios = []

for contador, filas in por_contador.items():

    filas.sort(key=lambda r: r["fecha"])

    i = 0

    while i < len(filas):

        if filas[i]["alarma_131"] == 0:
            i += 1
            continue

        inicio = i

        while i + 1 < len(filas):

            actual = filas[i]
            siguiente = filas[i + 1]

            consecutivo = (
                siguiente["fecha"] - actual["fecha"]
                == timedelta(days=1)
            )

            if consecutivo and siguiente["alarma_131"] == 1:
                i += 1
            else:
                break

        fin = i

        inicio_incierto = (
            inicio == 0
            or filas[inicio]["fecha"]
            - filas[inicio - 1]["fecha"]
            != timedelta(days=1)
        )

        fin_incierto = (
            fin == len(filas) - 1
            or filas[fin + 1]["fecha"]
            - filas[fin]["fecha"]
            != timedelta(days=1)
        )

        episodios.append({
            "contador": contador,
            "zona": filas[inicio]["zona"],
            "inicio": filas[inicio]["fecha"].isoformat(),
            "fin": filas[fin]["fecha"].isoformat(),
            "duracion_observada_dias": fin - inicio + 1,
            "inicio_incierto": int(inicio_incierto),
            "fin_incierto": int(fin_incierto)
        })

        i += 1

duraciones = [
    e["duracion_observada_dias"]
    for e in episodios
]

completos = [
    e for e in episodios
    if not e["inicio_incierto"]
    and not e["fin_incierto"]
]

if duraciones:
    print(f"Episodios observados: {len(episodios):,}")
    print(f"Episodios completos: {len(completos):,}")
    print(f"Duracion media observada: {statistics.mean(duraciones):.2f}")
    print(f"Duracion mediana observada: {statistics.median(duraciones):.2f}")
    print(f"Duracion minima observada: {min(duraciones)}")
    print(f"Duracion maxima observada: {max(duraciones)}")
    print(f"Dias acumulados: {sum(duraciones):,}")

episodios.sort(
    key=lambda e: e["duracion_observada_dias"],
    reverse=True
)

print("\nEPISODIOS MAS LARGOS")

for e in episodios[:10]:

    print(
        f"{e['contador']} | "
        f"{e['inicio']} -> {e['fin']} | "
        f"{e['duracion_observada_dias']} dias"
    )

guardar("eda_episodios_alarma_131.csv", episodios)

# ============================================================
# 4. TRANSICIONES TEMPORALES
# ============================================================

print("\n4. TRANSICIONES ENTRE DIAS CONSECUTIVOS")
print("-" * 75)

transiciones = Counter()

for contador, filas in por_contador.items():

    for anterior, siguiente in zip(filas, filas[1:]):

        if siguiente["fecha"] - anterior["fecha"] != timedelta(days=1):
            continue

        origen = anterior["alarma_131"]
        destino = siguiente["alarma_131"]

        transiciones[(origen, destino)] += 1

tabla_transiciones = []

for origen in [0, 1]:

    total = sum(
        transiciones[(origen, destino)]
        for destino in [0, 1]
    )

    for destino in [0, 1]:

        cantidad = transiciones[(origen, destino)]
        probabilidad = porcentaje(cantidad, total)

        tabla_transiciones.append({
            "estado_actual": origen,
            "estado_siguiente": destino,
            "observaciones": cantidad,
            "probabilidad_pct": probabilidad
        })

        print(
            f"{origen} -> {destino} | "
            f"N={cantidad:6,} | "
            f"P={probabilidad:6.2f}%"
        )

guardar(
    "eda_transiciones_temporales.csv",
    tabla_transiciones
)

# ============================================================
# 5. DIAS CONSECUTIVOS SIN CONSUMO
# ============================================================

print("\n5. RACHAS SIN CONSUMO Y APARICION DE ALARMA")
print("-" * 75)

grupos = defaultdict(lambda: [0, 0])

orden = [
    "0",
    "1",
    "2",
    "3",
    "4-7",
    "8-14",
    "15-30",
    "31+"
]

def categoria(racha):

    if racha <= 3:
        return str(racha)

    if racha <= 7:
        return "4-7"

    if racha <= 14:
        return "8-14"

    if racha <= 30:
        return "15-30"

    return "31+"

for contador, filas in por_contador.items():

    racha = 0

    for i, actual in enumerate(filas):

        if i > 0:
            if actual["fecha"] - filas[i-1]["fecha"] != timedelta(days=1):
                racha = 0

        consumo = actual["consumo_total"]

        if consumo is None:
            racha = 0
            continue

        if consumo == 0:
            racha += 1
        else:
            racha = 0

        if i + 1 == len(filas):
            continue

        siguiente = filas[i+1]

        if siguiente["fecha"] - actual["fecha"] != timedelta(days=1):
            continue

        # Solo dias sin codigo 131 actual.
        # Estudiamos aparicion, no persistencia.

        if actual["alarma_131"] == 1:
            continue

        grupo = categoria(racha)

        grupos[grupo][0] += 1
        grupos[grupo][1] += siguiente["alarma_131"]

riesgo = []

for grupo in orden:

    total, alarmas = grupos[grupo]

    probabilidad = (
        porcentaje(alarmas, total)
        if total else None
    )

    riesgo.append({
        "dias_consecutivos_sin_consumo": grupo,
        "observaciones": total,
        "nuevas_alarmas": alarmas,
        "probabilidad_pct": probabilidad
    })

    texto = (
        f"{probabilidad:.2f}%"
        if probabilidad is not None
        else "SIN DATOS"
    )

    print(
        f"Racha={grupo:5} | "
        f"N={total:6,} | "
        f"Nuevas alarmas={alarmas:4} | "
        f"P={texto}"
    )

guardar("eda_riesgo_por_racha.csv", riesgo)

# ============================================================
# 6. VALIDACIONES
# ============================================================

print("\n6. VALIDACIONES INTERNAS")
print("-" * 75)

total_alarmas = sum(r["alarma_131"] for r in datos)

assert sum(duraciones) == total_alarmas
assert sum(r["alarmas_131"] for r in mensual) == total_alarmas
assert sum(r["dias_alarma"] for r in ranking) == total_alarmas
assert sum(r["observaciones"] for r in mensual) == len(datos)

print("Conservacion de observaciones: OK")
print("Conservacion de alarmas mensuales: OK")
print("Conservacion de alarmas por contador: OK")
print("Conservacion de alarmas en episodios: OK")

# ============================================================
# 7. VISUALIZACIONES
# ============================================================

print("\n7. GENERACION DE FIGURAS")
print("-" * 75)

try:
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

except ImportError:

    print("Matplotlib no esta instalado.")
    print("Las tablas fueron generadas correctamente.")
    print("No es necesario instalar nada ahora.")

else:

    plt.figure(figsize=(12, 6))

    plt.plot(
        [r["mes"] for r in mensual],
        [r["incidencia_pct"] for r in mensual],
        marker="o",
        linewidth=2
    )

    plt.title("Incidencia mensual - Alarma 131")
    plt.ylabel("Incidencia (%)")
    plt.xlabel("Mes")
    plt.xticks(rotation=45)
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        FIGURES / "01_incidencia_mensual.png",
        dpi=200
    )

    plt.close()

    top = ranking[:15][::-1]

    plt.figure(figsize=(10, 7))

    plt.barh(
        [r["contador"] for r in top],
        [r["incidencia_pct"] for r in top]
    )

    plt.title("Contadores con mayor incidencia")
    plt.xlabel("Incidencia (%)")
    plt.tight_layout()

    plt.savefig(
        FIGURES / "02_ranking_contadores.png",
        dpi=200
    )

    plt.close()

    if duraciones:

        plt.figure(figsize=(10, 6))

        plt.hist(
            duraciones,
            bins=20,
            edgecolor="black"
        )

        plt.title("Duracion observada de episodios")
        plt.xlabel("Dias")
        plt.ylabel("Frecuencia")
        plt.tight_layout()

        plt.savefig(
            FIGURES / "03_duracion_episodios.png",
            dpi=200
        )

        plt.close()

    riesgo_valido = [
        r for r in riesgo
        if r["observaciones"] > 0
    ]

    plt.figure(figsize=(10, 6))

    plt.bar(
        [r["dias_consecutivos_sin_consumo"] for r in riesgo_valido],
        [r["probabilidad_pct"] for r in riesgo_valido]
    )

    plt.title("Aparicion de alarma segun racha sin consumo")
    plt.xlabel("Dias consecutivos sin consumo")
    plt.ylabel("Probabilidad empirica (%)")
    plt.tight_layout()

    plt.savefig(
        FIGURES / "04_riesgo_por_racha.png",
        dpi=200
    )

    plt.close()

    print("Figuras generadas correctamente.")

print("\n" + "=" * 75)
print("ANALISIS EXPLORATORIO COMPLETADO")
print("=" * 75)
