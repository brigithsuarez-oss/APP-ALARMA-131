import csv
import math
import statistics
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "consumo_agua_horario.csv"
OUTPUT = ROOT / "data" / "consumo_agua_diario.csv"

grupos = defaultdict(list)

print("=" * 65)
print("WATER ALARM 131 - CONSOLIDACION DIARIA")
print("=" * 65)

with DATA.open(encoding="utf-8-sig", newline="") as f:

    reader = csv.DictReader(f)

    for row in reader:

        fecha = row["fecha_hora"][:10]
        contador = row["contador"]

        grupos[(contador, fecha)].append(row)

resultados = []

duplicados = 0
dias_incompletos = 0
alarmas_inconsistentes = 0
zonas_inconsistentes = 0
dias_sin_consumo_valido = 0

for (contador, fecha), registros in sorted(grupos.items()):

    horas = [r["fecha_hora"] for r in registros]

    duplicados += len(horas) - len(set(horas))

    if len(registros) != 24:
        dias_incompletos += 1

    zonas = set(r["zona"] for r in registros)

    if len(zonas) != 1:
        zonas_inconsistentes += 1
        continue

    zona = next(iter(zonas))

    codigos = set(
        str(int(float(r["codigo_alarma_dia"])))
        if r["codigo_alarma_dia"].strip()
        else "SIN_CODIGO"
        for r in registros
    )

    if len(codigos) != 1:
        alarmas_inconsistentes += 1
        continue

    alarma = next(iter(codigos))

    consumos = []

    for row in registros:

        valor = row["consumo_hora"].strip()

        if valor:
            numero = float(valor)

            if math.isfinite(numero):
                consumos.append(numero)

    n_validos = len(consumos)
    n_faltantes = len(registros) - n_validos

    horas_cero = sum(x == 0 for x in consumos)
    horas_positivas = sum(x > 0 for x in consumos)

    if n_validos == 0:
        dias_sin_consumo_valido += 1

    consumo_total = sum(consumos) if n_validos == 24 else ""

    consumo_medio = (
        statistics.mean(consumos) if consumos else ""
    )

    consumo_maximo = max(consumos) if consumos else ""
    consumo_minimo = min(consumos) if consumos else ""

    desviacion = (
        statistics.pstdev(consumos) if consumos else ""
    )

    proporcion_ceros = (
        horas_cero / n_validos if n_validos else ""
    )

    resultados.append({
        "fecha": fecha,
        "contador": contador,
        "zona": zona,
        "registros_horarios": len(registros),
        "horas_validas": n_validos,
        "horas_faltantes": n_faltantes,
        "consumo_total": consumo_total,
        "consumo_medio": consumo_medio,
        "consumo_maximo": consumo_maximo,
        "consumo_minimo": consumo_minimo,
        "desviacion_consumo": desviacion,
        "horas_consumo_cero": horas_cero,
        "horas_consumo_positivo": horas_positivas,
        "proporcion_ceros": proporcion_ceros,
        "consumo_completo": int(n_validos == 24),
        "codigo_alarma": alarma,
        "alarma_131": int(alarma == "131")
    })

with OUTPUT.open("w", encoding="utf-8", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(resultados[0].keys())
    )

    writer.writeheader()
    writer.writerows(resultados)

print("\nAUDITORIA DE CALIDAD")
print(f"Observaciones diarias: {len(resultados):,}")
print(f"Registros duplicados: {duplicados}")
print(f"Dias con numero incorrecto de horas: {dias_incompletos}")
print(f"Alarmas inconsistentes: {alarmas_inconsistentes}")
print(f"Zonas inconsistentes: {zonas_inconsistentes}")
print(f"Dias sin consumo valido: {dias_sin_consumo_valido:,}")

completos = [
    r for r in resultados
    if r["consumo_completo"] == 1
]

print(f"Dias con consumo completo: {len(completos):,}")

print("\nDISTRIBUCION DIARIA DE ALARMAS")

distribucion = Counter(
    r["codigo_alarma"] for r in resultados
)

for codigo, cantidad in distribucion.most_common():

    print(
        f"{codigo:15} {cantidad:10,} | "
        f"{cantidad / len(resultados):.2%}"
    )

print("\nINCIDENCIA DE ALARMA 131 POR ZONA")

for zona in sorted(set(r["zona"] for r in resultados)):

    datos_zona = [
        r for r in resultados
        if r["zona"] == zona
    ]

    casos = sum(r["alarma_131"] for r in datos_zona)

    print(
        f"{zona}: Total={len(datos_zona):,} | "
        f"Alarma 131={casos:,} | "
        f"Incidencia={casos / len(datos_zona):.2%}"
    )

print("\nRELACION ENTRE CONSUMO CERO Y ALARMA 131")

print("Solo dias con 24 consumos validos")

for clase in [0, 1]:

    seleccion = [
        r for r in completos
        if r["alarma_131"] == clase
    ]

    ceros = sum(
        r["consumo_total"] == 0 for r in seleccion
    )

    print(
        f"Alarma={clase} | "
        f"Dias={len(seleccion):,} | "
        f"Consumo cero={ceros:,} | "
        f"Porcentaje={ceros / len(seleccion):.2%}"
    )

print("\nArchivo generado:", OUTPUT)

print("\nCONSOLIDACION COMPLETADA CORRECTAMENTE")
