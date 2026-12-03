import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "consumo_agua_horario.csv"

total = 0
contadores = set()
zonas = set()
alarmas = Counter()
alarmas_zona = Counter()
contadores_131 = set()
dias_131 = set()

ceros = 0
positivos = 0
faltantes = 0
negativos = 0

fecha_min = None
fecha_max = None

with DATA.open(encoding="utf-8-sig", newline="") as archivo:
    reader = csv.DictReader(archivo)

    print("COLUMNAS:", reader.fieldnames)

    for row in reader:
        total += 1

        fecha = row["fecha_hora"]
        contador = row["contador"]
        zona = row["zona"]
        alarma = row["codigo_alarma_dia"].strip()

        contadores.add(contador)
        zonas.add(zona)

        fecha_min = fecha if fecha_min is None else min(fecha_min, fecha)
        fecha_max = fecha if fecha_max is None else max(fecha_max, fecha)

        alarma = str(int(float(alarma))) if alarma else "SIN CODIGO"
        alarmas[alarma] += 1

        if alarma != "131":
            continue

        alarmas_zona[zona] += 1
        contadores_131.add(contador)
        dias_131.add((contador, fecha[:10]))

        consumo = row["consumo_hora"].strip()

        if not consumo:
            faltantes += 1
        elif float(consumo) == 0:
            ceros += 1
        elif float(consumo) > 0:
            positivos += 1
        else:
            negativos += 1

print("\n" + "=" * 60)
print("WATER ALARM 131 - AUDITORIA INICIAL")
print("=" * 60)

print(f"Total registros: {total:,}")
print(f"Contadores: {len(contadores)}")
print(f"Zonas: {sorted(zonas)}")
print(f"Fecha inicial: {fecha_min}")
print(f"Fecha final: {fecha_max}")

print("\nDISTRIBUCION DE CODIGOS")

for codigo, cantidad in alarmas.most_common():
    print(f"{codigo:15} {cantidad:10,} | {cantidad/total:.2%}")

n131 = alarmas["131"]

print("\nANALISIS ALARMA 131")
print(f"Registros: {n131:,}")
print(f"Porcentaje: {n131/total:.2%}")
print(f"Contadores afectados: {len(contadores_131)}")
print(f"Dias-contador afectados: {len(dias_131)}")

print("\nCONSUMO DURANTE LA ALARMA")

for nombre, valor in [
    ("Consumo cero", ceros),
    ("Consumo positivo", positivos),
    ("Consumo negativo", negativos),
    ("Datos faltantes", faltantes)
]:
    print(f"{nombre:20} {valor:10,} | {valor/n131:.2%}")

print("\nDISTRIBUCION POR ZONAS")

for zona in sorted(zonas):
    cantidad = alarmas_zona[zona]
    print(f"{zona}: {cantidad:,} | {cantidad/n131:.2%}")

salida = ROOT / "outputs" / "tables" / "alarma_131_zonas.csv"

with salida.open("w", encoding="utf-8", newline="") as archivo:
    writer = csv.writer(archivo)
    writer.writerow(["zona", "registros_131", "porcentaje"])

    for zona in sorted(zonas):
        cantidad = alarmas_zona[zona]
        writer.writerow([zona, cantidad, cantidad/n131 * 100])

print("\nArchivo generado:", salida)
print("AUDITORIA COMPLETADA CORRECTAMENTE")
