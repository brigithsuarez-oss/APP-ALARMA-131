import json
from pathlib import Path
from datetime import timedelta

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
REPORTS = ROOT / "reports"

K = 29

@st.cache_data
def tabla(nombre):
    return pd.read_csv(TABLES / nombre)

@st.cache_data
def reporte(nombre):
    with (REPORTS / nombre).open(encoding="utf-8") as f:
        return json.load(f)

@st.cache_data
def cargar_diario():
    df = pd.read_csv(DATA / "consumo_agua_diario.csv")
    df["fecha"] = pd.to_datetime(df["fecha"])
    return df.sort_values(["contador", "fecha"])

@st.cache_data
def construir_monitor():
    df = cargar_diario()
    registros = []

    for contador, grupo in df.groupby("contador"):
        racha = 0
        conocido = False
        anterior = None

        for r in grupo.itertuples(index=False):
            fecha = r.fecha
            consumo = r.consumo_total

            if anterior is None or fecha-anterior != timedelta(days=1):
                racha = 0
                conocido = False

            anterior = fecha

            if pd.isna(consumo):
                racha = 0
                conocido = False
                valor = None

            elif consumo == 0:
                racha += 1
                valor = racha

            else:
                racha = 0
                conocido = True
                valor = 0

            if r.alarma_131 == 1:
                estado = "ALARMA ACTIVA"

            elif valor is None:
                estado = "DATOS INSUFICIENTES"

            elif valor >= K:
                estado = "ALERTA PREVENTIVA"

            elif not conocido:
                estado = "HISTORIAL INCIERTO"

            elif valor >= 25:
                estado = "VIGILANCIA"

            else:
                estado = "SIN ALERTA 131"

            registros.append(dict(
                fecha=fecha,
                contador=contador,
                zona=r.zona,
                consumo=consumo,
                racha_cero=valor,
                inicio_conocido=int(conocido),
                alarma_actual=r.alarma_131,
                estado=estado
            ))

    return pd.DataFrame(registros)

def verificar_monitor(monitor):
    pred = pd.read_csv(DATA / "alarma_131_predictivo.csv")
    pred["fecha_prediccion"] = pd.to_datetime(
        pred["fecha_prediccion"]
    )

    unido = pred.merge(
        monitor,
        left_on=["contador", "fecha_prediccion"],
        right_on=["contador", "fecha"],
        suffixes=("_original", "_monitor"),
        validate="one_to_one"
    )

    assert len(unido) == 30625
    assert unido["alarma_actual"].eq(0).all()

    assert unido["racha_cero_original"].fillna(-1).eq(
        unido["racha_cero_monitor"].fillna(-1)
    ).all()

    assert unido["racha_inicio_conocido"].eq(
        unido["inicio_conocido"]
    ).all()

    return len(unido)

def figura(nombre):
    ruta = FIGURES / nombre
    if ruta.exists():
        st.image(str(ruta))

def main():
    st.set_page_config(
        page_title="Water Alarm 131 Intelligence Lab",
        page_icon="💧",
        layout="wide"
    )

    st.title("💧 Water Alarm 131 Intelligence Lab")
    st.caption("Analisis predictivo | Ciencia de Datos | Version 1.0")

    diario = cargar_diario()
    monitor = construir_monitor()

    final = reporte("evaluacion_final.json")
    base = final["resultado_principal"]

    st.sidebar.header("Water Intelligence")
    st.sidebar.info("Modelo principal: umbral de 29 dias")
    st.sidebar.write("Horizonte: dia calendario siguiente")
    st.sidebar.write("Datos historicos de 2025")
    st.sidebar.warning(
        "Prototipo retrospectivo. Sin conexion a contadores en vivo."
    )

    tabs = st.tabs([
        "Resumen ejecutivo",
        "Exploracion",
        "Modelos",
        "Monitor",
        "Laboratorio",
        "Robustez"
    ])

    # 1. RESUMEN EJECUTIVO

    with tabs[0]:
        st.header("Resumen ejecutivo")

        c = st.columns(4)

        c[0].metric(
            "Registros horarios",
            format(int(diario["registros_horarios"].sum()), ",")
        )

        c[1].metric("Contadores", diario["contador"].nunique())
        c[2].metric("Dias-contador", format(len(diario), ","))
        c[3].metric("Episodios", len(tabla(
            "eda_episodios_alarma_131.csv"
        )))

        st.subheader("Rendimiento del modelo principal en test")

        c = st.columns(4)

        for columna, nombre, clave in zip(
            c,
            ["Precision", "Recall", "F1-Score", "Accuracy"],
            ["precision", "recall", "f1", "accuracy"]
        ):
            columna.metric(nombre, format(base[clave], ".2%"))

        st.info(
            "El rendimiento perfecto corresponde a 12 nuevas "
            "alarmas observadas en noviembre y diciembre de 2025. "
            "No garantiza rendimiento futuro."
        )

        figura("01_incidencia_mensual.png")

        st.subheader("Distribucion por zona")

        zonas = diario.groupby("zona").agg(
            observaciones=("alarma_131", "size"),
            alarmas=("alarma_131", "sum")
        )

        zonas["incidencia_pct"] = (
            100 * zonas["alarmas"] / zonas["observaciones"]
        )

        st.dataframe(zonas.round(3))
        st.bar_chart(zonas["incidencia_pct"])

    # 2. EXPLORACION DE DATOS

    with tabs[1]:
        st.header("Analisis exploratorio")

        mensual = tabla("eda_distribucion_mensual.csv")
        st.line_chart(mensual.set_index("mes")["incidencia_pct"])
        st.dataframe(mensual)

        st.subheader("Ranking de contadores")

        ranking = tabla("eda_ranking_contadores.csv")

        zona = st.selectbox(
            "Filtrar zona",
            ["Todas"] + sorted(ranking["zona"].unique()),
            key="eda_zona"
        )

        if zona != "Todas":
            ranking = ranking[ranking["zona"] == zona]

        st.dataframe(ranking.round(3))

        st.subheader("Episodios de alarma")

        episodios = tabla("eda_episodios_alarma_131.csv")
        st.dataframe(episodios)

        figura("03_duracion_episodios.png")

        st.subheader("Matriz de transicion temporal")

        transiciones = tabla("eda_transiciones_temporales.csv")

        matriz = transiciones.pivot(
            index="estado_actual",
            columns="estado_siguiente",
            values="probabilidad_pct"
        )

        st.dataframe(matriz.round(4))
        figura("05_riesgo_racha_exacta_train.png")

    # 3. MODELOS PREDICTIVOS

    with tabs[2]:
        st.header("Comparacion de modelos")

        st.success(
            "Modelo seleccionado: regla matematica de 29 dias."
        )

        st.latex(
            r"\widehat Y_{i,t+1}=\mathbb{1}_{\{R_{i,t}\geq29\}}"
        )

        comparacion = tabla("final_validacion_vs_test.csv")

        st.bar_chart(
            comparacion.set_index("modelo")[
                ["f1_validacion", "f1_test"]
            ]
        )

        st.dataframe(comparacion.round(4))

        st.subheader("Evaluacion final")

        st.dataframe(
            tabla("final_resultados_test.csv").round(4)
        )

        figura("08_matriz_confusion_test.png")

        st.subheader("Estudio de ablacion")

        st.dataframe(tabla("ml_ablacion.csv").round(4))
        figura("07_ml_ablacion.png")

    # 4. MONITOR HISTORICO DE CONTADORES

    with tabs[3]:
        st.header("Monitor de contadores")

        fecha = st.date_input(
            "Fecha de observacion",
            value=diario["fecha"].max().date(),
            min_value=diario["fecha"].min().date(),
            max_value=diario["fecha"].max().date()
        )

        fecha = pd.Timestamp(fecha)

        disponible = monitor[monitor["fecha"] <= fecha]

        corte = (
            disponible.sort_values("fecha")
            .groupby("contador")
            .tail(1)
            .copy()
        )

        corte["dias_sin_registro"] = (
            fecha-corte["fecha"]
        ).dt.days

        corte.loc[
            corte["dias_sin_registro"] > 0, "estado"
        ] = "SIN REGISTRO ACTUAL"

        c = st.columns(4)

        c[0].metric("Contadores conocidos", len(corte))

        c[1].metric(
            "Alarmas activas",
            int(corte["estado"].eq("ALARMA ACTIVA").sum())
        )

        c[2].metric(
            "Alertas preventivas",
            int(corte["estado"].eq("ALERTA PREVENTIVA").sum())
        )

        c[3].metric(
            "En vigilancia",
            int(corte["estado"].eq("VIGILANCIA").sum())
        )

        st.caption(
            "Cada estado utiliza solamente informacion "
            "disponible hasta la fecha seleccionada."
        )

        c = st.columns(2)

        zona = c[0].selectbox(
            "Zona",
            ["Todas"] + sorted(corte["zona"].unique()),
            key="monitor_zona"
        )

        estado = c[1].selectbox(
            "Estado operativo",
            ["Todos"] + sorted(corte["estado"].unique())
        )

        vista = corte.copy()

        if zona != "Todas":
            vista = vista[vista["zona"] == zona]

        if estado != "Todos":
            vista = vista[vista["estado"] == estado]

        st.dataframe(
            vista.sort_values("racha_cero", ascending=False)[[
                "contador", "zona", "fecha",
                "consumo", "racha_cero",
                "inicio_conocido", "estado",
                "dias_sin_registro"
            ]]
        )

        st.subheader("Historial individual")

        if len(vista):

            contador = st.selectbox(
                "Seleccionar contador",
                sorted(vista["contador"].unique())
            )

            historial = disponible[
                disponible["contador"] == contador
            ].sort_values("fecha")

            ultimo = corte[
                corte["contador"] == contador
            ].iloc[0]

            st.write("Estado:", ultimo["estado"])

            st.line_chart(
                historial.set_index("fecha")["consumo"]
            )

            st.line_chart(
                historial.set_index("fecha")["racha_cero"]
            )

            st.dataframe(historial.tail(30))

        else:
            st.info("No hay contadores para estos filtros.")

        st.caption(
            "Sin alerta 131 no significa ausencia de otras "
            "anomalias. Los datos insuficientes requieren revision."
        )

    # 5. LABORATORIO MATEMATICO

    with tabs[4]:
        st.header("Laboratorio matematico")

        st.latex(
            r"h(k)=P(Y_{t+1}=1\mid R_t=k,Y_t=0)"
        )

        racha = st.slider(
            "Dias consecutivos sin consumo",
            min_value=0,
            max_value=60,
            value=29
        )

        conocidos = st.checkbox(
            "Inicio de la racha conocido",
            value=True
        )

        faltantes = st.checkbox(
            "Consumo actual no disponible"
        )

        if faltantes:
            st.warning("DATOS INSUFICIENTES")

        elif racha >= K:
            st.error("ALERTA PREVENTIVA")

        elif not conocidos:
            st.warning("HISTORIAL INCIERTO")

        elif racha >= 25:
            st.warning("VIGILANCIA PREVENTIVA")

        else:
            st.success("SIN ALERTA 131")

        st.caption(
            "Simulacion para un contador sin alarma 131 activa."
        )

        st.subheader("Riesgo empirico en entrenamiento")

        riesgo = tabla("feature_riesgo_racha_exacta_train.csv")

        st.line_chart(
            riesgo.set_index("dias_sin_consumo")["riesgo_pct"]
        )

        seleccion = riesgo[
            riesgo["dias_sin_consumo"] == racha
        ]

        if conocidos and not faltantes and len(seleccion):

            r = seleccion.iloc[0]

            c = st.columns(3)

            c[0].metric(
                "Observaciones",
                int(r["observaciones"])
            )

            c[1].metric(
                "Nuevas alarmas",
                int(r["nuevas_alarmas"])
            )

            c[2].metric(
                "Frecuencia empirica",
                format(r["riesgo_pct"], ".2f") + "%"
            )

        else:
            st.info(
                "No existe una estimacion empirica aplicable "
                "a estas condiciones."
            )

        st.warning(
            "Frecuencia historica, no probabilidad calibrada "
            "ni garantia de aparicion futura."
        )

        figura("10_sensibilidad_umbral.png")

    # 6. ROBUSTEZ E INCERTIDUMBRE

    with tabs[5]:
        st.header("Robustez e incertidumbre")

        st.subheader("Bootstrap agrupado por contador")

        st.dataframe(
            tabla("robustez_bootstrap_contadores.csv").round(4)
        )

        figura("11_bootstrap_contadores.png")

        st.warning(
            "Los intervalos degenerados del test no representan "
            "ausencia de incertidumbre futura."
        )

        st.subheader("Intervalos descriptivos de Wilson")

        st.write(
            "Recall: %.2f%% - %.2f%%" % (
                100 * base["recall_ic95_inf"],
                100 * base["recall_ic95_sup"]
            )
        )

        st.write(
            "Precision: %.2f%% - %.2f%%" % (
                100 * base["precision_ic95_inf"],
                100 * base["precision_ic95_sup"]
            )
        )

        st.subheader("Cobertura")

        st.dataframe(
            tabla("robustez_cobertura.csv").round(4)
        )

        figura("12_cobertura_modelo.png")

        st.subheader("Diagnostico de errores historicos")

        st.dataframe(
            tabla("robustez_falsos_negativos_train.csv")
        )

        st.subheader("Auditoria del monitor")

        if st.button("Verificar consistencia de caracteristicas"):
            n = verificar_monitor(monitor)
            st.success(
                "Consistencia verificada en %s observaciones."
                % format(n, ",")
            )

        st.subheader("Limitaciones cientificas")

        st.markdown("""
- Un solo periodo anual de observacion.
- Unicamente 63 nuevas alarmas.
- Test retrospectivo, no validacion externa.
- Significado oficial del codigo 131 no confirmado.
- Sin garantia de anticipacion de 24 horas exactas.
- Umbral de vigilancia de 25 dias no validado.
- Dependencia temporal entre observaciones.
""")

    st.divider()
    st.caption(
        "Water Alarm 131 Intelligence Lab | "
        "Prototipo cientifico V1.0"
    )

if __name__ == "__main__":
    main()
