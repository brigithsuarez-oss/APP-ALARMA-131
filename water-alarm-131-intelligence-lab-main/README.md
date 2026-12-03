# Water Alarm 131 Intelligence Lab

![Python](https://img.shields.io/badge/Python-Data%20Science-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20Lab-red)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-orange)
![Version](https://img.shields.io/badge/Version-1.0.0-green)
![LaTeX](https://img.shields.io/badge/Documentation-LaTeX-teal)

## Integrantes

- Brigith Suarez
- Héctor Román

**Maestría en Ciencia de Datos**  
**Asignatura: Aprendizaje de Máquina**

## Descripción

Water Alarm 131 Intelligence Lab es un proyecto de investigación
aplicada orientado al análisis y predicción de nuevas alarmas
131 en contadores de agua.

El proyecto combina estadística aplicada, modelización matemática,
series temporales, aprendizaje automático e interpretabilidad.

## Dataset

| Indicador | Valor |
|---|---:|
| Registros horarios | 798864 |
| Contadores | 98 |
| Zonas | 4 |
| Observaciones contador-día | 33286 |
| Días con alarma 131 | 2571 |
| Nuevas alarmas | 63 |
| Observaciones predictivas | 30625 |

Periodo: 23 de enero al 31 de diciembre de 2025.

Los datos originales no se distribuyen en este repositorio.

## Hipótesis científica

La aparición de la alarma 131 presenta una fuerte asociación
con periodos prolongados de consumo nulo, particularmente
alrededor de los 30 días consecutivos.

El significado técnico oficial del código permanece pendiente
de confirmación.

## Modelo matemático principal

$$
\widehat{Y}_{i,t+1}=\mathbb{1}_{\{R_{i,t}\geq29\}}
$$

Donde R representa la duración observada de la racha
consecutiva de consumo nulo.

El modelo anticipa una nueva alarma durante el siguiente
día calendario.

## Metodología

1. Auditoría y calidad de datos.
2. Consolidación diaria.
3. Análisis exploratorio.
4. Ingeniería de características temporales.
5. Modelos matemáticos de referencia.
6. Machine Learning y ablación.
7. Evaluación temporal final.
8. Bootstrap, sensibilidad e incertidumbre.
9. Aplicación interactiva en Streamlit.
10. Documentación científica en LaTeX.

## División temporal

| Partición | Observaciones | Eventos positivos |
|---|---:|---:|
| Train | 19650 | 39 |
| Validation | 5700 | 12 |
| Test | 5275 | 12 |

## Resultados experimentales

| Modelo | F1 Validation | F1 Test |
|---|---:|---:|
| Umbral matemático de 29 días | 0.9600 | 1.0000 |
| Decision Tree (3 variables) | 0.9600 | 1.0000 |
| Random Forest (3 variables) | 0.9600 | 1.0000 |
| Random Forest (51 variables) | 0.8462 | 0.6923 |
| Logistic Regression (51 variables) | 0.6857 | 0.7742 |
| Gradient Boosting (51 variables) | 0.7059 | 0.6667 |
| Gradient Boosting (3 variables) | 0.6486 | 0.6667 |
| Decision Tree (51 variables) | 0.6486 | 0.6667 |
| Logistic Regression (3 variables) | 0.4898 | 0.5000 |

El modelo matemático fue seleccionado antes de la evaluación
final, considerando rendimiento e interpretabilidad.

## Evaluación del modelo principal

| Métrica | Train | Validation | Test |
|---|---:|---:|---:|
| Precision | 0.8824 | 0.9231 | 1.0000 |
| Recall | 0.7692 | 1.0000 | 1.0000 |
| F1-Score | 0.8219 | 0.9600 | 1.0000 |
| Verdaderos positivos | 30 | 12 | 12 |
| Falsos positivos | 4 | 1 | 0 |
| Falsos negativos | 9 | 0 | 0 |

## Robustez e incertidumbre

- 15000 replicaciones Bootstrap agrupadas por contador.
- Análisis de sensibilidad del umbral.
- Estudio de ablación con 3 y 51 variables.
- Intervalos descriptivos de Wilson al 95%.
- Diagnóstico de errores históricos.
- Cobertura del modelo en test: 99.9431%.

El intervalo de Wilson para Precision y Recall en test
es [75.75%, 100%], sin ajuste por dependencia.

## Aplicación interactiva

El laboratorio Streamlit contiene seis módulos:

- Resumen ejecutivo.
- Exploración de datos.
- Comparación de modelos.
- Monitor histórico de contadores.
- Laboratorio matemático.
- Robustez e incertidumbre.

## Reproducibilidad

Se requiere acceso autorizado al archivo original
consumo_agua_horario.csv, ubicado dentro de data/.

Las dependencias se encuentran en requirements.txt.

Ejecutar desde la raíz del proyecto:

    python src/01_auditoria.py
    python src/02_consolidacion_diaria.py
    python src/03_eda.py
    python src/04_feature_engineering.py
    python src/05_baseline_models.py
    python src/06_machine_learning.py
    python src/07_final_evaluation.py
    python src/08_robustez.py

Los scripts regeneran los resultados, figuras y modelos.

## Iniciar la aplicación

    python -m streamlit run app.py --server.port 8501

Dirección local:

http://localhost:8501

## Informe científico

El código fuente del informe se encuentra en:

reports/latex/informe.tex

Después de generar las figuras, compilar desde reports/latex
mediante pdflatex. Realizar tres compilaciones para actualizar
el índice y las referencias.

## Limitaciones

- Un único periodo anual de observación.
- Solamente 63 nuevas alarmas.
- Doce eventos positivos en test.
- Evaluación retrospectiva.
- Exploración inicial sobre todo 2025.
- Ausencia de validación externa.
- Definición oficial de la alarma no confirmada.
- Dependencia temporal entre observaciones.
- El rendimiento perfecto observado no garantiza resultados futuros.

La aplicación es un prototipo científico y no está conectada
en tiempo real a los contadores.

## Conclusión

En este conjunto de datos, una regla matemática interpretable
consiguió igualar el F1 de los mejores modelos de aprendizaje
automático evaluados.

Los resultados respaldan la importancia de la parsimonia,
la interpretabilidad y el análisis matemático previo al
incremento de complejidad computacional.

---

Water Alarm 131 Intelligence Lab | Version 1.0.0
