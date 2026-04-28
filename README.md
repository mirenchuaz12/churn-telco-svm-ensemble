# Clasificación binaria de churn (telco) — Tarea ML

Predicción de abandono de clientes (`Y = 1`) en una empresa de telecomunicaciones a partir de 20 atributos de uso, planes contratados y actividad con el servicio de atención. Se comparan **SVM (lineal y RBF)**, **Bagging** y **Stacking**, seleccionando el modelo más adecuado para producción.

---

## Resultados

| Modelo | AUC CV | AUC test | Accuracy test |
|---|:---:|:---:|:---:|
| SVM lineal (C = 0.05) | 0.829 | 0.814 | — |
| SVM RBF (C = 1, γ = 0.05) — *ganador Apartado 2* | 0.905 | 0.868 | — |
| Bagging sobre SVM RBF (n = 50, max_samples = 1.0) | 0.905 | 0.871 | — |
| **Stacking (SVM + LogReg + RF → meta LogReg)** ⭐ | **0.922** | **0.894** | — |

Métrica de referencia: **AUC**, por el desbalance de clase (Y = 1 al 20 %). Validación: `StratifiedKFold(k = 5)`, `random_state = 42`.

> **Recomendación para producción:** Stacking. Mejora consistente tanto en CV como en test, con diversidad controlada entre bases (correlaciones OOF < 0.95).

---

## Dataset

Dataset de churn de una empresa de telecomunicaciones — **9 200 × 21** en bruto → **3 536 × 21** tras depuración (se detecta oversampling artificial que se revierte deduplicando). Clase positiva `Y = 1` representa abandono del servicio y pesa el 20 % del dataset depurado.

> **Disponibilidad:** los datos no se publican en este repositorio. Disponibles bajo petición a la autora.

### Variables independientes

| Var | Descripción | Var | Descripción |
|:---:|---|:---:|---|
| V1 | Estado/región del cliente | V11 | Minutos totales de llamadas vespertinas |
| V2 | Duración de la cuenta con la empresa | V12 | Número de llamadas vespertinas |
| V3 | Código de área telefónica | V13 | Coste total de llamadas vespertinas |
| V4 | Número de teléfono del cliente | V14 | Minutos totales de llamadas nocturnas |
| V5 | Plan internacional contratado (sí/no) | V15 | Número de llamadas nocturnas |
| V6 | Plan de buzón de voz contratado (sí/no) | V16 | Coste total de llamadas nocturnas |
| V7 | Número de mensajes de buzón de voz | V17 | Minutos totales de llamadas internacionales |
| V8 | Minutos totales de llamadas diurnas | V18 | Número de llamadas internacionales |
| V9 | Número de llamadas diurnas | V19 | Coste total de llamadas internacionales |
| V10 | Coste total de llamadas diurnas | V20 | Número de llamadas al servicio de atención |

**Variable dependiente:** `Y` — 1 si el cliente ha abandonado el servicio, 0 en caso contrario.

---

## Metodología

### 1. Depuración y preprocesamiento
- **Deduplicación** (9 200 → 3 536 filas): revierte un oversampling artificial que inflaba artificialmente el tamaño.
- **Eliminación de variables:** `V4` (identificador sin valor predictivo), `V6` (redundante con `V7`), `V10`/`V13`/`V16`/`V19` (costes con R² = 1 frente a sus respectivos minutos → multicolinealidad perfecta).
- **Imputación de faltantes:** `V3` con moda (`SimpleImputer`), `V14` y `V15` con `KNNImputer(k = 5, uniform)`. Test de Fisher confirma mecanismo MAR/MCAR.
- **Encoding:** `OneHotEncoder(drop='first')` para `V1` (51 estados) y `V3` (3 áreas); `StandardScaler` para numéricas; passthrough para `V5`.
- **Split:** 80/20 estratificado por `Y`, `random_state = 42`. Matriz final: 64 columnas.

### 2. SVM (Apartado 2)
- Estrategia iterativa en **escala logarítmica** (amplia → refinamiento), evaluando **accuracy** y **AUC** simultáneamente con `GridSearchCV(refit='auc')`.
- `class_weight = 'balanced'` para manejar el desbalance sin recurrir a SMOTE.
- **Lineal:** óptimo en `C = 0.05` → AUC CV 0.829.
- **RBF:** óptimo en `C = 1, γ = 0.05` → AUC CV 0.905 → **AUC test 0.868**.

### 3. Ensemble (Apartado 3)

**Bagging sobre el SVM RBF ganador:**
- `n_estimators = 50`, `max_samples = 1.0` → AUC test 0.871.
- **Hallazgo:** `max_samples < 1` empeora el AUC. Es coherente: el SVM RBF ya tiene baja varianza, así que submuestrear añade ruido sin reducir sesgo.

**Stacking:**
- Bases diversas: SVM RBF (del Apartado 2), LogReg (`C = 0.1`), Random Forest (`n_estimators = 500, max_depth = 13`).
- **Correlaciones OOF:** SVM-LR 0.79, SVM-RF 0.85, LR-RF 0.71 — todas por debajo de 0.95, garantizando diversidad (principio de Tumer-Ghosh).
- Meta-modelo: LogReg `C = 1`. Pesos aprendidos: β_SVM = +0.72, β_LR = −1.09, β_RF = +8.10.
- **AUC test = 0.894** (ganador global).

### 4. Comparación global (Apartado 4)
Comparación sistemática de los cuatro modelos con boxplots de AUC por fold, curvas ROC y tabla de métricas. Validación empírica de **Tumer-Ghosh** (diversidad de bases) y **No Free Lunch** (el mejor modelo es problema-dependiente).

---

## Cómo reproducir

```bash
pip install -r requirements.txt
jupyter notebook "Churn Project.ipynb"
```

En Jupyter, `Kernel → Restart & Run All`. Semilla global `random_state = 42` en todos los componentes estocásticos (split, SVM, Bagging, RandomForest, CV). Para reproducir hace falta colocar `BBDD_ML_TAREA.csv` (disponible bajo petición) en la raíz del proyecto.

---

## Estructura del repositorio

```
├── README.md                ← este archivo
├── Churn Project.ipynb      ← notebook reproducible
├── Churn Project.pdf        ← memoria completa (≤ 20 págs, compilada desde LaTeX)
├── requirements.txt         ← dependencias Python
└── .gitignore
```

---

## Decisiones metodológicas clave

- **AUC como métrica principal** sobre accuracy, por el desbalance 20/80.
- **`class_weight = 'balanced'`** en lugar de SMOTE — desbalance moderado.
- **Pipeline compartido** (un único `ColumnTransformer`) para todos los modelos: garantiza comparabilidad.
- **Umbral por defecto** (`decision_function > 0`) sin tuning post-hoc.
- **Parsimonia:** ante empates dentro del ruido de CV, se escoge el modelo más simple.
- **Búsqueda iterativa de hiperparámetros:** rejilla amplia en escala logarítmica → refinamiento → extensión si el óptimo cae en el borde.
