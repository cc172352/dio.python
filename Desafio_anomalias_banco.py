# ============================================================
# 0. IMPORTS
# ============================================================
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, roc_curve, roc_auc_score,
                             precision_recall_curve, average_precision_score,
                             make_scorer, confusion_matrix, f1_score)
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier



# ============================================================
# 1. CARREGAR E SPLITAR **ANTES** DE QUALQUER FEATURE ENGINEERING
# ============================================================
url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
df = pd.read_csv(url)

# Colunas inteiras: downcast automático para int8/int16/int32, etc.
for col in df.select_dtypes(include=['int64']).columns:
    df[col] = pd.to_numeric(df[col], downcast='integer')

# Colunas de ponto flutuante: downcast automático para float32 (se a precisão permitir)
for col in df.select_dtypes(include=['float64']).columns:
    df[col] = pd.to_numeric(df[col], downcast='float')
    
df.head()

x = df.drop("Class", axis=1)
y = df["Class"]

# Split primeiro — evita vazamento em scaler, SMOTE e feature engineering
x_train, x_test, y_train, y_test = train_test_split(
    x, y, stratify=y, test_size=0.3, random_state=42
)
print(df["Class"].value_counts(normalize=True))
x_train["Amount"] = np.log1p(x_train["Amount"]).astype('float32')
x_test["Amount"] = np.log1p(x_test["Amount"]).astype('float32')

# >>> BLOCO NOVO: separar validação interna para ajustar limiar
x_train, x_val, y_train, y_val = train_test_split(
    x_train, y_train, stratify=y_train, test_size=0.2, random_state=42
)
print(x_train.dtypes)


# ============================================================
# 2. BASELINE: LOGISTIC REGRESSION (dentro de Pipeline — sem vazamento)
# ============================================================
pipe_lr = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=10000, class_weight="balanced")),
])
pipe_lr.fit(x_train, y_train)
y_proba_lr = pipe_lr.predict_proba(x_test)[:, 1]

print("\n=== Logistic Regression ===")
print(classification_report(y_test, (y_proba_lr > 0.5).astype(int)))
print("PR-AUC:", average_precision_score(y_test, y_proba_lr))

# Curvas (opcional, mantenha se quiser os PNGs)
fpr, tpr, _ = roc_curve(y_test, y_proba_lr)
plt.figure(); plt.plot(fpr, tpr); plt.title("ROC - LogReg"); plt.savefig("roc_lr.png"); plt.close()

# Curvas (opcional, mantenha se quiser os PNGs)
fpr, tpr, _ = roc_curve(y_test, y_proba_lr)
plt.figure(); plt.plot(fpr, tpr); plt.title("ROC - LogReg"); plt.savefig("roc_lr.png"); plt.close()


# ============================================================
# 3. RANDOM FOREST COM SMOTE **DENTRO** DO PIPELINE
# ============================================================
# >>> CORREÇÃO: SMOTE só no treino, sem class_weight junto
pipe_rf = Pipeline([
    ("smote", SMOTE(random_state=42)),
    ("model", RandomForestClassifier(
        n_estimators=200, max_depth=10, n_jobs=-1, random_state=42
    )),
])
pipe_rf.fit(x_train, y_train)
y_proba_rf = pipe_rf.predict_proba(x_test)[:, 1]

print("\n=== Random Forest + SMOTE ===")
print(classification_report(y_test, (y_proba_rf > 0.5).astype(int)))
print("PR-AUC:", average_precision_score(y_test, y_proba_rf))


# ============================================================
# 4. XGBOOST + GRIDSEARCH (o bloco que você já tinha, corrigido)
# ============================================================
# >>> CORREÇÃO: Pipeline imblearn com SMOTE dentro; prefixo 'xgb__' no grid
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = make_scorer(average_precision_score, response_method="predict_proba")

pipe_xgb = Pipeline([
    ("smote", SMOTE(random_state=42)),
    ("xgb", XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1)),
])

param_grid = {
    "xgb__max_depth": [3, 5, 7],
    "xgb__n_estimators": [100, 300, 500],
    "xgb__learning_rate": [0.05, 0.1],
    "xgb__min_child_weight": [1, 5],
    "xgb__scale_pos_weight": [1, 10],   # não exagerar pois o SMOTE já balanceia;
}

grid = GridSearchCV(
    pipe_xgb, param_grid,
    scoring=scoring, cv=cv, n_jobs=-1,
    error_score="raise", verbose=1,
)
grid.fit(x_train, y_train)

print("\n=== Melhor XGBoost ===")
print("Params:", grid.best_params_)
print("PR-AUC CV:", grid.best_score_)

# Tabela de resultados
res = pd.DataFrame(grid.cv_results_)
cols = ["param_xgb__max_depth", "param_xgb__n_estimators",
        "mean_test_score", "std_test_score", "rank_test_score"]
print(res[cols].sort_values("mean_test_score", ascending=False).head(10))


# ============================================================
# 5. AJUSTE DE LIMIAR **NO CONJUNTO DE VALIDAÇÃO** (não no teste!)
# ============================================================
# >>> BLOCO NOVO: essencial
y_proba_val = grid.best_estimator_.predict_proba(x_val)[:, 1]
prec, rec, thr = precision_recall_curve(y_val, y_proba_val)
f1 = 2 * prec * rec / (prec + rec + 1e-9)
limiar_otimo = thr[f1.argmax()]
print(f"\nLimiar ótimo (val): {limiar_otimo:.3f} | F1 val: {f1.max():.3f}")

# Aplica no teste com o limiar aprendido na validação
y_proba_test = grid.best_estimator_.predict_proba(x_test)[:, 1]
y_pred_test = (y_proba_test > limiar_otimo).astype(int)

print("\n=== XGBoost final no TESTE (limiar ajustado) ===")
print(classification_report(y_test, y_pred_test))
print("PR-AUC:", average_precision_score(y_test, y_proba_test))
print(confusion_matrix(y_test, y_pred_test))


# ============================================================
# 6. SHAP — explicar **o modelo do grid**, não um novo
# ============================================================
# >>> CORREÇÃO: usar o melhor estimador do grid; extrair o XGBoost do Pipeline
melhor_xgb = grid.best_estimator_.named_steps["xgb"]
explainer = shap.Explainer(melhor_xgb)
shap_values = explainer(x_test[:200])   # x_test está no espaço original — OK
shap.plots.bar(shap_values, show=False)
plt.gcf().savefig(Path("shap_bar.png"), bbox_inches="tight")  # salva no diretório atual
plt.close()