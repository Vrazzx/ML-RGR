"""
Обучение 6 моделей ML для РГР на датасете Wine Quality
(регрессия, целевая переменная: quality)
"""

import pandas as pd
import numpy as np
import pickle
import os
import warnings
from scipy.stats import uniform, randint
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor, BaggingRegressor, RandomForestRegressor, StackingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.experimental import enable_hist_gradient_boosting
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline

# ===== Пути =====
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'CleanRegressionData.csv')
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models')

print("=" * 70)
print("ОБУЧЕНИЕ 6 МОДЕЛЕЙ ML ДЛЯ РГР — РЕГРЕССИЯ WINE FIXED ACIDITY")
print("=" * 70)

# ===== Загрузка данных =====
df = pd.read_csv(DATA_PATH)
print(f"\nДатасет: {df.shape[0]} строк, {df.shape[1]} столбцов")

target_col = 'fixed acidity'
X = df.drop(columns=[target_col])
y = df[target_col]

feature_names = list(X.columns)
print(f"Целевая переменная: {target_col}")
print(f"Диапазон fixed acidity: {y.min()} – {y.max()}")

# ===== Разделение данных =====
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

results = {}

# -------------------------------------------------------------
# ML1: Polynomial Regression (полиномиальная регрессия степени 2)
# -------------------------------------------------------------
print("\n" + "=" * 60)
print("ML1: Polynomial Regression")
print("=" * 60)

from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
ml1_pipe = Pipeline([
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),
    ('scaler', StandardScaler()),
    ('ridge', Ridge(random_state=42))
])
poly_params = {
    'poly__degree': [2, 3, 4],
    'ridge__alpha': [0.001, 0.01, 0.1, 1, 10, 100]
}

ml1_grid = GridSearchCV(ml1_pipe, poly_params, cv=5, scoring='r2')
ml1_grid.fit(X_train, y_train)
y_pred_ml1 = ml1_grid.predict(X_test)
r2_ml1 = r2_score(y_test, y_pred_ml1)
print(f"  R² (test): {r2_ml1:.4f}")
results['ML1_Polynomial'] = {
    'model': ml1_grid, 'r2_test': r2_ml1,
    'type': 'Классическая модель (Polynomial Regression)',
    'mae': mean_absolute_error(y_test, y_pred_ml1),
    'rmse': np.sqrt(mean_squared_error(y_test, y_pred_ml1))
}

# -------------------------------------------------------------
# ML2: Gradient Boosting Regressor с RandomizedSearchCV
# -------------------------------------------------------------
print("\n" + "=" * 60)
print("ML2: GradientBoostingRegressor + RandomizedSearchCV")
print("=" * 60)

from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import uniform, randint

gb_reg_params = {
    'reg__n_estimators': randint(50, 300),
    'reg__max_depth': randint(3, 15),
    'reg__learning_rate': uniform(0.01, 0.3),
    'reg__min_samples_split': randint(2, 20),
}

ml2_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('reg', GradientBoostingRegressor(random_state=42))
])

print("RandomizedSearchCV для GradientBoostingRegressor...")
ml2_random = RandomizedSearchCV(
    ml2_pipe, gb_reg_params, n_iter=20, cv=5, scoring='r2',
    n_jobs=-1, random_state=42, verbose=0
)
ml2_random.fit(X_train, y_train)
print(f"  Лучшие параметры: {ml2_random.best_params_}")
print(f"  Лучший R² (CV): {ml2_random.best_score_:.4f}")

ml2_pipe = ml2_random.best_estimator_
y_pred_ml2 = ml2_pipe.predict(X_test)
r2_ml2 = r2_score(y_test, y_pred_ml2)
print(f"  R² (test): {r2_ml2:.4f}")
results['ML2_GradientBoosting'] = {
    'model': ml2_pipe, 'r2_test': r2_ml2,
    'type': 'Ансамблевая модель (Boosting — GradientBoosting + RandomizedSearch)',
    'mae': mean_absolute_error(y_test, y_pred_ml2),
    'rmse': np.sqrt(mean_squared_error(y_test, y_pred_ml2))
}

# -------------------------------------------------------------
# ML3: HistGradientBoostingRegressor (продвинутый бустинг)
# -------------------------------------------------------------
print("\n" + "=" * 60)
print("ML3: HistGradientBoostingRegressor")
print("=" * 60)

ml3_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('reg', HistGradientBoostingRegressor(
        max_iter=200, max_depth=6, learning_rate=0.1,
        min_samples_leaf=5, random_state=42
    ))
])
ml3_pipe.fit(X_train, y_train)
y_pred_ml3 = ml3_pipe.predict(X_test)
r2_ml3 = r2_score(y_test, y_pred_ml3)
print(f"  R² (test): {r2_ml3:.4f}")
results['ML3_HistGradientBoosting'] = {
    'model': ml3_pipe, 'r2_test': r2_ml3,
    'type': 'Модель продвинутого градиентного бустинга (HistGradientBoosting)',
    'mae': mean_absolute_error(y_test, y_pred_ml3),
    'rmse': np.sqrt(mean_squared_error(y_test, y_pred_ml3))
}

# -------------------------------------------------------------
# ML4: Bagging (Decision Trees)
# -------------------------------------------------------------
print("\n" + "=" * 60)
print("ML4: BaggingRegressor (DecisionTree)")
print("=" * 60)

ml4_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('reg', BaggingRegressor(
        estimator=DecisionTreeRegressor(max_depth=10, random_state=42),
        n_estimators=50, random_state=42, n_jobs=1
    ))
])
ml4_pipe.fit(X_train, y_train)
y_pred_ml4 = ml4_pipe.predict(X_test)
r2_ml4 = r2_score(y_test, y_pred_ml4)
print(f"  R² (test): {r2_ml4:.4f}")
results['ML4_Bagging'] = {
    'model': ml4_pipe, 'r2_test': r2_ml4,
    'type': 'Ансамблевая модель (Bagging — Decision Trees)',
    'mae': mean_absolute_error(y_test, y_pred_ml4),
    'rmse': np.sqrt(mean_squared_error(y_test, y_pred_ml4))
}

# -------------------------------------------------------------
# ML5: Stacking (DT + KNN + SVR → Ridge)
# -------------------------------------------------------------
print("\n" + "=" * 60)
print("ML5: StackingRegressor (DT + KNN + SVR → Ridge)")
print("=" * 60)

estimators = [
    ('dt', DecisionTreeRegressor(max_depth=10, random_state=42)),
    ('knn', Pipeline([('scaler', StandardScaler()), 
                      ('reg', KNeighborsRegressor(n_neighbors=7, n_jobs=1))])),
    ('svr', Pipeline([('scaler', StandardScaler()), 
                     ('reg', SVR(kernel='rbf', C=1.0, gamma='scale'))]))
]

ml5_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('reg', StackingRegressor(
        estimators=estimators,
        final_estimator=Ridge(alpha=1.0, random_state=42),
        cv=3, n_jobs=1
    ))
])
ml5_pipe.fit(X_train, y_train)
y_pred_ml5 = ml5_pipe.predict(X_test)
r2_ml5 = r2_score(y_test, y_pred_ml5)
print(f"  R² (test): {r2_ml5:.4f}")
results['ML5_Stacking'] = {
    'model': ml5_pipe, 'r2_test': r2_ml5,
    'type': 'Ансамблевая модель (Stacking — DT+KNN+SVR→Ridge)',
    'mae': mean_absolute_error(y_test, y_pred_ml5),
    'rmse': np.sqrt(mean_squared_error(y_test, y_pred_ml5))
}

# -------------------------------------------------------------
# ML6: Random Forest
# -------------------------------------------------------------
print("\n" + "=" * 60)
print("ML6: RandomForestRegressor")
print("=" * 60)

ml6_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('reg', RandomForestRegressor(
        n_estimators=300, max_depth=15, min_samples_split=5,
        min_samples_leaf=2, random_state=42, n_jobs=1
    ))
])
ml6_pipe.fit(X_train, y_train)
y_pred_ml6 = ml6_pipe.predict(X_test)
r2_ml6 = r2_score(y_test, y_pred_ml6)
print(f"  R² (test): {r2_ml6:.4f}")
results['ML6_RandomForest'] = {
    'model': ml6_pipe, 'r2_test': r2_ml6,
    'type': 'Ансамблевая модель (Random Forest)',
    'mae': mean_absolute_error(y_test, y_pred_ml6),
    'rmse': np.sqrt(mean_squared_error(y_test, y_pred_ml6))
}

# ===== Сохранение моделей =====
print("\n" + "=" * 70)
print("СЕРИАЛИЗАЦИЯ МОДЕЛЕЙ")
print("=" * 70)

os.makedirs(MODELS_DIR, exist_ok=True)

for name, data in results.items():
    model = data['model']
    filepath = os.path.join(MODELS_DIR, f'{name}.pkl')
    with open(filepath, 'wb') as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  Saved: {name}.pkl")

# ===== Сохранение scaler =====
scaler = StandardScaler()
scaler.fit(X_train)
with open(os.path.join(MODELS_DIR, 'scaler.pkl'), 'wb') as f:
    pickle.dump(scaler, f)
print("  Saved: scaler.pkl")

# ===== Сохранение scores.pkl для app.py =====
scores = {}
for name, data in results.items():
    scores[name] = data['r2_test']

with open(os.path.join(MODELS_DIR, 'scores.pkl'), 'wb') as f:
    pickle.dump(scores, f)
print("  Saved: scores.pkl")

# ===== Итоговая таблица =====
print("\n" + "=" * 70)
print("ИТОГОВАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ")
print("=" * 70)
print(f"{'Модель':<35} {'R²':>10} {'MAE':>10} {'RMSE':>10}")
print("-" * 75)
for name, data in sorted(results.items(), key=lambda x: x[1]['r2_test'], reverse=True):
    print(f"{name:<35} {data['r2_test']:>10.4f} {data['mae']:>10.4f} {data['rmse']:>10.4f}")

print("\nВсе модели обучены и сериализованы!")
