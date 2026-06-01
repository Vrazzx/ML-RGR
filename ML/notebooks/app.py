import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
import io
import os

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  КОНФИГУРАЦИЯ СТРАНИЦЫ
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="WineML — Fixed Acidity",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  ГЛОБАЛЬНЫЕ СТИЛИ
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700;900&family=DM+Sans:wght@300;400;500&display=swap');

:root {
    --wine:   #8B1A1A;
    --rose:   #C0415A;
    --gold:   #D4A843;
    --cream:  #F5EFE6;
    --dark:   #0D0A0B;
    --card:   #1A1318;
    --border: #2E1F27;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D0A0B 0%, #1A0D12 100%);
    border-right: 1px solid var(--border);
}

section[data-testid="stSidebar"] * {
    color: var(--cream) !important;
}

/* Radio buttons */
div[role="radiogroup"] label {
    background: #1A1318 !important;
    border: 1px solid #2E1F27 !important;
    border-radius: 8px !important;
    padding: 8px 16px !important;
    margin: 4px 0 !important;
    transition: all 0.2s !important;
}
div[role="radiogroup"] label:hover {
    border-color: var(--rose) !important;
    background: #2E1F27 !important;
}

/* Main area */
.main .block-container {
    background: #0D0A0B;
    padding: 2rem 3rem;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #1A1318 0%, #221520 100%);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    transition: transform 0.2s, border-color 0.2s;
}
.metric-card:hover {
    transform: translateY(-3px);
    border-color: var(--rose);
}
.metric-card .label {
    font-family: 'DM Sans', sans-serif;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: #9C7B88;
}
.metric-card .value {
    font-family: 'Playfair Display', serif;
    font-size: 32px;
    font-weight: 700;
    color: var(--gold);
    line-height: 1.2;
}
.metric-card .sub {
    font-size: 12px;
    color: #6B4E5A;
    margin-top: 4px;
}

/* Page title */
.page-title {
    font-family: 'Playfair Display', serif;
    font-size: 48px;
    font-weight: 900;
    color: var(--cream);
    line-height: 1.1;
    margin-bottom: 4px;
}
.page-subtitle {
    font-family: 'DM Sans', sans-serif;
    font-size: 16px;
    color: #9C7B88;
    margin-bottom: 32px;
    letter-spacing: 0.5px;
}

/* Divider */
.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--border), transparent);
    margin: 32px 0;
}

/* Feature pill */
.pill {
    display: inline-block;
    background: #221520;
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 12px;
    color: var(--gold);
    margin: 3px;
}

/* Info box */
.info-box {
    background: linear-gradient(135deg, #1A1318, #221520);
    border-left: 3px solid var(--rose);
    border-radius: 0 8px 8px 0;
    padding: 16px 20px;
    margin: 16px 0;
    color: var(--cream);
    font-size: 14px;
    line-height: 1.7;
}

/* Model card */
.model-card {
    background: #1A1318;
    border: 1px solid #2E1F27;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 12px;
}
.model-card.best {
    border-color: var(--gold);
    background: linear-gradient(135deg, #1A1318, #1F180E);
}
.model-name {
    font-family: 'Playfair Display', serif;
    font-size: 18px;
    font-weight: 700;
    color: var(--cream);
}
.model-r2 {
    font-size: 28px;
    font-weight: 700;
    color: var(--gold);
}
.model-tag {
    display: inline-block;
    background: var(--wine);
    color: var(--cream);
    font-size: 10px;
    padding: 2px 10px;
    border-radius: 12px;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-left: 8px;
}

/* Result box */
.result-box {
    background: linear-gradient(135deg, #1A0D12, #221520);
    border: 2px solid var(--gold);
    border-radius: 16px;
    padding: 32px;
    text-align: center;
}
.result-number {
    font-family: 'Playfair Display', serif;
    font-size: 64px;
    font-weight: 900;
    color: var(--gold);
    line-height: 1;
}
.result-label {
    font-size: 14px;
    color: #9C7B88;
    margin-top: 8px;
    letter-spacing: 1px;
    text-transform: uppercase;
}
.result-interp {
    font-size: 18px;
    color: var(--cream);
    margin-top: 16px;
    font-weight: 500;
}

/* Warning */
.val-error {
    background: #2A1010;
    border-left: 3px solid #C04040;
    border-radius: 0 8px 8px 0;
    padding: 10px 16px;
    color: #E08080;
    font-size: 13px;
    margin: 4px 0;
}

/* Table */
.styled-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 14px;
    margin: 16px 0;
}
.styled-table th {
    background: #1A1318;
    color: var(--gold);
    padding: 10px 14px;
    text-align: left;
    font-weight: 500;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    border-bottom: 1px solid #2E1F27;
}
.styled-table td {
    padding: 10px 14px;
    color: var(--cream);
    border-bottom: 1px solid #1F1518;
    vertical-align: middle;
}
.styled-table tr:hover td {
    background: #1F1518;
}
.styled-table tr.best-row td {
    background: #1F180E !important;
    color: var(--gold);
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  ЗАГРУЗКА РЕСУРСОВ
# ─────────────────────────────────────────────
BASE = os.path.dirname(__file__)

@st.cache_resource
def load_models():
    models = {}
    model_files = {
        "ML1 — Polynomial Regression":         "ML1_Polynomial.pkl",
        "ML2 — Gradient Boosting":             "ML2_GradientBoosting.pkl",
        "ML3 — HistGradient Boosting":         "ML3_HistGradientBoosting.pkl",
        "ML4 — Bagging (Decision Trees)":      "ML4_Bagging.pkl",
        "ML5 — Stacking (DT+KNN+SVR→Ridge)":  "ML5_Stacking.pkl",
        "ML6 — Random Forest":                 "ML6_RandomForest.pkl",
    }
    for label, fname in model_files.items():
        path = os.path.join(BASE, "..", "models", fname)
        with open(path, "rb") as f:
            models[label] = pickle.load(f)
    return models

@st.cache_resource
def load_scores():
    with open(os.path.join(BASE, "..", "models", "scores.pkl"), "rb") as f:
        raw = pickle.load(f)
    mapping = {
        "ML1_Polynomial":             "ML1 — Polynomial Regression",
        "ML2_GradientBoosting":       "ML2 — Gradient Boosting",
        "ML3_HistGradientBoosting":   "ML3 — HistGradient Boosting",
        "ML4_Bagging":                "ML4 — Bagging (Decision Trees)",
        "ML5_Stacking":               "ML5 — Stacking (DT+KNN+SVR→Ridge)",
        "ML6_RandomForest":           "ML6 — Random Forest",
    }
    return {mapping[k]: v for k, v in raw.items()}

@st.cache_data
def load_data():
    return pd.read_csv(os.path.join(BASE, "..", "data", "CleanRegressionData.csv"))

# ─────────────────────────────────────────────
#  SIDEBAR — НАВИГАЦИЯ
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding: 24px 0 8px 0;">
        <div style="font-family:'Playfair Display',serif; font-size:26px; font-weight:900; color:#F5EFE6; line-height:1.1;">
            WineML
        </div>
        <div style="font-size:11px; color:#6B4E5A; text-transform:uppercase; letter-spacing:2px; margin-top:4px;">
            Fixed Acidity Predictor
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:1px; background:#2E1F27; margin:16px 0;'></div>", unsafe_allow_html=True)

    page = st.radio(
        "Навигация",
        ["Разработчик", "Датасет", "Визуализации", "Предсказание"],
        label_visibility="collapsed",
    )

    st.markdown("<div style='height:1px; background:#2E1F27; margin:16px 0;'></div>", unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:11px; color:#4A3040; line-height:1.8;">
        Тема РГР:<br>
        <span style="color:#9C7B88;">Разработка Web-приложения<br>для инференса моделей ML</span><br><br>
        Дисциплина:<br>
        <span style="color:#9C7B88;">Машинное обучение<br>и большие данные</span>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  СТРАНИЦА 1 — РАЗРАБОТЧИК
# ─────────────────────────────────────────────
if "Разработчик" in page:
    st.markdown('<div class="page-title">О разработчике</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Расчётно-графическая работа по дисциплине «МО и Большие данные»</div>', unsafe_allow_html=True)

    col_photo, col_info = st.columns([1, 2], gap="large")

    with col_photo:
        photo_path = os.path.join(BASE, "..", "assets", "photo.jpg")
        if os.path.exists(photo_path):
            st.image(photo_path, use_container_width=True)
        else:
            st.markdown("""
            <div style="background:linear-gradient(135deg,#1A1318,#221520);
                        border:2px solid #2E1F27; border-radius:16px;
                        width:100%; aspect-ratio:1; display:flex;
                        align-items:center; justify-content:center;
                        flex-direction:column;">
                <div style="font-size:80px; line-height:1;">Ф</div>
                <div style="font-size:12px; color:#6B4E5A; margin-top:12px;
                            text-transform:uppercase; letter-spacing:2px;">
                    фото студента
                </div>
            </div>
            """, unsafe_allow_html=True)

    with col_info:
        st.markdown("""
        <div style="display:flex; flex-direction:column; gap:16px; padding-top:8px;">

        <div class="info-box">
            <div style="font-size:11px; text-transform:uppercase; letter-spacing:1.5px; color:#9C7B88; margin-bottom:6px;">ФИО</div>
            <div style="font-family:'Playfair Display',serif; font-size:26px; color:#F5EFE6; font-weight:700;">
                Вразовский Иван Денисович
            </div>
        </div>

        <div style="display:grid; grid-template-columns:1fr 1fr; gap:12px;">
            <div class="metric-card">
                <div class="label">Учебная группа</div>
                <div class="value" style="font-size:24px;">МО-241</div>
            </div>
            <div class="metric-card">
                <div class="label">Дисциплина</div>
                <div class="value" style="font-size:16px; margin-top:6px;">Математическое обеспечение и администрование информационных систем</div>
            </div>
        </div>

        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    st.markdown("""
    <div style="font-family:'Playfair Display',serif; font-size:22px; color:#F5EFE6; margin-bottom:20px;">
        Тема расчётно-графической работы
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box" style="font-size:16px; font-family:'Playfair Display',serif; font-style:italic;">
        «Разработка Web-приложения (дашборда) для инференса (вывода) моделей ML и анализа данных»
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="margin-top:24px; display:grid; grid-template-columns:1fr 1fr 1fr; gap:16px;">
        <div class="metric-card">
            <div class="label">Задача</div>
            <div class="value" style="font-size:20px; margin-top:6px;">Регрессия</div>
            <div class="sub">Предсказание нелетучей кислотности</div>
        </div>
        <div class="metric-card">
            <div class="label">Датасет</div>
            <div class="value" style="font-size:20px; margin-top:6px;">Wine Dataset</div>
            <div class="sub">4 145 образцов × 12 признаков</div>
        </div>
        <div class="metric-card">
            <div class="label">Моделей обучено</div>
            <div class="value" style="font-size:36px;">6</div>
            <div class="sub">Polynomial, GB, HistGB, Bagging, Stacking, RF</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-family:'Playfair Display',serif; font-size:22px; color:#F5EFE6; margin-bottom:16px;">
        Технологический стек
    </div>
    <div style="line-height:2.5;">
        <span class="pill">Python 3.x</span>
        <span class="pill">Streamlit</span>
        <span class="pill">Scikit-learn</span>
        <span class="pill">Pandas</span>
        <span class="pill">NumPy</span>
        <span class="pill">Matplotlib</span>
        <span class="pill">Seaborn</span>
        <span class="pill">Pickle</span>
        <span class="pill">Joblib</span>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  СТРАНИЦА 2 — ДАТАСЕТ
# ─────────────────────────────────────────────
elif "Датасет" in page:
    df = load_data()

    st.markdown('<div class="page-title">Wine Dataset</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Описание данных и разведочный анализ (целевая: fixed acidity)</div>', unsafe_allow_html=True)

    # Карточки с базовой статистикой
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="metric-card"><div class="label">Строк</div><div class="value">4 145</div><div class="sub">после дедупликации</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-card"><div class="label">Признаков</div><div class="value">12</div><div class="sub">числовых + 1 бинарный</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-card"><div class="label">Целевая</div><div class="value">fixed acidity</div><div class="sub">нелетучая кислотность [3.8–15.9]</div></div>', unsafe_allow_html=True)
    with c4:
        red_pct = int(df['is_red'].mean() * 100)
        st.markdown(f'<div class="metric-card"><div class="label">Красных вин</div><div class="value">{red_pct}%</div><div class="sub">{int(df["is_red"].sum())} из 4 145</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # Описание предметной области
    st.markdown("""
    <div style="font-family:'Playfair Display',serif; font-size:22px; color:#F5EFE6; margin-bottom:16px;">
        Предметная область
    </div>
    <div class="info-box">
        Датасет содержит физико-химические характеристики красных и белых вин сорта <em>Vinho Verde</em>
        (Португалия). Каждая строка — одна бутылка вина с измеренными химическими свойствами.
        Задача — предсказать нелетучую кислотность (fixed acidity) на основе остальных признаков,
        что позволяет контролировать стабильность вина и его вкусовые характеристики.
    </div>
    """, unsafe_allow_html=True)

    # Описание признаков
    st.markdown("""
    <div style="font-family:'Playfair Display',serif; font-size:22px; color:#F5EFE6; margin:24px 0 16px;">
        Описание признаков
    </div>
    """, unsafe_allow_html=True)

    features_desc = {
        "volatile acidity":     ("Летучая кислотность",   "г/дм³", "Уксусная кислота — при высоких значениях даёт привкус уксуса"),
        "citric acid":          ("Лимонная кислота",       "г/дм³", "Добавляет свежесть и фруктовые нотки"),
        "residual sugar":       ("Остаточный сахар",       "г/дм³", "Нерасщеплённый сахар после ферментации"),
        "chlorides":            ("Хлориды",                "г/дм³", "Концентрация соли; избыток ухудшает вкус"),
        "free sulfur dioxide":  ("Свободный SO₂",          "мг/дм³","Защищает вино от окисления и микробов"),
        "total sulfur dioxide": ("Общий SO₂",              "мг/дм³","Сумма свободного и связанного SO₂"),
        "density":              ("Плотность",              "г/см³", "Зависит от содержания алкоголя и сахара"),
        "pH":                   ("Кислотность pH",         "—",     "Шкала 0–14; типичные значения 3.0–3.5"),
        "sulphates":            ("Сульфаты",               "г/дм³", "Добавка, усиливающая SO₂-защиту"),
        "alcohol":              ("Алкоголь",               "% об.", "Содержание этанола — ключевой фактор качества"),
        "is_red":               ("Тип вина",               "0/1",   "0 — белое, 1 — красное"),
        "quality":              ("Оценка качества",        "3–9",   "Медиана оценок нескольких сомелье"),
        "fixed acidity":        ("Нелетучая кислотность",  "г/дм³", "Tartaric acid — целевая переменная (предсказание)"),
    }

    rows = "".join(
        f"<tr><td><code style='color:#D4A843;background:#1A1318;padding:2px 6px;border-radius:4px;'>{feat}</code></td>"
        f"<td style='color:#9C7B88;'>{ru}</td><td style='color:#9C7B88;'>{units}</td>"
        f"<td style='color:#6B5060; font-size:12px;'>{desc}</td></tr>"
        for feat, (ru, units, desc) in features_desc.items()
    )
    st.markdown(f"""
    <table class="styled-table">
        <thead><tr><th>Признак</th><th>Описание (RU)</th><th>Единицы</th><th>Примечание</th></tr></thead>
        <tbody>{rows}</tbody>
    </table>
    """, unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # Предобработка
    st.markdown("""
    <div style="font-family:'Playfair Display',serif; font-size:22px; color:#F5EFE6; margin-bottom:16px;">
        Предобработка данных
    </div>
    """, unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
        <div class="info-box">
            <strong style="color:#D4A843;">Шаг 1 — Объединение датасетов</strong><br>
            Красные и белые вина изначально хранились раздельно. Датасеты объединены с добавлением
            бинарного признака <code style="color:#D4A843;">is_red</code>. Записи перемешаны случайным образом (seed=42).
        </div>
        <div class="info-box">
            <strong style="color:#D4A843;">Шаг 2 — Дубликаты</strong><br>
            Удалено 1 177 дублирующих записей (22%). Итоговый датасет: 4 145 строк.
        </div>
        """, unsafe_allow_html=True)
    with col_b:
        st.markdown("""
        <div class="info-box">
            <strong style="color:#D4A843;">Шаг 3 — Пропуски</strong><br>
            Пропущенные значения отсутствуют во всех столбцах. Дополнительная импутация не потребовалась.
        </div>
        <div class="info-box">
            <strong style="color:#D4A843;">Шаг 4 — Масштабирование</strong><br>
            Применён <code style="color:#D4A843;">StandardScaler</code> (Z-score нормализация) перед передачей
            данных в модели. Скейлер обучен только на тренировочной выборке (70% данных).
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # EDA — статистика
    st.markdown("""
    <div style="font-family:'Playfair Display',serif; font-size:22px; color:#F5EFE6; margin-bottom:16px;">
        Описательная статистика
    </div>
    """, unsafe_allow_html=True)

    desc = df.describe().round(3)
    st.dataframe(
        desc.style
            .background_gradient(cmap="RdPu", axis=None)
            .format("{:.3f}"),
        use_container_width=True,
        height=280,
    )

    # Предпросмотр данных
    st.markdown("""
    <div style="font-family:'Playfair Display',serif; font-size:22px; color:#F5EFE6; margin:24px 0 16px;">
        Предпросмотр данных
    </div>
    """, unsafe_allow_html=True)

    n_rows = st.slider("Число строк", 5, 50, 10, key="preview_rows")
    st.dataframe(df.head(n_rows), use_container_width=True, height=min(400, 40 + n_rows * 35))


# ─────────────────────────────────────────────
#  СТРАНИЦА 3 — ВИЗУАЛИЗАЦИИ
# ─────────────────────────────────────────────
elif "Визуализации" in page:
    df = load_data()

    st.markdown('<div class="page-title">Визуализации данных</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Зависимости, распределения и корреляции (целевая: fixed acidity)</div>', unsafe_allow_html=True)

    # Цветовая схема
    DARK_BG   = "#0D0A0B"
    CARD_BG   = "#1A1318"
    WINE_CLR  = "#8B1A1A"
    ROSE_CLR  = "#C0415A"
    GOLD_CLR  = "#D4A843"
    CREAM_CLR = "#F5EFE6"
    MUTED_CLR = "#9C7B88"

    plt.rcParams.update({
        "figure.facecolor":  DARK_BG,
        "axes.facecolor":    CARD_BG,
        "axes.edgecolor":    "#2E1F27",
        "axes.labelcolor":   CREAM_CLR,
        "xtick.color":       MUTED_CLR,
        "ytick.color":       MUTED_CLR,
        "text.color":        CREAM_CLR,
        "grid.color":        "#2E1F27",
        "grid.linestyle":    "--",
        "grid.linewidth":    0.5,
        "font.family":       "DejaVu Sans",
    })

    # ── VIZ 1: Распределение оценок качества ──────────────────────────
    st.markdown("""
    <div style="font-family:'Playfair Display',serif; font-size:22px; color:#F5EFE6; margin:0 0 16px;">
        1. Распределение оценок качества
    </div>
    """, unsafe_allow_html=True)

    fig1, ax1 = plt.subplots(figsize=(10, 4))
    fig1.patch.set_facecolor(DARK_BG)

    acidity_counts = df['fixed acidity'].value_counts().sort_index()
    colors_bar = [ROSE_CLR if q < 7 else GOLD_CLR if q < 9 else WINE_CLR
                  for q in acidity_counts.index]

    bars = ax1.bar(acidity_counts.index, acidity_counts.values,
                   color=colors_bar, width=0.6, edgecolor=DARK_BG, linewidth=1.5)

    for bar, val in zip(bars, acidity_counts.values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 15,
                 f"{val}", ha='center', va='bottom', fontsize=10,
                 color=CREAM_CLR, fontweight='bold')

    ax1.set_xlabel("Нелетучая кислотность (г/дм³)", fontsize=12, labelpad=8)
    ax1.set_ylabel("Количество образцов", fontsize=12, labelpad=8)
    ax1.set_title("Распределение нелетучей кислотности", fontsize=14, fontweight='bold',
                  color=CREAM_CLR, pad=14)
    ax1.grid(axis='y', alpha=0.4)
    ax1.set_axisbelow(True)

    legend_elements = [
        mpatches.Patch(color=WINE_CLR, label='Редкие оценки'),
        mpatches.Patch(color=ROSE_CLR, label='Большинство (5–6)'),
        mpatches.Patch(color=GOLD_CLR, label='Хорошее качество (7)'),
    ]
    ax1.legend(handles=legend_elements, framealpha=0.2, facecolor=CARD_BG,
               edgecolor="#2E1F27", labelcolor=CREAM_CLR, fontsize=9)
    plt.tight_layout()
    st.pyplot(fig1, use_container_width=True)
    plt.close(fig1)

    st.markdown("""
    <div class="info-box">
        <strong>Вывод:</strong> Распределение нелетучей кислотности близко к нормальному с небольшим смещением вправо.
        Большинство вин имеют кислотность 6–8 г/дм³.
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── VIZ 2: Тепловая карта корреляций ─────────────────────────────
    st.markdown("""
    <div style="font-family:'Playfair Display',serif; font-size:22px; color:#F5EFE6; margin:0 0 16px;">
        2. Корреляционная матрица
    </div>
    """, unsafe_allow_html=True)

    fig2, ax2 = plt.subplots(figsize=(11, 8))
    fig2.patch.set_facecolor(DARK_BG)

    corr = df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool))

    cmap = sns.diverging_palette(350, 30, s=80, l=40, as_cmap=True)
    sns.heatmap(
        corr, mask=mask, cmap=cmap, vmin=-1, vmax=1,
        annot=True, fmt=".2f", annot_kws={"size": 8, "color": CREAM_CLR},
        linewidths=0.5, linecolor="#0D0A0B",
        ax=ax2, cbar_kws={"shrink": 0.7},
        square=True,
    )
    ax2.set_title("Корреляции между признаками", fontsize=13, fontweight='bold',
                  color=CREAM_CLR, pad=14)
    ax2.tick_params(axis='x', rotation=45, labelsize=9)
    ax2.tick_params(axis='y', rotation=0,  labelsize=9)
    plt.tight_layout()
    st.pyplot(fig2, use_container_width=True)
    plt.close(fig2)

    st.markdown("""
    <div class="info-box">
        <strong>Вывод:</strong> Наибольшая положительная корреляция с fixed acidity — у <em>citric acid</em> и <em>density</em>.
        Летучая кислотность (<em>volatile acidity</em>) имеет отрицательную связь.
        Плотность и общий SO₂ имеют тесную взаимную корреляцию.
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── VIZ 3: Boxplot признаков по оценке ───────────────────────────
    st.markdown("""
    <div style="font-family:'Playfair Display',serif; font-size:22px; color:#F5EFE6; margin:0 0 16px;">
        3. Топ-признаки по оценке качества
    </div>
    """, unsafe_allow_html=True)

    top_features = ["alcohol", "volatile acidity", "sulphates", "density"]
    fig3, axes3 = plt.subplots(2, 2, figsize=(12, 8))
    fig3.patch.set_facecolor(DARK_BG)

    palette = sns.color_palette([WINE_CLR, "#A0283A", ROSE_CLR, "#D45F50",
                                  GOLD_CLR, "#C89030", "#A06820"])

    for ax, feat in zip(axes3.flatten(), top_features):
        sns.boxplot(
            data=df, x='fixed acidity', y=feat,
            palette=palette, ax=ax,
            width=0.55, linewidth=1.0,
            flierprops=dict(marker='o', markersize=3, alpha=0.4,
                            markerfacecolor=MUTED_CLR, markeredgecolor='none'),
        )
        ax.set_title(feat.replace('_', ' ').title(), fontsize=11,
                     fontweight='bold', color=CREAM_CLR)
        ax.set_xlabel("Нелетучая кислотность", fontsize=9, labelpad=4)
        ax.set_ylabel(feat, fontsize=9, labelpad=4)
        ax.grid(axis='y', alpha=0.3)
        ax.set_axisbelow(True)

    plt.suptitle("Распределение ключевых признаков по кислотности",
                 fontsize=13, fontweight='bold', color=CREAM_CLR, y=1.01)
    plt.tight_layout()
    st.pyplot(fig3, use_container_width=True)
    plt.close(fig3)

    st.markdown("""
    <div class="info-box">
        <strong>Вывод:</strong> Вина с высоким качеством (7–8) содержат больше алкоголя и меньше
        летучей кислотности. Плотность у них ниже — что ожидаемо при высоком содержании алкоголя.
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── VIZ 4: Сравнение красного и белого вина ──────────────────────
    st.markdown("""
    <div style="font-family:'Playfair Display',serif; font-size:22px; color:#F5EFE6; margin:0 0 16px;">
        4. Красное vs. Белое — распределение оценок
    </div>
    """, unsafe_allow_html=True)

    fig4, axes4 = plt.subplots(1, 2, figsize=(12, 4))
    fig4.patch.set_facecolor(DARK_BG)

    for ax, (is_red_val, label, color) in zip(
        axes4,
        [(1, "Красное вино", WINE_CLR), (0, "Белое вино", ROSE_CLR)]
    ):
        subset = df[df['is_red'] == is_red_val]['fixed acidity'].value_counts().sort_index()
        pct = (subset / subset.sum() * 100).round(1)
        bars_v = ax.bar(subset.index, pct.values, color=color, width=0.6,
                        edgecolor=DARK_BG, linewidth=1.2, alpha=0.9)
        for bar, val in zip(bars_v, pct.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f"{val:.0f}%", ha='center', va='bottom', fontsize=9,
                    color=CREAM_CLR)
        ax.set_title(label, fontsize=12, fontweight='bold', color=CREAM_CLR)
        ax.set_xlabel("Оценка", fontsize=10)
        ax.set_ylabel("% от типа вина", fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        ax.set_axisbelow(True)

    plt.suptitle("Распределение кислотности: красное vs. белое",
                 fontsize=13, fontweight='bold', color=CREAM_CLR)
    plt.tight_layout()
    st.pyplot(fig4, use_container_width=True)
    plt.close(fig4)

    st.markdown("""
    <div class="info-box">
        <strong>Вывод:</strong> Красные вина в среднем имеют более высокую нелетучую кислотность,
        что характерно для сортов с высоким содержанием танинов.
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── VIZ 5: Scatter alcohol vs fixed acidity ────────────────────────
    st.markdown("""
    <div style="font-family:'Playfair Display',serif; font-size:22px; color:#F5EFE6; margin:0 0 16px;">
        5. Алкоголь vs. Оценка качества
    </div>
    """, unsafe_allow_html=True)

    fig5, ax5 = plt.subplots(figsize=(10, 4))
    fig5.patch.set_facecolor(DARK_BG)

    acidity_colors = {3: "#4A0D0D", 5: "#8B1A1A", 7: "#B03040",
                      9: "#C0415A", 11: "#D4A843", 13: "#E8C060", 15: "#F5EFE6"}
    for q in sorted(df['fixed acidity'].unique()):
        subset = df[df['fixed acidity'] == q]
        ax5.scatter(subset['alcohol'], subset['fixed acidity'],
                    alpha=0.25, s=20, color=acidity_colors.get(q, MUTED_CLR),
                    label=str(q))

    # Trend line
    z = np.polyfit(df['alcohol'], df['fixed acidity'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(df['alcohol'].min(), df['alcohol'].max(), 100)
    ax5.plot(x_line, p(x_line), color=GOLD_CLR, linewidth=2.5,
             linestyle='--', label='Тренд', zorder=5)

    ax5.set_xlabel("Содержание алкоголя (% об.)", fontsize=11)
    ax5.set_ylabel("Нелетучая кислотность (г/дм³)", fontsize=11)
    ax5.set_title("Зависимость нелетучей кислотности от содержания алкоголя",
                  fontsize=13, fontweight='bold', color=CREAM_CLR)
    ax5.legend(title="Оценка", framealpha=0.3, facecolor=CARD_BG,
               edgecolor="#2E1F27", ncol=4, fontsize=8)
    ax5.grid(alpha=0.3)
    ax5.set_axisbelow(True)
    plt.tight_layout()
    st.pyplot(fig5, use_container_width=True)
    plt.close(fig5)

    st.markdown("""
    <div class="info-box">
        <strong>Вывод:</strong> Связь между содержанием алкоголя и нелетучей кислотностью незначительна.
        Кислотность в большей степени определяется сортом винограда и технологией производства.
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  СТРАНИЦА 4 — ПРЕДСКАЗАНИЕ
# ─────────────────────────────────────────────
elif "Предсказание" in page:
    df = load_data()
    models  = load_models()
    scores  = load_scores()

    st.markdown('<div class="page-title">Предсказание нелетучей кислотности</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Инференс шести ML-моделей для предсказания fixed acidity</div>', unsafe_allow_html=True)

    # ── Описание моделей ──────────────────────────────────────────────
    st.markdown("""
    <div style="font-family:'Playfair Display',serif; font-size:22px; color:#F5EFE6; margin-bottom:16px;">
        Доступные модели
    </div>
    """, unsafe_allow_html=True)

    model_meta = {
        "ML1 — Polynomial Regression":        ("Полиномиальная регрессия степени 2 с GridSearchCV", "Полиномиальная"),
        "ML2 — Gradient Boosting":            ("Ансамбль последовательных деревьев с RandomizedSearchCV", "Бустинг"),
        "ML3 — HistGradient Boosting":        ("Продвинутый бустинг на гистограммах (≈ LightGBM)", "Продв. бустинг"),
        "ML4 — Bagging (Decision Trees)":     ("50 независимых деревьев, голосование (бэггинг)", "Бэггинг"),
        "ML5 — Stacking (DT+KNN+SVR→Ridge)": ("Мета-модель Ridge поверх DT, kNN и SVR (стекинг)", "Стекинг"),
        "ML6 — Random Forest":                ("300 деревьев с feature randomness (бэггинг+)", "Случайный лес"),
    }

    best_model_name = max(scores, key=scores.get)

    cols_models = st.columns(3)
    for i, (name, (desc, tag)) in enumerate(model_meta.items()):
        r2_val = scores.get(name, 0)
        is_best = name == best_model_name
        badge = " (лучшая)" if is_best else ""
        with cols_models[i % 3]:
            st.markdown(f"""
            <div class="model-card {'best' if is_best else ''}">
                <div class="model-name">{name.split('—')[0].strip()}<span class="model-tag">{tag}</span></div>
                <div style="font-size:12px; color:#9C7B88; margin:6px 0 10px;">{desc}</div>
                <div style="display:flex; align-items:baseline; gap:8px;">
                    <div class="model-r2">{r2_val:.4f}</div>
                    <div style="font-size:11px; color:#9C7B88;">R² test{badge}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Вкладки: ручной ввод / загрузка CSV ──────────────────────────
    tab_manual, tab_csv = st.tabs(["Ручной ввод", "Загрузка CSV"])

    feature_names = list(df.drop(columns=['fixed acidity']).columns)
    FEATURE_RANGES = {
        "volatile acidity":     (0.08, 1.58, 0.34, "г/дм³"),
        "citric acid":          (0.0, 1.66, 0.32,  "г/дм³"),
        "residual sugar":       (0.6, 65.8, 5.4,   "г/дм³"),
        "chlorides":            (0.009, 0.346, 0.056, "г/дм³"),
        "free sulfur dioxide":  (1, 289, 30,       "мг/дм³"),
        "total sulfur dioxide": (6, 440, 115,      "мг/дм³"),
        "density":              (0.987, 1.039, 0.994, "г/см³"),
        "pH":                   (2.72, 4.01, 3.21, "—"),
        "sulphates":            (0.22, 2.0, 0.53,  "г/дм³"),
        "alcohol":              (8.0, 14.9, 10.5,  "% об."),
        "is_red":               (0, 1, 0,          "0=белое, 1=красное"),
        "quality":              (3, 9, 6,          "оценка 3–9"),
    }

    def interpret_acidity(val):
        val = round(val, 1)
        if val < 5.0:
            return "Низкая кислотность", "#8B1A1A"
        elif val < 7.0:
            return "Средняя кислотность", "#C0415A"
        elif val < 9.0:
            return "Нормальная кислотность", "#D4A843"
        elif val < 11.0:
            return "Повышенная кислотность", "#C8A030"
        else:
            return "Высокая кислотность", "#E8C060"

    def validate_inputs(vals):
        errors = []
        for feat, val in vals.items():
            rng = FEATURE_RANGES[feat]
            lo, hi = rng[0], rng[1]
            if val < lo or val > hi:
                errors.append(f"<b>{feat}</b>: {val} выходит за пределы [{lo}, {hi}] {rng[3]}")
        return errors

    # Выбор модели (общий для обеих вкладок)
    selected_model = st.selectbox(
        "Выберите модель для предсказания",
        list(models.keys()),
        index=list(models.keys()).index(best_model_name),
    )
    model_obj = models[selected_model]

    # ── Ручной ввод ─────────────────────────────────────────────────
    with tab_manual:
        st.markdown("""
        <div class="info-box" style="margin-bottom:20px;">
            Введите физико-химические характеристики вина. Значения автоматически
            проверяются на допустимые диапазоны на основе обучающих данных.
        </div>
        """, unsafe_allow_html=True)

        input_vals = {}
        col_left, col_right = st.columns(2)

        features_left  = feature_names[:6]
        features_right = feature_names[6:]

        for feat_list, col in [(features_left, col_left), (features_right, col_right)]:
            with col:
                for feat in feat_list:
                    lo, hi, default, unit = FEATURE_RANGES[feat]
                    if feat == "is_red":
                        wine_type = st.selectbox(
                            f"Тип вина ({unit})",
                            ["Белое (0)", "Красное (1)"],
                            key=f"inp_{feat}",
                        )
                        input_vals[feat] = 1.0 if "Красное" in wine_type else 0.0
                    else:
                        step = 0.01 if hi - lo < 5 else (1.0 if hi > 50 else 0.01)
                        input_vals[feat] = st.number_input(
                            f"{feat} ({unit})",
                            min_value=float(lo) * 0.5,
                            max_value=float(hi) * 1.5,
                            value=float(default),
                            step=float(step),
                            key=f"inp_{feat}",
                        )

        # Валидация и кнопка
        errors = validate_inputs(input_vals)
        if errors:
            for e in errors:
                st.markdown(f'<div class="val-error">{e}</div>', unsafe_allow_html=True)

        predict_btn = st.button("Предсказать качество", type="primary",
                                use_container_width=True, disabled=bool(errors))

        if predict_btn:
            X_new = np.array([[input_vals[f] for f in feature_names]])
            pred = float(model_obj.predict(X_new)[0])
            pred_clipped = np.clip(pred, 3.8, 15.9)
            label, color = interpret_acidity(pred_clipped)

            st.markdown(f"""
            <div class="result-box" style="margin-top:24px;">
                <div style="font-size:13px; text-transform:uppercase; letter-spacing:2px; color:#9C7B88; margin-bottom:12px;">
                    Результат предсказания — {selected_model}
                </div>
                <div class="result-number" style="color:{color};">{pred_clipped:.2f}</div>
                <div class="result-label">нелетучая кислотность (г/дм³)</div>
                <div class="result-interp">{label}</div>
                <div style="margin-top:16px; font-size:13px; color:#6B4E5A;">
                    R² модели на тест. выборке: <span style="color:{color}; font-weight:600;">{scores.get(selected_model, 0):.4f}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ── CSV ─────────────────────────────────────────────────────────
    with tab_csv:
        st.markdown("""
        <div class="info-box" style="margin-bottom:20px;">
            Загрузите файл CSV с признаками вина. Колонка <code style='color:#D4A843;'>fixed acidity</code> — опциональна;
            если есть, будет рассчитана ошибка. Порядок и названия остальных колонок должны
            совпадать с обучающими данными.
        </div>
        """, unsafe_allow_html=True)

        expected_cols = feature_names
        st.markdown(f"""
        <div style="font-size:12px; color:#9C7B88; margin-bottom:12px;">
            Ожидаемые колонки (без fixed acidity — это целевая):
            {''.join(f'<span class="pill">{c}</span>' for c in expected_cols)}
        </div>
        """, unsafe_allow_html=True)

        uploaded = st.file_uploader("Загрузите CSV-файл", type=["csv"])

        if uploaded is not None:
            try:
                df_up = pd.read_csv(uploaded)
                has_target = 'fixed acidity' in df_up.columns

                # Проверяем наличие всех признаков
                missing_cols = [c for c in feature_names if c not in df_up.columns]
                if missing_cols:
                    st.error(f"Отсутствуют колонки: {missing_cols}")
                else:
                    X_up = df_up[feature_names]
                    preds = model_obj.predict(X_up)
                    preds_clipped = np.clip(preds, 3.8, 15.9)

                    df_result = df_up.copy()
                    df_result[f'predicted_fixed_acidity ({selected_model.split("—")[0].strip()})'] = preds_clipped.round(2)

                    st.success(f"Предсказано {len(preds)} строк")

                    if has_target:
                        from sklearn.metrics import r2_score, mean_absolute_error
                        r2  = r2_score(df_up['fixed acidity'], preds)
                        mae = mean_absolute_error(df_up['fixed acidity'], preds)
                        col_r2, col_mae = st.columns(2)
                        col_r2.metric("R² на загруженных данных", f"{r2:.4f}")
                        col_mae.metric("MAE",                    f"{mae:.4f}")

                    st.dataframe(df_result, use_container_width=True, height=350)

                    # Скачать результат
                    csv_out = df_result.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        "Скачать результаты CSV",
                        data=csv_out,
                        file_name="wine_fixed_acidity_predictions.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

            except Exception as e:
                st.error(f"Ошибка обработки файла: {e}")

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Сравнение всех моделей на текущем вводе ───────────────────────
    st.markdown("""
    <div style="font-family:'Playfair Display',serif; font-size:22px; color:#F5EFE6; margin-bottom:16px;">
        Сравнение всех моделей
    </div>
    """, unsafe_allow_html=True)

    rows_cmp = ""
    for name, mdl in models.items():
        r2v = scores.get(name, 0)
        is_b = "best-row" if name == best_model_name else ""
        crown = " (лучшая)" if name == best_model_name else ""
        _, tag = model_meta[name]
        rows_cmp += (
            f"<tr class='{is_b}'>"
            f"<td>{name}{crown}</td>"
            f"<td><span class='model-tag'>{tag}</span></td>"
            f"<td style='text-align:center;'>{r2v:.4f}</td>"
            f"</tr>"
        )

    st.markdown(f"""
    <table class="styled-table">
        <thead><tr><th>Модель</th><th>Тип</th><th style='text-align:center;'>R² (test)</th></tr></thead>
        <tbody>{rows_cmp}</tbody>
    </table>
    """, unsafe_allow_html=True)
