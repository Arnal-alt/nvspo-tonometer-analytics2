import re
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    r2_score,
    mean_squared_error,
    mean_absolute_error,
    accuracy_score,
)
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.stats import pearsonr, spearmanr, mode as scipy_mode

st.set_page_config(
    page_title="НВСПО — Аналитика и ML (Streamlit)",
    page_icon="📊",
    layout="wide",
)

DEFAULT_CSV_CANDIDATES = [
    "tonometer_kyrgyzstan_235_v3.csv",
    "tonometer_kyrgyzstan_235_v2.csv",
    "tonometer_kyrgyzstan_235_updated.csv",
    "tonometer_kyrgyzstan_235.csv",
]

PRESSURE_STATES = ["Низкое", "Нормальное", "Высокое"]
PRESSURE_CODE_MAP = {"Низкое": 0, "Нормальное": 1, "Высокое": 2}


def normalize_pressure_label(raw: str) -> str | None:
    s = str(raw).strip().lower()
    if not s or s in ("nan", "none", "null", "-", "—", "не определено"):
        return None
    if any(k in s for k in ("низк", "гипотон", "low")):
        return "Низкое"
    if any(k in s for k in ("высок", "повыш", "гипертон", "high")):
        return "Высокое"
    if any(k in s for k in ("норм", "norm")):
        return "Нормальное"
    return None


def classify_bp_values(sbp: float | None, dbp: float | None) -> str | None:
    if pd.isna(sbp) and pd.isna(dbp):
        return None
    if (pd.notna(sbp) and sbp < 95) or (pd.notna(dbp) and dbp < 62):
        return "Низкое"
    if (pd.notna(sbp) and sbp >= 135) or (pd.notna(dbp) and dbp >= 88):
        return "Высокое"
    return "Нормальное"


def parse_bp_pair(val) -> tuple[float, float]:
    s_str = "" if pd.isna(val) else str(val).strip()
    m = re.search(r"(\d{2,3})\s*[/\\-]\s*(\d{2,3})", s_str)
    if m:
        return float(m.group(1)), float(m.group(2))
    nums = re.findall(r"\d{2,3}(?:[.,]\d+)?", s_str)
    if len(nums) >= 2:
        return float(nums[0].replace(",", ".")), float(nums[1].replace(",", "."))
    return np.nan, np.nan


def add_pressure_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Формирует единый столбик 'Давление' вида '120/80' и столбик 'Состояние_давления'
    (только Низкое / Нормальное / Высокое), не оставляя лишних колонок САД и ДАД."""
    out = df.copy()

    if "Давление" not in out.columns and ("САД" in out.columns or "ДАД" in out.columns):
        s_col = out["САД"] if "САД" in out.columns else pd.Series([np.nan] * len(out), index=out.index)
        d_col = out["ДАД"] if "ДАД" in out.columns else pd.Series([np.nan] * len(out), index=out.index)
        out["Давление"] = [
            f"{int(round(s))}/{int(round(d))}" if (pd.notna(s) and pd.notna(d)) else np.nan
            for s, d in zip(s_col, d_col)
        ]

    drop_bp_split = [c for c in ("САД", "ДАД") if c in out.columns]
    if drop_bp_split:
        out = out.drop(columns=drop_bp_split)

    bp_source_col = None
    for col in out.columns:
        low = col.lower()
        if col not in ("Состояние_давления", "Давление_код") and any(k in low for k in ("давлен", "тонометр", "bp", "ад")):
            bp_source_col = col
            break

    state_vals = []
    if bp_source_col is not None:
        formatted_bp = []
        for val in out[bp_source_col]:
            sbp, dbp = parse_bp_pair(val)
            if pd.notna(sbp) and pd.notna(dbp):
                formatted_bp.append(f"{int(round(sbp))}/{int(round(dbp))}")
                state_vals.append(classify_bp_values(sbp, dbp))
            else:
                raw_s = "" if pd.isna(val) else str(val).strip()
                formatted_bp.append(raw_s if raw_s else np.nan)
                state_vals.append(normalize_pressure_label(raw_s))
        out["Давление"] = formatted_bp

    existing_state_col = None
    for col in out.columns:
        if "состояние" in col.lower() and ("давл" in col.lower() or "ад" in col.lower()):
            existing_state_col = col
            break

    if existing_state_col is not None:
        normalized = [normalize_pressure_label(v) for v in out[existing_state_col]]
        merged = [n if n is not None else s for n, s in zip(normalized, state_vals)] if state_vals else normalized
        out["Состояние_давления"] = pd.Categorical(merged, categories=PRESSURE_STATES)
    elif state_vals:
        out["Состояние_давления"] = pd.Categorical(state_vals, categories=PRESSURE_STATES)
    else:
        out["Состояние_давления"] = pd.Categorical([None] * len(out), categories=PRESSURE_STATES)

    cleaned_state = out["Состояние_давления"].astype(str).replace("nan", np.nan)
    cleaned_state = cleaned_state.where(cleaned_state.isin(PRESSURE_STATES), np.nan)
    out["Состояние_давления"] = pd.Categorical(cleaned_state, categories=PRESSURE_STATES)
    out["Давление_код"] = out["Состояние_давления"].map(PRESSURE_CODE_MAP).astype(float)

    return out


def encode_series_to_numeric(ser: pd.Series) -> pd.Series:
    """Переводит любой столбец (включая 'Давление' вида '120/80', 'Состояние_давления',
    'Работа', 'Любимый_цвет', 'Курение' и др.) в числовой вектор для корреляций и моделей."""
    if pd.api.types.is_bool_dtype(ser):
        return ser.astype(float)
    if pd.api.types.is_numeric_dtype(ser):
        return pd.to_numeric(ser, errors="coerce").astype(float)
    if ser.name == "Состояние_давления":
        return ser.astype(str).map(PRESSURE_CODE_MAP).astype(float)
    if ser.name == "Давление":
        vals = []
        for v in ser:
            sbp, dbp = parse_bp_pair(v)
            if pd.notna(sbp) and pd.notna(dbp):
                vals.append(0.5 * (sbp + dbp))
            else:
                vals.append(np.nan)
        return pd.Series(vals, index=ser.index, dtype=float)

    non_null = ser.dropna()
    if non_null.empty:
        return pd.Series(np.nan, index=ser.index, dtype=float)

    as_str = ser.astype(str).str.strip()
    num_try = pd.to_numeric(as_str.str.replace(",", ".", regex=False), errors="coerce")
    if num_try.notna().sum() >= max(2, int(0.6 * len(non_null))):
        return num_try.astype(float)

    binary_map = {
        "нет": 0.0,
        "no": 0.0,
        "false": 0.0,
        "0": 0.0,
        "не курит": 0.0,
        "некурящий": 0.0,
        "да": 1.0,
        "yes": 1.0,
        "true": 1.0,
        "1": 1.0,
        "курит": 1.0,
        "курящий": 1.0,
        "бросил": 0.5,
        "иногда": 0.5,
    }
    bin_try = as_str.str.lower().map(binary_map)
    if bin_try.notna().sum() >= max(2, int(0.6 * len(non_null))):
        return bin_try.astype(float)

    cats = sorted(non_null.astype(str).str.strip().unique().tolist())
    cat_map = {c: float(i) for i, c in enumerate(cats)}
    return as_str.map(lambda x: cat_map.get(x, np.nan)).astype(float)


def build_all_numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    cols_dict = {}
    for col in df.columns:
        if col == "Давление_код":
            continue
        enc = encode_series_to_numeric(df[col])
        if enc.notna().sum() >= 2:
            cols_dict[col] = enc
    return pd.DataFrame(cols_dict, index=df.index)


def format_bp_mean_median(bp_series: pd.Series) -> str:
    pairs = [parse_bp_pair(v) for v in bp_series.dropna()]
    valid = [(s, d) for s, d in pairs if pd.notna(s) and pd.notna(d)]
    if not valid:
        return "—"
    s_arr = np.array([x[0] for x in valid], dtype=float)
    d_arr = np.array([x[1] for x in valid], dtype=float)
    return f"{np.mean(s_arr):.1f}/{np.mean(d_arr):.1f}"


def generate_dataset_v3(n: int = 235, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    regions = [
        "Бишкек",
        "Ош",
        "Чуйская обл.",
        "Иссык-Кульская обл.",
        "Джалал-Абадская обл.",
        "Нарынская обл.",
        "Таласская обл.",
        "Баткенская обл.",
    ]
    region_probs = np.array([0.24, 0.14, 0.18, 0.10, 0.14, 0.06, 0.06, 0.08], dtype=float)
    region_probs /= region_probs.sum()

    genders = rng.choice(["Мужской", "Женский"], size=n, p=[0.48, 0.52])
    age = rng.integers(18, 76, size=n)
    region = rng.choice(regions, size=n, p=region_probs)
    settlement_type = [
        rng.choice(["Город", "Село"], p=[0.85, 0.15])
        if r in ("Бишкек", "Ош")
        else rng.choice(["Село", "Город"], p=[0.75, 0.25])
        for r in region
    ]

    jobs = [
        "IT / Разработка",
        "Медицина",
        "Образование",
        "Торговля / Бизнес",
        "Транспорт / Логистика",
        "Госслужба",
        "Студент / Учёба",
        "Пенсионер",
        "Рабочая специальность",
    ]
    job_probs = np.array([0.11, 0.10, 0.12, 0.15, 0.09, 0.08, 0.10, 0.08, 0.09], dtype=float)
    job_probs /= job_probs.sum()
    work = rng.choice(jobs, size=n, p=job_probs)

    colors = ["Синий", "Зелёный", "Чёрный", "Белый", "Красный", "Серый", "Бирюзовый", "Фиолетовый"]
    fav_color = rng.choice(colors, size=n)

    bmi = np.round(rng.normal(26.2, 4.4, size=n).clip(16.5, 43.5), 1)
    hr = rng.integers(58, 108, size=n)
    shoe = np.where(genders == "Мужской", rng.integers(40, 46, size=n), rng.integers(36, 42, size=n))
    smoking = rng.choice(["Нет", "Да"], size=n, p=[0.68, 0.32])
    smoke_flag = (smoking == "Да").astype(float)

    stress_map = {
        "Транспорт / Логистика": 6.0,
        "Торговля / Бизнес": 5.0,
        "Медицина": 4.5,
        "Госслужба": 3.5,
        "Рабочая специальность": 3.0,
        "Образование": 2.0,
        "IT / Разработка": 2.5,
        "Пенсионер": 1.5,
        "Студент / Учёба": 0.0,
    }
    work_shift = np.array([stress_map[w] for w in work])

    sbp = np.round(
        95 + 0.42 * age + 1.02 * (bmi - 22) + 7.5 * smoke_flag + work_shift + rng.normal(0, 8.5, size=n)
    ).clip(85, 195).astype(int)
    dbp = np.round(
        60 + 0.20 * age + 0.62 * (bmi - 22) + 4.5 * smoke_flag + 0.6 * work_shift + rng.normal(0, 6.0, size=n)
    ).clip(52, 120).astype(int)

    bp_combined = [f"{int(s)}/{int(d)}" for s, d in zip(sbp, dbp)]
    state = [classify_bp_values(s, d) for s, d in zip(sbp, dbp)]
    code = [PRESSURE_CODE_MAP[v] for v in state]

    return pd.DataFrame({
        "ID": np.arange(1, n + 1),
        "Пол": genders,
        "Возраст": age,
        "Регион": region,
        "Тип_населенного_пункта": settlement_type,
        "Работа": work,
        "Любимый_цвет": fav_color,
        "ИМТ": bmi,
        "Пульс": hr,
        "Размер_обуви": shoe,
        "Курение": smoking,
        "Давление": bp_combined,
        "Состояние_давления": state,
        "Давление_код": code,
    })


def compute_full_statistics(df_sub: pd.DataFrame) -> pd.DataFrame:
    rows = []
    enc_frame = build_all_numeric_frame(df_sub)

    for col in enc_frame.columns:
        s = enc_frame[col].dropna()
        if s.empty:
            continue
        arr = s.to_numpy(dtype=float)
        n_val = len(arr)
        mean_val = float(np.mean(arr))
        median_val = float(np.median(arr))
        min_val = float(np.min(arr))
        max_val = float(np.max(arr))
        range_val = max_val - min_val
        ddof_val = 1 if n_val > 1 else 0
        var_sample = float(np.var(arr, ddof=ddof_val))
        var_pop = float(np.var(arr, ddof=0))
        std_sample = float(np.std(arr, ddof=ddof_val))
        q25 = float(np.percentile(arr, 25))
        q75 = float(np.percentile(arr, 75))
        iqr_val = q75 - q25

        if col == "Давление" and "Давление" in df_sub.columns:
            raw_bp = df_sub["Давление"].dropna().astype(str).str.strip()
            vc_bp = raw_bp.value_counts()
            mode_display = f"{vc_bp.index[0]} ({int(vc_bp.iloc[0])})" if not vc_bp.empty else "—"
            mean_display = format_bp_mean_median(df_sub["Давление"])
        elif col in df_sub.columns and not pd.api.types.is_numeric_dtype(df_sub[col]):
            raw_non_null = df_sub[col].dropna().astype(str).str.strip()
            if not raw_non_null.empty:
                vc = raw_non_null.value_counts()
                mode_display = f"{vc.index[0]} ({int(vc.iloc[0])})"
            else:
                mode_display = "—"
            mean_display = f"{mean_val:.3f}"
        else:
            m_res = scipy_mode(arr, keepdims=False)
            m_val = float(np.atleast_1d(m_res.mode)[0])
            m_cnt = int(np.atleast_1d(m_res.count)[0])
            mode_display = f"{m_val:g} ({m_cnt})"
            mean_display = f"{mean_val:.3f}"

        rows.append({
            "Признак": col,
            "Кол-во (N)": n_val,
            "Среднее арифм.": mean_display,
            "Медиана": round(median_val, 3),
            "Мода (частота)": mode_display,
            "Минимум": round(min_val, 3),
            "Максимум": round(max_val, 3),
            "Размах": round(range_val, 3),
            "Дисперсия (s²)": round(var_sample, 3),
            "Дисперсия (σ²)": round(var_pop, 3),
            "Ст. отклонение (s)": round(std_sample, 3),
            "Q25": round(q25, 3),
            "Q75": round(q75, 3),
            "IQR": round(iqr_val, 3),
        })

    return pd.DataFrame(rows)


def safe_linkage(X: np.ndarray, method: str, metric: str):
    """Безопасный вызов scipy.cluster.hierarchy.linkage для любых выбранных метрик."""
    if method == "ward":
        return linkage(X, method="ward", metric="euclidean"), "euclidean"
    if metric == "manhattan":
        return linkage(X, method=method, metric="cityblock"), "cityblock (manhattan)"
    return linkage(X, method=method, metric=metric), metric


@st.cache_data
def load_base_data(uploaded_file) -> tuple[pd.DataFrame, str]:
    if uploaded_file is not None:
        name = uploaded_file.name.lower()
        if name.endswith(".csv"):
            base_df = pd.read_csv(uploaded_file)
        elif name.endswith((".xlsx", ".xls")):
            base_df = pd.read_excel(uploaded_file)
        else:
            base_df = pd.read_csv(uploaded_file)
        source = uploaded_file.name
    else:
        for cand in DEFAULT_CSV_CANDIDATES:
            try:
                base_df = pd.read_csv(cand)
                source = cand
                break
            except FileNotFoundError:
                continue
        else:
            base_df = generate_dataset_v3()
            source = "tonometer_kyrgyzstan_235_v3.csv (синтетический пример)"

    return add_pressure_columns(base_df), source


st.sidebar.title("⚙️ Настройки и фильтры")
uploaded_file = st.sidebar.file_uploader(
    "Загрузите CSV или XLSX файл",
    type=["csv", "xlsx", "xls"],
)
base_df, data_source = load_base_data(uploaded_file)
st.sidebar.caption(f"Источник данных: **{data_source}** ({len(base_df)} строк)")

dataset_key = f"{data_source}_{len(base_df)}"
if "working_df" not in st.session_state or st.session_state.get("dataset_key") != dataset_key:
    st.session_state["working_df"] = base_df.copy()
    st.session_state["dataset_key"] = dataset_key

if st.sidebar.button("🔄 Сбросить изменения данных"):
    st.session_state["working_df"] = base_df.copy()
    st.rerun()

df = add_pressure_columns(st.session_state["working_df"])

st.sidebar.markdown("### 🔎 Фильтры выборки")
selected_states = st.sidebar.multiselect(
    "Состояние давления (3 группы)",
    PRESSURE_STATES,
    default=PRESSURE_STATES,
)

df_filtered = df.copy()
if selected_states:
    df_filtered = df_filtered[
        df_filtered["Состояние_давления"].isin(selected_states) | df_filtered["Состояние_давления"].isna()
    ]

if "Работа" in df_filtered.columns:
    work_opts = sorted(df["Работа"].dropna().astype(str).unique().tolist())
    sel_work = st.sidebar.multiselect("Работа / сфера деятельности", work_opts, default=work_opts)
    if sel_work:
        df_filtered = df_filtered[df_filtered["Работа"].astype(str).isin(sel_work)]

if "Любимый_цвет" in df_filtered.columns:
    color_opts = sorted(df["Любимый_цвет"].dropna().astype(str).unique().tolist())
    sel_color = st.sidebar.multiselect("Любимый цвет", color_opts, default=color_opts)
    if sel_color:
        df_filtered = df_filtered[df_filtered["Любимый_цвет"].astype(str).isin(sel_color)]

if "Регион" in df_filtered.columns:
    reg_opts = sorted(df["Регион"].dropna().astype(str).unique().tolist())
    sel_reg = st.sidebar.multiselect("Регион", reg_opts, default=reg_opts)
    if sel_reg:
        df_filtered = df_filtered[df_filtered["Регион"].astype(str).isin(sel_reg)]

if "Пол" in df_filtered.columns:
    gender_opts = sorted(df["Пол"].dropna().astype(str).unique().tolist())
    sel_gender = st.sidebar.multiselect("Пол", gender_opts, default=gender_opts)
    if sel_gender:
        df_filtered = df_filtered[df_filtered["Пол"].astype(str).isin(sel_gender)]

if "Курение" in df_filtered.columns:
    smoke_opts = sorted(df["Курение"].dropna().astype(str).unique().tolist())
    sel_smoke = st.sidebar.multiselect("Курение", smoke_opts, default=smoke_opts)
    if sel_smoke:
        df_filtered = df_filtered[df_filtered["Курение"].astype(str).isin(sel_smoke)]

if "Возраст" in df_filtered.columns and pd.api.types.is_numeric_dtype(df["Возраст"]):
    age_min, age_max = int(df["Возраст"].min()), int(df["Возраст"].max())
    if age_min < age_max:
        age_range = st.sidebar.slider("Возраст", age_min, age_max, (age_min, age_max))
        df_filtered = df_filtered[
            df_filtered["Возраст"].isna()
            | ((df_filtered["Возраст"] >= age_range[0]) & (df_filtered["Возраст"] <= age_range[1]))
        ]

df_view = df_filtered.copy()
st.sidebar.info(f"Отфильтровано строк: **{len(df_view)}** из {len(df)}")

num_cols = df_view.select_dtypes(include=[np.number]).columns.tolist()
all_enc_df = build_all_numeric_frame(df_view)
all_cols = all_enc_df.columns.tolist()

st.title("📈 Интерактивное приложение по анализу данных и ML (НВСПО)")

tab_data, tab_stat, tab_corr, tab_clf, tab_clust, tab_reg, tab_ts = st.tabs(
    [
        "📋 Данные и фильтры",
        "📐 Статистика по фильтрам",
        "📊 Корреляция (Работа, Цвет, Давление и др.)",
        "🎯 Классификация и ROC",
        "🧩 Кластеризация",
        "📉 Линейная регрессия",
        "⏳ Временные ряды",
    ]
)

with tab_data:
    st.subheader("Данные, столбик 'Давление' ('120/80'), 'Состояние_давления' (3 группы) и редактирование")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Строк в выборке", len(df_view))
    c2.metric("Низкое давление", int((df_view["Состояние_давления"] == "Низкое").sum()))
    c3.metric("Нормальное давление", int((df_view["Состояние_давления"] == "Нормальное").sum()))
    c4.metric("Высокое давление", int((df_view["Состояние_давления"] == "Высокое").sum()))

    st.markdown("**Интерактивное редактирование таблицы (меняйте значения прямо в ячейках или добавляйте строки):**")
    editable_cols = [c for c in df.columns if c != "Давление_код"]
    edited = st.data_editor(
        df[editable_cols],
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "Давление": st.column_config.TextColumn("Давление", help="Формат 120/80"),
            "Состояние_давления": st.column_config.SelectboxColumn(
                "Состояние_давления",
                options=PRESSURE_STATES,
                required=False,
            ),
        },
        key="data_editor_main",
    )
    if st.button("💾 Применить изменения к анализу и графикам"):
        st.session_state["working_df"] = add_pressure_columns(edited)
        st.rerun()

    st.markdown("**Быстрое изменение столбца или добавление нового столбца:**")
    act_col1, act_col2 = st.columns(2)
    with act_col1:
        with st.expander("Изменить значения выбранного столбца"):
            target_edit_col = st.selectbox("Столбец для изменения", editable_cols, key="edit_col_sel")
            edit_mode = st.radio(
                "Способ изменения",
                ["Присвоить всем значение", "Умножить числовой столбец на число", "Заменить старое значение на новое"],
                key="edit_mode_sel",
            )
            if edit_mode == "Присвоить всем значение":
                new_val_txt = st.text_input("Новое значение", value="")
                if st.button("Применить к столбцу", key="btn_assign_all"):
                    w = st.session_state["working_df"].copy()
                    try:
                        parsed_num = float(new_val_txt.replace(",", "."))
                        w[target_edit_col] = parsed_num
                    except ValueError:
                        w[target_edit_col] = new_val_txt
                    st.session_state["working_df"] = add_pressure_columns(w)
                    st.rerun()
            elif edit_mode == "Умножить числовой столбец на число":
                factor = st.number_input("Множитель", value=1.0, step=0.1, key="mul_factor")
                if st.button("Умножить значения", key="btn_mul_col"):
                    w = st.session_state["working_df"].copy()
                    w[target_edit_col] = pd.to_numeric(w[target_edit_col], errors="coerce") * factor
                    st.session_state["working_df"] = add_pressure_columns(w)
                    st.rerun()
            else:
                old_v = st.text_input("Что заменить", value="", key="rep_old")
                new_v = st.text_input("На что заменить", value="", key="rep_new")
                if st.button("Заменить", key="btn_rep_val"):
                    w = st.session_state["working_df"].copy()
                    w[target_edit_col] = w[target_edit_col].replace(old_v, new_v)
                    st.session_state["working_df"] = add_pressure_columns(w)
                    st.rerun()

    with act_col2:
        with st.expander("Добавить новый столбец в данные"):
            new_col_name = st.text_input("Название нового столбца", value="Новый_признак", key="new_col_name")
            new_col_val = st.text_input("Значение по умолчанию для новых строк", value="0", key="new_col_val")
            if st.button("Добавить столбец", key="btn_add_col"):
                if new_col_name.strip():
                    w = st.session_state["working_df"].copy()
                    try:
                        val_to_set = float(new_col_val.replace(",", "."))
                    except ValueError:
                        val_to_set = new_col_val
                    w[new_col_name.strip()] = val_to_set
                    st.session_state["working_df"] = add_pressure_columns(w)
                    st.rerun()

    st.markdown("**Сводка по Состоянию давления и разрезам (Работа, Любимый цвет и др.):**")
    col_t1, col_t2 = st.columns([1, 2])
    with col_t1:
        vc = df_view["Состояние_давления"].value_counts(dropna=False)
        st.dataframe(vc.rename("Количество"), use_container_width=True)
    with col_t2:
        cat_candidates = [
            c
            for c in df_view.columns
            if c != "Состояние_давления"
            and (
                df_view[c].dtype == "object"
                or str(df_view[c].dtype) == "category"
                or df_view[c].nunique(dropna=True) <= 15
            )
        ]
        if cat_candidates:
            default_cross = "Работа" if "Работа" in cat_candidates else cat_candidates[0]
            cross_col = st.selectbox(
                "Сравнить Состояние_давления с признаком",
                cat_candidates,
                index=cat_candidates.index(default_cross),
            )
            ct = pd.crosstab(
                df_view[cross_col].fillna("Не указано"),
                df_view["Состояние_давления"].astype(str).replace("nan", "Не определено"),
            )
            st.dataframe(ct, use_container_width=True)

with tab_stat:
    st.subheader("Полная описательная статистика по текущим фильтрам")
    st.caption(
        "Все показатели пересчитываются автоматически с учётом выбранных в боковой панели фильтров "
        "(давление, работа, любимый цвет, регион, пол, курение, возраст)."
    )

    if len(df_view) == 0:
        st.warning("По текущим фильтрам не найдено ни одной строки. Ослабьте фильтры в боковой панели.")
    else:
        stat_df = compute_full_statistics(df_view)
        st.dataframe(stat_df, use_container_width=True)

        st.markdown("### Разбивка по группам с учётом фильтров (Работа, Любимый цвет, Состояние давления и др.)")
        group_candidates = [
            c
            for c in df_view.columns
            if c not in ("ID", "Давление", "Давление_код")
            and (
                df_view[c].dtype == "object"
                or str(df_view[c].dtype) == "category"
                or df_view[c].nunique(dropna=True) <= 20
            )
        ]
        metric_candidates = [c for c in all_cols if c != "Давление_код"]
        if group_candidates and metric_candidates:
            g_col1, g_col2 = st.columns(2)
            with g_col1:
                def_grp = "Работа" if "Работа" in group_candidates else group_candidates[0]
                grp_col = st.selectbox(
                    "Группировка по признаку",
                    group_candidates,
                    index=group_candidates.index(def_grp),
                    key="stat_grp_col",
                )
            with g_col2:
                def_m = "Давление" if "Давление" in metric_candidates else metric_candidates[0]
                met_col = st.selectbox(
                    "Показатель для статистики по группам",
                    metric_candidates,
                    index=metric_candidates.index(def_m),
                    key="stat_met_col",
                )

            def q25_fn(x):
                return float(np.percentile(x.dropna(), 25)) if len(x.dropna()) > 0 else np.nan

            def q75_fn(x):
                return float(np.percentile(x.dropna(), 75)) if len(x.dropna()) > 0 else np.nan

            def mode_fn(x):
                s = x.dropna()
                if s.empty:
                    return "—"
                m_r = scipy_mode(s.to_numpy(dtype=float), keepdims=False)
                return f"{float(np.atleast_1d(m_r.mode)[0]):g}"

            enc_for_grp = all_enc_df[met_col]
            tmp_grp = pd.DataFrame({
                "grp": df_view[grp_col].fillna("Не указано").astype(str),
                "num_val": enc_for_grp,
                "bp_str": df_view["Давление"] if "Давление" in df_view.columns else pd.Series([np.nan] * len(df_view), index=df_view.index),
                "state": df_view["Состояние_давления"],
            })

            grp_rows = []
            for g_name, g_df in tmp_grp.groupby("grp", observed=False):
                s_num = g_df["num_val"].dropna()
                n_cnt = len(s_num) if len(s_num) > 0 else len(g_df)
                if met_col == "Давление":
                    mean_cell = format_bp_mean_median(g_df["bp_str"])
                    bp_vc = g_df["bp_str"].dropna().astype(str).value_counts()
                    mode_cell = f"{bp_vc.index[0]} ({int(bp_vc.iloc[0])})" if not bp_vc.empty else "—"
                else:
                    mean_cell = f"{float(s_num.mean()):.3f}" if len(s_num) > 0 else "—"
                    mode_cell = mode_fn(s_num)

                med_cell = round(float(s_num.median()), 3) if len(s_num) > 0 else np.nan
                min_cell = round(float(s_num.min()), 3) if len(s_num) > 0 else np.nan
                max_cell = round(float(s_num.max()), 3) if len(s_num) > 0 else np.nan
                var_cell = round(float(np.var(s_num.to_numpy(dtype=float), ddof=1)), 3) if len(s_num) > 1 else 0.0
                std_cell = round(float(np.std(s_num.to_numpy(dtype=float), ddof=1)), 3) if len(s_num) > 1 else 0.0
                q25_cell = round(q25_fn(s_num), 3) if len(s_num) > 0 else np.nan
                q75_cell = round(q75_fn(s_num), 3) if len(s_num) > 0 else np.nan
                high_n = int((g_df["state"] == "Высокое").sum())
                high_pct = round(100.0 * high_n / len(g_df), 1) if len(g_df) > 0 else 0.0

                grp_rows.append({
                    grp_col: g_name,
                    "N": n_cnt,
                    "Среднее": mean_cell,
                    "Медиана": med_cell,
                    "Мода": mode_cell,
                    "Мин": min_cell,
                    "Макс": max_cell,
                    "Дисперсия": var_cell,
                    "Ст_откл": std_cell,
                    "Q25": q25_cell,
                    "Q75": q75_cell,
                    "Высокое_давление_кол-во": high_n,
                    "Доля_высокого_%": high_pct,
                })

            st.dataframe(pd.DataFrame(grp_rows), use_container_width=True)

with tab_corr:
    st.subheader("Корреляция между ВСЕМИ данными (Работа, Любимый цвет, Давление, Состояние давления, Курение и др.)")
    st.caption(
        "Все признаки (включая `Работа`, `Любимый_цвет`, `Давление`, `Состояние_давления`: 0 = Низкое, 1 = Нормальное, 2 = Высокое, "
        "`Курение`, `Регион`, `Пол` и числовые колонки) пересчитываются по текущей отфильтрованной выборке."
    )

    if len(all_cols) >= 2:
        col_sel1, col_sel2 = st.columns(2)
        with col_sel1:
            default_a = "Работа" if "Работа" in all_cols else all_cols[0]
            c_a = st.selectbox("Признак 1", all_cols, index=all_cols.index(default_a), key="corr_a")
        with col_sel2:
            b_candidates = [c for c in all_cols if c != c_a]
            default_b_idx = 0
            for idx_cand, name_cand in enumerate(b_candidates):
                if "давление" in name_cand.lower() or "цвет" in name_cand.lower():
                    default_b_idx = idx_cand
                    break
            c_b = st.selectbox("Признак 2", b_candidates, index=default_b_idx, key="corr_b")

        pair = all_enc_df[[c_a, c_b]].dropna()
        if len(pair) < 2:
            st.warning(
                f"Недостаточно парных наблюдений без пропусков между **{c_a}** и **{c_b}** "
                f"(найдено строк: {len(pair)}; нужно минимум 2). Выберите другие признаки или расширьте фильтр."
            )
        else:
            x_vec = pair[c_a].to_numpy(dtype=float)
            y_vec = pair[c_b].to_numpy(dtype=float)

            k1, k2, k3 = st.columns(3)
            if np.std(x_vec) == 0 or np.std(y_vec) == 0:
                k1.metric("Пирсон (r)", "N/A", "Константа (дисперсия = 0)")
                k2.metric("Спирмен (ρ)", "N/A", "Константа (дисперсия = 0)")
            else:
                r_p, p_p = pearsonr(x_vec, y_vec)
                r_s, p_s = spearmanr(x_vec, y_vec)
                k1.metric("Пирсон (r)", f"{r_p:.4f}", f"p-value = {p_p:.4g}")
                k2.metric("Спирмен (ρ)", f"{r_s:.4f}", f"p-value = {p_s:.4g}")
            k3.metric("Парных наблюдений (n)", len(pair))

            if c_a in ("Состояние_давления", "Давление") or c_b in ("Состояние_давления", "Давление"):
                other_col = c_b if c_a in ("Состояние_давления", "Давление") else c_a
                grp = df_view.groupby(df_view[other_col].fillna("Не указано"), observed=False).agg(
                    Всего=("Состояние_давления", "count"),
                    Высокое_давление=("Состояние_давления", lambda s: int((s == "Высокое").sum())),
                )
                grp["Доля_высокого_%"] = np.where(
                    grp["Всего"] > 0, np.round(100.0 * grp["Высокое_давление"] / grp["Всего"], 1), 0.0
                )
                st.markdown(f"**Связь с «Высоким» давлением по группам признака `{other_col}`:**")
                st.dataframe(grp, use_container_width=True)

            corr_candidates = st.multiselect(
                "Признаки в матрице корреляций (все)",
                all_cols,
                default=all_cols[: min(12, len(all_cols))],
            )
            if len(corr_candidates) >= 2:
                corr_method = st.radio("Метод матрицы", ["pearson", "spearman"], horizontal=True)
                corr_mat = all_enc_df[corr_candidates].corr(method=corr_method)
                fig, ax = plt.subplots(
                    figsize=(max(8, len(corr_candidates) * 0.85), max(5, len(corr_candidates) * 0.75))
                )
                sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax)
                ax.set_title(f"Матрица корреляций ({corr_method}) — все выбранные признаки")
                plt.tight_layout()
                st.pyplot(fig)
    else:
        st.info("Недостаточно признаков с данными для расчёта корреляции.")

with tab_clf:
    st.subheader("Классификация (в том числе предсказание «Высокого» давления)")
    target_mode = st.radio(
        "Что предсказываем?",
        ["Высокое давление (бинарно: Высокое vs остальные)", "Числовой порог признака"],
        horizontal=True,
    )

    col_ctrl, col_plot = st.columns([1, 2])
    feat_pool = [c for c in all_cols if c not in ("Состояние_давления", "Давление_код")]

    with col_ctrl:
        if target_mode.startswith("Высокое давление"):
            valid_bp = df_view[df_view["Состояние_давления"].isin(PRESSURE_STATES)].copy()
            y_series = (valid_bp["Состояние_давления"] == "Высокое").astype(int)
            X_pool = all_enc_df.loc[valid_bp.index, feat_pool]
            prob_cutoff = st.slider("Порог вероятности «Высокого» давления", 0.1, 0.9, 0.5, 0.05)
            features_clf = st.multiselect(
                "Признаки X",
                feat_pool,
                default=feat_pool[: min(5, len(feat_pool))],
                key="clf_feat_bp",
            )
        else:
            num_for_clf = [c for c in num_cols if c != "Давление_код"] or [c for c in all_cols if c != "Давление_код"]
            target_num = st.selectbox("Числовой признак для порога", num_for_clf, index=0)
            s_num = all_enc_df[target_num].dropna()
            if len(s_num) >= 2 and float(s_num.min()) < float(s_num.max()):
                default_thresh = float(np.median(s_num))
                thresh = st.slider(
                    "Порог положительного класса (y = 1, если >= порога)",
                    min_value=float(s_num.min()),
                    max_value=float(s_num.max()),
                    value=default_thresh,
                )
            else:
                thresh = float(s_num.iloc[0]) if len(s_num) > 0 else 0.0
                st.info("Недостаточный разброс значений признака для выбора порога.")
            prob_cutoff = st.slider("Порог вероятности классификатора", 0.1, 0.9, 0.5, 0.05, key="clf_prob_num")
            features_clf = st.multiselect(
                "Признаки X",
                [c for c in all_cols if c != target_num],
                default=[c for c in all_cols if c != target_num][: min(5, max(1, len(all_cols) - 1))],
                key="clf_feat_num",
            )
            X_pool = all_enc_df[features_clf]
            y_series = (all_enc_df[target_num] >= thresh).astype(int)

    with col_plot:
        if features_clf:
            sub_X = X_pool[features_clf].copy()
            sub_y = y_series.loc[sub_X.index]
            mask = sub_X.notna().all(axis=1) & sub_y.notna()
            sub_X = sub_X[mask]
            sub_y = sub_y[mask].astype(int)

            if len(sub_y) < 10 or sub_y.nunique() < 2:
                st.warning("Недостаточно данных или в выборке представлен только один класс.")
            else:
                X_tr, X_te, y_tr, y_te = train_test_split(
                    sub_X, sub_y, test_size=0.3, random_state=42, stratify=sub_y
                )
                scaler = StandardScaler()
                X_tr_s = scaler.fit_transform(X_tr)
                X_te_s = scaler.transform(X_te)

                clf = LogisticRegression(max_iter=500)
                clf.fit(X_tr_s, y_tr)
                y_prob = clf.predict_proba(X_te_s)[:, 1]
                y_pred = (y_prob >= prob_cutoff).astype(int)

                cm = confusion_matrix(y_te, y_pred)
                fpr, tpr, _ = roc_curve(y_te, y_prob)
                roc_auc = auc(fpr, tpr)

                st.caption(
                    f"Accuracy при пороге {prob_cutoff:.2f}: **{accuracy_score(y_te, y_pred):.3f}** "
                    f"(тестовых строк: {len(y_te)})"
                )

                fig, axes = plt.subplots(1, 2, figsize=(10, 4))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0])
                axes[0].set_title("Матрица ошибок (Confusion Matrix)")
                axes[0].set_xlabel("Предсказанный класс")
                axes[0].set_ylabel("Истинный класс")

                axes[1].plot(fpr, tpr, lw=2, label=f"ROC (AUC = {roc_auc:.3f})")
                axes[1].plot([0, 1], [0, 1], "--", color="gray")
                axes[1].set_title("ROC-кривая")
                axes[1].set_xlabel("False Positive Rate (FPR)")
                axes[1].set_ylabel("True Positive Rate (TPR)")
                axes[1].legend(loc="lower right")
                plt.tight_layout()
                st.pyplot(fig)
        else:
            st.info("Выберите хотя бы один признак X.")

with tab_clust:
    st.subheader("Кластеризация (K-Means и иерархическая)")
    c_left, c_right = st.columns([1, 2])
    with c_left:
        k_clusters = st.slider("Число кластеров (k)", 2, 6, 3)
        metric_choice = st.selectbox("Метрика расстояния", ["euclidean", "manhattan", "cosine"])
        linkage_choice = st.selectbox("Метод связывания (linkage)", ["ward", "complete", "average"])

        clust_cols = st.multiselect(
            "Признаки для кластеризации",
            all_cols,
            default=all_cols[: min(2, len(all_cols))],
        )

    with c_right:
        if len(clust_cols) >= 2:
            sub_c = all_enc_df[clust_cols].dropna().head(120)
            if len(sub_c) >= k_clusters + 1:
                X_c = StandardScaler().fit_transform(sub_c)
                km = KMeans(n_clusters=k_clusters, random_state=42, n_init=10)
                labels = km.fit_predict(X_c)

                fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
                axes[0].scatter(X_c[:, 0], X_c[:, 1], c=labels, cmap="viridis", alpha=0.8)
                axes[0].set_title(f"K-Means (k={k_clusters})")
                axes[0].set_xlabel(f"{clust_cols[0]} (std)")
                axes[0].set_ylabel(f"{clust_cols[1]} (std)")

                Z, used_metric = safe_linkage(X_c[: min(30, len(X_c))], method=linkage_choice, metric=metric_choice)
                dendrogram(Z, ax=axes[1])
                axes[1].set_title(f"Дендрограмма ({linkage_choice}, {used_metric})")
                plt.tight_layout()
                st.pyplot(fig)
            else:
                st.warning("Недостаточно строк без пропусков для выбранных признаков.")
        else:
            st.info("Выберите минимум 2 признака.")

with tab_reg:
    st.subheader("Линейная регрессия (МНК)")
    r_col1, r_col2 = st.columns([1, 2])
    with r_col1:
        x_col = st.selectbox("Признак X", all_cols, index=0, key="reg_x")
        y_candidates = [c for c in all_cols if c != x_col]
        y_col = st.selectbox("Целевая переменная Y", y_candidates, index=0, key="reg_y")

    with r_col2:
        sub_r = all_enc_df[[x_col, y_col]].dropna()
        if len(sub_r) >= 2:
            X_r = sub_r[[x_col]].values
            y_r = sub_r[y_col].values
            model_lr = LinearRegression().fit(X_r, y_r)
            y_hat = model_lr.predict(X_r)

            m1, m2, m3 = st.columns(3)
            m1.metric("R²", f"{r2_score(y_r, y_hat):.4f}")
            m2.metric("RMSE", f"{np.sqrt(mean_squared_error(y_r, y_hat)):.4f}")
            m3.metric("MAE", f"{mean_absolute_error(y_r, y_hat):.4f}")

            st.write(f"Уравнение: **ŷ = {model_lr.coef_[0]:.4f} * x + {model_lr.intercept_:.4f}**")

            fig, ax = plt.subplots(figsize=(8, 4))
            ax.scatter(X_r, y_r, alpha=0.7, label="Наблюдения")
            order = np.argsort(X_r[:, 0])
            ax.plot(X_r[order, 0], y_hat[order], color="crimson", lw=2, label="Линия регрессии (МНК)")
            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.warning("Недостаточно парных наблюдений (нужно минимум 2).")

with tab_ts:
    st.subheader("Анализ временного ряда и скользящее среднее")
    ts_col = st.selectbox("Ряд / признак", all_cols, index=0, key="ts_col")
    series = all_enc_df[ts_col].dropna().reset_index(drop=True)
    if len(series) >= 3:
        max_win = max(2, min(20, len(series) - 1))
        win = st.slider("Окно скользящего среднего (MA)", 2, max_win, min(5, max_win))
        horizon = st.slider("Горизонт простого прогноза (шагов)", 1, 15, 5)

        ma = series.rolling(win).mean()
        last_val = float(series.iloc[-1])
        slope = float((series.iloc[-1] - series.iloc[max(0, len(series) - win)]) / max(1, win - 1))
        forecast_vals = [last_val + slope * (i + 1) for i in range(horizon)]

        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(series.index, series.values, label="Исходный ряд", alpha=0.8)
        ax.plot(ma.index, ma.values, label=f"MA({win})", lw=2)
        fut_idx = np.arange(len(series), len(series) + horizon)
        ax.plot(fut_idx, forecast_vals, "--o", label=f"Прогноз (+{horizon})")
        ax.set_xlabel("Индекс наблюдения / время")
        ax.set_ylabel(ts_col)
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
    else:
        st.warning("Недостаточно значений для построения ряда.")