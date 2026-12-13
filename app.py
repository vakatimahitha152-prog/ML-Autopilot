"""
ML AutoPilot - Machine Learning Automation using Streamlit
Run:  streamlit run app.py
"""
import io
import json
import pickle

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# --------------------------------------------------------------------------
# Page config & styling
# --------------------------------------------------------------------------
st.set_page_config(page_title="ML AutoPilot", page_icon="🤖", layout="wide")

st.markdown(
    """
    <style>
    .hero {background: linear-gradient(90deg,#e0e7ff,#dbeafe); padding: 18px 24px;
           border-radius: 12px; margin-bottom: 18px;}
    .hero h3 {margin: 0; color:#4338ca;}
    .hero p {margin: 4px 0 0 0; color:#475569;}
    </style>
    """,
    unsafe_allow_html=True,
)

STEPS = [
    ("1. Upload Dataset", "Upload CSV & overview"),
    ("2. EDA", "View insights"),
    ("3. Data Cleaning", "Handle missing values"),
    ("4. Preprocessing", "Encode & scale"),
    ("5. Train-Test Split", "Split your data"),
    ("6. Model Selection", "Choose algorithm"),
    ("7. Model Optimization", "Tune hyperparameters"),
    ("8. Results & Download", "Get insights"),
]

# --------------------------------------------------------------------------
# Model registry
# --------------------------------------------------------------------------
CLASSIFIERS = {
    "Logistic Regression": LogisticRegression,
    "Random Forest": RandomForestClassifier,
    "Gradient Boosting": GradientBoostingClassifier,
    "Decision Tree": DecisionTreeClassifier,
    "KNN": KNeighborsClassifier,
}
REGRESSORS = {
    "Linear Regression": LinearRegression,
    "Random Forest": RandomForestRegressor,
    "Gradient Boosting": GradientBoostingRegressor,
    "Decision Tree": DecisionTreeRegressor,
    "KNN": KNeighborsRegressor,
}

# Default parameters shown as number_inputs: name -> (default, min, max)
MODEL_PARAMS = {
    "Logistic Regression": {"max_iter": (1000, 100, 10000)},
    "Random Forest": {"n_estimators": (100, 10, 1000), "max_depth": (10, 1, 50)},
    "Gradient Boosting": {"n_estimators": (100, 10, 1000), "max_depth": (3, 1, 20)},
    "Decision Tree": {"max_depth": (5, 1, 50)},
    "KNN": {"n_neighbors": (5, 1, 50)},
    "Linear Regression": {},
}

DEFAULT_GRIDS = {
    "Logistic Regression": {"C": [0.1, 1, 10]},
    "Random Forest": {"n_estimators": [100, 200], "max_depth": [5, 10, None]},
    "Gradient Boosting": {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [3, 5]},
    "Decision Tree": {"max_depth": [3, 5, 10, None], "min_samples_split": [2, 5, 10]},
    "KNN": {"n_neighbors": [3, 5, 7, 9], "weights": ["uniform", "distance"]},
    "Linear Regression": {"fit_intercept": [True, False]},
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def init_state():
    defaults = {
        "df": None,
        "df_clean": None,
        "file_name": None,
        "target": None,
        "task": None,
        "prep_cfg": None,
        "data": None,  # dict with X_train, X_test, y_train, y_test, feature_names, ...
        "model_name": None,
        "baseline": None,  # dict(model, metrics)
        "optimized": None,  # dict(model, metrics, best_params, cv_score)
        "done": set(),
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def working_df():
    """Cleaned df if cleaning was applied, else the raw df."""
    s = st.session_state
    return s.df_clean if s.df_clean is not None else s.df


def need(condition, message):
    if not condition:
        st.warning(message)
        st.stop()


def infer_task(y: pd.Series) -> str:
    if y.dtype == "object" or y.dtype == "bool" or str(y.dtype) == "category":
        return "classification"
    if y.nunique() <= 15 and pd.api.types.is_integer_dtype(y):
        return "classification"
    return "regression"


def compute_metrics(task, y_true, y_pred):
    if task == "classification":
        return {
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
            "Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
            "F1 Score": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        }
    return {
        "R2 Score": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def fmt_metric(name, value):
    return f"{value * 100:.2f}%" if name in ("Accuracy", "Precision", "Recall", "F1 Score") else f"{value:.4f}"


def sidebar():
    s = st.session_state
    with st.sidebar:
        st.markdown("## 🤖 ML AutoPilot")
        st.caption("Automate • Explore • Predict")
        st.divider()
        labels = [f"{'✅' if i in s.done else '⚪'} {name}" for i, (name, _) in enumerate(STEPS)]
        choice = st.radio("Workflow", labels, label_visibility="collapsed")
        idx = labels.index(choice)
        st.caption(STEPS[idx][1])
        st.divider()
        st.info("💡 **Smart Tip**\n\nUse cross-validation for more reliable results!")
        if st.button("🔄 Reset everything", use_container_width=True):
            st.session_state.clear()
            st.rerun()
    return idx


def hero():
    st.markdown(
        """
        <div class="hero">
          <h3>Machine Learning Automation</h3>
          <p>Build, Train and Optimize your ML model with ease — from data to prediction in a few clicks!</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
def page_upload():
    s = st.session_state
    st.subheader("📁 Upload Your Dataset")
    file = st.file_uploader("Choose a CSV file to get started", type=["csv"])
    if file is not None and file.name != s.file_name:
        try:
            s.df = pd.read_csv(file)
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read file: {e}")
            st.stop()
        s.file_name = file.name
        s.df_clean = None
        s.data = s.baseline = s.optimized = s.target = None
        s.done = {0}

    need(s.df is not None, "Upload a CSV file to continue.")
    df = s.df
    st.success(f"✅ Dataset loaded successfully!  **File:** {s.file_name}  |  "
               f"**Rows:** {df.shape[0]:,}  |  **Columns:** {df.shape[1]}")
    s.done.add(0)

    st.subheader("📊 Data Overview")
    tab1, tab2, tab3 = st.tabs(["Preview", "Statistics", "Missing Values"])
    with tab1:
        st.dataframe(df.head(50), use_container_width=True)
    with tab2:
        st.dataframe(df.describe(include="all").T, use_container_width=True)
    with tab3:
        miss = pd.DataFrame(
            {"Missing": df.isna().sum(), "Missing %": (df.isna().mean() * 100).round(2), "Dtype": df.dtypes.astype(str)}
        )
        st.dataframe(miss, use_container_width=True)


def page_eda():
    s = st.session_state
    need(s.df is not None, "Please upload a dataset first.")
    df = working_df()
    st.subheader("🔍 Exploratory Data Analysis")
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()

    t1, t2, t3, t4 = st.tabs(["Distribution", "Categorical", "Relationships", "Correlation"])
    with t1:
        if num_cols:
            col = st.selectbox("Numeric column", num_cols, key="eda_num")
            st.plotly_chart(px.histogram(df, x=col, marginal="box", nbins=30), use_container_width=True)
        else:
            st.info("No numeric columns.")
    with t2:
        pool = cat_cols or [c for c in num_cols if df[c].nunique() <= 15]
        if pool:
            col = st.selectbox("Categorical column", pool, key="eda_cat")
            vc = df[col].value_counts().reset_index()
            vc.columns = [col, "count"]
            c1, c2 = st.columns(2)
            c1.plotly_chart(px.pie(vc, names=col, values="count", hole=0.5), use_container_width=True)
            c2.plotly_chart(px.bar(vc, x=col, y="count"), use_container_width=True)
        else:
            st.info("No categorical columns.")
    with t3:
        if len(num_cols) >= 2:
            c1, c2, c3 = st.columns(3)
            x = c1.selectbox("X", num_cols, key="sc_x")
            y = c2.selectbox("Y", num_cols, index=1, key="sc_y")
            color = c3.selectbox("Color by", [None] + df.columns.tolist(), key="sc_c")
            st.plotly_chart(px.scatter(df, x=x, y=y, color=color, opacity=0.7), use_container_width=True)
        else:
            st.info("Need at least two numeric columns.")
    with t4:
        if len(num_cols) >= 2:
            st.plotly_chart(
                px.imshow(df[num_cols].corr(), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1),
                use_container_width=True,
            )
        else:
            st.info("Need at least two numeric columns.")
    s.done.add(1)


def page_cleaning():
    s = st.session_state
    need(s.df is not None, "Please upload a dataset first.")
    st.subheader("🧹 Data Cleaning")
    df = working_df().copy()

    c1, c2 = st.columns(2)
    with c1:
        drop_cols = st.multiselect("Columns to drop", df.columns.tolist())
        drop_dupes = st.checkbox("Remove duplicate rows", value=True)
    with c2:
        num_strategy = st.selectbox("Missing numeric values", ["Median", "Mean", "Zero", "Drop rows"])
        cat_strategy = st.selectbox("Missing categorical values", ["Mode", "Unknown", "Drop rows"])

    st.caption(f"Current shape: {df.shape} | Missing cells: {int(df.isna().sum().sum())}")

    if st.button("✨ Apply Cleaning", type="primary"):
        df = df.drop(columns=drop_cols)
        if drop_dupes:
            df = df.drop_duplicates()
        num_cols = df.select_dtypes(include=np.number).columns
        cat_cols = df.select_dtypes(exclude=np.number).columns
        if num_strategy == "Drop rows":
            df = df.dropna(subset=num_cols)
        else:
            for c in num_cols:
                fill = {"Median": df[c].median(), "Mean": df[c].mean(), "Zero": 0}[num_strategy]
                df[c] = df[c].fillna(fill)
        if cat_strategy == "Drop rows":
            df = df.dropna(subset=cat_cols)
        else:
            for c in cat_cols:
                if cat_strategy == "Mode" and not df[c].mode().empty:
                    df[c] = df[c].fillna(df[c].mode()[0])
                else:
                    df[c] = df[c].fillna("Unknown")
        s.df_clean = df.reset_index(drop=True)
        s.data = s.baseline = s.optimized = None
        s.done.add(2)
        st.success(f"Cleaning applied. New shape: {s.df_clean.shape}")
    if s.df_clean is not None:
        st.dataframe(s.df_clean.head(20), use_container_width=True)


def page_preprocessing():
    s = st.session_state
    need(s.df is not None, "Please upload a dataset first.")
    st.subheader("⚙️ Preprocessing")
    df = working_df()

    default_idx = df.columns.get_loc(s.target) if s.target in df.columns else len(df.columns) - 1
    target = st.selectbox("🎯 Target column", df.columns.tolist(), index=default_idx)
    task_guess = infer_task(df[target])
    task = st.radio("Problem type", ["classification", "regression"],
                    index=0 if task_guess == "classification" else 1, horizontal=True)

    c1, c2 = st.columns(2)
    encoding = c1.selectbox("Categorical encoding", ["One-Hot Encoding", "Label Encoding"])
    scaling = c2.selectbox("Feature scaling", ["None", "StandardScaler", "MinMaxScaler"])
    drop_high_card = st.checkbox("Drop high-cardinality text columns (>50 unique values)", value=True)

    if st.button("💾 Save preprocessing settings", type="primary"):
        s.target, s.task = target, task
        s.prep_cfg = {"encoding": encoding, "scaling": scaling, "drop_high_card": drop_high_card}
        s.data = s.baseline = s.optimized = None
        s.done.add(3)
        st.success("Preprocessing settings saved. Encoding & scaling will be applied during the split step.")
    if s.prep_cfg:
        st.json({"target": s.target, "task": s.task, **s.prep_cfg})


def page_split():
    s = st.session_state
    need(s.prep_cfg is not None, "Please complete the Preprocessing step first.")
    st.subheader("✂️ Train-Test Split")
    test_size = st.slider("Test size (%)", 10, 50, 20, step=5) / 100
    seed = st.number_input("Random state", 0, 9999, 42)
    stratify = st.checkbox("Stratify (classification only)", value=s.task == "classification")

    if st.button("🚀 Split & Prepare Data", type="primary"):
        df = working_df().copy()
        cfg = s.prep_cfg
        df = df.dropna(subset=[s.target])
        y = df[s.target]
        X = df.drop(columns=[s.target])

        if cfg["drop_high_card"]:
            high = [c for c in X.select_dtypes(exclude=np.number).columns if X[c].nunique() > 50]
            X = X.drop(columns=high)
            if high:
                st.info(f"Dropped high-cardinality columns: {high}")

        cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()
        if cat_cols:
            if cfg["encoding"] == "One-Hot Encoding":
                X = pd.get_dummies(X, columns=cat_cols, drop_first=True, dtype=int)
            else:
                for c in cat_cols:
                    X[c] = LabelEncoder().fit_transform(X[c].astype(str))

        if X.isna().any().any():
            st.warning("Remaining missing values in features were filled with the median.")
            X = X.fillna(X.median(numeric_only=True))

        classes = None
        if s.task == "classification":
            le = LabelEncoder()
            y = pd.Series(le.fit_transform(y.astype(str)), index=y.index)
            classes = le.classes_.tolist()
        else:
            y = pd.to_numeric(y, errors="coerce")
            ok = y.notna()
            X, y = X[ok], y[ok]

        strat = y if (stratify and s.task == "classification" and y.value_counts().min() >= 2) else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=int(seed), stratify=strat
        )

        scaler = None
        if cfg["scaling"] != "None":
            scaler = StandardScaler() if cfg["scaling"] == "StandardScaler" else MinMaxScaler()
            cols = X_train.columns
            X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=cols, index=X_train.index)
            X_test = pd.DataFrame(scaler.transform(X_test), columns=cols, index=X_test.index)

        s.data = {
            "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
            "features": X.columns.tolist(), "classes": classes, "scaler": scaler,
        }
        s.baseline = s.optimized = None
        s.done.add(4)

    if s.data:
        d = s.data
        c1, c2, c3 = st.columns(3)
        c1.metric("Train rows", f"{len(d['X_train']):,}")
        c2.metric("Test rows", f"{len(d['X_test']):,}")
        c3.metric("Features", len(d["features"]))
        st.dataframe(d["X_train"].head(10), use_container_width=True)


def page_model_selection():
    s = st.session_state
    need(s.data is not None, "Please complete the Train-Test Split step first.")
    st.subheader("🧠 Model Selection")
    registry = CLASSIFIERS if s.task == "classification" else REGRESSORS
    name = st.selectbox("Choose algorithm", list(registry.keys()))

    params = {}
    spec = MODEL_PARAMS.get(name, {})
    if spec:
        cols = st.columns(len(spec))
        for col, (p, (default, lo, hi)) in zip(cols, spec.items()):
            params[p] = int(col.number_input(p, lo, hi, default))
    if name in ("Random Forest", "Decision Tree", "Gradient Boosting"):
        params["random_state"] = 42

    if st.button("▶️ Train Model", type="primary"):
        d = s.data
        bar = st.progress(0, text="Initializing...")
        with st.spinner("Training model..."):
            model = registry[name](**params)
            bar.progress(30, text="Fitting model...")
            model.fit(d["X_train"], d["y_train"])
            bar.progress(80, text="Evaluating...")
            metrics = compute_metrics(s.task, d["y_test"], model.predict(d["X_test"]))
            bar.progress(100, text="Done!")
        s.model_name = name
        s.baseline = {"model": model, "metrics": metrics, "params": params}
        s.optimized = None
        s.done.add(5)

    if s.baseline and s.model_name == name:
        st.success("Training completed!")
        cols = st.columns(len(s.baseline["metrics"]))
        for col, (k, v) in zip(cols, s.baseline["metrics"].items()):
            col.metric(k, fmt_metric(k, v))


def page_optimization():
    s = st.session_state
    need(s.baseline is not None, "Please train a baseline model first.")
    st.subheader("🚀 Model Optimization")
    st.write(f"Model: **{s.model_name}**  |  Technique: **Grid Search CV**")

    with st.expander("⚙️ Hyperparameter grid (editable JSON)", expanded=True):
        grid_text = st.text_area(
            "Param grid", json.dumps(DEFAULT_GRIDS[s.model_name], indent=2), height=160,
            help="Use null for None. Values must be lists.",
        )
        cv = st.slider("Cross-validation folds", 2, 10, 3)
    scoring = "accuracy" if s.task == "classification" else "r2"

    if st.button("🔧 Run Optimization", type="primary"):
        try:
            grid = json.loads(grid_text)
            assert all(isinstance(v, list) for v in grid.values())
        except Exception:  # noqa: BLE001
            st.error("Invalid grid. Provide valid JSON where every value is a list.")
            st.stop()

        registry = CLASSIFIERS if s.task == "classification" else REGRESSORS
        base_params = {k: v for k, v in s.baseline["params"].items() if k not in grid}
        d = s.data
        with st.spinner("Running GridSearchCV..."):
            gs = GridSearchCV(registry[s.model_name](**base_params), grid, cv=cv, scoring=scoring, n_jobs=-1)
            gs.fit(d["X_train"], d["y_train"])
        best = gs.best_estimator_
        metrics = compute_metrics(s.task, d["y_test"], best.predict(d["X_test"]))
        s.optimized = {"model": best, "metrics": metrics, "best_params": gs.best_params_,
                       "cv_score": gs.best_score_, "cv_results": pd.DataFrame(gs.cv_results_)}
        s.done.add(6)

    if s.optimized:
        o = s.optimized
        st.success("Optimization complete!")
        st.markdown(f"**Best Parameters:** `{o['best_params']}`")
        st.markdown(f"**Best CV {scoring}:** `{o['cv_score']:.4f}`")
        cols = st.columns(len(o["metrics"]))
        for col, (k, v) in zip(cols, o["metrics"].items()):
            delta = v - s.baseline["metrics"][k]
            col.metric(k, fmt_metric(k, v), f"{delta * (100 if k in ('Accuracy','Precision','Recall','F1 Score') else 1):+.2f}")
        with st.expander("All grid search results"):
            show = o["cv_results"][["params", "mean_test_score", "rank_test_score"]].sort_values("rank_test_score")
            st.dataframe(show, use_container_width=True)


def build_report(s, final, label):
    metrics_df = pd.DataFrame({"Metric": list(final["metrics"].keys()),
                               "Score": [round(v, 4) for v in final["metrics"].values()]})
    params = final.get("best_params") or s.baseline["params"]
    return f"""<html><head><meta charset="utf-8"><title>ML AutoPilot Report</title>
<style>body{{font-family:Arial;margin:40px}}table{{border-collapse:collapse}}
td,th{{border:1px solid #ccc;padding:6px 14px}}</style></head><body>
<h1>ML AutoPilot Report</h1>
<p><b>Dataset:</b> {s.file_name}<br><b>Target:</b> {s.target} ({s.task})<br>
<b>Model:</b> {s.model_name} ({label})<br><b>Parameters:</b> {params}</p>
<h2>Metrics</h2>{metrics_df.to_html(index=False)}
</body></html>"""


def page_results():
    s = st.session_state
    need(s.baseline is not None, "Please train a model first.")
    st.subheader("🏆 Results Summary")

    use_opt = s.optimized is not None
    final = s.optimized if use_opt else s.baseline
    label = "Optimized" if use_opt else "Baseline"
    d = s.data
    model = final["model"]
    preds = model.predict(d["X_test"])

    main_metric = list(final["metrics"].keys())[0]
    st.success(f"**{label} model** — {main_metric}: {fmt_metric(main_metric, final['metrics'][main_metric])}")

    c1, c2 = st.columns([1, 1])
    with c1:
        rows = []
        for k, v in final["metrics"].items():
            row = {"Metric": k, label: fmt_metric(k, v)}
            if use_opt:
                row["Baseline"] = fmt_metric(k, s.baseline["metrics"][k])
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        cols = st.columns(len(final["metrics"]))
        for col, (k, v) in zip(cols, final["metrics"].items()):
            col.metric(k, fmt_metric(k, v))

    with c2:
        if s.task == "classification":
            cm = confusion_matrix(d["y_test"], preds)
            labels = d["classes"] or list(range(cm.shape[0]))
            labels = [str(x) for x in labels][: cm.shape[0]]
            st.plotly_chart(
                px.imshow(cm, text_auto=True, x=labels, y=labels, color_continuous_scale="Blues",
                          labels=dict(x="Predicted", y="Actual"), title="Confusion Matrix"),
                use_container_width=True,
            )
        else:
            st.plotly_chart(
                px.scatter(x=d["y_test"], y=preds, labels={"x": "Actual", "y": "Predicted"},
                           title="Actual vs Predicted", trendline="ols" if False else None),
                use_container_width=True,
            )

    imp = None
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    elif hasattr(model, "coef_"):
        imp = np.abs(np.atleast_2d(model.coef_)).mean(axis=0)
    if imp is not None:
        fi = pd.DataFrame({"Feature": d["features"], "Importance": imp}).sort_values("Importance").tail(15)
        st.plotly_chart(px.bar(fi, x="Importance", y="Feature", orientation="h", title="Feature Importance"),
                        use_container_width=True)

    st.subheader("⬇️ Export")
    e1, e2, e3 = st.columns(3)
    e1.download_button("📄 Download Report (HTML)", build_report(s, final, label),
                       file_name="ml_report.html", mime="text/html", use_container_width=True)
    pred_df = d["X_test"].copy()
    pred_df["actual"], pred_df["predicted"] = d["y_test"].values, preds
    e2.download_button("📊 Download Predictions (CSV)", pred_df.to_csv(index=False),
                       file_name="predictions.csv", mime="text/csv", use_container_width=True)
    buf = io.BytesIO()
    pickle.dump({"model": model, "scaler": d["scaler"], "features": d["features"], "classes": d["classes"]}, buf)
    e3.download_button("🧠 Download Model (.pkl)", buf.getvalue(),
                       file_name="model.pkl", mime="application/octet-stream", use_container_width=True)
    s.done.add(7)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    init_state()
    idx = sidebar()
    hero()
    pages = [page_upload, page_eda, page_cleaning, page_preprocessing,
             page_split, page_model_selection, page_optimization, page_results]
    pages[idx]()


if __name__ == "__main__":
    main()
