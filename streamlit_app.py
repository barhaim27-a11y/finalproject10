import streamlit as st
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import config
import model_pipeline as mp

st.set_page_config(page_title="Parkinsons – Pro (More Models)", layout="wide")

st.markdown('''
<style>
:root { --radius: 16px; }
.block-container { padding-top: 1.0rem; }
.stButton>button { border-radius: var(--radius); padding: 0.5rem 1rem; }
.stTabs [data-baseweb="tab"] { font-size: 1rem; padding: 0.6rem 0.9rem; }
.stTabs [data-baseweb="tab-highlight"] { background: rgba(0,0,0,0.05); border-radius: var(--radius); }
.card { background: white; padding: 1rem; border-radius: var(--radius); box-shadow: 0 2px 12px rgba(0,0,0,0.05); }
</style>
''', unsafe_allow_html=True)

st.title("🧪 Parkinsons – ML App (Pro, Extended Models)")
st.caption("Single Model • Multi-Model Compare • Best Dashboard • Re-Run / Retrain")

# Global data load (auto-create if missing)
df = mp.load_data(config.TRAIN_DATA_PATH)
features = config.FEATURES; target = config.TARGET

# Helpers
def edit_params(model_name: str, key_prefix: str = ""):
    params = config.DEFAULT_PARAMS.get(model_name, {}).copy()
    cols = st.columns(3)
    edited = {}
    i = 0
    for k, v in params.items():
        with cols[i % 3]:
            skey = f"{key_prefix}{model_name}_{k}"
            if isinstance(v, bool): edited[k] = st.checkbox(k, value=v, key=skey)
            elif isinstance(v, int): edited[k] = st.number_input(k, value=int(v), step=1, key=skey)
            elif isinstance(v, float): edited[k] = st.number_input(k, value=float(v), key=skey, format="%.6f")
            elif isinstance(v, tuple): edited[k] = st.text_input(k, value=str(v), key=skey)
            else: edited[k] = st.text_input(k, value=str(v), key=skey)
        i += 1
    for k,v in edited.items():
        if isinstance(v, str) and v.startswith("(") and v.endswith(")"):
            try: edited[k] = eval(v)
            except Exception: pass
    return edited

def plot_metric_bars(df_lb: pd.DataFrame, metric: str):
    st.bar_chart(df_lb.set_index("model_name")[metric])

def overlay_curves(curves_dict, curve_type="roc"):
    fig, ax = plt.subplots(figsize=(5.5,4))
    for name, curves in curves_dict.items():
        if curve_type == "roc":
            ax.plot(curves["fpr"], curves["tpr"], label=name)
            ax.plot([0,1],[0,1],"--", lw=0.7)
            ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title("ROC Curves")
        else:
            ax.plot(curves["rec"], curves["prec"], label=name)
            ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("PR Curves")
    ax.legend()
    st.pyplot(fig)

# Tabs
tab_single, tab_multi, tab_best, tab_rerun = st.tabs(["🎯 Single Model", "🏁 Multi-Model Compare", "🏆 Best Dashboard", "🔁 Re-Run / Retrain"])

with tab_single:
    st.subheader("Train & Evaluate a single model")
    model_options = config.MODEL_LIST
    chosen = st.selectbox("Choose model", model_options, index=model_options.index(config.DEFAULT_MODEL) if config.DEFAULT_MODEL in model_options else 0)
    params = edit_params(chosen, "single_")
    do_cv = st.checkbox("Run Cross-Validation", value=True, key="single_cv")
    do_tune = st.checkbox("Run GridSearch Tuning", value=True, key="single_tune")
    if st.button("🚀 Train model", key="single_train"):
        res = mp.train_model(config.TRAIN_DATA_PATH, chosen, params, do_cv=do_cv, do_tune=do_tune, artifact_tag=f"single_{chosen}")
        if not res.get("ok"):
            st.error("\n".join(res.get("errors", [])))
        else:
            st.success(f"Candidate saved: {res['candidate_path']}")
            st.json(res["val_metrics"])
            col1, col2, col3 = st.columns(3)
            if Path(res["curves"]["roc_path"]).exists(): col1.image(res["curves"]["roc_path"], caption="ROC")
            if Path(res["curves"]["pr_path"]).exists(): col2.image(res["curves"]["pr_path"], caption="PR")
            if Path(res["curves"]["cm_path"]).exists(): col3.image(res["curves"]["cm_path"], caption="Confusion Matrix")
            if st.button("⭐ Save as best (production)", key="single_promote"):
                meta = {"model_name": chosen, "metrics": res["val_metrics"], "params": res.get("params_used", params)}
                msg = mp.promote_model_to_production(res["candidate_path"], metadata=meta)
                st.success(msg)

with tab_multi:
    st.subheader("Train & Compare multiple models with custom parameters")
    pick = st.multiselect("Select models", options=config.MODEL_LIST, default=["XGBoost","RandomForest","LogisticRegression"])
    param_map = {}
    for m in pick:
        with st.expander(f"⚙️ Parameters — {m}", expanded=False):
            param_map[m] = edit_params(m, f"multi_{m}_")
    do_cv2 = st.checkbox("Cross-Validation", value=True, key="multi_cv")
    do_tune2 = st.checkbox("GridSearch Tuning (where defined)", value=True, key="multi_tune")
    if st.button("🏁 Train & Compare", key="multi_train"):
        leaderboard = []
        roc_curves = {}
        pr_curves = {}
        for m in pick:
            res = mp.train_model(config.TRAIN_DATA_PATH, m, param_map.get(m, {}), do_cv=do_cv2, do_tune=do_tune2, artifact_tag=f"multi_{m}")
            if res.get("ok"):
                row = res["val_metrics"].copy(); row["model_name"] = m; row["candidate_path"] = res["candidate_path"]; row["params"] = res.get("params_used", param_map.get(m, {}))
                leaderboard.append(row)
                roc_curves[m] = {"fpr": res["curves"]["fpr"], "tpr": res["curves"]["tpr"]}
                pr_curves[m] = {"prec": res["curves"]["prec"], "rec": res["curves"]["rec"]}
        if leaderboard:
            df_lb = pd.DataFrame(leaderboard).sort_values("roc_auc", ascending=False)
            st.session_state["leaderboard_all"] = df_lb
            st.session_state["leaderboard_params"] = {r["model_name"]: r["params"] for r in leaderboard}
            st.success("Comparison complete.")
            st.dataframe(df_lb.reset_index(drop=True), use_container_width=True)
            st.download_button("⬇️ Download leaderboard CSV", data=df_lb.to_csv(index=False), file_name="leaderboard.csv", mime="text/csv")

            metric_choice = st.selectbox("Metric for bar chart", ["roc_auc","accuracy","f1","precision","recall"], index=0)
            plot_metric_bars(df_lb, metric_choice)
            st.write("ROC overlay"); overlay_curves(roc_curves, "roc")
            st.write("PR overlay"); overlay_curves(pr_curves, "pr")

            best_row = df_lb.iloc[0]
            st.info(f"Best: **{best_row['model_name']}** (ROC-AUC={best_row['roc_auc']:.3f})")
            if st.button("⭐ Save best as production", key="multi_promote"):
                meta = {"model_name": best_row["model_name"], "metrics": {k: best_row[k] for k in ["roc_auc","accuracy","f1","precision","recall"]},
                        "params": st.session_state["leaderboard_params"].get(best_row["model_name"], {})}
                cand_path = best_row["candidate_path"]
                msg = mp.promote_model_to_production(cand_path, metadata=meta)
                st.success(msg)

with tab_best:
    st.subheader("Best Model Dashboard")
    if mp.has_production():
        meta = mp.read_best_meta()
        st.write("**Best model metadata:**")
        st.json(meta)
        try:
            mets = mp.evaluate_model(config.MODEL_PATH, artifact_tag="best_eval")["metrics"]
            st.write("**Evaluation (current data):**")
            st.json(mets)
            for p,cap in [("assets/roc_best_eval.png","ROC"),("assets/pr_best_eval.png","PR"),("assets/cm_best_eval.png","Confusion Matrix")]:
                if Path(p).exists(): st.image(p, caption=cap)
        except Exception as e:
            st.error(str(e))
        if "leaderboard_all" in st.session_state:
            st.write("**Session leaderboard (for context):**")
            st.dataframe(st.session_state["leaderboard_all"], use_container_width=True)
    else:
        st.warning("No production model yet. Train & save a best model in the other tabs.")

with tab_rerun:
    st.subheader("Re-Run / Retrain – compare to current best")
    st.caption("Option A: run a single model with specific params and compare to the best. Option B: pick multiple models and compare them to the best.")
    if not mp.has_production():
        st.warning("No production model found yet. Save a best model first.")
    st.markdown("### A) Single model")
    model_a = st.selectbox("Model (single)", config.MODEL_LIST, index=config.MODEL_LIST.index("XGBoost") if "XGBoost" in config.MODEL_LIST else 0, key="rerun_single_model")
    params_a = edit_params(model_a, "rerun_single_")
    if st.button("Run single vs best", key="rerun_single_btn"):
        res_a = mp.train_model(config.TRAIN_DATA_PATH, model_a, params_a, do_cv=True, do_tune=True, artifact_tag=f"rerun_{model_a}")
        if res_a.get("ok"):
            st.write("**Single result:**"); st.json(res_a["val_metrics"])
            if mp.has_production():
                mets_best = mp.evaluate_model(config.MODEL_PATH, artifact_tag="best_vs_single")["metrics"]
                st.write("**Best (production) metrics on same split:**"); st.json(mets_best)
                st.info(f"Is single better by ROC-AUC? {res_a['val_metrics']['roc_auc'] > mets_best['roc_auc']}")

    st.markdown("---")
    st.markdown("### B) Multiple models (compare to best)")
    pick_b = st.multiselect("Select models", options=config.MODEL_LIST, default=["XGBoost","RandomForest","LogisticRegression"], key="rerun_multi_pick")
    param_map_b = {}
    for m in pick_b:
        with st.expander(f"Params – {m}", expanded=False):
            param_map_b[m] = edit_params(m, f"rerun_multi_{m}_")
    if st.button("Run multi vs best", key="rerun_multi_btn"):
        leaderboard = []
        for m in pick_b:
            res = mp.train_model(config.TRAIN_DATA_PATH, m, param_map_b.get(m, {}), do_cv=True, do_tune=True, artifact_tag=f"rerun_{m}")
            if res.get("ok"):
                row = res["val_metrics"].copy(); row["model_name"] = m; leaderboard.append(row)
        if leaderboard:
            df_lb = pd.DataFrame(leaderboard).sort_values("roc_auc", ascending=False)
            st.dataframe(df_lb, use_container_width=True)
            if mp.has_production():
                mets_best = mp.evaluate_model(config.MODEL_PATH, artifact_tag="best_vs_multi")["metrics"]
                st.write("**Best (production) metrics:**"); st.json(mets_best)
                metric_choice = st.selectbox("Metric", ["roc_auc","accuracy","f1","precision","recall"], key="rerun_metric")
                st.bar_chart(df_lb.set_index("model_name")[metric_choice])
                st.info("Compare the bars above to the production metric shown.")
