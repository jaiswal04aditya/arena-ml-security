"""ARENA Streamlit Live Dashboard: bandit arm updates, heatmap, Pareto front, self-play."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from arena import BANNER
from arena.core.config import DataConfig, ModelConfig, detect_device
from arena.core.results_store import ResultsStore
from arena.data import load_dataset
from arena.models import train_model
from arena.search import (
    EvolutionaryDefenceSearch,
    UCBBanditSearch,
    default_arms_for_modality,
    run_selfplay_arena,
)

st.set_page_config(page_title="ARENA - ML Security Dashboard", layout="wide")
st.title("ARENA — Automated Red/Blue Evaluation Arena")
st.caption(BANNER)

tab_live, tab_results = st.tabs(["Break This Model Live", "Stored Results & Heatmaps"])

with tab_live:
    col1, col2, col3 = st.columns(3)
    with col1:
        modality = st.selectbox("Modality", ["tabular", "image", "text"])
    with col2:
        dataset_choices = {
            "tabular": ["adult", "credit_fraud", "bank_marketing"],
            "image": ["fashion_mnist", "cifar10", "gtsrb"],
            "text": ["imdb", "sst2", "ag_news"],
        }
        ds_name = st.selectbox("Demo Dataset", dataset_choices[modality])
    with col3:
        model_choices = {
            "tabular": ["logreg", "rf", "xgboost", "mlp"],
            "image": ["cnn", "resnet18", "small_vit"],
            "text": ["tfidf_logreg"],
        }
        model_name = st.selectbox("Model", model_choices[modality])

    budget = st.slider("Bandit Query Budget", min_value=200, max_value=2000, value=600, step=100)
    uploaded_model = st.file_uploader("Optional: upload sklearn/joblib model (.pkl/.joblib)", type=["pkl", "joblib"])
    uploaded_csv = st.file_uploader("Optional: upload tabular CSV data", type=["csv"])

    if st.button("Break this model live", type="primary"):
        device = detect_device("auto")
        status = st.status("Running live ARENA evaluation...", expanded=True)
        chart_slot = st.empty()
        table_slot = st.empty()

        with status:
            if uploaded_model is not None and uploaded_csv is not None:
                import tempfile

                from arena.scanner import load_model_and_csv

                with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as mf:
                    mf.write(uploaded_model.getvalue())
                    mpath = mf.name
                with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as df_f:
                    df_f.write(uploaded_csv.getvalue())
                    dpath = df_f.name
                target, dataset = load_model_and_csv(mpath, dpath)
            else:
                dcfg = DataConfig(name=ds_name, modality=modality, max_train_samples=300, max_test_samples=120, allow_download=False)
                mcfg = ModelConfig(name=model_name, epochs=2, batch_size=32, n_estimators=30, max_depth=4)
                dataset = load_dataset(dcfg, seed=42)
                target = train_model(dataset, mcfg, seed=42, device=device)

            st.write(f"Loaded **{target.name}** ({dataset.modality.value}) on **{device}**.")
            live_events: list[dict] = []

            def _on_step(ev: dict) -> None:
                live_events.append(ev)
                df_ev = pd.DataFrame(live_events)
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=df_ev["queries_cumulative"], y=df_ev["severity"], mode="markers+lines", name="Pull severity"))
                fig.add_trace(go.Scatter(x=df_ev["queries_cumulative"], y=df_ev["best_severity"], mode="lines", name="Best severity so far", line=dict(width=3)))
                fig.update_layout(title="Live UCB Bandit Arm Search", xaxis_title="Cumulative Queries", yaxis_title="ML-Severity (0-10)", yaxis_range=[0, 10.5], height=320)
                chart_slot.plotly_chart(fig, use_container_width=True)
                table_slot.dataframe(df_ev.tail(8), use_container_width=True)

            arms = default_arms_for_modality(dataset.modality.value)
            bandit_out = UCBBanditSearch(arms=arms, query_budget=budget, seed=42).run(
                target, dataset, on_step=_on_step
            )
            st.success(f"Bandit best: **{bandit_out['best_arm']}** -> severity **{bandit_out['best_severity']:.2f}/10**")

            st.write("Running Evolutionary Defence Search...")
            evo_out = EvolutionaryDefenceSearch(population_size=5, generations=2, seed=42).run(
                target, dataset, device=device
            )
            df_evo = pd.DataFrame(evo_out["candidates"])
            fig_p = px.scatter(
                df_evo,
                x="clean_accuracy",
                y="robust_accuracy",
                size="latency_ms",
                color="is_pareto",
                hover_name="defence_combo",
                title="Defence Stack Pareto Front",
            )
            st.plotly_chart(fig_p, use_container_width=True)
            st.info(f"Recommended defence: **{evo_out['recommended']['defence_combo']}**")

            st.write("Running 3-round Adaptive Self-Play...")
            sp_out = run_selfplay_arena(target, dataset, rounds=3, epsilon=0.18, seed=42, device=device)
            df_sp = pd.DataFrame(sp_out["records"])
            fig_sp = px.line(
                df_sp,
                x="round_num",
                y="severity_score",
                color="adaptive",
                markers=True,
                hover_data=["defence_name", "attack_name"],
                title="Self-Play Arena: Severity Across Rounds",
            )
            fig_sp.update_yaxes(range=[0, 10.5])
            st.plotly_chart(fig_sp, use_container_width=True)
            status.update(label="ARENA live run complete", state="complete")

with tab_results:
    db_path = st.text_input("Results SQLite DB path", value="outputs/arena_results.db")
    if Path(db_path).exists():
        store = ResultsStore(db_path)
        df_atk = store.read_table("attack_results")
        if not df_atk.empty:
            ok = df_atk[df_atk["status"] == "ok"].copy()
            if not ok.empty:
                ok["model_key"] = ok["modality"] + "/" + ok["model_name"]
                piv = ok.pivot_table(index="attack_name", columns="model_key", values="severity_score", aggfunc="max")
                fig_hm = px.imshow(
                    piv,
                    text_auto=".2f",
                    aspect="auto",
                    color_continuous_scale="RdYlGn_r",
                    zmin=0,
                    zmax=10,
                    title="Severity Heatmap (Threat x Model Type)",
                )
                st.plotly_chart(fig_hm, use_container_width=True)
            st.dataframe(df_atk.tail(50), use_container_width=True)
        else:
            st.info("No attack results stored yet. Run `arena attack` or `arena reproduce --paper`.")
    else:
        st.warning(f"Database not found at `{db_path}`.")
