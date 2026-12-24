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
    FAST_SQUARE_QUERIES,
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
            "text": ["tfidf_logreg", "distilbert"],
        }
        model_name = st.selectbox("Model", model_choices[modality])

    c4, c5 = st.columns(2)
    with c4:
        budget = st.slider("Bandit query budget", min_value=2000, max_value=40000, value=10000, step=1000)
    with c5:
        source = st.radio("Data", ["real", "synthetic"], horizontal=True,
                          help="real = public dataset from data_cache/ (downloaded once); synthetic = offline smoke data")
    uploaded_model = st.file_uploader("Optional: upload sklearn/joblib model (.pkl/.joblib)", type=["pkl", "joblib"])
    uploaded_csv = st.file_uploader("Optional: upload tabular CSV data", type=["csv"])

    if st.button("Break this model live", type="primary"):
        device = detect_device("auto")
        # Live bandit chart first, so the audience watches arm choices update at the top.
        chart_slot = st.empty()
        table_slot = st.empty()
        status = st.status("Running live ARENA evaluation...", expanded=True)

        with status:
            if uploaded_model is not None and uploaded_csv is not None:
                import tempfile

                from arena.scanner import ScanInputError, load_model_and_csv

                with tempfile.TemporaryDirectory() as tmp:  # removed again once both files are loaded
                    mpath, dpath = Path(tmp) / "uploaded_model.pkl", Path(tmp) / "uploaded_data.csv"
                    mpath.write_bytes(uploaded_model.getvalue())
                    dpath.write_bytes(uploaded_csv.getvalue())
                    try:
                        target, dataset = load_model_and_csv(mpath, dpath)
                    except ScanInputError as exc:
                        st.error(str(exc))
                        st.stop()
            elif uploaded_model is not None or uploaded_csv is not None:
                st.error("Upload both a model and a CSV file, or neither.")
                st.stop()
            else:
                # Small CPU-friendly subsets so the live run finishes in a few minutes.
                n_tr = {"tabular": 3000, "image": 3000, "text": 3000}[modality]
                dcfg = DataConfig(name=ds_name, modality=modality, max_train_samples=n_tr, max_test_samples=300, source=source)
                mcfg = ModelConfig(name=model_name, epochs=3, batch_size=64, learning_rate=2e-3, n_estimators=100, max_depth=6)
                try:
                    dataset = load_dataset(dcfg, seed=42)
                except RuntimeError as exc:
                    st.error(f"{exc}")
                    st.stop()
                target = train_model(dataset, mcfg, seed=42, device=device)

            eps = {"image": 8 / 255, "tabular": 0.3, "text": 0.2}[dataset.modality.value]
            st.write(f"Loaded **{target.name}** ({dataset.modality.value}, data: "
                     f"{dataset.metadata.get('source', 'uploaded')}) on **{device}**; epsilon = {eps:.3f}.")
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
            bandit_out = UCBBanditSearch(arms=arms, query_budget=budget, seed=42, queries_per_sample=25).run(
                target, dataset, on_step=_on_step
            )
            st.success(f"Bandit best: **{bandit_out['best_arm']}** -> severity **{bandit_out['best_severity']:.2f}/10**")

            st.write("Running Evolutionary Defence Search...")
            evo_out = EvolutionaryDefenceSearch(
                population_size=4, generations=2, seed=42, epsilon=eps, square_queries=FAST_SQUARE_QUERIES
            ).run(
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
            sp_out = run_selfplay_arena(target, dataset, rounds=3, epsilon=eps, seed=42, device=device)
            df_sp = pd.DataFrame(sp_out["records"])
            df_sp["attacker"] = df_sp["adaptive"].map({False: "naive attack", True: "adaptive attack (BPDA)"})
            fig_sp = px.line(
                df_sp,
                x="round_num",
                y="severity_score",
                color="attacker",
                markers=True,
                hover_data=["defence_name", "attack_name"],
                title="Self-Play Arena: Severity Across Rounds",
            )
            fig_sp.update_yaxes(range=[0, 10.5])
            st.plotly_chart(fig_sp, use_container_width=True)
            st.dataframe(df_sp[["round_num", "defence_name", "attack_name", "attacker", "robust_metric",
                                "severity_score", "severity_band"]], use_container_width=True)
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
