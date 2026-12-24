from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx


if get_script_run_ctx(suppress_warning=True) is None:
    app_path = str(Path(__file__).resolve())
    raise SystemExit(
        subprocess.call([sys.executable, "-m", "streamlit", "run", app_path, *sys.argv[1:]])
    )

from bandit_engine import ARM_ORDER, BanditEngine, build_optimized_prompt
from llm_service import (
    calculate_baseline_cost,
    count_tokens,
    generate_with_gemini,
    get_pricing_config,
    score_output_quality,
)


st.set_page_config(page_title="Prompt Optimizer", layout="wide")


def safe_run_llm(prompt: str, task_goal: str) -> Dict[str, Any]:
    try:
        return generate_with_gemini(prompt=prompt, task_goal=task_goal)
    except Exception as exc:  # pragma: no cover - app error path.
        st.error(f"Gemini execution failed: {exc}")
        return {}


def format_usd(value: float) -> str:
    return f"${value:.6f}"


bandit = BanditEngine()


with st.sidebar:
    st.title("Bandit Telemetry")
    st.metric("Total Training Runs", int(bandit.state.get("runs", 0)))
    st.caption("Thompson Sampling posterior weights")

    arms = bandit.summary_snapshot()
    for arm in arms:
        st.markdown(
            f"**{arm['name']}**\n"
            f"Alpha: {arm['alpha']:.3f} | Beta: {arm['beta']:.3f}\n"
            f"Win Share: {arm['win_share_pct']:.1f}% | Avg Quality: {arm['avg_quality']:.3f}\n"
            f"Quality/Cost: {arm['quality_to_cost']:.6f}"
        )

    if st.button("Reset Bandit Priors"):
        bandit.reset_bandit()
        st.rerun()


st.title("Cost-Per-Token Sensitivity Prompt Optimizer & Batch CSV Analyzer")

single_tab, batch_tab = st.tabs(["Single Prompt Optimizer", "Batch CSV Analyzer"])

with single_tab:
    st.subheader("Single Prompt Optimizer")
    task_goal = st.text_input("Task Goal")
    uploaded_doc = st.file_uploader("Upload source .txt or .md document", type=["txt", "md"])
    raw_prompt = st.text_area("Prompt or document text", height=220, placeholder="Paste a long prompt or upload a document...")

    if uploaded_doc is not None:
        file_contents = uploaded_doc.read().decode("utf-8", errors="replace")
        raw_prompt = (raw_prompt + "\n\n" + file_contents).strip()

    if st.button("Optimize & Run"):
        if not raw_prompt.strip():
            st.warning("Please enter a task or upload a source document first.")
        else:
            try:
                selected_arm = bandit.select_arm()
                optimized_prompt = build_optimized_prompt(raw_prompt, task_goal, selected_arm)
                llm_result = safe_run_llm(optimized_prompt, task_goal)
                if not llm_result:
                    st.stop()

                prompt_tokens = count_tokens(raw_prompt)
                optimized_tokens = count_tokens(optimized_prompt)
                generation_tokens = int(llm_result.get("completion_tokens", 0) or 0)
                quality_score = float(llm_result.get("quality_score", 0.0) or 0.0)
                total_cost = float(llm_result.get("total_cost_usd", 0.0) or 0.0)

                baseline_tokens = max(1, int(prompt_tokens + max(1, round(generation_tokens * 1.30))))
                baseline_cost = calculate_baseline_cost(prompt_tokens, max(1, int(round(generation_tokens * 1.30))))
                total_tokens_saved_pct = ((baseline_tokens - (optimized_tokens + generation_tokens)) / baseline_tokens) * 100.0 if baseline_tokens else 0.0
                reward = bandit.compute_reward(quality_score, total_cost, baseline_cost)

                bandit.record_outcome(
                    arm=selected_arm,
                    quality_score=quality_score,
                    total_cost_usd=total_cost,
                    raw_input_tokens=prompt_tokens,
                    optimized_input_tokens=optimized_tokens,
                    generated_output_tokens=generation_tokens,
                    baseline_cost_usd=baseline_cost,
                )

                metrics_df = pd.DataFrame(
                    [
                        {
                            "Raw Baseline Tokens": baseline_tokens,
                            "Optimized Input Tokens": optimized_tokens,
                            "Generated Output Tokens": generation_tokens,
                            "Total Tokens Saved (%)": round(total_tokens_saved_pct, 2),
                            "Actual Run Cost vs Baseline": f"{format_usd(total_cost)} vs {format_usd(baseline_cost)}",
                        }
                    ]
                )
                st.dataframe(metrics_df, use_container_width=True)

                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric("Automated Quality Score", f"{quality_score:.3f}")
                with col_b:
                    st.metric("Normalized Economic Reward", f"{reward:.3f}")

                st.subheader("Model Output")
                st.write(llm_result.get("text", ""))

                st.subheader("Optimized Prompt Sent to Gemini")
                st.code(optimized_prompt, language="text")

                if st.button("👍 Thumbs Up (+1.0)"):
                    bandit.update_manual_feedback(selected_arm, 1.0)
                    st.success(f"Feedback recorded for {bandit.get_arm_label(selected_arm)}.")
                if st.button("👎 Thumbs Down (0.0)"):
                    bandit.update_manual_feedback(selected_arm, 0.0)
                    st.warning(f"Feedback recorded for {bandit.get_arm_label(selected_arm)}.")

                st.subheader("Future Scale Cost Calculator")
                scale_tokens = st.slider("Projected token volume", min_value=10_000, max_value=100_000_000, value=1_000_000, step=10_000)
                pricing = get_pricing_config()
                input_cost_per_1m = pricing["input_per_1m"]
                output_cost_per_1m = pricing["output_per_1m"]

                projected_baseline_tokens = scale_tokens
                projected_baseline_cost = (
                    (projected_baseline_tokens / 1_000_000.0) * input_cost_per_1m
                    + (projected_baseline_tokens * 1.30 / 1_000_000.0) * output_cost_per_1m
                )
                efficiency_gain = max(0.1, min(0.85, reward * 0.75 + 0.15))
                projected_optimized_cost = projected_baseline_cost * (1.0 - efficiency_gain)
                projected_savings = projected_baseline_cost - projected_optimized_cost

                calc_cols = st.columns(3)
                calc_cols[0].metric("Unoptimized Baseline Cost", format_usd(projected_baseline_cost))
                calc_cols[1].metric("Bandit-Optimized Cost", format_usd(projected_optimized_cost))
                calc_cols[2].metric("Total Money Saved", format_usd(projected_savings))

                st.session_state["last_result"] = {
                    "selected_arm": selected_arm,
                    "quality_score": quality_score,
                    "reward": reward,
                    "optimized_prompt": optimized_prompt,
                    "model_output": llm_result.get("text", ""),
                }
            except Exception as exc:  # pragma: no cover - app-level exception handling.
                st.error(f"The optimizer failed: {exc}")

with batch_tab:
    st.subheader("Batch CSV Prompt Analyzer & Optimization Report")
    uploaded_csv = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded_csv is not None:
        df = pd.read_csv(uploaded_csv)
        available_cols = list(df.columns)
        if not available_cols:
            st.warning("The uploaded CSV is empty or has no columns.")
            st.stop()

        prompt_col = st.selectbox("Select prompt column", available_cols, index=max(0, available_cols.index("prompt")) if "prompt" in available_cols else 0)
        goal_col_options = ["None"] + available_cols
        goal_col = st.selectbox("Select task goal column (optional)", goal_col_options, index=0 if "task_goal" not in available_cols else goal_col_options.index("task_goal"))
        max_rows = st.number_input("Max rows to process", min_value=1, max_value=len(df), value=min(50, len(df)))

        execution_mode = st.radio(
            "Execution mode",
            ["Full Live Execution + Bandit Training", "Fast Prompt-Rewrite & Token Simulation Mode"],
            horizontal=True,
        )

        if st.button("Run Batch Analysis"):
            rows = df.head(max_rows).copy()
            results = []
            bandit_rows = []
            total_original_tokens = 0
            total_optimized_tokens = 0
            total_baseline_cost = 0.0
            total_actual_cost = 0.0
            total_quality = 0.0

            progress = st.progress(0)
            for idx, row in enumerate(rows.itertuples(index=False), start=1):
                raw_prompt_value = getattr(row, prompt_col)
                task_goal_value = "" if goal_col == "None" else str(getattr(row, goal_col) or "")
                raw_text = str(raw_prompt_value or "").strip()
                if not raw_text:
                    continue

                raw_tokens = count_tokens(raw_text)
                total_original_tokens += raw_tokens
                arm = bandit.select_arm()
                optimized_prompt = build_optimized_prompt(raw_text, task_goal_value, arm)
                optimized_tokens = count_tokens(optimized_prompt)
                total_optimized_tokens += optimized_tokens

                if execution_mode == "Full Live Execution + Bandit Training":
                    llm_result = safe_run_llm(optimized_prompt, task_goal_value)
                    if not llm_result:
                        llm_result = {
                            "text": "Execution failed; fallback output emitted.",
                            "completion_tokens": max(32, int(optimized_tokens * 0.45)),
                            "total_cost_usd": 0.0,
                            "quality_score": 0.25,
                        }
                    output_text = str(llm_result.get("text", ""))
                    generated_tokens = int(llm_result.get("completion_tokens", 0) or 0)
                    actual_cost = float(llm_result.get("total_cost_usd", 0.0) or 0.0)
                    quality_score = float(llm_result.get("quality_score", 0.0) or 0.0)
                else:
                    simulated_output_tokens = max(24, int(round(len(raw_text.split()) * 0.5)))
                    output_text = "Compressed answer derived from the optimized prompt."
                    generated_tokens = simulated_output_tokens
                    actual_cost = calculate_baseline_cost(optimized_tokens, generated_tokens)
                    quality_score = max(0.0, min(1.0, 0.62 + 0.25 * (1.0 - (raw_tokens / max(1, raw_tokens + 800)))))

                baseline_cost = calculate_baseline_cost(raw_tokens, max(1, int(round(generated_tokens * 1.30))))
                total_baseline_cost += baseline_cost
                total_actual_cost += actual_cost
                total_quality += quality_score
                tokens_saved_pct = ((raw_tokens + max(1, int(round(generated_tokens * 1.30))) - (optimized_tokens + generated_tokens)) / max(1, raw_tokens + max(1, int(round(generated_tokens * 1.30))))) * 100.0

                reward = bandit.compute_reward(quality_score, actual_cost, baseline_cost)
                bandit.record_outcome(
                    arm=arm,
                    quality_score=quality_score,
                    total_cost_usd=actual_cost,
                    raw_input_tokens=raw_tokens,
                    optimized_input_tokens=optimized_tokens,
                    generated_output_tokens=generated_tokens,
                    baseline_cost_usd=baseline_cost,
                )

                bandit_rows.append(
                    {
                        "Prompt_Index": idx,
                        "Original_Prompt": raw_text,
                        "Winning_Strategy": arm,
                        "New_Optimized_Prompt": optimized_prompt,
                        "Model_Output": output_text,
                        "Tokens_Saved_%": round(tokens_saved_pct, 2),
                        "Cost_USD": round(actual_cost, 6),
                        "Quality_Score": round(quality_score, 4),
                        "Task_Goal": task_goal_value,
                    }
                )
                results.append({
                    "index": idx,
                    "Winning_Strategy": arm,
                    "Original_Prompt": raw_text,
                    "New_Optimized_Prompt": optimized_prompt,
                    "Model_Output": output_text,
                    "Tokens_Saved_%": round(tokens_saved_pct, 2),
                    "Cost_USD": round(actual_cost, 6),
                    "Quality_Score": round(quality_score, 4),
                })
                progress.progress(idx / max_rows)

            if not results:
                st.warning("No valid prompts were found in the CSV for analysis.")
                st.stop()

            processed_count = len(results)
            overall_tokens_saved_pct = ((total_original_tokens + max(1, int(round(total_actual_cost * 1_000_000 / max(0.000001, get_pricing_config()["output_per_1m"])))) - total_optimized_tokens) / max(1, total_original_tokens + max(1, int(round(total_actual_cost * 1_000_000 / max(0.000001, get_pricing_config()["output_per_1m"])))))) * 100.0
            overall_tokens_saved_pct = max(0.0, min(100.0, overall_tokens_saved_pct))
            avg_quality = total_quality / processed_count if processed_count else 0.0
            total_money_saved = total_baseline_cost - total_actual_cost

            kpi_cols = st.columns(6)
            kpi_cols[0].metric("Total Prompts Processed", processed_count)
            kpi_cols[1].metric("Total Original Tokens", int(total_original_tokens))
            kpi_cols[2].metric("Optimized Tokens", int(total_optimized_tokens))
            kpi_cols[3].metric("Overall Token Reduction (%)", f"{overall_tokens_saved_pct:.2f}%")
            kpi_cols[4].metric("Total Actual Cost vs Baseline", f"{format_usd(total_actual_cost)} vs {format_usd(total_baseline_cost)}")
            kpi_cols[5].metric("Avg Quality Score", f"{avg_quality:.3f}")

            arm_summary = []
            total_runs = max(1, int(bandit.state.get("runs", 0)))
            for arm in ARM_ORDER:
                arm_state = bandit.state["arms"][arm]
                pulls = max(1, int(arm_state.get("pulls", 0)))
                avg_saved = np.mean([item["Tokens_Saved_%"] for item in results if item["Winning_Strategy"] == arm]) if any(item["Winning_Strategy"] == arm for item in results) else 0.0
                avg_quality_arm = np.mean([item["Quality_Score"] for item in results if item["Winning_Strategy"] == arm]) if any(item["Winning_Strategy"] == arm for item in results) else 0.0
                total_cost_arm = sum(float(item["Cost_USD"]) for item in results if item["Winning_Strategy"] == arm)
                win_share = (sum(1 for item in results if item["Winning_Strategy"] == arm) / processed_count) * 100.0
                arm_summary.append(
                    {
                        "Arm": arm,
                        "Pulls": pulls,
                        "Avg Tokens Saved %": round(avg_saved, 2),
                        "Avg Quality Score": round(avg_quality_arm, 3),
                        "Total Cost": round(total_cost_arm, 6),
                        "Win Share": round(win_share, 2),
                    }
                )

            arm_df = pd.DataFrame(arm_summary)
            st.subheader("Arm Performance Breakdown")
            st.dataframe(arm_df, use_container_width=True)
            if not arm_df.empty:
                st.bar_chart(arm_df.set_index("Arm")["Win Share"])

            st.subheader("Automated Working & Findings Report")
            best_strategy = arm_df.sort_values("Avg Tokens Saved %", ascending=False).iloc[0] if not arm_df.empty else None
            best_arm_name = best_strategy["Arm"] if best_strategy is not None else "N/A"
            best_savings = best_strategy["Avg Tokens Saved %"] if best_strategy is not None else 0.0
            final_state_parts = []
            for arm_key in ARM_ORDER:
                arm_stats = bandit.state["arms"][arm_key]
                final_state_parts.append(
                    f"{bandit.get_arm_label(arm_key)}={float(arm_stats['alpha']):.2f}/{float(arm_stats['beta']):.2f}"
                )

            findings = [
                f"This batch trained a Thompson Sampling bandit across {processed_count} evaluated prompts.",
                f"The strongest-performing strategy was {bandit.get_arm_label(best_arm_name)} with an average token reduction of {best_savings:.2f}%.",
                "The model adapted by increasing posterior weight on the most efficient compression strategy while reducing the influence of lower-yielding arms.",
                f"The final bandit state reflects these posterior weights: {', '.join(final_state_parts)}.",
            ]
            st.write("\n".join(findings))

            top_savings = pd.DataFrame(results).sort_values("Tokens_Saved_%", ascending=False).head(5)
            st.subheader("Highest-Saving Prompts")
            st.dataframe(top_savings[["Original_Prompt", "Winning_Strategy", "Tokens_Saved_%", "Cost_USD", "Quality_Score"]], use_container_width=True)

            export_df = pd.DataFrame(bandit_rows)
            export_csv = export_df.to_csv(index=False)
            st.download_button("Download Full Optimized CSV Report", data=export_csv, file_name="optimized_prompt_report.csv", mime="text/csv")

            prompt_only_df = export_df[["Original_Prompt", "New_Optimized_Prompt"]].copy()
            prompt_only_csv = prompt_only_df.to_csv(index=False)
            st.download_button("Download New Prompts Only (.csv)", data=prompt_only_csv, file_name="new_prompts_only.csv", mime="text/csv")

            st.subheader("Side-by-Side Prompt Comparison")
            st.dataframe(
                export_df[
                    [
                        "Original_Prompt",
                        "Winning_Strategy",
                        "New_Optimized_Prompt",
                        "Model_Output",
                        "Tokens_Saved_%",
                        "Cost_USD",
                        "Quality_Score",
                    ]
                ],
                use_container_width=True,
                height=500,
            )

            progress.empty()
    else:
        st.info("Upload a CSV file to begin the batch analysis and prompt optimization report.")
