import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


STATE_PATH = Path(__file__).resolve().parent / "bandit_state.json"
ARM_ORDER = ["arm_1", "arm_2", "arm_3", "arm_4"]
ARM_META = {
    "arm_1": {
        "name": "Ultra-Concise Zero-Shot",
        "description": "Strips conversational filler and demands a direct, minimal answer.",
    },
    "arm_2": {
        "name": "Structured Key-Value",
        "description": "Returns highly compressed key:value bullets or minified JSON.",
    },
    "arm_3": {
        "name": "Compressed Chain-of-Thought",
        "description": "Uses three ultra-brief reasoning bullets and a final minimal answer.",
    },
    "arm_4": {
        "name": "Semantic Delta Summary",
        "description": "Deduplicates input text before distilling the key factual delta.",
    },
}


def default_arm_state() -> Dict[str, float]:
    return {"alpha": 1.0, "beta": 1.0, "pulls": 0, "wins": 0, "avg_quality": 0.0, "avg_cost": 0.0, "total_reward": 0.0}


class BanditEngine:
    def __init__(self, state_path: str = str(STATE_PATH)) -> None:
        self.state_path = Path(state_path)
        self.state = self._load_state()

    def _load_state(self) -> Dict[str, object]:
        if not self.state_path.exists():
            state = {
                "runs": 0,
                "last_updated": datetime.now(timezone.utc).isoformat(),
                "arms": {arm: default_arm_state() for arm in ARM_ORDER},
            }
            self._persist(state)
            return state

        with self.state_path.open("r", encoding="utf-8") as handle:
            state = json.load(handle)

        for arm in ARM_ORDER:
            arm_state = state.get("arms", {}).get(arm)
            if not isinstance(arm_state, dict):
                state.setdefault("arms", {})[arm] = default_arm_state()

        for arm in ARM_ORDER:
            defaults = default_arm_state()
            existing = state["arms"].get(arm, {})
            for key, value in defaults.items():
                existing[key] = existing.get(key, value)

        state.setdefault("runs", 0)
        state.setdefault("last_updated", datetime.now(timezone.utc).isoformat())
        state["arms"] = {arm: state["arms"].get(arm, default_arm_state()) for arm in ARM_ORDER}
        return state

    def _persist(self, state: Dict[str, object] = None) -> None:
        state = state or self.state
        state["last_updated"] = datetime.now(timezone.utc).isoformat()
        with self.state_path.open("w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=2, sort_keys=True)

    def reset_bandit(self) -> None:
        self.state = {
            "runs": 0,
            "last_updated": datetime.now(timezone.utc).isoformat(),
            "arms": {arm: default_arm_state() for arm in ARM_ORDER},
        }
        self._persist(self.state)

    def select_arm(self) -> str:
        sampled_scores = {}
        for arm in ARM_ORDER:
            arm_state = self.state["arms"][arm]
            alpha = float(arm_state["alpha"])
            beta = float(arm_state["beta"])
            sampled_scores[arm] = float(np.random.beta(alpha, beta))

        chosen_arm = max(sampled_scores, key=sampled_scores.get)
        return chosen_arm

    def compute_reward(self, quality_score: float, total_cost_usd: float, baseline_cost_usd: float) -> float:
        quality = max(0.0, min(1.0, float(quality_score)))
        total_cost = max(0.000001, float(total_cost_usd))
        baseline = max(0.000001, float(baseline_cost_usd))

        raw_efficiency = (quality ** 2) / total_cost
        benchmark = ((0.85 ** 2) / baseline)
        ratio = raw_efficiency / benchmark if benchmark > 0 else 0.0
        normalized = ratio / (1.0 + ratio) if ratio >= 0 else 0.0
        penalty = 1.0 if quality >= 0.40 else 0.60
        reward = min(1.0, max(0.0, normalized * penalty))
        return float(reward)

    def record_outcome(
        self,
        arm: str,
        quality_score: float,
        total_cost_usd: float,
        raw_input_tokens: int,
        optimized_input_tokens: int,
        generated_output_tokens: int,
        baseline_cost_usd: float,
    ) -> Dict[str, object]:
        arm_state = self.state["arms"].setdefault(arm, default_arm_state())
        reward = self.compute_reward(quality_score, total_cost_usd, baseline_cost_usd)

        prior_pulls = int(arm_state.get("pulls", 0))
        prior_quality_total = float(arm_state.get("avg_quality", 0.0)) * prior_pulls
        prior_cost_total = float(arm_state.get("avg_cost", 0.0)) * prior_pulls

        arm_state["pulls"] = prior_pulls + 1
        arm_state["wins"] = int(arm_state.get("wins", 0)) + 1
        arm_state["alpha"] = float(arm_state["alpha"]) + reward
        arm_state["beta"] = float(arm_state["beta"]) + (1.0 - reward)
        arm_state["total_reward"] = float(arm_state["total_reward"]) + reward
        arm_state["avg_quality"] = (prior_quality_total + float(quality_score)) / float(arm_state["pulls"])
        arm_state["avg_cost"] = (prior_cost_total + float(total_cost_usd)) / float(arm_state["pulls"])

        self.state["runs"] = int(self.state.get("runs", 0)) + 1
        if self.state["runs"] % 50 == 0:
            for key in ARM_ORDER:
                state = self.state["arms"][key]
                state["alpha"] = max(1.0, float(state["alpha"]) * 0.99)
                state["beta"] = max(1.0, float(state["beta"]) * 0.99)

        self._persist(self.state)
        return {
            "arm": arm,
            "reward": reward,
            "quality_score": quality_score,
            "total_cost_usd": total_cost_usd,
            "baseline_cost_usd": baseline_cost_usd,
            "raw_input_tokens": raw_input_tokens,
            "optimized_input_tokens": optimized_input_tokens,
            "generated_output_tokens": generated_output_tokens,
        }

    def update_manual_feedback(self, arm: str, reward: float) -> Dict[str, object]:
        reward_value = max(0.0, min(1.0, float(reward)))
        arm_state = self.state["arms"].setdefault(arm, default_arm_state())
        arm_state["alpha"] = float(arm_state["alpha"]) + reward_value
        arm_state["beta"] = float(arm_state["beta"]) + (1.0 - reward_value)
        arm_state["total_reward"] = float(arm_state["total_reward"]) + reward_value
        arm_state["wins"] = int(arm_state["wins"]) + 1
        self._persist(self.state)
        return {"arm": arm, "manual_reward": reward_value}

    def summary_snapshot(self) -> List[Dict[str, object]]:
        total_runs = max(1, int(self.state.get("runs", 0)))
        summaries = []
        for arm in ARM_ORDER:
            arm_state = self.state["arms"].get(arm, default_arm_state())
            pulls = int(arm_state.get("pulls", 0))
            win_share = (int(arm_state.get("wins", 0)) / total_runs) * 100.0 if total_runs else 0.0
            avg_quality = float(arm_state.get("avg_quality", 0.0))
            avg_cost = float(arm_state.get("avg_cost", 0.0))
            quality_to_cost = avg_quality / max(0.000001, avg_cost) if avg_cost > 0 else 0.0
            summaries.append(
                {
                    "arm": arm,
                    "name": ARM_META[arm]["name"],
                    "alpha": float(arm_state.get("alpha", 1.0)),
                    "beta": float(arm_state.get("beta", 1.0)),
                    "pulls": pulls,
                    "wins": int(arm_state.get("wins", 0)),
                    "win_share_pct": win_share,
                    "avg_quality": avg_quality,
                    "quality_to_cost": quality_to_cost,
                    "avg_cost": avg_cost,
                }
            )
        return summaries

    def get_arm_label(self, arm: str) -> str:
        return ARM_META.get(arm, {"name": arm})["name"]


def build_optimized_prompt(raw_prompt: str, task_goal: str, arm: str) -> str:
    task_text = (task_goal or "").strip()
    prompt = (raw_prompt or "").strip()
    if not prompt:
        return "Provide a concise response to the user task."

    if arm == "arm_1":
        return (
            "You are acting as an ultra-compressed executive assistant. "
            "Answer the request directly using only essential facts. Remove greetings, filler, repetition, and disclaimers. "
            "Deliver the final answer in the shortest clear form that fully satisfies the task.\n\n"
            f"Task Goal: {task_text}\n\nInput:\n{prompt}"
        )

    if arm == "arm_2":
        return (
            "Return the result in compact key:value pairs, one fact per line. Use minimal whitespace. "
            "Avoid explanatory prose, preamble, or markdown tables. Keep all values concise and factual.\n\n"
            f"Task Goal: {task_text}\n\nInput:\n{prompt}"
        )

    if arm == "arm_3":
        return (
            "First reason in exactly three bullets, each under 10 words. Then provide the final answer as a single concise sentence. "
            "Do not include long explanations, repeated points, or internal monologue.\n\n"
            f"Task Goal: {task_text}\n\nInput:\n{prompt}"
        )

    if arm == "arm_4":
        deduped = "\n".join(dict.fromkeys(line.strip() for line in prompt.splitlines() if line.strip()))
        return (
            "Deduplicate repeated lines and extra whitespace from the source material first. Then summarize only the essential facts, "
            "core decisions, and final actionable outcome. Eliminate redundancy and keep the answer succinct.\n\n"
            f"Task Goal: {task_text}\n\nDeduplicated Input:\n{deduped}"
        )

    return (
        "Answer directly with the most important content only. Remove filler, repetition, and imprecise fluff.\n\n"
        f"Task Goal: {task_text}\n\nInput:\n{prompt}"
    )
