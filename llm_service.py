import json
from pathlib import Path
from typing import Any, Dict, Optional

import tiktoken
from google import genai

BASE_DIR = Path(__file__).resolve().parent
SECRETS_PATH = BASE_DIR / "secrets.json"
MODEL_NAME = "gemini-3.1-flash-lite"


def load_secrets() -> Dict[str, Any]:
    if not SECRETS_PATH.exists():
        raise FileNotFoundError(
            "Missing secrets.json. Create it in the project root with a valid Gemini API key and pricing configuration."
        )

    with SECRETS_PATH.open("r", encoding="utf-8") as handle:
        secrets = json.load(handle)

    gemini_api_key = secrets.get("gemini_api_key")
    if not gemini_api_key or not str(gemini_api_key).strip():
        raise ValueError(
            "gemini_api_key is missing or empty in secrets.json. Add your API key before running the app."
        )

    input_per_1m = secrets.get("input_per_1m")
    output_per_1m = secrets.get("output_per_1m")
    if input_per_1m is None or output_per_1m is None:
        raise ValueError(
            f"Token pricing is missing in secrets.json. Configure input_per_1m and output_per_1m for {MODEL_NAME}."
        )

    return secrets


def get_pricing_config() -> Dict[str, float]:
    secrets = load_secrets()
    pricing = {
        "input_per_1m": float(secrets.get("input_per_1m", 0.0)),
        "output_per_1m": float(secrets.get("output_per_1m", 0.0)),
    }
    if pricing["input_per_1m"] <= 0 or pricing["output_per_1m"] <= 0:
        raise ValueError(
            f"Token pricing must be configured with positive values in secrets.json for {MODEL_NAME}."
        )
    return pricing


def get_gemini_client() -> genai.Client:
    secrets = load_secrets()
    api_key = str(secrets["gemini_api_key"]).strip()
    return genai.Client(api_key=api_key)


def count_tokens(text: Any, client: Optional[genai.Client] = None) -> int:
    if text is None:
        return 0

    normalized = "" if text is None else str(text)
    if not normalized.strip():
        return 0

    client_to_use = client or get_gemini_client()
    try:
        result = client_to_use.models.count_tokens(model=MODEL_NAME, contents=normalized)
        if hasattr(result, "total_tokens"):
            return int(result.total_tokens)
        if hasattr(result, "usage_metadata"):
            usage = result.usage_metadata
            total = getattr(usage, "total_token_count", None)
            if total is not None:
                return int(total)
            if hasattr(usage, "prompt_token_count") and hasattr(usage, "candidates_token_count"):
                return int(usage.prompt_token_count) + int(usage.candidates_token_count)
        if isinstance(result, dict):
            if "total_tokens" in result:
                return int(result["total_tokens"])
            if "usage_metadata" in result:
                usage = result["usage_metadata"]
                if "total_token_count" in usage:
                    return int(usage["total_token_count"])
                if "prompt_token_count" in usage and "candidates_token_count" in usage:
                    return int(usage["prompt_token_count"]) + int(usage["candidates_token_count"])
    except Exception:
        pass

    try:
        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(normalized))
    except Exception:
        return max(1, len(normalized.split()))


def calculate_run_cost(prompt_tokens: int, completion_tokens: int, pricing: Optional[Dict[str, float]] = None) -> float:
    pricing = pricing or get_pricing_config()
    prompt_cost = (float(prompt_tokens) / 1_000_000.0) * float(pricing["input_per_1m"])
    completion_cost = (float(completion_tokens) / 1_000_000.0) * float(pricing["output_per_1m"])
    return float(prompt_cost + completion_cost)


def calculate_baseline_cost(raw_input_tokens: int, estimated_unoptimized_output_tokens: int, pricing: Optional[Dict[str, float]] = None) -> float:
    pricing = pricing or get_pricing_config()
    prompt_cost = (float(raw_input_tokens) / 1_000_000.0) * float(pricing["input_per_1m"])
    output_cost = (float(estimated_unoptimized_output_tokens) / 1_000_000.0) * float(pricing["output_per_1m"])
    return float(prompt_cost + output_cost)


def extract_response_text(response: Any) -> str:
    if response is None:
        return ""

    if hasattr(response, "text") and response.text:
        return str(response.text)

    candidates = getattr(response, "candidates", None)
    if candidates:
        for candidate in candidates:
            parts = getattr(candidate, "content", None)
            if hasattr(parts, "parts"):
                for part in parts.parts:
                    if hasattr(part, "text") and part.text:
                        return str(part.text)
            if isinstance(parts, dict):
                for part in parts.get("parts", []):
                    if isinstance(part, dict) and part.get("text"):
                        return str(part["text"])

    if isinstance(response, dict):
        if "text" in response and response["text"]:
            return str(response["text"])
        if "candidates" in response:
            for candidate in response["candidates"]:
                content = candidate.get("content", {})
                for part in content.get("parts", []):
                    if isinstance(part, dict) and part.get("text"):
                        return str(part["text"])

    return str(response)


def extract_usage_metadata(response: Any) -> Dict[str, int]:
    metadata = getattr(response, "usage_metadata", None)
    if metadata is None:
        return {"prompt_token_count": 0, "candidates_token_count": 0, "total_token_count": 0}

    if isinstance(metadata, dict):
        prompt_tokens = int(metadata.get("prompt_token_count", 0) or 0)
        output_tokens = int(metadata.get("candidates_token_count", 0) or 0)
        total_tokens = int(metadata.get("total_token_count", prompt_tokens + output_tokens) or 0)
        return {
            "prompt_token_count": prompt_tokens,
            "candidates_token_count": output_tokens,
            "total_token_count": total_tokens,
        }

    prompt_tokens = int(getattr(metadata, "prompt_token_count", 0) or 0)
    output_tokens = int(getattr(metadata, "candidates_token_count", 0) or 0)
    total_tokens = int(getattr(metadata, "total_token_count", prompt_tokens + output_tokens) or 0)
    return {
        "prompt_token_count": prompt_tokens,
        "candidates_token_count": output_tokens,
        "total_token_count": total_tokens,
    }


def score_output_quality(output_text: str, task_goal: str = "", prompt_text: str = "") -> float:
    text = (output_text or "").strip()
    if not text:
        return 0.0

    word_count = len(text.split())
    length_score = min(1.0, word_count / 90.0)

    structure_markers = ["\n", "- ", "* ", ": ", "1.", "2.", "3.", ";", "|", "###", "**"]
    structure_score = 0.5
    if any(marker in text for marker in structure_markers):
        structure_score += 0.25
    if text.endswith((".", "!", "?", "]", ")", "}", "-", "*")):
        structure_score += 0.15
    if word_count >= 8:
        structure_score += 0.1
    structure_score = max(0.0, min(1.0, structure_score))

    refusal_phrases = [
        "i cannot",
        "i can\'t",
        "as an ai",
        "i'm unable",
        "unable to assist",
        "sorry, i",
        "not able to provide",
        "cannot help",
        "do not have enough information",
        "it depends",
    ]
    refusal_score = 0.0 if any(phrase in text.lower() for phrase in refusal_phrases) else 1.0

    combined = (task_goal or "") + " " + (prompt_text or "")
    combined_lower = combined.lower()
    tokens = [
        token.strip(".,!?;:()[]{}\"'\n")
        for token in (task_goal or "").lower().split()
        if len(token.strip(".,!?;:()[]{}\"'\n")) > 2
    ]
    keyword_hits = 0
    if tokens:
        for keyword in tokens:
            if keyword and keyword in text.lower():
                keyword_hits += 1
        keyword_score = min(1.0, keyword_hits / max(1, min(len(tokens), 5)))
    else:
        keyword_score = 0.8 if any(char.isalpha() for char in text) else 0.0

    score = (
        0.30 * min(1.0, length_score)
        + 0.30 * structure_score
        + 0.20 * refusal_score
        + 0.20 * keyword_score
    )
    return max(0.0, min(1.0, float(score)))


def generate_with_gemini(prompt: str, task_goal: str = "") -> Dict[str, Any]:
    client = get_gemini_client()

    system_instruction = (
        "You are a precise, efficient expert assistant. Respond directly, minimize filler, do not restate the user request, "
        "and prioritize accurate, structured outputs that answer the task clearly."
    )

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config={"system_instruction": system_instruction},
    )

    output_text = extract_response_text(response)
    usage = extract_usage_metadata(response)
    prompt_tokens = int(usage.get("prompt_token_count", 0) or 0)
    completion_tokens = int(usage.get("candidates_token_count", 0) or 0)
    total_tokens = int(usage.get("total_token_count", prompt_tokens + completion_tokens) or 0)
    if prompt_tokens == 0:
        prompt_tokens = count_tokens(prompt, client=client)
    if completion_tokens == 0:
        completion_tokens = max(1, count_tokens(output_text, client=client))
    if total_tokens == 0:
        total_tokens = prompt_tokens + completion_tokens

    pricing = get_pricing_config()
    total_cost = calculate_run_cost(prompt_tokens, completion_tokens, pricing)

    return {
        "text": output_text,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "total_cost_usd": total_cost,
        "pricing": pricing,
        "quality_score": score_output_quality(output_text, task_goal, prompt),
    }
