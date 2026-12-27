#!/usr/bin/env python3
"""把模型名映射为固定的 20 类家族 ID（训练辅助任务用，不进入网页推理）。"""
from __future__ import annotations

FAMILIES = [
    "other", "claude", "openai", "google", "llama", "qwen", "deepseek",
    "mistral", "glm", "grok", "microsoft", "yi", "kimi", "minimax",
    "athene", "cohere", "hunyuan", "nvidia", "amazon", "doubao",
]
FAMILY_TO_ID = {name: i for i, name in enumerate(FAMILIES)}


def model_family(name: str) -> str:
    s = (name or "").lower()
    if "claude" in s or "opus" in s or "sonnet" in s or "haiku" in s:
        return "claude"
    if any(x in s for x in ("gpt", "chatgpt", "o1-", "o3-", "o4-", "davinci", "codex", "openai")):
        return "openai"
    if any(x in s for x in ("gemini", "gemma", "palm", "bard", "google")):
        return "google"
    if "llama" in s or "meta-llama" in s:
        return "llama"
    if "qwen" in s or "qwq" in s:
        return "qwen"
    if "deepseek" in s:
        return "deepseek"
    if any(x in s for x in ("mistral", "mixtral", "codestral", "magistral")):
        return "mistral"
    if "grok" in s:
        return "grok"
    if s.startswith("yi") or "-yi-" in s:
        return "yi"
    if "glm" in s or "chatglm" in s:
        return "glm"
    if "kimi" in s or "moonshot" in s:
        return "kimi"
    if "minimax" in s:
        return "minimax"
    if "athene" in s:
        return "athene"
    if "command" in s or "cohere" in s:
        return "cohere"
    if "hunyuan" in s:
        return "hunyuan"
    if "nemotron" in s or "nvidia" in s:
        return "nvidia"
    if "nova" in s or "amazon" in s:
        return "amazon"
    if any(x in s for x in ("doubao", "seed")):
        return "doubao"
    if "phi-" in s or "microsoft" in s:
        return "microsoft"
    return "other"


def family_id(name: str) -> int:
    return FAMILY_TO_ID[model_family(name)]
