"""Reference routes in stable ABI order. Append new rows, never reorder existing ones."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "target/reference"
BASE = "aeb5862095ad4af98f802563f786329bfdb76568"
# Canonical family name, pinned representative Tocolo ID, reference quality.
# Quality describes only the reference. Every Light result is an estimate.
PROFILES = [
    ("o200k", "gpt-4o", "exact"),
    ("cl100k", "gpt-4", "exact"),
    ("claude-legacy", "claude-sonnet-4-6", "estimate"),
    ("claude-modern", "claude-sonnet-5-5", "estimate"),
    ("gemma3", "gemini-2.5-flash", "estimate"),
    ("gemma4", "google/gemma-4-31B-it", "exact"),
    ("gemini4", "gemini-4-hydrogen", "estimate"),
    ("llama3", "meta-llama/Llama-3.1-8B-Instruct", "exact"),
    ("llama4", "meta-llama/Llama-4-Scout-17B-16E-Instruct", "exact"),
    ("qwen3", "Qwen/Qwen3-8B", "exact"),
    ("qwen3.5", "Qwen/Qwen3.5-9B", "exact"),
    ("qwen4", "Qwen/Qwen4-35B-A3B", "exact"),
    ("deepseek", "deepseek-ai/DeepSeek-V3", "exact"),
    ("mistral-legacy", "mistralai/Mistral-7B-Instruct-v0.3", "exact"),
    ("mistral", "mistralai/Mistral-Small-4-119B-2603", "exact"),
    ("kimi", "moonshotai/Kimi-K2.6", "exact"),
    ("glm5", "zai-org/GLM-5", "exact"),
    ("grok", "grok-4.7", "estimate"),
    ("minimax", "MiniMaxAI/MiniMax-M2", "exact"),
    ("command-a", "command-a-03-2025", "exact"),
    ("command-a-plus", "command-a-plus-05-2026", "exact"),
    ("mistral-large", "mistralai/Mistral-Large-4-1T-A52B", "exact"),
    ("glm4", "zai-org/GLM-4.5", "exact"),
    ("grok-early", "grok-4.3", "estimate"),
    ("gemma2", "gemini-embedding-001", "estimate"),
    ("mistral-small-3.1", "mistralai/Mistral-Small-3.1-24B-Instruct-2503", "exact"),
]

# Keep the shared v1 features and robust example weights stable as profiles
# are appended. Only this initial panel determines those shared statistics.
PANEL = 25
