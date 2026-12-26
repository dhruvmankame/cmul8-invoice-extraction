# Coding-Agent Traces

All AI-assisted engineering work on this repository was conducted interactively via **Gemini Web Chat** (no autonomous CLI coding agent such as Claude Code or Codex was used).

## Exported Files
- `gemini_web_session.jsonl`: Direct JSONL export of the real Gemini web chat session turns used during pipeline implementation, debugging, Kaggle single-T4 evaluation, Label Studio setup, and final verification.

Each line is a JSON object with `turn`, `role` (`user` / `assistant`), `source` (`gemini_web_chat`), and `text`.
