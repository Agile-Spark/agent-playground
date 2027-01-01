```bash
# 1. PR 门禁快测（仅 L1 + L2，零 LLM 裁判开销）
EVAL_MODE=pr_gate python -m evals.run_eval

# 2. Nightly / 发版前全量评测（含 L3 LLM-as-a-Judge）
EVAL_MODE=nightly python -m evals.run_eval
```