# Day 2 failure list (from 100Q baseline)

Locked before we touch chunking/retrieval A/B.

## Harness changes (done)
- `evaluate_rag.py` now supports `--question-types`, `--limit`, and writes `rag_answers_cache.csv` after RAG so later scoring can reuse answers with `--skip-rag` / a prefilled golden.

## Multi-hop (30Q) — mean cr 0.27, cp 0.29; **9/30** with cp=cr=0
Primary pattern: **wrong-month / missing second-hop context**.
1. Jan→Feb total value: answered −2% / mixed March numbers; truth **72.5→61.4B (−15.3%)**. cp/cr **0.0** ← Day 1 before metric.
2. Apr→May off-plan apt PSF: said "stable"; truth **2085→1838 (−11.9%)**.
3. Feb vs Jun off-plan share: claimed missing June data (June is in corpus).
4. Apr→May total value across assets: wrong April base (used 61.4B).

**Day 3–5 attack:** multi-doc retrieval / month metadata filters / chunking so both months land in context.

## Unanswerable (20Q) — cp **0.00**, corr **0.11**; **4/20** weak refusal
Often refuses politely but still chatty / half-answers; Ragas correctness stays low vs strict refuse rubric.
Examples: passport/visa of buyers; short-sell futures; live unit 1204 price; personal JLT yield comps.

**Day 3–5 attack:** stricter refusal template + maybe retrieval that prefers "no personal/live listing" paths; don't expect high cp on these.

## Advisory (20Q) — cr **0.12**, faith **0.32**
Retrieves little of the rubric MUST-COVER facts; answers sound helpful but under-grounded.
Examples: developer due-diligence questions after Q2 notes; commercial yield-first; H2 framing after YTD lag; 2025 annual expectations.

**Day 3–5 attack:** better chunking of recommendation-relevant sections + higher recall for advisory prompts.

## Exact fact (30Q) — cr **0.32**; **12/30** cp=cr=0
Leaders/lists often miss community tables (Feb/May/2025 off-plan leaders; May villa mortgage share).

**Day 3–5 attack:** preserve table/list chunks; metadata on community leaderboards.
