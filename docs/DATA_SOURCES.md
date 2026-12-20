# Data sources (verified against the Hub on 2026-12-20)

| Role | Dataset | Verified | License (from Hub card) | Notes |
|---|---|---|---|---|
| Pretrain 55% | `HuggingFaceFW/fineweb-edu`, config `sample-10BT` | streams `text` | odc-by | used |
| Pretrain 35% | `mlfoundations/dclm-baseline-1.0` | streams `text` | cc-by-4.0 | used (non-parquet streaming form) |
| Pretrain 10% | `HuggingFaceTB/smollm-corpus`, config `python-edu` | **no text column**, only `blob_id` | odc-by | skipped (text lives in an S3 blob store, not streamable here) |
| Pretrain 10% (fallback) | `codeparrot/codeparrot-clean` | streams `content` | see card at runtime | used in place of python-edu |
| Optional | `nvidia/Nemotron-CC-HQ` | **not found / 401** | - | not available |
| SFT 40% | `NousResearch/hermes-function-calling-v1`, `func-calling-singleturn.json` | schema verified | apache-2.0 | used |
| SFT 30% | `glaiveai/glaive-function-calling-v2` | schema verified (`system`, `chat`) | apache-2.0 | used |
| SFT 30% | `HuggingFaceTB/smoltalk` | `messages` verified | see card | used |
| SFT | `Salesforce/xlam-function-calling-60k` | **gated** (auto-approve, needs token) | cc-by-4.0 | not used |

The planned 70/30 split is implemented as 40% Hermes + 30% Glaive (function calling, 70%) and 30% SmolTalk.

Licenses are recorded in `manifest.json` (`sources`) when `prepare` runs, and must be copied into MODEL_CARD.md before any release.
