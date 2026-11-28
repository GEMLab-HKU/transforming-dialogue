<div align="center">

# Transforming Dialogue

### Construct observability vs. record distinguishability in privacy-oriented transformations of educational dialogue

![python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![deterministic](https://img.shields.io/badge/pipeline-fully%20deterministic-2ea44f)
![seeds](https://img.shields.io/badge/seeds-frozen-8250df)
![corpora](https://img.shields.io/badge/corpora-3%20public%20datasets-0969da)
![tests](https://img.shields.io/badge/tests-pytest-orange)

*Four deterministic rewrites. Four learning-process constructs. Three public corpora. Three attack protocols.*
*One command to regenerate every number.*

</div>

---

## Overview

Educational dialogue is often rewritten before it is shared: names are replaced, setting cues are generalised, turns are abstracted. A rewrite changes what a later analysis can **see** and, separately, what an attacker can **match**. This repository contains the code that scores both properties on three public corpora:

| Question | Evaluator | Measured by |
|---|---|---|
| Does the intended learning-process evidence survive the rewrite? | A human coder reading only the transformed episode | Paired outcome mapping `PRESERVED / EVIDENCE_LOSS / DISTORTION / SPECIFIC_TO_NA` |
| Were the targeted identifiers actually suppressed? | Surface statistics of the transformed text | Residual-token and lexical-overlap measures |
| Are records still distinguishable? | A transformation-aware known-gallery attacker | Exact-match, family-aware cosine and ablation attacks |

## The four transformations

| ID | Name | What it does | Source of input |
|---|---|---|---|
| **T1** | Person replacement | Capitalised person-like tokens become `STUDENT_k` | original |
| **T2** | Context generalisation | Setting, place and schedule cues are replaced by generic terms | T1 |
| **T3** | Speech-act abstraction | Each turn is reduced to a rule-based role and speech-act label | original |
| **T4** | Prefix retention | Each turn keeps its first eight tokens, with `[NUM]` / `[NAME]` masking and an omission marker | T2 |

The constructs scored by the codebook (`codebook/`) are **KC** knowledge construction, **FU** feedback/scaffold uptake, **MR** metacognitive regulation and **HS** help-seeking function.

## Pipeline

```mermaid
flowchart LR
    R[(Public corpora<br/>QATD - TalkMoves - Bridge)] --> V[verify-data<br/>SHA-256 + seeded selection]
    V --> M[materials<br/>T0..T4 episodes<br/>blind coder sheets + keys]
    M -.coding by humans.-> A[(annotation sheets<br/>supplied locally)]
    M --> L[linkage]
    M --> K[attacks<br/>A0 - A1 - A2 + ablations]
    A --> P[pairs<br/>Latin-square join]
    P --> O[observability<br/>outcome mapping + exact tests]
    L --> J[joint<br/>observability x distinguishability]
    K --> J
    O --> J
    J --> C[confirmation]
    C --> E[evidence]
    E --> B[robustness]
    B --> D[deep_dive<br/>TVD - composition - sufficiency<br/>distortion - coder-noise bands]
```

Every stage is a module of `src/transforming_dialogue/` and is addressable from one CLI.

## Headline results

All counts are episodes, Evidence loss (EL) is the share of cases where the coder could not judge a construct that the original episode supported.

**Feedback / scaffold uptake (FU) evidence loss**

| Dataset | T1 | T2 | T3 | T4 |
|---|---|---|---|---|
| QATD | 2 / 63 | 5 / 63 | **27 / 62** | **30 / 62** |
| TalkMoves | 1 / 26 | 1 / 26 | **6 / 19** | **8 / 21** |
| Bridge | 0 / 12 | 1 / 12 | **5 / 12** | **7 / 12** |

**Knowledge construction (KC) evidence loss**

| Dataset | T1 | T2 | T3 | T4 |
|---|---|---|---|---|
| QATD | 0 / 63 | 3 / 63 | 11 / 62 | 13 / 62 |
| TalkMoves | 0 / 30 | 0 / 30 | 0 / 30 | 0 / 30 |
| Bridge | 0 / 12 | 0 / 12 | 3 / 12 | 1 / 12 |

**Record distinguishability under a transformation-aware gallery attack**

| Dataset | T3 (role + speech act) | T4 (prefix retention) |
|---|---|---|
| QATD | 62 / 62 uniquely matched | 62 / 62 |
| TalkMoves | 30 / 30 | 30 / 30 |
| Bridge | 4 / 12 | 12 / 12 |

The rewrites that remove the most construct evidence (T3, T4) stay almost fully matchable, while name replacement (T1) removes little evidence. The pipeline additionally produces distribution-drift decompositions, composition-adjusted effects, collection-size curves, distortion transitions and coder-noise bands.

## Quick start

```bash
git clone <this repository> transforming-dialogue
cd transforming-dialogue
python -m venv .venv && source .venv/bin/activate
make install                 # pip install -e ".[figures,dev]"
```

### 1. Place the public corpora (once)

Download the three corpora and arrange them under **one** directory (default `data/raw/`):

```
data/raw/
├── qatd2k/train.csv
├── talkmoves/data/Subset 2/*.xlsx          (120 transcripts)
└── bridge/official_hf/{train,validation,test}.json
```

| Corpus | Download | Licence |
|---|---|---|
| QATD-2k (question-anchored tutoring dialogues) | https://huggingface.co/datasets/Eedi/Question-Anchored-Tutoring-Dialogues-2k (file `train.csv`) | CC BY-NC 4.0 |
| TalkMoves | https://github.com/SumnerLab/TalkMoves (folder `data/Subset 2`) | CC BY-NC-SA 4.0 |
| Bridge | https://huggingface.co/datasets/rose-e-wang/bridge (`train.json`, `validation.json`, `test.json`) | CC BY-NC 4.0 |

The corpora are not redistributed here; please follow their licences.

Check your copy against the frozen checksums (124 files plus the seeded Bridge selection):

```bash
make verify DATA=/path/to/raw
```

Any directory works; pass it with `--data-dir` or the environment variable `TD_DATA_DIR`.

### 2. Run the data-only stages

```bash
td --data-dir /path/to/raw --work-dir work all
```

Without annotation sheets this verifies the data, regenerates the blind coder materials and runs the stages that need no human input (`linkage`, `attacks`).

### 3. Reproduce the full analysis

Human annotation is a local input and is not part of this repository. Put your completed coder sheets in `annotations/` (or point `--annotations-dir` / `TD_ANNOTATIONS_DIR` elsewhere) using the file names below, then run the same command:

```bash
td --data-dir /path/to/raw --annotations-dir /path/to/annotations --work-dir work all
```

```
annotations/
├── {qatd,talkmoves,bridge}_transformation_coder{A,B}.csv    (6 files)
├── qatd_reliability_coder{A,B}.csv                          (120 items)
└── bridge_reliability_coder{A,B}.csv                        (48 items)
```

Each file is the blank sheet produced by `td materials` (found in `work/materials/<dataset>/sheet_coder{A,B}.csv`) with the code columns completed:

| Column | Allowed values |
|---|---|
| `KC_CODE` | `KC0 KC1 KC2 IE` |
| `FU_CODE` | `FU0 FU1 FU2 FU3 NA IE` |
| `MR_CODE` | `MR0 MR1 MR2 MR3 IE` |
| `HS_CODE` | `HS1 HS2 NA IE` |
| `*_CONFIDENCE`, `CODER_NOTE` | free fields, optional |

`item_id` is an opaque hash; the coder assignment is checked against the Latin-square design when the sheets are loaded.

All outputs land in `work/results/<stage>/`.

## Reproducibility

- **Design manifests.** `design/` lists the episode identifiers for every corpus and the SHA-256 of every raw file. Bridge is regenerated from its seed and checked against its manifest.
- **Seeds.** Bootstrap `20261128` (10,000 resamples), logistic adjustment `20260919`, plus the selection seeds in `config.py`.
- **Deterministic transforms.** Person-token numbering breaks ties lexicographically, so `STUDENT_k` indices do not depend on hash order.
- **Reference checks.** `confirmation` compares regenerated cells with reference counts; `evidence` writes a cell-by-cell ledger (`reference_cells.csv`).
- **Tests.** `make test` covers the statistics, the transforms, the design manifests, material regeneration and annotation validation.

Pinned versions are in `requirements.txt`.

## Repository layout

```
transforming-dialogue/
├── src/transforming_dialogue/
│   ├── transforms.py       T1-T4 rewrites
│   ├── materials.py        episode selection, Latin-square assignment, blind sheets, keys
│   ├── annotations.py      sheet validation and paired-episode tables
│   ├── stats.py            interval estimators and exact tests
│   ├── linkage.py          known-gallery linkage
│   ├── attacks.py          A0 / A1 / A2 attackers, T3 signature and T4 prefix ablations
│   ├── observability.py    outcome mapping and paired comparisons
│   ├── joint.py            observability x distinguishability
│   ├── confirmation.py     reference-count checks and stratified estimates
│   ├── evidence.py         consolidated evidence tables
│   ├── robustness.py       reconciliation and sensitivity checks
│   ├── deep_dive.py        TVD, composition, sufficiency, distortion, coder-noise bands
│   └── cli.py              `td` command
├── codebook/               construct codebook (THEORY_GROUNDED_V1.0)
├── design/                 frozen episode manifests and raw-data checksums
├── tests/
├── data/                   (git-ignored) place raw corpora here
├── annotations/            (git-ignored) place completed coder sheets here
├── Makefile
└── pyproject.toml
```

## Command reference

| Command | Effect |
|---|---|
| `td verify-data` | Check raw corpora against frozen checksums and the seeded Bridge selection |
| `td materials` | Regenerate transformed episodes, blank coder sheets and item keys |
| `td pairs` | Join completed sheets with keys into paired episode tables |
| `td run [stage ...]` | Run selected stages (`linkage attacks observability joint confirmation evidence robustness deep_dive`) |
| `td all` | Verify, build materials and pairs, run every stage |

Global flags: `--data-dir`, `--annotations-dir`, `--work-dir`.
