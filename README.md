<div align="center">

# Transforming Dialogue

### Feedback/scaffold uptake, knowledge construction and record distinguishability under privacy-oriented transformations of educational dialogue

![python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![seeds](https://img.shields.io/badge/seeds-frozen-8250df)
![corpora](https://img.shields.io/badge/corpora-3%20public%20datasets-0969da)
![tests](https://img.shields.io/badge/tests-pytest-orange)

</div>

---

## Availability statement

This repository provides computational materials associated with the study. Human coding materials and individual annotation records are not publicly released due to collaborator-imposed data-sharing restrictions.

The released code covers the four transformations, data verification, episode selection from frozen manifests, and the record-linkage and attack analyses, all of which run directly on the public corpora. The stages that map FU and KC outcomes read annotation files that remain with the authors; their code is included to document how the paper's analyses were carried out (see [Scope of the released materials](#scope-of-the-released-materials)).

## Overview

Educational dialogue is often rewritten before it is shared: names are replaced, setting cues are generalised, turns are abstracted. A rewrite can change what a later learning analysis can **see** and, separately, what an attacker can **match**. This repository holds the code for the study of two constructs and two properties on three public corpora (QATD, TalkMoves, Bridge):

| Focus | What it asks |
|---|---|
| **Feedback and scaffold uptake (FU)** | Does evidence of FU in the original record survive a transformation? |
| **Knowledge construction (KC)** | Does evidence of KC survive a transformation? |
| **Dialogue transformations (T1-T4)** | How do four deterministic rewrites differ in the evidence they preserve, lose or distort? |
| **Record distinguishability** | Can a known-gallery attacker still match transformed records within a collection? (This is distinguishability within a gallery, not identity recovery.) |

Judgements of FU and KC on original and transformed episodes were made by human coders; those judgements are not part of this repository.

## The four transformations

| ID | Name | What the code does | Input |
|---|---|---|---|
| **T1** | Person replacement | Capitalised person-like tokens become `STUDENT_k` | original |
| **T2** | Context generalisation | Setting, place and schedule cues are replaced by generic terms | T1 |
| **T3** | Role-function representation | Each turn is reduced to a role and a function label (see note below) | original |
| **T4** | Prefix retention | Each turn keeps its first eight tokens, with `[NUM]` / `[NAME]` masking and an omission marker | T2 |

These are operational text rewrites with no formal privacy guarantee.

> **Note on T3 (historical rule-based implementation).** The T3 code in `src/transforming_dialogue/transforms.py` (`t3_abstract`) is a rule-based, keyword-driven labeller with its own small label set. It is retained as a historical, deterministic implementation. It is **not** the human-annotated role-function representation used in the final paper, and its labels must not be read as human annotations. The human function annotations of the final paper are not released. Distinguishability figures obtained with this rule-based T3 have not been verified to equal the paper's T3 figures.

## Pipeline

```mermaid
flowchart LR
    R[(Public corpora<br/>QATD - TalkMoves - Bridge)] --> V[verify-data<br/>SHA-256 + seeded selection]
    V --> M[materials<br/>T0..T4 episodes and keys]
    M --> L[linkage]
    M --> K[attacks<br/>A0 - A1 - A2 + ablations]
    A[(Human annotations<br/>NOT RELEASED)] -.required for.-> O[observability<br/>FU / KC outcome mapping]
    O --> J[joint<br/>observability x distinguishability]
    L --> J
    K --> J
    J --> C[confirmation / evidence / robustness / deep_dive]
```

Every stage is a module of `src/transforming_dialogue/` and is addressable from one CLI. Stages that read annotations (`observability`, `joint`, `confirmation`, `evidence`, `robustness`, `deep_dive`) require files that are not distributed here.

## Scope of the released materials

| Component | Released | Runnable from this repository alone |
|---|---|---|
| T1-T4 transformation code, tests | Yes | Yes (needs the public corpora) |
| Frozen episode manifests and raw-file checksums (`design/`) | Yes | Yes |
| Data verification (`verify-data`) | Yes | Yes (needs the public corpora) |
| Record-linkage and attack code (`linkage`, `attacks`) | Yes | Yes (needs the public corpora); see the T3 note above |
| Annotation-dependent analysis code (`observability`, `joint`, `confirmation`, `evidence`, `robustness`, `deep_dive`) | Yes (code only) | **No**: requires annotation files that are not released |
| Human coding manual, coder sheets, coder assignments, individual annotations, reliability data | **No** | n/a |
| Raw corpora | **No** (download from the original sources) | n/a |

The code for the annotation-dependent stages is provided for transparency. Because its required inputs are not public, this repository does **not** claim end-to-end reproducibility of those components or of the paper's FU/KC results. Anyone who holds authorised annotation files in the expected format can run those stages locally; no such files are provided or described here beyond the format the code expects.

## Reported results (from the paper)

The tables below are quoted from the final paper for orientation. FU and KC counts derive from human coding that is not released and cannot be regenerated from this repository. Evidence loss (EL) is the share of episodes whose construct could be judged in the original but not in the transformed record. Counts are episodes.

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

**Record distinguishability (known-gallery attack, uniquely matched records)**

| Dataset | T3 | T4 |
|---|---|---|
| QATD | 62 / 62 | 62 / 62 |
| TalkMoves | 30 / 30 | 30 / 30 |
| Bridge | 4 / 12 | 12 / 12 |

## Quick start

```bash
git clone https://github.com/GEMLab-HKU/transforming-dialogue
cd transforming-dialogue
python -m venv .venv && source .venv/bin/activate
make install                 # pip install -e ".[figures,dev]"
make test
```

### 1. Place the public corpora

Download the three corpora and arrange them under one directory (default `data/raw/`):

```
data/raw/
├── qatd2k/train.csv
├── talkmoves/data/Subset 2/*.xlsx          (120 transcripts)
└── bridge/official_hf/{train,validation,test}.json
```

| Corpus | Download | Licence |
|---|---|---|
| QATD-2k | https://huggingface.co/datasets/Eedi/Question-Anchored-Tutoring-Dialogues-2k (file `train.csv`) | CC BY-NC 4.0 |
| TalkMoves | https://github.com/SumnerLab/TalkMoves (folder `data/Subset 2`) | CC BY-NC-SA 4.0 |
| Bridge | https://huggingface.co/datasets/rose-e-wang/bridge (`train.json`, `validation.json`, `test.json`) | CC BY-NC 4.0 |

The corpora are not redistributed here; please follow their licences. Check your copy against the frozen checksums:

```bash
make verify DATA=/path/to/raw
```

### 2. Run the stages that need only public data

```bash
td --data-dir /path/to/raw --work-dir work verify-data
td --data-dir /path/to/raw --work-dir work materials
td --data-dir /path/to/raw --work-dir work run linkage attacks
```

Outputs are written to `work/` (git-ignored). Do not commit corpus text or derived episode text.

### 3. Annotation-dependent stages (not runnable from the public release)

The remaining stages read human annotation files that are not released (see the availability statement). `td all` therefore cannot complete from this repository alone. If you hold authorised annotation files, place them in `annotations/` (git-ignored) or pass `--annotations-dir`; the expected layout is described in the docstring of `src/transforming_dialogue/annotations.py`. Never commit annotation files.

## Determinism and checks

- **Design manifests.** `design/` lists episode identifiers for every corpus and the SHA-256 of every raw file. Bridge is regenerated from its seed and checked against its manifest.
- **Seeds.** Bootstrap `20261128` (10,000 resamples), logistic adjustment `20260919`, plus the selection seeds in `config.py`.
- **Deterministic transforms.** Person-token numbering breaks ties lexicographically, so `STUDENT_k` indices do not depend on hash order.
- **Tests.** `make test` covers statistics, transforms, design manifests, material regeneration and annotation-format validation (using synthetic placeholders, not real annotations).

Pinned versions are in `requirements.txt`. The code is deterministic given its inputs; this is not a claim that the paper's annotation-based results can be regenerated from the public release.

## Repository layout

```
transforming-dialogue/
├── src/transforming_dialogue/
│   ├── transforms.py       T1-T4 rewrites (T3 = historical rule-based implementation)
│   ├── materials.py        episode selection and condition assignment from frozen manifests
│   ├── annotations.py      format validation for locally supplied annotation files (none released)
│   ├── stats.py            interval estimators and exact tests
│   ├── linkage.py          known-gallery linkage
│   ├── attacks.py          A0 / A1 / A2 attackers, T3 signature and T4 prefix ablations
│   ├── observability.py    FU / KC outcome mapping and paired comparisons (needs annotations)
│   ├── joint.py            observability x distinguishability (needs annotations)
│   ├── confirmation.py     reference-count checks and stratified estimates (needs annotations)
│   ├── evidence.py         consolidated evidence tables (needs annotations)
│   ├── robustness.py       reconciliation and sensitivity checks (needs annotations)
│   ├── deep_dive.py        supplementary analyses (needs annotations)
│   └── cli.py              `td` command
├── design/                 frozen episode manifests and raw-data checksums
├── tests/
├── data/                   (git-ignored) place raw corpora here
├── annotations/            (git-ignored, empty) local annotation files are never committed
├── Makefile
└── pyproject.toml
```

## Command reference

| Command | Effect |
|---|---|
| `td verify-data` | Check raw corpora against frozen checksums and the seeded Bridge selection |
| `td materials` | Regenerate transformed episodes and item keys from the public corpora |
| `td run [stage ...]` | Run selected stages (`linkage attacks` need only public data; the others need unreleased annotations) |
| `td pairs`, `td all` | Require unreleased annotation files |

Global flags: `--data-dir`, `--annotations-dir`, `--work-dir`.
