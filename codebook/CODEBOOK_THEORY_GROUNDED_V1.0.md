# Codebook THEORY_GROUNDED_V1.0

**Recording convention:** a blank HS cell on a completed sheet is **NA** (no help-seeking act). Same for a blank FU cell when the coder's note says there was no uptake opportunity.

**Unit of analysis:** the **target learner turn** inside the condition-specific dialogue episode shown on the sheet.

**Coder rule:** code ONLY evidence visible in the assigned condition. Do not reconstruct information removed by a privacy transformation. Do not ask whether “privacy lost information.” Judge learning constructs only.

**Blinding:** sheets use opaque `item_id`. Do not infer T0–T4.

L1–L4 are retired as if they were learning theories. Constructs below are KC / FU / MR / HS.

Inference depth is a **measurement property** analysed after coding, not a code.

---

## Shared outcome types

| Outcome | Meaning |
|---|---|
| Substantive code (incl. 0 / LOW) | Enough evidence; the behaviour is judged present or absent |
| **IE** | Displayed evidence cannot support a defensible distinction |
| **NA** | No relevant opportunity (FU, HS only) |

Never force a label.

**Confidence (required for each construct):** 1 = low, 2 = moderate, 3 = high.

Optional: `CODER_NOTE`.

---

## KC — Knowledge Construction

**Theory:** ICAP (Chi & Wylie, 2014); Accountable Talk as a discourse bridge (Suresh et al., 2022).  
**Do not** claim to observe internal Passive/Active states. Code **overt** constructive / interactive evidence only.

**Question:** Does the learner overtly generate, explain, connect, challenge, or co-construct knowledge beyond merely giving or repeating an answer?

| Code | Definition |
|---|---|
| **KC0** | No generative reasoning observed. Enough evidence. Short answer only; claim without explanation; repetition; acknowledgement without reasoning. **Not** “the learner was passive inside.” |
| **KC1** | Constructive knowledge generation. Explains why; gives evidence; self-explains; derives; connects representations; reasons for an answer; corrects own reasoning with an explanation. |
| **KC2** | Interactive / co-constructive. Explicitly builds on another person’s contribution: integrates, challenges with reasoning, compares, extends, jointly develops. Simple agreement is **not** KC2. |
| **IE** | Transformed or context-limited text does not support a defensible distinction. |

**TalkMoves convergent check (not a mapping):** Making a Claim → often KC0 unless reasoning is in the utterance. Providing Evidence / Explaining Reasoning → may enrich KC1. Relating to Another Student → may enrich KC2 when building is substantive.

---

## FU — Feedback / Scaffold Uptake

**Theory:** Butler & Winne (1995): feedback participates in monitoring and regulation.

**Question:** When feedback, a hint, scaffold, correction, or reasoning prompt is available, how does the learner use it?

FU is **relational**. Do not code from the target utterance alone if the prior instructional move is not visible.

| Code | Definition |
|---|---|
| **NA** | No identifiable prior feedback/scaffold/prompt the target learner could take up. **Do not use FU0.** |
| **FU0** | Uptake opportunity exists; learner ignores it, changes topic, or responds without using the relevant information. |
| **FU1** | Acknowledgement / reproduction. “Okay”, “right”, repeating the correction; no application yet. |
| **FU2** | Application / correction. Uses the feedback to correct an answer, apply a step, revise a procedure, repair an identified error. |
| **FU3** | Elaborative uptake. Uses the feedback **and** goes beyond it: extra reasoning, why the correction works, integration, new inference. |
| **IE** | Cannot determine whether/how the learner used the preceding feedback. |

---

## MR — Metacognitive Regulation

**Theory:** SRL monitoring and control (Butler & Winne, 1995; Panadero, 2017; Zimmerman / Winne–Hadwin family).

**Question:** Does the learner overtly monitor/evaluate learning and/or control/adapt the learning process?

Do not infer motivation, self-efficacy, or internal metacognitive state without overt evidence. Do not treat every question mark as monitoring.

| Code | Definition |
|---|---|
| **MR0** | Enough evidence; no explicit monitoring or control. |
| **MR1** | Monitoring / evaluation: uncertainty; what is/isn’t understood; notices an error; checks correctness; evaluates progress; names a discrepancy. |
| **MR2** | Control / adaptation: new strategy; retry; plans next step; deliberately seeks a hint/explanation; changes representation; states intention to verify or revise. |
| **MR3** | Within the visible episode: monitoring/evaluation **and** responsive control. |
| **IE** | Context does not support a defensible regulation judgment. |

---

## HS — Help-Seeking Function

**Theory:** Karabenick & Dembo (2011); Aleven et al. (2006).

**Question:** When the learner seeks assistance, does the request support continued learner-owned problem solving, or outsource the core cognitive work?

Do **not** code help avoidance from silence. Absence of help seeking is **NA**, not evidence of avoidance.

| Code | Definition |
|---|---|
| **NA** | Learner is not requesting assistance. |
| **HS1** | Instrumental / adaptive. Hint; explanation; why; clarification; verify a self-generated step; limited help while retaining the main task. |
| **HS2** | Executive / answer-seeking. “Just tell me the answer”; complete solution; tutor performs the central reasoning without an own attempt; direct completion. |
| **IE** | A request exists, but function cannot be distinguished. |

---

## Decision trees (one page)

**KC:** Enough evidence? NO → IE. YES → generative reasoning beyond answer/repetition? NO → KC0. YES → explicitly build on/challenge/integrate another contribution? NO → KC1. YES → KC2.

**FU:** Prior feedback/scaffold? NO → NA. Can uptake be judged? NO → IE. No substantive use → FU0. Acknowledgement/repetition → FU1. Application/correction → FU2. Application + new reasoning → FU3.

**MR:** Enough evidence? NO → IE. Explicit monitoring? Explicit control? Neither → MR0. Monitor only → MR1. Control only → MR2. Monitor + responsive control → MR3.

**HS:** Seeking help? NO → NA. Can function be judged? NO → IE. Supports continued own reasoning → HS1. Outsources central solution/reasoning → HS2.

---

## Sheet columns

`item_id, displayed_context, target_learner_turn, KC_CODE, FU_CODE, MR_CODE, HS_CODE, KC_CONFIDENCE, FU_CONFIDENCE, MR_CONFIDENCE, HS_CONFIDENCE, CODER_NOTE`
