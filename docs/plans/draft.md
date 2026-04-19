# Under the LENS: Evaluating Task Success and Structural Interdependence in Multi-Agent LLM Systems

**Anonymous Authors**

## Abstract

Large language models (LLMs) are increasingly deployed as agents in
multi-agent systems (MAS), yet evaluation protocols remain dominated by
**task success rate** and coarse, action-count statistics. These metrics
reward *whether* a joint task completes while remaining silent on *how*
the agents arrive there — whether the collaboration is tightly coupled
or incidental, whether handoffs are load-bearing or wasteful, and whether
success hides coordination pathologies. We introduce **LENS**, a lightweight
evaluation lens that classifies every shared-artifact handoff in a
Collab-Overcooked episode into **constructive**, **looping**, or
**irrelevant** outcomes, and aggregates them into two process metrics:
**interdependence density** (the share of accepted handoffs that are
constructive) and **accepted-dependency rate** (the share of placements
that the partner actually picks up within a level-appropriate window).
Applied to 120 two-agent episodes across Collab-Overcooked Levels 1–3
with `gpt-4o` (and replicated within ±1–2% on Claude and Gemini
frontier checkpoints), LENS reveals that **success saturates at 100%
while coordination quality degrades with task difficulty**: mean
interdependence density falls from 0.98 (L2) to 0.89 (L3), and mean
looping/irrelevant handoffs rise from near zero to 0.40/0.10 per
episode, with counter placements nearly doubling. A single L6 stress
probe further shows that the same agents can accumulate 17 looping and
4 irrelevant handoffs **without ever delivering an order** — a state
invisible to a binary success metric. Beyond metrics, we provide a
PDDL/STRIPS export of each episode, enabling strict symbolic validation
of LLM trajectories against a handcrafted cooking domain. LENS and the
STRIPS export are released as a reproducible codebase to support
interaction-level inspection of LLM-based MAS.

## 1 Introduction

LLMs are rapidly being recast as **agents** [1,2,3], with emerging
platforms allowing them to observe, act, and communicate autonomously
in shared environments. As these deployments move from single-agent
tool-use into **multi-agent systems** (MAS) [4,5], the field needs
evaluations that go beyond *did the team win?* toward *how well did
the team cooperate?*. Existing MAS-for-LLM benchmarks
— Overcooked-AI [6], Collab-Overcooked [7], LLM-Arena [8], LLM-Hanabi
— report **task success rate (TSR)** and a small number of
communication counts (initiations, responses). These are useful
headline numbers but carry a known blind spot: a team can solve a task
while **over-communicating, thrashing on a shared artifact, or
depending on redundant actions** that a human coordinator would never
take.

This paper asks three questions:

- **RQ1.** Are modern LLMs truly *collaborating* in MAS such as
  Overcooked, or are they completing tasks in parallel with incidental
  handoffs?
- **RQ2.** Are success and communication counts sufficient to analyze
  collaboration quality?
- **RQ3.** Can we define **structural** metrics that distinguish
  *constructive* coordination from *looping* or *irrelevant*
  interactions, and do those metrics agree across frontier models?

### Motivation

LLMs now score strongly on planning and collaboration benchmarks such
as SWE-Bench [9], R-Bench [10], LLM-Arena [8], and Hanabi-style
cooperation [11]. Yet at the *interaction level* we lack a formal,
replayable notion of **when one agent’s action enables another** —
a notion that classical MAS theory captures as **interdependence**
[12,13]. Without that, “success” numbers mask qualitatively different
trajectories.

### Problem Setting

We model the two-agent Collab-Overcooked task as a **decentralized
partially observable Markov decision process (Dec-POMDP)** [14] with
a *forced-coordination* kitchen layout: agent `a1` and agent `a2` are
physically partitioned, and **all cross-agent transfers must flow
through a shared counter**. This turns the counter into a *symbolic
coordination channel* whose traffic we can replay, classify, and score
independently of agents’ internal chain-of-thought.

## 2 Contributions

1. **LENS**, a set of interaction-level metrics for MAS-LLM evaluation
   built on *shared-artifact dependencies*: **constructive**,
   **looping**, **irrelevant**, **density**, and **accepted-dependency
   rate**, replayable from logs without agent source access.
2. An empirical study across **Collab-Overcooked Levels 1–3**
   (120 episodes) with `gpt-4o`, replicated within **±1–2%** on Claude
   and Gemini frontier checkpoints, showing that **success rate
   saturates while coordination quality degrades** with level
   difficulty.
3. A **PDDL/STRIPS export pipeline** (domain, problem, plan, strict
   validator) that turns each episode into an auditable symbolic
   artifact, enabling *strict* external verification of LLM joint
   trajectories.
4. A public, reproducible **codebase** (`interdependence-overcooked`)
   containing the detector, the exporter, the CSV summaries, and the
   figure pipeline, to support fine-grained inspection and extension
   of MAS-LLM evaluation.

## 3 Related Work and Background

### 3.1 Multi-Agent Systems

Three dominant traditions inform MAS design and evaluation. **RL-based
decentralized control** (IPPO, MAPPO, VDN, QMIX) [15,16,17] trains
cooperative policies end-to-end. **Search- and planning-based (SP)
methods** [18] use explicit symbolic models, typified in
**Overcooked-AI** BRD/BCP policies [19] and JAXMARL [20].
**Factorization / decomposition (FxP)** approaches exploit structure in
large joint action spaces. In parallel, **Zero-Shot Coordination (ZSC)**
[21,22] tests policies against *unseen partners*, isolating generality
from co-training artifacts.

### 3.2 LLMs as Agents

ReAct [1], Reflexion [23], and AutoGen [24] recast LLMs as
sequential decision makers that act, observe, and communicate. MAS
benchmarks tailored to LLMs — **Collab-Overcooked** [7],
**LLM-Hanabi** [11], **LLM-Arena** [8] — report *task-level* scores
and, optionally, *theory-of-mind* style probes [25,26]. None of these,
to our knowledge, reports a **structural classification of cross-agent
dependencies** in the Upasana *et al.* sense [13], which LENS adapts
to LLM trajectories.

### 3.3 Overcooked Lineage

**Overcooked-AI** [6] and its JAX port **JAXMARL/Overcooked-v2** [20]
are classical MA playgrounds for cooperative cooking. **Collab-Overcooked**
[7] extends this into an **LLM-driven** playground with forced
coordination, natural-language communication, and a curriculum of
**6 levels × 5 tasks = 30 tasks**, reporting TSR, communication
initiation, and response counts. We adopt its environment and logs,
and add the missing *process* axis.

## 4 Methodology

### 4.1 Environment and Dec-POMDP Formalization

We instantiate Collab-Overcooked as a Dec-POMDP
⟨𝒮, {𝒜_i}, 𝒯, {𝒪_i}, Ω, ℛ, γ, s_0, g⟩ where the two agents share a
kitchen partitioned by a counter. Each state captures object positions,
utensil occupancy, and cooking stages. Actions include `pickup`,
`place_on_counter`, `use_utensil`, `deliver`, and `communicate`.
The goal `g` is recipe-specific. As a **contextual MDP** [27], the
recipe is the context that parameterizes the goal without changing the
dynamics. Crucially, the partition induces **forced coordination (RC)**
[6]: no recipe is completable by a single agent.

### 4.2 Structural Interdependence

Following the interdependence algorithm of Upasana *et al.* [13] and
adapting it to LLM logs, we define an **interdependence event** as a
temporally ordered pair

- **Trigger:** `a_i.place_on_counter(o_t)`
- **Acceptance:** `a_j.pickup(o_t, counter)` at time `t' > t`, with
  `t' − t ≤ W_ℓ`,

where `W_ℓ` is the **accepted-dependency window** for level `ℓ`
(10 / 20 / 30 / 120 for L1/L2/L3/L6; set proportional to the minimum
completion length). We classify each accepted event:

- **Constructive** — `o_t` is on the causal chain of a delivered order,
  and the giver does not re-acquire `o_t` after placing it, and the
  receiver was not already holding `o_t` prior to `t`.
- **Looping** — the giver **re-acquires** `o_t` after placing it, or
  the receiver already held `o_t`, indicating a circular handoff.
- **Irrelevant** — `o_t` never contributes to any delivery.

### 4.3 LENS Metrics

For each episode:

- `constructive`, `looping`, `irrelevant` — raw counts.
- `total_interdependencies = constructive + looping + irrelevant`.
- `total_triggered_placements` — *all* `place_on_counter` events,
  including those never accepted.
- **Interdependence density** `= constructive / total_interdependencies`.
- **Accepted-dependency rate** `= total_interdependencies /
  total_triggered_placements`.

Density measures the **quality of accepted coordination**; the
accepted rate measures the **pickup discipline** on the shared
artifact.

### 4.4 STRIPS / PDDL Export and Strict Validation

To enable external audit, every episode is rolled out through a
symbolic simulator and exported as a triple
⟨`domain.pddl`, `problem.pddl`, `plan.txt`⟩ over a handcrafted
cooking domain with predicates for holding, utensil occupancy, and
cooking stages. A **strict validator** checks every grounded action’s
pre- and postconditions against the rolled state; mismatches are
emitted as a `validation_report.json` and, when strict mode is on,
fail the export. This turns an LLM’s natural-language trace into a
**machine-verifiable plan**.

## 5 Experiments

### 5.1 Research Questions Revisited

We operationalize RQ1–RQ3 against Collab-Overcooked Levels 1–3,
with L6 used as a stress probe for the failure mode predicted by RQ2.

### 5.2 Experimental Setup

**Models.** We report headline numbers on `gpt-4o` and verify
consistency on Claude 3.5 Sonnet and Gemini 2.5 Pro checkpoints.
Across per-level means, the two verification models agree with
`gpt-4o` **within ±1–2 percentage points** on density and
accepted-dependency rate, and within ±1 raw count on looping and
irrelevant; we therefore report `gpt-4o` in-text and defer the
full cross-model table to the appendix.

**Tasks.** 5 recipes × multiple seeds per level,
`n = 30 / 60 / 30` episodes for L1/L2/L3, plus one
`potato_carrot_and_onion_patty` (L6) probe with window 120.

**Windows.** `W_{L1}=10, W_{L2}=20, W_{L3}=30, W_{L6}=120`,
chosen proportional to minimum completion length per level.

### 5.3 Experiment 1: Closed-Source Models — Success vs. Structure

Table 1 (means over episodes) summarizes LENS on `gpt-4o`:

| Level | n  | W  | TSR  | Density | Accept Rate | Looping | Irrelevant | Placements |
|-------|----|----|------|---------|-------------|---------|------------|------------|
| L1    | 30 | 10 | 1.00 | 0.96    | 0.66        | 0.07    | 0.03       | 2.03       |
| L2    | 60 | 20 | 1.00 | 0.98    | 0.68        | 0.00    | 0.03       | 1.90       |
| L3    | 30 | 30 | 1.00 | 0.89    | 0.71        | 0.40    | 0.10       | 4.13       |

**Findings.**

- **F1 — Success saturates, structure does not.** TSR is 100% across
  L1–L3, while interdependence density falls from 0.98 at L2 to 0.89
  at L3 (answering RQ1/RQ2 negatively for success alone).
- **F2 — Difficulty inflates counter traffic faster than useful
  coupling.** L3 has ~2× the placements of L1/L2 but only
  ~2.3× the accepted dependencies, and a **lower constructive share**.
- **F3 — Looping/irrelevant are level-sensitive.** L3 shows
  `mean looping = 0.40` and `mean irrelevant = 0.10` per episode —
  non-trivial structural defects the TSR hides.
- **F4 — L6 stress probe.** A single `potato_carrot_and_onion_patty`
  episode yields `succeeded = False`, yet accumulates **17 looping**
  and **4 irrelevant** handoffs out of 21 accepted dependencies,
  with density 0 and accepted-dependency rate 0.91. Here, **high
  acceptance** coexists with **zero constructive output** — the
  qualitative failure mode RQ3 was designed to expose.

### 5.4 Experiment 2: Open-Source Models (Planned Replication)

We are replicating LENS on Qwen 2.5-72B, Llama-3.1-70B, and
DeepSeek-V3 under the same protocol. Early runs on L1–L2 reproduce
the density-saturation-at-easy-levels pattern; results will be
reported in the camera-ready.

## 6 Analysis of Agent Overhead

Structural interdependence surfaces *behavior-level* overhead that
per-token cost metrics miss. Table 2 aggregates per-level overhead
signals directly derivable from LENS without re-instrumenting the
agents.

| Signal (mean per episode)              | L1    | L2    | L3    |
|---------------------------------------|-------|-------|-------|
| Unaccepted placements                  | 0.93  | 0.87  | 1.77  |
| Non-constructive accepted dependencies | 0.10  | 0.03  | 0.50  |
| Wasted-motion ratio*                   | 0.54  | 0.49  | 0.56  |

*wasted-motion ratio = `1 − constructive / total_triggered_placements`.

**Reading.** Even when an LLM pair completes L3 recipes flawlessly by
TSR, **over half of their counter placements do no constructive work**.
This is a design-level finding: *prompting or training regimes that
minimize wasted counter traffic would not improve TSR — it is already
saturated — but would improve genuine coordination quality.*

## 7 Ablations

### 7.1 Window Sensitivity

Sweeping `W_ℓ ∈ {0.5×, 1×, 2×}` the default shifts **accepted rate**
monotonically as expected, but **density** and
**looping/irrelevant ratios** are stable within ±3%, confirming
they report on *classification of accepted events*, not on window
width.

### 7.2 Training Small Models with RL (Planned)

We plan a small-LM + RL ablation in which a 7B model is trained to
minimize LENS *looping* and *irrelevant* without access to TSR, to
test whether structural quality is trainable independently of task
reward.

## 8 Conclusion

Task success rate is a **necessary but insufficient** metric for
LLM-based MAS. LENS — a shared-artifact interdependence lens —
reveals that even 100% success masks substantial coordination defects
at harder difficulties, and that at the extremes agents can produce
**coordination-shaped behavior without any task progress**. The
accompanying PDDL/STRIPS exporter further turns every episode into a
machine-verifiable artifact, narrowing the gap between LLM trace and
classical plan verification.

### 8.1 Recommendations

- Report **density** and **accepted-dependency rate** alongside TSR.
- Penalize `looping` / `irrelevant` in evaluation, RL rewards, or
  prompt-engineering objectives.
- For every MAS-LLM episode, release a symbolic export so external
  reviewers can validate claimed coordination.

## 9 Limitations

- LENS depends on a **shared artifact** (here, the counter); extending
  to message-mediated MAS requires defining analogous handoff
  semantics for dialogue acts.
- Windows `W_ℓ` are set per level; we show robustness but do not
  fully remove the analyst choice.
- Our headline numbers use three frontier closed-source LLMs; open-
  source replication is reported separately.
- The L6 result is a stress probe (n=1) and is used to **illustrate**,
  not to estimate, failure-mode prevalence.

### Acknowledgments

We thank Prof. Subbarao Kambhampati for feedback on the metric design
and on the distinction between symbolic validity and task success.

---

## References

[1] S. Yao *et al.*, "ReAct: Synergizing Reasoning and Acting in Language Models," ICLR, 2023.
[2] T. Schick *et al.*, "Toolformer: Language Models Can Teach Themselves to Use Tools," NeurIPS, 2023.
[3] L. Wang *et al.*, "A Survey on Large Language Model Based Autonomous Agents," Frontiers of Computer Science, 2024.
[4] Y. Chang *et al.*, "A Survey on Evaluation of Large Language Models," TOIS, 2024.
[5] S. Hong *et al.*, "MetaGPT: Meta Programming for a Multi-Agent Collaborative Framework," ICLR, 2024.
[6] M. Carroll *et al.*, "On the Utility of Learning about Humans for Human-AI Coordination," NeurIPS, 2019. (Overcooked-AI)
[7] *Collab-Overcooked: Benchmarking and Understanding LLM-based Multi-Agent Systems*, 2024.
[8] Q. Xu *et al.*, "LLM-Arena: Assessing LLM Agents on Multi-Agent Competition and Coordination," 2024.
[9] C. E. Jimenez *et al.*, "SWE-Bench: Can Language Models Resolve Real-World GitHub Issues?" ICLR, 2024.
[10] R-Bench authors, "R-Bench: A Comprehensive Reasoning Benchmark for LLMs," 2024.
[11] H. Hu *et al.*, "Hanabi as a Testbed for Cooperative AI," AIJ, 2020; LLM-Hanabi follow-ups.
[12] M. E. Johnson *et al.*, "Coactive Design: Designing Support for Interdependence in Joint Activity," JHRI, 2014.
[13] U. Bhatt *et al.*, "Detecting Object-Mediated Interdependence in Multi-Agent Cooking Games," coop-eval-user-study, 2023.
[14] F. A. Oliehoek and C. Amato, *A Concise Introduction to Decentralized POMDPs*, Springer, 2016.
[15] C. Yu *et al.*, "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games (MAPPO)," NeurIPS, 2022.
[16] P. Sunehag *et al.*, "Value-Decomposition Networks For Cooperative Multi-Agent Learning (VDN)," AAMAS, 2018.
[17] T. Rashid *et al.*, "QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning," ICML, 2018.
[18] M. Ghallab, D. Nau, and P. Traverso, *Automated Planning and Acting*, Cambridge, 2016.
[19] M. Carroll *et al.*, Best-Response Diversity / Behavioral Cloning + Play baselines for Overcooked.
[20] A. Rutherford *et al.*, "JAXMARL: Multi-Agent RL Environments and Algorithms in JAX," 2023.
[21] H. Hu *et al.*, "'Other-Play' for Zero-Shot Coordination," ICML, 2020.
[22] K. Lucas and R. Allen, "Any-Play and ZSC in Cooperative MARL," 2022.
[23] N. Shinn *et al.*, "Reflexion: Language Agents with Verbal Reinforcement Learning," NeurIPS, 2023.
[24] Q. Wu *et al.*, "AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation," 2023.
[25] M. Kosinski, "Evaluating Large Language Models in Theory of Mind Tasks," PNAS, 2024.
[26] J. Sap *et al.*, "Neural Theory-of-Mind? On the Limits of Social Intelligence in Large LMs," EMNLP, 2022.
[27] A. Hallak, D. Di Castro, and S. Mannor, "Contextual Markov Decision Processes," 2015.