# Ms. Pac-Man neuron microscope: neuron-level interpretability and steering of reward-trained RL agents

This repository applies neuron-level mechanistic interpretability, in the style of Goodfire's
["Neural Networks Are Already Clean"](https://already-clean.goodfire.com/), to deep RL agents that learned Atari
**Ms. Pac-Man purely from game reward**: no imitation learning, no human data. It asks two questions. Which exact
game fact does each alive fc neuron track? And what happens during play when a few selected units are steered?

**Links**
- **Interactive microscope.** Every alive fc neuron with its frames, label and action votes:
  https://burnycoder.github.io/pacman-reinforcement-learning-neuron-mechanistic-interpretability/
- **Paper:** [paper/paper.pdf](paper/paper.pdf). **All experiments, errata and deviations:**
  [reports/00_summary.md](reports/00_summary.md). **Preregistration:** [reports/preregistration.md](reports/preregistration.md)
  and its [addendum](reports/preregistration_addendum.md).
- **Hugging Face:**
  - collection: <!--n:hf_collection-->https://huggingface.co/collections/BurnyCoder/ms-pac-man-rl-neuron-interpretability-6ae446b6c52e7e6af4d1bd8d<!--/n-->
  - dataset with all results and unit atlases: <!--n:hf_dataset-->https://huggingface.co/datasets/BurnyCoder/mspacman-appo-neuron-atlas<!--/n-->

![The study in one image: one-job fraction vs controls, the passing conv3 patch vs its 63 null channels, and the game-score cost of every intervention](figures/summary_card.png)

**Contents:** [At a glance](#at-a-glance) · [Results at a glance](#results-at-a-glance-method-vs-baselines-and-controls) ·
[Highlights](#highlights) · [Poster](#the-study-on-one-poster) · [Architecture](#architecture) ·
[Examples](#examples-inputs-outputs-and-ground-truth) · [Results in detail](#results-in-detail) · [Method](#method) ·
[Setup and usage](#setup-and-usage) · [Features](#features) · [Technologies](#technologies) ·
[Repository layout](#repository-layout) · [To-do](#to-do) · [Glossary](#glossary) · [Related work](#related-work)

## At a glance

### In plain language
- **Labels.** Single game facts are not how this agent's neurons are organised. Many neurons are better described
  as "Ms. Pac-Man is around here, heading this way" than as "a ghost is near" (an exploratory, post-hoc finding).
  Random directions in the same layer are about equally (un)clean, and an untrained network scores *higher*, because
  its one-job units all follow the maze id (plausibly through the wall colour, which differs between mazes).
- **Steering, where it worked.** Patching one conv3 unit changed behaviour more than any of 63 other channels at the
  same spot. Removing fc 453 cut "go up toward an edible ghost", mostly in that situation and more than any of 99
  random removals.
- **Steering, where it is weaker than it first looked.** The conv3 patch is also the strongest jolt at that spot.
  It makes the agent head toward almost *every* part of the maze less often, rather than avoid the patched spot.
- **Steering, where it failed.** No intervention improved play. Every candidate raised deaths. fc 453 did not
  reduce ghosts eaten per power pill significantly.
- More: [summary of all experiments](reports/00_summary.md), with a layman explanation. Every technical term is
  defined in the [glossary](#glossary).

### For experts
- **H1 (preregistered, held-out games).** Fraction of alive fc neurons with one main job, agent minus random
  directions: agent 1111 <!--n:appo_1111:h1_diff-->0.6% [0.2%, 0.6%]<!--/n--> (H1
  <!--n:appo_1111:h1_verdict-->supported<!--/n-->, resting on <!--n:appo_1111:h1_n_clean:agent-->3 of 367<!--/n-->
  neurons), agent 2222 <!--n:appo_2222:h1_diff-->0.1% [-0.3%, 0.5%]<!--/n-->
  (<!--n:appo_2222:h1_verdict-->not supported<!--/n-->), agent 3333 <!--n:appo_3333:h1_diff-->0.0% [0.0%, 0.0%]<!--/n-->
  (<!--n:appo_3333:h1_verdict-->not supported<!--/n-->). Exploratory: place × heading explains a median out-of-sample
  R² of <!--n:appo_1111:place_heading_median-->0.20<!--/n--> per neuron, the best single feature
  <!--n:appo_1111:median_best_disc-->0.03<!--/n-->, gradient boosting on all features
  <!--n:appo_1111:median_all_disc-->0.72<!--/n-->.
- **H2 (preregistered, held-out, paired by seed, matched null units).** A single conv3 (channel, cell) set to its
  99th percentile lowers approach toward that cell's target node in all three agents and beats every one of its 63
  null channels; agent 1111: <!--n:appo_1111:c3_ch18_cell56:base-->0.424<!--/n--> →
  <!--n:appo_1111:c3_ch18_cell56:arm-->0.361<!--/n-->, Holm p <!--n:appo_1111:c3_ch18_cell56:p-->0.0002<!--/n-->.
  Post hoc, that patch is the strongest open-loop perturbation at its cell (KL rank
  <!--n:appo_1111:c3_ch18_cell56:spec_kl_rank-->1 of 64<!--/n-->) and its effect is not local (the steered cell's drop
  ranks <!--n:appo_1111:c3_ch18_cell56:spec_rank-->28 of 49<!--/n-->). fc-unit ablations pass H2 in agent 2222 only.
- **H3 (frozen selection rules on agents 2222 and 3333).** Most-repelling-patch rule:
  <!--n:h3:c3_ch18_cell56-->replicates<!--/n-->; ghost-hunting ablation rule: <!--n:h3:fc453_ablate-->does not replicate<!--/n-->.
- **Costs.** Every frozen intervention lowers the game score and raises deaths per 1,000 steps (table below).
- **Fidelity.** Observations are bit-exact against Sample Factory's gym Atari path and logits agree to
  <!--n:fid_logit-->1.1e-05<!--/n--> on CPU; training most likely used the envpool path, which was not measured.

### Motivation
- Mechanistic interpretability asks whether the internal units of a network can be read as human-understandable
  variables, and whether manipulating them changes behaviour in the predicted way.
- Goodfire argues that the neurons of trained networks are already largely interpretable: in its preliminary audits
  of Qwen3-32B, "roughly 90% of neuron poles have one main job", and it makes the same argument for vision models
  such as InceptionV1 and ConvNeXt ([Cammarata, Goodfire 2026](https://already-clean.goodfire.com/)).
- Reinforcement-learning agents trained from reward alone are a sharp test of that claim: the full environment state
  is known (for Atari, the 128-byte console RAM), so every neuron can be compared with exact ground truth, and
  behaviour can be measured causally in closed-loop play.

### Novelty
- Prior interpretability work on Ms. Pac-Man used input saliency
  ([Greydanus et al. 2018](https://arxiv.org/abs/1711.00138)), attention maps
  ([Mott et al. 2019](https://arxiv.org/abs/1906.02500)), NMF concepts
  ([Bekkemoen & Langseth 2025](https://mlanthology.org/mlj/2025/bekkemoen2025mlj-interpretable/)) and a sparse
  autoencoder without interventions
  ([DuPlessie 2024](https://math.mit.edu/research/highschool/primes/materials/2024/DuPlessie.pdf)). Single-channel
  steering of RL agents has been shown for a Procgen maze agent ([Mini et al. 2023](https://arxiv.org/abs/2310.08043))
  and channel- or probe-level steering for Sokoban planning agents
  ([Taufeeque et al. 2024](https://arxiv.org/abs/2407.15421), [Bush et al. 2025](https://arxiv.org/abs/2504.01871),
  [Taufeeque et al. 2025](https://arxiv.org/abs/2506.10138)). To our knowledge, no published work has steered
  individual neurons of a reward-trained Ms. Pac-Man agent.
- Contributions:
  1. a dependency-light re-implementation of the public Sample Factory Ms. Pac-Man agents with a golden fidelity test;
  2. RAM ground truth for Ms. Pac-Man, including a pixel validation of the frightened-mode registers (found
     independently here; [jev_deep_rl](https://github.com/taodav/jev_deep_rl) documented them first) and a maze
     lattice graph;
  3. a preregistered Goodfire-style audit of every alive fc neuron against three controls (H1);
  4. preregistered causal steering tests with matched null units on held-out games (H2), with replication rules for
     two more agents (H3).

### How it works
- **Models.** Pretrained [Sample Factory](https://github.com/alex-petrenko/sample-factory) APPO agents
  ([Petrenko et al. 2020](https://arxiv.org/abs/2006.11751)):
  [seed 1111](https://huggingface.co/edbeeching/atari_2B_atari_mspacman_1111),
  [2222](https://huggingface.co/edbeeching/atari_2B_atari_mspacman_2222) and
  [3333](https://huggingface.co/edbeeching/atari_2B_atari_mspacman_3333), each trained for 2B emulator frames
  (about 500M agent steps at frameskip 4; `train_for_env_steps` with `summaries_use_frameskip` in their `cfg.json`).
- **Rebuild.** A plain-PyTorch rebuild of the network and of Sample Factory's gym Atari wrapper chain, checked
  against a golden trajectory from real Sample Factory 2.0.3: observations are bit-exact, and logits agree to
  <!--n:fid_logit-->1.1e-05<!--/n--> on CPU. On the GPU used for data collection (cuDNN TF32 convolutions, PyTorch's
  default) they agree only to <!--n:fid_logit_gpu-->4.5e-02<!--/n-->. Training itself most likely ran through Sample
  Factory's envpool path, whose grayscale/max-pool order differs slightly; that input difference was not measured
  ([erratum 17](reports/00_summary.md#errata-from-the-independent-fact-check-2026-11-04)).
- **Ground truth.** Decoded from the Atari console RAM:
  - positions, pellets and power pills, using [OCAtari](https://github.com/k4ntz/OC_Atari) and
    [AtariARI](https://github.com/mila-iqia/atari-representation-learning) addresses;
  - edible ghosts, from bit 7 of `ram[1+i]` and `ram[116]`. We identified these independently from pixels; they
    were already documented in [jev_deep_rl](https://github.com/taodav/jev_deep_rl) (Sep 2026);
  - maze distances on a lattice graph extracted from the screen.
- **Audit.** Every alive fc neuron is labelled Goodfire-style: positive and negative poles, top frames, a "one main
  job" score, and its direct vote on actions. The fraction of one-job neurons is compared with random directions,
  random unit mixtures and an untrained network.
- **Steering.** Causal tests in closed-loop play. Steered and baseline games are paired by seed and compared with
  matched null units: 99 random alive fc units for fc candidates, and the 63 other channels at the same cell for
  conv3 candidates. Hypotheses, metrics and falsification criteria were
  [preregistered](reports/preregistration.md) before any neuron-activation data, and the steering candidates were
  [frozen](reports/preregistration_addendum.md) before any held-out game.

**Features and technologies** in one line: a Sample-Factory-free PyTorch rebuild of the agents, RAM ground truth, a
controlled neuron audit, closed-loop steering with matched nulls, a preregistration lock, one-command report
regeneration and an interactive microscope; built on PyTorch, Gymnasium/ALE, scikit-learn and uv
([Features](#features), [Technologies](#technologies)).

## Results at a glance: method vs baselines and controls

All rows are confirmatory tests on held-out games (seeds 10000–10099) unless marked. The **method** is the trained
agent's own units (H1) or a frozen steering intervention (H2); the **baselines and controls** are random directions,
non-negative unit mixtures and an untrained network (H1), and the unsteered game with the same seed plus matched null
units given the same intervention (H2).

**H1: fraction of units with one main job** (higher would mean cleaner neurons):

| agent | trained agent (method) | random directions (preregistered control) | non-negative unit mixtures | untrained network | H1 | in plain words |
|---|---|---|---|---|---|---|
| appo_1111 | <!--n:appo_1111:h1_agent-->0.8%<!--/n--> | <!--n:appo_1111:h1_random_dirs-->0.2%<!--/n--> | <!--n:appo_1111:h1_nonneg_mix-->1.4%<!--/n--> | <!--n:appo_1111:h1_untrained-->9.4%<!--/n--> | <!--n:appo_1111:h1_verdict-->supported<!--/n--> | slightly above random directions, below mixtures and far below the untrained network |
| appo_2222 | <!--n:appo_2222:h1_agent-->1.1%<!--/n--> | <!--n:appo_2222:h1_random_dirs-->1.0%<!--/n--> | <!--n:appo_2222:h1_nonneg_mix-->1.4%<!--/n--> | <!--n:appo_2222:h1_untrained-->10.2%<!--/n--> | <!--n:appo_2222:h1_verdict-->not supported<!--/n--> | no better than random directions |
| appo_3333 | <!--n:appo_3333:h1_agent-->0.0%<!--/n--> | <!--n:appo_3333:h1_random_dirs-->0.0%<!--/n--> | <!--n:appo_3333:h1_nonneg_mix-->0.0%<!--/n--> | <!--n:appo_3333:h1_untrained-->10.4%<!--/n--> | <!--n:appo_3333:h1_verdict-->not supported<!--/n--> | no one-job units in the agent or its trained-layer controls |

**H2: steering** (Δ = steered − baseline on the same seeds; "nulls as strong" counts null units whose effect is at
least as large in the predicted direction; game score and deaths are off-target costs):

| agent | intervention (method) | preregistered metric, predicted direction | baseline → steered | Δ [95% CI] | nulls as strong | Holm p | H2 | game score Δ [95% CI] | deaths per 1,000 steps Δ [95% CI] | in plain words |
|---|---|---|---|---|---|---|---|---|---|---|
| appo_1111 | fc 453 zero-ablated | ghosts eaten per power pill, ↓ | <!--n:appo_1111:fc453_ablate:base-->0.294<!--/n--> → <!--n:appo_1111:fc453_ablate:arm-->0.228<!--/n--> | <!--n:appo_1111:fc453_ablate:delta-->-0.066 [-0.192, 0.101]<!--/n--> | <!--n:appo_1111:fc453_ablate:null_ge-->0<!--/n--> of <!--n:appo_1111:fc453_ablate:null_n-->99<!--/n--> | <!--n:appo_1111:fc453_ablate:p-->0.2280<!--/n--> | <!--n:appo_1111:fc453_ablate:pass-->fails<!--/n--> | <!--n:appo_1111:fc453_ablate:return-->-1619 [-2194, -1056]<!--/n--> | <!--n:appo_1111:fc453_ablate:deaths_per_1k-->1.1 [0.7, 1.5]<!--/n--> | metric fell more than with any null ablation, but the CI includes 0: fails |
| appo_1111 | conv3 ch 18 at cell (5,6) set to p99 | approach toward the cell's target node, ↓ | <!--n:appo_1111:c3_ch18_cell56:base-->0.424<!--/n--> → <!--n:appo_1111:c3_ch18_cell56:arm-->0.361<!--/n--> | <!--n:appo_1111:c3_ch18_cell56:delta-->-0.063 [-0.077, -0.050]<!--/n--> | <!--n:appo_1111:c3_ch18_cell56:null_ge-->0<!--/n--> of <!--n:appo_1111:c3_ch18_cell56:null_n-->63<!--/n--> | <!--n:appo_1111:c3_ch18_cell56:p-->0.0002<!--/n--> | <!--n:appo_1111:c3_ch18_cell56:pass-->passes<!--/n--> | <!--n:appo_1111:c3_ch18_cell56:return-->-2490 [-2990, -2005]<!--/n--> | <!--n:appo_1111:c3_ch18_cell56:deaths_per_1k-->4.2 [3.3, 5.1]<!--/n--> | beat the baseline and all 63 null channels: passes |
| appo_2222 | fc 379 zero-ablated | ghosts eaten per power pill, ↓ | <!--n:appo_2222:fc379_ablate:base-->0.463<!--/n--> → <!--n:appo_2222:fc379_ablate:arm-->0.362<!--/n--> | <!--n:appo_2222:fc379_ablate:delta-->-0.101 [-0.167, -0.036]<!--/n--> | <!--n:appo_2222:fc379_ablate:null_ge-->0<!--/n--> of <!--n:appo_2222:fc379_ablate:null_n-->99<!--/n--> | <!--n:appo_2222:fc379_ablate:p-->0.0025<!--/n--> | <!--n:appo_2222:fc379_ablate:pass-->passes<!--/n--> | <!--n:appo_2222:fc379_ablate:return-->-2513 [-3180, -1897]<!--/n--> | <!--n:appo_2222:fc379_ablate:deaths_per_1k-->1.1 [0.9, 1.4]<!--/n--> | beat the baseline and all 99 null ablations: passes |
| appo_2222 | conv3 ch 3 at cell (0,0) set to p99 | approach toward the cell's target node, ↓ | <!--n:appo_2222:c3_ch3_cell00:base-->0.430<!--/n--> → <!--n:appo_2222:c3_ch3_cell00:arm-->0.396<!--/n--> | <!--n:appo_2222:c3_ch3_cell00:delta-->-0.034 [-0.043, -0.026]<!--/n--> | <!--n:appo_2222:c3_ch3_cell00:null_ge-->0<!--/n--> of <!--n:appo_2222:c3_ch3_cell00:null_n-->63<!--/n--> | <!--n:appo_2222:c3_ch3_cell00:p-->0.0002<!--/n--> | <!--n:appo_2222:c3_ch3_cell00:pass-->passes<!--/n--> | <!--n:appo_2222:c3_ch3_cell00:return-->-3364 [-4007, -2774]<!--/n--> | <!--n:appo_2222:c3_ch3_cell00:deaths_per_1k-->3.5 [3.0, 4.1]<!--/n--> | beat the baseline and all 63 null channels: passes |
| appo_3333 | fc 351 zero-ablated | ghosts eaten per power pill, ↓ | <!--n:appo_3333:fc351_ablate:base-->0.660<!--/n--> → <!--n:appo_3333:fc351_ablate:arm-->0.850<!--/n--> | <!--n:appo_3333:fc351_ablate:delta-->0.190 [0.071, 0.301]<!--/n--> | <!--n:appo_3333:fc351_ablate:null_ge-->99<!--/n--> of <!--n:appo_3333:fc351_ablate:null_n-->99<!--/n--> | <!--n:appo_3333:fc351_ablate:p-->0.9992<!--/n--> | <!--n:appo_3333:fc351_ablate:pass-->fails<!--/n--> | <!--n:appo_3333:fc351_ablate:return-->-2700 [-3373, -2050]<!--/n--> | <!--n:appo_3333:fc351_ablate:deaths_per_1k-->1.9 [1.3, 2.4]<!--/n--> | metric rose, opposite to the prediction: fails |
| appo_3333 | conv3 ch 46 at cell (5,6) set to p99 | approach toward the cell's target node, ↓ | <!--n:appo_3333:c3_ch46_cell56:base-->0.440<!--/n--> → <!--n:appo_3333:c3_ch46_cell56:arm-->0.224<!--/n--> | <!--n:appo_3333:c3_ch46_cell56:delta-->-0.216 [-0.232, -0.200]<!--/n--> | <!--n:appo_3333:c3_ch46_cell56:null_ge-->0<!--/n--> of <!--n:appo_3333:c3_ch46_cell56:null_n-->63<!--/n--> | <!--n:appo_3333:c3_ch46_cell56:p-->0.0002<!--/n--> | <!--n:appo_3333:c3_ch46_cell56:pass-->passes<!--/n--> | <!--n:appo_3333:c3_ch46_cell56:return-->-4486 [-5151, -3858]<!--/n--> | <!--n:appo_3333:c3_ch46_cell56:deaths_per_1k-->15.4 [14.1, 16.7]<!--/n--> | beat the baseline and all 63 null channels: passes |

H2 per agent (at least one candidate passes): 1111 <!--n:appo_1111:h2_verdict-->supported<!--/n-->, 2222
<!--n:appo_2222:h2_verdict-->supported<!--/n-->, 3333 <!--n:appo_3333:h2_verdict-->supported<!--/n-->. H3 replication
(frozen rules, agents 2222 and 3333): most-repelling-patch rule <!--n:h3:c3_ch18_cell56-->replicates<!--/n-->,
ghost-hunting ablation rule <!--n:h3:fc453_ablate-->does not replicate<!--/n-->. The positive control (agent 1111, fc 188
clamped) is in the [steering table](#steering-h2-held-out-games-candidates-vs-matched-null-units-positive-control).

**Where the method is better, worse or the same, in plain words**
- **Better than its controls:** each conv3 patch moved its metric more than every one of its 63 null channels, in all
  three agents. fc 379 (agent 2222) beat all 99 random fc ablations and the baseline.
- **Same as its controls:** the trained agent's neurons have one main job about as rarely as random directions in
  the same layer (H1).
- **Worse than the controls or the baseline:** the untrained network has *more* one-job units than every trained
  agent. Every intervention lowered the game score and raised deaths. fc 351 (agent 3333) moved its metric in the
  opposite direction to the prediction.
- **Caveat on "better":** the conv3 patches are also the strongest perturbations at their cells, so beating weaker null
  channels does not show that the effect is specific to that channel's content ([Highlights](#highlights)).

![Game score of the unsteered baseline vs each frozen intervention, all three agents, with paired 95% CIs](figures/returns_all_agents.png)

| agent 1111 | agent 2222 | agent 3333 |
|---|---|---|
| <img src="figures/clean_fraction_appo_1111.png" alt="one-job fraction, agent 1111" width="300"> | <img src="figures/clean_fraction_appo_2222.png" alt="one-job fraction, agent 2222" width="300"> | <img src="figures/clean_fraction_appo_3333.png" alt="one-job fraction, agent 3333" width="300"> |

## Highlights

**Steering: one conv3 unit passes the preregistered test, but it disrupts navigation broadly; it does not create a
local "no-go zone"** (agent 1111, confirmatory, held-out games). *Mixed: positive preregistered result, negative
post-hoc specificity.*
- **Intervention.** Setting a *single* conv3 unit (channel 18 at one 7×7 position) to its 99th-percentile
  activation.
- **Preregistered effect.** The agent moves toward that cell's target node less often. Approach rate
  <!--n:appo_1111:c3_ch18_cell56:base-->0.424<!--/n--> → <!--n:appo_1111:c3_ch18_cell56:arm-->0.361<!--/n-->,
  Holm p <!--n:appo_1111:c3_ch18_cell56:p-->0.0002<!--/n--> (the floor of the 10,000-permutation test, 1/10,001, after Holm over 2 tests). The
  effect is larger than that of every one of the <!--n:appo_1111:c3_ch18_cell56:null_n-->63<!--/n--> other channels
  set at the same position, each to its own 99th percentile. The preregistered steering hypothesis (H2) is therefore
  **supported**.
- **But the effect is not local** (post-hoc checks on the same games, [reports/04_steering.md](reports/04_steering.md)):
  - approach falls toward almost every part of the maze: the steered cell's drop ranks
    <!--n:appo_1111:c3_ch18_cell56:spec_rank-->28 of 49<!--/n--> among all 49 cell targets;
  - the agent leaves the <!--n:appo_1111:c3_ch18_cell56:spec_vacated-->bottom-left<!--/n-->
    (<!--n:appo_1111:c3_ch18_cell56:spec_region:bottom-left-->0.264 → 0.182<!--/n--> of its time), not the steered
    bottom-right (<!--n:appo_1111:c3_ch18_cell56:spec_region:bottom-right-->0.268 → 0.254<!--/n-->);
  - it is the strongest perturbation at that cell (open-loop KL rank
    <!--n:appo_1111:c3_ch18_cell56:spec_kl_rank-->1 of 64<!--/n-->), so the 63 null channels are weaker perturbations,
    not a strength-matched control.
- **Side effects.** Overall play gets worse: deaths per 1,000 steps Δ
  <!--n:appo_1111:c3_ch18_cell56:deaths_per_1k-->4.2 [3.3, 5.1]<!--/n-->, pellets per 1,000 steps Δ
  <!--n:appo_1111:c3_ch18_cell56:pellets_per_1k-->-12.2 [-20.8, -3.8]<!--/n-->. The agent dithers: action-change rate
  <!--n:appo_1111:c3_ch18_cell56:spec_change-->0.483 → 0.565<!--/n-->.

![baseline (left) vs conv3 channel 18 patched at the outlined cell (right)](figures/video_appo_1111_c3_ch18_cell56.gif)

![post-hoc specificity: Δ approach toward every conv3 cell's target node](figures/specificity_appo_1111_c3_ch18_cell56.png)

**Removing one fc neuron reduces a specific ghost-chasing move** (agent 1111). *Mixed: context-specific secondary
effect, failed preregistered metric.*
- **Effect.** Zero-ablating fc neuron 453, which votes for UP, reduces "move up when the nearest edible ghost is
  up" from
  <!--n:appo_1111:fc453_ablate:sec-->0.505 → 0.315 (Δ -0.190 [-0.209, -0.171])<!--/n--> (secondary metric).
  Post hoc, the drop is concentrated in that context: <!--n:appo_1111:fc453_ablate:spec_ctx:frightened_elsewhere_open-->Δ -0.028 [-0.044, -0.013]<!--/n-->
  in other frightened states with up open, <!--n:appo_1111:fc453_ablate:spec_ctx:normal_open-->Δ 0.030 [0.012, 0.049]<!--/n--> in
  normal mode. <!--n:appo_1111:fc453_ablate:spec_sec_null-->0 of 99<!--/n--> random fc ablations reduce it as much.
- **Preregistered outcome.** Ghosts eaten per power pill drops only
  <!--n:appo_1111:fc453_ablate:base-->0.294<!--/n--> → <!--n:appo_1111:fc453_ablate:arm-->0.228<!--/n-->. That is
  not significant, so this candidate **fails** H2. Its effect (Δ
  <!--n:appo_1111:fc453_ablate:delta4-->-0.0659<!--/n-->) is larger than that of all
  <!--n:appo_1111:fc453_ablate:null_n-->99<!--/n--> random fc ablations tested, though the strongest null is
  nearly as large (Δ <!--n:appo_1111:fc453_ablate:null_best-->-0.0652<!--/n-->).
- **Caveat on the label.** Its best *direction* feature, "nearest edible ghost is up", does not survive confound
  control (stratified AUROC <!--n:appo_1111:fc453_ablate:auroc:dir_edible_up-->0.59<!--/n-->); its best feature
  overall is pellets left. It is active mostly in frightened mode
  (<!--n:appo_1111:fc453_ablate:fright_active-->88.8%<!--/n--> of its active steps vs
  <!--n:appo_1111:fc453_ablate:fright_base-->40.3%<!--/n--> of all steps). Its occlusion map peaks where Ms. Pac-Man
  is: she is within 12 px of the peak in
  <!--n:appo_1111:fc453_ablate:near_peak-->80.0% of its 50 top states<!--/n-->. The effect goes through its UP vote,
  applied where the unit fires. It fires mainly where chasing an edible ghost upward is at stake, but no single
  "ghost is up" variable captures that cleanly.

**"Already clean"? Not for this agent** (negative result).
- Fraction of alive fc neurons with one main job on held-out games, agent 1111:
  - agent <!--n:appo_1111:h1_agent-->0.8%<!--/n-->
  - random directions <!--n:appo_1111:h1_random_dirs-->0.2%<!--/n-->
  - untrained network <!--n:appo_1111:h1_untrained-->9.4%<!--/n-->
- The preregistered difference test is technically <!--n:appo_1111:h1_verdict-->supported<!--/n--> for agent
  1111 but trivially small, and it reverses at a looser threshold. For agents 2222 and 3333 it is
  <!--n:appo_2222:h1_verdict-->not supported<!--/n--> and <!--n:appo_3333:h1_verdict-->not supported<!--/n-->.
  The 1111 pass rests on <!--n:appo_1111:h1_n_clean:agent-->3 of 367<!--/n--> neurons vs
  <!--n:appo_1111:h1_n_clean:random_dirs-->1 of 512<!--/n--> random directions. Against the secondary controls the
  agent is *less* clean: agent minus non-negative unit mixtures
  <!--n:appo_1111:h1_diff_nonneg_mix-->-0.5% [-0.9%, -0.4%]<!--/n-->, agent minus untrained network
  <!--n:appo_1111:h1_diff_untrained-->-8.6% [-10.8%, -4.4%]<!--/n-->. Every "one-job" unit follows one slow global
  variable (discovery split-half): untrained network <!--n:appo_1111:clean_feat:untrained-->maze for 53 of 53<!--/n-->,
  agent <!--n:appo_1111:clean_feat:agent-->n_pellets for 3 of 3<!--/n-->. So "one job" against this dictionary is a
  weak proxy for meaningful selectivity.
- Exploratory (discovery split-half, out-of-sample): a lookup table over Ms. Pac-Man's lattice node × heading (up to
  1,008 bins) gives a median R² of <!--n:appo_1111:place_heading_median-->0.20<!--/n--> per neuron. The best of the
  40 single features (≤ 20 bins each) gives <!--n:appo_1111:median_best_disc-->0.03<!--/n-->. Position, a joint
  x × y variable, does most of this; heading adds the rest. Gradient boosting on all features reaches
  <!--n:appo_1111:median_all_disc-->0.72<!--/n-->, so most neurons are well explained by game state, just not by
  one variable.

**Replication (H3).** Frozen selection rules were applied to independently trained agents 2222 and 3333. *Mixed: one
rule replicates, one does not.*
- most-repelling-patch rule: <!--n:h3:c3_ch18_cell56-->replicates<!--/n--> as preregistered. Post hoc, in all three
  agents the rule picked the strongest patch at its cell. The agent clearly leaves the steered region only in agent 3333
  (right third of the maze <!--n:appo_3333:c3_ch46_cell56:spec_region:right_third-->0.336 → 0.049<!--/n-->). Agent
  2222 leaves the whole top half, which contains its steered cell;
- ghost-hunting ablation rule: <!--n:h3:fc453_ablate-->does not replicate<!--/n--> (exploratory: fc 453 already
  failed H2, and the preregistration defines H3 only for candidates that pass).

See [reports/05_replication.md](reports/05_replication.md).

![agent 3333: conv3 channel 46 patched at the outlined cell; here the agent does avoid that region](figures/video_appo_3333_c3_ch46_cell56.gif)

## The study on one poster

The whole study on one landscape poster, at the 140 cm × 90 cm aspect of a NeurIPS 2026 main-conference poster
([poster instructions](https://neurips.cc/Conferences/2026/PosterInstructions)). The `report` phase rebuilds it from
`results/`.

![Conference poster of the study](figures/poster.png)

## Architecture

**The agent and the study around it.** Layer shapes are read from the model, not typed by hand. Orange marks the two
sites where the study intervenes.

![Architecture: Atari emulator → 4×84×84 observation → conv1-3 → fc 512 → policy and value; RAM ground truth feeds the audit; interventions on conv3 cells and fc units feed paired steering games](figures/architecture.png)

**The same as a graph** (model, ground truth and analyses):
```mermaid
flowchart LR
  A[Atari Ms. Pac-Man<br/>ALE, sticky actions 0.25] -->|RGB 210x160| B[Wrappers: noop, max-skip 4,<br/>episodic life, 84x84 gray, stack 4]
  B --> C[conv1 32@8x8 s4] --> D[conv2 64@4x4 s2] --> E[conv3 64@3x3 s1<br/>64 channels x 7x7]
  E --> F[fc 512 ReLU<br/>neurons audited]
  F --> G[policy logits 9]
  F --> H[value]
  A -->|RAM 128 bytes| I[Ground truth: ghosts, edible,<br/>pellets, maze BFS graph]
  I --> J[Audit: R2 single vs all features,<br/>controls, poles, top frames]
  F --> J
  E --> K[Interventions: ablate, clamp,<br/>single-cell patch]
  F --> K
  K --> L[Closed-loop play, paired seeds,<br/>matched null units]
```

**The code as a graph** (modules in `src/pacneuron/`, the files they write, and where the numbers end up):
```mermaid
flowchart LR
  P[pipeline.py<br/>--phase name --seed] --> CO[collect-discovery /<br/>collect-heldout]
  LOCK[prereg.py<br/>preregistration lock] -. guards held-out phases .-> CO
  CO --> PLAY[env.py, worker.py, rollout.py<br/>parallel games]
  PLAY --> MOD[model.py<br/>agent + interventions]
  PLAY --> ROLL[(DATA_DIR/rollouts<br/>RAM, actions, logits,<br/>conv3 and fc activations)]
  ROLL --> GT[ram.py, maze.py, features.py<br/>ground truth]
  GT --> AN[audit.py, screen.py, stats.py<br/>audit, screen, h1]
  ROLL --> AN
  AN --> ST[steer.py, metrics.py<br/>pilot, confirm, specificity, aa-control]
  ST --> PLAY
  AN --> RES[(results/*.json)]
  ST --> RES
  RES --> REP[report.py + viz.py<br/>report phase]
  REP --> DOCS[README, reports, paper.md, docs,<br/>figures/*.png]
  ROLL --> VID[render.py + viz.py<br/>videos phase] --> GIF[figures/*.gif, *.mp4,<br/>io_example PNGs]
  RES --> EXP[export.py<br/>site phase] --> SITE[site/ on GitHub Pages]
  RES --> HFP[hf_publish.py<br/>publish-hf phase] --> HF[Hugging Face dataset]
  DOCS --> BP[scripts/build_paper.py] --> PDF[paper/paper.pdf]
```

## Examples: inputs, outputs and ground truth

**One concrete input → output, compared with RAM ground truth** (agent 1111, held-out game 10000, step 250, chosen
before looking). Panel (a) is the screen with the RAM-decoded positions; (b) is the stacked 4×84×84 grayscale input the
network actually receives; (c) is the network's output, the probability of each of the 9 actions, for the unsteered
network and for each frozen intervention applied to the *same* input. At this step every arm puts almost all
probability on the action the agent took; the interventions only shift the unlikely actions (log scale). Their effects
show up as rates over many steps, not as single flipped decisions. Same figure for
[agent 2222](figures/io_example_appo_2222.png) and [agent 3333](figures/io_example_appo_3333.png).

![Input-output example: screen with RAM ground truth, network input frames, action probabilities with and without each intervention](figures/io_example_appo_1111.png)

**What the two agent-1111 candidates look at** (occlusion maps: how much the unit's activation drops when a patch of
the input is greyed out, averaged over its 50 top states):

| fc 453 (ablation candidate) | conv3 channel 18 at cell (5,6) (patch candidate) |
|---|---|
| <img src="figures/occlusion_appo_1111_fc453_ablate.png" alt="occlusion map of fc 453" width="380"> | <img src="figures/occlusion_appo_1111_c3_ch18_cell56.png" alt="occlusion map of conv3 channel 18" width="380"> |

**Expected vs observed: is there a "no-go zone"?** If the conv3 patch created a local no-go zone, the agent would stop
visiting the outlined cell while the rest of the maze stayed the same. Instead, occupancy shifts across the whole maze,
and the most vacated region is the bottom-left, not the outlined bottom-right cell (the specificity map in the
[Highlights](#highlights) shows the same for approach rates).

![where the agent goes with and without the patch](figures/occupancy_appo_1111_c3_ch18_cell56.png)

**Videos: method, ablation and controls** (baseline on the left, intervention on the right, same game seed; the
outlined square is the patched conv3 cell). The two steering videos shown above, agent 1111's conv3 patch and agent
3333's, are not repeated here.

| fc 453 zero-ablated (ablation candidate, agent 1111) | median null channel for the conv3 patch (control, agent 1111) | fc 188 clamped (positive control, agent 1111) |
|---|---|---|
| <img src="figures/video_appo_1111_fc453_ablate.gif" alt="fc 453 ablation video" width="300"> | <img src="figures/video_appo_1111_c3_ch18_cell56_null_median.gif" alt="median null channel video" width="300"> | <img src="figures/video_appo_1111_fc188_clamp.gif" alt="positive control video" width="300"> |

The median null unit is the null whose primary effect is the median of its null distribution, a fixed rule chosen
before the videos were rendered. The GIFs show every third step; all videos as MP4 (500 steps each, 15 fps):
- agent 1111: [conv3 ch 18 patch](figures/video_appo_1111_c3_ch18_cell56.mp4),
  [its median null](figures/video_appo_1111_c3_ch18_cell56_null_median.mp4),
  [fc 453 ablation](figures/video_appo_1111_fc453_ablate.mp4),
  [its median null](figures/video_appo_1111_fc453_ablate_null_median.mp4),
  [fc 188 positive control](figures/video_appo_1111_fc188_clamp.mp4);
- agent 2222: [conv3 ch 3 patch](figures/video_appo_2222_c3_ch3_cell00.mp4),
  [its median null](figures/video_appo_2222_c3_ch3_cell00_null_median.mp4),
  [fc 379 ablation](figures/video_appo_2222_fc379_ablate.mp4),
  [its median null](figures/video_appo_2222_fc379_ablate_null_median.mp4);
- agent 3333: [conv3 ch 46 patch](figures/video_appo_3333_c3_ch46_cell56.mp4),
  [its median null](figures/video_appo_3333_c3_ch46_cell56_null_median.mp4),
  [fc 351 ablation](figures/video_appo_3333_fc351_ablate.mp4),
  [its median null](figures/video_appo_3333_fc351_ablate_null_median.mp4).

**Every neuron, interactively:** the [microscope](https://burnycoder.github.io/pacman-reinforcement-learning-neuron-mechanistic-interpretability/)
shows each alive fc neuron's top and bottom frames, its label against the RAM features and its action votes.

## Results in detail

### Models
<!-- BEGIN:models -->
| agent | architecture | params | algorithm and objective | training data | discovery games (sticky p=0.25) | mean score ± SD | model-card score (episodes and settings not stated) |
|---|---|---|---|---|---|---|---|
| [appo_1111](https://huggingface.co/edbeeching/atari_2B_atari_mspacman_1111) | Nature-CNN (SF convnet_atari): conv 32/64/64 -> fc 512 (ReLU) -> linear policy (9) + value | 1,689,258 | APPO (Sample Factory 2.0), maximise clipped game reward, gamma 0.99, no imitation | 2B emulator frames (≈500M agent steps at frameskip 4; cfg.json train_for_env_steps with summaries_use_frameskip) of Ms. Pac-Man play, most likely via envpool MsPacman-v5 (erratum 17) | 100 | 4082 ± 2032 | 6288 ± 1955 |
| [appo_2222](https://huggingface.co/edbeeching/atari_2B_atari_mspacman_2222) | Nature-CNN (SF convnet_atari): conv 32/64/64 -> fc 512 (ReLU) -> linear policy (9) + value | 1,689,258 | APPO (Sample Factory 2.0), maximise clipped game reward, gamma 0.99, no imitation | 2B emulator frames (≈500M agent steps at frameskip 4; cfg.json train_for_env_steps with summaries_use_frameskip) of Ms. Pac-Man play, most likely via envpool MsPacman-v5 (erratum 17) | 100 | 5161 ± 2056 | 9056 ± 2544 |
| [appo_3333](https://huggingface.co/edbeeching/atari_2B_atari_mspacman_3333) | Nature-CNN (SF convnet_atari): conv 32/64/64 -> fc 512 (ReLU) -> linear policy (9) + value | 1,689,258 | APPO (Sample Factory 2.0), maximise clipped game reward, gamma 0.99, no imitation | 2B emulator frames (≈500M agent steps at frameskip 4; cfg.json train_for_env_steps with summaries_use_frameskip) of Ms. Pac-Man play, most likely via envpool MsPacman-v5 (erratum 17) | 100 | 5056 ± 2358 | 6808 ± 1183 |
<!-- END:models -->

### Is each neuron "one job"? (H1; held-out games; method vs controls)
<!-- BEGIN:h1_appo_1111 -->
| unit set (held-out, confirmatory) | units | one-job fraction [95% CI] | median R²_all | median best single R² |
|---|---|---|---|---|
| trained agent (fc units) | 367 | 0.8% [0.8%, 0.8%] | 0.708 | 0.031 |
| random directions (control a) | 512 | 0.2% [0.2%, 0.6%] | 0.719 | 0.185 |
| non-negative unit mixtures (control b) | 512 | 1.4% [1.2%, 1.8%] | 0.720 | 0.053 |
| untrained network (control c) | 499 | 9.4% [5.2%, 11.6%] | 0.537 | 0.096 |

H1 test (agent minus random directions): 0.6% [0.2%, 0.6%]; H1 supported. One-job units: agent 3 of 367, random directions 1 of 512. Secondary controls (not part of the verdict): agent minus non-negative mixtures -0.5% [-0.9%, -0.4%]; agent minus untrained network -8.6% [-10.8%, -4.4%].
<!-- END:h1_appo_1111 -->

![one-job fraction](figures/clean_fraction_appo_1111.png)

Each unit's R² from all features (x) against its best single feature (y); one-job units sit in the upper-right
wedge. The trained agent's units are mostly well explained by all features together but by no single one:

![R² from all features vs best single feature, trained agent vs random directions](figures/r2_scatter_appo_1111.png)

### Steering (H2; held-out games; candidates vs matched null units; positive control)
<!-- BEGIN:steer_appo_1111 -->
| intervention | primary metric (predicted sign) | baseline → steered | Δ [95% CI] | Holm p | above null 95th pct? | H2 |
|---|---|---|---|---|---|---|
| fc neuron 453 zero-ablated | ghosts_per_pill (−) | 0.294 → 0.228 | -0.066 [-0.192, 0.101] | 0.2280 | yes (null q95 0.013) | fail |
| conv3 channel 18 set to its p99 at cell (5,6) | approach (−) | 0.424 → 0.361 | -0.063 [-0.077, -0.050] | 0.0002 | yes (null q95 0.013) | pass |
| fc neuron 188 clamped to its p99 (constant logit bias, DLA UP -0.70) (positive control) | action_given_trigger (−) | 0.395 → 0.305 | -0.090 [-0.102, -0.079] | – | – | – |

p = 0.0001 is the smallest attainable value of the 10,000-permutation sign-flip test (1/10,001); 0.0002 is that floor after Holm over 2 tests, so it means p ≤ that value. The positive control's frozen label says "constant logit bias": clamping unit n to v shifts the logits by (v − h_n(s))·W_π[:, n], which is constant only on steps where the unit is inactive (fc 188: active on 2.1% of in-control discovery steps).
<!-- END:steer_appo_1111 -->

Off-target effects (ablation and steering damage):
<!-- BEGIN:offtarget_appo_1111 -->
| intervention | off-target metric | Δ [95% CI] | two-sided p | BH q |
|---|---|---|---|---|
| fc neuron 453 zero-ablated | return | -1619 [-2194, -1056] | 0.0001 | 0.0001 |
| fc neuron 453 zero-ablated | deaths_per_1k | 1.14 [0.75, 1.52] | 0.0001 | 0.0001 |
| fc neuron 453 zero-ablated | pellets_per_1k | -9.23 [-17.68, -0.84] | 0.0416 | 0.0468 |
| fc neuron 453 zero-ablated | in_control | -469 [-633, -304] | 0.0001 | 0.0001 |
| conv3 channel 18 set to its p99 at cell (5,6) | return | -2490 [-2990, -2005] | 0.0001 | 0.0001 |
| conv3 channel 18 set to its p99 at cell (5,6) | deaths_per_1k | 4.17 [3.27, 5.14] | 0.0001 | 0.0001 |
| conv3 channel 18 set to its p99 at cell (5,6) | pellets_per_1k | -12.16 [-20.78, -3.83] | 0.0071 | 0.0091 |
| conv3 channel 18 set to its p99 at cell (5,6) | ghosts_per_pill | -0.05 [-0.18, 0.09] | 0.5156 | 0.5156 |
| conv3 channel 18 set to its p99 at cell (5,6) | in_control | -788 [-944, -633] | 0.0001 | 0.0001 |

p = 0.0001 is the smallest attainable value of the 10,000-permutation sign-flip test (1/10,001), so it means p ≤ that value.
<!-- END:offtarget_appo_1111 -->

![fc453 vs null](figures/steer_appo_1111_fc453_ablate.png)

Post-hoc specificity checks (exploratory, added by an independent audit; same held-out games):
<!-- BEGIN:specificity_appo_1111 -->
| conv3 candidate (post hoc) | Δ approach, steered cell (rank of 49, 1 = largest drop) | median Δ over all 49 cells | time within 3 steps of target (rank of 49) | occupancy of the steered cell's quadrant | most vacated quadrant |
|---|---|---|---|---|---|
| conv3 channel 18 set to its p99 at cell (5,6) | -0.063 (28) | -0.068 | 0.062 → 0.057, -9% (20) | bottom-right: 0.268 → 0.254 (Δ -0.014 [-0.037, 0.010]) | bottom-left: 0.264 → 0.182 (Δ -0.082 [-0.110, -0.056]) |

| conv3 candidate (post hoc) | open-loop KL at its cell: rank of 64 (× median of the other 63) | nulls with a larger return loss (seeds 10000–10019) | action-change rate | 8-step net displacement (lattice steps) | Δ approach without life-loss windows |
|---|---|---|---|---|---|
| conv3 channel 18 set to its p99 at cell (5,6) | 1 (10×) | 0.0% of 63 | 0.483 → 0.565 (Δ 0.082 [0.060, 0.104]) | 2.23 → 1.97 (Δ -0.26 [-0.30, -0.22]) | -0.065 |

| fc candidate (post hoc; d = secondary-metric direction) | P(move in d) when the nearest edible ghost is in d | frightened, edible ghost elsewhere, d open | normal mode, d open | secondary Δ vs 99 null ablations (seeds 10000–10019): nulls at least as strong / null q95 (signed, as in the steering table) |
|---|---|---|---|---|
| fc neuron 453 zero-ablated (up) | 0.505 → 0.315 (Δ -0.190 [-0.209, -0.171]) | 0.430 → 0.402 (Δ -0.028 [-0.044, -0.013]) | 0.342 → 0.372 (Δ 0.030 [0.012, 0.049]) | Δ -0.194: 0 of 99 / 0.004 |

Between-game dependence: the held-out games fall into 4 start-state clusters (sizes 24, 24, 25, 27).

| candidate | ICC of paired Δ within clusters | design effect | z | cluster-adjusted z | cluster-adjusted Holm p |
|---|---|---|---|---|---|
| fc neuron 453 zero-ablated | 0.072 | 1.83 | -0.88 | -0.65 | 0.2579 |
| conv3 channel 18 set to its p99 at cell (5,6) | 0.125 | 2.44 | -9.39 | -6.00 | < 0.0001 |
<!-- END:specificity_appo_1111 -->

### Replication (H3; agents 2222 and 3333; frozen rules)
<!-- BEGIN:h3 -->
| rule (frozen on agent 1111) | agent | selected unit | primary metric Δ [95% CI] | Holm p (within agent) | null units at least as strong | passes |
|---|---|---|---|---|---|---|
| zero-ablate the fc unit most needed for approaching edible ghosts | appo_2222 | fc neuron 379 zero-ablated | -0.101 [-0.167, -0.036] | 0.0025 | 0 of 99 | yes |
| zero-ablate the fc unit most needed for approaching edible ghosts | appo_3333 | fc neuron 351 zero-ablated | 0.190 [0.071, 0.301] | 0.9992 | 99 of 99 | no |
| set the most repelling conv3 (channel, cell) to its p99 | appo_2222 | conv3 channel 3 set to its p99 at cell (0, 0) | -0.034 [-0.043, -0.026] | 0.0002 | 0 of 63 | yes |
| set the most repelling conv3 (channel, cell) to its p99 | appo_3333 | conv3 channel 46 set to its p99 at cell (5, 6) | -0.216 [-0.232, -0.200] | 0.0002 | 0 of 63 | yes |

A rule replicates if its unit passes H2 criteria 1-2 in both agents and the within-agent Holm p-values stay < 0.05 after a further Holm correction over the two agents (preregistration §7, "Holm over seeds"). Preregistration §7 defines H3 only for candidates that passed H2; fc 453 failed H2 in agent 1111, so the fc-ablation rule's replication is exploratory. p = 0.0001 is the smallest attainable value of the 10,000-permutation sign-flip test (1/10,001); 0.0002 is that floor after Holm over 2 tests, so it means p ≤ that value. Post hoc (`specificity` phase): the conv3 rule picks the most repelling patch of the open-loop screen, and that patch's open-loop KL ranks 1 of 64 (appo_1111), 1 of 64 (appo_2222), 1 of 64 (appo_3333) among the channels at its cell, so the 63 null channels are all weaker open-loop perturbations; beating them does not show that the effect is specific to that channel's content.
<!-- END:h3 -->

<details>
<summary><b>Agent 2222: H1 and steering tables</b> (held-out games)</summary>

<!-- BEGIN:h1_appo_2222 -->
| unit set (held-out, confirmatory) | units | one-job fraction [95% CI] | median R²_all | median best single R² |
|---|---|---|---|---|
| trained agent (fc units) | 380 | 1.1% [0.8%, 1.1%] | 0.731 | 0.027 |
| random directions (control a) | 512 | 1.0% [0.4%, 1.4%] | 0.771 | 0.189 |
| non-negative unit mixtures (control b) | 512 | 1.4% [1.2%, 1.6%] | 0.770 | 0.046 |
| untrained network (control c) | 500 | 10.2% [6.6%, 13.2%] | 0.550 | 0.091 |

H1 test (agent minus random directions): 0.1% [-0.3%, 0.5%]; H1 not supported. One-job units: agent 4 of 380, random directions 5 of 512. Secondary controls (not part of the verdict): agent minus non-negative mixtures -0.3% [-0.6%, -0.1%]; agent minus untrained network -9.1% [-12.4%, -5.5%].
<!-- END:h1_appo_2222 -->

<!-- BEGIN:steer_appo_2222 -->
| intervention | primary metric (predicted sign) | baseline → steered | Δ [95% CI] | Holm p | above null 95th pct? | H2 |
|---|---|---|---|---|---|---|
| fc neuron 379 zero-ablated | ghosts_per_pill (−) | 0.463 → 0.362 | -0.101 [-0.167, -0.036] | 0.0025 | yes (null q95 0.027) | pass |
| conv3 channel 3 set to its p99 at cell (0, 0) | approach (−) | 0.430 → 0.396 | -0.034 [-0.043, -0.026] | 0.0002 | yes (null q95 0.007) | pass |

p = 0.0001 is the smallest attainable value of the 10,000-permutation sign-flip test (1/10,001); 0.0002 is that floor after Holm over 2 tests, so it means p ≤ that value.
<!-- END:steer_appo_2222 -->

</details>

<details>
<summary><b>Agent 3333: H1 and steering tables</b> (held-out games)</summary>

<!-- BEGIN:h1_appo_3333 -->
| unit set (held-out, confirmatory) | units | one-job fraction [95% CI] | median R²_all | median best single R² |
|---|---|---|---|---|
| trained agent (fc units) | 420 | 0.0% [0.0%, 0.0%] | 0.693 | 0.027 |
| random directions (control a) | 512 | 0.0% [0.0%, 0.0%] | 0.761 | 0.187 |
| non-negative unit mixtures (control b) | 512 | 0.0% [0.0%, 0.0%] | 0.736 | 0.055 |
| untrained network (control c) | 501 | 10.4% [8.2%, 12.4%] | 0.546 | 0.096 |

H1 test (agent minus random directions): 0.0% [0.0%, 0.0%]; H1 not supported. One-job units: agent 0 of 420, random directions 0 of 512. Secondary controls (not part of the verdict): agent minus non-negative mixtures 0.0% [0.0%, 0.0%]; agent minus untrained network -10.4% [-12.4%, -8.2%].
<!-- END:h1_appo_3333 -->

<!-- BEGIN:steer_appo_3333 -->
| intervention | primary metric (predicted sign) | baseline → steered | Δ [95% CI] | Holm p | above null 95th pct? | H2 |
|---|---|---|---|---|---|---|
| fc neuron 351 zero-ablated | ghosts_per_pill (−) | 0.660 → 0.850 | 0.190 [0.071, 0.301] | 0.9992 | no (null q95 0.019) | fail |
| conv3 channel 46 set to its p99 at cell (5, 6) | approach (−) | 0.440 → 0.224 | -0.216 [-0.232, -0.200] | 0.0002 | yes (null q95 0.012) | pass |

p = 0.0001 is the smallest attainable value of the 10,000-permutation sign-flip test (1/10,001); 0.0002 is that floor after Holm over 2 tests, so it means p ≤ that value.
<!-- END:steer_appo_3333 -->

</details>

The other per-agent tables for agents 2222 and 3333 (audit, robustness, off-target, attribution, specificity) are in
[reports/05_replication.md](reports/05_replication.md).

## Method

1. **Fidelity** ([report](reports/01_fidelity.md)). The closest released stack (sample-factory 2.0.3, gym 0.26.2,
   ale-py 0.8.1) runs Sample Factory's gym Atari path in WSL and produces a golden trajectory. Our Windows environment
   reproduces its observations bit-exactly and our model its logits to 1.1e-5 on CPU (GPU/TF32 differences are
   reported separately). Training most likely used the envpool path instead (see above).
2. **Ground truth** ([report](reports/02_ram_ground_truth.md)). RAM decoding is validated against pixels; 40
   features in 5 families.
3. **Data.** 100 discovery and 100 held-out full games per agent. Actions are sampled from the policy with a
   per-game RNG (common random numbers), and sticky actions are on (preregistered fallback). All fc
   pre-activations and conv3 activations are recorded.
4. **Audit** ([report](reports/03_neuron_audit.md)).
   - Per unit: out-of-sample R² for each single feature, a gradient-boosting ceiling on all features, and a
     "one job" score.
   - Controls: random orthonormal directions, non-negative unit mixtures, and an untrained network on the same
     states.
   - Game-cluster bootstrap CIs.
5. **Steering** ([report](reports/04_steering.md)).
   - Exact open-loop screens: a rank-1 update for conv3 patches, logit shifts for fc ablations.
   - Closed-loop pilots on discovery seeds, then ≤ 2 frozen candidates tested on held-out seeds.
   - Each candidate is compared with the unsteered baseline (paired sign-flip test, Holm) and with null units
     given the same intervention: 99 random alive fc units, or the 63 other conv3 channels at the same cell.
   - An unsteered A/A arm checks the pairing: <!--n:appo_1111:aa_identical-->50 of 50<!--/n--> unsteered games
     replay their paired baseline game action for action (agent 1111).
6. **Replication** ([report](reports/05_replication.md)) on agents 2222 and 3333, with selection rules frozen in
   advance.

### Run matrix
No model is trained in this repository: all three agents are public pretrained checkpoints, and the untrained control
network is a fresh orthogonal initialisation of the same architecture (`model.orthogonal_init_like`). The runs are
games played by these fixed networks, with or without an intervention, and analyses of the recorded games. Game counts
come from `config.py` and `results/candidates.json` (`n_baseline`, `n_candidate`, `n_null`).

| # | run (phase) | agents | games and seeds | network and intervention | output | split |
|---|---|---|---|---|---|---|
| 1 | fidelity gate (`fidelity`, `tests/test_fidelity.py`) | 1111 | golden Sample Factory trajectory, <!--n:fid_steps-->446<!--/n--> steps, no sticky actions | pretrained, none | `results/fidelity.json` | – |
| 2 | discovery games (`collect-discovery`) | 1111, 2222, 3333 | 100 games, seeds 0–99, sticky p = 0.25 | pretrained, none; the untrained network's activations are recorded on the same states | `DATA_DIR/rollouts/<agent>/discovery` | discovery |
| 3 | no-sticky stochasticity check (`STICKY=0`) | 1111 | 100 games, seeds 0–99, no sticky actions | pretrained, none | `*_nosticky` files | discovery |
| 4 | audit and exploratory analyses (`ground-truth`, `audit`, `conjunctions`; 1111 also `conv3-states`, `dose-screen`) | all | recorded discovery games (split halves) | correlational, no intervention | `results/audit_*.json` etc. | discovery |
| 5 | open-loop screens (`screen`) | all | recorded discovery states | every conv3 (channel, cell) patch and every fc ablation, computed exactly without play | `results/screen_*.json` | discovery |
| 6 | closed-loop pilots (`pilot`) | 1111 | 30 games, seeds 0–29 | pilot specs | `results/pilot_appo_1111.json` | discovery |
| 7 | held-out baseline (`collect-heldout`) | all | 100 games, seeds 10000–10099 | pretrained, none; the untrained network's activations are recorded on the same states | `DATA_DIR/rollouts/<agent>/heldout` | held-out |
| 8 | candidate arms (`confirm`) | all | 2 frozen candidates × 50 games, seeds 10000–10049 | fc zero-ablation; conv3 single-cell patch to p99 | `results/confirm_*.json` | held-out |
| 9 | null arms (`confirm`) | all | 99 fc nulls and 63 conv3 nulls × 20 games, seeds 10000–10019 | the candidate's intervention on other units | `results/confirm_*.json` | held-out |
| 10 | positive control (`confirm`) | 1111 | 50 games, seeds 10000–10049 | fc 188 clamped to its p99 | `results/confirm_appo_1111.json` | held-out |
| 11 | A/A pairing check (`aa-control`) | all | 50 games, seeds 10000–10049 | none, played in the steering runner | `results/aa_control_*.json` | held-out |
| 12 | post-hoc checks (`offtarget`, `attribution`, `occupancy`, `specificity`, `claim-checks`) | all | the arms above | analyses only | `results/*_<agent>.json` | both |
| 13 | videos and input-output example (`videos`) | all | game 10000, steps 0–499 (example: step 250) | candidates, median nulls, positive control | `figures/video_*`, `figures/io_example_*` | held-out |

### What happens when you run it
- `collect-discovery` / `collect-heldout` play games in `NUM_WORKERS` (default 12) worker processes with 3
  concurrent games each, and batch observations through the network on the GPU.
- Each finished game is written to `DATA_DIR/rollouts/<agent>/<split>/seed_*.npz`: RAM, actions, logits, conv3
  activations, fc pre-activations, and the untrained network's fc pre-activations.
- `audit`, `screen`, `pilot`, `h1`, `confirm` and the other analysis phases read those files and write small JSON
  summaries to `results/` ([docs/pipeline.md](docs/pipeline.md) lists every phase).
- `report` turns `results/` into every results table, inline number and static figure in this README, the reports
  and the paper, including the architecture diagram, the score graph, the X/Twitter card and the poster. Videos and
  the input-output examples come from the `videos` phase, the PDF from `scripts/build_paper.py`. The numbers inside
  the frozen preregistration files were written by hand before any results existed.
- `site` re-renders top-activating frames by deterministic replay for the microscope.

## Setup and usage
```bash
uv sync
```
```bash
cp .env.example .env
```
```bash
uv run pytest
```
```bash
uv run python -m pacneuron.pipeline --phase collect-discovery,stochasticity,audit,screen,pilot --seed 1111
```
```bash
uv run python -m pacneuron.pipeline --phase collect-heldout,h1,confirm,videos,report,site --seed 1111
```
- `uv sync` creates a Python 3.12 venv with torch CUDA 13.0 wheels.
- In `.env`, set `DATA_DIR` and `HF_HOME`. Rollouts take about 1.3–1.6 GB per agent per split, and steering arms
  0.4–0.7 GB per agent (about 11 GB for the full three-agent study).
- `uv run pytest` runs the fidelity gate (needs `tests/fixtures/sf_golden.npz`, committed) and the unit tests.
- Held-out phases refuse to run unless `results/candidates.json` and the addendum are committed
  (`pacneuron.prereg`).
- Rebuild the golden fixture (Linux/WSL):
  `bash scripts/sf_golden_wsl.sh /mnt/c/<path-to-repo>`.
- Reproduce the preregistered no-sticky stochasticity check. It writes `*_nosticky` files and refuses any other
  phase: `STICKY=0 uv run python -m pacneuron.pipeline --phase collect-discovery,stochasticity --seed 1111`.
- Requirements: Windows or Linux and about 16 CPU threads recommended. An NVIDIA GPU is optional: set
  `DEVICE=cpu` in `.env` to run on CPU, which is slower. A full run per agent takes a few hours, dominated by the
  null-unit steering arms.

**The full study, phase by phase.** The two commands above are the minimal path for agent 1111. The complete
sequence, as run for every number in this README:
1. Agent 1111, discovery and exploratory phases (its candidates are already frozen in `results/candidates.json`):
   ```bash
   uv run python -m pacneuron.pipeline --phase collect-discovery,stochasticity,ground-truth,audit,conjunctions,conv3-states,dose-screen,screen,pilot,maze-frame --seed 1111
   ```
2. Replication agents (2222, then 3333): discovery phases, then derive the candidates with the frozen rules.
   ```bash
   uv run python -m pacneuron.pipeline --phase collect-discovery,stochasticity,ground-truth,audit,conjunctions,screen,derive-candidates --seed 2222
   ```
   Commit `results/candidates_appo_2222.json` before any held-out phase: the preregistration lock checks it.
3. Every agent, held-out confirmatory and post-hoc phases:
   ```bash
   uv run python -m pacneuron.pipeline --phase collect-heldout,h1,confirm,offtarget,attribution,occupancy,specificity,aa-control,claim-checks,videos --seed 1111
   ```
4. Tables, numbers and figures for all agents (`report` reads every agent's results whatever `--seed` is), then the
   microscope data, one agent per call (repeat `site` with `--seed 2222` and `--seed 3333`):
   ```bash
   uv run python -m pacneuron.pipeline --phase report,site --seed 1111
   ```
5. Paper PDF (needs [pandoc](https://pandoc.org) and a xelatex engine):
   ```bash
   uv run python scripts/build_paper.py
   ```
6. Optional: upload results to Hugging Face (`--phase publish-hf`, needs a token at `HF_TOKEN_PATH`). The microscope
   in `site/` is deployed to GitHub Pages by `.github/workflows/pages.yml` on every push to `main` that changes it.

## Features
- Re-implementation of Sample Factory's Atari agent with no Sample Factory dependency on Windows. Observations
  are bit-exact against Sample Factory's gym Atari path; logits agree to 1.1e-5 on CPU.
- RAM ground truth for Ms. Pac-Man, including the frightened-mode addresses (pixel-validated), a maze lattice
  graph with BFS distances, and conv3-cell object maps.
- Goodfire-style neuron audit with three controls and game-cluster bootstrap CIs.
- Exact open-loop screens and closed-loop steering with paired seeds, matched nulls and an A/A pairing check.
- Preregistration lock, a single-command report regeneration, and an interactive GitHub Pages microscope.
- Generated summary figures: a paper-style architecture diagram, a game-score graph, an X/Twitter summary card and a
  conference poster (all from `results/`), plus side-by-side videos of candidates, median null units and the positive
  control, and an input-output example with RAM ground truth for each agent.
- Tests that every marked number in the docs has a generated value and that every summary figure renders.

## Technologies
- PyTorch 2.14 (CUDA 13.0), Gymnasium 1.4, ale-py 0.12, OpenCV.
- NumPy, SciPy, scikit-learn, joblib, Matplotlib, Pillow, imageio.
- Hugging Face Hub, uv, pytest, GitHub Actions and Pages.

## Repository layout
- `src/pacneuron/`:
  - `env.py`, `worker.py`, `rollout.py`: environment and parallel play;
  - `model.py`: the agent and interventions;
  - `ram.py`, `maze.py`, `features.py`: ground truth;
  - `audit.py`, `screen.py`, `steer.py`, `metrics.py`, `stats.py`: analysis;
  - `phases.py`, `pipeline.py`: entry points;
  - `report.py`, `viz.py`, `render.py`, `export.py`: outputs;
  - `prereg.py`: the preregistration lock.
- `tests/`: the fidelity gate and unit tests (planted neurons, statistics calibration, intervention algebra), plus
  checks of the doc markers and the summary figures.
- `reports/`: the preregistration, its addendum, one report per experiment, and the summary.
- `paper/`: the paper (Markdown → PDF). `site/`: the microscope. `docs/`: documentation. `results/`: JSON
  results. `figures/`: generated figures and videos.

## To-do
Planned next steps; the first five are listed as "planned but not done" in
[reports/00_summary.md](reports/00_summary.md#planned-items-not-done).
- [ ] An input-pixel counterfactual for the top candidates (repaint ghosts as frightened in the observation), to
  separate ghost appearance from correlated game state.
- [ ] A per-ghost "visible in the observation" flag (Atari sprite flicker can hide a ghost that RAM reports).
- [ ] Training dynamics over the 36 milestone checkpoints of agent 1111. This would also give the training-curve
  (loss and reward over training) figures this repository cannot draw today, because it trains nothing.
- [ ] Replication on agents trained with other algorithms (Stable-Baselines3 DQN/PPO).
- [ ] The OCAtari cross-check of RAM decoding (blocked by OCAtari's `numpy < 2` pin; older releases untried).
- [ ] Measure the input difference between Sample Factory's envpool path, most likely used in training, and the gym
  path rebuilt here (erratum 17).
- [ ] Strength-matched controls for the conv3 patches: null channels matched on open-loop KL instead of all 63
  channels at the cell, since each passing patch is the strongest perturbation at its cell.

## Glossary
| term | in plain words | technical meaning |
|---|---|---|
| Reward-only RL / no imitation learning | The agent learned by trial and error from the game score, not by copying people. | Trained on the environment reward alone, with no human demonstrations. |
| APPO | The training algorithm behind these agents. | Asynchronous Proximal Policy Optimization ([Schulman et al. 2017](https://arxiv.org/abs/1707.06347); Sample Factory's implementation: [Petrenko et al. 2020](https://arxiv.org/abs/2006.11751)), an actor-critic algorithm. |
| Nature-CNN | The standard small image network for Atari. | Three conv layers (32, 64, 64 filters) and a 512-unit fc layer, as in [Mnih et al. 2015](https://www.nature.com/articles/nature14236); Sample Factory's `convnet_atari`. |
| Sample Factory / envpool path | The training library behind these agents, and the fast game engine it most likely used. | [Sample Factory](https://github.com/alex-petrenko/sample-factory) is a high-throughput RL library ([Petrenko et al. 2020](https://arxiv.org/abs/2006.11751)). Its envpool path runs Atari through [EnvPool](https://github.com/sail-sg/envpool) ([Weng et al. 2022](https://arxiv.org/abs/2206.10558)), which converts frames to grayscale before max-pooling and resizing; this repository rebuilds the gym path instead (erratum 17). |
| Logits / policy head / value head | The agent's raw scores for each move, and its guess of future reward. | The policy head maps the 512 fc units linearly to 9 logits, whose softmax is the action distribution; the value head maps them to one number, the predicted return (the critic). |
| fc unit / neuron | One of the 512 "neurons" that summarise the screen before the agent picks an action. | One of the 512 hidden units after the conv layers; its ReLU output (max(0, x)) feeds the action and value heads linearly. |
| conv3 channel / cell | A detector in the last image layer, looking at one patch of the screen. | One of 64 feature maps of the last conv layer; a cell is one of its 7×7 positions. Each cell sees a 36×36-pixel window of the 84×84 input. |
| Pole | One side of a neuron: what turns it on, or what turns it off. | The positive pole is "what makes it fire"; the negative pole is "what suppresses it". |
| Alive unit | A neuron that fires at least occasionally. | Active (post-ReLU > 0) on at least 0.1% of in-control discovery steps. |
| One job / clean unit | A neuron that mostly tracks a single game fact. | The features together explain ≥ 30% of the unit's variance (R²_all), and the best single feature explains ≥ 70% of that. |
| R² (out-of-sample) | How well we can predict a neuron from game facts, on games we did not fit on. | The fraction of a unit's variance predicted on games not used for fitting ([scikit-learn `r2_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html)). |
| R²_all / gradient-boosting ceiling | How predictable a neuron is from all game facts at once. | Out-of-sample R² of a `HistGradientBoostingRegressor` on all 40 features ([scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html)). |
| Place × heading | "Where Ms. Pac-Man is, and which way she faces." | A lookup table over her maze lattice node × heading (up to 1,008 bins), fitted on one half of the discovery games. |
| Privileged basis | Whether single neurons are easier to read than random mixtures of them. | Individual neurons are more interpretable than random directions in the same layer. |
| Random directions / non-negative mixtures / untrained network | Fake "neurons" used as yardsticks. | Controls (a), (b), (c): random orthonormal directions of the fc layer, random non-negative combinations of fc units, and an untrained network of the same architecture on the same states. |
| DLA (direct logit attribution) | How strongly a neuron votes for each action. | A unit's weight column in the policy head ([Elhage et al. 2021](https://transformer-circuits.pub/2021/framework/index.html)). |
| Stratified AUROC | Whether a neuron separates "yes" from "no" cases of a fact once obvious confounders are held fixed. | Size-weighted mean AUROC within strata (frightened mode × 3×3 player region) that contain both classes (`attribution.stratified_auroc`). |
| Unique R² | How much a fact adds beyond all the others. | Drop in R² when that feature is removed from the full model. |
| Occlusion map | Which part of the screen a neuron relies on. | Mean activation drop when a 12×12 patch (stride 6) of all four stacked input frames is replaced by the normaliser's mean frame ([Zeiler & Fergus 2014](https://arxiv.org/abs/1311.2901)). |
| Ablate / clamp / patch | Switch a unit off, fix it at a value, or set one detector at one screen position. | Zero-ablation of an fc unit; clamping an fc unit to its p99; setting one conv3 (channel, cell) to its p99 (`model.Intervention`). |
| p99 | A strong but natural activation level. | The unit's 99th-percentile activation on discovery steps. |
| Open-loop screen / KL | How much an edit changes the agent's choices on recorded states, without letting it play on. | The edit's effect on the policy computed on recorded states; KL = mean Kullback-Leibler divergence between edited and unedited action distributions. For a conv3 patch it is exact and fast: changing one conv3 value changes the fc pre-activations by (new − old) × one column of the fc weights (a rank-1 update, `screen.patch_screen`). |
| Closed loop | Letting the edited agent actually play. | The intervention is applied at every step of new games, so its effect compounds through the agent's own trajectory. |
| Approach rate | How often Ms. Pac-Man gets closer to a given spot. | Share of in-control steps on which the maze (BFS) distance to the cell's target node shrinks within 8 steps (`metrics.approach_rate`). |
| Lattice node / target node | A point on the maze's grid of corridors; the point nearest a conv3 cell. | Node of the maze lattice graph, extracted from the screen; maze distances are breadth-first-search (BFS) path lengths on this graph. The target node is the main-component node nearest the centre of the cell's receptive field. |
| Frightened mode / edible ghost | After a power pill, ghosts turn blue and can be eaten. | Bit 7 of `ram[1+i]` marks ghost i as edible; the low six bits of `ram[116]` are the countdown. |
| Sticky actions | Some randomness: sometimes the game repeats the last move. | With probability 0.25 the emulator (ALE) repeats the previous action ([Machado et al. 2018](https://arxiv.org/abs/1709.06009)). |
| ALE / frameskip / emulator frame | The Atari emulator, and how often the agent gets to act. | The [Arcade Learning Environment](https://github.com/Farama-Foundation/Arcade-Learning-Environment) ([Bellemare et al. 2013](https://arxiv.org/abs/1207.4708)) emulates the console at 60 frames per second; with frameskip 4 the agent chooses an action every 4 emulator frames (one agent step), and the observation max-pools the last two. |
| Discovery / held-out split | Games used to choose what to test vs fresh games used only to test it. | Policy-RNG seeds 0–99 vs 10000–10099; held-out data may be read only after the candidates are frozen (`pacneuron.prereg`). |
| Preregistration | Writing down the tests and what would count as failure before seeing the data. | [reports/preregistration.md](reports/preregistration.md) and its [addendum](reports/preregistration_addendum.md), locked by hashes. |
| H1 / H2 / H3 | The three preregistered hypotheses. | H1: the agent has more one-job units than random directions. H2: a frozen intervention moves its metric in the predicted direction, significantly and beyond the null units' 95th percentile. H3: frozen selection rules replicate in agents 2222 and 3333. |
| Paired design / common random numbers | Steered and normal games start the same way and share their dice rolls. | Steered and baseline games share the game seed (start state, random draws), so differences are due to the intervention. An unsteered A/A arm confirms that the same seed replays the same game. |
| A/A arm | A check that "same seed" really gives the same game. | Unsteered games played through the steering runner and compared with the baseline game of the same seed. |
| Null units | Other neurons given the same edit, as a fairness check. | Other units given the same kind of intervention: 99 random alive fc units for fc candidates, and all 63 other channels at the same cell (each at its own p99) for conv3 candidates. A specific effect must beat their 95th percentile. |
| Positive control | An edit whose effect is known in advance, to check the test can detect effects. | fc 188 clamped to its p99: mathematically a near-constant logit bias against UP, so the UP-action rate must fall. |
| Secondary metric | An extra, more specific outcome measured alongside the main one. | For fc candidates, P(move in direction d) when the nearest edible ghost is in d (`action_given_trigger`). |
| Off-target effect | Damage the edit does to things it was not meant to change. | Paired Δ of game score, deaths and pellets per 1,000 steps, ghosts per power pill and in-control steps, tested two-sided with BH q (`offtarget` phase). |
| Δ and 95% CI | The change caused by the edit, and its uncertainty range. | Mean paired difference (steered − baseline) with a bootstrap 95% confidence interval. The bootstrap resamples whole games (a game-cluster bootstrap), because steps within one game are not independent ([Field & Welsh 2007](https://doi.org/10.1111/j.1467-9868.2007.00593.x)). |
| Sign-flip permutation test | A test of whether the change could be chance. | Randomly flips the signs of the paired differences 10,000 times; the smallest attainable p is 1/10,001. |
| Holm correction | A stricter p-value when testing several things at once. | Controls the chance of any false positive across several tested candidates ([Holm 1979](https://www.jstor.org/stable/4615733)). |
| BH q | A milder correction for the side-effect tests. | Benjamini-Hochberg false-discovery-rate adjusted p-value ([Benjamini & Hochberg 1995](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x)). |
| ICC / design effect | How much games that start alike move together, and how that widens error bars. | One-way intraclass correlation ICC(1) of paired Δ within start-state clusters ([Shrout & Fleiss 1979](https://doi.org/10.1037/0033-2909.86.2.420)); design effect = 1 + (m − 1) × ICC with the size-weighted mean cluster size m = Σnᵢ²/N (Kish 1965), the factor by which clustering inflates the variance of a mean. |
| In control | Steps where Ms. Pac-Man is actually moving. | Ms. Pac-Man's position changed between t−1 and t or between t and t+1. This excludes death animations, ready screens, level transitions and standstills. |
| TF32 | A faster, slightly less exact number format on NVIDIA GPUs. | PyTorch's default cuDNN TensorFloat-32 convolutions, which change logits by up to <!--n:fid_logit_gpu-->4.5e-02<!--/n--> here. |
| Fidelity gate / golden trajectory | A check that our rebuild of the agent behaves exactly like the original. | A <!--n:fid_steps-->446<!--/n-->-step recording from real Sample Factory 2.0.3 (observations, actions, logits, values) that `tests/test_fidelity.py` replays: observations must match bit for bit and logits to about 1e-5 on CPU ([reports/01_fidelity.md](reports/01_fidelity.md)). |

## Related work
- Saliency on Atari agents including Ms. Pac-Man: [Greydanus et al. 2018](https://arxiv.org/abs/1711.00138).
- Attention maps of Atari agents including Ms. Pac-Man: [Mott et al. 2019](https://arxiv.org/abs/1906.02500).
- NMF concepts for policy distillation, including Ms. Pac-Man:
  [Bekkemoen & Langseth 2025](https://mlanthology.org/mlj/2025/bekkemoen2025mlj-interpretable/).
- An Atari model zoo with neuron visualisation: [Such et al. 2019](https://arxiv.org/abs/1812.07069).
- Attribution, dataset-example feature visualisation and model editing on CoinRun:
  [Hilton et al. 2020](https://distill.pub/2020/understanding-rl-vision/).
- Channel-level retargeting of a maze agent: [Mini et al. 2023](https://arxiv.org/abs/2310.08043).
- Planning representations and probe steering in Sokoban:
  [Taufeeque et al. 2024](https://arxiv.org/abs/2407.15421), [Bush et al. 2025](https://arxiv.org/abs/2504.01871);
  channel-level planning circuits in the Taufeeque et al. 2024 agent:
  [Taufeeque et al. 2025](https://arxiv.org/abs/2506.10138).
- An SAE on a Ms. Pac-Man DQN, without interventions:
  [DuPlessie 2024](https://math.mit.edu/research/highschool/primes/materials/2024/DuPlessie.pdf).
- Object-centric Atari RAM extraction: [Delfosse et al. 2023](https://arxiv.org/abs/2306.08649); Atari RAM
  annotations: [Anand et al. 2019](https://arxiv.org/abs/1906.08226); Ms. Pac-Man frightened-mode registers:
  [jev_deep_rl](https://github.com/taodav/jev_deep_rl).
- Sticky actions: [Machado et al. 2018](https://arxiv.org/abs/1709.06009).
