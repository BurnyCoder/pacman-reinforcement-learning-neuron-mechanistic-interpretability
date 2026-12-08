"""Regenerate every results table, inline number and static figure from results/*.json.

Local: builds markdown tables (block markers `<!-- BEGIN:<key> -->...<!-- END:<key> -->`) and inline numbers
(`<!--n:<key>-->value<!--/n-->`) and PNG figures, then rewrites README.md, reports/*.md and paper/paper.md.
Global: `uv run python -m pacneuron.pipeline --phase report` is the single command that refreshes all marked numbers
and the summary figures (architecture diagram, score graph, X/Twitter card, poster); analysis phases only write JSON. Not produced here: videos (`videos` phase), paper.pdf (scripts/build_paper.py), and
the hand-written numbers of the frozen preregistration files. Occlusion overlays need DATA_DIR/analysis/topframe_*.npy.
"""

from __future__ import annotations

import json
import re

import numpy as np

from pacneuron import viz
from pacneuron.config import DATA_DIR, FIGURES_DIR, MODELS, REPO_ROOT, RESULTS_DIR
from pacneuron.steer import spec_name

NL = chr(10)  # newline joiner for markdown tables
NAMES = {"agent": "trained agent (fc units)", "random_dirs": "random directions (control a)",
         "nonneg_mix": "non-negative unit mixtures (control b)", "untrained": "untrained network (control c)"}


def _targets():
    return [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "reports").glob("*.md")), REPO_ROOT / "paper" / "paper.md",
            *sorted((REPO_ROOT / "docs").glob("*.md"))]


def _load(name: str):
    f = RESULTS_DIR / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def _f(x, d=3):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def _pct(x):
    return "–" if x is None else f"{100 * x:.1f}%"


def p_floor_note(holm_k: int | None = None) -> str:
    """Footnote for tables whose p-values come from the 10,000-permutation sign-flip test (stats.paired_signflip_p)."""
    extra = f"; {_f(holm_k / 10001, 4)} is that floor after Holm over {holm_k} tests" if holm_k else ""
    return (f"p = 0.0001 is the smallest attainable value of the 10,000-permutation sign-flip test "
            f"(1/10,001){extra}, so it means p ≤ that value.")


def inject(text: str, key: str, body: str) -> str:
    pat = re.compile(rf"(<!-- BEGIN:{re.escape(key)} -->)(.*?)(<!-- END:{re.escape(key)} -->)", re.S)
    return pat.sub(lambda m: f"{m.group(1)}\n{body.strip()}\n{m.group(3)}", text)


def inject_inline(text: str, nums: dict[str, str]) -> str:
    """Replace inline markers `<!--n:key-->old<!--/n-->` with freshly computed values (unknown keys untouched)."""
    return re.sub(r"(<!--n:([\w.:-]+)-->)(.*?)(<!--/n-->)",
                  lambda m: f"{m.group(1)}{nums.get(m.group(2), m.group(3))}{m.group(4)}", text)


# ------------------------------------------------------------------------------------------------- tables
def models_table() -> str:
    from pacneuron.model import SFActorCritic
    n_params = sum(p.numel() for p in SFActorCritic().parameters())
    rows = ["| agent | architecture | params | algorithm and objective | training data | discovery games (sticky p=0.25) | "
            "mean score ± SD | model-card score (episodes and settings not stated) |", "|---|---|---|---|---|---|---|---|"]
    for spec in MODELS.values():
        r = _load(f"collect_{spec.name}_discovery")
        if r:
            s = np.array(r["scores"])
            rows.append(f"| [{spec.name}](https://huggingface.co/{spec.repo_id}) | Nature-CNN (SF convnet_atari): conv 32/64/64 -> fc 512 "
                        f"(ReLU) -> linear policy (9) + value | {n_params:,} | APPO (Sample Factory 2.0), maximise "
                        f"clipped game reward, gamma 0.99, no imitation | 2B emulator frames (≈500M agent steps at "
                        f"frameskip 4; cfg.json train_for_env_steps with summaries_use_frameskip) of Ms. Pac-Man play, "
                        f"most likely via envpool MsPacman-v5 (erratum 17) | {r['games']} | {s.mean():.0f} ± "
                        f"{s.std(ddof=1):.0f} | "
                        f"{spec.reported_mean_reward:.0f} ± {spec.reported_std_reward:.0f} |")
    return "\n".join(rows)


def clean_table(src: dict, label: str) -> str:
    rows = [f"| unit set ({label}) | units | one-job fraction [95% CI] | median R²_all | median best single R² |",
            "|---|---|---|---|---|"]
    for k, nm in NAMES.items():
        if k in src:
            v = src[k]
            ci = v.get("ci")
            cis = f" [{_pct(ci[0])}, {_pct(ci[1])}]" if ci else " [CI not computed in this run]"
            rows.append(f"| {nm} | {v['units']} | {_pct(v['clean_frac'])}{cis} | {_f(v['median_r2_all'])} | "
                        f"{_f(v['median_best_r2'])} |")
    return "\n".join(rows)


def steering_table(conf: dict) -> str:
    rows = ["| intervention | primary metric (predicted sign) | baseline → steered | Δ [95% CI] | Holm p | above null 95th pct? | H2 |",
            "|---|---|---|---|---|---|---|"]
    for r in conf["candidates"]:
        e = r["effects"][r["metric"]]
        ci = e.get("ci", [None, None])
        rows.append(f"| {r['label']} | {r['metric']} ({'+' if r['sign'] > 0 else '−'}) | {_f(e.get('base_mean'))} → "
                    f"{_f(e.get('arm_mean'))} | {_f(e.get('delta'))} [{_f(ci[0])}, {_f(ci[1])}] | {_f(r.get('p_holm'), 4)} | "
                    f"{'yes' if r['specific'] else 'no'} (null q95 {_f(r['null_q95_signed'])}) | "
                    f"{'pass' if r.get('passes_H2') else 'fail'} |")
    pc = conf.get("positive_control")
    if pc and "delta" in pc["effect"]:
        e = pc["effect"]
        rows.append(f"| {pc['label']} (positive control) | {pc['metric']} (−) | {_f(e['base_mean'])} → {_f(e['arm_mean'])} | "
                    f"{_f(e['delta'])} [{_f(e['ci'][0])}, {_f(e['ci'][1])}] | – | – | – |")
    return "\n".join(rows)


def offtarget_bh_table(r: dict) -> str:
    """Preregistration §6 criterion 3: two-sided paired tests of off-target metrics, BH-corrected per agent."""
    rows = ["| intervention | off-target metric | Δ [95% CI] | two-sided p | BH q |", "|---|---|---|---|---|"]
    for t in r["tests"]:
        d = 0 if t["metric"] in ("return", "in_control") else 2
        rows.append(f"| {t['label']} | {t['metric']} | {_f(t['delta'], d)} [{_f(t['ci'][0], d)}, {_f(t['ci'][1], d)}] | "
                    f"{_f(t['p_two_sided'], 4)} | {_f(t['q_bh'], 4)} |")
    return NL.join(rows)


def h1_robustness_table(h1: dict) -> str:
    """Start-state-cluster bootstrap CIs and the threshold sweep (R²_all threshold x ratio threshold)."""
    rows = ["| unit set | one-job fraction | game-bootstrap 95% CI | start-state-cluster 95% CI |", "|---|---|---|---|"]
    for k, nm in NAMES.items():
        v = h1["sets"][k]
        rows.append(f"| {nm} | {_pct(v['clean_frac'])} | [{_pct(v['ci'][0])}, {_pct(v['ci'][1])}] | "
                    f"[{_pct(v['ci_start_groups'][0])}, {_pct(v['ci_start_groups'][1])}] |")
    rows += ["", f"Threshold sweep, one-job fraction shown as agent / random directions (rows: R²_all threshold; "
             f"columns: best-single / R²_all ratio threshold). Start-state clusters: {h1['n_start_groups']}.", "",
             "| R²_all ≥ | ratio ≥ 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |", "|---|---|---|---|---|---|"]
    a, r = h1["sets"]["agent"]["threshold_sweep"], h1["sets"]["random_dirs"]["threshold_sweep"]
    for ta in ("0.1", "0.2", "0.3", "0.4", "0.5"):
        rows.append(f"| {ta} | " + " | ".join(f"{_pct(a[f'{ta}_{tr}'])} / {_pct(r[f'{ta}_{tr}'])}"
                                                for tr in ("0.5", "0.6", "0.7", "0.8", "0.9")) + " |")
    return NL.join(rows)


def _eff(e: dict, d: int = 3) -> str:
    """'base → arm (Δ d [lo, hi])' for a paired-effect dict from phases._paired_effect."""
    return f"{_f(e['base_mean'], d)} → {_f(e['arm_mean'], d)} (Δ {_f(e['delta'], d)} [{_f(e['ci'][0], d)}, {_f(e['ci'][1], d)}])"


def _region(r: dict) -> str:
    return f"{_f(r['base'])} → {_f(r['steered'])} (Δ {_f(r['delta'])} [{_f(r['ci'][0])}, {_f(r['ci'][1])}])"


def specificity_tables(sp: dict) -> str:
    """Post-hoc specificity checks (phases.specificity): spatial specificity and strength of the conv3 candidates,
    context specificity and a null for the fc candidates' secondary metric, and between-game dependence."""
    c3 = {k: v for k, v in sp["candidates"].items() if v["site"] == "conv3"}
    fc = {k: v for k, v in sp["candidates"].items() if "contexts" in v}
    rows = ["| conv3 candidate (post hoc) | Δ approach, steered cell (rank of 49, 1 = largest drop) | median Δ over all 49 "
            "cells | time within 3 steps of target (rank of 49) | occupancy of the steered cell's quadrant | most vacated "
            "quadrant |", "|---|---|---|---|---|---|"]
    for v in c3.values():
        t, q, mv = v["target"], v["steered_quadrant"], v["most_vacated_quadrant"]
        rows.append(f"| {v['label']} | {_f(t['approach_delta'])} ({t['approach_rank']}) | {_f(t['median_approach_delta'])} | "
                    f"{_f(t['near_base'])} → {_f(t['near_steered'])}, {100 * t['near_rel_change']:+.0f}% ({t['near_rank']}) | "
                    f"{q}: {_region(v['regions'][q])} | {mv}: {_region(v['regions'][mv])} |")
    rows += ["", "| conv3 candidate (post hoc) | open-loop KL at its cell: rank of 64 (× median of the other 63) | nulls with a "
             "larger return loss (seeds 10000–10019) | action-change rate | 8-step net displacement (lattice steps) | Δ approach "
             "without life-loss windows |", "|---|---|---|---|---|---|"]
    for v in c3.values():
        o, dm, nv = v["open_loop"], v["damage_vs_null"], v["navigation"]
        rows.append(f"| {v['label']} | {o['kl_rank']} ({o['kl_ratio_to_median_other']:.0f}×) | "
                    f"{_pct(dm['return']['share_nulls_more_damaging'])} of {dm['n_null']} | {_eff(nv['action_change'])} | "
                    f"{_eff(nv['displacement'], 2)} | {_f(v['approach_excluding_loss']['delta'])} |")
    if fc:
        # d = the secondary metric's direction (shown in the row label); for derived candidates it is the edible
        # direction with the highest R², which need not be a direction the unit votes for (fc 379 barely votes UP)
        rows += ["", "| fc candidate (post hoc; d = secondary-metric direction) | P(move in d) when the nearest edible "
                 "ghost is in d | frightened, edible ghost elsewhere, d open | normal mode, d open | secondary Δ vs 99 null "
                 "ablations (seeds 10000–10019): nulls at least as strong / null q95 (signed, as in the steering table) |",
                 "|---|---|---|---|---|"]
        for v in fc.values():
            cx, sv = v["contexts"], v["secondary_vs_null"]
            rows.append(f"| {v['label']} ({cx['direction']}) | {_eff(cx['trigger'])} | {_eff(cx['frightened_elsewhere_open'])} | "
                        f"{_eff(cx['normal_open'])} | Δ {_f(sv['candidate_delta'])}: {sv['null_ge']} of "
                        f"{len(sv['null_deltas'])} / {_f(sv['null_q95_signed'])} |")
    rows += ["", f"Between-game dependence: the held-out games fall into {sp['start_clusters']['n']} start-state clusters "
             f"(sizes {', '.join(map(str, sp['start_clusters']['sizes']))}).", "",
             "| candidate | ICC of paired Δ within clusters | design effect | z | cluster-adjusted z | cluster-adjusted Holm p |",
             "|---|---|---|---|---|---|"]
    for v in sp["candidates"].values():
        dp = v["dependence"]
        p = dp["p_holm_cluster_adjusted"]  # normal approximation, so it has no permutation floor
        rows.append(f"| {v['label']} | {_f(dp['icc'])} | {_f(dp['design_effect'], 2)} | {_f(dp['z'], 2)} | "
                    f"{_f(dp['z_cluster_adjusted'], 2)} | {'< 0.0001' if p < 1e-4 else _f(p, 4)} |")
    return NL.join(rows)


def specificity_numbers(name: str, sp: dict) -> dict[str, str]:
    """Inline numbers for the post-hoc specificity checks (keys <model>:<candidate>:spec_*)."""
    nums = {}
    for cname, v in sp["candidates"].items():
        k = f"{name}:{cname}"
        dp = v["dependence"]
        nums[f"{k}:spec_icc"], nums[f"{k}:spec_deff"] = _f(dp["icc"]), _f(dp["design_effect"], 2)
        nums[f"{k}:spec_z_adj"], nums[f"{k}:spec_p_adj"] = _f(dp["z_cluster_adjusted"], 2), _f(dp["p_holm_cluster_adjusted"], 4)
        dm = v["damage_vs_null"]
        nums[f"{k}:spec_damage"] = f"{_pct(1 - dm['return']['share_nulls_more_damaging'])} of its {dm['n_null']} null units"
        if v["site"] == "conv3":
            t, o = v["target"], v["open_loop"]
            nums[f"{k}:spec_rank"] = f"{t['approach_rank']} of 49"
            nums[f"{k}:spec_median"] = _f(t["median_approach_delta"])
            nums[f"{k}:spec_near"] = f"{_f(t['near_base'])} → {_f(t['near_steered'])} ({100 * t['near_rel_change']:+.0f}%)"
            nums[f"{k}:spec_near_rank"] = f"{t['near_rank']} of 49"
            nums[f"{k}:spec_kl_rank"] = f"{o['kl_rank']} of 64"
            nums[f"{k}:spec_kl_ratio"] = f"{o['kl_ratio_to_median_other']:.0f}×"
            nums[f"{k}:spec_quad"] = v["steered_quadrant"]
            nums[f"{k}:spec_vacated"] = v["most_vacated_quadrant"]
            for rg, r in v["regions"].items():
                nums[f"{k}:spec_region:{rg.replace(' ', '_')}"] = f"{_f(r['base'])} → {_f(r['steered'])}"
            nv = v["navigation"]
            nums[f"{k}:spec_change"] = f"{_f(nv['action_change']['base_mean'])} → {_f(nv['action_change']['arm_mean'])}"
            nums[f"{k}:spec_disp"] = f"{_f(nv['displacement']['base_mean'], 2)} → {_f(nv['displacement']['arm_mean'], 2)}"
            nums[f"{k}:spec_excl_loss"] = _f(v["approach_excluding_loss"]["delta"])
        if "contexts" in v:
            for ctx in ("trigger", "frightened_elsewhere_open", "normal_open"):
                e = v["contexts"][ctx]
                nums[f"{k}:spec_ctx:{ctx}"] = f"Δ {_f(e['delta'])} [{_f(e['ci'][0])}, {_f(e['ci'][1])}]"
            sv = v["secondary_vs_null"]
            nums[f"{k}:spec_sec_null"] = f"{sv['null_ge']} of {len(sv['null_deltas'])}"
    return nums


def attribution_table(r: dict) -> str:
    """Upstream exact contributions, occlusion peak and confound-controlled label checks per candidate unit."""
    rows = ["| unit | strongest upstream units (mean exact contribution) | occlusion peak (screen x, y) | "
            "label checks: single-feature R² / stratified AUROC / unique R² |", "|---|---|---|---|"]
    for v in r["candidates"].values():
        occ = np.array(v["occlusion"])
        a, b = np.unravel_index(int(np.argmax(occ)), occ.shape)
        x, y = (6 * b + 6) * 160 / 84, (6 * a + 6) * 210 / 84
        up = v.get("upstream_conv3") or v.get("upstream_conv2")
        lay = "conv3" if "upstream_conv3" in v else "conv2"
        ups = ", ".join(f"{lay} ch {c} ({w:+.1f})" for c, w in up[:3])
        checks = "–"
        if "label_checks" in v:
            checks = "; ".join(f"{f}: {_f(d['r2_single'], 2)} / {_f(d['stratified_auroc'], 2)} / "
                               f"{_f(v['unique_r2'].get(f), 3)}" for f, d in v["label_checks"].items())
        rows.append(f"| {v['label']} | {ups} | ({x:.0f}, {y:.0f}) | {checks} |")
    return NL.join(rows)


def fidelity_table(r: dict) -> str:
    return "\n".join(["| check | value |", "|---|---|",
                      f"| golden trajectory steps (incl. {r['life_losses']} life losses and game over) | {r['golden_steps']} |",
                      f"| steps with any observation pixel mismatch | {r['obs_mismatched_steps']} |",
                      f"| max abs. logit difference (CPU) | {r['max_abs_logit_diff']:.1e} |",
                      f"| max abs. value difference (CPU) | {r['max_abs_value_diff']:.1e} |",
                      *([f"| max abs. logit difference on GPU ({r['gpu']}, cuDNN TF32 {'on' if r['cudnn_allow_tf32'] else 'off'}, "
                         f"as in data collection) | {r['max_abs_logit_diff_gpu']:.1e} |"] if "max_abs_logit_diff_gpu" in r else []),
                      f"| reference stack | {r['reference_stack']} |"])


def ground_truth_table(r: dict) -> str:
    return "\n".join(["| validation (discovery games, sticky actions) | value |", "|---|---|",
                      f"| agent steps checked | {r['steps']} ({r['games']} games) |",
                      f"| RAM edible bit (bit 7 of ram[1+i]) vs blue sprite pixels, per ghost-step | {_pct(r['edible_bit_vs_blue_pixels_agreement'])} |",
                      f"| frightened timer ram[116] > 0 vs any ghost edible | {_pct(r['timer_vs_any_edible_agreement'])} |",
                      f"| eaten pellets at Ms. Pac-Man's lattice node ({r['pellet_events']} events) | {_pct(r['pellet_eaten_at_player_node'])} |",
                      f"| steps in control (position changed between t−1 and t or t and t+1; excludes death, ready, level transitions and standstills) | {_pct(r['in_control_fraction'])} |",
                      f"| distinct maze layouts seen | {r['maze_layouts']} |",
                      *([f"| edible-bit vs blue-pixel disagreements ({r['edible_disagreements']} ghost-steps): bit set but no blue pixels | {_pct(r['disagree_bit_without_blue'])} |",
                         f"| ... median countdown (low 6 bits of ram[116]) at a disagreement / share at ≤ 10 (all edible ghost-steps: {_pct(r['edible_share_ticks_le_10'])}) | {r['disagree_median_ticks']:.0f} / {_pct(r['disagree_share_ticks_le_10'])} |",
                         f"| countdown start value when a pill is eaten in normal mode ({r['timer_starts']} pills) | {r['timer_start_min']}–{r['timer_start_max']} |",
                         f"| countdown drop per 4 agent steps (modal value, share) | {r['timer_drop_mode_per_4_steps']} ({_pct(r['timer_drop_mode_share'])}) |",
                         f"| frightened steps with the upper bits of ram[116] set | {_pct(r['timer_upper_bits_share_of_frightened_steps'])} |"]
                        if "edible_disagreements" in r else [])])


def conjunction_table(r: dict) -> str:
    rows = ["| explanatory variable(s) (exploratory, post hoc) | median R² | units with R² > 0.3 | units with R² > 0.5 |",
            "|---|---|---|---|"]
    for k, v in r["models"].items():
        rows.append(f"| {k} | {_f(v['median_r2'])} | {_pct(v['frac_gt_0.3'])} | {_pct(v['frac_gt_0.5'])} |")
    return "\n".join(rows)


def pilot_table(r: dict) -> str:
    rows = ["| intervention (discovery pilot, paired games) | targeted metric | baseline → steered | Δ [95% CI] | Δ return | Δ deaths / 1k |",
            "|---|---|---|---|---|---|"]
    for c in r["candidates"]:
        e, ret, dth = c["effects"][c["metric"]], c["effects"]["return"], c["effects"]["deaths_per_1k"]
        rows.append(f"| `{c['name']}` | {c['metric']} | {_f(e.get('base_mean'))} → {_f(e.get('arm_mean'))} | "
                    f"{_f(e.get('delta'))} [{_f(e['ci'][0])}, {_f(e['ci'][1])}] | {_f(ret.get('delta'), 0)} | {_f(dth.get('delta'), 2)} |")
    return "\n".join(rows)


def screen_table(r: dict) -> str:
    rows = ["| rank | conv3 channel @ cell | Δ P(move toward cell) at junctions | dose (p99) |", "|---|---|---|---|"]
    for k, x in enumerate(r["most_repelling"][:5] + r["most_attracting"][:5]):
        rows.append(f"| {'repel' if k < 5 else 'attract'} {k % 5 + 1} | ch {x['channel']} @ ({x['cell'][0]}, {x['cell'][1]}) | "
                    f"{100 * x['attraction_junction']:+.1f} pp | {x['dose']:.1f} |")
    return "\n".join(rows)


def _h3_strength_note() -> str:
    """Post-hoc caveat for the conv3 rule: is the rule-selected patch also the strongest perturbation at its cell?"""
    ranks = []
    for spec in MODELS.values():
        sp = _load(f"specificity_{spec.name}") or {"candidates": {}}
        ranks += [(spec.name, v["open_loop"]["kl_rank"]) for v in sp["candidates"].values() if v["site"] == "conv3"]
    if not ranks:
        return ""
    return (" Post hoc (`specificity` phase): the conv3 rule picks the most repelling patch of the open-loop screen, and "
            "that patch's open-loop KL ranks " + ", ".join(f"{r} of 64 ({a})" for a, r in ranks) + " among the channels at "
            f"its cell, so the 63 null channels are {'all' if all(r == 1 for _, r in ranks) else 'mostly'} weaker "
            "open-loop perturbations; beating them does not show that the effect is specific to that channel's content.")


# ------------------------------------------------------------------------------------- summary figures
REPO_URL = "github.com/BurnyCoder/pacman-reinforcement-learning-neuron-mechanistic-interpretability"
AUTHOR = 'Libor "Burny" Burian · Hypercurious Lab'


def _return_rows() -> list[dict]:
    """Game-score effect of every frozen candidate of every agent (confirm_<agent>.json, paired held-out games)."""
    rows = []
    for spec in MODELS.values():
        for r in (_load(f"confirm_{spec.name}") or {"candidates": []})["candidates"]:
            e = r["effects"]["return"]
            rows.append({"agent": spec.name, "label": spec_name(r["spec"]), "base": e["base_mean"], "arm": e["arm_mean"],
                         "delta": e["delta"], "ci": e["ci"], "n": e["n"]})
    return rows


def summary_figures(nums: dict[str, str]) -> None:
    """Architecture diagram, score graph, X/Twitter summary card and conference poster. Every number they show
    comes from results/*.json, through `nums` or the loaded result files (no hand-typed results)."""
    viz.architecture_diagram(FIGURES_DIR / "architecture.png")
    rows = _return_rows()
    h1, conf = _load("h1_appo_1111"), _load("confirm_appo_1111")
    if not (rows and h1 and conf):
        return
    viz.returns_bars(rows, FIGURES_DIR / "returns_all_agents.png")
    c3 = next(r for r in conf["candidates"] if r["spec"]["site"] == "conv3")  # the frozen conv3 candidate
    fc = next(r for r in conf["candidates"] if r["spec"]["site"] == "fc")  # the frozen fc candidate
    k3, k4 = f"appo_1111:{c3['name']}", f"appo_1111:{fc['name']}"
    rule3 = nums[f"h3:{c3['name']}"]  # replication verdict of the conv3 selection rule
    rule4 = nums[f"h3:{fc['name']}"]  # replication verdict of the fc selection rule
    e3 = c3["effects"][c3["metric"]]
    sets = h1["sets"]
    verdicts = ", ".join(f"{s.name[5:]} {nums[f'{s.name}:h1_verdict']}" for s in MODELS.values())
    card = {
        "title": "Are an RL agent's neurons \"already clean\"? Can single units steer it?",
        "subtitle": "Three Ms. Pac-Man agents trained on game reward only · RAM ground truth · preregistered tests on "
                    "held-out games",
        "titles": ["Labels: almost no neuron has one main job (agent 1111, held-out)",
                   "Steering: one conv3 unit passes the preregistered test",
                   "...but no intervention is clean: every one lowers the score"],
        "h1": {"labels": ["trained agent", "random directions", "non-neg. mixtures", "untrained network"],
               "values": [sets[k]["clean_frac"] for k in NAMES], "ci": [sets[k]["ci"] for k in NAMES],
               "caption": f"H1 (agent vs random directions): {verdicts}. Exploratory: a place × heading lookup gives a "
                          f"median R² of {nums['appo_1111:place_heading_median']} per neuron, the best single feature "
                          f"{nums['appo_1111:median_best_disc']}."},
        "steer": {"label": spec_name(c3["spec"]), "delta": e3["delta"], "ci": e3["ci"], "null": c3["null_deltas"],
                  "q95": c3["sign"] * c3["null_q95_signed"], "xlabel": "Δ approach toward the cell's target node",
                  "caption": f"Approach {nums[f'{k3}:base']} → {nums[f'{k3}:arm']}, Holm p {nums[f'{k3}:p']} "
                             f"(permutation floor); larger than all {nums[f'{k3}:null_n']} other channels at that cell. "
                             f"The frozen selection rule {rule3} in agents 2222 and 3333."},
        "returns": {"labels": [f"{r['agent'][5:]} {r['label']}" for r in rows], "delta": [r["delta"] for r in rows],
                    "ci": [r["ci"] for r in rows],
                    "caption": f"Post hoc, the conv3 effect is not local: the steered cell's drop ranks "
                               f"{nums[f'{k3}:spec_rank']} cells, and the patch is the strongest perturbation at its "
                               f"cell (KL rank {nums[f'{k3}:spec_kl_rank']})."},
        "footer": f"{AUTHOR} · {REPO_URL}"}
    viz.summary_card(card, FIGURES_DIR / "summary_card.png")
    f = FIGURES_DIR
    viz.poster({
        "title": "Ms. Pac-Man neuron microscope: are reward-trained RL neurons \"already clean\", and can single units "
                 "steer the agent?",
        "authors": AUTHOR,
        "footer": f"Code, paper, microscope: {REPO_URL} · Hugging Face: {nums.get('hf_collection', '')}",
        "columns": [
            [{"heading": "Question", "text": [
                "Goodfire argues that trained networks' neurons are already largely interpretable (\"one main job\" "
                "per neuron pole). Does that hold for an agent that learned Atari Ms. Pac-Man from game reward only?",
                "Atari RAM gives the exact game state, so each neuron can be compared with ground truth, and steering "
                "can be tested causally in closed-loop play."]},
             {"heading": "Method", "text": [
                 "Three public Sample Factory APPO agents (seeds 1111, 2222, 3333), rebuilt in plain PyTorch: "
                 f"observations bit-exact, logits within {nums['fid_logit']} on CPU.",
                 "Audit (H1): out-of-sample R² of every alive fc neuron from 40 RAM features, single vs all; controls: "
                 "random directions, non-negative unit mixtures, an untrained network.",
                 "Steering (H2): frozen candidates on held-out games, paired by seed with the unsteered baseline and "
                 "compared with null units given the same edit. Replication (H3): frozen selection rules on agents "
                 "2222 and 3333. All preregistered."], "image": f / "architecture.png"}],
            [{"heading": "H1: is each neuron \"one job\"?", "text": [
                f"One-job fraction (held-out, agent 1111): agent {nums['appo_1111:h1_agent']}, random directions "
                f"{nums['appo_1111:h1_random_dirs']}, untrained network {nums['appo_1111:h1_untrained']}.",
                f"H1: {verdicts}. The 1111 pass rests on {nums['appo_1111:h1_n_clean:agent']} neurons.",
                f"Exploratory: place × heading explains a median R² of {nums['appo_1111:place_heading_median']}; "
                f"gradient boosting on all features {nums['appo_1111:median_all_disc']}. Neurons are well explained by "
                "game state, just not by one variable."], "image": f / "clean_fraction_appo_1111.png"},
             {"heading": "Not \"already clean\" for this agent", "text": [
                 "Random directions in the same layer are about as (un)clean, and the untrained network scores higher "
                 f"because its one-job units follow the maze ({nums['appo_1111:clean_feat:untrained']})."],
              "image": f / "r2_scatter_appo_1111.png"}],
            [{"heading": "H2: one conv3 unit passes", "text": [
                f"Setting {spec_name(c3['spec'])} to its p99 lowers approach toward that cell's target node: "
                f"{nums[f'{k3}:base']} → {nums[f'{k3}:arm']}, Holm p {nums[f'{k3}:p']}, beyond all "
                f"{nums[f'{k3}:null_n']} null channels.",
                f"Zero-ablating fc {fc['spec']['units'][0]} cuts \"move up toward an edible ghost\" {nums[f'{k4}:sec']}, but its "
                f"preregistered metric (ghosts per pill) {nums[f'{k4}:base']} → {nums[f'{k4}:arm']} fails."],
              "image": f / f"steer_appo_1111_{c3['name']}.png"},
             {"heading": "...but the effect is not local", "text": [
                 f"Post hoc: the steered cell's drop ranks {nums[f'{k3}:spec_rank']} cells; the agent vacates the "
                 f"{nums[f'{k3}:spec_vacated']}, not the steered quadrant; open-loop KL rank "
                 f"{nums[f'{k3}:spec_kl_rank']}."], "image": f / f"specificity_appo_1111_{c3['name']}.png"}],
            [{"heading": "H3: replication", "text": [
                f"Most-repelling-patch rule: {rule3}. Ghost-hunting ablation rule: {rule4}.",
                "Only agent 3333 clearly leaves the steered region (right third of the maze "
                f"{nums['appo_3333:c3_ch46_cell56:spec_region:right_third']})."],
              "image": f / "specificity_appo_3333_c3_ch46_cell56.png", "max_h": 0.24},
             {"heading": "Side effects", "text": ["Every frozen intervention lowers the game score."],
              "image": f / "returns_all_agents.png"},
             {"heading": "Takeaways", "text": [
                 "Single game facts are not how these neurons are organised; one-job counts against a feature "
                 "dictionary are a weak proxy for meaningful selectivity.",
                 "Beating matched null units is necessary but not sufficient: the passing patch is also the "
                 "strongest perturbation at its cell."]}]]},
        FIGURES_DIR / "poster.png")


# ------------------------------------------------------------------------------------------------- driver
def generate() -> None:
    blocks: dict[str, str] = {"models": models_table()}
    nums: dict[str, str] = {}
    if hf := _load("hf_publish"):
        nums["hf_collection"], nums["hf_dataset"] = hf["collection"], hf["dataset"]
    if fid := _load("fidelity"):
        blocks["fidelity"] = fidelity_table(fid)
        nums["fid_logit"] = f"{fid['max_abs_logit_diff']:.1e}"
        nums["fid_steps"] = str(fid["golden_steps"])
        if "max_abs_logit_diff_gpu" in fid:
            nums["fid_logit_gpu"] = f"{fid['max_abs_logit_diff_gpu']:.1e}"
    for spec in MODELS.values():
        name = spec.name
        if gt := _load(f"ground_truth_{name}"):
            blocks[f"ground_truth_{name}"] = ground_truth_table(gt)
            nums[f"{name}:edible_agree"] = _pct(gt["edible_bit_vs_blue_pixels_agreement"])
            if "edible_disagreements" in gt:
                nums[f"{name}:gt_bit_without_blue"] = _pct(gt["disagree_bit_without_blue"])
                nums[f"{name}:gt_dis_median_ticks"] = f"{gt['disagree_median_ticks']:.0f}"
                nums[f"{name}:gt_dis_le10"] = _pct(gt["disagree_share_ticks_le_10"])
                nums[f"{name}:gt_edible_le10"] = _pct(gt["edible_share_ticks_le_10"])
                nums[f"{name}:gt_timer_start"] = f"{gt['timer_start_min']}–{gt['timer_start_max']}"
                nums[f"{name}:gt_timer_drop"] = str(gt["timer_drop_mode_per_4_steps"])
                nums[f"{name}:gt_timer_upper"] = _pct(gt["timer_upper_bits_share_of_frightened_steps"])
                nums[f"{name}:gt_timer_agree"] = f"{100 * gt['timer_vs_any_edible_agreement']:.2f}%"
        if cj := _load(f"conjunctions_{name}"):
            blocks[f"conjunctions_{name}"] = conjunction_table(cj)
            nums[f"{name}:place_heading_median"] = _f(cj["models"]["place x heading"]["median_r2"], 2)
            nums[f"{name}:place_heading_frac"] = _pct(cj["models"]["place x heading"]["frac_gt_0.3"])
        if cs := _load(f"conv3_states_{name}"):
            for f, v in cs["states"].items():
                au = np.array(v["auroc"])
                c = int(np.argmax(np.abs(au - 0.5)))
                nums[f"{name}:c3_{f}"] = f"channel {c} (AUROC {au[c]:.2f})"
                nums[f"{name}:c3_ch20_{f}"] = f"{au[20]:.2f}"
        if pl := _load(f"pilot_{name}"):
            blocks[f"pilot_{name}"] = pilot_table(pl)
            for c in pl["candidates"]:
                for mt, e in c["effects"].items():
                    if "delta" in e:
                        nums[f"{name}:pilot:{c['name']}:{mt}"] = f"{_f(e['base_mean'])} → {_f(e['arm_mean'])} (Δ {_f(e['delta'])} [{_f(e['ci'][0])}, {_f(e['ci'][1])}])"
        if ds := _load(f"dose_screen_{name}"):
            for lab, v in ds["doses"].items():
                nums[f"{name}:dose:{lab}"] = f"{100 * v['strongest_repel']:+.1f} pp"
                nums[f"{name}:dose_unit:{lab}"] = f"channel {v['channel']} at ({v['cell'][0]}, {v['cell'][1]})"
        if sc := _load(f"screen_{name}"):
            blocks[f"screen_{name}"] = screen_table(sc)
        st, st0 = _load(f"stochasticity_{name}"), _load(f"stochasticity_{name}_nosticky")
        if st and st0:
            nums[f"{name}:div_nosticky"] = f"{st0['median_divergence']:.0f}"
            nums[f"{name}:div_sticky"] = f"{st['median_divergence']:.0f}"
            nums[f"{name}:distinct_starts"] = str(st["distinct_start_states"])
        co, co0 = _load(f"collect_{name}_discovery"), _load(f"collect_{name}_discovery_nosticky")
        if co:
            nums[f"{name}:score_sticky"] = f"{np.mean(co['scores']):.0f}"
        if co0:
            nums[f"{name}:score_nosticky"] = f"{np.mean(co0['scores']):.0f}"
        if audit := _load(f"audit_{name}"):
            al = [u for u in audit["fc_units"] if u["alive"]]
            nums[f"{name}:alive"] = str(len(al))
            nums[f"{name}:dead"] = str(len(audit["fc_units"]) - len(al))
            nums[f"{name}:never_fire"] = str(sum(u["frac_active"] == 0 for u in audit["fc_units"]))
            nums[f"{name}:median_active"] = _pct(float(np.median([u["frac_active"] for u in al])))
            for u in audit["fc_units"]:  # activity of the units named in the text (candidates, positive control)
                nums[f"{name}:fc{u['unit']}:active"] = _pct(u["frac_active"])
            obj = [(v, k, c["channel"]) for c in audit["conv3_channels"] for k, v in c["auroc"].items() if v == v]
            v, k, c = max(obj)
            nums[f"{name}:c3_best_obj"] = f"{v:.2f} (channel {c}, {k})"
            nums[f"{name}:clean_disc"] = str(sum(u["clean"] for u in al))
            nums[f"{name}:median_best_disc"] = _f(audit["summary"]["agent"]["median_best_r2"], 2)
            nums[f"{name}:median_all_disc"] = _f(audit["summary"]["agent"]["median_r2_all"], 2)
            blocks[f"audit_{name}"] = clean_table(audit["summary"], "discovery split-half, exploratory")
            viz.clean_fraction_bars(audit["summary"], FIGURES_DIR / f"clean_fraction_discovery_{name}.png",
                                    f"{name}: one-job neurons vs controls (discovery, exploratory)")
        if h1 := _load(f"h1_{name}"):
            for k in NAMES:
                nums[f"{name}:h1_{k}"] = _pct(h1["sets"][k]["clean_frac"])
            dv = h1["sets"]["agent"]["diff_vs_random_dirs"]
            obs = h1["sets"]["agent"]["clean_frac"] - h1["sets"]["random_dirs"]["clean_frac"]  # observed difference
            nums[f"{name}:h1_diff"] = f"{_pct(obs)} [{_pct(dv['ci'][0])}, {_pct(dv['ci'][1])}]"
            nums[f"{name}:n_start_groups"] = str(h1["n_start_groups"])
            nums[f"{name}:h1_verdict"] = "supported" if h1["H1_supported"] else "not supported"
            blocks[f"h1robust_{name}"] = h1_robustness_table(h1)
            for k in ("agent", "random_dirs"):
                nums[f"{name}:sweep_0.3_0.5:{k}"] = _pct(h1["sets"][k]["threshold_sweep"]["0.3_0.5"])
            for k in NAMES:
                v = h1["sets"][k]
                nums[f"{name}:h1_n_clean:{k}"] = f"{round(v['clean_frac'] * v['units'])} of {v['units']}"
            for k in ("nonneg_mix", "untrained"):  # secondary controls (b), (c): reported, not part of the verdict
                dv = h1["sets"]["agent"][f"diff_vs_{k}"]
                obs = h1["sets"]["agent"]["clean_frac"] - h1["sets"][k]["clean_frac"]
                nums[f"{name}:h1_diff_{k}"] = f"{_pct(obs)} [{_pct(dv['ci'][0])}, {_pct(dv['ci'][1])}]"
            blocks[f"h1_{name}"] = clean_table(h1["sets"], "held-out, confirmatory") + \
                f"\n\nH1 test (agent minus random directions): {nums[f'{name}:h1_diff']}; H1 {nums[f'{name}:h1_verdict']}. " \
                f"One-job units: agent {nums[f'{name}:h1_n_clean:agent']}, random directions " \
                f"{nums[f'{name}:h1_n_clean:random_dirs']}. Secondary controls (not part of the verdict): agent minus " \
                f"non-negative mixtures {nums[f'{name}:h1_diff_nonneg_mix']}; agent minus untrained network " \
                f"{nums[f'{name}:h1_diff_untrained']}."
            viz.clean_fraction_bars(h1["sets"], FIGURES_DIR / f"clean_fraction_{name}.png",
                                    f"{name}: one-job neurons vs controls (held-out)")
            viz.r2_scatter({"trained agent": (np.array(h1["sets"]["agent"]["r2_all"]), np.array(h1["sets"]["agent"]["best_r2"])),
                            "random directions": (np.array(h1["sets"]["random_dirs"]["r2_all"]),
                                                  np.array(h1["sets"]["random_dirs"]["best_r2"]))},
                           FIGURES_DIR / f"r2_scatter_{name}.png", f"{name}: is each unit explained by one feature?")
        if (occ := _load(f"occupancy_{name}")) and (frame_f := RESULTS_DIR.parent / "figures" / "maze_frame.npy").exists():
            for cname, o in occ["candidates"].items():
                viz.occupancy_maps(np.load(frame_f), np.array(o["baseline"]), np.array(o["steered"]), tuple(o["cell"]),
                                   FIGURES_DIR / f"occupancy_{name}_{cname}.png",
                                   f"{name}: where the agent goes, with and without {cname} (held-out, outlined: patched cell)")
        if at := _load(f"attribution_{name}"):
            blocks[f"attribution_{name}"] = attribution_table(at)
            for cname, v in at["candidates"].items():
                tf = DATA_DIR / "analysis" / f"topframe_{name}_{cname}.npy"
                if tf.exists():
                    viz.occlusion_overlay(np.load(tf), np.array(v["occlusion"]), FIGURES_DIR / f"occlusion_{name}_{cname}.png",
                                          f"{name}: {v['label']}", at["occlusion_patch"], at["occlusion_stride"])
                for f, d in v.get("label_checks", {}).items():
                    nums[f"{name}:{cname}:auroc:{f}"] = _f(d["stratified_auroc"], 2)
                    nums[f"{name}:{cname}:uniq:{f}"] = _f(v["unique_r2"].get(f), 3)
        if cc := _load(f"claim_checks_{name}"):
            for k, v in cc["best_features"].items():
                top, cnt = v["top"][0]
                nums[f"{name}:best_feat:{k}"] = f"{top} for {cnt} of {v['units']}"
                n_pel = dict(v["top"]).get("n_pellets", 0)
                nums[f"{name}:best_feat_pellets:{k}"] = f"{n_pel} of {v['units']}"
                if "clean_top" in v:  # the single feature that the set's one-job units follow
                    nums[f"{name}:clean_feat:{k}"] = ("none" if not v["clean_top"] else ", ".join(
                        f"{f} for {n}" for f, n in v["clean_top"]) + f" of {v['clean_units']}")
            for cname, v in cc["candidates"].items():
                key = f"{name}:{cname}"
                nums[f"{key}:fright_active"] = _pct(v["frightened_share_when_active"])
                nums[f"{key}:fright_base"] = _pct(v["frightened_base_rate"])
                nums[f"{key}:near_peak"] = f"{_pct(v['player_near_peak_share'])} of its {v['occlusion_top_states']} top states"
                nums[f"{key}:peak_dist"] = f"{v['player_to_peak_median_px']:.1f} px"
                nums[f"{key}:top_repeat"] = (f"{_pct(v['top_states_share_within_10_steps_of_median'])} of them within 10 steps "
                                             f"of step {v['top_states_step_median']:.0f}, from {v['top_states_distinct_games']} games")
            m = cc["fright_timer_mask"]
            nums[f"{name}:mask_max_gain"] = _f(m["max_gain"], 3)
            nums[f"{name}:mask_beats_best"] = str(m["units_where_masked_beats_best_feature"])
            nums[f"{name}:mask_newly_clean"] = str(m["units_newly_clean_if_masked"])
        if sp := _load(f"specificity_{name}"):
            blocks[f"specificity_{name}"] = specificity_tables(sp)
            nums.update(specificity_numbers(name, sp))
            frame_f = FIGURES_DIR / "maze_frame.npy"
            cells = {c["name"]: c["spec"].get("cell") for c in _load(f"confirm_{name}")["candidates"]}
            for cname, v in sp["candidates"].items():
                if v["site"] == "conv3" and frame_f.exists():
                    viz.cell_delta_heatmap(np.load(frame_f), np.array(v["cells"]["approach_delta"]), tuple(cells[cname]),
                                           FIGURES_DIR / f"specificity_{name}_{cname}.png",
                                           f"{name}: {v['label']} (post hoc, held-out)")
        if aa := _load(f"aa_control_{name}"):
            nums[f"{name}:aa_identical"] = f"{aa['identical_action_sequences']} of {aa['games']}"
        if ot := _load(f"offtarget_{name}"):
            blocks[f"offtarget_{name}"] = offtarget_bh_table(ot) + NL + NL + p_floor_note()
        if conf := _load(f"confirm_{name}"):
            note = p_floor_note(len(conf["candidates"]))
            pc = conf.get("positive_control")
            au = _load(f"audit_{name}")
            if pc and au:
                cand = _load("candidates") or {}
                n_pc = (cand.get("positive_control") or {}).get("spec", {}).get("units", [None])[0]
                fa = next((u["frac_active"] for u in au["fc_units"] if u["unit"] == n_pc), None)
                note += (f" The positive control's frozen label says \"constant logit bias\": clamping unit n to v shifts the "
                         f"logits by (v − h_n(s))·W_π[:, n], which is constant only on steps where the unit is inactive "
                         f"(fc {n_pc}: active on {_pct(fa)} of in-control discovery steps).")
            blocks[f"steer_{name}"] = steering_table(conf) + NL + NL + note
            nums[f"{name}:h2_verdict"] = "supported" if conf["H2_supported"] else "not supported"
            for r in conf["candidates"]:
                e = r["effects"][r["metric"]]
                if "delta" not in e:
                    continue
                key = f"{name}:{r['name']}"
                nums[f"{key}:base"], nums[f"{key}:arm"] = _f(e["base_mean"]), _f(e["arm_mean"])
                nums[f"{key}:delta"] = f"{_f(e['delta'])} [{_f(e['ci'][0])}, {_f(e['ci'][1])}]"
                nums[f"{key}:p"] = _f(r.get("p_holm"), 4)
                nums[f"{key}:pass"] = "passes" if r.get("passes_H2") else "fails"
                nd = np.array(r["null_deltas"], float)
                if len(nd):
                    nums[f"{key}:null_mean"] = _f(float(nd.mean()))
                    nums[f"{key}:null_n"] = str(len(nd))
                    nums[f"{key}:null_ge"] = str(int((r["sign"] * nd >= r["sign"] * e["delta"]).sum()))
                    nums[f"{key}:null_best"] = _f(float(nd[np.argmax(r["sign"] * nd)]), 4)
                    nums[f"{key}:delta4"] = _f(e["delta"], 4)
                for k2 in ("return", "deaths_per_1k", "pellets_per_1k"):
                    x = r["effects"][k2]
                    if "delta" in x:
                        nums[f"{key}:{k2}"] = f"{_f(x['delta'], 1 if k2 != 'return' else 0)} [{_f(x['ci'][0], 1 if k2 != 'return' else 0)}, {_f(x['ci'][1], 1 if k2 != 'return' else 0)}]"
                if r.get("secondary") and "delta" in r["secondary"]:
                    s2 = r["secondary"]
                    nums[f"{key}:sec"] = f"{_f(s2['base_mean'])} → {_f(s2['arm_mean'])} (Δ {_f(s2['delta'])} [{_f(s2['ci'][0])}, {_f(s2['ci'][1])}])"
                viz.effect_vs_null([{"label": r["label"], "delta": e["delta"], "ci": e["ci"], "null": r["null_deltas"],
                                     "q95": r["sign"] * r["null_q95_signed"]}],
                                   FIGURES_DIR / f"steer_{name}_{r['name']}.png", f"{name}: {r['label']}",
                                   f"Δ {r['metric']} (steered − baseline, paired by game seed)")
    # post-hoc dependence check across agents: ICC range, and the preregistered pass closest to failing after the
    # design-effect adjustment
    dep = [(spec.name, c, v["dependence"]) for spec in MODELS.values() if (sp := _load(f"specificity_{spec.name}"))
           for c, v in sp["candidates"].items()]
    if dep:
        iccs = [d["icc"] for _, _, d in dep]
        nums["spec_icc_range"] = f"{min(iccs):.3f}–{max(iccs):.3f}"
        nums["spec_clusters"] = str(_load(f"specificity_{dep[0][0]}")["start_clusters"]["n"])
        passed = [(a, c, d) for a, c, d in dep
                  if next(r for r in _load(f"confirm_{a}")["candidates"] if r["name"] == c)["passes_H2"]]
        a, c, d = max(passed, key=lambda x: x[2]["p_holm_cluster_adjusted"])
        nums["spec_closest_pass"] = f"{c} in {a} (cluster-adjusted Holm p {_f(d['p_holm_cluster_adjusted'], 4)})"
        nums["spec_passes_survive"] = ("every preregistered pass stays below 0.05" if
                                       all(d["p_holm_cluster_adjusted"] < 0.05 for _, _, d in passed) else
                                       "not every preregistered pass stays below 0.05")
    # H3 (preregistration §7): a frozen rule replicates if the rule-selected unit passes criteria 1-2 in BOTH
    # replication agents; within-agent Holm p-values are additionally Holm-corrected over the two agents.
    from pacneuron.stats import holm
    rules = {"fc453_ablate": "zero-ablate the fc unit most needed for approaching edible ghosts",
             "c3_ch18_cell56": "set the most repelling conv3 (channel, cell) to its p99"}
    rows = ["| rule (frozen on agent 1111) | agent | selected unit | primary metric Δ [95% CI] | Holm p (within agent) | "
            "null units at least as strong | passes |", "|---|---|---|---|---|---|---|"]
    verdict = {}
    for rule, desc in rules.items():
        ps, ok = [], []
        for a in ("appo_2222", "appo_3333"):
            conf = _load(f"confirm_{a}")
            if not conf:
                continue
            r = next(c for c, cf in zip(conf["candidates"], _load(f"candidates_{a}")["candidates"]) if cf.get("rule") == rule)
            e = r["effects"][r["metric"]]
            nd = np.array(r["null_deltas"], float)
            ps.append(r["p_holm"])
            ok.append(bool(r["passes_H2"]))
            rows.append(f"| {desc} | {a} | {r['label']} | {_f(e['delta'])} [{_f(e['ci'][0])}, {_f(e['ci'][1])}] | "
                        f"{_f(r['p_holm'], 4)} | {int((r['sign'] * nd >= r['sign'] * e['delta']).sum())} of {len(nd)} | "
                        f"{'yes' if r['passes_H2'] else 'no'} |")
        if len(ok) == 2:
            verdict[rule] = all(ok) and bool((holm(ps) < 0.05).all())
            nums[f"h3:{rule}"] = "replicates" if verdict[rule] else "does not replicate"
    blocks["h3"] = "\n".join(rows) + NL + NL + (
        "A rule replicates if its unit passes H2 criteria 1-2 in both agents and the within-agent Holm p-values stay "
        "< 0.05 after a further Holm correction over the two agents (preregistration §7, \"Holm over seeds\"). "
        "Preregistration §7 defines H3 only for candidates that passed H2; fc 453 failed H2 in agent 1111, so the "
        "fc-ablation rule's replication is exploratory. " + p_floor_note(2) + _h3_strength_note())
    summary_figures(nums)
    for path in _targets():
        if path.exists():
            text = path.read_text(encoding="utf-8")
            new = text
            for key, body in blocks.items():
                new = inject(new, key, body)
            new = inject_inline(new, nums)
            if new != text:
                path.write_text(new, encoding="utf-8")
    (RESULTS_DIR / "report_numbers.json").write_text(json.dumps(nums, indent=1, ensure_ascii=False), encoding="utf-8")
