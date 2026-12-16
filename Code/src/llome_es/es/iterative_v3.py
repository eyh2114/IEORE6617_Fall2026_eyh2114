"""Iterative ES with pairwise common random numbers and improvement-potential prompts (M4D-V3): the round loop of three arms.

The loop of ``iterative_v2`` (read its docstring first: arms, phases, files,
resume) with two changes to the ES stage and one more evaluation of the mean.
The reward, the model, the rank-scaling parameterization, the update rule and
the refinement, acquisition and archive stages are those of M4D-V2.

**Pairwise common random numbers (phase B).** In M4D-V2 one decoding seed
served the whole population, so every perturbed model was sampled with the
same random numbers. Here a decoding seed belongs to one antithetic pair: for
direction ``i`` and decoding replicate ``r`` the two signs are evaluated under
the same seed, a function of ``(master seed, stream, round, i, r)`` in which
the sign does not enter, and no other pair has that seed. Every direction has
``replicates`` (two) such pairs, each generating ``train_candidates`` (one)
candidate per prompt and sign. The directions are those of M4D-V2 (the
``direction`` stream is unchanged), and they and the decoding seeds are the
same in the arms ``es`` and ``fixed_center``.

What a common seed gives. ``sampling.generate_texts`` seeds the generator
immediately before a generation call, and a call's batches are the same for
every model (the same prompts in the same order). The two signs therefore draw
from the same stream of random numbers at the same positions of the same
batches. While the two models' token distributions agree, they pick the same
tokens; once a pair of outputs has diverged at a token, the later draws of
that sequence are still the same numbers but are applied to different
distributions. The coupling is a variance-reduction device for the pair, not a
guarantee of token-wise equal outputs.

The frozen arm has no pairs: its population phase is the same number of
evaluations of the SFT model, each under a seed of its own
(``frozen_population``). Seeds are not shared there to imitate the pairs.

**The gradient (phase C).** With ``D[i, r] = J+[i, r] - J-[i, r]`` the
difference of the two signs' mean positive improvement over the panel,

    g_r = sum_i D[i, r] eps_i / (2 m sigma),      g = (g_1 + ... + g_R) / R,

and the update is the one of M4D-V2, ``z + update_rms * g / rms(g)``: the
replicate gradients are averaged as they are, not normalized one by one. A
zero ``g`` is a recorded no-op, a nonfinite one stops the run. Both replicate
gradients, their norms, their cosine (undefined when one is zero), the
correlation of the directions' differences between the replicates, the overlap
of the prompts that carry a difference, the cohort decomposition of ``g`` and
its component along a uniform rescaling of the adapter are recorded. There is
no confidence scaling, momentum, adaptive step, reward shaping or covariance.

**The training panel.** Round 1 is M4D-V2's uniform draw from the feasible
initial archive (the same seed, hence the same panel). From round 2 on the
cohorts R, E and H keep their quotas, each split into slots for
improvement-eligible prompts and unrestricted slots
(``panels.select_potential_panel``): a feasible sequence is eligible when the
arm's own cumulative archive holds a strictly fitter feasible sequence within
Hamming distance 4, with a fallback to 8 (``eligibility.improvement_potential``,
on the neighbourhood search of the SFT and MargE pair construction). Draws are
uniform; a larger known gain does not make a prompt more likely. The fitter
neighbour recorded with a prompt is diagnostic metadata: it is never shown to
the model. No mutant is generated and no oracle call is made to select prompts.

**The mean (phases A, S, D, T).** The committed mean is evaluated on the panel
before and after the update at the training temperature (A and D, one seed)
and at the search temperature (S and T, another seed). Both pairs are in-batch
learning diagnostics on the prompts that gave the gradient; their seeds are
independent of the population's.

Phases of a round, in order: panel, A, S, B, C, D, T, F, G, H, I. A run can be
stopped on purpose after A, S, half of the population (``Bhalf``), B, D, T, G,
H or the commit.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, ClassVar, Mapping, Sequence

import numpy as np
import torch

from . import cohorts as cohort_math
from .eligibility import ELIGIBILITY_VERSION, RADII, improvement_potential
from .evaluator import DecodingConfig
from .iterative import REWARD, SEED_DERIVATION, mean_positive_improvement, paired_change, policy_metrics
from .iterative_v2 import ARMS, CONTINUATION, SEED_POLICY, SELECTION_METHOD, V2_SEED_STREAMS, IterativeESV2, Stopped, V2Settings, prompt_table
from .panels import COHORTS, POTENTIAL_PANEL_VERSION, select_potential_panel
from .provenance import ProvenanceArchiveV3, sequence_id

#: The substreams of M4D-V2, then those this loop adds. Never reorder, only append: a shared stream gives the same seed in both loops.
V3_SEED_STREAMS = V2_SEED_STREAMS + ("pairwise_population", "potential_selection")
PHASES = {"A": "mean before the update", "S": "mean before the update at the search temperature", "B": "population", "D": "mean after the update",
          "T": "mean after the update at the search temperature", "G": "refinement (no oracle)", "H": "refinement acquisition"}
#: Where a run can be stopped on purpose. ``Bhalf``: after half of the population's evaluations.
STOP_POINTS = ("A", "S", "Bhalf", "B", "D", "T", "G", "H", "I")
POPULATION_SEED_DERIVATION = "numpy.random.SeedSequence(master, spawn_key=(stream, round, direction, replicate)).generate_state(1)[0]"
LOOP_VERSION = 1


@dataclass(frozen=True)
class V3Settings(V2Settings):
    """The fixed hyperparameters of one arm of M4D-V3: those of ``V2Settings`` and the three below.

    ``population_evaluations`` counts the reward evaluations of phase B: two
    signs times ``replicates`` per direction, or the frozen arm's samples.
    ``quotas`` stay the cohorts' totals; ``eligible_quotas`` is the part of
    each reserved for improvement-eligible prompts.
    """

    replicates: int = 2  # decoding replicates per direction
    eligible_quotas: tuple[int, int, int] = (0, 0, 0)  # of the R, E and H quotas, the slots for improvement-eligible prompts
    radii: tuple[int, ...] = RADII  # Hamming radii of eligibility: the first, then the fallbacks

    STREAMS: ClassVar[tuple[str, ...]] = V3_SEED_STREAMS

    def __post_init__(self) -> None:
        if isinstance(self.replicates, bool) or not isinstance(self.replicates, int) or self.replicates < 2:
            raise ValueError(f"replicates must be an integer of at least 2, got {self.replicates!r}")
        if self.arm in ARMS and self.arm != "frozen" and (not isinstance(self.population_evaluations, int) or self.population_evaluations % (2 * self.replicates)):
            raise ValueError("the population is two signs times the decoding replicates for every direction")
        if (len(self.eligible_quotas) != 3 or len(self.quotas) != 3
                or any(isinstance(e, bool) or not isinstance(e, int) or not 0 <= e <= q for e, q in zip(self.eligible_quotas, self.quotas))):
            raise ValueError("the eligible slots of a cohort are a non-negative integer of at most the cohort's quota")
        if not self.radii or any(isinstance(r, bool) or not isinstance(r, int) or r < 1 for r in self.radii) or list(self.radii) != sorted(set(self.radii)):
            raise ValueError("radii are increasing positive integers")
        super().__post_init__()

    # ---- seeds

    @property
    def directions(self) -> int:
        return self.population_evaluations // (2 * self.replicates)

    def population_seed(self, round: int, direction: int, replicate: int) -> int:
        """The decoding seed of one antithetic pair: both signs of ``direction`` in decoding replicate ``replicate``. The sign does not enter."""
        if not (1 <= round <= self.rounds and 0 <= direction < self.directions and 0 <= replicate < self.replicates):
            raise ValueError("no such round, direction or replicate")
        sequence = np.random.SeedSequence(entropy=self.master_seed, spawn_key=(self.STREAMS.index("pairwise_population"), round, direction, replicate))
        return int(sequence.generate_state(1)[0])

    @property
    def panel_draws(self) -> int:
        """Seeded draws a panel can make from round 2 on: per cohort one per radius, the fill and the unrestricted draw; then the two cross-cohort fallbacks."""
        return len(COHORTS) * (len(self.radii) + 2) + 2

    def seed_schedule(self) -> dict[tuple, int]:
        out: dict[tuple, int] = {}
        for t in range(1, self.rounds + 1):
            for kind in ("mean", "transfer", "diverse_seed_selection", "candidate_selection"):
                out[(kind, t, 0)] = self.seed(kind, t)
            if t == 1:
                out[("selection", 1, 0)] = self.seed("selection", 1)
            else:
                out.update({("potential_selection", t, i): self.seed("potential_selection", t, i) for i in range(self.panel_draws)})
            if self.arm == "frozen":
                out.update({("frozen_population", t, i): self.seed("frozen_population", t, i) for i in range(self.population_evaluations)})
            else:
                out.update({("direction", t, i): self.seed("direction", t, i) for i in range(self.directions)})
                out.update({("pairwise_population", t, i, r): self.population_seed(t, i, r) for i in range(self.directions) for r in range(self.replicates)})
            fn = self.refinement_seed(t)
            for m in range(len(self.modes())):
                for depth in range(1, self.refinement_depth + 1):
                    out[("refinement_decoding", t, m, depth)] = fn(m, depth)
        return out

    # ---- schedule

    def potential_quotas(self) -> dict[str, tuple[int, int]]:
        """Per cohort: (improvement-eligible slots, unrestricted slots)."""
        return {name: (e, q - e) for name, q, e in zip(COHORTS, self.quotas, self.eligible_quotas)}

    def attempts_per_round(self) -> dict[str, int]:
        a = super().attempts_per_round()
        return {"A": a["A"], "S": self.train_prompts * self.transfer_candidates, "B": a["B"], "D": a["D"], "T": a["T"], "G": a["G"]}

    def oracle_upper_bound(self) -> int:
        a = self.attempts_per_round()
        return self.rounds * (a["A"] + a["S"] + a["B"] + a["D"] + a["T"] + self.acquisition_candidates)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "eligible_quotas": list(self.eligible_quotas), "radii": list(self.radii)}

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "V3Settings":
        """From a run configuration (``configs/es/m4d_v3_*.json``). Refuses anything this loop does not implement."""
        arm = config["arm"]
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        p, u, tr, g = config["perturbation"], config["update"], config["training"], config["generation"]
        me, te, rf, aq = config["mean_evaluation"], config["transfer_evaluation"], config["refinement"], config["acquisition"]
        if arm == "frozen":
            if p != {**p, "distribution": "none", "decoding_seeds": "independent"} or set(p) - {"distribution", "evaluations", "decoding_seeds", "note"}:
                raise ValueError("the frozen arm has perturbation.distribution 'none', a number of evaluations and independent decoding seeds")
            if u != {**u, "rule": "none"} or set(u) - {"rule", "note"}:
                raise ValueError("the frozen arm has update.rule 'none'")
            evaluations, replicates, sigma, rms = p["evaluations"], 2, None, None  # the frozen arm has no replicates: every evaluation has a seed of its own
        else:
            if p["distribution"] != "isotropic_gaussian" or p["antithetic"] is not True or p["common_random_numbers"] != "pairwise":
                raise ValueError("only antithetic isotropic Gaussian perturbations with pairwise common random numbers are implemented")
            if (u["rule"], u["gradient"]) != ("normalized_gradient_ascent", "mean_of_replicate_gradients") or u["applied"] is not (arm == "es"):
                raise ValueError("the update is normalized gradient ascent along the mean of the replicate gradients, applied in arm 'es' and recorded without being "
                                 "applied in arm 'fixed_center'")
            replicates = p["decoding_replicates"]
            evaluations, sigma, rms = 2 * p["directions"] * replicates, p["sigma"], u["rms"]
        if tr["reward"] != REWARD:
            raise ValueError(f"the training reward is {REWARD}")
        panel = tr["panel"]
        if panel["policy"] != "improvement_potential" or panel["round_one"] != "uniform_initial_archive" or set(panel["quotas"]) != set(COHORTS):
            raise ValueError("the training panel is the improvement-potential panel with quotas for R, E and H, and a uniform draw from the initial archive in round 1")
        if any(set(panel["quotas"][c]) != {"eligible", "unrestricted"} for c in COHORTS):
            raise ValueError("a cohort's quota names its eligible and its unrestricted slots")
        if (panel["neighbours"], panel["within"]) != ("strictly_fitter_feasible_in_the_arm_archive", "exact_hamming_radius"):
            raise ValueError("eligibility is a strictly fitter feasible sequence of the arm's archive within an exact Hamming radius")
        if te["when"] != "before_and_after_update":
            raise ValueError("the evaluation at the search temperature is made before and after the update")
        if (rf["seed_policy"], rf["continuation"], aq["method"]) != (SEED_POLICY, CONTINUATION, SELECTION_METHOD):
            raise ValueError(f"refinement uses the seed policy {SEED_POLICY!r}, the continuation {CONTINUATION!r} and the selection method {SELECTION_METHOD!r}")
        seed = config["seed"]
        if seed["derivation"] != SEED_DERIVATION or seed["streams"] != list(V3_SEED_STREAMS) or seed["population_derivation"] != POPULATION_SEED_DERIVATION:
            raise ValueError(f"every seed is derived from seed.master by {SEED_DERIVATION!r} over the streams {V3_SEED_STREAMS}; the population's by {POPULATION_SEED_DERIVATION!r}")
        if me["temperature"] != tr["temperature"]:
            raise ValueError("the mean evaluations A and D use the training temperature")
        if tr["candidates_per_prompt"] != 1:
            raise ValueError("a decoding replicate generates one candidate per prompt and sign")
        for temperature in {tr["temperature"], te["temperature"]}:
            DecodingConfig(num_candidates=1, temperature=temperature, max_new_tokens=g["max_new_tokens"], batch_prompts=g["batch_prompts"], top_p=g["top_p"], top_k=g["top_k"],
                           precision=g["precision"])  # refuses an unsupported sampling scheme
        return cls(arm=arm, rounds=config["rounds"], population_evaluations=evaluations, sigma=sigma, update_rms=rms, train_prompts=tr["prompts"],
                   quotas=tuple(sum(panel["quotas"][c].values()) for c in COHORTS), train_candidates=tr["candidates_per_prompt"], mean_candidates=me["candidates_per_prompt"],
                   transfer_candidates=te["candidates_per_prompt"], train_temperature=tr["temperature"], transfer_temperature=te["temperature"], elite_seeds=rf["seeds"],
                   refinement_depth=rf["depth"], refinement_samples=rf["samples"], refinement_temperatures=tuple(rf["temperatures"]), refinement_greedy=rf["greedy"],
                   acquisition_candidates=aq["candidates"], max_new_tokens=g["max_new_tokens"], batch_prompts=g["batch_prompts"], score_batch=rf["score_batch"],
                   master_seed=seed["master"], replicates=replicates, eligible_quotas=tuple(panel["quotas"][c]["eligible"] for c in COHORTS), radii=tuple(panel["radii"]))


# ---------------------------------------------------------------- the gradient of a round


def pearson(a, b) -> "float | None":
    """The correlation of two vectors; ``None`` when one of them is constant."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    a, b = a - a.mean(), b - b.mean()
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / norm) if norm > 0 else None


def strength_component(gradient, z) -> dict[str, Any]:
    """The part of a gradient along a uniform rescaling of the adapter: of the SFT adapter (all ones) and of the adapter at the mean ``z`` (``1 + z``)."""
    g, z = np.asarray(gradient, dtype=np.float64), np.asarray(z, dtype=np.float64)
    total = float(g @ g)

    def along(direction) -> dict[str, Any]:
        unit = direction / np.linalg.norm(direction)
        parallel = float(g @ unit)
        return {"cosine": cohort_math.cosine(g, unit), "parallel_norm": abs(parallel), "residual_norm": float(np.linalg.norm(g - parallel * unit)),
                "fraction_of_squared_norm": parallel**2 / total if total > 0 else None}

    return {"all_ones": along(np.ones(len(g))), "current_adapter_scaling": along(1.0 + z), "expected_fraction_for_a_random_direction": 1.0 / len(g)}


def replicate_diagnostics(differences, per_prompt, gradients, gradient) -> dict[str, Any]:
    """How the decoding replicates of one round agree.

    ``differences`` is ``D`` (directions, replicates); ``per_prompt`` the
    per-prompt antithetic differences (directions, replicates, prompts);
    ``gradients`` the replicate gradients (replicates, dimension); ``gradient``
    their mean. A cosine is ``None`` when one of the two vectors is zero.
    """
    d, pp, g, mean = (np.asarray(x, dtype=np.float64) for x in (differences, per_prompt, gradients, gradient))
    replicates = d.shape[1]
    norms = np.linalg.norm(g, axis=1)
    informative = [set(np.flatnonzero((pp[:, r] != 0).any(axis=0)).tolist()) for r in range(replicates)]
    by_replicate = []
    for r in range(replicates):
        c = cohort_math.concentration(np.abs(pp[:, r]).sum(axis=0))
        by_replicate.append({"replicate": r, "gradient_norm": float(norms[r]), "zero_gradient": bool(norms[r] == 0.0), "rms_difference": float(np.sqrt(np.mean(d[:, r] ** 2))),
                             "directions_with_a_nonzero_difference": int((d[:, r] != 0).sum()), "prompts_with_a_nonzero_difference": len(informative[r]),
                             "top5_share_of_the_absolute_differences": c["top5_share"], "effective_prompts": c["effective_prompts"],
                             "cosine_with_the_averaged_gradient": cohort_math.cosine(g[r], mean)})
    pairs = []
    for a, b in itertools.combinations(range(replicates), 2):
        both, either = informative[a] & informative[b], informative[a] | informative[b]
        pairs.append({"replicates": [a, b], "gradient_cosine": cohort_math.cosine(g[a], g[b]), "directional_reward_correlation": pearson(d[:, a], d[:, b]),
                      "informative_prompts_in_both": len(both), "informative_prompts_in_either": len(either), "informative_prompt_jaccard": len(both) / len(either) if either else None})
    union = set().union(*informative)
    mean_norm = float(np.linalg.norm(mean))
    return {"replicates": replicates, "by_replicate": by_replicate, "pairs": pairs,
            "zero_gradient_replicates": int((norms == 0).sum()), "averaged_gradient_norm": mean_norm,
            "averaged_norm_over_the_mean_replicate_norm": mean_norm / float(norms.mean()) if norms.mean() > 0 else None,
            "prompts_with_a_nonzero_difference_in_any_replicate": len(union), "informative_prompt_indices": sorted(union)}


# ---------------------------------------------------------------- the loop


class IterativeESV3(IterativeESV2):
    """Runs the rounds of one arm of M4D-V3. One object per run; see the module docstring and ``IterativeESV2``.

    ``archive`` is a ``ProvenanceArchiveV3`` at round 0.
    """

    PHASES = PHASES
    STOP_POINTS = STOP_POINTS
    FRONTIER_PHASES = ("A", "S", "B", "D", "T", "H")
    TABLES = (("mean_before", "A"), ("mean_before_transfer", "S"), ("population", None), ("mean_after", "D"), ("mean_transfer", "T"))
    ARCHIVE = ProvenanceArchiveV3

    def __init__(self, model, tokenizer, space, oracle, archive, settings: V3Settings, out_dir, **kwargs: Any) -> None:
        if not isinstance(settings, V3Settings):
            raise ValueError("the settings must be V3Settings")
        super().__init__(model, tokenizer, space, oracle, archive, settings, out_dir, **kwargs)
        #: Prompts that carried a nonzero antithetic difference in an earlier round of this run (rebuilt when a run is replayed). Never an input of a draw.
        self._informative: set[tuple[int, ...]] = set()

    # ---------------------------------------------------------------- the panel

    def _choose_panel(self, t: int):
        s, archive = self.settings, self.archive
        feasible = archive.feasible()
        potential = improvement_potential(archive.labels(), s.radii)  # the arm's own labels as of the round; nothing is generated or scored
        known = {r: [k for k in feasible if potential[k].eligible(r)] for r in s.radii}
        quotas = s.potential_quotas()
        if t == 1:  # the uniform draw of M4D-V2, with the same seed: potential is recorded and not used
            chosen, info, eligible, _ = super()._choose_panel(1)
            info = {**info, "radii": list(s.radii), "intended": ["unrestricted"] * len(chosen),
                    "fallbacks": {"to_a_larger_radius": 0, "eligible_slots_without_potential": 0, "across_cohorts": 0},
                    "improvement_eligible": {"R": {f"r{r}": 0 for r in s.radii}, "E": {f"r{r}": 0 for r in s.radii}, "H": {f"r{r}": len(known[r]) for r in s.radii}}}
        else:
            eligible = archive.cohorts()
            chosen, info = select_potential_panel(eligible, known, quotas, lambda i: s.seed("potential_selection", t, i))
        records = []
        for sequence in chosen:
            p = potential[sequence]
            records.append({**{k: v for k, v in p.to_dict().items() if k != "fitness"},
                            "representative_fitter_neighbour_id": sequence_id(p.representative) if p.representative is not None else None,
                            "times_training_prompt_before": archive.meta[sequence]["times_training_prompt"],
                            "nonzero_difference_in_an_earlier_round": (sequence in self._informative) if self.arm != "frozen" else None})
        extra = {"eligibility_version": ELIGIBILITY_VERSION, "potential_panel_version": POTENTIAL_PANEL_VERSION,
                 "quotas": {name: {"eligible": quotas[name][0], "unrestricted": quotas[name][1]} for name in COHORTS},
                 "panel_eligible": {f"r{r}": sum(x[f"fitter_neighbours_r{r}"] > 0 for x in records) for r in s.radii},
                 "potential": records,
                 "note": "the representative fitter neighbour is diagnostic metadata: it is not shown to the model, is no candidate and enters no reward"}
        return chosen, info, eligible, extra

    # ---------------------------------------------------------------- phases A to T

    def _before(self, t, prompts, cohorts, acc):
        s = self.settings
        return {**super()._before(t, prompts, cohorts, acc),
                "S": self._mean_evaluation(t, "S", "mean_before_transfer", prompts, cohorts, acc, "transfer", s.transfer_temperature, s.transfer_candidates)}

    def _within_population(self, t: int, index: int) -> None:
        if self.stop_after == (t, "Bhalf") and index + 1 == self.settings.population_evaluations // 2:
            raise Stopped(f"stopped on purpose in round {t} after {index + 1} of the population's evaluations")

    def _population(self, t, prompts, cohorts, acc, mean_before):
        """Phase B: every antithetic pair under a decoding seed of its own, in ``replicates`` replicates; or the frozen arm's independent samples."""
        s, arm = self.settings, self.arm
        tables, rewards, seeds = [], [], []
        if arm == "frozen":
            for i in range(s.population_evaluations):
                seeds.append(s.seed("frozen_population", t, i))
                row = self._evaluate(t, "B", "frozen_sample", prompts, s.train_candidates, seeds[-1], s.train_temperature, index=i)
                self._stage(row, prompts, cohorts, acc["B"])
                tables.append(prompt_table(row, prompts))
                rewards.append(mean_positive_improvement(row, prompts))
                self._within_population(t, i)
            return {"tables": tables, "rewards": rewards, "decoding_seeds": seeds}
        m, replicates, n = s.directions, s.replicates, len(prompts)
        reward = np.zeros((m, replicates, 2))  # J of every evaluation: direction, replicate, sign (+, -)
        per_prompt = np.zeros((m, replicates, 2, n))
        directions = []
        for i in range(m):
            eps = self.distribution.direction(self.space.dimension, s.seed("direction", t, i))
            directions.append(eps)
            for r in range(replicates):
                seed = s.population_seed(t, i, r)  # one seed for the two signs of this direction and replicate, and for no other evaluation
                seeds.append(seed)
                for j, (sign, source) in enumerate(((1, "es_plus"), (-1, "es_minus"))):
                    index = 2 * replicates * i + 2 * r + j
                    row = self._evaluate(t, "B", source, prompts, s.train_candidates, seed, s.train_temperature, index=index, direction=i, sign=sign,
                                         z=mean_before + sign * self.distribution.offset(eps), extra={"replicate": r})
                    self._stage(row, prompts, cohorts, acc["B"])
                    table = prompt_table(row, prompts)
                    tables.append(table)
                    reward[i, r, j] = mean_positive_improvement(row, prompts)
                    per_prompt[i, r, j] = table["reward_sum"] / table["attempts"]
                    self._within_population(t, index)
        return {"tables": tables, "rewards": reward.reshape(-1).tolist(), "decoding_seeds": seeds, "directions": directions, "reward": reward, "per_prompt": per_prompt,
                "mean_before": mean_before, "sequences": [tuple(p["sequence"]) for p in prompts]}

    def _update(self, t, pop, cohorts, training):
        """Phase C: one gradient per decoding replicate, their mean, and the update of M4D-V2 along it."""
        s = self.settings
        if self.arm == "frozen":
            return super()._update(t, pop, cohorts, training)
        reward, per_prompt = pop["reward"], pop["per_prompt"]
        differences = reward[:, :, 0] - reward[:, :, 1]  # D[i, r]
        eps = torch.stack(pop["directions"])
        gradients = [self.distribution.gradient(eps, differences[:, r].tolist()) for r in range(s.replicates)]
        gradient = torch.stack(gradients).mean(dim=0)  # g = (g_1 + ... + g_R) / R: the replicate gradients as they are, not normalized one by one
        update = self._apply(gradient)
        plus, minus = per_prompt[:, :, 0].mean(axis=1), per_prompt[:, :, 1].mean(axis=1)  # per-prompt rewards averaged over the replicates: (directions, prompts)
        diag = cohort_math.gradient_diagnostics(plus, minus, eps.numpy(), s.sigma, cohorts, reference=gradient.numpy())
        if diag["identity"]["max_abs_deviation"] > 1e-12 or diag["identity"]["max_abs_deviation_from_the_update_gradient"] > 1e-12:
            raise RuntimeError("the cohort gradients do not recombine to the gradient estimate")
        prompt_d = per_prompt[:, :, 0] - per_prompt[:, :, 1]
        agreement = replicate_diagnostics(differences, prompt_d, torch.stack(gradients).numpy(), gradient.numpy())
        self._informative.update(pop["sequences"][j] for j in agreement["informative_prompt_indices"])
        diag.pop("gradient")
        training.update(direction_seeds=[s.seed("direction", t, i) for i in range(s.directions)],
                        population_seeds=[[s.population_seed(t, i, r) for r in range(s.replicates)] for i in range(s.directions)],
                        prompt_plus=per_prompt[:, :, 0].tolist(), prompt_minus=per_prompt[:, :, 1].tolist(), replicate_gradients=[g.tolist() for g in gradients],
                        gradient=gradient.tolist(), cohort_gradients={name: diag["cohorts"][name].pop("gradient") for name in COHORTS})
        averaged = differences.mean(axis=1)
        return update, {"reward_plus": reward[:, :, 0].mean(axis=1).tolist(), "reward_minus": reward[:, :, 1].mean(axis=1).tolist(), "differences": averaged.tolist(),
                        "rms_difference": float(np.sqrt(np.mean(averaged**2))), "nonzero_differences": int((averaged != 0).sum()),
                        "replicate_reward_plus": reward[:, :, 0].tolist(), "replicate_reward_minus": reward[:, :, 1].tolist(), "replicate_differences": differences.tolist(),
                        "estimator": "g = mean over the decoding replicates of g_r = sum_i D[i, r] eps_i / (2 m sigma)",
                        "replicates": agreement, "strength": strength_component(gradient.numpy(), pop["mean_before"].numpy()), "cohort_decomposition": diag}

    # ---------------------------------------------------------------- the summary

    def _displacement(self) -> dict[str, Any]:
        """How far the committed mean is from the SFT adapter, in the three measures that are easily confused."""
        z = self.mean().numpy()
        explicit, fast = self.space.relative_change(by_layer=True), self.space.relative_weight_change()
        return {"rms_of_z": float(np.sqrt(np.mean(z**2))), "norm_of_z": float(np.linalg.norm(z)),
                "relative_parameter_change_whole_adapter": explicit["parameters"], "relative_parameter_change_lora_B": explicit["parameters_lora_B"],
                "relative_parameter_change_lora_A": explicit["parameters_lora_A"],
                "relative_effective_update_change": explicit["update"], "relative_effective_update_change_without_forming_BA": fast["update"],
                "definitions": {"rms_of_z": "root mean square of the rank-scaling coordinates",
                                "relative_parameter_change_whole_adapter": "norm of the change of all adapter tensors over the norm of all SFT adapter tensors (lora_A and lora_B)",
                                "relative_parameter_change_lora_B": "the same over the lora_B tensors alone, the only ones rank scaling changes",
                                "relative_effective_update_change": "norm of the change of B @ A over the norm of the SFT adapter's B @ A, all layers, with B @ A formed explicitly"}}

    def _extend(self, summary, context):
        s, rows, prompts, panel = self.settings, context["rows"], context["prompts"], context["panel"]
        summary["panel"].update({k: panel[k] for k in ("radii", "fallbacks", "improvement_eligible", "quotas", "panel_eligible")},
                                intended={kind: panel["intended"].count(kind) for kind in sorted(set(panel["intended"]))},
                                drawn_as={kind: panel["drawn_as"].count(kind) for kind in sorted(set(panel["drawn_as"]))})
        summary["population"].update(replicates=s.replicates, candidates_per_prompt=s.train_candidates,
                                     common_random_numbers="none: independent decoding seeds" if self.arm == "frozen" else "pairwise: one seed per direction and replicate, both signs")
        summary["mean_before_transfer"] = policy_metrics(rows["S"], prompts)
        summary["change_transfer_after_minus_before"] = paired_change(rows["S"], rows["T"], prompts)
        summary["transfer_after_identical_to_before"] = rows["S"]["parsed"] == rows["T"]["parsed"] and rows["S"]["fitness"] == rows["T"]["fitness"]
        summary["displacement"] = self._displacement()
        summary["loop_version"] = LOOP_VERSION
        if not math.isfinite(summary["displacement"]["rms_of_z"]):
            raise RuntimeError("the mean is not finite")
