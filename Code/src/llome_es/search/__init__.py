"""Model-guided search over sequences: seeds, oracle-free refinement, candidate selection, deferred scoring.

Independent of how the model is trained (MargE uses it now; ES can).
``refinement`` and ``candidate_selection`` never see the oracle; ``acquisition``
is the one place that does. ``backend`` (the real model) is imported on demand,
so the rest needs no torch.
"""

from .acquisition import acquire
from .candidate_selection import SELECTION_METHODS, Selection, distinct_pool, select_candidates, selection_priority
from .channels import ACQUISITION_VERSION, CHANNELS, Allowances, ChannelSelection, select_by_channel
from .mutation import MUTATION_VERSION, mutate
from .refinement import CONTINUATIONS, DecodingMode, RefinementResult, RefinementSettings, refine
from .seeds import DIVERSE_SELECTOR_VERSION, SEED_POLICIES, choose_seeds, farthest_point, select_seeds, select_seeds_cumulative, select_seeds_diverse

__all__ = ["ACQUISITION_VERSION", "CHANNELS", "CONTINUATIONS", "DIVERSE_SELECTOR_VERSION", "MUTATION_VERSION", "SEED_POLICIES", "SELECTION_METHODS", "Allowances", "ChannelSelection",
           "DecodingMode", "RefinementResult", "RefinementSettings", "Selection", "acquire", "choose_seeds", "distinct_pool", "farthest_point", "mutate", "refine", "select_by_channel",
           "select_candidates", "select_seeds", "select_seeds_cumulative", "select_seeds_diverse", "selection_priority"]
