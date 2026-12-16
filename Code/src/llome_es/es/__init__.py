"""Zeroth-order (evolution-strategies) tools.

``evaluator``         one on-policy evaluation of a model: generate, parse, score, reward (the path every ES script uses)
``parameterization``  search spaces ``theta(z)``: full adapter, random projection, rank scaling; anchor, committed mean, temporary candidates
``optimizer``         updating the search vector ``z`` from a gradient estimate; perturbation distribution, step rule and normalization kept apart
``archive``           scored sequences of an iterative run: initial labels in front of the tracked oracle, cumulative archive, latest-round pool, prompt selection
``iterative``         the round loop of iterative ES with a dynamic sequence archive
``gradient``          the antithetic gradient estimator
``rewards``           reward formulations
``perturb``           tensor-wise Gaussian perturbations of the adapter (M4A) and measures of the change from the SFT adapter
``sampling``          seeded generation and oracle-free behaviour measures
``statistics``, ``agreement``   diagnostics of antithetic reward differences
"""
