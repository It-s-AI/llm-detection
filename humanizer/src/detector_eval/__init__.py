"""SN32 detector competition (v5): the humanizer's evaluator machinery applied to detectors.

Miners submit a detector bundle; it scores the hidden texts of the period (human and AI, made by the
validator's own data pipeline with open-source and proprietary models); the score is the validator's
reward on those texts; the crown, the payouts and the leaderboard are the humanizer's. Unlike the
humanizer, the code of the kings is never published (closed source, ``docs/detector-spec.md``).
"""
