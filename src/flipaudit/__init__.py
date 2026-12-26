"""flipaudit: statistics for the failures that accuracy hides in language-model reasoning.

A twin-problem benchmark (every problem in six wordings with the same answer and one minimally edited control),
an answer scorer, and estimators for wording sensitivity (excess flip rate and its hidden part), instability across
repeated samples (disagreement and pass^k), stale answers to edited problems, calibration of stated confidence
with item-clustered debiasing, and a mixed-effects logistic model for sensitivity on the logit scale. All
uncertainty is computed with problems, not responses, as the sampling unit.
"""
__version__ = "1.0.0"
