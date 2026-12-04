# TRPO observation normalization

This directory collects the original Renku training code, the Humanoid actor/critic ablation and three notebooks with saved outputs.

| Experiment | What to open |
| --- | --- |
| TRPO with raw observations | Extract [TRPO_Experiments_EN.zip](TRPO_Experiments_EN.zip) and open `ppo-trpo-revised-v2/`. The Walker2d-v2, Hopper-v2 and Humanoid-v2 TRPO presets set `norm_states=False` and use 40 seeds per task. |
| Humanoid actor/critic mini experiment | In the same archive, open `humanoid-split-norm-study/code/`. It compares raw actor inputs with normalized critic inputs and the reverse assignment. The protocol, matching base implementation, preflight checks and aggregate results are included. |
| Training returns | [TRPO Learning Curves](TRPO_Learning_Curves.ipynb) |
| Input scales, activation saturation and critic fit | [Normalization Diagnostics](Normalization_Diagnostics.ipynb) |
| Policy update diagnostics | [TRPO Update Diagnostics](TRPO_Update_Diagnostics.ipynb) |

Open the notebooks directly on GitHub to view the saved figures. They are generated reports. Running the comment-only cells in Jupyter clears their displayed outputs. The archive includes the report generators, summaries and learning-curve data. Regenerating the checkpoint diagnostics requires the archived models and the legacy MuJoCo environment.
