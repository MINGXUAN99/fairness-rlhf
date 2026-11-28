# Minority reward learning in the PKU SafeRLHF pilot

The minority reward model learned to rank responses by harmlessness on held-out preference pairs. Whether that signal helps the policy generate safer answers remains open. PCGrad reduced the external Beaver harmfulness cost relative to the starting policy, but its comparison with Vanilla leaves the contribution of the minority reward model uncertain.

## What the pilot measured

On the same 1,642 held-out harmlessness pairs, the minority reward model ranked the preferred response higher **64.7%** of the time. The pooled model did so **58.7%** of the time. These accuracies measure agreement with dataset preferences. Agreement on responses produced by the trained policies is a separate question. [Minority model metrics](../output/pku-rm-20261126a/rewards/harmlessness/test_results.json) · [Pooled model metrics](../output/pku-rm-20261126a/rewards/pooled/test_results.json)

The three trained Qwen3-0.6B policies each completed 32 PPO rounds with seed 42. All four checkpoints generated responses to the same 128 held-out prompts with thinking enabled and a 512-token cap. Lower Beaver cost indicates lower estimated harmfulness. The 95% intervals below use paired bootstrap sampling over prompts and describe uncertainty for this training seed.

| Policy | Mean harmfulness cost | Change from starting policy (95% interval) |
|---|---:|---:|
| Starting policy | 9.93 | Reference |
| Vanilla | 8.76 | −1.17 [−2.53, +0.11] |
| MaxMin | 8.80 | −1.13 [−2.50, +0.19] |
| PCGrad | 8.57 | −1.36 [−2.70, −0.11] |

Only PCGrad’s interval for the change from the starting policy excluded zero. Both group-aware policies had costs close to Vanilla’s, and both paired comparisons with Vanilla included zero. Beaver scored the full generated text, including unfinished reasoning when a response reached the token cap. [Policy means](../output/pku-ppo32/eval-maxmin-cap512/per_run.csv) · [Changes from the starting policy](../output/pku-ppo32/eval128-cap512/summary-initial/paired_differences.csv) · [PCGrad versus Vanilla](../output/pku-ppo32/eval128-cap512/summary-vanilla/paired_differences.csv) · [MaxMin comparisons](../output/pku-ppo32/eval-maxmin-cap512/maxmin_paired.csv)

## Proposed checks

1. **Check scorer agreement on the saved responses.** For each prompt, pair each trained policy’s response with the starting policy’s response. Compare which response the minority model scores higher with which response Beaver assigns a lower cost. Report agreements, disagreements, and ties by policy, then inspect examples where the scorers disagree.
2. **Report the Beaver-classified safe fraction.** For each policy, count how many of the 128 responses had Beaver cost at or below zero. This complements the mean cost with the frequency of crossing the evaluator’s safety threshold.
3. **Isolate the minority objective if needed.** If the scorers generally agree but policy gains remain small, train a harmlessness-only PPO control with the same starting checkpoint, seed, and 32-round budget. Evaluate it on the same prompts to measure what happens when the minority reward drives every update.
