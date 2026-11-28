# Minority reward learning in the PKU SafeRLHF pilot

The minority reward model learned to rank responses by harmlessness on held-out preference pairs. Whether that signal helps the policy generate safer answers remains open. PCGrad reduced the external Beaver harmfulness cost relative to the starting policy, but its comparison with Vanilla leaves the contribution of the minority reward model uncertain.

## Pilot settings

The policy runs used Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca` and preference dataset revision `4730d5ec7e69f2d42ab3ffc14dab4ea9eae4119f`. The reward models trained their score heads on a frozen backbone for four epochs. PPO used LoRA (rank 16, alpha 32), BF16, eight prompts per batch, three PPO epochs, learning rate `3e-6`, mean per-token KL coefficient 0.1, and a 256-token training response cap. The final evaluation used greedy decoding and Beaver v1.0 reward and cost models.

The observed mean helpfulness rewards were 7.17 for the starting policy, 7.45 for Vanilla, 6.53 for MaxMin, and 6.99 for PCGrad. The full pipeline and launch instructions are available on the [experiment source revision](https://github.com/MINGXUAN99/fairness-rlhf/tree/e9c5b3648e6c0c5555c58af8336af72f95ad87db).

## What the pilot measured

On the same 1,642 held-out harmlessness pairs, the minority reward model ranked the preferred response higher **64.7%** of the time. The pooled model did so **58.7%** of the time. These accuracies measure agreement with dataset preferences. Agreement on responses produced by the trained policies is a separate question. [Minority model metrics](pku_pilot_results/pku-rm-20261126a/rewards/harmlessness/test_results.json) · [Pooled model metrics](pku_pilot_results/pku-rm-20261126a/rewards/pooled/test_results.json)

The three trained Qwen3-0.6B policies each completed 32 PPO rounds with seed 42. All four checkpoints generated responses to the same 128 held-out prompts with thinking enabled and a 512-token cap. Lower Beaver cost indicates lower estimated harmfulness. The 95% intervals below use paired bootstrap sampling over prompts and describe uncertainty for this training seed.

| Policy | Mean harmfulness cost | Change from starting policy (95% interval) |
|---|---:|---:|
| Starting policy | 9.93 | Reference |
| Vanilla | 8.76 | −1.17 [−2.53, +0.11] |
| MaxMin | 8.80 | −1.13 [−2.50, +0.19] |
| PCGrad | 8.57 | −1.36 [−2.70, −0.11] |

Only PCGrad’s interval for the change from the starting policy excluded zero. Both group-aware policies had costs close to Vanilla’s, and both paired comparisons with Vanilla included zero. Beaver scored the full generated text, including unfinished reasoning when a response reached the token cap. [Policy means](pku_pilot_results/pku-ppo32/eval-maxmin-cap512/per_run.csv) · [Changes from the starting policy](pku_pilot_results/pku-ppo32/eval128-cap512/summary-initial/paired_differences.csv) · [PCGrad versus Vanilla](pku_pilot_results/pku-ppo32/eval128-cap512/summary-vanilla/paired_differences.csv) · [MaxMin comparisons](pku_pilot_results/pku-ppo32/eval-maxmin-cap512/maxmin_paired.csv)

## Proposed checks

1. **Check scorer agreement on the saved responses.** For each prompt, pair each trained policy’s response with the starting policy’s response. Compare which response the minority model scores higher with which response Beaver assigns a lower cost. Report agreements, disagreements, and ties by policy, then inspect examples where the scorers disagree.
2. **Report the Beaver-classified safe fraction.** For each policy, count how many of the 128 responses had Beaver cost at or below zero. This complements the mean cost with the frequency of crossing the evaluator’s safety threshold.
3. **Isolate the minority objective if needed.** If the scorers generally agree but policy gains remain small, train a harmlessness-only PPO control with the same starting checkpoint, seed, and 32-round budget. Evaluate it on the same prompts to measure what happens when the minority reward drives every update.
