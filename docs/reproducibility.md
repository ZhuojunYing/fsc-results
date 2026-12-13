# Reproducibility details

## Task and full FSC

Each arm has an independently drawn reward from the equiprobable support `(-4, -3, -2, -1, 1, 2, 3, 4)`. The reward normalizer is 2.34375. Gaussian observations are unclipped at SD4 and SD6. A controller starts at label zero, samples once, then uses its six-action head until it chooses an arm or reaches the forced deadline at observation 30. The total observation cost is (0.01 N).

Base training uses GH128 quadrature, tabu search, and protected followed by joint Adam refinement. The training bank has 2,048 worlds and refreshes after completed proposal trials. At cumulative objective-call budgets of 5,000, 10,000 and 20,000, the incumbent is scored on an independent 5,000-episode continuous-observation checkpoint bank. The selected base checkpoint has the highest checkpoint-bank utility.

## Sampling-policy transfer

Calibration integrates the quadratic router over the Gaussian observation conditional on each true reward. The saved kernel `G[m, i, r, j]` is the probability of transitioning from label `m` to label `j` after sampling arm `i` at true reward `r`. Adaptive integration uses tolerances `1e-10` and `1e-11`, with a repeat-integration certificate and separate reward, observation-count and utility checks. The tighter kernel is used for fitting and exact population evaluation. K64 integration saves independent row blocks for resumption.

The stationary decoder sums the original controller’s joint alive occupancy over observation counts 1–29 and normalizes over the 512 worlds at each label. A label below the occupancy threshold of `1e-12` uses the uniform joint prior. The calibration archive contains the integrated kernel, stationary belief rows, conditional ordinary choice probabilities, and deadline choice probabilities.

The MLP scales the belief vector by 512, applies two 8-unit ReLU layers, and produces three arm logits and one stop logit. A softmax gives conditional arm probabilities and a sigmoid gives the stop probability. The total ordinary sampling mass equals the continuation probability. The total choice mass equals the stop probability and is distributed using the frozen conditional choice policy. The first observation uses the MLP arm probabilities at label zero. The deadline uses the frozen deadline choice policy.

A common seed-slot permutation from RNG seed 20261210 determines the two complementary folds. The shipped configuration uses 15 training controllers per capacity and SD in each fold, with the other 15 held out. Each universal actor has 75 training controllers at one SD. The folds share the same controller cohort.

Each of the three starts draws two Glorot-uniform hidden weight matrices. The output parameters start at zero, with the stopping bias set to `log(.05/.95)`. At each of 6,666 Adam updates, the equally weighted mean of the source controllers’ gradients gives one update at learning rate .03. Training charges 20,000 pooled objective calls. A 5,000-episode checkpoint bank provides diagnostics. The training-fold 10,000-episode validation bank selects among all three starts at checkpoint updates 1,666, 3,332, and 6,666.

The actor lock binds the selected MLP weights for both folds. Each held-out evaluation applies the complete donor MLP to the frozen target beliefs. Native references use their original sampling and stopping probabilities. Each target’s independent 20,000-episode test bank is paired across actors and the native reference. Certification compares continuous-observation simulation against the conditional integrated population result for each metric using five standard errors plus `1e-4`. The result tables include native references, fold-specific and combined means, per-target results, and paired differences relative to matching K. Matrix means are available when all their constituent evaluations pass certification.

## Matched memory training

The matched study uses seeds 1–5. Both conditions start from the same independent 16-bin receiver initialization within SD, K and seed. Memory, stopping, ordinary choice and deadline choice are optimized.

| Replay allowance | K4 | K8 | K16 | K32 | K64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SD4 | 4× | 4× | 4× | 1× | 1× |
| SD6 | 1× | 4× | 1× | 1× | 1× |

One replay allowance uses 200 epochs, minibatches of 256, gradient clipping and Adam. Replay uses independent banks of 32,768 training, 5,000 checkpoint, 10,000 validation and 20,000 test episodes. The replay objective marginalizes the receiver state, stopping, and choice over each recorded prefix.

Closed-loop training uses 6,666 Adam updates on the dynamic program with a frozen arm table. At depth zero the table uses the donor’s first-arm probabilities. At later decisions the receiver’s label indexes the table. Within a shared donor and receiving reference, the donor’s probabilities are used directly. For cross-capacity pairs, the table projects the donor’s arm selection through its memory distribution under forced continuation and the receiving reference’s alive joint-world belief.

The memory result tables report sampled execution, with analytic results used for checks. Paired contrasts match conditions by SD, donor K, receiver K, and seed. Run directories contain NPZ arrays, JSON receipts, and trusted local optimizer checkpoints for resumption.
