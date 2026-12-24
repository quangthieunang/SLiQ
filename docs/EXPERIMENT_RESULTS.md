# Experiment results and current conclusions

**Last updated:** 18 December 2026  
**Dataset:** CUB-200-2011  
**Backbone:** ViT-B/16 IN21K  
**Incremental setup:** 20 initial classes, 20 classes/increment

## Scope and interpretation

The new QuanTA experiments below use only three incremental tasks (60 classes).
`Average Accuracy` is the mean of the accuracy curve over those three stages.
These results are useful for method selection, but they are not a replacement
for the full 10-task CUB-200 benchmark.

The numbers were transcribed from SSH console logs. Raw logs remain on the
experiment machine and should be archived separately; the compact CSV in
`results/` is the reviewable source tracked by Git.

## Released/full baseline checks

The released code produced the following full-run Average Accuracy values:

| Seed | Average Accuracy (%) | Forgetting (%) |
|---:|---:|---:|
| 1993 | 92.905 | 3.154 |
| 1994 | 93.406 | 3.880 |
| 1995 | 91.723 | 2.850 |
| **Mean** | **92.678** | **3.295** |

With `init_lr=0.05`, seed 1993 reached approximately 93.469% Average
Accuracy, close to the reported paper value of approximately 93.54%.

## Three-task adapter comparison

### Bottleneck + uniform controller

| Seed | Average Accuracy (%) | Forgetting (%) |
|---:|---:|---:|
| 1993 | 90.200 | 10.200 |
| 1994 | 91.777 | 1.675 |
| 1995 | 91.427 | 6.105 |
| **Mean** | **91.134** | **5.993** |

### QuanTA + uniform controller

| Seed | Average Accuracy (%) | Final Accuracy (%) | Forgetting (%) |
|---:|---:|---:|---:|
| 1993 | 92.943 | 87.93 | 5.330 |
| 1994 | 92.733 | — | 7.125 |
| 1995 | 92.383 | 89.11 | 8.430 |
| **Mean ± population std** | **92.687 ± 0.23** | — | **6.962 ± 1.27** |

The Average Accuracy gain over bottleneck + uniform is **+1.552 percentage
points**. The gain is positive for every seed. Forgetting, however, is not
consistently improved and is worse on average, so the current conclusion is:

> QuanTA improves short-horizon average accuracy and parameter efficiency, but
> retention still requires additional work.

## Quantum router diagnostic

For QuanTA + quantum controller, seed 1993:

| Average Accuracy | Final Accuracy | Forgetting | Routing accuracy |
|---:|---:|---:|---:|
| 93.343 | 88.49 | 5.12 | 29.83 |

This is 0.40 points above QuanTA + uniform for the same seed, but it is not
evidence of successful quantum routing:

- Random routing level for three tasks is 33.33%.
- Mean alpha remained approximately `[1/3, 1/3, 1/3]`.
- QGTM gradients were non-zero (`~1.8e-3` to `2.2e-3`).
- The published L1 sparsity term is constant at 1 for softmax probabilities.

The bottleneck is therefore the routing objective/representation, not broken
gradient flow.

## Functional-route smoke diagnostic

A two-task, one-epoch smoke run used backbone features, functional QuanTA
signatures, route cross-entropy and entropy regularization. It exited normally,
but routed every sample to the newest task:

```text
confusion = [[0, 239],
             [0, 232]]
routing accuracy = 49.26%
```

This is expected latest-task collapse when route supervision contains only
current-task positives. Prototype replay code is under development but has not
yet been validated and must not be treated as a result.

## Next validation gates

1. Validate prototype replay with a two-task smoke run.
2. Require a non-collapsed routing confusion matrix.
3. Run the functional router for three tasks, seed 1993.
4. Compare against uniform, cosine and MLP controllers.
5. Only then run three seeds and the full 10-task benchmark.
