# CMU 11-785 HW2P2: Face Classification and Verification

A ResNet-style CNN written from scratch in PyTorch that learns face embeddings through identity classification, then reuses those embeddings to decide whether two face images show the same person. Built for CMU 11-785: Introduction to Deep Learning (Fall 2026) and evaluated in a Kaggle competition.

**Final result: 92.64 on the Kaggle leaderboard (rank 257) and 92.96 on the validation set (about 88.4% classification accuracy and 2.44% verification EER), with a 25.7M-parameter network trained from scratch.**

## Task

Two tasks share one network:

| | Classification | Verification |
|---|---|---|
| Question | Which of the 8,631 identities is this face? | Do these two images show the same person? |
| Setting | Closed set (identities seen in training) | Open set (identities not seen in training) |
| Metric | Accuracy | Equal Error Rate (EER, lower is better) |

The Kaggle score combines both: `0.5 * accuracy + 0.5 * (1 - EER)`.

| | |
|---|---|
| Data | Subset of VGGFace2: 8,631 identities, 112 x 112 RGB faces |
| Classification set | 431,550 training images, plus dev and test splits |
| Verification set | Image pairs with match / non-match labels, used for validation and testing only |
| Constraints | CNN only, from scratch (no `torchvision.models`, no pretrained weights), at most 30M parameters |

The dataset is not included in this repository. It is distributed through the course Kaggle competition.

## Approach

### Model

A ResNet-style CNN with 25,716,663 parameters (limit: 30M):

```
input 3x112x112
-> stem: 7x7 conv (64 ch, stride 4) + BN + ReLU                 -> 64 x 28 x 28
-> stage 1: 3 residual blocks,  64 channels                      -> 28 -> 14
-> stage 2: 4 residual blocks, 128 channels                      -> 14 -> 7
-> stage 3: 6 residual blocks, 256 channels                      ->  7 -> 4
-> stage 4: 3 residual blocks, 512 channels                      ->  4 -> 2
-> global average pooling                                        -> 512-d embedding
-> Linear(512, 8631)                                             -> classification logits
```

Each residual block is conv3x3-BN-ReLU-conv3x3-BN plus a shortcut, with the ReLU applied after the sum. The first block of every stage downsamples with stride 2 and uses a 1x1 conv + BN projection shortcut. The stem uses a single strided 7x7 convolution in place of ResNet's stride-2 conv followed by max-pooling.

### Verification

Verification reuses the classifier's embedding and never trains with a metric-learning loss. For each pair, the two 512-d embeddings are L2-normalized and compared with cosine similarity, and that score is thresholded to decide match or non-match.

### Training

| | |
|---|---|
| Optimizer | SGD, momentum 0.9, learning rate 0.082174, weight decay 9.8958e-4 |
| Scheduler | Cosine annealing, stepped every epoch, `T_max` = 100 |
| Batch size | 256 |
| Epochs | 100 |
| Loss | Cross-entropy (no label smoothing) |
| Precision | Mixed precision (fp16 autocast with gradient scaling) |
| Checkpointing | Best model chosen on the validation combined score, with separate best-classification and best-verification checkpoints |

### Data augmentation

Training only: horizontal flip (p = 0.1), rotation up to 15 degrees, and color jitter (brightness, contrast and saturation 0.2, hue 0.05). All splits are resized to 112 x 112 and normalized to the range [-1, 1]. Flip probability is kept low and the jitter mild so that identity-defining features are not distorted.

## Hyperparameter search

Short sweeps ranked configurations, and the winner was retrained from scratch for the full 100 epochs.

| Sweep | Method | Trials | Budget | Search space |
|-------|--------|--------|--------|--------------|
| 1 | Weights & Biases | 15 | 10 epochs each | LR ~4e-3 to 6e-2, weight decay ~2e-5 to 4e-3, batch size 64 / 128 / 256 |
| 2 | Bayesian | 4 | 20 epochs each | Batch size fixed at 256, LR 2e-2 to 1e-1 (log-uniform), weight decay 5e-4 to 2e-3 (log-uniform) |

Weight decay and learning rate ranked as the most important parameters in sweep 1, and the strongest trials used batch size 256 with LR of at least 2e-2. The best trial in sweep 2 (LR 0.082174, weight decay 9.8958e-4) became the final configuration.

## Results

| Model | Val classification acc. | Val EER | Combined score |
|-------|-------------------------|---------|----------------|
| Starter 5-layer CNN (baseline) | [TODO] | [TODO] | [TODO] |
| ResNet-style CNN, short run | [TODO] | [TODO] | [TODO] |
| **ResNet-style CNN, 100 epochs (final)** | **~88.4%** | **2.44%** | **92.96** |

The final classification accuracy is derived from the combined score and EER above. Kaggle leaderboard score: **92.63837** (rank 257), which is within 0.4 points of the validation score, so the model generalizes well to the held-out test pairs and images.

Final verification metrics on the validation pairs:

| Metric | Value |
|--------|-------|
| Pair accuracy | 97.90% |
| EER | 2.44% |
| AUC | 99.14% |
| TPR @ FPR = 5e-2 | 97.76% |
| TPR @ FPR = 5e-3 | 95.52% |
| TPR @ FPR = 1e-3 | 95.32% |

![Weights & Biases training curves](assets/wandb_curves.png)

## What I learned

- A strong closed-set classifier already gives a good verification system: the embedding was trained only with cross-entropy, yet it reaches 2.44% EER on pairs of identities it was never trained on.
- Learning rate and weight decay mattered more than batch size. High learning rates (2e-2 and above) with batch size 256 worked best for SGD with momentum.
- Short, cheap sweeps are good for ranking configurations, but they are not the final result: the best configuration was retrained from scratch with the cosine schedule stretched to the full 100 epochs.

## Possible improvements

- Margin-based losses such as ArcFace or CosFace, which optimize the angular separation that verification relies on.
- Stronger augmentation such as mixup or CutMix, which would need to be paired with a compatible loss.
- A deeper backbone or wider stages, within the 30M-parameter limit.

## Repository structure

```
.
├── Main.ipynb   # data loading, model, training, inference
├── train.py   # training (convenient for HPC)
├── run.sbatch # submiting HPC job on PSC
├── assets/                        # W&B training curves and sweep screenshots
├── Writeup.pdf #Instructions from the class.
├── Article ResNET.pdf #Article used as reference to choose the architecture.
├── LICENSE
└── README.md
```

## Reproducing

1. Join the course Kaggle competition and download the data (classification folders, verification images, and pair lists).
2. Open the notebook and set your Kaggle and Weights & Biases credentials through environment variables or the hidden prompts.
3. Set the data and checkpoint paths in the config cell, then run the training cell. The training loop is commented out in the submitted notebook, so uncomment it to retrain.
4. The inference cells write `submission.csv`, a single file combining classification predictions and verification scores.

Trained checkpoints are not included in this repository.

Requirements: Python 3, PyTorch, torchvision, scikit-learn, SciPy, pandas, `pytorch-metric-learning`, `wandb`, `kaggle`.

## License

GPL-3.0. See [LICENSE](LICENSE).