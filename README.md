# From Perceptrons to JEPA: self-supervised learning from scratch

Internship at the **Deep Learning Lab of Seoul National University** (Prof. Tae-Wan Kim, Department of Naval Architecture and Ocean Engineering), June–August 2026, on **Joint-Embedding Predictive Architectures (JEPA)**.

## Description

This repository is the learning codebase of my research internship. The goal was to understand JEPA, the family of self-supervised models proposed by Yann LeCun's team, by re-implementing from scratch, in PyTorch, the chain of models that leads to it:

1. the basics (tensors, autograd, MLP, CNN, a character-level RNN);
2. contrastive learning with **SimCLR**;
3. the **Vision Transformer (ViT)**, the encoder used by JEPA;
4. **I-JEPA**, which predicts the representation of hidden image regions;
5. a simplified **V-JEPA**, its extension to video.

Every model was trained on a laptop GPU (RTX 4070) on small datasets (CIFAR-10, synthetic videos), then analysed before moving to the next step. The full write-up is in [`report/Final_Report_Romain_Langlois.pdf`](report/Final_Report_Romain_Langlois.pdf).

> **How this project was made.** I built this project with the help of **Claude** (Anthropic), which I used as a tutor and pair programmer. Claude helped me write the algorithms and understand the papers, which let me learn much faster than I could have alone. For one early exercise (`01_foundations/learn-the-basics/02_MLP_FashionMNIST.ipynb`), I also used **Gemini** (Google) to generate a fill-in-the-blanks version of the code, which I then completed. I ran all the experiments on my own machine.

> **Note on dates.** This code was written between June and August 2026, during the internship. I cleaned it up and published it in December 2026, with Prof. Kim's agreement, which is why the history of these notebooks on GitHub starts then.

## Repository structure

| Folder | Content | Key result |
| --- | --- | --- |
| `01_foundations/` | PyTorch tutorials (tensors, autograd, first classifier), an MLP on FashionMNIST, a character-level RNN that classifies names by language | Groundwork for the rest |
| `02_simclr/` | SimCLR on CIFAR-10 | 42.3% linear-probe accuracy without any labels (10% for chance) |
| `03_vit/` | Vision Transformer trained from scratch on CIFAR-10 | 82.1% best test accuracy |
| `04_ijepa/` | I-JEPA pre-trained on CIFAR-10 | Stable training; some class structure visible without labels |
| `05_vjepa/` | Simplified V-JEPA on synthetic videos | Near-zero loss but chance-level probe (49.5%): an instructive negative result |
| `report/` | Final internship report | |
| `assets/` | Figures used in this README | |

## What was done, step by step

### 1. Foundations
I followed three official PyTorch tutorials:

- [Deep Learning with PyTorch: A 60 Minute Blitz](https://docs.pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html): tensors, automatic differentiation, a first CIFAR-10 classifier;
- [Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html): an MLP on FashionMNIST;
- [NLP From Scratch: Classifying Names with a Character-Level RNN](https://docs.pytorch.org/tutorials/intermediate/char_rnn_classification_tutorial.html): a recurrent network that guesses the language of a surname.

The goal was to master the training loop before moving to self-supervised learning.

### 2. SimCLR: contrastive learning
A ResNet-18 adapted to 32×32 images learns, without labels, to bring together two augmented views of the same image and push apart the other images of the batch (NT-Xent loss, temperature 0.5, projection head of dimension 128).

- 20 epochs with batches of 256, in 44 minutes.
- Sanity check of the loss on random vectors: 2.70, against a theoretical value of log(2N−1) = 2.71.
- Evaluation: a linear classifier on the frozen encoder reaches **42.3%** on the CIFAR-10 test set (10% for chance), plus t-SNE, nearest neighbours and a confusion matrix. The logistic regression stopped at its 1,000-iteration limit before fully converging, so this score may be slightly underestimated.
- Why far below the paper: SimCLR needs hundreds of epochs and very large batches (more negatives). 20 epochs with batches of 256 is a small budget.

### 3. Vision Transformer
A ViT built from scratch: images cut into 4×4 patches, 6 Transformer layers, 8 attention heads, embedding dimension 256.

- Without the inductive bias of convolutions, a ViT trained from scratch on a small dataset overfits quickly. Heavy augmentation compensates: Mixup/CutMix, label smoothing, AdamW with warm-up and cosine decay.
- **82.1%** best test accuracy after 60 epochs. Test accuracy ends above training accuracy because training batches are mixed, which makes them harder.
- Attention maps (attention rollout and per-head attention) to see what the model looks at.

### 4. I-JEPA: predicting in representation space
Three networks: a **context encoder** (ViT) that sees part of the image, a **target encoder** that is an exponential moving average of the context encoder (momentum from 0.996 to 1.0), and a narrower **predictor** that, from the context, predicts the representations of 4 hidden target blocks. The loss is a smooth L1 on normalised target representations; no pixel is ever reconstructed.

- 100 epochs in 38 minutes. The loss drops from 0.36 to 0.07 within four epochs, then rises and stabilises around 0.12–0.13. This is expected: as the target encoder learns, the prediction task gets harder.
- The t-SNE of the representations shows some class structure (frogs, horses, ships and trucks) without any label, but nearest neighbours group images mostly by colour and composition: at this scale, the model captures mostly low-level statistics.

### 5. V-JEPA (simplified): extending JEPA to video
The same three-network architecture, with three changes: 3D patches ("tubelets" of 2 frames), 3D positional encoding, and tube masking (a hidden region stays hidden across all frames). Data: synthetic clips of a square or a circle bouncing in a 32×32 frame.

- The loss collapses to almost zero (0.35 to 0.0003), yet a linear probe trained to tell squares from circles stays at **49.5%**, which is chance.
- Interpretation: predicting the future of a single moving shape only requires tracking its position and velocity, not its shape. The model solves the task it was given, but that task did not require learning what I wanted to measure. **A low loss does not guarantee that the right features were learned.**

## Figures

ViT training curves (60 epochs):

![ViT training curves](assets/vit_training_curves.png)

I-JEPA block masking: blue is the visible context, the coloured blocks are the targets to predict:

![I-JEPA block masking](assets/ijepa_block_masking.png)

t-SNE of I-JEPA representations on the CIFAR-10 test set, with no label used during pre-training:

![I-JEPA t-SNE](assets/ijepa_tsne.png)

V-JEPA pre-training: the loss collapses to almost zero within a few epochs:

![V-JEPA training curves](assets/vjepa_training_curves.png)

The notebooks from step 2 onwards are explained and commented in French, and so are the figure labels.

## Running the notebooks

```bash
pip install torch torchvision scikit-learn matplotlib numpy
jupyter notebook
```

Run each notebook from its own folder. CIFAR-10 and FashionMNIST download automatically on first run (in the SimCLR notebook, run the cell with `download=True` first, and create `checkpoints/` and `results/` next to it). For the NLP notebook, unzip `data.zip` in its folder. The V-JEPA notebook generates its own synthetic videos. Model checkpoints and datasets are not included in this repository.

## Papers

### A Path Towards Autonomous Machine Intelligence
**Yann LeCun, 2022.** [OpenReview](https://openreview.net/forum?id=BZ5a1r-kVsf)

LeCun's position paper. It proposes an architecture for autonomous agents built around a world model, and introduces JEPA and its hierarchical version H-JEPA. It argues for predicting in representation space rather than generating pixels, and for regularised (non-contrastive) training rather than contrastive training.

### A Tutorial on Energy-Based Learning
**Yann LeCun, Sumit Chopra, Raia Hadsell, Marc'Aurelio Ranzato, Fu Jie Huang, 2006.** [PDF](http://yann.lecun.com/exdb/publis/pdf/lecun-06.pdf)

The reference on energy-based models: an energy function scores how compatible two variables are, and the loss must shape that energy landscape. It explains why some losses need contrastive terms to avoid collapse, which is the background for the non-contrastive methods used by JEPA.

### A Simple Framework for Contrastive Learning of Visual Representations (SimCLR)
**Ting Chen, Simon Kornblith, Mohammad Norouzi, Geoffrey Hinton, 2020.** [arXiv](https://arxiv.org/abs/2002.05709)

Contrastive self-supervised learning with the NT-Xent loss (InfoNCE with cosine similarity and a temperature). Main findings: the composition of augmentations defines the task, a projection head helps, and large batches (more negatives, taken from the current batch) matter.

### Attention Is All You Need
**Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin, 2017.** [arXiv](https://arxiv.org/abs/1706.03762)

The Transformer: scaled dot-product attention, multi-head attention and sinusoidal positional encoding, with no recurrence, so training can be parallelised. The basis of modern language models and of the ViT.

### An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT)
**Alexey Dosovitskiy et al., 2020.** [arXiv](https://arxiv.org/abs/2010.11929)

Applies a standard Transformer to sequences of image patches. Without the inductive biases of convolutions, the ViT needs a lot of data or strong augmentation to match CNNs, which is exactly what training on CIFAR-10 shows.

### Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (I-JEPA)
**Mahmoud Assran, Quentin Duval, Ishan Misra, Piotr Bojanowski, Pascal Vincent, Michael Rabbat, Yann LeCun, Nicolas Ballas, 2023.** [arXiv](https://arxiv.org/abs/2301.08243)

I-JEPA learns without reconstructing pixels: from one context block, it predicts the representations of several target blocks of the same image. The masking strategy is what makes the representations semantic: targets must be large enough, and the context must be informative and spread across the image.

### Revisiting Feature Prediction for Learning Visual Representations from Video (V-JEPA)
**Adrien Bardes, Quentin Garrido, Jean Ponce, Xinlei Chen, Michael Rabbat, Yann LeCun, Mahmoud Assran, Nicolas Ballas, 2024.** [arXiv](https://arxiv.org/abs/2404.08471)

Extends the JEPA principle to video: spatio-temporal patches, masking of whole regions across time, and prediction of the hidden regions in representation space.

## Acknowledgements

Thanks to Prof. Tae-Wan Kim and the Deep Learning Lab of Seoul National University for hosting this internship.
