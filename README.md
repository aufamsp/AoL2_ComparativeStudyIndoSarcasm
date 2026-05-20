# Indonesian Sarcasm Detection on Twitter: BiLSTM+Attention vs IndoBERT

## Overview

This repository contains the source code for comparing two deep learning models on the task of Indonesian sarcasm detection on Twitter. The project implements and evaluates a BiLSTM with Attention (initialised with FastText Indonesian word embeddings) and a fine-tuned IndoBERT (`indobenchmark/indobert-base-p1`), covering the full pipeline: text cleaning, data augmentation, class imbalance handling, hyperparameter tuning with TensorBoard logging, training with weight checkpointing, evaluation, and an inference demo on unseen tweets.

The pipeline is organised in seven stages: data preprocessing, augmentation, class imbalance handling, hyperparameter tuning (logged to TensorBoard and CSV), final training with weights saved to disk, inference demo for spot-checking the trained models, and artifact packaging for submission.

## Dataset

The dataset is from https://huggingface.co/datasets/w11wo/twitter_indonesia_sarcastic, it consists of Indonesian tweets pre-split into train, validation, and test, with binary labels (`0` = Non-sarcastic, `1` = Sarcastic). Original tweets contain anonymised placeholders such as `<username>`, `<link>`, and `<hashtag>` that are stripped during preprocessing.

| Split | Samples | Non-sarcastic | Sarcastic |
| --- | --- | --- | --- |
| Train | 1,878 | 1,408 | 470 |
| Validation | 268 | 201 | 67 |
| Test | 538 | 404 | 134 |
| **Total** | **2,684** | — | — |

### Class Distribution and Imbalance

The training set is imbalanced toward the non-sarcastic class with an imbalance ratio of roughly 3.0x (1,408 vs 470). This imbalance is addressed through a combination of data augmentation, weighted loss, and weighted sampling (see sections below).

### Text Statistics (training set)

- Mean word count: 16.2
- Median word count: 14
- Standard deviation: 10.3
- 90th percentile: 31 words
- Maximum: 55 words

## Model Architectures

### 1. BiLSTM + Attention

A two-layer stacked bidirectional LSTM with an attention pooling layer, initialised with pre-trained FastText Indonesian word vectors:

- Embedding layer initialised from `wiki.id.vec` (FastText Indonesian Wikipedia, 300-dim), trainable
- BiLSTM-1: input 300 to hidden 128 per direction (256 total)
- BiLSTM-2: input 256 to hidden 128 per direction (256 total)
- Attention: linear projection to scalar score per timestep, softmax weighting, weighted sum
- BatchNorm1d on attention context
- Linear(256 to 64) with ReLU, then Linear(64 to 1) producing a single binary logit
- **Total parameters: 3,253,166**

### 2. IndoBERT (indobenchmark/indobert-base-p1)

A pre-trained Indonesian BERT base model fine-tuned end-to-end for binary sequence classification:

- 12 transformer layers, 768 hidden, 12 attention heads
- Tokenizer: `AutoTokenizer.from_pretrained('indobenchmark/indobert-base-p1')`
- Max sequence length: 128 tokens
- **Total parameters: 124,442,882**

## Preprocessing

The text cleaning pipeline is identical across both models:

1. Replace `\u2026` with `...`
2. Remove `<username>`, `<link>`, `<hashtag>` placeholders
3. Strip residual URLs (`http...`, `www....`)
4. Keep only word characters, whitespace, and basic punctuation (`. ! ? , ; : ' " -`)
5. Collapse repeated whitespace
6. Lowercase

For the BiLSTM path, a vocabulary is built **only from the training set** (no leakage) with a `MAX_VOCAB` cap of 15,000. The actual vocabulary contains 8,001 tokens. Maximum sequence length is set to 60 (covers approximately the 95th percentile). For IndoBERT, the pretrained WordPiece tokenizer is used directly with `max_length=128`.

## Data Augmentation

A lightweight **Random Word Swap** strategy is applied to the minority class only. Each sarcastic training sample produces 2 augmented copies by randomly swapping adjacent word pairs twice.

Word swap is preferred over synonym replacement for Indonesian because Indonesian WordNet coverage is limited and synonym substitution risks introducing out-of-domain vocabulary or altering the sarcastic intent. Adjacent swapping creates mild surface variation while preserving the original tokens.

<img width="1416" height="504" alt="class_balance" src="https://github.com/user-attachments/assets/0308c775-c9d0-4130-a856-9657febe0c4b" />

## Class Imbalance Handling

Two complementary strategies are applied simultaneously, on top of augmentation:

- **WeightedRandomSampler** during mini-batch construction, so each epoch sees a balanced class distribution regardless of raw frequency.
- **Weighted loss** using sklearn's balanced formula `n_samples / (n_classes * count_per_class)`. For BiLSTM this is applied as `pos_weight` in `BCEWithLogitsLoss`; for IndoBERT as `weight` in `CrossEntropyLoss`.

## Hyperparameter Tuning

All tuning runs are logged to **TensorBoard** (per-epoch scalars and per-config hparams) and exported to CSV under `logs/`. Each run is timestamped with a `RUN_ID` so multiple experiments can coexist.

### BiLSTM Grid Search

A grid search over 4 configurations (2 learning rates (1e-3, 5e-4) x 2 dropouts (0.5, 0.3), fixed hidden=128) is run for up to 10 epochs per config with early stopping (patience=5):

| Learning Rate | Dropout | Hidden | Val F1-macro |
| --- | --- | --- | --- |
| 1e-3 | 0.5 | 128 | 0.7730 |
| 5e-4 | 0.5 | 128 | 0.7626 |
| 1e-3 | 0.3 | 128 | 0.7587 |
| 5e-4 | 0.3 | 128 | **0.7841** |

**Best config:** `lr=5e-4`, `dropout=0.3`, `hidden_dim=128`. Tuning results are persisted to `logs/bilstm_tuning_results.csv`.

### IndoBERT Grid Search

A grid over 4 configurations (2 learning rates (3e-5, 5e-5) x 2 dropouts (0.1, 0.2), fixed warmup=0, epochs=3, weight_decay=0.1) is run with early stopping (patience=3):

| Learning Rate | Dropout | Warmup | Epochs | Weight Decay | Val F1-macro |
| --- | --- | --- | --- | --- | --- |
| 3e-5 | 0.1 | 0 | 3 | 0.1 | 0.7935 |
| 5e-5 | 0.1 | 0 | 3 | 0.1 | 0.7925 |
| 3e-5 | 0.2 | 0 | 3 | 0.1 | **0.8063** |
| 5e-5 | 0.2 | 0 | 3 | 0.1 | 0.7925 |

**Best config:** `lr=3e-5`, `dropout=0.2`, `warmup_steps=0`, `epochs=3`, `weight_decay=0.1`. Tuning results are persisted to `logs/indobert_tuning_results.csv`.

## Key Results

Final test set evaluation (538 samples, 134 sarcastic) after training each model with its best configuration:

<img width="1806" height="634" alt="metrics_comparison" src="https://github.com/user-attachments/assets/098de844-6d05-4753-9019-9d167f4046c6" />

| Metric | BiLSTM+Attention | IndoBERT |
| --- | --- | --- |
| Accuracy | 0.8271 | **0.8290** |
| F1-macro | 0.7370 | **0.7667** |
| F1 (sarcastic class) | 0.5830 | **0.6462** |
| Precision (sarcastic) | **0.7303** | 0.6667 |
| Recall (sarcastic) | 0.4851 | **0.6269** |
| ROC-AUC | 0.8563 | **0.8980** |
| Parameters | 3,253,166 | 124,442,882 |
| Training time | ~11.3 s | ~508.5 s |
| Epochs run | 15 (full) | 8 (early-stopped from 20, patience=7) |

Final test metrics are persisted to `logs/final_test_results.csv`.

### BiLSTM+Attention Classification Report

```
               precision    recall  f1-score   support
Non-sarcastic     0.8463    0.9406    0.8910       404
    Sarcastic     0.7303    0.4851    0.5830       134
     accuracy                         0.8271       538
    macro avg     0.7883    0.7128    0.7370       538
 weighted avg     0.8174    0.8271    0.8143       538
```

### IndoBERT Classification Report

```
               precision    recall  f1-score   support
Non-sarcastic     0.8786    0.8960    0.8873       404
    Sarcastic     0.6667    0.6269    0.6462       134
     accuracy                         0.8290       538
    macro avg     0.7727    0.7615    0.7667       538
 weighted avg     0.8258    0.8290    0.8272       538
```

### Key Insight

The two models are close on overall accuracy (0.8271 vs 0.8290), but IndoBERT wins on every metric that matters for the sarcastic minority class: **F1-sarc (+6.3 points), recall (+14.2 points), and ROC-AUC (+4.2 points)**. The BiLSTM achieves slightly higher precision on the sarcastic class (0.7303 vs 0.6667) but pays for it with much lower recall (0.4851 vs 0.6269) — it misses roughly half of all sarcastic tweets in test, while IndoBERT catches about two-thirds of them. The gap is consistent with what one would expect: IndoBERT's contextual subword embeddings, pretrained on a large Indonesian corpus, capture the pragmatic and lexical inversions that drive sarcastic intent in informal Indonesian Twitter text, while the BiLSTM's static FastText embeddings and smaller parameter budget overfit quickly (training F1 reaches 0.980 by epoch 12 while validation F1 falls back to 0.633). Class imbalance handling and word-swap augmentation help both models reach an accuracy plateau in the 0.82-0.83 range; closing the gap further requires the deeper representational capacity that IndoBERT provides.

## Installation

```bash
# Clone the repository
git clone https://github.com/aufamsp/AoL2_ComparativeStudyIndoSarcasm.git
cd AoL2_ComparativeStudyIndoSarcasm

# Install dependencies
pip install -r requirements.txt
```

## Usage

1. **Prepare the dataset.** Place the three CSV files in the working directory:

```
project/
├── train_twt.csv
├── validation_twt.csv
└── test.csv
```

Each CSV must contain two columns: `tweet` (string) and `label` (0 or 1).

2. **Download FastText Indonesian embeddings** (required for BiLSTM). The notebook does this automatically with `wget`:

```bash
wget https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.id.vec
```

3. **Run the Notebook**:

```bash
jupyter notebook AoL2_ComparativeStudyIndoSarcasm.ipynb
```

4. **Follow the Notebook Sections**:

   - 0. Imports and Setup (creates `logs/` and `weights/` folders, sets `RUN_ID`)
   - 1. Data Preprocessing (cleaning, EDA, vocabulary building, word cloud)
   - 2. Data Augmentation (random word swap on sarcastic samples)
   - 3. Class Imbalance Handling (class weights and WeightedRandomSampler)
   - 4. Hyperparameter Tuning (BiLSTM and IndoBERT grids with TensorBoard + CSV logging)
   - 5. Model Training (full runs, weight checkpointing, evaluation, confusion matrices, classification reports)
   - 6. Inference Demo (load the saved IndoBERT model and predict on unseen tweets)
   - 7. Package Artifacts for Submission (zip `logs/` and `weights/` into archives)

5. **View TensorBoard logs locally**:

```bash
tensorboard --logdir logs/tensorboard
```

Or inline in Colab:

```python
%load_ext tensorboard
%tensorboard --logdir logs/tensorboard
```

## Training Configuration

| Component | BiLSTM+Attention | IndoBERT |
| --- | --- | --- |
| Hardware | GPU (NVIDIA CUDA) | GPU (NVIDIA CUDA) |
| Framework | PyTorch 2.10.0+cu128 | PyTorch 2.10.0+cu128, Transformers, Accelerate |
| Epochs | 15 | up to 20 (early-stopped at 8) |
| Optimizer | Adam (lr=5e-4, weight_decay=1e-3) | AdamW (lr=3e-5, weight_decay=0.1) |
| Scheduler | ReduceLROnPlateau (patience=5, factor=0.5) | Linear schedule (no warmup) |
| Loss | BCEWithLogitsLoss (`pos_weight`) | CrossEntropyLoss (class weights) |
| Batch Sampler | WeightedRandomSampler | Shuffled |
| Batch Size | 32 | 32 |
| Gradient Clipping | 1.0 | 1.0 |
| Early Stopping | Best-val-loss checkpoint | Patience=7 on val F1-macro |
| Logging | TensorBoard + CSV | TensorBoard + CSV |
| Random Seed | 42 | 42 |

## Requirements
- torchvision
- transformers
- accelerate
- tensorboard
- gensim
- fasttext
- scikit-learn
- pandas
- numpy
- matplotlib
- seaborn
- wordcloud
- tqdm
