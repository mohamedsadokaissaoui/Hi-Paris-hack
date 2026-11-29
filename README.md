<div align="center">

# 🗳️ Hi!ckathon 2026 · Label-free emotionality of parliament speeches

**How positive and how heated is a speech? Valence and arousal for 372,812 speeches from four parliaments, scored without one emotion label**

Hi!ckathon #7 · Hi! PARIS (HEC Paris × Institut Polytechnique de Paris) · theme *AI & Democracy* · **Group 1**

![Hi! PARIS](https://img.shields.io/badge/Hi!ckathon-2026-6c8ef5?style=flat-square)
![labels](https://img.shields.io/badge/emotion%20labels-none-2d333b?style=flat-square)
![self-supervised](https://img.shields.io/badge/self--supervised-6%20small%20models-2d333b?style=flat-square)
![CPU](https://img.shields.io/badge/CPU%20only-~10%20min%20train-2d333b?style=flat-square)
![LightGBM](https://img.shields.io/badge/LightGBM%20%C2%B7%20ridge%20%C2%B7%20NRC%20VAD-2d333b?style=flat-square)
![license](https://img.shields.io/badge/license-LGPL--3.0-2d333b?style=flat-square)

<br>

<img src="assets/pipeline.png" width="100%" alt="three steps: what we are given, hide one measurement and learn it back, mix calibrate and place on the valence-arousal map">
<br><sub>editable source: <a href="assets/pipeline.excalidraw"><code>assets/pipeline.excalidraw</code></a> (open it at <a href="https://excalidraw.com">excalidraw.com</a>)</sub>

</div>

---

## TL;DR

> For every speech, predict **valence** (negative ↔ positive) and **arousal** (calm ↔ intense). There are **no training labels**, and the rules forbid labelled datasets, pretrained language models, LLM-made labels and GPUs.
>
> The only supervision left is **the data itself**. Each speech comes with many measurements of the same underlying emotion: dictionary scores, "!", applause and interruption cues, GloVe meaning, length, and the reaction of the room. So every learned piece of the model is a **small self-supervised model that hides one measurement and learns it back from the others**:
>
> | | hides | learns it from |
> |---|---|---|
> | **T1** denoiser | the dictionary score | everything else |
> | **T2** "!" transfer | the "!" rate | meaning only, learned on French, applied to English |
> | **T3** French native | (a second view) | French NRC words on the original French text |
> | **T4** GloVe lexicon | a word's valence | its GloVe vector |
> | **T8** reaction | how heated the **next two** speeches are | the speech itself |
> | **T9** masked student | the dictionary score | the text with **every dictionary word deleted** |
>
> The pieces are z-scored, blended with hand-set weights, corrected for the French/English gap, and put on the target scale. Everything trains in **~10 minutes on a CPU**, and **10,000 speeches are scored in well under a minute**.

## Contents

1. [The challenge](#1--the-challenge)
2. [The idea: predict one measurement from the others](#2--the-idea-predict-one-measurement-from-the-others)
3. [The six pieces](#3--the-six-pieces)
4. [Blend](#4--blend)
5. [Calibration](#5--calibration)
6. [Results & what did not work](#6--results--what-did-not-work)
7. [Explainability & fairness checks](#7--explainability--fairness-checks)
8. [Hyper-parameters](#8--hyper-parameters)
9. [Repository & how to run](#9--repository--how-to-run)
10. [Limits](#10--limits)
11. [References & license](#11--references--license)

---

## 1 · The challenge

| | |
|---|---|
| **Speeches** | Assemblée nationale and Sénat (French), UK House of Commons and US Congress (English) |
| **Train** | ~870k **unlabelled** speeches |
| **Test** | **372,812** speeches |
| **Given per speech** | the text (`clean_text`) + **214 measured columns**: NRC dictionary statistics (`nrc_*`), 50 averaged GloVe dimensions (`glove_mean_00…49`), punctuation and sentence statistics, applause / laughter / interruption cues, length, source, date |
| **Targets** | `valence_chunks_weighted_mean`, `arousal_chunks_weighted_mean`, both in [0, 1] |
| **Metric** | Lin's **concordance correlation coefficient** (CCC) |
| **Code assessment** | the examiner runs the notebook live on the **first 10,000 lines** of a file they provide |

CCC rewards correlation **and** getting the level and spread right:

$$
\mathrm{CCC} = \frac{2\,\rho\,\sigma_{\hat y}\,\sigma_y}{\sigma_{\hat y}^2 + \sigma_y^2 + (\mu_{\hat y} - \mu_y)^2}
$$

so a model that ranks speeches perfectly but on the wrong scale still loses points. That is why [calibration](#5--calibration) matters.

**Rules (as of 29 November).**

| ✅ allowed and used | ❌ not used |
|---|---|
| the organizers' data: texts + 214 columns + unlabelled train speeches | any labelled emotion dataset (EmoBank, ParlaSent, …) |
| the **NRC VAD lexicon** (English v2.1, French v1 translations) | pretrained language models. GloVe enters **only** through the given `glove_mean_*` columns |
| our own light models trained from scratch, on CPU | LLM-made labels, AutoML, GPUs, scraping |
| the organizers' approved track: *"predict another feature"* | |

> We first had a stronger model built on EmoBank (valence **.65**, arousal **.77**). When labelled data was banned, we **deleted it from the pipeline and rebuilt everything** from scratch. This repo is that rebuild.

---

## 2 · The idea: predict one measurement from the others

Without labels, supervision has to come from the data. A speech's emotion leaks into many columns at once. An angry speech has negative dictionary words, more "!", more interruptions, a certain GloVe meaning, and it provokes the next speakers. Each of these measurements is **noisy and incomplete on its own**, but they are **redundant**.

So each learned piece **hides one measurement and predicts it from the others**. What survives in the prediction is the part of that measurement that is **shared** with the rest of the speech, which is more likely to be the underlying emotion than noise. This is the organizers' approved *"predict another feature"* track, and no emotion label is involved anywhere.

---

## 3 · The six pieces

### T1 · Denoiser: the dictionary score, without the noise

**Problem.** `nrc_V_mean` / `nrc_A_mean` average the NRC ratings of the words in a speech. With 2 rated words, the score is mostly noise.
**Piece.** LightGBM predicts `nrc_V_mean` (and `nrc_A_mean`) from **all other columns**: GloVe, rhetoric, style, length, source. Every dictionary column (`nrc_*`, `ctx_*`) is removed from the inputs. Training uses speeches with ≥ 1 rated word, weighted by $h/(h+10)$ where $h$ is the number of rated words.
**Use.** Raw and predicted scores are **mixed by hit count**, so short speeches lean on the prediction and long ones on the dictionary:

$$
V_{\text{denoised}} = \frac{h \cdot \text{nrc}_V + 20 \cdot \widehat{\text{nrc}}_V}{h + 20}
$$

### T2 · "!" transfer: arousal for English speeches

**Problem.** "!" is the best single arousal signal, but **UK and US records rarely transcribe it**, while French records do.
**Piece.** On **French** speeches only, LightGBM predicts the "!" sentence fraction from **meaning-only columns**. Every punctuation, sentence, cue and bracket column is dropped (a regex on the column names), so it cannot cheat by reading the punctuation.
**Use.** French speeches keep their real "!" rate. English speeches get the **predicted** one: *how much "!" this speech would have had if it had been transcribed like the French ones.*

### T3 · French native: a second view that skips the translation

The given dictionary columns were computed on the **English translation** of French speeches. T3 tokenises the **original French text** and scores it with the **French NRC lexicon**: mean valence, 10th-percentile valence and mean arousal. This gives a second view with independent errors. It is standardised within French speeches only (0 elsewhere).

### T4 · GloVe lexicon: rating the words NRC never rated

1. **Recover word vectors.** Each speech's `glove_mean_k` is (close to) the average of its words' GloVe vectors. With $C$ the L1-normalised word-count matrix of 300k English speeches, solve $C\,W \approx G$ for the word vectors $W$, one least-squares problem per dimension (`scipy lsqr`, damping 1e-3). No GloVe file is ever loaded.
2. **Learn GloVe → valence** with a `RidgeCV` on the words NRC does rate.
3. **Rate every word.** NRC words keep their rating, all others get the ridge prediction. A speech's score is the average over its words (`V_expanded`, English only).

### T8 · Reaction: how much a speech provokes the room

Train speeches are **in debate order**, so the next speakers' behaviour is a free measurement of how a speech landed. Define the *heat* of a speech:

$$
\text{heat} = \text{"!" fraction} + \text{interruption} + \text{applause} + \text{laughter} + \mathbb{1}[\le 5 \text{ words}]
$$

(cues clipped to [0, 1]; very short speeches are often interjections). LightGBM learns to predict the **mean heat of the next two speeches in the same sitting** (`source | date`) from the speech's own columns. The output feeds arousal.

### T9 · Masked student: emotion a dictionary cannot see

Per language, a TF-IDF (1–2-grams, 300k features) is built with **every NRC word as a stop word**, so the dictionary words are deleted from the text. A ridge then learns `nrc_V_mean` / `nrc_A_mean` from **what is left**. It can only succeed through phrases and context that *co-occur* with emotional words, such as *"I must insist"* or *"shame on"*. This makes it the most "linguistic" ingredient, and its errors are the least correlated with the dictionary's.

### Raw columns

Two given columns enter directly: `nrc_V_q10` (the 10th-percentile word valence: one very negative word matters) and the "!" fraction (also a valence cue).

---

## 4 · Blend

Every ingredient is **z-scored** first, so the weights are comparable. The ones that exist only for one language (T3, T4) are standardised within that language and set to 0 elsewhere.

$$
\begin{aligned}
v_0 &= \text{calibrate}\big(V_{\text{denoised}} + V_{q10} + V_{\text{fr native}} + V_{\text{fr native},q10} + V_{\text{expanded}}\big)\\
\text{valence} &= \text{calibrate}\big(z(v_0) + 0.15\,z(V_{\text{masked}}) + 0.20\,z(\text{"!"})\big)\\[4pt]
a_0 &= \text{calibrate}\big(A_{\text{exclaim}} + 0.2\,A_{\text{denoised}} + 0.2\,A_{\text{fr native}}\big)\\
\text{arousal} &= \text{calibrate}\big(z(a_0) + 0.15\,z(A_{\text{masked}}) + 0.20\,z(\text{reaction})\big)
\end{aligned}
$$

With no labels there is nothing to fit the weights on. They are set by hand: equal weights for the strong "core" signals, and small weights (0.15–0.20) for the newer, weaker ingredients.

---

## 5 · Calibration

CCC punishes a wrong mean or spread, so the last step puts the scores on the target's scale.

**Set levels (French vs English).** French and English speeches are standardised separately. English gets a smaller spread (valence × 0.70, arousal × 0.35): English arousal is nearly invisible without "!", and part of the English valence signal is unreliable. Then the two languages are shifted apart by a fixed gap:

| | French − English gap | English spread |
|---|---|---|
| valence | +0.30 sd | × 0.70 |
| arousal | −0.10 sd | × 0.35 |

**To scale.** Scores are mapped to the target's mean and standard deviation and clipped to [0, 1]:

| | mean | sd |
|---|---|---|
| valence | 0.485 | 0.081 |
| arousal | 0.516 | 0.077 |

These constants (the target scale and the French/English gap) were **solved from leaderboard scores**. Because CCC depends on the mean and variance, a few probe submissions are enough to pin them down. This probing was allowed.

**Same text → same score.** Identical texts (repeated formulas, procedural lines) are averaged so they always get identical predictions.

---

## 6 · Results & what did not work

| | valence | arousal |
|---|---|---|
| given dictionary alone | 0.41 | – |
| **this pipeline** (interim board, `v4_nolabel`) | ≈ 0.50 *(expected)* | **0.69** |
| *earlier EmoBank model (banned, deleted)* | *0.65* | *0.77* |

<!-- final leaderboard / rank: add here -->

**Tried and dropped**

- **Denoising alone**: +0.02, so it is useful only as one ingredient among several.
- **Reaction model as the main arousal signal**: it mostly re-learns the speech's own "!", so it's kept at weight 0.20.
- **Self-training** on the model's own predictions: no gain.
- **Vox Populi text**: no emotion signal.

---

## 7 · Explainability & fairness checks

The notebook includes three checks that run on the 10k live sample:

- **What each ingredient sees.** The correlation of every ingredient with the final valence and arousal.
- **What the models rely on.** The top LightGBM gain importances of T1 (valence denoiser) and T2 ("!" transfer).
- **Fairness by parliament.** Mean and spread of both scores per source, to spot a parliament that is systematically pushed up or down by the language pipeline rather than by its speeches.

---

## 8 · Hyper-parameters

| piece | model | key settings |
|---|---|---|
| T1 | LightGBM regressor (× 2) | 600 trees, lr 0.05, 127 leaves, min child 100, subsample 0.8, colsample 0.7 · weight $h/(h+10)$ · no `nrc_*`/`ctx_*` inputs |
| T2 | LightGBM regressor | same trees · French only · punctuation/cue columns dropped |
| T3 | lexicon | French NRC v1, regex tokeniser with accents · mean, q10, arousal mean |
| T4 | `lsqr` + `RidgeCV` | 300k English speeches, min_df 3, damping 1e-3, 300 iterations · α ∈ logspace(−3, 2) |
| T8 | LightGBM regressor | 500 trees, 63 leaves, min child 200 · target = mean heat of next 2 speeches, same sitting |
| T9 | TF-IDF + ridge (per language × dim) | 1–2-grams, min_df 5, 300k features, sublinear tf, NRC words as stop words · ridge α 3 (sag) · weight $h/(h+10)$ |
| all | | seed 0 · CPU only |

---

## 9 · Repository & how to run

```text
.
├── src/v4/pipeline.py              # the whole model: fit() and predict(df)
├── notebooks/GROUP1_FINALCODE.ipynb # live run, explainability, fairness, full submission
├── data/                           # empty skeleton (see data/README.md for what goes where)
│   ├── raw/  external/  processed/v4/models/
├── submissions/                    # written by the notebook
├── assets/pipeline.png / .excalidraw
├── requirements.txt
├── LICENSE  (LGPL-3.0)  ·  COPYING  (GPL-3.0, which the LGPL builds on)
└── README.md
```

**1. Install**

```bash
pip install -r requirements.txt
```

**2. Add the data**: the organizers' CSVs and the NRC lexicon go at the paths listed in [`data/README.md`](data/README.md).

**3. Train** (≈ 10–15 min, CPU), then score the sample file or the full test set:

```bash
python src/v4/pipeline.py fit          # train every piece, save to data/processed/v4/models/
python src/v4/pipeline.py              # score data/raw/sample_x_test.csv
python src/v4/pipeline.py full         # score data/raw/x_test_final.csv
```

**4. Notebook.** Open `notebooks/GROUP1_FINALCODE.ipynb`. `TRAIN = False` loads the saved models. For the live assessment, set `DATA_PATH` to the examiner's file. Only its first 10,000 lines are read.

**From Python:**

```python
from src.v4 import pipeline as P
scores = P.predict(df)          # df = any table with the organizers' columns
parts  = P.ingredients(df)      # every ingredient, z-scored, for inspection
```

---

## 10 · Limits

- **English arousal is almost invisible.** UK and US records hardly transcribe "!", so English arousal leans on T2's *predicted* "!" and on T8.
- **French goes through a translation layer** for every given column. T3 is the only piece that reads the original French.
- **Lexical, not felt, emotion.** Without human labels, the model measures how emotional the *language* is, not how the speaker felt or how listeners perceived it.
- **NRC reflects crowd-rated English word norms**, with their own cultural and demographic biases, and the French lexicon is a translation of them.
- **Hand-set blend weights and board-solved constants.** Nothing is fitted on labels, so the constants are tied to this test distribution.

---

## 11 · References & license

- S. M. Mohammad. **NRC VAD Lexicon v2: Norms for Valence, Arousal, and Dominance for over 55k English Terms.** 2025. [arXiv:2503.23547](https://arxiv.org/abs/2503.23547) · [lexicon page](https://saifmohammad.com/WebPages/nrc-vad.html)
- S. M. Mohammad. **Obtaining Reliable Human Ratings of Valence, Arousal, and Dominance for 20,000 English Words.** ACL 2018.
- J. Pennington, R. Socher, C. Manning. **GloVe: Global Vectors for Word Representation.** EMNLP 2014.
- G. Ke et al. **LightGBM: A Highly Efficient Gradient Boosting Decision Tree.** NeurIPS 2017.
- L. I.-K. Lin. **A Concordance Correlation Coefficient to Evaluate Reproducibility.** *Biometrics*, 1989.
- J. A. Russell. **A Circumplex Model of Affect.** *Journal of Personality and Social Psychology*, 1980 (the valence–arousal map in the figure).

**License.** HI!CKATHON 2026 - Hi! PARIS - group 1. The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center. Licensed under the **GNU Lesser General Public License v3 (LGPL-3.0)**: see [`LICENSE`](LICENSE) and [`COPYING`](COPYING).

The NRC VAD lexicon is **not** included. It is free for research and educational use, and you have to download it yourself.

<div align="center"><sub>Hi!ckathon 2026 · Group 1 · Mohamed Sadok Aissaoui and team</sub></div>
