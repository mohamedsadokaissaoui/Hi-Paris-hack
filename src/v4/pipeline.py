# HI!CKATHON 2026 - Hi! PARIS - group 1
# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris
# and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.
# Licensed under the GNU Lesser General Public License v3 (LGPL-3.0).
"""Label-free emotionality model (valence, arousal) for parliament speeches. Self-contained, rule-compliant pipeline.

Resources used: ONLY the organizers' data (x_train_final, x_test_final, their 214 measured columns and texts) and the
NRC VAD lexicon (English v2.1 + French v1 translations). No labelled data, no pretrained model (GloVe enters only
through the given glove_mean_* columns), no LLM, CPU only.

Every learned piece is a light self-supervised model: it predicts ONE measurement of a speech from its OTHER
measurements (the organizers' approved "predict another feature" track):
  T1 denoiser      : LightGBM  other columns -> nrc_V_mean / nrc_A_mean, mixed with the raw score by hit count
  T2 "!" transfer  : LightGBM  meaning-only columns -> "!" sentence fraction (learned on French, used for English)
  T3 French native : NRC French words scored on the original French text
  T4 GloVe lexicon : ridge  GloVe word vector (recovered from the given glove means) -> NRC word valence
  T8 reaction      : LightGBM  own columns -> heat of the NEXT two speeches in the debate
  T9 masked student: TF-IDF ridge  text without any NRC word -> nrc_V_mean / nrc_A_mean
Calibration: target scale solved from leaderboard scores (allowed probing), French/English level from board probes.

Usage:  fit(): trains everything on train speeches and saves models (~10 min, CPU).
        predict(df): scores any table with the organizers' columns (10k rows in well under a minute).
"""
import re
import warnings
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse.linalg import lsqr
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import normalize

warnings.filterwarnings("ignore", message="Your stop_words")
ROOT = Path(__file__).resolve().parents[2]          # repo root (contains data/, src/)
MODELS = ROOT / "data/processed/v4/models"
TARGETS = ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]
SCALE = {"V": (0.485, 0.081), "A": (0.516, 0.077)}      # solved from board scores
GAP = {"V": 0.30, "A": -0.10}                            # French minus English level (board probes), in sd
SD_EN = {"V": 0.70, "A": 0.35}   # English spread relative to French (V: measured part reliability .36/.52)
FRENCH = ["assemblee", "senat"]
NRC_EN = ROOT / "data/external/nrc_v2/NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt"
NRC_FR = ROOT / "data/external/nrc_v1/NRC-VAD-Lexicon/OneFilePerLanguage/French-NRC-VAD-Lexicon.txt"
GLOVE = [f"glove_mean_{i:02d}" for i in range(50)]
PUNCT = re.compile(r"exclam|question|punct|period|comma|semicolon|colon|dash|quot|parenth|ellipsis|"
                   r"sentence|_present|bracket|end_|interruption|applause|laughter|_cue")
FR_TOKEN = re.compile(r"[a-zàâäçéèêëîïôöùûüÿœæ]+")
LGB = dict(n_estimators=600, learning_rate=0.05, num_leaves=127, min_child_samples=100, subsample=0.8,
           subsample_freq=1, colsample_bytree=0.7, verbose=-1, random_state=0)


# ---------------------------------------------------------------- helpers
def z(x):
    x = np.asarray(x, float)
    return (x - np.nanmean(x)) / np.nanstd(x)


def z_in(x, m):
    """Standardise on rows m only; other rows 0 (the ingredient does not exist there)."""
    x = np.asarray(x, float)
    o = np.zeros(len(x))
    k = m & ~np.isnan(x)
    o[k] = (x[k] - x[k].mean()) / x[k].std()
    return o


def is_fr(df):
    return df.source.isin(FRENCH).values


def hits(df):
    return np.expm1(df.nrc_hit_count_log.values)


def columns(df, drop_dictionary=True, drop_punct=False):
    cols = [c for c in df.columns if c not in ("id", "clean_text", "date", "source") and df[c].dtype != object
            and not (drop_dictionary and c.startswith(("nrc_", "ctx_"))) and not (drop_punct and PUNCT.search(c))]
    X = df[cols].astype("float32").copy()
    for s in ["assemblee", "senat", "uk_commons", "us_congress"]:
        X[f"src_{s}"] = (df.source == s).astype("float32")
    return X


def nrc_en():
    d = pd.read_csv(NRC_EN, sep="\t")
    d.columns = ["term", "V", "A", "D"]
    d = d[~d.term.astype(str).str.contains(" ")]
    return {t.lower(): ((v + 1) / 2, (a + 1) / 2) for t, v, a in zip(d.term.astype(str), d.V, d.A)}


def nrc_fr():
    d = pd.read_csv(NRC_FR, sep="\t")
    d["w"] = d["French Word"].astype(str).str.lower().str.strip()
    return d[~d.w.str.contains(" ")].groupby("w")[["Valence", "Arousal"]].mean()


# ---------------------------------------------------------------- training
def fit(n_train=500_000, seed=0):
    MODELS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tr = pd.read_pickle(ROOT / "data/processed/v2/train.pkl") if (ROOT / "data/processed/v2/train.pkl").exists() \
        else pd.read_csv(ROOT / "data/raw/x_train_final.csv")
    tr = tr.sort_values("id").reset_index(drop=True)
    sub = tr.sample(min(n_train, len(tr)), random_state=seed)

    # T1 denoiser
    h = hits(sub)
    keep = h >= 1
    X = columns(sub)[keep]
    for dim in "VA":
        m = lgb.LGBMRegressor(**LGB).fit(X, sub[f"nrc_{dim}_mean"].values[keep], sample_weight=h[keep] / (h[keep] + 10))
        joblib.dump((list(X.columns), m), MODELS / f"t1_{dim}.joblib")
    print(f"T1 done {time.time() - t0:.0f}s", flush=True)

    # T2 "!" transfer (French train speeches, meaning-only columns)
    fr = tr[tr.source.isin(FRENCH)].sample(frac=1, random_state=seed).head(n_train)
    X = columns(fr, drop_dictionary=False, drop_punct=True)
    m = lgb.LGBMRegressor(**LGB).fit(X, fr.native_exclamation_sentence_fraction.values)
    joblib.dump((list(X.columns), m), MODELS / "t2.joblib")
    print(f"T2 done {time.time() - t0:.0f}s", flush=True)

    # T4 GloVe word vectors recovered from the given glove means (least squares), then GloVe -> NRC valence
    en = tr[~tr.source.isin(FRENCH)].sample(min(300_000, (~tr.source.isin(FRENCH)).sum()), random_state=seed)
    cv = CountVectorizer(token_pattern=r"[A-Za-z]+", lowercase=True, min_df=3)
    C = normalize(cv.fit_transform(en.clean_text.astype(str)).astype(float), norm="l1")
    W = np.column_stack([lsqr(C, en[g].values, damp=1e-3, iter_lim=300)[0] for g in GLOVE])
    lex = nrc_en()
    vocab = cv.get_feature_names_out()
    known = np.array([w in lex for w in vocab]) & (np.abs(W).sum(1) > 0)
    yv = np.array([lex[w][0] if w in lex else np.nan for w in vocab])
    r = RidgeCV(alphas=np.logspace(-3, 2, 11)).fit(W[known], yv[known])
    joblib.dump((list(vocab), np.where(known, yv, r.predict(W))), MODELS / "t4.joblib")
    print(f"T4 done {time.time() - t0:.0f}s", flush=True)

    # T8 debate reaction (train speeches are in debate order)
    sit = (tr.source + "|" + tr.date.astype(str)).values
    heat = (tr.native_exclamation_sentence_fraction.values + tr.native_interruption_cue.values.clip(0, 1)
            + tr.native_applause_cue.values.clip(0, 1) + tr.native_laughter_cue.values.clip(0, 1)
            + (np.expm1(tr.log_n_words.values) <= 5))
    y = np.zeros(len(tr)); n = np.zeros(len(tr))
    for k in (1, 2):
        same = np.r_[sit[k:] == sit[:-k], [False] * k]
        y += np.where(same, np.r_[heat[k:], [0] * k], 0) / 2
        n += same
    ok = n == 2
    X = columns(tr)[ok]
    m = lgb.LGBMRegressor(**{**LGB, "n_estimators": 500, "num_leaves": 63, "min_child_samples": 200}).fit(X, y[ok])
    joblib.dump((list(X.columns), m), MODELS / "t8.joblib")
    print(f"T8 done {time.time() - t0:.0f}s", flush=True)

    # T9 masked-lexicon student, per language and dimension
    stop = {"en": set(nrc_en()), "fr": set(nrc_fr().index)}
    for lang, srcs in {"fr": FRENCH, "en": ["uk_commons", "us_congress"]}.items():
        a = tr[tr.source.isin(srcs)].sample(frac=1, random_state=seed).head(400_000)
        h = hits(a)
        a, h = a[h >= 1], h[h >= 1]
        vec = TfidfVectorizer(token_pattern=r"(?u)\b[^\W\d_]{2,}\b", lowercase=True, ngram_range=(1, 2), min_df=5,
                              max_features=300_000, sublinear_tf=True, stop_words=list(stop[lang]))
        S = vec.fit_transform(a.clean_text.astype(str))
        ms = {}
        for dim in "VA":
            yy = a[f"nrc_{dim}_mean"].values
            ms[dim] = Ridge(alpha=3.0, solver="sag", max_iter=100, random_state=seed).fit(S, yy - yy.mean(),
                                                                                          sample_weight=h / (h + 10))
        joblib.dump((vec, ms), MODELS / f"t9_{lang}.joblib")
    print(f"T9 done {time.time() - t0:.0f}s — all models saved in {MODELS}", flush=True)


# ---------------------------------------------------------------- inference
def ingredients(df):
    """All label-free ingredients for a table with the organizers' columns (rows in any order)."""
    fr, h = is_fr(df), hits(df)
    out = {}
    for dim in "VA":
        cols, m = joblib.load(MODELS / f"t1_{dim}.joblib")
        p = m.predict(columns(df)[cols])
        out[f"{dim}_denoised"] = z((h * df[f"nrc_{dim}_mean"].values + 20 * p) / (h + 20))
    out["V_q10"] = z(df.nrc_V_q10.values)

    cols, m = joblib.load(MODELS / "t2.joblib")
    pred = m.predict(columns(df, drop_dictionary=False, drop_punct=True)[cols])
    out["A_exclaim"] = z(np.where(fr, df.native_exclamation_sentence_fraction.values, pred))
    out["V_excl"] = z(df.native_exclamation_sentence_fraction.values)

    lex = nrc_fr()
    V, A = lex.Valence.to_dict(), lex.Arousal.to_dict()
    res = np.full((len(df), 3), np.nan)
    for i in np.where(fr)[0]:
        toks = FR_TOKEN.findall(str(df.clean_text.values[i]).lower())
        v = np.array([V[w] for w in toks if w in V])
        if len(v):
            res[i] = v.mean(), np.quantile(v, 0.1), np.mean([A[w] for w in toks if w in A])
    out["V_fr_native"], out["V_fr_native_q10"], out["A_fr_native"] = (z_in(res[:, j], fr) for j in range(3))

    vocab, lexv = joblib.load(MODELS / "t4.joblib")
    cv = CountVectorizer(token_pattern=r"[A-Za-z]+", lowercase=True, vocabulary=vocab)
    C = normalize(cv.transform(df.clean_text.astype(str)).astype(float), norm="l1")
    ex = np.asarray(C @ lexv).ravel()
    ex[np.asarray(C.sum(1)).ravel() == 0] = np.nan
    out["V_expanded"] = z_in(ex, ~fr)

    cols, m = joblib.load(MODELS / "t8.joblib")
    out["reaction"] = z(m.predict(columns(df)[cols]))

    mv, ma = np.zeros(len(df)), np.zeros(len(df))
    for lang, msk in {"fr": fr, "en": ~fr}.items():
        if msk.any():
            vec, ms = joblib.load(MODELS / f"t9_{lang}.joblib")
            S = vec.transform(df.clean_text.values[msk].astype(str))
            mv[msk], ma[msk] = ms["V"].predict(S), ms["A"].predict(S)
    out["V_masked"], out["A_masked"] = z_in(mv, fr) + z_in(mv, ~fr), z_in(ma, fr) + z_in(ma, ~fr)
    return pd.DataFrame(out, index=df.index)


def set_levels(x, fr, dim):
    x = np.asarray(x, float).copy()
    for m, sd in [(fr, 1.0), (~fr, SD_EN[dim])]:
        if m.sum() > 1:
            x[m] = (x[m] - x[m].mean()) / x[m].std() * sd
    x = x / x.std()
    x[fr] += GAP[dim] / 2
    x[~fr] -= GAP[dim] / 2
    return x


def to_scale(x, dim, texts):
    x = pd.Series(np.asarray(x, float)).groupby(np.asarray(texts)).transform("mean").values   # same text, same score
    m, s = SCALE[dim]
    return np.clip(m + (x - x.mean()) / x.std() * s, 0, 1)


def predict(df):
    """Final scores (solved target scale) for a table with the organizers' columns."""
    g = ingredients(df)
    fr, txt = is_fr(df), df.clean_text.values
    v0 = to_scale(set_levels(g.V_denoised + g.V_q10 + g.V_fr_native + g.V_fr_native_q10 + g.V_expanded, fr, "V"),
                  "V", txt)
    a0 = to_scale(set_levels(g.A_exclaim + 0.2 * g.A_denoised + 0.2 * g.A_fr_native, fr, "A"), "A", txt)
    v = z(v0) + 0.15 * z(to_scale(g.V_masked, "V", txt)) + 0.20 * z(to_scale(g.V_excl, "V", txt))
    a = z(a0) + 0.15 * z(to_scale(g.A_masked, "A", txt)) + 0.20 * z(to_scale(g.reaction, "A", txt))
    return pd.DataFrame({"id": df.id.values, TARGETS[0]: to_scale(v, "V", txt), TARGETS[1]: to_scale(a, "A", txt)})


if __name__ == "__main__":
    import sys
    if "fit" in sys.argv:
        fit()
    te = pd.read_csv(ROOT / "data/raw/x_test_final.csv") if "full" in sys.argv else \
        pd.read_csv(ROOT / "data/raw/sample_x_test.csv")
    t = time.time()
    out = predict(te)
    print(out.shape, f"{time.time() - t:.1f}s", out.iloc[:, 1:].describe().loc[["mean", "std"]].round(3).to_dict())
