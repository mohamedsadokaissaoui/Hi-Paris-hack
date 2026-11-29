# Data layout

Nothing in here is committed: the competition data belongs to the organizers and the NRC lexicon has its own licence.
Put the files exactly at these paths (they are hard-coded in `src/v4/pipeline.py`):

```text
data/
├── raw/
│   ├── x_train_final.csv          # organizers: unlabelled train speeches + 214 measured columns
│   ├── x_test_final.csv           # organizers: test speeches
│   ├── y_test_zero.csv            # organizers: id order for the submission
│   └── sample_x_test.csv          # organizers: small sample, used by `python src/v4/pipeline.py`
├── external/
│   ├── nrc_v2/NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt
│   └── nrc_v1/NRC-VAD-Lexicon/OneFilePerLanguage/French-NRC-VAD-Lexicon.txt
└── processed/
    ├── v2/train.pkl               # optional: a pickled copy of x_train_final (faster to load)
    └── v4/models/                 # written by fit(): t1_V, t1_A, t2, t4, t8, t9_fr, t9_en (.joblib)
```

The NRC VAD lexicon (v2.1 for English, v1 for the French translations) is free for research and education
(non-commercial use). Download it from Saif Mohammad's page: <https://saifmohammad.com/WebPages/nrc-vad.html>.
