# call-first — who should Vinod call first?

A small machine-learning project that ranks my real freelance lead list into a call order, so every morning starts with the best leads, not a random spreadsheet row.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![scikit-learn 1.9.1](https://img.shields.io/badge/scikit--learn-1.9.1-orange.svg)](https://scikit-learn.org/)

```text
$ bash run.sh
Leads loaded: 307
Silhouette score: 0.172
Tier 1 — Call first     84
Tier 2 — Call next     114
Tier 3 — Call later    109
 1. [90] TOCO – Tooth Confidence — Bengaluru (Dental)
```

## What it is

I have 307 verified leads — local service businesses (dental clinics, salons, gyms, interior designers, clothing brands…) in Bengaluru, Hyderabad and other Indian cities, most of them with no website. That is exactly what I sell: websites and SEO. The problem is simple: with 307 names and one phone, who do you call first?

Call-First answers that in two ways:

1. **Clustering (KMeans, k=3)** — groups leads that look alike into 3 tiers.
2. **A transparent score (0–100)** — every lead gets points from a rule you can read in `call_first.py`. No black box: the weights are written in the code, and every ranked lead carries a one-line reason for its place.

Output: `data/ranked_leads.csv` — business, city, category, tier, score, and a reason, sorted best-first.

## Why it's different

It runs on **my own real lead list**, not a tutorial dataset. And it is **unsupervised on purpose**: nobody has recorded which leads said yes yet, so there are no labels to learn from. Instead of pretending otherwise, the project groups similar leads and scores them with an open rule.

## Quick start

```bash
bash run.sh
```

That runs `build_dataset.py` (sheet dumps → anonymised CSV) then `call_first.py` (cluster + score + ranked CSV + chart). Python 3.12 with scikit-learn 1.9.1, pandas, numpy, matplotlib.
