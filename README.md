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

## Features

| Feature | What it does |
|---|---|
| Messy-sheet normaliser | 8 tabs with different columns, free-text cities, ratings buried in sentences ("Proxy: Practo 5.0 (127 patient stories)") — `build_dataset.py` normalises it all by column name |
| 15 features per lead | Phone, WhatsApp, Instagram, email, named decision-maker, rating, review count, city and category flags, all scaled before clustering |
| KMeans tiers (k=3) | Clusters ordered by average score into Tier 1 (call first), Tier 2 (call next), Tier 3 (call later) |
| Transparent 0–100 score | Weights are written in the code — phone 20, WhatsApp 15, Instagram 10, decision-maker 10, city up to 10, and penalties for "called, no answer" (−15) and "not interested / dead number" (−100) |
| One-line reason per lead | Every ranked lead says why it sits where it does |
| DO NOT CALL flags | Leads that said no, or whose number is dead, are flagged and score 0 |

## Example output

Top 5 leads to call first (from the real run):

| # | Score | Lead | City | Why |
|---|---|---|---|---|
| 1 | 90 | TOCO – Tooth Confidence | Bengaluru | WhatsApp; named decision-maker; Instagram; 5.0★ (59 reviews) |
| 2 | 86 | Happy Teeth Dental Clinic and Implant Centre | Bengaluru | WhatsApp; named decision-maker; Instagram; 4.9★ (245 reviews) |
| 3 | 86 | Morceau Architects | Bengaluru | WhatsApp; named decision-maker; Instagram; 5.0★ (198 reviews) |
| 4 | 86 | Infodent Dental Clinic | Bengaluru | WhatsApp; named decision-maker; Instagram; 4.7★ (277 reviews) |
| 5 | 85 | Pari Dental Care | Bengaluru | WhatsApp; named decision-maker; Instagram; 4.9★ (155 reviews) |

![Tier sizes and average scores](outputs/tier_chart.png)

## Results (measured, 3 Dec 2026)

**Clustering quality — silhouette score: 0.172.** That is low, and it is reported as-is. It means the three groups overlap quite a bit: most leads share the same few yes/no traits, so no clustering can separate them cleanly. The tiers are still useful as a call order, but they are not three sharply different kinds of business — see Limits.

| Tier | Leads | Avg score | WhatsApp | Instagram | Decision-maker | Avg rating | Avg reviews |
|---|---|---|---|---|---|---|---|
| 1 — Call first | 84 | 75.3 | 100% | 100% | 80% | 4.81 | 196 |
| 2 — Call next | 114 | 49.6 | 90% | 87% | 18% | 4.97 | 57 |
| 3 — Call later | 109 | 49.4 | 0% | 0% | 63% | 4.81 | 509 |

Tier 1 is the sweet spot — reachable on WhatsApp and Instagram, usually with a named person to ask for. Tier 3 is the interesting one: big, well-reviewed clinics (509 reviews on average) with named decision-makers — but no WhatsApp or Instagram route at all, so they can only be reached by a plain phone call.

**One honest wrinkle:** Tier 2 and Tier 3 have almost the same average score (49.6 vs 49.4). The clustering split mainly on WhatsApp/social presence, while the score rewards reputation and city. Don't skip Tier 3: call its top leads by phone, just don't start the day there.

**Score range:** 0.0–89.5, median 55.0. 21 leads score 80 or more. **Flagged DO NOT CALL: 2** (one "not looking for a website", one dead number).
