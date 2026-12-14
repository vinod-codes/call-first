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
pip install -r requirements.txt
python call_first.py   # cluster + score the committed anonymised CSV
```

`bash run.sh` does the same and additionally rebuilds the anonymised CSV from the raw sheet dumps when they are present (`build_dataset.py`); on a fresh clone the raw dumps are absent by design (they contain real phone numbers and are gitignored), so `run.sh` skips the rebuild and ranks the committed `data/leads_anonymised.csv` directly. Python 3.12; dependencies are pinned in `requirements.txt`. Paths are anchored to the script folder, so it runs from any working directory.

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

## Data

Source: Google Sheet **"No-website leads — 25 Nov 2026"**, 8 data tabs, 307 leads, read with the Sheets API on 3 Dec 2026. Raw tab dumps live in `data/raw/` (working files only — they contain phone numbers and are excluded from any repo by `.gitignore`). The committed CSV keeps business names, cities, categories and public ratings/reviews only — contact details never leave the raw dumps; the businesses listed are public listings compiled for the author's own outreach.

The committed dataset `data/leads_anonymised.csv` keeps **business name, city, category and derived yes/no features only**. No phone numbers, no email addresses, no Instagram handles, no people's names.

| Fact | Number |
|---|---|
| Leads total | 307 (100 + 100 + 50 + 8 + 8 + 15 + 23 + 3 across the 8 tabs, 0 duplicates) |
| Cities | Bengaluru 114 · Hyderabad 19 · Other India 124 · Non-India 50 |
| Phone present | 306 of 307 |
| WhatsApp reachable | 187 of 307 |
| Has a website | 0 of 307 (the whole sheet is a no-website list) |
| Top categories | Dental 73 · Salon & Beauty 66 · Home & Interiors 52 |

## Tech stack

| Layer | Technology | Why |
|---|---|---|
| Clustering | KMeans (k=3) | No outcome labels exist, so group similar leads instead of predicting |
| Scoring | Hand-written weighted rule | Transparent — every point can be read and argued with |
| Data | pandas | Cleaning 8 messy sheet tabs into one tidy CSV |

## Project structure

```text
call-first/
├── build_dataset.py          # reads the 8 sheet tabs, writes the anonymised CSV
├── call_first.py             # features → KMeans tiers → score → ranked CSV + chart
├── run.sh                    # runs both scripts in order
├── data/
│   ├── leads_anonymised.csv  # 307 leads, no phone numbers, no emails, no names
│   └── ranked_leads.csv      # all 307 leads ranked, best first, with a reason each
├── outputs/
│   └── tier_chart.png        # bar chart of tier sizes and average scores
└── README.md
```

`data/raw/` (raw sheet dumps with phone numbers) is never committed.

## Testing

There are no automated tests in this repo. Results are verified by re-running `bash run.sh`, which prints the silhouette score, tier sizes and profiles, the top 10 leads and the do-not-call count — the numbers in this README come from that run.

## Limits

- **This is unsupervised — there are no outcome labels, so there is no accuracy number.** Nobody has recorded which leads said yes yet. The tiers are a starting call order, not predictions of who will buy.
- **A high score does not mean the business will say yes.** It means the lead is reachable, reputable and in the right city. A 5-star clinic can still say no, and a 3-star shop can still buy.
- **The silhouette score (0.172) is low.** The three tiers overlap; treat the boundary between Tier 2 and Tier 3 as soft — their average scores are nearly identical (49.6 vs 49.4).
- **The weights are judgement calls**, not learned from data. Bengaluru gets 10 points because it is my home market, not because data proved it closes better. When call outcomes are logged, the weights should be replaced by what actually worked.
- **Missing data is treated as zero.** A lead with no recorded rating scores 0 on rating — that may mean "not rated" rather than "bad".
- **Ratings are sometimes proxies** (JustDial/Practo numbers copied into the Google-rating column), not verified Google ratings.
- **Non-India leads (50) score 0 on city** and land at the bottom. A deliberate choice — they are a different market — not a finding.
- Runs locally only; not deployed anywhere.

## What I learned

- **Clustering** means grouping things that look alike, without anyone telling the computer the right answer first. Here the "things" are leads and "look alike" means similar phone/WhatsApp/rating/city numbers.
- **KMeans** is one clustering method. You tell it how many groups you want (k=3 here), it picks 3 centre points, then keeps moving each lead to the nearest centre and moving the centres to the middle of their leads, until nothing moves any more. The catch: you must choose k yourself.
- **Silhouette score** measures how clean the groups are, from −1 to 1. Near 1 means every lead sits close to its own group and far from the others. Near 0 means the groups overlap. Ours is 0.172 — the groups overlap a lot, mostly because most features are simple yes/no answers. A low score is not a failure; it is the data telling you the truth.
- **Feature engineering from messy sheet data** was most of the real work. The machine-learning part is ~10 lines; cleaning the sheet took the rest. A model is only as good as the numbers you feed it, and real data is never tidy.
- **A transparent score beats a clever model** when a human has to act on it. I can read exactly why a lead is ranked #1, and can disagree with a weight and change it.

## Next step (when call outcomes exist)

Log every call — answered / no answer / interested / not interested / bought — add that as a label column, and this becomes a supervised problem: predict "will this lead take a meeting?" and measure real accuracy. Until then, call Tier 1 first, and re-run this whenever the sheet grows.

## Contributing

Personal project by Vinod Guruswamy. Issues and suggestions are welcome.

## License

MIT — see [LICENSE](LICENSE). Built 3 Dec 2026.
