"""
call_first.py — Call-First: rank Vinod's freelance leads into a call order.

WHAT IT DOES
    1. Reads the anonymised lead list (data/leads_anonymised.csv, 307 leads).
    2. Builds numeric features from the sheet (phone present, WhatsApp
       reachable, Instagram, email, named decision-maker, Google rating,
       review count, city group, category).
    3. Runs KMeans clustering (k=3) to group similar leads into 3 tiers.
    4. Scores every lead 0-100 with a TRANSPARENT weighted rule — the
       weights are written below in plain sight, no black box.
    5. Orders the clusters by their average score into Tier 1 / 2 / 3,
       writes data/ranked_leads.csv, and prints the results.

UNSUPERVISED, ON PURPOSE: there are no outcome labels (nobody has recorded
which leads said yes yet), so this cannot predict who will buy. The tiers
are a sensible starting call order, not a prediction. When Vinod logs call
outcomes, the next version can learn from real labels.

Run:  python call_first.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Anchor every path to this script's folder, so the pipeline works
# no matter which directory it is launched from.
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "leads_anonymised.csv"
OUT_PATH = BASE_DIR / "data" / "ranked_leads.csv"
CHART_PATH = BASE_DIR / "outputs" / "tier_chart.png"

# ---------------------------------------------------------------------------
# 1. Transparent weighted score (0-100). Every weight is a judgement call
#    about what makes a lead worth calling first — written here, not hidden.
# ---------------------------------------------------------------------------
WEIGHTS = {
    "phone_present": 20,        # No phone = cannot call at all.
    "whatsapp_reachable": 15,   # WhatsApp is Vinod's follow-up channel.
    "has_instagram": 10,        # Active social presence = reachable + real.
    "has_email": 5,             # A second contact route.
    "has_decision_maker": 10,   # A named person beats a generic number.
    "google_rating": 10,        # rating/5 * 10 — a loved business can pay.
    "reviews": 10,              # log-scaled review count, capped at 10.
    "city_bengaluru": 10,       # Vinod's home market — easiest to meet/close.
    "city_hyderabad": 8,        # Second home market.
    "city_other_india": 4,      # Still callable, further away.
    "city_non_india": 0,        # Out of scope for now (different market).
    "priority_category": 5,     # Dental / Salon / Gym — proven buyers of sites.
}
PRIORITY_CATEGORIES = {"Dental", "Salon & Beauty", "Gym & Fitness"}

# Response flags recorded earlier in the sheet. A lead that already said
# "not interested" or whose number is dead drops to the bottom.
RESPONSE_PENALTY = {
    "tried_no_answer": -15,     # Called once, no answer — try again, later.
    "try_later": -5,            # Asked to call later.
    "not_interested": -100,     # Said no to a website — do not call.
    "dead_number": -100,        # Number out of service — cannot call.
}

# Categories with enough leads to one-hot encode for clustering.
TOP_CATEGORIES = ["Dental", "Salon & Beauty", "Home & Interiors",
                  "Health & Wellness", "Clothing"]


def build_features(df):
    """Turn the sheet columns into numbers KMeans can use."""
    feats = pd.DataFrame(index=df.index)
    feats["phone_present"] = df["phone_present"].astype(int)
    feats["whatsapp_reachable"] = df["whatsapp_reachable"].astype(int)
    feats["has_instagram"] = df["has_instagram"].astype(int)
    feats["has_email"] = df["has_email"].astype(int)
    feats["has_decision_maker"] = df["has_decision_maker"].astype(int)
    # Rating: missing = 0 (no evidence of reputation, not a bad rating).
    feats["rating_scaled"] = df["google_rating"].fillna(0) / 5.0
    # Reviews: log scale so 1,000 reviews doesn't swamp 100.
    feats["log_reviews"] = np.log1p(df["reviews"].fillna(0))
    feats["is_bengaluru"] = (df["city_group"] == "Bengaluru").astype(int)
    feats["is_hyderabad"] = (df["city_group"] == "Hyderabad").astype(int)
    feats["is_non_india"] = (df["city_group"] == "Non-India").astype(int)
    for cat in TOP_CATEGORIES:
        feats[f"cat_{cat}"] = (df["category"] == cat).astype(int)
    # NOTE: has_website is 0 for every lead (the whole sheet is a
    # no-website list), so it carries no signal and is left out.
    return feats


def weighted_score(df):
    """Transparent 0-100 score. Same weights as WEIGHTS above."""
    s = pd.Series(0.0, index=df.index)
    s += df["phone_present"].astype(int) * WEIGHTS["phone_present"]
    s += df["whatsapp_reachable"].astype(int) * WEIGHTS["whatsapp_reachable"]
    s += df["has_instagram"].astype(int) * WEIGHTS["has_instagram"]
    s += df["has_email"].astype(int) * WEIGHTS["has_email"]
    s += df["has_decision_maker"].astype(int) * WEIGHTS["has_decision_maker"]
    s += df["google_rating"].fillna(0) / 5.0 * WEIGHTS["google_rating"]
    # Reviews: log scale, capped so the biggest clinic can't dominate.
    # Guard: if every lead has 0/missing reviews, max_log is 0 and the
    # division would poison every score with NaN — award 0 instead.
    max_log = np.log1p(df["reviews"].fillna(0).max())
    if max_log > 0:
        s += np.log1p(df["reviews"].fillna(0)) / max_log * WEIGHTS["reviews"]
    s += (df["city_group"] == "Bengaluru") * WEIGHTS["city_bengaluru"]
    s += (df["city_group"] == "Hyderabad") * WEIGHTS["city_hyderabad"]
    s += (df["city_group"] == "Other India") * WEIGHTS["city_other_india"]
    s += df["category"].isin(PRIORITY_CATEGORIES) * WEIGHTS["priority_category"]
    s += df["response_flag"].map(RESPONSE_PENALTY).fillna(0)
    # Final safety net: a score must never be NaN.
    return s.fillna(0).clip(0, 100).round(1)


def reason_for(row):
    """One plain-English line saying WHY this lead ranks where it does."""
    bits = []
    if row["whatsapp_reachable"]:
        bits.append("WhatsApp reachable")
    elif row["phone_present"]:
        bits.append("phone only, no WhatsApp route")
    else:
        bits.append("NO PHONE — cannot call")
    if row["has_decision_maker"]:
        bits.append("named decision-maker")
    if row["has_instagram"]:
        bits.append("active on Instagram")
    if pd.notna(row["google_rating"]):
        bits.append(f"{row['google_rating']:.1f}★ ({int(row['reviews']) if pd.notna(row['reviews']) else 0} reviews)")
    bits.append(row["city_group"])
    if row["response_flag"] == "tried_no_answer":
        bits.append("called before, no answer")
    if row["response_flag"] == "try_later":
        bits.append("asked to call later")
    if row["response_flag"] in ("not_interested", "dead_number"):
        bits.append("DO NOT CALL — " + row["response_flag"].replace("_", " "))
    return "; ".join(bits)


def main():
    df = pd.read_csv(DATA_PATH)
    print(f"Leads loaded: {len(df)}")

    # --- 2. Features + clustering --------------------------------------
    X = build_features(df)
    print(f"Features used ({len(X.columns)}): {', '.join(X.columns)}")
    Xs = StandardScaler().fit_transform(X)

    kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
    df["cluster"] = kmeans.fit_predict(Xs)
    sil = silhouette_score(Xs, df["cluster"])
    print(f"\nSilhouette score: {sil:.3f}")

    # --- 3. Transparent score + tiers ----------------------------------
    df["score"] = weighted_score(df)
    # Order clusters by mean score: best cluster becomes Tier 1.
    cluster_mean = df.groupby("cluster")["score"].mean().sort_values(ascending=False)
    tier_of_cluster = {c: i + 1 for i, c in enumerate(cluster_mean.index)}
    df["tier"] = df["cluster"].map(tier_of_cluster)
    df["tier_label"] = df["tier"].map({
        1: "Tier 1 — Call first",
        2: "Tier 2 — Call next",
        3: "Tier 3 — Call later",
    })
    df["reason"] = df.apply(reason_for, axis=1)
    df = df.sort_values(["tier", "score"], ascending=[True, False])

    # --- 4. Tier profiles: what characterises each tier ----------------
    print("\n--- Tier sizes ---")
    print(df["tier_label"].value_counts().sort_index().to_string())
    print("\n--- Tier profiles (share of leads in the tier with each trait) ---")
    profile_cols = ["phone_present", "whatsapp_reachable", "has_instagram",
                    "has_email", "has_decision_maker"]
    prof = df.groupby("tier_label")[profile_cols].mean().round(2)
    prof["avg_score"] = df.groupby("tier_label")["score"].mean().round(1)
    prof["avg_rating"] = df.groupby("tier_label")["google_rating"].mean().round(2)
    prof["avg_reviews"] = df.groupby("tier_label")["reviews"].mean().round(0)
    prof["pct_bengaluru_hyd"] = df.groupby("tier_label")["city_group"].apply(
        lambda s: round((s.isin(["Bengaluru", "Hyderabad"]).mean()), 2))
    print(prof.to_string())
    print("\nTop category per tier:")
    for tier, g in df.groupby("tier_label"):
        print(f"  {tier}: {g['category'].value_counts().head(3).to_dict()}")

    # --- 5. Output ------------------------------------------------------
    out = df[["business", "city", "city_group", "category", "tier",
              "tier_label", "cluster", "score", "reason"]]
    out.to_csv(OUT_PATH, index=False)
    print(f"\nWrote {OUT_PATH} ({len(out)} ranked leads)")

    print("\n--- TOP 10 LEADS TO CALL FIRST ---")
    for i, (_, r) in enumerate(df.head(10).iterrows(), 1):
        print(f"{i:2d}. [{r['score']:.0f}] {r['business']} — "
              f"{r['city']} ({r['category']}) — {r['reason']}")

    # Dead / not-interested leads, for the record.
    blocked = df[df["response_flag"].isin(["not_interested", "dead_number"])]
    print(f"\nLeads flagged DO NOT CALL: {len(blocked)} "
          f"({', '.join(blocked['business']) if len(blocked) else 'none'})")

    # --- 6. Chart: tier sizes + average score ---------------------------
    CHART_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary = df.groupby("tier_label").agg(
        n=("business", "size"), avg_score=("score", "mean")).loc[
        ["Tier 1 — Call first", "Tier 2 — Call next", "Tier 3 — Call later"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(summary.index, summary["n"], color=["#2e7d32", "#f9a825", "#78909c"])
    for bar, n, s in zip(bars, summary["n"], summary["avg_score"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                f"{int(n)} leads · avg score {s:.1f}", ha="center", fontsize=9)
    ax.set_ylabel("Leads")
    ax.set_title(f"Call-First tiers (KMeans k=3, silhouette {sil:.2f})")
    ax.set_ylim(0, max(summary["n"]) * 1.2)
    fig.tight_layout()
    fig.savefig(CHART_PATH, dpi=150)
    print(f"Saved chart: {CHART_PATH}")


if __name__ == "__main__":
    main()
