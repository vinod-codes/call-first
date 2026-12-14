"""
build_dataset.py — Call-First: turn Vinod's messy lead sheet into one clean,
ANONYMISED dataset.

Source: Google Sheet "No-website leads — 25 Nov 2026"
        (ID 1dw1VFz4nrTRUGdFSIM1anUalUv6vch_WPB6lKhRC6uk), 8 data tabs.
        Raw tab dumps (JSON from the Sheets API) live in data/raw/.

PRIVACY: phone numbers, email addresses, Instagram handles and people's
names are NEVER written to the output file. Only business name, city,
category and derived yes/no features + rating/review counts are kept.
The raw JSONs in data/raw/ DO contain phone numbers — they are working
files, not part of the repo, and are excluded via .gitignore.
"""

import json
import re
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).parent / "data" / "raw"
OUT_PATH = Path(__file__).parent / "data" / "leads_anonymised.csv"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def first_float(text):
    """Pull the first number that looks like a 0-5 star rating out of text."""
    if text is None:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)", str(text))
    if not m:
        return None
    val = float(m.group(1))
    return val if 0 <= val <= 5 else None


def first_int(text):
    """Pull the first integer out of text (used for review counts)."""
    if text is None:
        return None
    m = re.search(r"(\d[\d,]*)", str(text).replace(",", ""))
    if not m:
        return None
    try:
        return int(m.group(1).replace(",", ""))
    except ValueError:
        return None


def cell(row, header, *names):
    """Get a cell by any of several possible column names (tabs differ)."""
    for name in names:
        if name in header:
            idx = header.index(name)
            if idx < len(row):
                return (row[idx] or "").strip()
    return ""


def normalise_city(city_raw, state, country):
    """Bucket every free-text city into 4 groups Vinod actually cares about."""
    hay = f"{city_raw} {state} {country}".lower()
    if "bengaluru" in hay or "bangalore" in hay:
        return "Bengaluru", "Bengaluru"
    if "hyderabad" in hay:
        return "Hyderabad", "Hyderabad"
    if country and country.strip().lower() != "india":
        return city_raw.strip() or "Unknown", "Non-India"
    return city_raw.strip() or "Unknown", "Other India"


def normalise_category(raw):
    """Collapse ~40 free-text categories into a small canonical set."""
    c = (raw or "").strip().lower()
    if not c:
        return "Other"
    if "dental" in c or "dentist" in c:
        return "Dental"
    if ("salon" in c or "beauty" in c or "skin" in c or "aesthetic" in c
            or "personal care" in c or "hair care" in c):
        return "Salon & Beauty"
    if "gym" in c or "fitness" in c:
        return "Gym & Fitness"
    if ("cloth" in c or "boutique" in c or "fashion" in c or "saree" in c
            or "ethnic" in c or "wear" in c or "kurti" in c or "handloom" in c):
        return "Clothing"
    if "baker" in c or "bakery" in c:
        return "Home Bakery"
    if "handmade" in c or "handicraft" in c:
        return "Handmade"
    if "interior" in c or "architect" in c or "modular kitchen" in c:
        return "Home & Interiors"
    if "vet" in c or "physio" in c or "homeopathy" in c:
        return "Health & Wellness"
    if "wedding" in c:
        return "Events & Weddings"
    if ("pest" in c or "home services" in c or "packers" in c
            or "car detailing" in c):
        return "Home Services"
    if ("cloud kitchen" in c or "pickle" in c or "sweet" in c
            or "home foods" in c):
        return "Food"
    return "Other"


def normalise_response(raw):
    """Bucket the free-text Response column into a call-status flag."""
    r = (raw or "").strip().lower()
    if r.startswith("dnp"):
        return "tried_no_answer"      # DNP = did not pick up
    if "not looking" in r:
        return "not_interested"
    if "out of service" in r:
        return "dead_number"
    if "next year" in r or "call later" in r:
        return "try_later"
    return ""


# ---------------------------------------------------------------------------
# Per-tab parsers — every tab has different columns, so each is read by name.
# ---------------------------------------------------------------------------

def parse_q_tab(values, tab):
    """The five 'Q' tabs share one layout (Dental/Clothing/Gyms/Salons/Handmade)."""
    header, rows = values[0], values[1:]
    out = []
    for row in rows:
        if not any(cell.strip() for cell in row):
            continue
        phone = cell(row, header, "Phone")
        instagram = cell(row, header, "Instagram")
        phone_src = cell(row, header, "Phone source")
        notes = cell(row, header, "Notes")
        website = cell(row, header, "Website")
        city_raw = cell(row, header, "City")
        state = cell(row, header, "State")
        out.append({
            "business": cell(row, header, "Business"),
            "city_raw": city_raw,
            "state": state,
            "country": "India",
            "category_raw": cell(row, header, "Category"),
            "phone_present": bool(phone),
            # WhatsApp reachable = we have a phone AND a WhatsApp route
            # (Instagram bio link, wa.me link, or a WhatsApp phone source).
            "whatsapp_reachable": bool(phone) and bool(
                instagram or "whatsapp" in phone_src.lower() or "wa.me" in notes.lower()
            ),
            "has_instagram": bool(instagram),
            "has_facebook": False,  # Q tabs have no Facebook column
            "has_email": bool(cell(row, header, "Email")),
            "has_decision_maker": bool(cell(row, header, "Decision-maker")),
            "has_website": bool(website) and "none" not in website.lower(),
            "google_rating": first_float(cell(row, header, "Google rating")),
            "reviews": first_int(cell(row, header, "Reviews")),
            "response_flag": "",
            "source_tab": tab,
        })
    return out


def parse_india_mixed(values, tab):
    """'India (100)' and 'Mixed (100)' share one layout (different order)."""
    header, rows = values[0], values[1:]
    out = []
    for row in rows:
        if not any(cell.strip() for cell in row):
            continue
        phone = cell(row, header, "Phone")
        instagram = cell(row, header, "Instagram")
        notes = cell(row, header, "Notes")
        out.append({
            "business": cell(row, header, "Business"),
            "city_raw": cell(row, header, "City"),
            "state": "",
            "country": cell(row, header, "Country") or "India",
            "category_raw": cell(row, header, "Category"),
            "phone_present": bool(phone),
            "whatsapp_reachable": bool(phone) and bool(
                instagram or "wa.me" in notes.lower()
            ),
            "has_instagram": bool(instagram),
            "has_facebook": bool(cell(row, header, "Facebook")),
            "has_email": bool(cell(row, header, "Email")),
            "has_decision_maker": bool(cell(row, header, "Decision-maker")),
            # These tabs have no Website column; the whole sheet is a
            # no-website list and every Notes field says NO_WEBSITE.
            "has_website": False,
            "google_rating": first_float(cell(row, header, "Google rating")),
            "reviews": first_int(cell(row, header, "Reviews")),
            "response_flag": normalise_response(cell(row, header, "Response")),
            "source_tab": tab,
        })
    return out


def parse_brands(values, tab):
    """'Brands (50)': home bakeries, columns differ again."""
    header, rows = values[0], values[1:]
    out = []
    for row in rows:
        if not any(cell.strip() for cell in row):
            continue
        phone = cell(row, header, "Phone/WhatsApp")
        instagram = cell(row, header, "Instagram handle")
        out.append({
            "business": cell(row, header, "Brand"),
            "city_raw": cell(row, header, "City"),
            "state": cell(row, header, "State"),
            "country": "India",
            "category_raw": cell(row, header, "Category"),
            "phone_present": bool(phone),
            "whatsapp_reachable": bool(phone),  # column is literally Phone/WhatsApp
            "has_instagram": bool(instagram),
            "has_facebook": False,
            "has_email": bool(cell(row, header, "Email")),
            "has_decision_maker": False,  # no decision-maker column
            "has_website": False,  # sheet is a no-website list; IG is the site
            "google_rating": None,
            "reviews": None,
            "response_flag": normalise_response(cell(row, header, "Responce")),
            "source_tab": tab,
        })
    return out


PARSERS = {
    "Dental Q (8)": parse_q_tab,
    "Clothing Q (8)": parse_q_tab,
    "Gyms Q (15)": parse_q_tab,
    "Salons Q (23)": parse_q_tab,
    "Handmade Q (3)": parse_q_tab,
    "India (100)": parse_india_mixed,
    "Mixed (100)": parse_india_mixed,
    "Brands (50)": parse_brands,
}

TAB_FILES = {
    "Mixed (100)": "Mixed__100_.json",
    "India (100)": "India__100_.json",
    "Brands (50)": "Brands__50_.json",
    "Dental Q (8)": "Dental_Q__8_.json",
    "Clothing Q (8)": "Clothing_Q__8_.json",
    "Gyms Q (15)": "Gyms_Q__15_.json",
    "Salons Q (23)": "Salons_Q__23_.json",
    "Handmade Q (3)": "Handmade_Q__3_.json",
}


def main():
    all_leads = []
    per_tab = {}
    for tab, fname in TAB_FILES.items():
        data = json.loads((RAW_DIR / fname).read_text())
        values = data.get("values", [])
        leads = PARSERS[tab](values, tab)
        per_tab[tab] = len(leads)
        all_leads.extend(leads)
        print(f"{tab}: {len(leads)} leads")

    df = pd.DataFrame(all_leads)

    # --- normalise city + category -------------------------------------
    city_pairs = df.apply(
        lambda r: normalise_city(r["city_raw"], r["state"], r["country"]), axis=1
    )
    df["city"] = [c for c, _ in city_pairs]
    df["city_group"] = [g for _, g in city_pairs]
    df["category"] = df["category_raw"].apply(normalise_category)

    # --- dedupe on business name (same business listed twice) -----------
    df["name_key"] = (
        df["business"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    )
    before = len(df)
    df = df.drop_duplicates(subset="name_key", keep="first")
    print(f"Removed {before - len(df)} duplicate business name(s)")

    # --- keep only the anonymised columns -------------------------------
    cols = [
        "business", "city", "city_group", "category",
        "phone_present", "whatsapp_reachable", "has_instagram",
        "has_facebook", "has_email", "has_decision_maker", "has_website",
        "google_rating", "reviews", "response_flag", "source_tab",
    ]
    df = df[cols].sort_values(["city_group", "category", "business"])
    df.to_csv(OUT_PATH, index=False)

    print(f"\nTotal leads kept: {len(df)} (from {before} rows read)")
    print(f"Wrote {OUT_PATH}")
    print("\nBy city group:\n", df["city_group"].value_counts().to_string())
    print("\nBy category:\n", df["category"].value_counts().to_string())
    print("\nPhone present:", int(df["phone_present"].sum()),
          "| WhatsApp reachable:", int(df["whatsapp_reachable"].sum()),
          "| Has website:", int(df["has_website"].sum()))


if __name__ == "__main__":
    main()
