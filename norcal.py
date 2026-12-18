"""The NorCal benchmark: one domain, one station set, one set of time splits.

Every model in the multi-model fine-tuning comparison trains and scores against
what is defined here, so the comparison is only fair while this file is the
single source of truth. Change a constant here and every result before the
change is no longer comparable with every result after it: re-run them.

    python norcal.py            # fetch the station list -> norcal_stations.csv
"""
import csv, json, hashlib, argparse
import urllib.request
from datetime import datetime, timezone

# ------------------------------------------------------------------ domain --

# Northern California, Monterey Bay to the Oregon border, coast to the Sierra
# crest. Wide enough to cover several wind regimes (marine layer, Petaluma Gap,
# Delta breeze, Central Valley, Sierra downslope), which is the point: a
# fine-tune that only learns STS's sea breeze has learned a station, not NorCal.
LAT_MIN, LAT_MAX = 36.5, 42.0
LON_MIN, LON_MAX = -124.5, -119.5

# The deployment-relevant site, always reported on its own line.
REFERENCE_STATION = "STS"

# ------------------------------------------------------------------ splits --

# Split by TIME, never by random hours. Neighbouring hours are nearly the same
# weather, so a random split leaks the answer into training. Whole years also
# keep every season in every split.
#
# 2026 is the test year on purpose: Vernier holds out 2026 too, so if it joins
# the comparison, its test set and ours line up.
SPLITS = {
    "train": (datetime(2022, 1, 1, tzinfo=timezone.utc), datetime(2025, 1, 1, tzinfo=timezone.utc)),
    "val":   (datetime(2025, 1, 1, tzinfo=timezone.utc), datetime(2026, 1, 1, tzinfo=timezone.utc)),
    "test":  (datetime(2026, 1, 1, tzinfo=timezone.utc), datetime(2026, 12, 1, tzinfo=timezone.utc)),
}

# Split by SPACE as well. Deployment sites mostly have no station, so the
# question that matters is how a model does where it was never trained. Every
# "heldout" station is excluded from training data for every model, and
# scored separately.
HELDOUT_FRACTION = 0.2

# The day-ahead lead window from the original brief, in hours.
LEAD_HOURS = (12, 36)

# A station must have been reporting before the training period starts.
# Otherwise it would add test data with no history behind it.
REQUIRED_ARCHIVE_BEGIN = "2021-12-31"

NETWORK_URL = "https://mesonet.agron.iastate.edu/geojson/network/CA_ASOS.geojson"


def split_of(t: datetime) -> str | None:
    """The time split an instant belongs to, or None if it is outside all of them."""
    for name, (a, b) in SPLITS.items():
        if a <= t < b:
            return name
    return None


def station_role(sid: str) -> str:
    """'train' or 'heldout', fixed per station id.

    A hash, not random.sample: the assignment must not move when the station
    list grows or the order changes, or the held-out set quietly leaks into
    training on the next fetch. Same id -> same role, on any machine, forever.
    """
    if sid == REFERENCE_STATION:
        # STS is scored on the 2026 test year like everything else. Keeping it
        # in the training stations matches the operational case (a site with
        # its own history).
        return "train"
    h = int(hashlib.sha256(sid.encode()).hexdigest(), 16)
    return "heldout" if (h % 1000) / 1000 < HELDOUT_FRACTION else "train"


def fetch_stations(timeout=60) -> list[dict]:
    req = urllib.request.Request(NETWORK_URL, headers={"User-Agent": "norcal-windtune/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        features = json.load(resp)["features"]

    rows = []
    for f in features:
        lon, lat = f["geometry"]["coordinates"][:2]
        p = f["properties"]
        if not (LAT_MIN <= lat <= LAT_MAX and LON_MIN <= lon <= LON_MAX):
            continue
        # No archive_begin means the record start is unknown; treat as unusable.
        begin = p.get("archive_begin") or "9999-12-31"
        if begin > REQUIRED_ARCHIVE_BEGIN or not p.get("online"):
            continue
        rows.append({
            "station": p["sid"],
            "name": p["sname"],
            "lat": lat,
            "lon": lon,
            "elevation_m": p["elevation"],
            "archive_begin": begin,
            "role": station_role(p["sid"]),
        })
    rows.sort(key=lambda r: r["station"])
    return rows


STATION_FIELDS = ["station", "name", "lat", "lon", "elevation_m", "archive_begin", "role"]


def read_stations(path="norcal_stations.csv") -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("lat", "lon", "elevation_m"):
            r[k] = float(r[k])
    return rows


def main():
    p = argparse.ArgumentParser(description="Build the NorCal benchmark station list.")
    p.add_argument("--out", default="norcal_stations.csv")
    args = p.parse_args()

    rows = fetch_stations()
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=STATION_FIELDS)
        w.writeheader()
        w.writerows(rows)

    held = [r["station"] for r in rows if r["role"] == "heldout"]
    print(f"{len(rows)} stations in the NorCal box with records since {REQUIRED_ARCHIVE_BEGIN}")
    print(f"  train stations : {len(rows) - len(held)}")
    print(f"  held-out       : {len(held)}  {' '.join(held)}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
