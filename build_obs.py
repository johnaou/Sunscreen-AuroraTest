"""Download the NorCal observation archive: every station, every split year.

One canonical CSV per station-year under data/obs/, written with obs.py's own
fetch/parse/write, so the multi-station archive obeys exactly the same drop
rules as the single-station scoring path.

Re-runnable: a station-year already on disk is skipped, so an interrupted run
picks up where it stopped. Delete a file to force it to refetch.

    python norcal.py           # once, to make norcal_stations.csv
    python build_obs.py        # then this (~70 stations x 5 years)
"""
import os, time, argparse
from datetime import datetime

from obs import fetch_asos, parse_asos, write_obs
from norcal import SPLITS, read_stations

# IEM is a free archive run by one university. Space the requests out.
PAUSE_S = 1.0


def years_needed() -> list[int]:
    first = min(a for a, _ in SPLITS.values()).year
    last = max(b for _, b in SPLITS.values()).year
    return list(range(first, last + 1))


def main():
    p = argparse.ArgumentParser(description="Fetch ASOS obs for every NorCal station-year.")
    p.add_argument("--stations", default="norcal_stations.csv")
    p.add_argument("--out-dir", default="data/obs")
    p.add_argument("--only", nargs="*", help="limit to these station ids (for a quick test)")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    stations = [s["station"] for s in read_stations(args.stations)]
    if args.only:
        stations = [s for s in stations if s in args.only]

    failed = []
    for sid in stations:
        for year in years_needed():
            path = os.path.join(args.out_dir, f"{sid}_{year}.csv")
            if os.path.exists(path):
                continue
            try:
                text = fetch_asos(sid, datetime(year, 1, 1), datetime(year + 1, 1, 1), timeout=300)
                rows = parse_asos(text)
            except Exception as e:  # one bad station-year shouldn't kill a 350-request run
                failed.append((sid, year, repr(e)[:120]))
                print(f"  {sid} {year}: FAILED {e!r:.120}")
                continue
            # Write to a temp name and rename, so a crash mid-write can't leave a
            # truncated file that the skip-if-exists check would then trust.
            write_obs(rows, path + ".tmp")
            os.replace(path + ".tmp", path)
            print(f"  {sid} {year}: {len(text.splitlines()) - 1} reports -> {len(rows)} scoreable")
            time.sleep(PAUSE_S)

    if failed:
        print(f"\n{len(failed)} station-years failed; re-run to retry them:")
        for f in failed:
            print("  ", *f)


if __name__ == "__main__":
    main()
