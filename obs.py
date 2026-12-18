import urllib.parse
import urllib.request
import csv, io
import argparse
from datetime import datetime, timezone

# Iowa Environmental Mesonet's ASOS archive. It serves the same METAR reports
# the airports transmit, already decoded into columns.
ENDPOINT = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"

# One knot is one nautical mile per hour: 1852 m / 3600 s. The archive
# reports speed in knots because METAR does; everything downstream is SI.
KNOT_TO_MS = 1852 / 3600

# ASOS anemometers sit at the WMO standard 10 m. The CSV's "elevation"
# column is the ground height of the station, not the sensor height, so
# this has to be supplied rather than read. Module 2 needs it to lift the
# 10 m speed to mast height with the log law.
ASOS_SENSOR_HEIGHT_M = 10.0


#returns raw CSV text from the station url.
def fetch_asos(station, start, end, timeout=120) -> str:
    # The archive takes the window as separate date pieces, not as a string, so
    # pull them off the datetimes. end is the first instant NOT wanted:
    # 7/14 -> 7/15 is the single day of 7/14.
    params = [
        ("station", station),
        # Only the two fields we score. Asking for "all" returns ~30 columns of
        # temperature/pressure/sky that parse_asos would just have to skip.
        ("data", "drct"),   # direction the wind blows FROM, degrees
        ("data", "sknt"),   # sustained speed, knots
        ("year1", start.year), ("month1", start.month), ("day1", start.day),
        ("year2", end.year),   ("month2", end.month),   ("day2", end.day),
        # Ask for UTC at the source. Converting a local series afterwards means
        # guessing at DST, and module 2 matches forecasts to obs by absolute time.
        ("tz", "Etc/UTC"),
        # onlycomma = a bare CSV: one header line, then data. The plain "comma"
        # format prefixes a block of '#' comment lines that csv would choke on.
        ("format", "onlycomma"),
        # These three add the station's position and elevation as columns, which
        # is how the fixture's lon/lat/elevation get there.
        ("latlon", "yes"),
        ("elev", "yes"),
        ("missing", "M"),      # sentinel for an absent value
        ("trace", "T"),        # sentinel for a trace amount
        ("direct", "no"),      # return the body inline, not as a file download
        # 3 = routine hourly METAR (the :53 observations). Without this you also
        # get the 5-minute HFMETAR stream and the specials, i.e. duplicate hours.
        ("report_type", "3"),
    ]

    #fstring
    url = f"{ENDPOINT}?{urllib.parse.urlencode(params)}"

    # A User-Agent is a courtesy to a free public archive: it tells the operator
    # who is making the request if the traffic ever needs chasing down.
    req = urllib.request.Request(url, headers={"User-Agent": "norcal-windtune/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        text = resp.read().decode("utf-8")

    # A bad station id still returns HTTP 200, just with a header and no rows.
    # Fail loudly here rather than handing parse_asos an empty table.
    if not text.lstrip().startswith("station,"):
        raise ValueError(f"unexpected response from {ENDPOINT} for {station!r}: {text[:200]!r}")

    return text


# Parse raw station data into list[dict], needs to be trustworthy scoreable data
def parse_asos(text) -> list[dict]:
    """Raw archive CSV -> canonical, scoreable observation records.

    Every row that comes out of here is a real measurement that can be scored
    as-is. Anything the archive could not measure is dropped, not repaired:
    a fabricated bearing would not raise downstream, it would quietly drag a
    circular direction MAE toward whatever value we invented.
    """
    rows = []

    # Use io.StringIO to convert to a file-like object and DictReader to read.
    # DictReader keys by column name, so adding a field to the fetch_asos query
    # later cannot silently shift what we read. Every value it yields is a
    # string -- "160.00", never 160.0.
    for raw in csv.DictReader(io.StringIO(text)):
        # float() IS the test for "did the station measure this at all". It
        # rejects the M (missing) and T (trace) sentinels, empty fields, and
        # anything else the archive emits on a bad day, without us having to
        # enumerate the sentinel list up front and hope it stays complete.
        try:
            drct = float(raw["drct"].strip())
            sknt = float(raw["sknt"].strip())
        except (KeyError, AttributeError, ValueError):
            continue

        # METAR encodes BOTH calm (00000KT) and variable (VRB) as a direction
        # of zero, so a literal 0 here is a sentinel and never a bearing.
        #
        # This test must run BEFORE the 360 -> 0 normalisation below. Reversed,
        # it would swallow every true northerly along with the sentinels -- and
        # a summer window like 7/14-7/15 contains no northerlies at all, so the
        # bug would pass a live run and only show up in winter data.
        if drct == 0.0:
            continue

        # A row we cannot place in time cannot be joined to a forecast, so it
        # fails the same invariant. Unlike the sentinels above this is not a
        # routine occurrence -- if it ever fires in bulk, the archive changed
        # its format and the fix belongs in fetch_asos, not here.
        try:
            ts = datetime.strptime(raw["valid"].strip(), "%Y-%m-%d %H:%M")
        except (KeyError, AttributeError, ValueError):
            continue

        # fetch_asos asked the archive for Etc/UTC, so this naive timestamp
        # already IS UTC and only needs labelling. replace() attaches the zone;
        # astimezone() would CONVERT it, wrongly reading it as local time first.
        ts = ts.replace(tzinfo=timezone.utc)

        rows.append({
            "station": raw["station"].strip(),
            "valid_time_utc": ts.isoformat(),
            "lat": float(raw["lat"]),
            "lon": float(raw["lon"]),
            "height_m": ASOS_SENSOR_HEIGHT_M,
            "speed_ms": sknt * KNOT_TO_MS,
            # % 360 folds 360 (a real north wind) onto 0 and leaves every
            # other bearing untouched, giving the [0, 360) the rest of the
            # project assumes.
            "dir_deg_from": drct % 360.0,
        })

    # The archive happens to serve rows in time order. Sorting turns that from
    # a coincidence into a guarantee module 2 can join against. ISO 8601 sorts
    # correctly as plain text -- largest unit first, zero-padded -- so this is
    # the same ordering as sorting the parsed datetimes.
    rows.sort(key=lambda r: r["valid_time_utc"])
    return rows


# Canonical field order, fixed here rather than read off the first row, so the
# file keeps a stable shape no matter how the dicts were built.
OBS_FIELDS = ["station", "valid_time_utc", "lat", "lon",
              "height_m", "speed_ms", "dir_deg_from"]


def write_obs(rows, path):
    """Write canonical rows to CSV. Returns the path written."""
    # newline="" is required by the csv module, not optional style: csv writes
    # its own line endings, and letting Python translate them as well puts a
    # blank line between every row on some platforms.
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OBS_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def main():
    p = argparse.ArgumentParser(
        description="Fetch ASOS wind observations and write canonical obs CSV.")
    p.add_argument("--station", default="STS", help="ASOS station id (default: STS)")
    p.add_argument("--start", default="2025-07-14", help="first day wanted, YYYY-MM-DD UTC")
    p.add_argument("--end", default="2025-07-16",
                   help="first day NOT wanted, YYYY-MM-DD UTC (exclusive)")
    p.add_argument("--out", default="obs.csv", help="output CSV path")
    args = p.parse_args()

    start = datetime.strptime(args.start, "%Y-%m-%d")
    end = datetime.strptime(args.end, "%Y-%m-%d")

    text = fetch_asos(args.station, start, end)
    rows = parse_asos(text)

    # Report the drop count rather than hiding it: a window that loses most of
    # its rows is a bad scoring window, and that is worth seeing before the
    # numbers reach module 2.
    reports = len(text.splitlines()) - 1
    print(f"{args.station} {args.start}..{args.end}: "
          f"{reports} reports -> {len(rows)} scoreable "
          f"({reports - len(rows)} dropped: calm, variable, or missing)")
    print(f"wrote {write_obs(rows, args.out)}")


if __name__ == "__main__":
    main()
