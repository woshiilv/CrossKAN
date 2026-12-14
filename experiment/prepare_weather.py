"""Convert a user-provided NASA POWER hourly UTC response into a local weather table."""
import argparse
import calendar
import csv
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo


def convert(source, year, destination):
    if calendar.isleap(year):
        raise ValueError("The paired weather protocol expects a 365-day year")
    raw = json.loads(source.read_bytes())
    if raw["header"]["time_standard"] != "UTC":
        raise ValueError("Request the UTC time standard")
    cols = ["T2M", "T2MDEW", "RH2M", "ALLSKY_SFC_SW_DWN"]
    if [raw["parameters"][c]["units"] for c in cols] != ["C", "C", "%", "Wh/m^2"]:
        raise ValueError("Unexpected weather units")
    first = datetime(year, 1, 1, tzinfo=ZoneInfo("America/Phoenix"))
    data = raw["properties"]["parameter"]
    rows = []
    for i in range(8760):
        local = first + timedelta(hours=i)
        utc = local.astimezone(timezone.utc)
        values = [data[c][utc.strftime("%Y%m%d%H")] for c in cols]
        if (any(not math.isfinite(v) or v == raw["header"]["fill_value"] for v in values)
                or not 0 <= values[2] <= 100 or values[3] < 0):
            raise ValueError(f"Invalid weather observation at {utc}")
        rows.append([local.isoformat(), utc.isoformat(), *values])
    destination.parent.mkdir(exist_ok=True, parents=True)
    with destination.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_America_Phoenix", "time_UTC", "air_temperature_2m_C",
                         "dew_frost_point_2m_C", "relative_humidity_2m_pct",
                         "surface_downwelling_shortwave_Wh_m2_per_hour_interval"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} hours to {destination.name}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("response", type=Path)
    cli.add_argument("--year", required=True, type=int)
    cli.add_argument("--out", type=Path, default=Path(__file__).parent / "inputs" / "WEATHER.csv")
    args = cli.parse_args()
    convert(args.response, args.year, args.out)
