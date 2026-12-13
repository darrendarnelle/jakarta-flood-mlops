"""Incrementally fetch Jakarta weather and flood data into staging datasets.

The fetched weather rows intentionally do not contain the model's ``flood``
target. PetaBencana's public time-series endpoint is city-wide, while the
project's training target is station-level. The two sources are therefore
stored separately until a defensible station/area-level label join is defined.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
STAGING_DIR = ROOT_DIR / "data" / "staging"
WEATHER_OUTPUT = STAGING_DIR / "api_weather_staging.csv"
FLOOD_HOURLY_OUTPUT = STAGING_DIR / "petabencana_flood_timeseries.csv"
FLOOD_DAILY_OUTPUT = STAGING_DIR / "petabencana_flood_daily.csv"
MANIFEST_OUTPUT = STAGING_DIR / "api_ingestion_manifest.json"

JAKARTA_TZ = "Asia/Jakarta"
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
PETABENCANA_URL = "https://data.petabencana.id/floods/timeseries"
USER_AGENT = "Jakarta-Flood-MLOps-Student-Project/1.0"

HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "sunshine_duration",
    "wind_speed_10m",
    "wind_direction_10m",
]

# Coordinates are keyed by the WMO station IDs used in the repository's
# monitoring/reference.csv. The station labels/regions are preserved exactly
# as they appear in that project dataset. Coordinates are approximate station
# coordinates; see API_DATA_INGESTION.md for their sources and caveats.
@dataclass(frozen=True)
class Station:
    station_id: int
    station_name: str
    region_name: str
    latitude: float
    longitude: float


STATIONS = [
    Station(
        station_id=96745,
        station_name="Stasiun Meteorologi Kemayoran",
        region_name="Jakarta Pusat",
        latitude=-6.15559,
        longitude=106.84000,
    ),
    Station(
        station_id=96741,
        station_name="Stasiun Meteorologi Maritim Tanjung Priok",
        region_name="Jakarta Utara",
        latitude=-6.10781,
        longitude=106.88053,
    ),
    Station(
        station_id=96733,
        station_name="Stasiun Klimatologi Banten",
        region_name="Jakarta Selatan",
        latitude=-6.26151,
        longitude=106.75084,
    ),
    Station(
        station_id=96747,
        station_name="Halim Perdana Kusuma Jakarta",
        region_name="Jakarta Timur",
        latitude=-6.25000,
        longitude=106.90000,
    ),
]

WEATHER_COLUMNS = [
    "date",
    "Tn",
    "Tx",
    "Tavg",
    "RH_avg",
    "RR",
    "ss",
    "ff_x",
    "ddd_x",
    "ff_avg",
    "ddd_car",
    "station_id",
    "station_name",
    "region_name",
]
FLOOD_HOURLY_COLUMNS = ["ts", "timestamp_jakarta", "count"]
FLOOD_DAILY_COLUMNS = [
    "date",
    "citywide_flood_count_max",
    "citywide_flood_count_sum",
    "hours_reported",
    "citywide_flood_observed",
]


def _make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    return session


def _get_json(
    session: requests.Session,
    url: str,
    params: dict[str, Any],
    *,
    timeout: int = 45,
    attempts: int = 3,
) -> dict[str, Any]:
    """GET JSON with a small retry/backoff for transient API failures."""
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            response = session.get(url, params=params, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError(f"Expected a JSON object from {url}")
            if payload.get("error"):
                raise RuntimeError(payload.get("reason", "API returned an error"))
            status_code = payload.get("statusCode")
            if status_code not in (None, 200, "200"):
                raise RuntimeError(f"API statusCode was {status_code}")
            return payload
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            last_error = exc
            if attempt == attempts - 1:
                break
            time.sleep(2**attempt)
    raise RuntimeError(f"Request failed for {url}: {last_error}") from last_error


def compass_direction(degrees: float | int | None) -> str:
    """Convert a bearing to one of the eight compass sectors."""
    if degrees is None or pd.isna(degrees):
        return "UNKNOWN"
    labels = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return labels[int((float(degrees) % 360 + 22.5) // 45) % 8]


def _round_or_nan(value: Any, digits: int = 2) -> float:
    if value is None or pd.isna(value):
        return float("nan")
    return round(float(value), digits)


def build_daily_weather_rows(
    payload: dict[str, Any],
    station: Station,
    *,
    min_hours_per_day: int = 18,
) -> pd.DataFrame:
    """Convert Open-Meteo hourly data to the project's daily weather schema.

    The feature meanings follow the project columns as closely as possible:
    daily min/max/mean temperature, mean humidity, rainfall sum, sunshine
    hours, max/mean wind speed, and wind direction. These are reanalysis
    estimates, not direct BMKG station observations.
    """
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or "time" not in hourly:
        raise ValueError("Open-Meteo response does not contain hourly data")

    times = pd.to_datetime(hourly.get("time", []), errors="coerce")
    if len(times) == 0:
        return pd.DataFrame(columns=WEATHER_COLUMNS)

    expected_keys = [key for key in HOURLY_VARIABLES if key not in hourly]
    if expected_keys:
        raise ValueError(
            "Open-Meteo response is missing hourly variables: "
            + ", ".join(expected_keys)
        )

    hourly_df = pd.DataFrame({"time": times})
    for variable in HOURLY_VARIABLES:
        values = hourly.get(variable, [])
        if len(values) != len(times):
            raise ValueError(f"Hourly array length mismatch for {variable}")
        hourly_df[variable] = pd.to_numeric(
            pd.Series(values), errors="coerce"
        ).to_numpy()

    hourly_df = hourly_df.dropna(subset=["time"])
    hourly_df["date"] = hourly_df["time"].dt.strftime("%Y-%m-%d")

    rows: list[dict[str, Any]] = []
    for day, group in hourly_df.groupby("date", sort=True):
        valid_weather_hours = int(
            group[["temperature_2m", "relative_humidity_2m", "precipitation"]]
            .notna()
            .all(axis=1)
            .sum()
        )
        if valid_weather_hours < min_hours_per_day:
            continue

        wind = group.dropna(subset=["wind_speed_10m"])
        max_wind_direction: float | None = None
        if not wind.empty:
            max_wind_row = wind.loc[wind["wind_speed_10m"].idxmax()]
            direction_value = max_wind_row["wind_direction_10m"]
            if pd.notna(direction_value):
                max_wind_direction = float(direction_value)

        direction_values = group["wind_direction_10m"].dropna()
        direction_sectors = [compass_direction(v) for v in direction_values]
        direction_sectors = [v for v in direction_sectors if v != "UNKNOWN"]
        if direction_sectors:
            dominant_direction = pd.Series(direction_sectors).mode().iloc[0]
        else:
            dominant_direction = "UNKNOWN"

        max_wind_speed = (
            float(wind["wind_speed_10m"].max()) if not wind.empty else float("nan")
        )
        if pd.notna(max_wind_speed) and max_wind_speed < 0.5:
            dominant_direction = "C"

        sunshine_seconds = group["sunshine_duration"].sum(min_count=1)
        row = {
            "date": day,
            "Tn": _round_or_nan(group["temperature_2m"].min()),
            "Tx": _round_or_nan(group["temperature_2m"].max()),
            "Tavg": _round_or_nan(group["temperature_2m"].mean()),
            "RH_avg": _round_or_nan(group["relative_humidity_2m"].mean()),
            "RR": _round_or_nan(group["precipitation"].sum(min_count=1)),
            "ss": _round_or_nan(
                float(sunshine_seconds) / 3600 if pd.notna(sunshine_seconds) else None
            ),
            "ff_x": _round_or_nan(max_wind_speed),
            "ddd_x": _round_or_nan(max_wind_direction),
            "ff_avg": _round_or_nan(wind["wind_speed_10m"].mean()),
            "ddd_car": dominant_direction,
            "station_id": station.station_id,
            "station_name": station.station_name,
            "region_name": station.region_name,
        }
        rows.append(row)

    return pd.DataFrame(rows, columns=WEATHER_COLUMNS)


def fetch_weather_for_station(
    session: requests.Session,
    station: Station,
    start_date: date,
    end_date: date,
    *,
    min_hours_per_day: int = 18,
) -> pd.DataFrame:
    params = {
        "latitude": station.latitude,
        "longitude": station.longitude,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": JAKARTA_TZ,
        "temperature_unit": "celsius",
        "wind_speed_unit": "ms",
        "precipitation_unit": "mm",
        # ERA5 is a stable historical reanalysis product with a documented
        # five-day update delay. The default date range respects that delay.
        "models": "era5",
    }
    payload = _get_json(session, OPEN_METEO_URL, params)
    frame = build_daily_weather_rows(
        payload, station, min_hours_per_day=min_hours_per_day
    )
    print(f"  {station.station_id} {station.station_name}: {len(frame)} daily rows")
    return frame


def _month_windows(start_date: date, end_date: date):
    current = pd.Timestamp(start_date).replace(day=1)
    final_month = pd.Timestamp(end_date).replace(day=1)
    while current <= final_month:
        month_start = current.date()
        next_month = current + pd.offsets.MonthBegin(1)
        month_end = (next_month - pd.Timedelta(days=1)).date()
        yield max(start_date, month_start), min(end_date, month_end)
        current = next_month


def fetch_petabencana_timeseries(
    session: requests.Session,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Fetch city-wide hourly flood-area counts from PetaBencana."""
    frames: list[pd.DataFrame] = []
    jakarta_tz = "Asia/Jakarta"

    for window_start, window_end in _month_windows(start_date, end_date):
        start_ts = pd.Timestamp(window_start, tz=jakarta_tz)
        end_ts = pd.Timestamp(window_end, tz=jakarta_tz) + pd.Timedelta(hours=23)
        params = {
            "start": start_ts.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "end": end_ts.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        payload = _get_json(session, PETABENCANA_URL, params)
        records = payload.get("result", [])
        if not isinstance(records, list):
            raise ValueError("PetaBencana result must be a list")
        if records:
            frame = pd.DataFrame(records)
            if not {"ts", "count"}.issubset(frame.columns):
                raise ValueError("PetaBencana rows must contain 'ts' and 'count'")
            frame = frame[FLOOD_HOURLY_COLUMNS[:1] + ["count"]].copy()
            parsed_ts = pd.to_datetime(frame["ts"], utc=True, errors="coerce")
            frame["count"] = pd.to_numeric(frame["count"], errors="coerce")
            frame = frame.assign(_parsed_ts=parsed_ts).dropna(
                subset=["_parsed_ts", "count"]
            )
            frame["timestamp_jakarta"] = (
                frame["_parsed_ts"]
                .dt.tz_convert(jakarta_tz)
                .dt.strftime("%Y-%m-%dT%H:%M:%S%z")
            )
            # Store timestamps as ISO strings so CSV upserts compare old and
            # newly fetched keys consistently after a CSV round trip.
            frame["ts"] = frame["_parsed_ts"].dt.strftime("%Y-%m-%dT%H:%M:%S%z")
            frame = frame.drop(columns=["_parsed_ts"])
            frames.append(frame[FLOOD_HOURLY_COLUMNS])
        print(
            f"  PetaBencana {window_start.isoformat()} to "
            f"{window_end.isoformat()}: {len(records)} hourly rows"
        )

    if not frames:
        return pd.DataFrame(columns=FLOOD_HOURLY_COLUMNS)

    result = pd.concat(frames, ignore_index=True)
    result = result.drop_duplicates(subset=["ts"], keep="last")
    return result.sort_values("ts").reset_index(drop=True)


def summarize_citywide_flood_counts(hourly_df: pd.DataFrame) -> pd.DataFrame:
    """Create daily summaries; these are city-wide proxy signals, not labels."""
    if hourly_df.empty:
        return pd.DataFrame(columns=FLOOD_DAILY_COLUMNS)

    frame = hourly_df.copy()
    frame["timestamp_jakarta"] = pd.to_datetime(
        frame["timestamp_jakarta"], errors="coerce"
    )
    frame["count"] = pd.to_numeric(frame["count"], errors="coerce")
    frame = frame.dropna(subset=["timestamp_jakarta", "count"])
    frame["date"] = frame["timestamp_jakarta"].dt.strftime("%Y-%m-%d")

    daily = (
        frame.groupby("date", as_index=False)
        .agg(
            citywide_flood_count_max=("count", "max"),
            citywide_flood_count_sum=("count", "sum"),
            hours_reported=("count", "count"),
        )
    )
    daily["citywide_flood_observed"] = (
        daily["citywide_flood_count_max"] > 0
    ).astype(int)
    return daily[FLOOD_DAILY_COLUMNS]


def upsert_csv(
    output_path: Path,
    new_data: pd.DataFrame,
    *,
    key_columns: list[str],
    columns: list[str],
) -> tuple[int, int]:
    """Upsert rows by key, keeping newest fetched values for duplicate keys."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    old_data = (
        pd.read_csv(output_path)
        if output_path.exists() and output_path.stat().st_size > 0
        else pd.DataFrame(columns=columns)
    )
    if old_data.empty:
        combined = new_data.copy()
    elif new_data.empty:
        combined = old_data.copy()
    else:
        combined = pd.concat([old_data, new_data], ignore_index=True)
    if combined.empty:
        combined = pd.DataFrame(columns=columns)
    else:
        combined = combined.drop_duplicates(subset=key_columns, keep="last")
        combined = combined.sort_values(key_columns).reset_index(drop=True)
        combined = combined.reindex(columns=columns)

    # Write atomically to avoid leaving a half-written CSV if the process stops.
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    combined.to_csv(temp_path, index=False)
    temp_path.replace(output_path)
    return len(new_data), len(combined)


def determine_date_range(
    *,
    weather_path: Path = WEATHER_OUTPUT,
    start_text: str | None = None,
    end_text: str | None = None,
    lookback_days: int = 14,
    correction_days: int = 2,
    publication_delay_days: int = 5,
) -> tuple[date, date]:
    """Choose an incremental interval, overlapping recent days for corrections."""
    today_jakarta = pd.Timestamp.now(tz=JAKARTA_TZ).date()
    default_end = today_jakarta - timedelta(days=publication_delay_days)
    end_date = date.fromisoformat(end_text) if end_text else default_end

    if start_text:
        start_date = date.fromisoformat(start_text)
    elif weather_path.exists() and weather_path.stat().st_size > 0:
        existing = pd.read_csv(weather_path, usecols=["date"])
        last_date = pd.to_datetime(existing["date"], errors="coerce").max()
        if pd.isna(last_date):
            start_date = end_date - timedelta(days=lookback_days - 1)
        else:
            start_date = last_date.date() - timedelta(days=correction_days)
    else:
        start_date = end_date - timedelta(days=lookback_days - 1)

    if start_date > end_date:
        raise ValueError(
            f"Start date {start_date} is after end date {end_date}. "
            "Use --end-date or wait for the API's historical data to become available."
        )
    return start_date, end_date


def write_manifest(
    *,
    start_date: date,
    end_date: date,
    weather_rows_fetched: int,
    weather_rows_total: int,
    flood_rows_fetched: int,
    flood_rows_total: int,
    flood_daily_rows_total: int,
) -> None:
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "last_run_utc": datetime.now(timezone.utc).isoformat(),
        "requested_start_date": start_date.isoformat(),
        "requested_end_date": end_date.isoformat(),
        "weather_source": "Open-Meteo Historical Weather API (ERA5 reanalysis)",
        "flood_source": "PetaBencana Jakarta floods/timeseries API",
        "weather_rows_fetched_this_run": weather_rows_fetched,
        "weather_rows_total": weather_rows_total,
        "flood_hourly_rows_fetched_this_run": flood_rows_fetched,
        "flood_hourly_rows_total": flood_rows_total,
        "flood_daily_rows_total": flood_daily_rows_total,
        "training_dataset_updated": False,
        "training_dataset_note": (
            "Not updated: PetaBencana timeseries is city-wide, while the model's "
            "flood target is station-level. City-wide observations are kept in "
            "separate staging files and must not be copied to each station row."
        ),
        "station_mapping": [asdict(station) for station in STATIONS],
    }
    MANIFEST_OUTPUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def run_update(
    *,
    start_date: date,
    end_date: date,
    min_hours_per_day: int = 18,
    session: requests.Session | None = None,
) -> dict[str, int]:
    session = session or _make_session()
    print("JAKARTA FLOOD API DATA INGESTION")
    print(f"Requested period: {start_date} through {end_date}")
    print("Weather source: Open-Meteo ERA5 historical reanalysis")
    print("Flood source: PetaBencana city-wide hourly timeseries")

    weather_frames = [
        fetch_weather_for_station(
            session,
            station,
            start_date,
            end_date,
            min_hours_per_day=min_hours_per_day,
        )
        for station in STATIONS
    ]
    new_weather = pd.concat(weather_frames, ignore_index=True)
    if not new_weather.empty:
        new_weather = new_weather.drop_duplicates(
            subset=["date", "station_id"], keep="last"
        )

    fetched_weather_rows, total_weather_rows = upsert_csv(
        WEATHER_OUTPUT,
        new_weather,
        key_columns=["date", "station_id"],
        columns=WEATHER_COLUMNS,
    )

    new_flood_hourly = fetch_petabencana_timeseries(
        session, start_date, end_date
    )
    # Rebuild the daily summary from the accumulated hourly file to make
    # reruns/backfills deterministic and avoid dropping earlier observations.
    fetched_flood_rows, total_flood_rows = upsert_csv(
        FLOOD_HOURLY_OUTPUT,
        new_flood_hourly,
        key_columns=["ts"],
        columns=FLOOD_HOURLY_COLUMNS,
    )
    all_flood_hourly = pd.read_csv(FLOOD_HOURLY_OUTPUT)
    new_flood_daily = summarize_citywide_flood_counts(all_flood_hourly)
    _, total_flood_daily_rows = upsert_csv(
        FLOOD_DAILY_OUTPUT,
        new_flood_daily,
        key_columns=["date"],
        columns=FLOOD_DAILY_COLUMNS,
    )

    write_manifest(
        start_date=start_date,
        end_date=end_date,
        weather_rows_fetched=fetched_weather_rows,
        weather_rows_total=total_weather_rows,
        flood_rows_fetched=fetched_flood_rows,
        flood_rows_total=total_flood_rows,
        flood_daily_rows_total=total_flood_daily_rows,
    )

    summary = {
        "weather_rows_fetched": fetched_weather_rows,
        "weather_rows_total": total_weather_rows,
        "flood_hourly_rows_fetched": fetched_flood_rows,
        "flood_hourly_rows_total": total_flood_rows,
        "flood_daily_rows_total": total_flood_daily_rows,
    }
    print("\nINGESTION COMPLETE")
    print(json.dumps(summary, indent=2))
    print(f"Staging files saved under: {STAGING_DIR}")
    print("NOTE: data/raw/data_finish.csv was not modified.")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Incrementally fetch Jakarta weather and flood data into staging files."
    )
    parser.add_argument(
        "--start-date",
        help="Inclusive start date (YYYY-MM-DD). Default: incremental overlap or initial 14-day window.",
    )
    parser.add_argument(
        "--end-date",
        help="Inclusive end date (YYYY-MM-DD). Default: Jakarta today minus five days (ERA5 availability delay).",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=14,
        help="Initial fetch window when no staging weather file exists (default: 14).",
    )
    parser.add_argument(
        "--correction-days",
        type=int,
        default=2,
        help="Overlap this many days on subsequent runs to refresh corrected source data (default: 2).",
    )
    parser.add_argument(
        "--min-hours-per-day",
        type=int,
        default=18,
        help="Minimum complete hourly observations required to keep a daily weather row (default: 18).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.lookback_days < 1:
        raise SystemExit("--lookback-days must be at least 1")
    if args.correction_days < 0:
        raise SystemExit("--correction-days cannot be negative")
    if not 1 <= args.min_hours_per_day <= 24:
        raise SystemExit("--min-hours-per-day must be between 1 and 24")

    try:
        start_date, end_date = determine_date_range(
            start_text=args.start_date,
            end_text=args.end_date,
            lookback_days=args.lookback_days,
            correction_days=args.correction_days,
        )
        run_update(
            start_date=start_date,
            end_date=end_date,
            min_hours_per_day=args.min_hours_per_day,
        )
    except Exception as error:
        print(f"DATA INGESTION FAILED: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
