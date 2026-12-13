import pandas as pd

from datetime import date

from src.update_dataset import (
    FLOOD_DAILY_COLUMNS,
    STATIONS,
    WEATHER_COLUMNS,
    build_daily_weather_rows,
    compass_direction,
    summarize_citywide_flood_counts,
    upsert_csv,
)


def test_compass_direction():
    assert compass_direction(0) == "N"
    assert compass_direction(45) == "NE"
    assert compass_direction(90) == "E"
    assert compass_direction(270) == "W"
    assert compass_direction(None) == "UNKNOWN"


def test_build_daily_weather_rows_maps_hourly_values():
    station = STATIONS[0]
    times = pd.date_range("2026-12-01 00:00", periods=24, freq="h")
    payload = {
        "hourly": {
            "time": times.strftime("%Y-%m-%dT%H:%M").tolist(),
            "temperature_2m": [25 + (i / 10) for i in range(24)],
            "relative_humidity_2m": [80.0] * 24,
            "precipitation": [0.5] * 24,
            "sunshine_duration": [900.0] * 24,
            "wind_speed_10m": [1.0] * 23 + [4.0],
            "wind_direction_10m": [90.0] * 23 + [180.0],
        }
    }

    result = build_daily_weather_rows(payload, station)

    assert len(result) == 1
    assert result.columns.tolist() == WEATHER_COLUMNS
    row = result.iloc[0]
    assert row["date"] == "2026-12-01"
    assert row["Tn"] == 25.0
    assert row["Tx"] == 27.3
    assert row["RH_avg"] == 80.0
    assert row["RR"] == 12.0
    assert row["ss"] == 6.0
    assert row["ff_x"] == 4.0
    assert row["ddd_x"] == 180.0
    assert "flood" not in result.columns


def test_build_daily_weather_rows_skips_incomplete_days():
    station = STATIONS[0]
    times = pd.date_range("2026-12-01 00:00", periods=8, freq="h")
    payload = {
        "hourly": {
            "time": times.strftime("%Y-%m-%dT%H:%M").tolist(),
            "temperature_2m": [25.0] * 8,
            "relative_humidity_2m": [80.0] * 8,
            "precipitation": [0.0] * 8,
            "sunshine_duration": [0.0] * 8,
            "wind_speed_10m": [1.0] * 8,
            "wind_direction_10m": [90.0] * 8,
        }
    }

    result = build_daily_weather_rows(payload, station, min_hours_per_day=18)
    assert result.empty


def test_citywide_flood_summary_is_not_model_target():
    hourly = pd.DataFrame(
        {
            "ts": pd.to_datetime(
                ["2026-12-01T00:00:00Z", "2026-12-01T01:00:00Z", "2026-12-02T00:00:00Z"],
                utc=True,
            ),
            "timestamp_jakarta": [
                "2026-12-01T07:00:00+0700",
                "2026-12-01T08:00:00+0700",
                "2026-12-02T07:00:00+0700",
            ],
            "count": [0, 3, 0],
        }
    )

    result = summarize_citywide_flood_counts(hourly)

    assert result.columns.tolist() == FLOOD_DAILY_COLUMNS
    assert result.loc[result["date"] == "2026-12-01", "citywide_flood_observed"].iloc[0] == 1
    assert result.loc[result["date"] == "2026-12-02", "citywide_flood_observed"].iloc[0] == 0
    assert "flood" not in result.columns


def test_upsert_csv_replaces_duplicate_keys(tmp_path):
    path = tmp_path / "weather.csv"
    first = pd.DataFrame({"date": ["2026-12-01"], "station_id": [96745], "Tavg": [28.0]})
    second = pd.DataFrame({"date": ["2026-12-01"], "station_id": [96745], "Tavg": [29.0]})

    upsert_csv(path, first, key_columns=["date", "station_id"], columns=["date", "station_id", "Tavg"])
    fetched, total = upsert_csv(path, second, key_columns=["date", "station_id"], columns=["date", "station_id", "Tavg"])

    saved = pd.read_csv(path)
    assert fetched == 1
    assert total == 1
    assert saved.iloc[0]["Tavg"] == 29.0


class FakeResponse:
    def raise_for_status(self):
        return None

    def json(self):
        return {
            "statusCode": 200,
            "result": [
                {"ts": "2026-12-01T00:00:00.000Z", "count": "0"},
                {"ts": "2026-12-01T01:00:00.000Z", "count": "2"},
            ],
        }


class FakeSession:
    def get(self, url, params, timeout):
        assert "start" in params and "end" in params
        return FakeResponse()


def test_petabencana_timeseries_fetch_uses_stable_timestamp_keys():
    from src.update_dataset import fetch_petabencana_timeseries

    result = fetch_petabencana_timeseries(
        FakeSession(), date(2026, 12, 1), date(2026, 12, 1)
    )

    assert len(result) == 2
    assert result.iloc[0]["ts"] == "2026-12-01T00:00:00+0000"
    assert result.iloc[0]["timestamp_jakarta"] == "2026-12-01T07:00:00+0700"
