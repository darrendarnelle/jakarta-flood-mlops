# API-based Jakarta data ingestion

This repository now has an incremental ingestion script at `src/update_dataset.py`.
It fetches daily weather estimates from the Open-Meteo Historical Weather API for
four WMO station locations used by the project's monitoring sample, and hourly
flooded-area counts from PetaBencana's Jakarta time-series endpoint.

## Run locally

From the repository root, activate your virtual environment and run:

```powershell
python -m pip install -r requirements.txt
python src/update_dataset.py
```

The script chooses an incremental date range automatically:

- First run: fetches the latest 14-day window that is old enough for the selected
  historical weather dataset.
- Later runs: starts two days before the latest saved weather date, so recent
  source corrections can replace earlier rows.
- Default end date: Jakarta's current date minus five days, matching the documented
  update delay for ERA5.

To backfill a specific period:

```powershell
python src/update_dataset.py --start-date 2026-11-01 --end-date 2026-11-20
```

The script is idempotent. It upserts by `(date, station_id)` for weather rows and
by `ts` for hourly PetaBencana observations.

## Files produced

API references: [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
and [PetaBencana Floods Time Series](https://docs.petabencana.id/master-1/routes/flooded-area-timeseries).
Open-Meteo documents ERA5 reanalysis as a daily updated dataset with a five-day
delay; this is why the default ingestion end date is five days behind Jakarta
local date. PetaBencana documents `/floods/timeseries` as an hourly count of
flood-affected areas for Jakarta only.

All generated data is deliberately kept under `data/staging/`:

- `api_weather_staging.csv` — daily weather features, one row per station/date.
- `petabencana_flood_timeseries.csv` — hourly Jakarta-wide flood-area counts.
- `petabencana_flood_daily.csv` — daily summary of those city-wide counts.
- `api_ingestion_manifest.json` — date range, source, row counts, and safety note.

## Important: staging is not the training dataset

The canonical model dataset is `data/raw/data_finish.csv` (stored using DVC in this
repository). It contains a station-level `flood` target. The current public
PetaBencana `/floods/timeseries` endpoint returns one Jakarta-wide hourly count,
not a station-level label. Therefore the ingestion script does **not** fabricate
`flood` labels, does **not** append these rows to `data_finish.csv`, and does **not**
trigger retraining. The daily `citywide_flood_observed` field is a city-wide proxy
signal only; it must not be copied onto every station row and treated as ground
truth. A defensible area/station-level label mapping is needed before these new
rows can enter supervised training.

Also, Open-Meteo provides gridded ERA5 reanalysis estimates, not direct BMKG
station observations. Its variables are mapped to the project's daily weather
feature names as approximations. Validate feature distributions and model
performance before training on these rows.

## Station coordinate notes

Coordinates are approximate and are stored in `STATIONS` near the top of
`src/update_dataset.py`:

- WMO 96745, Kemayoran: approximately `-6.15559, 106.84000`, based on a BMKG
  instruction specifying the station coordinates ([BMKG document](https://web-aviation.bmkg.go.id/storage/files/138/ins_1_kb_xi_2023tentangpelaksanaanpengamatanmeteorologipermukaanpadatamanalateksstametkelasiiikemayoranverstampgaruda.pdf)).
- WMO 96741, Tanjung Priok: `-6.10781, 106.88053`, based on a published station
  metadata appendix ([source](https://eprints.upj.ac.id/id/eprint/7706/16/Lampiran.pdf)).
- WMO 96733, Stasiun Klimatologi Banten: `-6.26151, 106.75084`, based on BMKG
  station metadata reproduced in university research appendices ([source](https://repository.uinjkt.ac.id/dspace/bitstream/123456789/76273/1/AZKA%20MUTIARA%20SALSABILA-FST.pdf)).
- WMO 96747, Halim: approximately `-6.25, 106.90`, based on Meteostat station
  metadata ([source](https://meteostat.net/en/station/96747)).

The repository's sample data uses the region labels exactly as shown in its
existing files. Note that the project's `region_name` for station 96733 is
`Jakarta Selatan`, while the referenced BMKG station coordinate is in the
Tangerang Selatan/Pondok Betung area. This existing label/coordinate mismatch
needs review with your project/source owner before any production use.

## Scheduled GitHub Actions ingestion

`.github/workflows/data-ingestion.yml` runs daily and can also be started manually
from the Actions tab. It commits only the files under `data/staging/` back to the
branch on which it runs. For this to work, the repository must allow the workflow
`GITHUB_TOKEN` to write contents:

1. GitHub repository → **Settings** → **Actions** → **General**.
2. Under **Workflow permissions**, select **Read and write permissions**.
3. Save the setting.

If the repository protects `main` from bot pushes, the scheduled commit step will
need to be changed to open a pull request instead.
