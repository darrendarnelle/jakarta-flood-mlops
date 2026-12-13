# Apply the API-ingestion patch

Copy the files/folders in this patch into the root of your existing cloned
`jakarta-flood-mlops` repository, preserving the folder structure.

Files included:

- `src/update_dataset.py` — incremental API ingestion script.
- `tests/test_update_dataset.py` — tests for transformations, summaries, and upserts.
- `.github/workflows/data-ingestion.yml` — daily scheduled and manual ingestion workflow.
- `.github/workflows/ci.yml` — adds a path exclusion so staging-data-only commits do not launch the full model-training CI workflow.
- `requirements.txt` — explicitly adds `requests`.
- `API_DATA_INGESTION.md` — setup, design notes, and data-source caveats.

If your friend has edited `requirements.txt` or `.github/workflows/ci.yml` since the
repository ZIP was created, merge the small changes rather than replacing their
whole files. Specifically, add `requests>=2.31,<3` if not already present, and
add `paths-ignore: - "data/staging/**"` under the existing `push` trigger.

After copying the patch, run these commands from the repository root:

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
python src/update_dataset.py --help
```

Then test one explicit date window (the dates must be available from the APIs):

```powershell
python src/update_dataset.py --start-date 2026-11-01 --end-date 2026-11-07
```

The regular command `python src/update_dataset.py` uses an incremental date range.

Before relying on the scheduled GitHub Action, go to repository **Settings → Actions
→ General → Workflow permissions**, enable **Read and write permissions**, and save.

Important: this patch creates staging datasets only. It does not change
`data/raw/data_finish.csv` or trigger training, because PetaBencana currently
provides a Jakarta-wide flood count rather than the station-level `flood` label
used by the existing supervised model. See `API_DATA_INGESTION.md`.
