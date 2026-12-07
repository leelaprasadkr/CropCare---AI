# Session records and storage contract

`history_records.py` gives every analysis a versioned record behind the existing
session history. The history rows, timeline, analytics and CSV export are unchanged.

## Record classes

| Class | Label source | Displayed label | Confidence for analytics |
|---|---|---|---|
| `ObservationRecord` | base class, not created directly | — | — |
| `ModelPredictionRecord` | `AI model` | must equal the predicted condition | `model_score × 100` |
| `ManualLabelRecord` | `Manual verification` | the manual demo label; `manual_class` holds its class name | `None` (excluded) |

The app creates one of the two subclasses for each analysis and appends
`record.to_history_row()`, which produces the same five keys the history has always
used, so `history_analytics.history_frame` reads them without change.

`model_score` is the classifier's probability for its top class (0 to 1). It is
confidence in that class, **not** disease severity. A manual record keeps the
original prediction and its score; the manual label never replaces them.

## File format (schema version 1)

```json
{
  "schema": "cropcare.history",
  "schema_version": 1,
  "records": [
    {
      "label_source": "Manual verification",
      "crop": "Tomato",
      "condition": "Early Blight",
      "predicted_class": "Tomato_Early_blight",
      "model_score": 0.7224,
      "displayed_label": "Healthy",
      "record_id": "3f1c…",
      "created_at": "2026-12-07T17:20:05+05:30",
      "manual_class": "Tomato_healthy"
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `record_id` | Random hex UUID, unique within a file; used to skip duplicates |
| `created_at` | ISO 8601 local time with UTC offset |
| `crop`, `condition` | The model's predicted crop and condition |
| `predicted_class`, `model_score` | The original model output and its top-class probability |
| `displayed_label`, `label_source` | What the user saw and where it came from |
| `manual_class` | Manual records only |

Reading is strict. A record must have exactly the fields of its class. Unknown
fields, a missing or unknown `label_source`, a score outside 0 to 1 (allowing float32 rounding up to 1 + 1e-6) or NaN, a bad
timestamp or a repeated `record_id` raise `MalformedRecordFileError`. Another
`schema_version` raises `UnsupportedSchemaVersionError`. Both subclass
`RecordStoreError`. These names do not overlap with the `ValidationError` family in
`validation.py`. Images, thumbnails and file names are never stored.

## Python interface

| Function | Use |
|---|---|
| `dumps(records)` / `loads(text_or_bytes)` | Convert records to and from the JSON document |
| `load_records(path)` | Read a file; a missing file returns `[]` |
| `save_records(path, records)` | Atomic replace (temporary file, `fsync`, `os.replace`). Refuses to replace a file it cannot read |
| `records_frame(records)` | Pandas `DataFrame` with the fixed `FRAME_COLUMNS` (the file fields plus `analytics_confidence_pct`), for NumPy, Pandas and Matplotlib work. `created_at` is a UTC datetime |
| `restore_history(state, data, upload_id)` | Add a downloaded file to the session once. Returns the number added, or `None` if this upload was already applied |

```python
from history_records import load_records, records_frame
frame = records_frame(load_records("cropcare-history.json"))
print(frame["analytics_confidence_pct"].mean())  # manual labels are NaN, so pandas skips them
```

## Persistence in the app and hosting limits

The app has no user accounts. On Streamlit Community Cloud every visitor shares one
server disk, and that disk is reset on redeploy or restart. A server-side history file
would therefore mix users' records and could still be lost. The app does not write
records to the server.

Persistence is opt-in, under **Prediction history → Save or restore history**:

- **Download history (JSON)** saves this session's records to the user's own device.
- **Restore a downloaded history file** adds them back in any later session. A file
  is applied once per upload and records already present are skipped. The app
  confirms how many analyses were restored, or says that all of them were already
  present. A bad file shows an error without changing the history. Files over 1 MB
  are refused.

Session state is per browser tab, so one visitor never sees another's records.
Restored records are added after the current session's rows. Their timeline entry
shows the leaf icon because thumbnails are not saved.

## Test evidence

Recorded on 2026-12-07 on Windows 11 with Python 3.12.16, TensorFlow 2.18.0,
Streamlit 1.41.1 and pytest 9.2.0. The suite uses temporary directories.

| Check | Command | Result |
|---|---|---|
| Baseline (`main` at `42fb6a4`) | `python -m pytest tests -q` | 19 passed |
| This branch | `python -m pytest tests -q` | 40 passed, 24 subtests passed |

New tests in `tests/test_history_records.py` and `tests/test_app.py` cover:

- subclass behaviour and validation
- serialization round trips
- malformed files and unsupported versions
- a reload in a new Python process
- corrupted files that must not be overwritten
- a failed `os.replace` that keeps the old file and leaves no temporary file
- reruns, repeated uploads and Clear History with the file still attached
- separate sessions
- `analytics_confidence_pct` agreeing with the session analytics mean
- timestamps with different UTC offsets sorting correctly
- the one-time restore notice
- restoring into a fresh `AppTest` session

A real-model check ran the same scripted session against `main` and this branch.
Only `st.file_uploader` was substituted, because AppTest cannot drive it. The session
analysed two PlantVillage leaves, applied a manual demo label, reran the app three
times, switched to Kannada and sent a corrupt upload and a GIF upload. Results were
identical on both:

| Input | Result |
|---|---|
| Tomato early blight | Top class `Tomato_Early_blight` at 72.24% |
| Same leaf with manual `Tomato_healthy` | Original prediction and score kept |
| Apple healthy | Top class `Apple___healthy` at 100.00% |
| Three reruns | Still three history rows |
| Kannada | Heading shown |
| Corrupt upload | Rejected with the existing message |
| GIF upload | Rejected with the existing message |

On this branch the session's records matched the history rows. A download restored
into a new session showed the same three rows and a mean AI confidence of 86.1%,
the mean of 72.24% and 100.00%, with the manual record excluded. The app said
"Restored 3 analyses from the file." once. Reruns added nothing. A second upload of
the same file added nothing and said every analysis was already in the history.
`records_frame` gave `analytics_confidence_pct` values of 72.24, NaN and 100.0. The cleared history stayed empty with the
file still attached. An invalid file showed an error. A separate session stayed
empty.

**Not verified here:** how the new expander looks in a real browser. Check its
placement and click the actual download button manually.

## Backup validation

The browser and local file reader enforce the same 1 MB limit before parsing.
Files with duplicate JSON keys, invalid source types or a non-integer schema
version are rejected. A failed validation leaves the current session or
previous local file intact.

The timeline uses the original analysis timestamps from restored records.
Thumbnails live only in the session that created them. The browser does not
automatically save files to the server.
