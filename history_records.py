"""Versioned observation records and file storage for CropCare session history.

Each analysis becomes one record. The base class holds what every record
shares: a stable ID, a timestamp, the model's original prediction and score,
and the label displayed to the user. Subclasses decide where that displayed
label came from:

* ``ModelPredictionRecord`` displays the model's own prediction.
* ``ManualLabelRecord`` displays a manually selected demonstration label and
  keeps the original prediction alongside it.

``model_score`` is the probability the classifier gave its top class (0 to 1).
It is confidence in that class, never a measure of disease severity.

The storage contract (schema version 1) is documented in ``docs/records.md``.
"""

import json
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from history_analytics import MANUAL, MODEL

SCHEMA = "cropcare.history"
SCHEMA_VERSION = 1
MAX_IMPORT_BYTES = 1_000_000
COLUMNS = (
    "record_id", "created_at", "label_source", "crop", "condition",
    "predicted_class", "model_score", "displayed_label", "manual_class",
)
FRAME_COLUMNS = (*COLUMNS, "analytics_confidence_pct")


class RecordStoreError(Exception):
    """Base class for history files that cannot be read or replaced."""


class MalformedRecordFileError(RecordStoreError):
    """The file is not valid JSON or does not match the record schema."""


class UnsupportedSchemaVersionError(RecordStoreError):
    """The file uses a schema version this code does not understand."""


def _now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


@dataclass(frozen=True, kw_only=True)
class ObservationRecord:
    """One analysed leaf. Use a subclass; it supplies ``label_source``."""

    crop: str
    condition: str
    predicted_class: str
    model_score: float
    displayed_label: str
    record_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: str = field(default_factory=_now)

    label_source = None

    def __post_init__(self):
        if self.label_source is None:
            raise TypeError("Create a ModelPredictionRecord or a ManualLabelRecord.")
        for name in ("crop", "condition", "predicted_class", "displayed_label", "record_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")
        score = self.model_score
        # The tolerance accepts float32 softmax rounding just above 1; the score is stored as given.
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1 + 1e-6:
            raise ValueError("model_score must be a number from 0 to 1.")
        if not isinstance(self.created_at, str):
            raise ValueError("created_at must be an ISO 8601 string.")
        datetime.fromisoformat(self.created_at)

    def analytics_confidence_pct(self):
        """Return the score analytics may average, or None when excluded."""
        return self.model_score * 100

    def display_time(self):
        """Return the timestamp in the format the history timeline shows."""
        return datetime.fromisoformat(self.created_at).strftime("%d %b %Y, %H:%M")

    def to_history_row(self):
        """Return the row format that the session history has always used."""
        return {
            "AI crop prediction": self.crop,
            "AI condition prediction": self.condition,
            "AI confidence": f"{self.model_score * 100:.2f}%",
            "Displayed demo label": self.displayed_label,
            "Label source": self.label_source,
        }

    def to_dict(self):
        """Return the JSON-ready form, including the label source."""
        return {"label_source": self.label_source, **asdict(self)}


@dataclass(frozen=True, kw_only=True)
class ModelPredictionRecord(ObservationRecord):
    """A record whose displayed label is the model's own prediction."""

    label_source = MODEL

    def __post_init__(self):
        super().__post_init__()
        if self.displayed_label != self.condition:
            raise ValueError("An AI-labelled record must display the predicted condition.")


@dataclass(frozen=True, kw_only=True)
class ManualLabelRecord(ObservationRecord):
    """A record that displays a manual demo label beside the original prediction."""

    manual_class: str

    label_source = MANUAL

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.manual_class, str) or not self.manual_class.strip():
            raise ValueError("manual_class must be a non-empty string.")

    def analytics_confidence_pct(self):
        """The model's score does not describe a manually chosen label."""
        return None


RECORD_TYPES = {cls.label_source: cls for cls in (ModelPredictionRecord, ManualLabelRecord)}


def record_from_dict(data):
    """Rebuild the right subclass from its JSON form, rejecting unknown fields."""
    if not isinstance(data, dict):
        raise MalformedRecordFileError("Each record must be a JSON object.")
    data = dict(data)
    source = data.pop("label_source", None)
    cls = RECORD_TYPES.get(source) if isinstance(source, str) else None
    if cls is None:
        raise MalformedRecordFileError("A record has a missing or unknown label_source.")
    expected = {item.name for item in fields(cls)}
    if set(data) != expected:
        raise MalformedRecordFileError(f"A {cls.__name__} needs exactly: {', '.join(sorted(expected))}.")
    try:
        return cls(**data)
    except (TypeError, ValueError) as error:
        raise MalformedRecordFileError(f"Invalid record: {error}") from error


def dumps(records):
    """Serialise records to the versioned JSON document."""
    return json.dumps(
        {"schema": SCHEMA, "schema_version": SCHEMA_VERSION,
         "records": [record.to_dict() for record in records]},
        ensure_ascii=False, indent=2,
    )


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise MalformedRecordFileError(f"The history file repeats the field {key!r}.")
        obj[key] = value
    return obj


def loads(text):
    """Parse a versioned JSON document (str or bytes) into records."""
    try:
        document = json.loads(text, object_pairs_hook=_unique_object)
    except (TypeError, ValueError, RecursionError) as error:
        raise MalformedRecordFileError("The file is not valid JSON.") from error
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise MalformedRecordFileError("This is not a CropCare history file.")
    version = document.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        raise UnsupportedSchemaVersionError(
            f"Unsupported history schema version {document.get('schema_version')!r}; "
            f"this app reads version {SCHEMA_VERSION}."
        )
    rows = document.get("records")
    if not isinstance(rows, list):
        raise MalformedRecordFileError("The file has no records list.")
    records = [record_from_dict(row) for row in rows]
    if len({record.record_id for record in records}) != len(records):
        raise MalformedRecordFileError("The file repeats a record_id.")
    return records


def check_import_size(data):
    """Apply the same size bound to local files and browser uploads."""
    if len(data) > MAX_IMPORT_BYTES:
        raise MalformedRecordFileError("The history file is larger than 1 MB.")


def load_records(path):
    """Read records from ``path``; a missing file means no records yet."""
    try:
        with Path(path).open("rb") as stream:
            data = stream.read(MAX_IMPORT_BYTES + 1)
    except FileNotFoundError:
        return []
    check_import_size(data)
    return loads(data)


def save_records(path, records):
    """Atomically replace ``path`` with ``records``.

    An existing file that cannot be read is left untouched and its error is
    raised, so a corrupted or newer-version file is never silently replaced.
    """
    path = Path(path)
    load_records(path)
    text = dumps(records)
    data = text.encode("utf-8")
    check_import_size(data)
    loads(data)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def new_records(existing, incoming):
    """Return the incoming records whose IDs are not already present."""
    seen = {record.record_id for record in existing}
    additions = []
    for record in incoming:
        if record.record_id not in seen:
            additions.append(record)
            seen.add(record.record_id)
    return additions


def append_history(state, records, thumbnail=None):
    """Stage all history views before appending them together."""
    records = list(records)
    rows = [record.to_history_row() for record in records]
    extras = [
        {"time": record.display_time(), "created_at": record.created_at}
        for record in records
    ]
    if thumbnail is not None:
        extras[0]["thumb"] = thumbnail
    state["records"].extend(records)
    state["history"].extend(rows)
    state["history_extra"].extend(extras)


def timeline_positions(row_count, extras):
    """Return newest-first timeline positions with stable ordering for legacy rows."""
    def timestamp(index):
        raw = extras[index].get("created_at") if index < len(extras) else None
        if not raw:
            return float("-inf")
        parsed = datetime.fromisoformat(raw)
        # Treat legacy timestamps without an offset as UTC.
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return (parsed - datetime(1970, 1, 1, tzinfo=timezone.utc)).total_seconds()

    return sorted(range(row_count), key=lambda index: (timestamp(index), index), reverse=True)


def restore_history(state, data, upload_id):
    """Add a downloaded history file to this session once.

    Return how many records were added, or None when this upload was already
    applied on an earlier rerun.

    ``state`` is the Streamlit session state (or any mapping with ``records``,
    ``history``, ``history_extra`` and ``imported_uploads`` lists). The upload
    ID stops a file that stays attached across reruns from being added again,
    and the record IDs stop the same analysis appearing twice.
    """
    if upload_id in state["imported_uploads"]:
        return None
    check_import_size(data)
    added = new_records(state["records"], loads(data))
    append_history(state, added)
    state["imported_uploads"].append(upload_id)
    return len(added)


def records_frame(records):
    """Return records as a DataFrame with the stable ``FRAME_COLUMNS`` for analysis.

    ``created_at`` is converted to UTC datetimes so records written with
    different UTC offsets sort and group correctly. ``analytics_confidence_pct``
    comes from each record's class: the model score as a percentage for AI
    labels and NaN for manual labels, which must not enter confidence averages.
    """
    frame = pd.DataFrame.from_records(
        [{**record.to_dict(), "analytics_confidence_pct": record.analytics_confidence_pct()}
         for record in records],
        columns=FRAME_COLUMNS,
    )
    frame["created_at"] = pd.to_datetime(frame["created_at"], utc=True, format="ISO8601")
    for column in ("model_score", "analytics_confidence_pct"):
        frame[column] = pd.to_numeric(frame[column]).astype(float)
    return frame
