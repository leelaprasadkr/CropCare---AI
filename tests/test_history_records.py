"""Tests for the record hierarchy, JSON schema and file storage."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import history_records as hr
from history_analytics import MANUAL, MODEL, history_frame, history_summary
from history_records import (
    ManualLabelRecord,
    MalformedRecordFileError,
    ModelPredictionRecord,
    ObservationRecord,
    UnsupportedSchemaVersionError,
)

ROOT = Path(__file__).resolve().parents[1]


def model_record(**changes):
    values = dict(crop="Tomato", condition="Early Blight", predicted_class="Tomato___Early_blight",
                  model_score=0.8123, displayed_label="Early Blight")
    return ModelPredictionRecord(**{**values, **changes})


def manual_record(**changes):
    values = dict(crop="Tomato", condition="Early Blight", predicted_class="Tomato___Early_blight",
                  model_score=0.4, displayed_label="Healthy", manual_class="Tomato___healthy")
    return ManualLabelRecord(**{**values, **changes})


def empty_state():
    return {"records": [], "history": [], "history_extra": [], "imported_uploads": []}


class RecordHierarchyTests(unittest.TestCase):
    def test_subclasses_set_source_and_keep_the_original_prediction(self):
        ai, manual = model_record(), manual_record()
        self.assertIsInstance(manual, ObservationRecord)
        self.assertEqual((ai.label_source, manual.label_source), (MODEL, MANUAL))
        self.assertEqual(manual.predicted_class, "Tomato___Early_blight")
        self.assertEqual(manual.model_score, 0.4)
        self.assertEqual(manual.manual_class, "Tomato___healthy")
        self.assertNotEqual(ai.record_id, model_record().record_id)

    def test_only_model_scores_feed_analytics_confidence(self):
        self.assertAlmostEqual(model_record().analytics_confidence_pct(), 81.23)
        self.assertIsNone(manual_record().analytics_confidence_pct())

    def test_history_row_matches_the_existing_session_format(self):
        row = manual_record().to_history_row()
        self.assertEqual(row, {
            "AI crop prediction": "Tomato",
            "AI condition prediction": "Early Blight",
            "AI confidence": "40.00%",
            "Displayed demo label": "Healthy",
            "Label source": MANUAL,
        })
        summary = history_summary(history_frame([model_record().to_history_row(), row]))
        self.assertEqual((summary["model"], summary["manual"], summary["confidence_samples"]), (1, 1, 1))
        self.assertAlmostEqual(summary["mean_confidence"], 81.23)

    def test_invalid_records_are_rejected(self):
        with self.assertRaises(TypeError):
            ObservationRecord(crop="A", condition="B", predicted_class="C", model_score=0.5, displayed_label="B")
        self.assertEqual(model_record(model_score=1.0000001).model_score, 1.0000001)  # float32 rounding
        for bad in (1.01, -0.1, float("nan"), True, "0.5"):
            with self.subTest(score=bad), self.assertRaises(ValueError):
                model_record(model_score=bad)
        with self.assertRaises(ValueError):
            model_record(displayed_label="Healthy")
        with self.assertRaises(ValueError):
            manual_record(manual_class="")
        with self.assertRaises(ValueError):
            model_record(created_at="yesterday")


class SerializationTests(unittest.TestCase):
    def test_round_trip_keeps_subclass_and_every_field(self):
        records = [model_record(), manual_record()]
        restored = hr.loads(hr.dumps(records))
        self.assertEqual(restored, records)
        self.assertEqual([type(record) for record in restored], [ModelPredictionRecord, ManualLabelRecord])

    def test_document_is_versioned_and_contains_no_images(self):
        document = json.loads(hr.dumps([manual_record()]))
        self.assertEqual((document["schema"], document["schema_version"]), ("cropcare.history", 1))
        self.assertEqual(set(document["records"][0]), set(hr.COLUMNS))
        self.assertNotIn("thumb", hr.dumps([manual_record()]))

    def test_malformed_documents_raise_typed_errors(self):
        good = json.loads(hr.dumps([model_record()]))
        cases = {
            "not json": "{",
            "not utf-8": b"\xff\xfe\x00",
            "wrong schema": json.dumps({**good, "schema": "other"}),
            "records not a list": json.dumps({**good, "records": {}}),
            "unknown source": json.dumps({**good, "records": [{**good["records"][0], "label_source": "x"}]}),
            "extra field": json.dumps({**good, "records": [{**good["records"][0], "image": "..."}]}),
            "missing field": json.dumps({**good, "records": [{k: v for k, v in good["records"][0].items() if k != "crop"}]}),
            "NaN score": hr.dumps([model_record()]).replace("0.8123", "NaN"),
            "duplicate id": json.dumps({**good, "records": good["records"] * 2}),
        }
        for name, text in cases.items():
            with self.subTest(name), self.assertRaises(MalformedRecordFileError):
                hr.loads(text)

    def test_invalid_source_types_are_import_errors(self):
        for source in ([], {}, 123, None):
            with self.subTest(source=source), self.assertRaises(MalformedRecordFileError):
                hr.record_from_dict({**model_record().to_dict(), "label_source": source})

    def test_json_rejects_duplicate_keys_and_excessive_nesting(self):
        for payload in ('{"schema": 1, "schema": 2}', '[' * 1200 + ']' * 1200):
            with self.subTest(length=len(payload)), self.assertRaises(MalformedRecordFileError):
                hr.loads(payload)

    def test_boolean_and_floating_schema_versions_are_rejected(self):
        for version in (True, 1.0):
            document = json.loads(hr.dumps([]))
            document["schema_version"] = version
            with self.subTest(version=version), self.assertRaises(UnsupportedSchemaVersionError):
                hr.loads(json.dumps(document))

    def test_unknown_version_is_reported_separately(self):
        text = hr.dumps([]).replace('"schema_version": 1', '"schema_version": 2')
        with self.assertRaises(UnsupportedSchemaVersionError):
            hr.loads(text)

    def test_frame_has_stable_columns_for_analysis(self):
        frame = hr.records_frame([model_record(), manual_record()])
        self.assertEqual(tuple(frame.columns), hr.FRAME_COLUMNS)
        self.assertEqual(list(frame["label_source"]), [MODEL, MANUAL])
        self.assertTrue(frame["manual_class"].isna().iloc[0])
        empty = hr.records_frame([])
        self.assertEqual(tuple(empty.columns), hr.FRAME_COLUMNS)
        self.assertTrue(pd.api.types.is_float_dtype(empty["analytics_confidence_pct"]))

    def test_frame_confidence_follows_each_subclass_and_matches_session_analytics(self):
        records = [model_record(model_score=0.8), manual_record(model_score=0.4), model_record(model_score=0.6)]
        frame = hr.records_frame(records)
        self.assertEqual(frame["model_score"].tolist(), [0.8, 0.4, 0.6])  # original scores kept
        confidence = frame["analytics_confidence_pct"].to_numpy()
        self.assertTrue(np.isnan(confidence[1]))
        expected = history_summary(history_frame([record.to_history_row() for record in records]))
        self.assertAlmostEqual(np.nanmean(confidence), expected["mean_confidence"])
        self.assertEqual(int(np.count_nonzero(~np.isnan(confidence))), expected["confidence_samples"])

    def test_frame_timestamps_are_comparable_across_utc_offsets(self):
        records = [
            model_record(created_at="2026-12-07T10:00:00+05:30"),
            model_record(created_at="2026-12-07T05:00:00+00:00"),
        ]
        times = hr.records_frame(records)["created_at"]
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(times))
        self.assertEqual(str(times.dt.tz), "UTC")
        self.assertLess(times.iloc[0], times.iloc[1])  # 04:30 UTC before 05:00 UTC


class FileStorageTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name) / "history.json"

    def tearDown(self):
        self.folder.cleanup()

    def test_missing_file_is_empty(self):
        self.assertEqual(hr.load_records(self.path), [])

    def test_round_trip_survives_a_new_process(self):
        records = [model_record(), manual_record()]
        hr.save_records(self.path, records)
        script = (
            "import sys, history_records as hr; "
            "print(','.join(r.record_id for r in hr.load_records(sys.argv[1])))"
        )
        output = subprocess.run(
            [sys.executable, "-c", script, str(self.path)],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        self.assertEqual(output, ",".join(record.record_id for record in records))

    def test_corrupted_file_is_never_overwritten(self):
        self.path.write_text("{broken", encoding="utf-8")
        with self.assertRaises(MalformedRecordFileError):
            hr.save_records(self.path, [model_record()])
        self.assertEqual(self.path.read_text(encoding="utf-8"), "{broken")

    def test_failed_write_keeps_the_previous_file_and_leaves_no_temporary_file(self):
        hr.save_records(self.path, [model_record()])
        before = self.path.read_bytes()
        with mock.patch.object(hr.os, "replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                hr.save_records(self.path, [model_record(), manual_record()])
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(os.listdir(self.folder.name), ["history.json"])

    def test_invalid_or_oversized_input_preserves_previous_file(self):
        record = model_record()
        hr.save_records(self.path, [record])
        previous = self.path.read_bytes()
        long_record = model_record(crop="a" * hr.MAX_IMPORT_BYTES)
        for batch in ([record, record], [long_record]):
            with self.assertRaises(MalformedRecordFileError):
                hr.save_records(self.path, batch)
            self.assertEqual(self.path.read_bytes(), previous)

    def test_oversized_file_is_rejected_before_parsing(self):
        self.path.write_bytes(b" " * (hr.MAX_IMPORT_BYTES + 1))
        with mock.patch.object(hr, "loads") as parse:
            with self.assertRaisesRegex(MalformedRecordFileError, "1 MB"):
                hr.load_records(self.path)
        parse.assert_not_called()

    def test_save_replaces_a_valid_file(self):
        hr.save_records(self.path, [model_record()])
        latest = [manual_record()]
        hr.save_records(self.path, latest)
        self.assertEqual(hr.load_records(self.path), latest)


class RestoreHistoryTests(unittest.TestCase):
    def test_restore_adds_rows_once_across_reruns_and_repeat_uploads(self):
        records = [model_record(), manual_record()]
        data = hr.dumps(records).encode("utf-8")
        state = empty_state()
        self.assertEqual(hr.restore_history(state, data, "upload-1"), 2)
        self.assertIsNone(hr.restore_history(state, data, "upload-1"))  # Streamlit rerun
        self.assertEqual(hr.restore_history(state, data, "upload-2"), 0)  # same file again
        self.assertEqual(state["records"], records)
        self.assertEqual(state["history"], [record.to_history_row() for record in records])
        self.assertEqual(len(state["history_extra"]), 2)
        self.assertNotIn("thumb", state["history_extra"][0])

    def test_cleared_history_is_not_refilled_by_the_still_attached_file(self):
        state = empty_state()
        data = hr.dumps([model_record()]).encode("utf-8")
        hr.restore_history(state, data, "upload-1")
        state.update(records=[], history=[], history_extra=[])  # Clear History
        self.assertIsNone(hr.restore_history(state, data, "upload-1"))
        self.assertEqual(state["history"], [])

    def test_bad_or_oversized_upload_changes_nothing(self):
        state = empty_state()
        state["records"].append(model_record())
        for data in (b"{", b" " * (hr.MAX_IMPORT_BYTES + 1)):
            with self.subTest(size=len(data)), self.assertRaises(MalformedRecordFileError):
                hr.restore_history(state, data, "bad")
        self.assertEqual(len(state["records"]), 1)
        self.assertEqual(state["imported_uploads"], [])

    def test_duplicate_ids_in_incoming_batch_are_ignored(self):
        record = model_record()
        self.assertEqual(hr.new_records([], [record, record]), [record])

    def test_imported_records_sort_by_absolute_time_with_legacy_fallback(self):
        state = empty_state()
        newer = model_record(created_at="2026-12-07T09:00:00+00:00")
        older = manual_record(created_at="2026-12-07T12:00:00+05:30")
        hr.append_history(state, [newer], thumbnail="session-only")
        hr.restore_history(state, hr.dumps([older]), "older-file")
        self.assertEqual(hr.timeline_positions(3, state["history_extra"]), [0, 1, 2])
        self.assertEqual(state["history_extra"][0]["thumb"], "session-only")
        self.assertNotIn("thumb", state["history_extra"][1])

    def test_sessions_do_not_share_records(self):
        first, second = empty_state(), empty_state()
        hr.restore_history(first, hr.dumps([model_record()]).encode("utf-8"), "upload-1")
        self.assertEqual(second["records"], [])
        self.assertFalse(hasattr(hr, "records"))  # no module-level store


if __name__ == "__main__":
    unittest.main()
