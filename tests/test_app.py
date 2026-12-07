"""Streamlit integration checks for existing session history and the M4 dashboard."""

from base64 import b64decode
from pathlib import Path
import re
import unittest

from streamlit.testing.v1 import AppTest

from history_analytics import MANUAL, MODEL
from history_records import dumps as dump_history, restore_history
from test_history_analytics import record
from test_history_records import manual_record, model_record

APP = Path(__file__).resolve().parents[1] / "app.py"


class AppHistoryTests(unittest.TestCase):
    def setUp(self):
        # The first run imports TensorFlow and loads the checked-in models.
        self.app = AppTest.from_file(str(APP), default_timeout=150)

    def test_empty_history_with_bilingual_navigation(self):
        self.app.run()
        self.assertFalse(self.app.exception)
        self.assertTrue(any(element.value == "Session analytics" for element in self.app.subheader))
        self.assertIn("Run a leaf analysis", self.app.info[-1].value)
        self.app.selectbox[0].select("ಕನ್ನಡ").run()
        self.assertFalse(self.app.exception)
        self.assertTrue(any(element.value == "ಅಧಿವೇಶನದ ವಿಶ್ಲೇಷಣೆ" for element in self.app.subheader))

    def test_filters_and_clearing_history_match_the_existing_session(self):
        self.app.session_state["history"] = [
            record("Tomato", MODEL, "80%"),
            record("Corn", MANUAL, "90%"),
        ]
        self.app.run()
        self.assertFalse(self.app.exception)
        self.assertEqual([metric.value for metric in self.app.metric][-4:], ["2", "1", "1", "80.0%"])
        table = self.app.dataframe[-1].value.set_index("Predicted crop")
        self.assertEqual(table.loc["Tomato", "AI labels"], 1)
        self.assertEqual(table.loc["Corn", "Manual labels"], 1)
        full_csv = self._download_csv()
        self.assertIn("Tomato,Healthy,Healthy,AI model,80.0", full_csv)
        self.assertIn("Corn,Healthy,Healthy,Manual verification,", full_csv)
        self.app.selectbox(key="analytics_crop").select("Corn").run()
        self.assertFalse(self.app.exception)
        self.assertEqual([metric.value for metric in self.app.metric][-4:], ["1", "0", "1", "—"])
        filtered_csv = self._download_csv()
        self.assertIn("Corn,Healthy,Healthy,Manual verification,", filtered_csv)
        self.assertNotIn("Tomato", filtered_csv)
        self.app.selectbox(key="analytics_source").select(MODEL).run()
        self.assertFalse(self.app.exception)
        self.assertIn("No analyses match", self.app.info[-1].value)
        next(button for button in self.app.button if button.label == "Clear History").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.session_state["history"], [])
        self.assertIn("Run a leaf analysis", self.app.info[-1].value)


    def test_saved_records_restore_into_a_new_session_and_clear_with_history(self):
        records = [model_record(), manual_record()]
        saved = dump_history(records)
        # A new AppTest is a separate session, as after a restart.
        self.app.run()
        self.assertEqual(self.app.session_state["records"], [])
        self.assertTrue(self._history_download().disabled)
        added = restore_history(self.app.session_state, saved.encode("utf-8"), "upload-1")
        self.assertEqual(added, 2)
        self.app.run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self._history_download().disabled)
        self.assertEqual(self.app.session_state["history"], [r.to_history_row() for r in records])
        self.assertEqual([metric.value for metric in self.app.metric][-4:], ["2", "1", "1", "81.2%"])
        self.assertEqual(dump_history(self.app.session_state["records"]), saved)
        self.app.session_state["restore_notice"] = "Restored 2 analyses from the file."
        self.app.run()
        self.assertIn("Restored 2 analyses", self.app.success[-1].value)
        self.app.run()
        self.assertFalse(any("Restored" in element.value for element in self.app.success))
        other = AppTest.from_file(str(APP), default_timeout=150)
        other.run()
        self.assertEqual(other.session_state["records"], [])
        self.assertEqual(other.session_state["history"], [])
        next(button for button in self.app.button if button.label == "Clear History").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.session_state["records"], [])

    def _history_download(self):
        return next(
            element for element in self.app.get("download_button")
            if element.proto.label == "Download history (JSON)"
        )

    def _download_csv(self):
        for element in self.app.markdown:
            match = re.search(r"data:text/csv;charset=utf-8;base64,([A-Za-z0-9+/=]+)", element.value)
            if match:
                return b64decode(match.group(1)).decode("utf-8")
        self.fail("The analytics download link is missing.")
