import unittest
from pathlib import Path
import sys

from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import datasets


class StreamlitAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app_path = str(Path(__file__).resolve().parents[1] / "app.py")

    def test_landing_page_has_ten_dataset_choices(self):
        app = AppTest.from_file(self.app_path, default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertGreaterEqual(len(app.button), 10)

    def test_music_dataset_can_be_opened(self):
        app = AppTest.from_file(self.app_path, default_timeout=30).run()
        music_button = next(
            (button for button in app.button if "muzik" in button.key),
            None,
        )
        if music_button is not None:
            music_button.click().run()
        else:
            app.session_state["active_dataset"] = "muzik"
            app.run()
        self.assertFalse(app.exception)
        self.assertGreaterEqual(len(app.tabs), 7)

    def test_all_dataset_switches_open_without_exception(self):
        for spec in datasets.DATASET_CATALOG:
            with self.subTest(dataset=spec.id):
                app = AppTest.from_file(self.app_path, default_timeout=30).run()
                app.session_state["active_dataset"] = spec.id
                app.run()
                self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
