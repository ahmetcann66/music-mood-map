import unittest
from pathlib import Path
import sys

from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_utils as du
import datasets


class StreamlitAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app_path = str(Path(__file__).resolve().parents[1] / "app.py")

    def test_landing_page_shows_all_dataset_choices(self):
        app = AppTest.from_file(self.app_path, default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertGreaterEqual(len(app.button), len(datasets.DATASET_CATALOG))

    def test_wine_quality_dataset_can_be_opened(self):
        app = AppTest.from_file(self.app_path, default_timeout=30).run()
        wine_button = next(button for button in app.button if button.key == "open_dataset_sarap")

        wine_button.click().run()

        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["active_dataset"], "sarap")
        self.assertEqual(app.session_state["dataset_switcher"], "sarap")
        self.assertGreaterEqual(len(app.tabs), 7)

    def test_vehicle_dataset_uses_vehicle_labels_in_predictions_and_results(self):
        app = AppTest.from_file(self.app_path, default_timeout=60)
        app.session_state["active_dataset"] = "otomobil"
        app.run()

        self.assertFalse(app.exception)
        prediction_messages = " ".join(str(element.value) for element in app.success)
        self.assertIn("Araç kümesi", prediction_messages)
        self.assertNotIn("Ruh hâli", prediction_messages)
        self.assertTrue(
            any("Araç kümesi adlarını düzenle" in expander.label for expander in app.expander)
        )
        self.assertTrue(
            any({"Araç", "Ülke"}.issubset(set(frame.value.columns)) for frame in app.dataframe)
        )
        self.assertIn("playlist_otomobil_mpg", app.session_state)
        self.assertIn("playlist_otomobil_horsepower", app.session_state)

    def test_csv_upload_controls_are_inside_the_upload_expander(self):
        app = AppTest.from_file(self.app_path, default_timeout=30)
        app.session_state["active_dataset"] = "muzik"
        app.run()

        upload_expander = next(expander for expander in app.expander if "Kendi CSV" in expander.label)
        self.assertEqual(len(upload_expander.children), 2)

        reset_button = next(button for button in app.button if button.key == "reset_upload")
        reset_button.click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["csv_upload_generation"], 1)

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
        self.assertTrue(any("Özellik istatistikleri" in expander.label for expander in app.expander))

    def test_music_energy_slider_changes_mood_prediction(self):
        app = AppTest.from_file(self.app_path, default_timeout=60)
        app.session_state["active_dataset"] = "muzik"
        app.run()

        energy_range = du.load_real_dataset("muzik")["energy"]
        low_energy = next(slider for slider in app.slider if slider.label == "Enerji" and slider.key is None)
        low_energy.set_value(float(energy_range.min())).run()
        low_prediction = next(element.value for element in app.success if "Tahmin" in str(element.value))

        high_energy = next(slider for slider in app.slider if slider.label == "Enerji" and slider.key is None)
        high_energy.set_value(float(energy_range.max())).run()
        high_prediction = next(element.value for element in app.success if "Tahmin" in str(element.value))

        self.assertFalse(app.exception)
        self.assertNotEqual(low_prediction, high_prediction)

    def test_selecting_another_dataset_from_landing_updates_sidebar_selection(self):
        app = AppTest.from_file(self.app_path, default_timeout=30).run()
        first_spec, second_spec = datasets.DATASET_CATALOG[:2]

        first_button = next(button for button in app.button if button.key == f"open_dataset_{first_spec.id}")
        first_button.click().run()
        self.assertEqual(app.session_state["active_dataset"], first_spec.id)

        back_button = next(button for button in app.button if button.key == "back_to_dataset_landing")
        back_button.click().run()
        second_button = next(button for button in app.button if button.key == f"open_dataset_{second_spec.id}")
        second_button.click().run()

        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["active_dataset"], second_spec.id)
        self.assertEqual(app.session_state["dataset_switcher"], second_spec.id)

    def test_all_dataset_switches_open_without_exception(self):
        for spec in datasets.DATASET_CATALOG:
            with self.subTest(dataset=spec.id):
                app = AppTest.from_file(self.app_path, default_timeout=30).run()
                app.session_state["active_dataset"] = spec.id
                app.run()
                self.assertFalse(app.exception)
                if spec.id != "muzik":
                    prediction_messages = " ".join(str(element.value) for element in app.success)
                    self.assertIn(f"{spec.item_name} kümesi", prediction_messages)
                    self.assertNotIn("Ruh hâli", prediction_messages)
                    self.assertTrue(
                        any(
                            {spec.item_name, spec.group_name}.issubset(set(frame.value.columns))
                            for frame in app.dataframe
                        )
                    )


if __name__ == "__main__":
    unittest.main()
