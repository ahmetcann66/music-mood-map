import re
import unittest
import warnings

import numpy as np
from streamlit.material_icon_names import ALL_MATERIAL_ICONS

import classification as cf
import datasets
from config import MAIN_TABS


class ClassificationSafetyTests(unittest.TestCase):
    def test_pca_curve_caps_components_for_few_samples(self):
        rng = np.random.default_rng(7)
        # 14 satır, 15 özellik: min(n_samples, n_features) sınırı aşılmamalı.
        X = rng.normal(size=(14, 15))
        y = np.array([0] * 10 + [1] * 2 + [2] * 2)
        curve = cf.pca_components_curve(X, y, test_size=0.2)
        self.assertGreater(len(curve), 0)
        self.assertLessEqual(len(curve), min(X.shape[1], len(y)))
        self.assertTrue(np.isfinite(curve["doğruluk"]).all())
        self.assertTrue(np.isfinite(curve["açıklanan_varyans"]).all())

    def test_grid_search_handles_tiny_classes_without_user_warnings(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(24, 5))
        y = np.array([0] * 20 + [1] * 2 + [2] * 2)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            result = cf.run_grid_search(X[:20], y[:20], X[20:], y[20:])
        for phase in ("before", "after"):
            self.assertIn("cv", result[phase])
            self.assertIn("test", result[phase])
            self.assertTrue(np.isfinite(result[phase]["cv"]))
            self.assertTrue(np.isfinite(result[phase]["test"]))

    def test_all_ui_icons_exist_in_streamlit_whitelist(self):
        for tab_label in MAIN_TABS:
            for match in re.findall(r":material/([a-z0-9_]+):", tab_label):
                self.assertIn(match, ALL_MATERIAL_ICONS, f"Geçersiz sekme ikonu: {match}")

        with open("app.py", encoding="utf-8") as fh:
            app_source = fh.read()
        mapping_block = app_source.split("DATASET_MATERIAL_ICONS = {", 1)[1].split("}", 1)[0]
        icon_names = re.findall(r':\s*"([a-z0-9_]+)"', mapping_block)
        self.assertGreaterEqual(len(icon_names), len(datasets.DATASET_CATALOG))
        for icon_name in icon_names:
            self.assertIn(icon_name, ALL_MATERIAL_ICONS)

        for filename in ("app.py", "extras.py", "config.py"):
            with open(filename, encoding="utf-8") as fh:
                source = fh.read()
            shortcodes = set(re.findall(r":material/([a-z0-9_]+):", source))
            self.assertTrue(shortcodes, f"{filename} içinde Material ikonu bulunamadı")
            for name in shortcodes:
                self.assertIn(name, ALL_MATERIAL_ICONS, f"{filename}: geçersiz ikon {name}")


if __name__ == "__main__":
    unittest.main()
