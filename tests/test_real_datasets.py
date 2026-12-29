import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import clustering as cl
import data_utils as du
import datasets
import plots


class RealDatasetTests(unittest.TestCase):
    def test_all_dataset_catalog_entries_load_real_files(self):
        self.assertEqual(len(datasets.DATASET_CATALOG), 11)
        for spec in datasets.DATASET_CATALOG:
            with self.subTest(dataset=spec.id):
                real_path = Path(du.DATA_DIR) / "real" / spec.real_file
                self.assertTrue(real_path.exists(), real_path)
                df, source, is_demo, labels, target, title = du.load_dataset(spec.id)
                self.assertFalse(is_demo)
                self.assertGreater(len(df), 9)
                self.assertTrue(source)
                self.assertTrue(labels)
                self.assertTrue(target)
                self.assertTrue(title)

    def test_uci_wine_quality_dataset_is_loaded_with_quality_target(self):
        df, source, is_demo, labels, target, title = du.load_dataset("sarap")

        self.assertFalse(is_demo)
        self.assertEqual(len(df), 1599)
        self.assertTrue(source.startswith("UCI Wine Quality"))
        self.assertEqual(target, ("alcohol", "quality"))
        self.assertIn("quality", df.columns)
        self.assertTrue(np.isfinite(df[list(datasets.get_spec("sarap").features)].to_numpy()).all())
        self.assertEqual((df["quality"].min(), df["quality"].max()), (3, 8))
        self.assertTrue(title)

    def test_automobile_map_target_marker_uses_vehicle_label(self):
        frame = pd.DataFrame({"track_name": ["Test vehicle"], "artists": ["USA"]})
        figure = plots.scatter_map(
            frame,
            np.array([[0.0, 0.0]]),
            np.array([0]),
            "K-means",
            target_xy=(1.0, 1.0),
            target_label="Yeni araç tahmini",
            item_name="Araç",
            group_name="Ülke",
        )

        marker = figure.data[-1]
        self.assertEqual(marker.name, "Yeni araç tahmini")
        self.assertIn("Yeni araç tahmini", marker.hovertemplate)

    def test_music_mood_names_are_scale_independent(self):
        frame = pd.DataFrame({
            "energy": [80, 75, 20, 25],
            "valence": [80, 70, 20, 25],
            "acousticness": [20, 25, 80, 75],
            "tempo": [100, 120, 100, 120],
        })
        labels = np.array([0, 0, 1, 1])
        features = list(frame.columns)
        percentage_names = cl.suggest_mood_names(labels, frame, features)

        normalized_frame = frame.copy()
        normalized_frame[["energy", "valence", "acousticness"]] /= 100
        normalized_names = cl.suggest_mood_names(labels, normalized_frame, features)

        self.assertEqual(percentage_names, normalized_names)

    def test_every_dataset_runs_kmeans_pipeline(self):
        for spec in datasets.DATASET_CATALOG:
            with self.subTest(dataset=spec.id):
                df, _, _, _, _, _ = du.load_dataset(spec.id)
                clean, _, _ = du.clean_data(df, list(spec.features))
                self.assertGreaterEqual(len(clean), 10)
                X = du.scale_features(clean, tuple(spec.features))
                self.assertEqual(X.shape[1], len(spec.features))
                result = cl.run_kmeans(X, 5)
                self.assertGreaterEqual(result["n_clusters"], 2)
                self.assertEqual(len(result["labels"]), len(clean))
                self.assertTrue(np.isfinite(X).all())

    def test_dbscan_suggestion_is_valid(self):
        for spec in datasets.DATASET_CATALOG:
            with self.subTest(dataset=spec.id):
                df, _, _, _, _, _ = du.load_dataset(spec.id)
                clean, _, _ = du.clean_data(df, list(spec.features))
                X = du.scale_features(clean, tuple(spec.features))
                suggestion = cl.suggest_dbscan_params(X, 8)
                self.assertGreaterEqual(suggestion["eps"], 0.05)
                self.assertGreaterEqual(suggestion["min_samples"], 2)
                result = cl.run_dbscan(
                    X,
                    eps=suggestion["eps"],
                    min_samples=suggestion["min_samples"],
                )
                self.assertGreaterEqual(result["n_clusters"], 0)
                self.assertEqual(len(result["labels"]), len(clean))

    def test_source_metadata_is_present_and_not_placeholder(self):
        for spec in datasets.DATASET_CATALOG:
            with self.subTest(dataset=spec.id):
                self.assertTrue(spec.source_name)
                self.assertTrue(spec.source_url.startswith("https://"))
                self.assertTrue(spec.source_license)
                self.assertTrue(spec.real_file)


if __name__ == "__main__":
    unittest.main()
