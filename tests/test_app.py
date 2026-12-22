import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from app import find_artifacts, organism_info, prepare_image, prediction_rows


class TestAgroPest(unittest.TestCase):
    def test_preprocessing(self):
        buffer = io.BytesIO()
        Image.new("RGB", (18, 12), (255, 120, 0)).save(buffer, format="PNG")
        preview, batch = prepare_image(buffer.getvalue())
        self.assertEqual(preview.mode, "RGB")
        self.assertEqual(batch.shape, (1, 224, 224, 3))
        self.assertEqual(batch.dtype, np.float32)
        np.testing.assert_array_equal(batch[0, 0, 0], [255, 120, 0])

    def test_bad_image_rejected(self):
        with self.assertRaises(ValueError): prepare_image(b"not an image")

    def test_dataset_spelling(self):
        self.assertEqual(organism_info("catterpillar")[0], "Ulat")
        self.assertEqual(organism_info("bees")[0], "Lebah")

    def test_prediction_order(self):
        ranked = prediction_rows([.05, .8, .15], ["ants", "bees", "beetle"])
        self.assertEqual([row["label"] for row in ranked], ["bees", "beetle", "ants"])
        self.assertEqual(ranked[0]["name"], "Lebah")

    def test_bad_probabilities(self):
        for bad in ([.5, .5], [.2, .2, .2], [np.nan, .5, .5], [1.1, -.1, 0]):
            with self.subTest(bad=bad), self.assertRaises(ValueError): prediction_rows(bad, ["a", "b", "c"])

    def test_artifact_paths_and_label_matching(self):
        labels = ["ants", "bees", "beetle"]
        metadata = {"run_id": "sample", "class_names": labels, "num_classes": 3,
                    "input_shape": [224,224,3], "input_range": [0,255], "preprocessing": "embedded_per_model"}
        for nested in (False, True):
            with self.subTest(nested=nested), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                models = root/"models"/"sample" if nested else root/"models"
                results = root/"results"/"sample" if nested else root/"results"
                models.mkdir(parents=True); results.mkdir(parents=True)
                (models/"model_metadata.json").write_text(json.dumps(metadata))
                (models/"class_names.json").write_text(json.dumps(labels))
                actual_models, actual_results, _, actual_labels = find_artifacts(root)
                self.assertEqual((actual_models, actual_results, actual_labels), (models, results, labels))
                (models/"class_names.json").write_text(json.dumps(labels[::-1]))
                with self.assertRaises(ValueError): find_artifacts(root)


if __name__ == "__main__": unittest.main()
