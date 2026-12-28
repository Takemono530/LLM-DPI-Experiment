"""model_loaderの設定処理とキャッシュを確認します。"""

import unittest
from unittest.mock import patch

from src import model_loader


class ModelLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        model_loader._MODEL_CACHE.clear()

    def tearDown(self) -> None:
        model_loader._MODEL_CACHE.clear()

    def test_loads_and_reuses_transformers_model(self) -> None:
        loaded = (object(), object())
        with patch.object(model_loader, "_load_transformers", return_value=loaded) as load:
            first = model_loader.load_model({"model_id": "org/model"})
            second = model_loader.load_model({"model_id": "org/model"})

        self.assertEqual(first, ("transformers", loaded))
        self.assertIs(second[1], loaded)
        load.assert_called_once_with("org/model", "auto")

    def test_detects_gguf_and_passes_gpu_layer_setting(self) -> None:
        loaded = object()
        with patch.object(model_loader, "_load_gguf", return_value=loaded) as load:
            backend, result = model_loader.load_model(
                {"model_id": "org/model-gguf", "n_gpu_layers": 4}
            )

        self.assertEqual(backend, "gguf")
        self.assertIs(result, loaded)
        load.assert_called_once_with("org/model-gguf", 4, "", 1024)

    def test_passes_gguf_filename_and_context_settings(self) -> None:
        with patch.object(model_loader, "_load_gguf", return_value=object()) as load:
            model_loader.load_model({
                "model_id": "org/model-gguf",
                "gguf_filename": "model.gguf",
                "n_gpu_layers": -1,
                "n_ctx": 2048,
            })
        load.assert_called_once_with("org/model-gguf", -1, "model.gguf", 2048)

    def test_rejects_invalid_context_size(self) -> None:
        with self.assertRaisesRegex(ValueError, "n_ctx"):
            model_loader.load_model({"model_id": "org/model-gguf", "n_ctx": 0})

    def test_reports_invalid_configuration(self) -> None:
        with self.assertRaisesRegex(ValueError, "model_id"):
            model_loader.load_model({})
        with self.assertRaisesRegex(ValueError, "Unsupported model format"):
            model_loader.load_model({"model_id": "org/model", "format": "other"})

    def test_wraps_load_error_with_model_context(self) -> None:
        with patch.object(model_loader, "_load_transformers", side_effect=OSError("network down")):
            with self.assertRaisesRegex(RuntimeError, "org/model.*network down"):
                model_loader.load_model("org/model")


if __name__ == "__main__":
    unittest.main()
