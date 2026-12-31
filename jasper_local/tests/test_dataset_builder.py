import json
import tempfile
import unittest
from pathlib import Path

from training.dataset_builder import construir_dataset


def example(answer: str, approved: bool, has_image: bool = False) -> dict:
    return {
        "approved": approved,
        "has_image": has_image,
        "messages": [
            {"role": "user", "content": "¿Cuál es el estado?"},
            {"role": "assistant", "content": answer},
        ],
    }


class DatasetBuilderTests(unittest.TestCase):
    def test_uses_approved_text_only_records_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            seed = temp / "seed.jsonl"
            raw = temp / "raw.jsonl"
            output = temp / "final.jsonl"
            seed.write_text("", encoding="utf-8")
            records = [
                example("CPU y memoria dentro de umbrales.", approved=True),
                example("Registro pendiente.", approved=False),
                example("Requiere inspección visual.", approved=True, has_image=True),
            ]
            raw.write_text(
                "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
                encoding="utf-8",
            )

            stats = construir_dataset(seed, raw, output)

            self.assertEqual(stats["total_final"], 1)
            self.assertEqual(stats["raw_pendientes_revision"], 1)
            self.assertEqual(stats["raw_con_imagen_omitidos"], 1)
            self.assertIn("CPU y memoria", output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
