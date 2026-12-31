import unittest

from modules.vision import map_normalized_coords
from modules.voice import clean_text_for_tts, split_complete_sentences


class VoiceAndVisionTests(unittest.TestCase):
    def test_normalized_coord_mapping(self) -> None:
        self.assertEqual(map_normalized_coords(0, 0, 1920, 1080), (0, 0))
        self.assertEqual(map_normalized_coords(1000, 1000, 1920, 1080), (1919, 1079))
        px, py = map_normalized_coords(500, 500, 1920, 1080)
        self.assertIn(px, (959, 960))
        self.assertIn(py, (539, 540))
        # Clamp fuera de rango
        self.assertEqual(map_normalized_coords(-50, 1500, 1280, 720), (0, 719))

    def test_sentence_splitting_and_tts_cleaning(self) -> None:
        ready, rem = split_complete_sentences("Sistemas en línea. CPU nominal. Analizando")
        self.assertEqual(ready, ["Sistemas en línea.", "CPU nominal."])
        self.assertEqual(rem, "Analizando")

        cleaned = clean_text_for_tts("## Título\n```python\nprint(1)\n```\nVer [docs](https://local).")
        self.assertNotIn("print(1)", cleaned)
        self.assertIn("Código disponible en consola", cleaned)
        self.assertIn("Ver docs.", cleaned)


if __name__ == "__main__":
    unittest.main()
