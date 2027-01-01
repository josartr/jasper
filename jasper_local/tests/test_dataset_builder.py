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

    def test_filters_unresolved_tool_errors_and_ingests_verified_episodes_unapproved(self) -> None:
        from core.memory import JasperMemory
        from training.dataset_builder import ingestar_episodios_como_candidatos

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            db_path = temp / "mem.db"
            raw = temp / "raw.jsonl"
            seed = temp / "seed.jsonl"
            output = temp / "final.jsonl"
            seed.write_text(
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": "¿Cómo estás?"},
                            {"role": "assistant", "content": "En línea."},
                        ]
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            mem = JasperMemory(db_path)
            try:
                # Episodio exitoso verificado -> debe importarse con approved=False
                mem.guardar_mensaje("s_ok", "user", "Revisa estado y lista archivos")
                mem.guardar_mensaje(
                    "s_ok",
                    "assistant",
                    "",
                    tool_calls=[
                        {"type": "function", "function": {"name": "estado_sistema", "arguments": {}}},
                    ],
                )
                mem.guardar_mensaje("s_ok", "tool", '{"cpu": 10}', tool_name="estado_sistema")
                mem.guardar_mensaje("s_ok", "assistant", "CPU al 10%.")
                mem.guardar_episodio("s_ok", "Check", "OK", outcome="completed", tags=["estado_sistema"])

                # Episodio con error parcial -> NO debe importarse
                mem.guardar_mensaje("s_err", "user", "Falla")
                mem.guardar_mensaje(
                    "s_err",
                    "assistant",
                    "",
                    tool_calls=[
                        {"type": "function", "function": {"name": "estado_sistema", "arguments": {}}},
                    ],
                )
                mem.guardar_mensaje("s_err", "tool", "Error ejecutando estado_sistema: boom", tool_name="estado_sistema")
                mem.guardar_mensaje("s_err", "assistant", "No pude leer.")
                mem.guardar_episodio("s_err", "Fail", "ERR", outcome="partial_error", tags=["estado_sistema"])
            finally:
                mem.cerrar()

            ing = ingestar_episodios_como_candidatos(db_path, raw_path=raw)
            self.assertEqual(ing["candidatos_agregados"], 1)
            self.assertEqual(ing["episodios_omitidos"], 1)
            ingested = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertFalse(ingested[0]["approved"])

            # Agregar logs aprobados: uno con error no resuelto, uno recuperado, y 3 tool_calls para probar replay balance
            extra = [
                {
                    "approved": True,
                    "execution_verified": False,
                    "messages": [
                        {"role": "user", "content": "Error no verificado"},
                        {"role": "assistant", "content": "Listo."},
                    ],
                },
                {
                    "approved": True,
                    "messages": [
                        {"role": "user", "content": "Recuperado"},
                        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "gestionar_archivo", "arguments": {"accion": "leer", "ruta": "x"}}}]},
                        {"role": "tool", "tool_name": "gestionar_archivo", "content": "Error ejecutando gestionar_archivo: no existe"},
                        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "gestionar_archivo", "arguments": {"accion": "listar", "ruta": ""}}}]},
                        {"role": "tool", "tool_name": "gestionar_archivo", "content": '{"archivos": ["a.py"]}'},
                        {"role": "assistant", "content": "Encontrado a.py."},
                    ],
                },
                {
                    "approved": True,
                    "messages": [
                        {"role": "user", "content": "Tool extra 1"},
                        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "estado_sistema", "arguments": {}}}]},
                        {"role": "tool", "tool_name": "estado_sistema", "content": '{"cpu": 11}'},
                        {"role": "assistant", "content": "OK 1."},
                    ],
                },
                {
                    "approved": True,
                    "messages": [
                        {"role": "user", "content": "Tool extra 2"},
                        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "estado_sistema", "arguments": {}}}]},
                        {"role": "tool", "tool_name": "estado_sistema", "content": '{"cpu": 12}'},
                        {"role": "assistant", "content": "OK 2."},
                    ],
                },
                {
                    "approved": True,
                    "messages": [
                        {"role": "user", "content": "Tool extra 3"},
                        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "estado_sistema", "arguments": {}}}]},
                        {"role": "tool", "tool_name": "estado_sistema", "content": '{"cpu": 13}'},
                        {"role": "assistant", "content": "OK 3."},
                    ],
                },
            ]
            with raw.open("a", encoding="utf-8") as fh:
                for rec in extra:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

            # Con 1 seed sin tool_calls y min_replay_ratio=0.30 -> máximo 2 tool_calls en total
            stats = construir_dataset(seed_path=seed, raw_path=raw, output_path=output, min_replay_ratio=0.30)
            self.assertEqual(stats["raw_pendientes_revision"], 1)  # el episodio ingresado sigue sin aprobar
            self.assertEqual(stats["raw_descartados_error_tool"], 1)
            self.assertGreaterEqual(stats["replay_ratio"], 0.30)
            self.assertEqual(stats["raw_omitidos_balance_replay"], 2)


if __name__ == "__main__":
    unittest.main()
