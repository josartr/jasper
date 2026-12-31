import tempfile
import unittest
from pathlib import Path

from core.memory import JasperMemory


class MemoryTests(unittest.TestCase):
    def test_sessions_messages_and_orphan_tool_prevention(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem = JasperMemory(Path(tmp) / "test.db")
            try:
                mem.crear_sesion("s1", "Ingeniería")
                mem.guardar_mensaje("s1", "user", "Revisa")
                mem.guardar_mensaje("s1", "assistant", "", tool_calls=[{"function": {"name": "estado_sistema", "arguments": {}}}])
                mem.guardar_mensaje("s1", "tool", "CPU 10%", tool_name="estado_sistema")
                mem.guardar_mensaje("s1", "assistant", "Todo nominal.")

                # Al pedir solo 2 mensajes, no debe empezar con role='tool'
                hist = mem.cargar_historial("s1", limite=2)
                self.assertEqual(hist[0]["role"], "assistant")
                self.assertEqual(len(hist), 1)

                mem.actualizar_resumen_sesion("s1", "Resumen previo")
                self.assertEqual(mem.obtener_sesion("s1")["summary"], "Resumen previo")

                mem.limpiar_sesion("s1")
                self.assertEqual(mem.contar_mensajes("s1"), 0)
            finally:
                mem.cerrar()

    def test_hybrid_semantic_facts_fts_and_embeddings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem = JasperMemory(Path(tmp) / "test.db")
            try:
                mem.guardar_hecho("Entreno QLoRA en Google Colab T4", category="entorno", key="colab", embedding=[1.0, 0.0, 0.0])
                mem.guardar_hecho("Prefiero café negro", category="personal", key="cafe", embedding=[0.0, 1.0, 0.0])

                # Búsqueda léxica FTS5
                res_fts = mem.buscar_hechos("Colab")
                self.assertTrue(any("Colab" in r["content"] for r in res_fts))

                # Búsqueda por embedding (paráfrasis sin coincidencia exacta de palabra)
                res_emb = mem.buscar_hechos("entrenamiento remoto", query_embedding=[0.95, 0.05, 0.0])
                self.assertEqual(res_emb[0]["key"], "colab")

                # Upsert por categoría+clave
                updated = mem.guardar_hecho("Entreno QLoRA en Colab L4", category="entorno", key="colab")
                self.assertIn("L4", updated["content"])
                self.assertEqual(len(mem.listar_hechos(category="entorno")), 1)
            finally:
                mem.cerrar()

    def test_audit_reminders_and_alerts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem = JasperMemory(Path(tmp) / "test.db")
            try:
                mem.registrar_auditoria("s1", "estado_sistema", "executed", "{}", "ok", 12, "read_only")
                entries = mem.listar_auditoria(status="executed")
                self.assertEqual(len(entries), 1)
                self.assertEqual(entries[0]["toolName"], "estado_sistema")

                rem = mem.crear_recordatorio("Compilar", "2020-01-01T00:00:00+00:00", "dataset")
                due = mem.obtener_recordatorios_vencidos("2026-01-01T00:00:00+00:00")
                self.assertEqual(len(due), 1)
                self.assertEqual(due[0]["id"], rem["id"])
                # Ya notificado: no debe repetirse
                self.assertEqual(len(mem.obtener_recordatorios_vencidos("2026-01-01T00:00:00+00:00")), 0)
                self.assertTrue(mem.completar_recordatorio(rem["id"]))

                alert = mem.registrar_alerta("telemetry", "warning", "RAM elevada", "ram")
                self.assertEqual(len(mem.listar_alertas(only_unacked=True)), 1)
                self.assertTrue(mem.reconocer_alerta(alert["id"]))
                self.assertEqual(len(mem.listar_alertas(only_unacked=True)), 0)
            finally:
                mem.cerrar()


if __name__ == "__main__":
    unittest.main()
