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

    def test_v5_long_term_memory_pinned_ttl_dedup_episodes_and_upcoming(self) -> None:
        from datetime import datetime, timedelta, timezone

        with tempfile.TemporaryDirectory() as tmp:
            mem = JasperMemory(Path(tmp) / "v5.db")
            try:
                # 1. Pinned facts
                p = mem.guardar_hecho("Arturo usa Windows 11 con 24 GB RAM", category="perfil", key="pc", pinned=True)
                self.assertEqual(len(mem.listar_hechos_fijados()), 1)
                self.assertEqual(mem.listar_hechos_fijados()[0]["id"], p["id"])
                self.assertTrue(mem.fijar_hecho(p["id"], False))
                self.assertEqual(len(mem.listar_hechos_fijados()), 0)

                # 2. Expiración TTL
                past = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
                future = (datetime.now(timezone.utc) + timedelta(days=2)).isoformat()
                mem.guardar_hecho("Dato temporal expirado viaje madrid", category="agenda", expires_at=past)
                mem.guardar_hecho("Dato temporal vigente viaje lisboa", category="agenda", expires_at=future)
                res_exp = mem.buscar_hechos("viaje")
                contents_exp = " ".join(r["content"] for r in res_exp)
                self.assertNotIn("madrid", contents_exp.lower())
                self.assertIn("lisboa", contents_exp.lower())

                # 3. Stopwords no contaminan búsqueda + access_count se incrementa
                r1 = mem.buscar_hechos("de la que mi lisboa")
                self.assertEqual(len(r1), 1)
                self.assertEqual(r1[0]["access_count"], 2)  # tocado en ambas búsquedas

                # 4. Deduplicación / superseded_by en misma categoría sin clave
                mem.guardar_hecho("Mi servidor local corre llama cpp puerto ocho", category="hardware")
                newer = mem.guardar_hecho("Mi servidor local corre llama cpp puerto nueve", category="hardware")
                active_hw = mem.listar_hechos(category="hardware")
                self.assertEqual(len(active_hw), 1)
                self.assertEqual(active_hw[0]["id"], newer["id"])
                all_hw = mem.listar_hechos(category="hardware", include_superseded=True)
                self.assertEqual(len(all_hw), 2)

                # 5. Episodios indexados con episodes_fts (solo completed)
                mem.guardar_episodio("s1", "Reparar build Vite esbuild", "Alineado peer dependency esbuild en package.json", outcome="completed", tags=["npm", "vite"])
                mem.guardar_episodio("s2", "Fallo build Vite", "Error sin resolver", outcome="partial_error", tags=["vite"])
                eps = mem.buscar_episodios("como arregle el build de Vite")
                self.assertEqual(len(eps), 1)
                self.assertIn("esbuild", eps[0]["summary"])

                # 6. Pendientes inminentes (recordatorio <=2h + tarea alta)
                soon = (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat()
                mem.crear_recordatorio("Llamar técnico", soon)
                mem.crear_tarea("Pagar luz", list_name="hogar", priority="alta")
                upcoming = mem.obtener_pendientes_inminentes(hours=2)
                self.assertTrue(any("Llamar técnico" in u for u in upcoming))
                self.assertTrue(any("Pagar luz" in u for u in upcoming))
            finally:
                mem.cerrar()


if __name__ == "__main__":
    unittest.main()
