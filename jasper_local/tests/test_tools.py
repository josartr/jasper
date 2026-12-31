import tempfile
import unittest
from pathlib import Path

from config import JasperConfig
from core.policy import PolicyEngine
from tools import ToolContext, build_default_registry
from tools.workspace_tools import analyze_syntax_report, resolve_workspace_path


class ToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name) / "workspace"
        self.cfg = JasperConfig(workspace_dir=self.ws, db_path=Path(self._tmp.name) / "m.db")
        self.policy = PolicyEngine()
        self.registry = build_default_registry(self.ws)
        self.ctx = ToolContext(session_id="t1", policy=self.policy, config=self.cfg)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_path_traversal_and_symlink_blocked(self) -> None:
        with self.assertRaises(ValueError):
            resolve_workspace_path(self.ws, "../../etc/passwd")

        outside = Path(self._tmp.name) / "secret.txt"
        outside.write_text("SECRET", encoding="utf-8")
        link = self.ws / "escape.txt"
        link.symlink_to(outside)
        with self.assertRaises(ValueError):
            resolve_workspace_path(self.ws, "escape.txt")

    def test_syntax_analysis_detects_cpp_and_python_errors(self) -> None:
        cpp_report = analyze_syntax_report(self.ws, rel_path="src/pipeline.cpp")
        self.assertGreaterEqual(len(cpp_report["issues"]), 1)

        py_report = analyze_syntax_report(self.ws, rel_path="scripts/monitor.py")
        self.assertEqual(len(py_report["issues"]), 0)

    def test_search_and_patch_with_confirmation(self) -> None:
        search = self.registry.get("buscar_en_codigo").handler({"patron": "IngestionPipeline"}, self.ctx)
        self.assertIn("pipeline.cpp", search)

        out = self.registry.get("parchear_archivo").handler(
            {
                "ruta": "src/pipeline.cpp",
                "buscar": "  std::vector<TelemetryFrame> buffer_;\n}\n\nint main()",
                "reemplazar": "  std::vector<TelemetryFrame> buffer_;\n};\n\nint main()",
            },
            self.ctx,
        )
        self.assertIn("bloqueado_por_protocolo_de_seguridad", out)
        self.assertIsNotNone(self.ctx.pending_confirmation)

        resolved = self.policy.resolve_confirmation(self.ctx.pending_confirmation.token, "t1", True)
        self.assertEqual(resolved["status"], "confirmed")
        fixed_report = analyze_syntax_report(self.ws, rel_path="src/pipeline.cpp")
        self.assertEqual(len(fixed_report["issues"]), 0)

    def test_delete_preserves_py_when_only_tmp_true(self) -> None:
        self.registry.get("gestionar_archivo").handler(
            {"accion": "eliminar", "ruta": "temp", "solo_tmp": True}, self.ctx
        )
        self.assertIsNotNone(self.ctx.pending_confirmation)
        self.policy.resolve_confirmation(self.ctx.pending_confirmation.token, "t1", True)
        self.assertFalse((self.ws / "temp/cache_dump.tmp").exists())
        self.assertTrue((self.ws / "temp/calibration_draft.py").exists())

    def test_command_runner_blocks_shell_operators_and_unknown_binaries(self) -> None:
        fn = self.registry.get("ejecutar_comando").handler
        self.assertIn("bloqueado", fn({"comando": "ls && whoami"}, self.ctx).lower())
        self.assertIn("lista blanca", fn({"comando": "rm -rf /"}, self.ctx).lower())
        ok = fn({"comando": "whoami"}, self.ctx)
        self.assertIn("Exit code: 0", ok)

    def test_critical_process_blocked(self) -> None:
        res = self.registry.get("cerrar_programa").handler({"nombre_proceso": "svchost.exe"}, self.ctx)
        self.assertIn("bloqueada por protocolo", res.lower())
        res_linux = self.registry.get("cerrar_programa").handler({"nombre_proceso": "systemd"}, self.ctx)
        self.assertIn("bloqueada por protocolo", res_linux.lower())

    def test_python_execution_disabled_by_default(self) -> None:
        res = self.registry.get("ejecutar_python").handler({"ruta_script": "scripts/monitor.py"}, self.ctx)
        self.assertIn("JASPER_ALLOW_PYTHON_EXECUTION=true", res)

    def test_smart_tool_selection_and_compact_schemas(self) -> None:
        import json

        def _names(schemas):
            return {s["function"]["name"] for s in schemas}

        # Consulta genérica -> solo core set (4 herramientas)
        core = self.registry.select_tools_for_query("hola, resumeme este concepto", mode="smart")
        self.assertEqual(
            _names(core),
            {"estado_sistema", "gestionar_archivo", "buscar_memoria", "guardar_memoria"},
        )

        # Categoría git
        git_tools = self.registry.select_tools_for_query("revisa el estado de git y diff", mode="smart")
        self.assertIn("gestionar_git", _names(git_tools))
        self.assertIn("ejecutar_comando", _names(git_tools))

        # Categoría código
        code_tools = self.registry.select_tools_for_query("corrige el bug en pipeline.cpp", mode="smart")
        self.assertIn("parchear_archivo", _names(code_tools))
        self.assertIn("analizar_sintaxis", _names(code_tools))

        # Categoría recordatorios
        rem_tools = self.registry.select_tools_for_query("crea un recordatorio para mañana", mode="smart")
        self.assertIn("gestionar_recordatorio", _names(rem_tools))

        # Visión activada por flag has_image
        vis_tools = self.registry.select_tools_for_query("qué ves aquí", mode="smart", has_image=True)
        self.assertIn("capturar_pantalla", _names(vis_tools))
        self.assertIn("accion_gui", _names(vis_tools))

        # mode='all' devuelve todas y compact=True es estrictamente más pequeño
        full_schemas = self.registry.to_llm_tools(compact=False)
        all_compact = self.registry.select_tools_for_query("cualquier cosa", mode="all", compact=True)
        self.assertEqual(len(all_compact), len(full_schemas))
        self.assertLess(
            len(json.dumps(all_compact, ensure_ascii=False)),
            len(json.dumps(full_schemas, ensure_ascii=False)),
        )

        # Nuevas categorías Bloque 2: red y proyecto/arquitectura
        net_tools = self.registry.select_tools_for_query("qué puertos están abiertos en red", mode="smart")
        self.assertIn("diagnostico_red", _names(net_tools))

        rag_tools = self.registry.select_tools_for_query("en qué archivo está la arquitectura del proyecto", mode="smart")
        self.assertIn("consultar_proyecto", _names(rag_tools))

    def test_relative_reminder_and_validation(self) -> None:
        import json
        from datetime import datetime, timedelta, timezone
        from core.memory import JasperMemory

        mem = JasperMemory(self.cfg.db_path)
        ctx = ToolContext(session_id="rem1", policy=self.policy, memory=mem, config=self.cfg)
        handler = self.registry.get("gestionar_recordatorio").handler
        try:
            before = datetime.now(timezone.utc)
            raw = handler({"accion": "crear", "titulo": "Compilar firmware", "en_minutos": 45}, ctx)
            data = json.loads(raw)
            self.assertTrue(data["creado"])
            due_dt = datetime.fromisoformat(data["recordatorio"]["due_at"])
            delta_min = (due_dt - before).total_seconds() / 60.0
            self.assertGreaterEqual(delta_min, 43.0)
            self.assertLessEqual(delta_min, 47.0)

            bad_min = handler({"accion": "crear", "titulo": "Inválido", "en_minutos": -5}, ctx)
            self.assertIn("en_minutos", bad_min)

            bad_iso = handler({"accion": "crear", "titulo": "Inválido", "fecha_iso": "no-es-fecha"}, ctx)
            self.assertIn("inválido", bad_iso.lower())

            naive_raw = handler({"accion": "crear", "titulo": "UTC", "fecha_iso": "2027-01-15T12:00:00"}, ctx)
            naive_data = json.loads(naive_raw)
            self.assertTrue(naive_data["recordatorio"]["due_at"].endswith("+00:00"))
            self.assertEqual(
                datetime.fromisoformat(naive_data["recordatorio"]["due_at"]),
                datetime(2027, 1, 15, 12, 0, tzinfo=timezone.utc),
            )
            self.assertGreaterEqual(timedelta(minutes=45), timedelta(minutes=1))
        finally:
            mem.cerrar()

    def test_consultar_proyecto_fts5_incremental_and_fallback(self) -> None:
        import json
        from core.memory import JasperMemory

        mem = JasperMemory(self.cfg.db_path)
        ctx = ToolContext(session_id="rag1", policy=self.policy, memory=mem, config=self.cfg)
        handler = self.registry.get("consultar_proyecto").handler
        try:
            res = json.loads(handler({"consulta": "IngestionPipeline"}, ctx))
            self.assertGreaterEqual(res["total"], 1)
            self.assertEqual(res["coincidencias"][0]["path"], "src/pipeline.cpp")

            # Agregar archivo nuevo -> indexación incremental lo detecta automáticamente
            new_file = self.ws / "docs" / "arquitectura.md"
            new_file.parent.mkdir(parents=True, exist_ok=True)
            new_file.write_text("# Arquitectura\nEl bus quantico gestiona telemetria orbital.\n", encoding="utf-8")

            res2 = json.loads(handler({"consulta": "quantico orbital"}, ctx))
            self.assertGreaterEqual(res2["total"], 1)
            self.assertEqual(res2["coincidencias"][0]["path"], "docs/arquitectura.md")

            # Fallback sin JasperMemory
            res_fb = json.loads(handler({"consulta": "Thresholds"}, self.ctx))
            self.assertGreaterEqual(res_fb["total"], 1)
            self.assertEqual(res_fb["coincidencias"][0]["path"], "scripts/monitor.py")
        finally:
            mem.cerrar()

    def test_diagnostico_red_read_only(self) -> None:
        import json

        handler = self.registry.get("diagnostico_red").handler
        raw = handler({"host_dns": "localhost"}, self.ctx)
        data = json.loads(raw)
        self.assertIn("hostname", data)
        self.assertIsInstance(data["local_ips"], list)
        self.assertIn("reachable", data["llm_server"])
        self.assertIsInstance(data["listening_ports"], list)
        self.assertTrue(data["dns_check"]["resolved"])
        self.assertEqual(data["dns_check"]["host"], "localhost")


if __name__ == "__main__":
    unittest.main()
