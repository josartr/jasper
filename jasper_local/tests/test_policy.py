import unittest

from core.policy import PolicyEngine, RiskLevel


class PolicyTests(unittest.TestCase):
    def test_async_confirmation_approve_and_session_guard(self) -> None:
        audits = []
        engine = PolicyEngine(audit_callback=lambda **kw: audits.append(kw))
        executed = []

        allowed, msg, req = engine.require_confirmation(
            session_id="sess-1",
            tool_name="gestionar_archivo",
            action_label="Eliminar temp/a.py",
            target_path="temp/a.py",
            risk_summary="Borrado permanente",
            risk_enum=RiskLevel.DESTRUCTIVE,
            args={"accion": "eliminar", "ruta": "temp/a.py"},
            execute_fn=lambda: (executed.append(True), "Eliminado")[1],
        )
        self.assertFalse(allowed)
        self.assertIsNotNone(req)
        self.assertIn("bloqueado_por_protocolo_de_seguridad", msg)
        self.assertEqual(req.riskLevel, "alto")

        # Otra sesión no puede confirmar el token
        with self.assertRaises(ValueError):
            engine.resolve_confirmation(req.token, "sess-other", True)

        # Sesión correcta aprueba
        res = engine.resolve_confirmation(req.token, "sess-1", True)
        self.assertEqual(res["status"], "confirmed")
        self.assertEqual(len(executed), 1)
        self.assertEqual(audits[-1]["status"], "confirmed")

        # Reusar el token falla
        with self.assertRaises(ValueError):
            engine.resolve_confirmation(req.token, "sess-1", True)

    def test_interactive_confirmer_cancel(self) -> None:
        engine = PolicyEngine(interactive_confirmer=lambda _req: False)
        allowed, msg, req = engine.require_confirmation(
            session_id="s1",
            tool_name="gestionar_archivo",
            action_label="Eliminar x.py",
            target_path="x.py",
            risk_summary="Riesgo",
            risk_enum=RiskLevel.DESTRUCTIVE,
            args={},
            execute_fn=lambda: "NO DEBE EJECUTARSE",
        )
        self.assertFalse(allowed)
        self.assertEqual(req.status, "cancelled")
        self.assertIn("cancelada", msg.lower())


if __name__ == "__main__":
    unittest.main()
