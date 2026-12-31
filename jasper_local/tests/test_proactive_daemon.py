import tempfile
import unittest
from pathlib import Path

from config import JasperConfig
from core.events import EventBus
from core.memory import JasperMemory
from daemon.proactive import ProactiveDaemon


class ProactiveDaemonTests(unittest.TestCase):
    def test_hysteresis_cooldown_reminders_and_log_watcher(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            logs = ws / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            log_file = logs / "build.log"
            log_file.write_text("build started\n", encoding="utf-8")

            cfg = JasperConfig(
                db_path=root / "m.db",
                workspace_dir=ws,
                cpu_warn_pct=80.0,
                ram_warn_pct=85.0,
                disk_warn_pct=90.0,
                alert_cooldown_sec=300,
            )
            mem = JasperMemory(cfg.db_path)
            bus = EventBus()
            events = []
            bus.subscribe(lambda ev: events.append(ev))

            def high_ram():
                return {
                    "cpu": {"usagePercent": 10.0},
                    "memory": {"usagePercent": 92.0},
                    "disk": {"usagePercent": 50.0},
                }

            daemon = ProactiveDaemon(cfg, mem, bus, telemetry_fn=high_ram)
            try:
                # 1ra muestra alta: solo prepara histéresis, inicializa offset de log
                self.assertEqual(len(daemon.run_once(now_mono=10.0)), 0)

                # 2da muestra consecutiva alta: emite alerta RAM
                alerts_2 = daemon.run_once(now_mono=20.0)
                self.assertEqual(len(alerts_2), 1)
                self.assertEqual(alerts_2[0]["metric_key"], "ram")

                # 3ra muestra dentro del cooldown: no duplica alerta
                self.assertEqual(len(daemon.run_once(now_mono=30.0)), 0)

                # Nuevo error en build.log + recordatorio vencido
                with log_file.open("a", encoding="utf-8") as fh:
                    fh.write("error: expected ';' after class\n")
                mem.crear_recordatorio("Revisar compilación", "2020-01-01T00:00:00+00:00")

                alerts_4 = daemon.run_once(now_mono=40.0)
                sources = {a["source"] for a in alerts_4}
                self.assertIn("log_watcher", sources)
                self.assertIn("reminder", sources)
                self.assertTrue(any(ev.type == "reminder_due" for ev in events))
            finally:
                mem.cerrar()


if __name__ == "__main__":
    unittest.main()
