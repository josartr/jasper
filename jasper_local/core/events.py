"""EventBus thread-safe para streaming de turnos y alertas proactivas."""
from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable


@dataclass
class AgentEvent:
    """Evento emitido por JasperBrain, PolicyEngine o ProactiveDaemon."""

    type: str
    session_id: str = "global"
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "session_id": self.session_id,
            "payload": self.payload,
            "timestamp": self.timestamp,
        }


EventCallback = Callable[[AgentEvent], None]


class EventBus:
    """Bus de eventos seguro entre hilos con soporte para suscriptores síncronos y asyncio."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sync_subscribers: list[EventCallback] = []
        self._async_subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[AgentEvent]]] = []

    def subscribe(self, callback: EventCallback) -> Callable[[], None]:
        """Registra un callback síncrono y devuelve una función para desuscribirse."""
        with self._lock:
            self._sync_subscribers.append(callback)

        def _unsubscribe() -> None:
            with self._lock:
                if callback in self._sync_subscribers:
                    self._sync_subscribers.remove(callback)

        return _unsubscribe

    def subscribe_async(
        self, loop: asyncio.AbstractEventLoop, maxsize: int = 256
    ) -> tuple[asyncio.Queue[AgentEvent], Callable[[], None]]:
        """Registra una cola asyncio para recibir eventos desde cualquier hilo."""
        queue: asyncio.Queue[AgentEvent] = asyncio.Queue(maxsize=maxsize)
        entry = (loop, queue)
        with self._lock:
            self._async_subscribers.append(entry)

        def _unsubscribe() -> None:
            with self._lock:
                if entry in self._async_subscribers:
                    self._async_subscribers.remove(entry)

        return queue, _unsubscribe

    def publish(self, event: AgentEvent) -> None:
        """Publica un evento a todos los suscriptores sin bloquear el hilo emisor."""
        with self._lock:
            sync_subs = list(self._sync_subscribers)
            async_subs = list(self._async_subscribers)

        for callback in sync_subs:
            try:
                callback(event)
            except Exception:
                # Ningún suscriptor defectuoso debe tumbar el bus.
                pass

        for loop, queue in async_subs:
            if loop.is_closed():
                continue

            def _enqueue(q: asyncio.Queue[AgentEvent] = queue, ev: AgentEvent = event) -> None:
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(ev)
                except asyncio.QueueFull:
                    pass

            try:
                loop.call_soon_threadsafe(_enqueue)
            except RuntimeError:
                pass
