"""
src/sync/twin_bridge.py
========================
TwinBridge — Synchronisation Layer (Visual ↔ Physical Twin)
-------------------------------------------------------------
Implements:
  1. ID-Mapping      : sensor / physics IDs ↔ visual object names
  2. Real-time Loop  : reads PyBullet positions → updates Gaussian transforms
  3. Observer events : POSITION_CHANGED, INTERACTION_TRIGGER, SYNC_ERROR

Design patterns
---------------
  - Singleton  : only one TwinBridge instance per process
  - Observer   : subscribers notified on sync events via EventBus
  - Strategy   : pluggable transform back-ends (in-memory stub vs. nerfstudio ws)
"""

from __future__ import annotations

import json
import socket
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any, Callable

import numpy as np
from rich.console import Console

console = Console()


# =============================================================================
# Event system (Observer pattern)
# =============================================================================
class SyncEvent(Enum):
    POSITION_CHANGED = auto()
    INTERACTION_TRIGGER = auto()
    SYNC_ERROR = auto()
    LOOP_STARTED = auto()
    LOOP_STOPPED = auto()


EventCallback = Callable[[SyncEvent, dict[str, Any]], None]


class EventBus:
    """Thread-safe publish/subscribe event bus."""

    def __init__(self) -> None:
        self._subscribers: dict[SyncEvent, list[EventCallback]] = {}
        self._lock = threading.Lock()

    def subscribe(self, event: SyncEvent, callback: EventCallback) -> None:
        with self._lock:
            self._subscribers.setdefault(event, []).append(callback)

    def publish(self, event: SyncEvent, payload: dict[str, Any]) -> None:
        with self._lock:
            callbacks = list(self._subscribers.get(event, []))
        for cb in callbacks:
            try:
                cb(event, payload)
            except Exception as exc:  # noqa: BLE001
                console.print(f"[red]EventBus error in callback: {exc}")


# =============================================================================
# Transform back-end strategy
# =============================================================================
class TransformBackend(ABC):
    """Abstract strategy for applying transforms to the visual twin."""

    @abstractmethod
    def apply_transform(
        self, object_id: str, position: np.ndarray, orientation: np.ndarray
    ) -> None:
        """Push a 6-DOF transform to the visual representation."""


class InMemoryTransformBackend(TransformBackend):
    """
    Stores transforms in a dict — useful for testing and as a
    fallback when Nerfstudio viewer is not running.
    """

    def __init__(self) -> None:
        self._transforms: dict[str, dict[str, list]] = {}

    def apply_transform(
        self, object_id: str, position: np.ndarray, orientation: np.ndarray
    ) -> None:
        self._transforms[object_id] = {
            "position": position.tolist(),
            "orientation": orientation.tolist(),
        }

    def dump(self) -> dict[str, dict[str, list]]:
        return dict(self._transforms)


class NerfstudioWebSocketBackend(TransformBackend):
    """
    Sends transform updates to the Nerfstudio viewer via its WebSocket API.
    Connects to ws://localhost:7007 (configurable).
    """

    def __init__(self, host: str = "localhost", port: int = 7007) -> None:
        self.host = host
        self.port = port
        self._ws = None   # websocket.WebSocket — lazy import

    def _ensure_connected(self) -> None:
        try:
            import websocket  # noqa: PLC0415
            if self._ws is None:
                self._ws = websocket.WebSocket()
                self._ws.connect(f"ws://{self.host}:{self.port}")
        except Exception as exc:  # noqa: BLE001
            console.print(f"[yellow]NerfstudioWS: {exc} — using silent mode")
            self._ws = None

    def apply_transform(
        self, object_id: str, position: np.ndarray, orientation: np.ndarray
    ) -> None:
        self._ensure_connected()
        if self._ws is None:
            return
        msg = json.dumps(
            {
                "type": "object_transform",
                "object_id": object_id,
                "position": position.tolist(),
                "orientation": orientation.tolist(),
            }
        )
        try:
            self._ws.send(msg)
        except Exception:  # noqa: BLE001
            self._ws = None


# =============================================================================
# Physics client (TCP → PhysicsServer)
# =============================================================================
class PhysicsClient:
    """Thin TCP client that communicates with PhysicsServer."""

    def __init__(self, host: str = "localhost", port: int = 6006) -> None:
        self.host = host
        self.port = port
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()

    def _connect(self) -> None:
        if self._sock is None:
            self._sock = socket.create_connection((self.host, self.port), timeout=2.0)

    def _send(self, cmd: dict) -> dict:
        with self._lock:
            try:
                self._connect()
                assert self._sock is not None
                self._sock.sendall((json.dumps(cmd) + "\n").encode())
                data = b""
                while b"\n" not in data:
                    chunk = self._sock.recv(4096)
                    if not chunk:
                        break
                    data += chunk
                return json.loads(data.split(b"\n")[0].decode())
            except Exception as exc:  # noqa: BLE001
                self._sock = None
                raise ConnectionError(f"PhysicsClient: {exc}") from exc

    def get_state(self, body_id: int) -> dict:
        return self._send({"cmd": "get_state", "body_id": body_id})

    def move_object(self, body_id: int, position: list[float]) -> dict:
        return self._send({"cmd": "move_object", "body_id": body_id, "position": position})

    def step(self) -> dict:
        return self._send({"cmd": "step"})


# =============================================================================
# ID Map
# =============================================================================
@dataclass
class ObjectMapping:
    """Associates a physics body ID with a visual object name and metadata."""
    object_id: str           # e.g. "chair_01"
    physics_body_id: int     # PyBullet body integer ID
    sensor_ids: list[str] = field(default_factory=list)
    description: str = ""


class IDMapper:
    """
    Registry that maintains bidirectional lookup between physics IDs
    and visual object names.
    """

    def __init__(self) -> None:
        self._by_name: dict[str, ObjectMapping] = {}
        self._by_body: dict[int, ObjectMapping] = {}

    def register(self, mapping: ObjectMapping) -> None:
        self._by_name[mapping.object_id] = mapping
        self._by_body[mapping.physics_body_id] = mapping
        console.print(
            f"[cyan]IDMapper: registered '{mapping.object_id}' ↔ body_id={mapping.physics_body_id}"
        )

    def get_by_name(self, name: str) -> ObjectMapping | None:
        return self._by_name.get(name)

    def get_by_body_id(self, body_id: int) -> ObjectMapping | None:
        return self._by_body.get(body_id)

    def all_mappings(self) -> list[ObjectMapping]:
        return list(self._by_name.values())


# =============================================================================
# TwinBridge — Singleton
# =============================================================================
class TwinBridge:
    """
    Singleton orchestrator that synchronises the physical simulation state
    with the visual Gaussian Splatting representation.

    Usage
    -----
    >>> bridge = TwinBridge.get_instance()
    >>> bridge.register_object(ObjectMapping("chair_01", body_id=1))
    >>> bridge.start_sync_loop(fps=30)
    """

    _instance: TwinBridge | None = None
    _init_lock: threading.Lock = threading.Lock()

    def __new__(cls, *args, **kwargs):  # noqa: ANN204
        with cls._init_lock:
            if cls._instance is None:
                obj = super().__new__(cls)
                cls._instance = obj
        return cls._instance

    @classmethod
    def get_instance(
        cls,
        physics_host: str = "localhost",
        physics_port: int = 6006,
        visual_backend: TransformBackend | None = None,
    ) -> "TwinBridge":
        bridge = cls()
        if not hasattr(bridge, "_initialised"):
            bridge._initialised = True
            bridge._id_mapper = IDMapper()
            bridge._event_bus = EventBus()
            bridge._physics = PhysicsClient(physics_host, physics_port)
            bridge._visual = visual_backend or InMemoryTransformBackend()
            bridge._running = False
            bridge._sync_thread: threading.Thread | None = None
            bridge._fps: float = 30.0
        return bridge

    # ── public API ────────────────────────────────────────────────────────────
    @property
    def event_bus(self) -> EventBus:
        return self._event_bus

    @property
    def id_mapper(self) -> IDMapper:
        return self._id_mapper

    def register_object(self, mapping: ObjectMapping) -> None:
        self._id_mapper.register(mapping)

    def set_visual_backend(self, backend: TransformBackend) -> None:
        self._visual = backend

    # ── sync loop ─────────────────────────────────────────────────────────────
    def start_sync_loop(self, fps: float = 30.0) -> None:
        """Start the background synchronisation thread."""
        if self._running:
            console.print("[yellow]TwinBridge: sync loop already running.")
            return
        self._fps = fps
        self._running = True
        self._sync_thread = threading.Thread(
            target=self._sync_loop, daemon=True, name="twin-bridge-sync"
        )
        self._sync_thread.start()
        self._event_bus.publish(SyncEvent.LOOP_STARTED, {"fps": fps})
        console.print(f"[green]TwinBridge: sync loop started at {fps} Hz.")

    def stop_sync_loop(self) -> None:
        """Gracefully stop the sync loop."""
        self._running = False
        if self._sync_thread:
            self._sync_thread.join(timeout=2.0)
        self._event_bus.publish(SyncEvent.LOOP_STOPPED, {})
        console.print("[yellow]TwinBridge: sync loop stopped.")

    def _sync_loop(self) -> None:
        interval = 1.0 / self._fps
        while self._running:
            tick_start = time.monotonic()
            for mapping in self._id_mapper.all_mappings():
                self._sync_object(mapping)
            elapsed = time.monotonic() - tick_start
            sleep_time = interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _sync_object(self, mapping: ObjectMapping) -> None:
        try:
            state = self._physics.get_state(mapping.physics_body_id)
            position = np.array(state["position"], dtype=np.float64)
            orientation = np.array(state["orientation"], dtype=np.float64)

            self._visual.apply_transform(mapping.object_id, position, orientation)

            self._event_bus.publish(
                SyncEvent.POSITION_CHANGED,
                {
                    "object_id": mapping.object_id,
                    "position": state["position"],
                    "orientation": state["orientation"],
                },
            )
        except ConnectionError as exc:
            self._event_bus.publish(
                SyncEvent.SYNC_ERROR,
                {"object_id": mapping.object_id, "error": str(exc)},
            )

    # ── interaction API ───────────────────────────────────────────────────────
    def move_object(
        self, object_id: str, offset: tuple[float, float, float]
    ) -> bool:
        """
        Move a registered object by *offset* (dx, dy, dz) in world space.

        Returns True on success, False if object_id is not registered.
        """
        mapping = self._id_mapper.get_by_name(object_id)
        if mapping is None:
            console.print(f"[red]TwinBridge: '{object_id}' not registered.")
            return False

        try:
            state = self._physics.get_state(mapping.physics_body_id)
            current = np.array(state["position"])
            new_pos = (current + np.array(offset)).tolist()
            self._physics.move_object(mapping.physics_body_id, new_pos)

            self._event_bus.publish(
                SyncEvent.INTERACTION_TRIGGER,
                {
                    "object_id": object_id,
                    "offset": list(offset),
                    "new_position": new_pos,
                },
            )
            console.print(
                f"[green]TwinBridge: moved '{object_id}' by {offset} → {new_pos}"
            )
            return True

        except ConnectionError as exc:
            console.print(f"[red]TwinBridge move failed: {exc}")
            return False
