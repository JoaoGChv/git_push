"""
src/physics/physics_server.py
===============================
Lightweight TCP server exposing PyBullet state to the TwinBridge sync layer.

Runs in the ``physics_server`` Docker profile on port 6006.
"""

from __future__ import annotations

import argparse
import json
import socket
import threading

import pybullet as pb
import pybullet_data
from rich.console import Console

console = Console()


class PhysicsServer:
    """
    Headless PyBullet simulation server.
    Accepts JSON commands over TCP and returns object state.

    Protocol (newline-delimited JSON):
        → {"cmd": "get_state", "body_id": 0}
        ← {"position": [x,y,z], "orientation": [qx,qy,qz,qw]}

        → {"cmd": "apply_force", "body_id": 0, "force": [fx,fy,fz]}
        ← {"status": "ok"}

        → {"cmd": "move_object", "body_id": 0, "position": [x,y,z]}
        ← {"status": "ok"}
    """

    def __init__(self, host: str = "0.0.0.0", port: int = 6006) -> None:
        self.host = host
        self.port = port
        self._client: int = -1
        self._lock = threading.Lock()

    def start_simulation(self) -> None:
        self._client = pb.connect(pb.DIRECT)
        pb.setGravity(0, 0, -9.81, physicsClientId=self._client)
        pb.setAdditionalSearchPath(pybullet_data.getDataPath())
        pb.loadURDF("plane.urdf", physicsClientId=self._client)
        console.print("[green]PyBullet simulation initialised.")

    def _handle_command(self, data: dict) -> dict:
        cmd = data.get("cmd")
        body_id = int(data.get("body_id", 0))

        with self._lock:
            if cmd == "get_state":
                pos, orn = pb.getBasePositionAndOrientation(
                    body_id, physicsClientId=self._client
                )
                return {"position": list(pos), "orientation": list(orn)}

            elif cmd == "apply_force":
                force = data.get("force", [0.0, 0.0, 0.0])
                pb.applyExternalForce(
                    body_id, -1, force, [0, 0, 0],
                    pb.WORLD_FRAME, physicsClientId=self._client,
                )
                pb.stepSimulation(physicsClientId=self._client)
                return {"status": "ok"}

            elif cmd == "move_object":
                pos = data.get("position", [0.0, 0.0, 0.0])
                pb.resetBasePositionAndOrientation(
                    body_id, pos, [0, 0, 0, 1],
                    physicsClientId=self._client,
                )
                return {"status": "ok"}

            elif cmd == "step":
                pb.stepSimulation(physicsClientId=self._client)
                return {"status": "ok"}

        return {"error": f"unknown command: {cmd}"}

    def _client_handler(self, conn: socket.socket, addr) -> None:  # noqa: ANN001
        with conn:
            buf = b""
            while chunk := conn.recv(4096):
                buf += chunk
                if b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    try:
                        data = json.loads(line.decode())
                        response = self._handle_command(data)
                    except (json.JSONDecodeError, Exception) as exc:  # noqa: BLE001
                        response = {"error": str(exc)}
                    conn.sendall(
                        (json.dumps(response) + "\n").encode()
                    )

    def serve_forever(self) -> None:
        self.start_simulation()
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((self.host, self.port))
            srv.listen(8)
            console.print(
                f"[bold green]PhysicsServer listening on {self.host}:{self.port}"
            )
            while True:
                conn, addr = srv.accept()
                t = threading.Thread(
                    target=self._client_handler, args=(conn, addr), daemon=True
                )
                t.start()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=6006)
    args = parser.parse_args()
    PhysicsServer(host=args.host, port=args.port).serve_forever()
