#!/usr/bin/env python3
"""Raspberry Pi UDP policy server for the first cartpole HIL transport slice."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import socket
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.hil.protocol import (  # noqa: E402
    ACTION_PACKET_SIZE,
    OBS_PACKET_SIZE,
    STATUS_FAULT_INTERNAL,
    ProtocolError,
    action_to_target_velocity,
    finite_values,
    make_action_response,
    monotonic_ns,
    ActionPacket,
    pack_action,
    unpack_observation,
)


class PolicyRuntime:
    def __init__(self, artifact_dir: Path, warmup_iters: int, self_test_atol: float):
        try:
            import numpy as np
            import torch
        except ModuleNotFoundError as exc:
            raise RuntimeError(f"policy mode requires numpy and torch: missing {exc.name}") from exc

        self.np = np
        self.torch = torch
        self.artifact_dir = artifact_dir
        self.policy_path = artifact_dir / "policy.ts"
        self.obs_path = artifact_dir / "equivalence_obs.npy"
        self.actions_path = artifact_dir / "equivalence_actions.npy"
        self.metadata_path = artifact_dir / "metadata.json"
        self.contract_path = artifact_dir / "contract.json"
        if not self.policy_path.exists():
            raise FileNotFoundError(self.policy_path)
        if not self.obs_path.exists():
            raise FileNotFoundError(self.obs_path)
        if not self.actions_path.exists():
            raise FileNotFoundError(self.actions_path)

        torch.set_num_threads(1)
        self.model = torch.jit.load(str(self.policy_path), map_location="cpu")
        self.model.eval()
        self.metadata = self._load_metadata()
        self.contract = self._load_contract()
        self.obs_order = self.contract.get(
            "obs_order",
            ["cart_pos_m", "pole_angle_rad", "cart_vel_m_s", "pole_vel_rad_s"],
        )
        self.recurrent = bool(self.contract.get("recurrent", False))
        self.last_target_velocity_m_s = 0.0
        self.self_test_atol = self_test_atol
        self.self_test = self._run_self_test()
        if not self.self_test["passed"]:
            raise RuntimeError(f"policy self-test failed: {self.self_test}")
        self.warmup = self._warmup(warmup_iters)

    def _load_metadata(self) -> dict:
        if not self.metadata_path.exists():
            return {}
        return json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def _load_contract(self) -> dict:
        if not self.contract_path.exists():
            return {}
        return json.loads(self.contract_path.read_text(encoding="utf-8"))

    def reset(self) -> None:
        self.last_target_velocity_m_s = 0.0
        if hasattr(self.model, "reset"):
            with self.torch.inference_mode():
                self.model.reset()

    def obs_array_from_values(
        self,
        cart_pos_m: float,
        pole_angle_rad: float,
        cart_vel_m_s: float,
        pole_vel_rad_s: float,
        last_target_velocity_m_s: float = 0.0,
    ):
        values = {
            "cart_pos_m": cart_pos_m,
            "pole_angle_rad": pole_angle_rad,
            "cart_vel_m_s": cart_vel_m_s,
            "pole_vel_rad_s": pole_vel_rad_s,
            "last_target_velocity_m_s": last_target_velocity_m_s,
        }
        return self.np.asarray([[values.get(name, 0.0) for name in self.obs_order]], dtype=self.np.float32)

    def _infer_batch(self, obs_np):
        obs = self.torch.from_numpy(obs_np.astype(self.np.float32, copy=False))
        with self.torch.inference_mode():
            if self.recurrent:
                outputs = []
                for row in obs:
                    outputs.append(self.model(row.unsqueeze(0)).detach().cpu())
                return self.torch.cat(outputs, dim=0).numpy()
            return self.model(obs).detach().cpu().numpy()

    def _run_self_test(self) -> dict:
        obs = self.np.load(self.obs_path)
        expected = self.np.load(self.actions_path)
        self.reset()
        actual = self._infer_batch(obs)
        self.reset()
        diff = self.np.abs(actual - expected)
        max_abs_diff = float(diff.max())
        mean_abs_diff = float(diff.mean())
        return {
            "passed": max_abs_diff <= self.self_test_atol,
            "max_abs_diff": max_abs_diff,
            "mean_abs_diff": mean_abs_diff,
            "gate": self.self_test_atol,
            "obs_shape": list(obs.shape),
            "action_shape": list(actual.shape),
        }

    def _warmup(self, warmup_iters: int) -> dict:
        obs_dim = int(self.np.load(self.obs_path).shape[1])
        obs = self.np.zeros((1, obs_dim), dtype=self.np.float32)
        samples_ms: list[float] = []
        self.reset()
        for _ in range(max(0, warmup_iters)):
            start = time.perf_counter_ns()
            self._infer_batch(obs)
            samples_ms.append((time.perf_counter_ns() - start) / 1_000_000.0)
        self.reset()
        if not samples_ms:
            return {"iters": 0}
        samples_ms.sort()
        p95_index = min(len(samples_ms) - 1, int(round(0.95 * (len(samples_ms) - 1))))
        return {
            "iters": len(samples_ms),
            "mean_ms": sum(samples_ms) / len(samples_ms),
            "p95_ms": samples_ms[p95_index],
            "max_ms": max(samples_ms),
        }

    def make_action(self, obs, recv_time_ns: int) -> ActionPacket:
        if not finite_values(obs.cart_pos_m, obs.pole_angle_rad, obs.cart_vel_m_s, obs.pole_vel_rad_s):
            return make_action_response(obs, "zero", recv_time_ns=recv_time_ns)
        obs_np = self.obs_array_from_values(
            obs.cart_pos_m,
            obs.pole_angle_rad,
            obs.cart_vel_m_s,
            obs.pole_vel_rad_s,
            self.last_target_velocity_m_s,
        )
        try:
            action_raw = float(self._infer_batch(obs_np).reshape(-1)[0])
            action_clamped, target_vel_m_s, status = action_to_target_velocity(action_raw)
            self.last_target_velocity_m_s = target_vel_m_s
        except Exception:
            action_raw = 0.0
            action_clamped = 0.0
            target_vel_m_s = 0.0
            status = STATUS_FAULT_INTERNAL
        return ActionPacket(
            seq=obs.seq,
            pi_recv_time_ns=recv_time_ns,
            pi_send_time_ns=monotonic_ns(),
            action_raw=action_raw,
            action_clamped=action_clamped,
            target_vel_m_s=target_vel_m_s,
            status_flags=status,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0", help="UDP bind host.")
    parser.add_argument("--port", type=int, default=5050, help="UDP bind port.")
    parser.add_argument("--mode", choices=("zero", "echo", "policy"), default="zero", help="Response mode.")
    parser.add_argument("--artifact", type=Path, default=None, help="Policy artifact directory for policy mode.")
    parser.add_argument("--warmup-iters", type=int, default=200, help="Policy warmup inference calls.")
    parser.add_argument("--self-test-atol", type=float, default=1.0e-4, help="Policy self-test max abs diff gate.")
    parser.add_argument("--quiet", action="store_true", help="Reduce per-packet logging.")
    parser.add_argument("--max-packets", type=int, default=0, help="Exit after N valid packets; 0 means run forever.")
    return parser.parse_args()


def serve(args: argparse.Namespace) -> int:
    policy_runtime = None
    if args.mode == "policy":
        if args.artifact is None:
            raise SystemExit("--artifact is required for --mode policy")
        policy_runtime = PolicyRuntime(args.artifact.resolve(), args.warmup_iters, args.self_test_atol)
        print(
            "policy runtime ready "
            + json.dumps(
                {
                    "artifact": str(policy_runtime.artifact_dir),
                    "self_test": policy_runtime.self_test,
                    "warmup": policy_runtime.warmup,
                    "metadata_equivalence": policy_runtime.metadata.get("equivalence"),
                },
                sort_keys=True,
            ),
            flush=True,
        )

    valid_packets = 0
    bad_packets = 0
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((args.host, args.port))
        print(
            f"cartpole Pi policy server listening on {args.host}:{args.port} "
            f"mode={args.mode} obs_size={OBS_PACKET_SIZE} action_size={ACTION_PACKET_SIZE}",
            flush=True,
        )
        while True:
            data, addr = sock.recvfrom(2048)
            recv_time_ns = time.monotonic_ns()
            try:
                obs = unpack_observation(data)
            except ProtocolError as exc:
                bad_packets += 1
                if not args.quiet:
                    print(f"bad_packet addr={addr} error={exc} bad_packets={bad_packets}", flush=True)
                continue

            if policy_runtime is not None:
                action = policy_runtime.make_action(obs, recv_time_ns=recv_time_ns)
            else:
                action = make_action_response(obs, args.mode, recv_time_ns=recv_time_ns)
            sock.sendto(pack_action(action), addr)
            valid_packets += 1
            if not args.quiet:
                print(
                    "seq={seq} cart={cart:.6f} pole={pole:.6f} "
                    "action={action:.6f} target={target:.6f} status=0x{status:08x}".format(
                        seq=obs.seq,
                        cart=obs.cart_pos_m,
                        pole=obs.pole_angle_rad,
                        action=action.action_raw,
                        target=action.target_vel_m_s,
                        status=action.status_flags,
                    ),
                    flush=True,
                )
            if args.max_packets and valid_packets >= args.max_packets:
                break
    print(f"server exit valid_packets={valid_packets} bad_packets={bad_packets}", flush=True)
    return 0


def main() -> int:
    return serve(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
