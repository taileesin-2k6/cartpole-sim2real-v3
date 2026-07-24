from __future__ import annotations

import ast
from pathlib import Path
import sys
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[1]
V3_ROOT = ROOT / "source" / "cartpole_sim2real_v3"
sys.path.insert(0, str(ROOT / "source"))


def test_v3_package_does_not_import_v0_or_v2() -> None:
    forbidden = {"cartpole_sim2real", "cartpole_sim2real_v2"}
    violations: list[str] = []
    for path in V3_ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported = [node.module]
            else:
                continue
            for module in imported:
                root_module = module.split(".", 1)[0]
                if root_module in forbidden:
                    violations.append(f"{path.relative_to(ROOT)} imports {module}")
    assert violations == []


def test_v3_preserves_complete_low_gpu_buffer_profile() -> None:
    source = (V3_ROOT / "cartpole_env_cfg.py").read_text(encoding="utf-8")
    expected_assignments = {
        "gpu_max_rigid_contact_count": "2**20",
        "gpu_max_rigid_patch_count": "2**14",
        "gpu_found_lost_pairs_capacity": "2**18",
        "gpu_found_lost_aggregate_pairs_capacity": "2**20",
        "gpu_total_aggregate_pairs_capacity": "2**18",
        "gpu_collision_stack_size": "2**23",
        "gpu_heap_capacity": "2**24",
        "gpu_temp_buffer_capacity": "2**22",
        "gpu_max_soft_body_contacts": "2**16",
        "gpu_max_particle_contacts": "2**16",
    }
    compact = source.replace(" ", "")
    for field, value in expected_assignments.items():
        assert f"self.sim.physx.{field}={value}" in compact


def test_v3_preserves_baseline_scene_plumbing_and_limits() -> None:
    source = (V3_ROOT / "cartpole.py").read_text(encoding="utf-8").replace(" ", "")
    for expected in (
        'solver_position_iteration_count=4',
        'solver_velocity_iteration_count=0',
        'sleep_threshold=0.005',
        'stabilization_threshold=0.001',
        '"slider_to_cart":0.0',
        '"cart_to_pole":0.0',
        '"cart_actuator":ImplicitActuatorCfg(',
        'effort_limit_sim=100.0',
        'velocity_limit_sim=10.0',
        '"pole_actuator":ImplicitActuatorCfg(',
        'effort_limit_sim=400.0',
        'damping=0.0000022',
        'friction=0.0000005',
        'armature=0.0023',
    ):
        assert expected in source


def test_v3_preserves_baseline_reset_reward_termination_and_timing_contracts() -> None:
    source = (V3_ROOT / "cartpole_env_cfg.py").read_text(encoding="utf-8").replace(" ", "")
    for expected in (
        '"position_range":(-0.08,0.08)',
        '"velocity_range":(-0.05,0.05)',
        '"position_range":(-math.radians(6.0),math.radians(6.0))',
        '"velocity_range":(-0.25,0.25)',
        'eureka_190019_survival=RewTerm(',
        'eureka_190019_pole_upright=RewTerm(',
        'eureka_190019_cart_center=RewTerm(',
        'eureka_190019_pole_boundary=RewTerm(',
        'eureka_190019_cart_boundary=RewTerm(',
        'eureka_190019_pole_vel=RewTerm(',
        'eureka_190019_cart_vel=RewTerm(',
        'eureka_190019_action_smoothness=RewTerm(',
        '"bounds":(-0.22,0.22)',
        '"bounds":(-math.radians(36.0),math.radians(36.0))',
        'self.decimation=10',
        'self.sim.dt=0.002',
        'self.sim.render_interval=self.decimation',
    ):
        assert expected in source


def test_v3_action_term_explicitly_maps_original_cart_and_pole_joint_names() -> None:
    source = (V3_ROOT / "cartpole_env_cfg.py").read_text(encoding="utf-8").replace(" ", "")
    assert 'joint_names=["slider_to_cart"]' in source
    assert 'pole_joint_names=["cart_to_pole"]' in source


def test_train_and_play_wrappers_register_only_requested_package(monkeypatch) -> None:
    from scripts import play_cartpole_sim2real, run_cartpole_sim2real

    for module in (run_cartpole_sim2real, play_cartpole_sim2real):
        imported: list[str] = []
        monkeypatch.setattr(module.importlib, "import_module", imported.append)
        module._register_local_task("Isaac-Cartpole-Sim2Real-v3")
        assert imported == ["cartpole_sim2real_v3"]
        assert module._task_from_argv(["--task", "Isaac-Cartpole-Sim2Real-v3"], "unused") == "Isaac-Cartpole-Sim2Real-v3"


class _FakeAsset:
    def __init__(self, joint_pos: torch.Tensor, joint_vel: torch.Tensor) -> None:
        self.data = SimpleNamespace(joint_pos=joint_pos, joint_vel=joint_vel)


class _FakeActionManager:
    def __init__(self, action: torch.Tensor, previous: torch.Tensor) -> None:
        self.action = action
        self.prev_action = previous


def test_v3_owned_reward_and_limit_helpers_preserve_frozen_behavior() -> None:
    from cartpole_sim2real_v3 import mdp

    joint_pos = torch.tensor([[0.0, 0.0], [0.22, 0.628]], dtype=torch.float32)
    joint_vel = torch.tensor([[0.1, 0.2], [0.3, 0.4]], dtype=torch.float32)
    env = SimpleNamespace(
        scene={"robot": _FakeAsset(joint_pos, joint_vel)},
        action_manager=_FakeActionManager(torch.tensor([[0.5], [-0.5]]), torch.tensor([[0.25], [-0.25]])),
    )
    cart_cfg = SimpleNamespace(name="robot", joint_ids=[0])
    pole_cfg = SimpleNamespace(name="robot", joint_ids=[1])

    torch.testing.assert_close(mdp.eureka_190019_survival_bonus(env, cart_cfg), torch.ones(2))
    torch.testing.assert_close(mdp.eureka_190019_pole_upright_exp(env, pole_cfg), torch.exp(-joint_pos[:, 1].abs() / 0.2))
    torch.testing.assert_close(mdp.eureka_190019_cart_center_exp(env, cart_cfg), torch.exp(-joint_pos[:, 0].abs() / 0.08))
    assert mdp.joint_pos_at_or_outside_manual_limit(env, (-0.22, 0.22), cart_cfg).tolist() == [False, True]
    assert mdp.joint_pos_at_or_outside_manual_limit(env, (-0.628, 0.628), pole_cfg).tolist() == [False, True]
