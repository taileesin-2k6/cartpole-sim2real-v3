from __future__ import annotations

import importlib
import os
import runpy
import sys
from pathlib import Path


def _prepend_sys_path(path: Path) -> None:
    path_str = str(path)
    sys.path = [entry for entry in sys.path if entry != path_str]
    sys.path.insert(0, path_str)


def _task_from_argv(argv: list[str], default: str) -> str:
    if "--task" not in argv:
        return default
    index = argv.index("--task")
    if index + 1 >= len(argv):
        raise ValueError("--task requires a task id")
    return argv[index + 1]


def _register_local_task(task: str) -> None:
    package_by_task = {
        "Isaac-Cartpole-Sim2Real-v0": "cartpole_sim2real",
        "Isaac-Cartpole-Sim2Real-v2": "cartpole_sim2real_v2",
        "Isaac-Cartpole-Sim2Real-v3": "cartpole_sim2real_v3",
    }
    package = package_by_task.get(task)
    if package is not None:
        importlib.import_module(package)


def main() -> None:
    workspace_root = Path(__file__).resolve().parents[1]
    isaaclab_root = Path(os.environ.get("ISAACLAB_ROOT", str(Path.home() / "IsaacLab")))

    workspace_source = workspace_root / "source"
    workspace_tasks_root = workspace_source / "isaaclab_tasks"
    workspace_assets_root = workspace_source / "isaaclab_assets"
    upstream_source = isaaclab_root / "source"
    upstream_tasks_root = upstream_source / "isaaclab_tasks"
    upstream_assets_root = upstream_source / "isaaclab_assets"
    upstream_train_dir = isaaclab_root / "scripts" / "reinforcement_learning" / "rsl_rl"
    upstream_train = upstream_train_dir / "train.py"

    if not upstream_train.exists():
        raise FileNotFoundError(f"Could not find IsaacLab train script: {upstream_train}")

    # Local overlay first, then upstream IsaacLab package roots, then the upstream
    # train directory so `import cli_args` keeps working and any local shadow
    # modules win.
    for path in (
        workspace_tasks_root,
        workspace_assets_root,
        workspace_source,
        upstream_tasks_root,
        upstream_assets_root,
        upstream_source,
        upstream_train_dir,
    ):
        if path.exists():
            _prepend_sys_path(path)

    argv = sys.argv[1:]
    task = _task_from_argv(argv, "Isaac-Cartpole-Sim2Real-v0")
    _register_local_task(task)
    if "--task" not in argv:
        argv = ["--task", "Isaac-Cartpole-Sim2Real-v0", *argv]
    sys.argv = [str(upstream_train), *argv]

    runpy.run_path(str(upstream_train), run_name="__main__")


if __name__ == "__main__":
    main()
