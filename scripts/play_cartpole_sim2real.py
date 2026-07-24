from __future__ import annotations

import importlib
import os
import runpy
import shutil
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
    isaaclab_root = Path(os.environ.get("ISAACLAB_ROOT", "/home/taileesin123/IsaacLab"))
    git_executable = shutil.which("git")
    if git_executable:
        os.environ.setdefault("GIT_PYTHON_GIT_EXECUTABLE", git_executable)
    os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

    workspace_source = workspace_root / "source"
    upstream_source = isaaclab_root / "source"
    upstream_play_dir = isaaclab_root / "scripts" / "reinforcement_learning" / "rsl_rl"
    upstream_play = upstream_play_dir / "play.py"

    if not upstream_play.exists():
        raise FileNotFoundError(f"Could not find IsaacLab play script: {upstream_play}")

    for path in (
        workspace_root,
        workspace_source / "isaaclab_tasks",
        workspace_source / "isaaclab_assets",
        workspace_source,
        upstream_source / "isaaclab",
        upstream_source / "isaaclab_tasks",
        upstream_source / "isaaclab_assets",
        upstream_source / "isaaclab_rl",
        upstream_source,
        upstream_play_dir,
    ):
        if path.exists():
            _prepend_sys_path(path)

    argv = sys.argv[1:]
    task = _task_from_argv(argv, "Isaac-Cartpole-Sim2Real-v0")
    _register_local_task(task)
    if "--task" not in argv:
        argv = ["--task", "Isaac-Cartpole-Sim2Real-v0", *argv]
    sys.argv = [str(upstream_play), *argv]

    runpy.run_path(str(upstream_play), run_name="__main__")


if __name__ == "__main__":
    main()
