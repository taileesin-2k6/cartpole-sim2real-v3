"""Cartpole Sim2Real v3 package with a direct signed-PWM action contract."""

import gymnasium as gym

from . import agents


gym.register(
    id="Isaac-Cartpole-Sim2Real-v3",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cartpole_env_cfg:CartpoleSim2RealV3EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:CartpoleSim2RealV3PPORunnerCfg",
    },
)
