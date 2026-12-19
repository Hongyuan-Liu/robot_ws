"""注册 G1 平地速度跟踪任务。"""

import gymnasium as gym

TASK_ID = "G1Locomotion-Velocity-Flat-G1"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:G1VelocityEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:G1PPORunnerCfg",
    },
)
