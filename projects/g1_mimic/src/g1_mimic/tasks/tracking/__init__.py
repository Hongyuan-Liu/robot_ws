"""注册 G1 舞蹈动作跟踪任务（BeyondMimic，课程动作 dance1_subject2）。"""

import gymnasium as gym

TASK_ID = "G1Mimic-Tracking-Dance1-G1"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:G1MimicEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:G1MimicPPORunnerCfg",
    },
)
