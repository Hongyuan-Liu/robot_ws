"""任务注册：导入各子包，执行其中的 gym.register。"""

from isaaclab_tasks.utils import import_packages

import_packages(__name__, ["utils", ".mdp"])
