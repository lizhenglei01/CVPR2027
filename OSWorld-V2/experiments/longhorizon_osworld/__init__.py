"""隔离的官方 LongHorizon-Harness + OSWorld GUI 实验。"""

from pathlib import Path
import sys


# 让适配器既可由 run_goal_task.py 直接启动，也可作为包单独导入；
# 实际实现仍来自官方 third_party 源码。
_OFFICIAL_SRC = Path(__file__).resolve().parents[2] / "third_party/LongHorizon-Harness/src"
if str(_OFFICIAL_SRC) not in sys.path:
    sys.path.insert(0, str(_OFFICIAL_SRC))
