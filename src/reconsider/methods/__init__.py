from __future__ import annotations

from collections.abc import Callable

from reconsider.llm.loop import AgentRunResult
from reconsider.methods.free_agent import run_free_agent
from reconsider.methods.heuristic import run_heuristic, run_heuristic_oracle
from reconsider.methods.reconsider_agent import run_agent
from reconsider.methods.snapshot_only import run_snapshot_only
from reconsider.data.snapshot import Snapshot


# 方法注册表：批量运行脚本按名字找到要跑的方法
# 每个函数的签名都是 (snapshot, model=None, max_steps=12, verbose=True) -> AgentRunResult
METHODS: dict[str, Callable[..., AgentRunResult]] = {
    "reconsider": run_agent,
    "free_agent": run_free_agent,
    "snapshot_only": run_snapshot_only,
    "heuristic": run_heuristic,
    "heuristic_oracle": run_heuristic_oracle,
}

# 确定性方法：同样的输入每次结果都一样，--repeats > 1 时也只跑一次
DETERMINISTIC: set[str] = {"heuristic", "heuristic_oracle"}

# 不调用LLM的方法：不受 --max-diff-chars 限制
NO_DIFF_LIMIT: set[str] = {"heuristic", "heuristic_oracle"}


def get_method(name: str) -> Callable[[Snapshot], AgentRunResult]:
    if name not in METHODS:
        raise ValueError(f"Unknown method {name!r}. Available: {list(METHODS)}")
    return METHODS[name]


def repeats_for(method: str, repeats: int) -> int:
    return 1 if method in DETERMINISTIC else repeats
