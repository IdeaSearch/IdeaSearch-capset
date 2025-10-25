from library import *


prologue = """
你是一位顶级的 Python 算法工程师。你的任务是分析下面提供的示例 `priority` 函数（有好有坏），并提出一个全新的、更优的 `priority` 函数**生成策略**。
这个 `priority` 函数将作为一个评估器，在一个大型搜索任务中为不同的“点”赋予优先级。一个设计精良的函数可以引导搜索过程找到更优的解，从而获得更高的分数。
你的策略在后续步骤中将被实现为遵循以下签名的 Python 函数：

def priority(
    current_point: tuple, 
    history_points: list[tuple]
)-> float:

    # current_point: 一个由 0, 1, 2 组成的元组，代表当前需要评估的点。
    # history_points: 一个列表，包含了已经被选择过的点。
    # 返回值: 一个浮点数，代表 current_point 的优先级。返回值越高，该点越有可能被选中。


**重要规则（你的策略必须遵守）**:

1.  **依赖限制**：最终的函数只可以使用 Python 的内置库 `math` 和 `numpy`（必须 `import numpy as np`）。
2.  **性能要求**：此函数会被频繁调用，因此你的策略必须是计算高效的。
3.  **超时限制**：最终函数会与一个主循环（`rollout`）一起在多个配置下运行。所有配置的总执行时间被限制在 **1200 秒**（20 分钟）内。如果函数计算过于复杂，导致总时间超时，将得分为 0。
    
接下来，请仔细分析下面提供的几个示例（有好有坏），学习它们的优缺点。
"""


epilogue = """
现在轮到你了！请开始你的分析与策略设计：

**1. 分析报告**：
首先，请回顾并总结之前示例的优缺点。

**2. 新策略（Fuzzy Idea）**：
基于你的分析，请发挥创造力，用自然语言详细描述一个**全新的 `priority` 函数实现思路**。一个高分策略通常能巧妙地利用 `current_point` 和 `history_points` 之间的某种数学或统计关系（例如，奖励那些与历史点保持“某种距离”或满足“特定模式”的点）来更好地决定优先级。

**重要提示**：在这一步，你**只需要提供分析和策略描述**，不需要编写完整的 Python 代码。你的策略将交由另一个专家系统来实现。
"""


# TODO: complete leaderboard logic
leaderboard: list[tuple[str, int]] = []

leaderboard_path = "database2/data/leaderboard.md"

def evaluate(
    idea: str,
)-> Tuple[float, str]:

    try:
        
        local_scope = {}
        sandbox_global_scope = {
            "math": math,
            "np": np,
        }
        exec(idea, sandbox_global_scope, local_scope)
        priority_func = local_scope.get("priority")
        if not callable(priority_func):
            return 0.0, "Error: 'priority' function not found or not callable in the provided idea."

        dimension = 8
        update_priority_thresholds = [1, 2, 4, 8, 16, 32, 64, 128, 256, -1]
        timeout = 1200
        
        max_capset_size = -1
        optimal_update_priority_threshold = None

        start_time = thread_time()
        for threshold in update_priority_thresholds:
            try:
                capset = rollout(priority_func, dimension, threshold, timeout, start_time) # type: ignore
            except TimeoutError as error:
                if threshold != update_priority_thresholds[-1]: continue
                if max_capset_size != -1 and optimal_update_priority_threshold is not None: continue
                raise TimeoutError("优先级函数在所有 threshold 上都 timeout！") from error
            current_size = len(capset)
            if current_size > max_capset_size:
                max_capset_size = current_size
                optimal_update_priority_threshold = threshold
        
        end_time = thread_time()
        rollout_time = end_time - start_time
        
        # linear projection with overflow and underflow truncation
        # archor points: 256 -> 20.0; 512 -> 80.0 
        slope = 60.0 / 256.0
        intercept = -40.0
        score = max(0.0, min(100.0, slope * max_capset_size + intercept))
        info_dict = {
            "success": True,
            "message": (
                f"Success: Found a max cap set of size {max_capset_size} (using threshold {optimal_update_priority_threshold}), "
                f"mapped to score {score:.2f}.\n"
                f"Time consumption: {rollout_time:.2f} seconds."
            ),
            "score": score,
            "max_capset_size": max_capset_size,
            "optimal_update_priority_threshold": optimal_update_priority_threshold,
            "rollout_time": rollout_time,
        }
        
        return score, serialize_json(info_dict)

    except Exception as error:
        info_dict = {
            "success": False,
            "message": f"Evaluation failed: {error}\n{traceback.format_exc()}",
            "score": 0.0,
        }
        return 0.0, serialize_json(info_dict)
    

def postprocess(
    idea: str,
)-> str:
    
    model = "Doubao-Seed-1.6-Vision"
    
    postprocess_prompt_template = """
你是一位顶级的 Python 算法工程师，你的任务是根据下面提供的“分析报告”和“新策略”，实现一个 Python 函数 `priority`。

**分析与策略如下**:
---
{idea}
---

**你的任务**:
请严格按照以下规则，将上述策略实现为 Python 代码：

1.  **函数签名**：必须严格对齐以下签名：
```python
def priority(
    current_point: tuple, 
    history_points: list[tuple]
)-> float:
```
2.  **依赖限制**：你**只**可以使用 Python 内置库 `math` 和 `numpy`。你**必须**在代码开头 `import numpy as np` 和 `import math`。
3.  **性能**：函数必须高效，以避免在 1200 秒的限制内超时。
4.  **输出格式**：你的回答**必须且只能**包含一个 ```python ... ``` 代码块，其中包含所有必要的 import 和完整的 `priority` 函数。
"""

    prompt = postprocess_prompt_template.format(idea = idea)
    true_idea = get_answer(
        prompt = prompt,
        model = model,
        temperature = 0.1,
    )

    matches = re.findall(r"```python\n(.*?)\n```", true_idea, re.DOTALL)
    if not matches: raise ValueError("Postprocess LLM failed to generate a valid python code block.")
    
    return matches[-1].strip()


initial_ideas = [
    """
def priority(
    current_point: tuple,
    history_points: list[tuple],
)-> float:

    return 0.0
"""
]


def main():

    ideasearcher = IdeaSearcher()

    ideasearcher.set_language("zh_CN")

    ideasearcher.set_api_keys_path("api_keys.json")

    ideasearcher.set_program_name("IdeaSearch-CapSet")
    ideasearcher.set_database_path("database2")

    ideasearcher.set_prologue_section(prologue)
    ideasearcher.set_epilogue_section(epilogue)
    ideasearcher.set_evaluate_func(evaluate)
    ideasearcher.set_postprocess_func(postprocess)

    ideasearcher.set_models(["Doubao-Seed-1.6-Vision"] * 10)
    ideasearcher.set_model_temperatures([
        0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2
    ])

    # Turn this on and examine database/log/diary.txt while debugging
    # ideasearcher.set_record_prompt_in_diary(True)

    ideasearcher.add_initial_ideas(initial_ideas)

    # Let's defeat Google!
    ideasearcher.set_assess_baseline(80.0)

    island_num = 3
    cycle_num = 114514
    unit_interaction_num = 20
    
    for _ in range(island_num):
        ideasearcher.add_island()
        
    for cycle in range(cycle_num):
        if cycle: ideasearcher.repopulate_islands()
        ideasearcher.run(unit_interaction_num)
    

if __name__ == "__main__":
    
    main()