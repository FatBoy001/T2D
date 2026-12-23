from loader import load_prompt

"""文轉圖"""
TEXT_TO_MERMAID_PROMPT = load_prompt("text_to_mermaid.txt")

"""計算 S_task 分數"""
S_TASK_EVL_PROMPT = load_prompt("s_task_evl.txt")

"""計算 S_vis 分數"""
S_VIS_EVL_PROMPT = load_prompt("s_vis_evl.txt")