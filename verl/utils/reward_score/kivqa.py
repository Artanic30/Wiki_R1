import os
import re


def debug_point():
    import torch.distributed as dist
    if dist.is_initialized():  # 检查是否已初始化分布式
        if dist.get_rank() == 0:
            import ipdb;
            ipdb.set_trace()
        dist.barrier()
    else:
        import ipdb;
        ipdb.set_trace()  # 单机模式直接进入调试


def format_reward(content):
    """Reward function that checks if <think> and <answer> have non-empty content."""

    match = re.search(r"\s*<think>([\s\S]*?)</think>\s*<answer>([\s\S]*?)</answer>\s*", content, re.DOTALL)
    if match:
        think_text = match.group(1).strip()
        answer_text = match.group(2).strip()
        # Check if both are non-empty after stripping
        if think_text and answer_text:
            return 1.0
        else:
            return 0.0
    else:
        return 0.0


def correctness_reward_v2(content, gt_ans):
    """
    道理上和correctness_reward是一样的
    适配一下格式
    """
    # current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
    answer_tag_pattern = r'<answer>([\s\S]*?)</answer>'

    # debug_point()
    gt_all_ans = gt_ans.split('|')
    reward = 0.
    try:
        content_answer_match = re.search(answer_tag_pattern, content, re.DOTALL)
        if content_answer_match:
            content_answer = content_answer_match.group(1).strip()

            all_r = [0.]
            for curr_gt in gt_all_ans:
                if content_answer.strip().lower() == curr_gt.strip().lower() or \
                        content_answer.strip().lower().replace('.', '') == curr_gt.replace('.', '').strip().lower():
                    all_r.append(1.)
            reward = max(all_r)

    except Exception:
        pass  # Continue to next verification method if this fails

    return reward


def compute_score(solution_str, ground_truth, extra_info):
    # debug_point()
    # correctness
    correctness_r = correctness_reward_v2(solution_str, ground_truth)

    # format
    format_r = format_reward(solution_str)

    extracted = re.search(r'<answer>([\s\S]*?)</answer>', solution_str, re.DOTALL)
    if extracted:
        extracted = extracted.group(1).strip()
    else:
        extracted = "[INVALID]"

    # acc = correctness_r > 0
    if correctness_r * format_r > 0:
        acc = 1
    elif format_r > 0:
        acc = 0
    else:
        acc = -1

    final_return = {
        "score": correctness_r + format_r,
        "acc": acc,
        "pred": extracted,
    }
    return final_return
