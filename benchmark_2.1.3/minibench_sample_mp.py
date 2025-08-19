import os
import glob
import json
import math
import random
from collections import defaultdict
import concurrent.futures

def parse_label(label):
    """
    解析标签，将类似 "Object Attribute Reasoning{color}" 拆分为
    主标签 "Object Attribute Reasoning" 和子标签 "color"。
    如果没有子标签，则返回 (label, None)。
    """
    if "{" in label and "}" in label:
        start = label.find("{")
        end = label.find("}", start)
        main = label[:start].strip()
        sub = label[start+1:end].strip()
        return main, sub
    else:
        return label.strip(), None

def imbalance_metric(counts):
    """
    计算字典中数值的标准差作为不平衡指标。
    如果字典为空，返回 0。
    """
    values = list(counts.values())
    if not values:
        return 0
    mean = sum(values) / len(values)
    variance = sum((x - mean) ** 2 for x in values) / len(values)
    return math.sqrt(variance)

def compute_candidate_metric(candidate_labels, current_main_counts, current_sub_counts):
    """
    对一个候选样本计算加入后对全局统计（主标签和子标签）产生的平衡指标变化。
    其中：
      - 对于主标签，每个候选样本在同一主标签只计一次。
      - 对于子标签，每个出现的子标签都计数（如果样本中有多个不同子标签，则都计入）。
    返回： 主标签标准差 + 子标签标准差（这里对子标签取所有主标签的平均值）。
    """
    # 计算候选样本中，每个主标签对应的子标签集合
    candidate_main = {}
    for label in candidate_labels:
        main, sub = parse_label(label)
        if main not in candidate_main:
            candidate_main[main] = set()
        if sub is not None:
            candidate_main[main].add(sub)
    
    # 模拟更新主标签计数
    new_main_counts = current_main_counts.copy()
    for main in candidate_main:
        new_main_counts[main] = new_main_counts.get(main, 0) + 1
    metric_main = imbalance_metric(new_main_counts)
    
    # 模拟更新子标签计数
    # 这里每个主标签下，对候选样本中出现的每个子标签，各加 1
    new_sub_counts = {k: v.copy() for k, v in current_sub_counts.items()}
    for main, sub_set in candidate_main.items():
        if main not in new_sub_counts:
            new_sub_counts[main] = {}
        for sub in sub_set:
            new_sub_counts[main][sub] = new_sub_counts[main].get(sub, 0) + 1
    # 对每个主标签，计算子标签分布的不均衡指标
    sub_metrics = []
    for main, sub_dict in new_sub_counts.items():
        if sub_dict:  # 如果有子标签数据
            sub_metrics.append(imbalance_metric(sub_dict))
    metric_sub = sum(sub_metrics) / len(sub_metrics) if sub_metrics else 0

    return metric_main + metric_sub

def update_counts(candidate_labels, current_main_counts, current_sub_counts):
    """
    将候选样本的标签更新到当前全局统计中。
    对于主标签，每个候选样本在同一主标签只计一次；对于子标签，
    对出现的每个子标签各加 1。
    """
    candidate_main = {}
    for label in candidate_labels:
        main, sub = parse_label(label)
        if main not in candidate_main:
            candidate_main[main] = set()
        if sub is not None:
            candidate_main[main].add(sub)
    for main in candidate_main:
        current_main_counts[main] = current_main_counts.get(main, 0) + 1
        if main not in current_sub_counts:
            current_sub_counts[main] = {}
        for sub in candidate_main[main]:
            current_sub_counts[main][sub] = current_sub_counts[main].get(sub, 0) + 1

def evaluate_candidate(args):
    """
    用于并行计算单个候选样本的平衡指标。
    参数 args 为 (idx, candidate_labels, current_main_counts, current_sub_counts)
    返回 (idx, metric)
    """
    idx, candidate_labels, current_main_counts, current_sub_counts = args
    metric = compute_candidate_metric(candidate_labels, current_main_counts, current_sub_counts)
    return idx, metric

def greedy_sampling(tagged_items, sample_count):
    """
    对有 tag 的数据进行贪心采样。
    tagged_items 每个元素为 (data, filename, labels)。
    采样过程中同时平衡主标签与子标签分布，并利用多进程加速候选评价。
    返回选中的样本列表，每个元素仍为 (data, filename, labels)。
    """
    selected = []  # 存放选中的样本
    remaining = set(range(len(tagged_items)))
    # 当前全局统计
    current_main_counts = {}
    current_sub_counts = {}

    print("开始对有 tag 数据进行并行贪心采样...")
    # 建立进程池，建议根据机器核心数调整 max_workers
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as executor:
        for i in range(sample_count):
            if not remaining:
                print("候选样本已耗尽")
                break
            # 构建待评估任务列表，每个任务传入当前的全局统计（浅拷贝即可）
            tasks = []
            for idx in remaining:
                # 注意：传递的 current_main_counts/current_sub_counts 为当前状态
                tasks.append((idx, tagged_items[idx][2], current_main_counts.copy(), {k: v.copy() for k, v in current_sub_counts.items()}))
            # 并行计算每个候选样本的指标
            results = list(executor.map(evaluate_candidate, tasks))
            # 选择指标最小的候选
            best_idx, best_metric = min(results, key=lambda x: x[1])
            selected.append(tagged_items[best_idx])
            remaining.remove(best_idx)
            # 更新全局统计
            update_counts(tagged_items[best_idx][2], current_main_counts, current_sub_counts)
            if (i + 1) % 100 == 0:
                print(f"已采样 {i+1} 条，当前最优指标：{best_metric:.4f}")
    print("有 tag 数据采样结束。")
    return selected

def extract_labels(entry):
    """
    从数据条目中提取标签。
    优先尝试 entry["tag2.0"]，如不存在则尝试 entry["info"]["tag2.0"]。
    假设每个子字典中的列表内为标签字符串。
    """
    tag_data = entry.get("tag2.0")
    if tag_data is None:
        tag_data = entry.get("info", {}).get("tag2.0", {})
    labels = set()
    if isinstance(tag_data, dict):
        for key, sub_dict in tag_data.items():
            if isinstance(sub_dict, dict):
                for sub_key, val in sub_dict.items():
                    if isinstance(val, list):
                        for item in val:
                            labels.add(item)
    return list(labels)

def main(input_dir, output_dir, sample_size=2500):
    # 1. 加载所有 jsonl 文件
    data_list = []   # 每个元素为 (data, 原文件名)
    jsonl_files = glob.glob(os.path.join(input_dir, "*.jsonl"))
    if not jsonl_files:
        print("在目录中没有找到 jsonl 文件！")
        return

    for file_path in jsonl_files:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    data_list.append((data, os.path.basename(file_path)))
                except Exception as e:
                    print(f"解析 {file_path} 某行失败：{e}")
    total_samples = len(data_list)
    print(f"共加载 {total_samples} 条数据。")
    
    # 2. 分为有 tag 和无 tag 数据
    tagged_items = []   # 每个元素为 (data, filename, labels)
    untagged_items = [] # 每个元素为 (data, filename)
    for data, fname in data_list:
        labels = extract_labels(data)
        if labels:
            tagged_items.append((data, fname, labels))
        else:
            untagged_items.append((data, fname))
    
    total_tagged = len(tagged_items)
    total_untagged = len(untagged_items)
    print(f"有 tag 的数据：{total_tagged} 条；无 tag 的数据：{total_untagged} 条。")
    
    # 3. 根据比例分配采样数
    if total_samples == 0:
        print("无数据可采样。")
        return
    sample_tagged = int(round(sample_size * total_tagged / total_samples))
    sample_untagged = sample_size - sample_tagged
    print(f"计划从有 tag 数据中采样 {sample_tagged} 条，从无 tag 数据中采样 {sample_untagged} 条。")
    
    # 4. 分别采样
    selected_tagged = []
    if total_tagged > 0 and sample_tagged > 0:
        selected_tagged = greedy_sampling(tagged_items, min(sample_tagged, total_tagged))
    else:
        print("无有 tag 数据或采样数为 0，跳过有 tag 数据采样。")
    if total_untagged > 0 and sample_untagged > 0:
        selected_untagged = random.sample(untagged_items, min(sample_untagged, total_untagged))
    else:
        selected_untagged = []
        print("无无 tag 数据或采样数为 0，跳过无 tag 数据采样。")
    
    # 5. 合并采样结果，根据原文件名分组写入新的 jsonl 文件
    final_selected = []
    for data, fname, _ in selected_tagged:
        final_selected.append((data, fname))
    for data, fname in selected_untagged:
        final_selected.append((data, fname))
    
    file_to_samples = defaultdict(list)
    for data, fname in final_selected:
        file_to_samples[fname].append(data)
    
    os.makedirs(output_dir, exist_ok=True)
    for fname, samples in file_to_samples.items():
        out_path = os.path.join(output_dir, fname)
        with open(out_path, "w", encoding="utf-8") as fout:
            for entry in samples:
                fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(f"写入 {len(samples)} 条数据到 {out_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="多标签均衡采样 jsonl 数据（含主/子标签平衡，支持多进程加速）")
    parser.add_argument("--input_dir", type=str, required=True, help="包含 jsonl 文件的输入目录")
    parser.add_argument("--output_dir", type=str, required=True, help="输出采样结果的目录")
    parser.add_argument("--sample_size", type=int, default=2500, help="采样总数，默认为 2500")
    args = parser.parse_args()
    main(args.input_dir, args.output_dir, args.sample_size)