import pickle
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict


# 定义分段规则
# category: 1： 栈关键词全满足；0：栈关键词满足一个即可
STAGE_KEYWORDS = {
    "RMSNorm":      {"category":[0], "stack":["RMSNorm"], "event":["pow", "mean", "add", "mul", "rsqrt"]},
    "Attn_proj":    {"category":[1], "stack":["linear", "Attention"], "event":["view", "transpose", "addmm", "mm"]},
    "RoPE":         {"category":[0], "stack":["apply_rotary"], "event":["unsqueeze", "mul", "cat", "add", "slice", "neg"]},
    "Attntion":     {"category":[0], "stack":["scaled_dot"], "event":["empty", "transpose"]},
    "FFN_proj":     {"category":[1], "stack":["MLP", "linear"], "event":["transpose", "view", "mm"]},
    "FFN_act":      {"category":[0], "stack":["MLP"], "event":["silu", ":mul"]},
    "residual_add": {"category":[0], "stack":["DecoderLayer"], "event":["add"]},
    "kv_cache":     {"category":[0], "stack":["update"], "event":[":"]},
    "Other":        {"category":[0], "stack":[], "event":[]}  # 未匹配的事件归入此类
}

STAGES = ["RMSNorm",  "Attn_proj", "RoPE", "Attntion", "FFN_proj", "FFN_act", "residual_add", "kv_cache"]

def classify_event(event):
    stack_str = " ".join(event.stack) if hasattr(event, 'stack') else ""
    for stage, keywords in STAGE_KEYWORDS.items():
        if keywords["category"] == 0:
            if any(stk_kw in stack_str for stk_kw in keywords["stack"]) and any(e_kw in event.name for e_kw in keywords["event"]):
                return stage
        else:
            if all(stk_kw in stack_str for stk_kw in keywords["stack"]) and any(e_kw in event.name for e_kw in keywords["event"]):
                return stage
    
    return "Other"

def summarize(pkl_path):
    with open(pkl_path, "rb") as f:
        events = pickle.load(f)
    
    stage_time = {s: 0 for s in STAGES}
    
    for event in events:
        stage = classify_event(event)
        if stage != "Other":
            stage_time[stage] += event.cuda_time_total   # 单位：微秒
    
    total = sum(stage_time.values())
    print(f"\n{'阶段':<15} {'CUDA 耗时 (ms)':>15} {'占比':>8}")
    print("-" * 42)
    for stage, t in stage_time.items():
        print(f"{stage:<15} {t/1000:>15.2f} {t/total*100:>7.1f}%")
    print(f"{'合计':<15} {total/1000:>15.2f} {'100.0%':>8}")
    
    return stage_time


def analyze_all_profiles(pkl_params):
    """分析目录下所有的 .pkl 文件"""
    # 存储结果
    results = []
    
    for bs, pl in pkl_params:
        pkl_path = f"profile_bs{bs}_len{pl}.pkl"
        
        # 各阶段用时
        stage_time = summarize(pkl_path)
        
        # 存储结果
        result = {
            'batch_size': bs,
            'prompt_len': pl,
            'stage_time_ms': {stage: t/1000.0 for stage, t in stage_time.items()},
            'total_ms': sum(stage_time.values()) / 1000.0   # ms
        }
        results.append(result)
    
    return results

def satges_plot(results, fix_param='batch_size', sort_param="prompt_len", fixed_value=1, title="decoding"):
    """绘制固定 batch_size 下，不同 prompt_len 的堆叠柱状图 + 总耗时折线图"""
    # 筛选固定fix_param的数据
    filtered = [r for r in results if r[fix_param] == fixed_value]
    
    # 按sort_param排序
    filtered.sort(key=lambda x: x[sort_param])
    
    # 准备数据
    x_data = [r[sort_param] for r in filtered]
    stages = STAGES

    # 总耗时
    total_times = [r['total_ms'] for r in filtered]
        
    # 计算各阶段占比（百分比）
    stage_percentages = {stage: [] for stage in stages}
    for i, total in enumerate(total_times):
        if total > 0:
            for stage in stages:
                pct = (filtered[i]['stage_time_ms'][stage] / total) * 100
                stage_percentages[stage].append(pct)
        else:
            for stage in stages:
                stage_percentages[stage].append(0)
    
    # 创建图表
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    # 绘制堆叠柱状图（百分比）
    x = np.arange(len(x_data))
    bottom = np.zeros(len(x_data))
    
    deep_colors = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e', '#9467bd', 
                   '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    colors = deep_colors[:len(stages)]
    
    # 固定柱状图宽度
    bar_width = 0.6
    
    for idx, (stage, color) in enumerate(zip(stages, colors)):
        values = stage_percentages[stage]
        bars = ax1.bar(x, values, width=bar_width, bottom=bottom, 
                       label=stage, color=color, alpha=0.85, edgecolor='black', linewidth=0.5)
        bottom += values
    
    # 设置左轴（柱状图）- 百分比
    ax1.set_xlabel(sort_param, fontsize=12, fontweight='bold', color='black')
    ax1.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold', color='black')
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_data, color='black')
    ax1.tick_params(axis='y', labelcolor='black')
    ax1.tick_params(axis='x', labelcolor='black')
    ax1.grid(True, alpha=0.3, axis='y', color='gray', linestyle='--')
    
    # 创建右轴（折线图）- 总耗时
    ax2 = ax1.twinx()
    line = ax2.plot(x, total_times, 'o-', linewidth=2.5, markersize=8, 
                    label='Total Time', color='#000000', markerfacecolor='#ff4444', 
                    markeredgecolor='black', markeredgewidth=1)
    ax2.set_ylabel('Total Time (ms)', fontsize=12, fontweight='bold', color='black')
    ax2.tick_params(axis='y', labelcolor='black')
    
    # 在折线图上添加数值标签
    for i, (x_pos, total) in enumerate(zip(x, total_times)):
        ax2.text(x_pos, total + max(total_times) * 0.02, f'{total:.1f}', 
                ha='center', fontsize=9, color='#d62728', weight='bold')
    
    # 标题
    ax1.set_title(title, fontsize=14, fontweight='bold', color='black', pad=15)
    
    # 合并图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    legend = ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', 
                        fontsize=10, framealpha=0.95)
    for text in legend.get_texts():
        text.set_color('black')
    legend.get_frame().set_edgecolor('black')
    legend.get_frame().set_linewidth(1.5)
    legend.get_frame().set_facecolor('white')
    
    # 调整Y轴范围
    ax1.set_ylim(0, 105)
    
    plt.tight_layout()
    plt.savefig(f'performance_by_{fix_param}.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    print(f"图表已保存: performance_by_{fix_param}.png")


def print_summary_table(results):
    """打印所有实验结果的汇总表格"""
    print("\n" + "=" * 100)
    print("实验结果汇总表")
    print("=" * 100)
    
    # 按 batch_size 和 prompt_len 排序
    sorted_results = sorted(results, key=lambda x: (x['batch_size'], x['prompt_len']))
    
    # 打印表头
    headers = ['Batch', 'Prompt', 'Total'] + STAGES
    print(f"{headers[0]:>5} {headers[1]:>6} {headers[2]:>10}", end='')
    for h in headers[3:]:
        print(f" {h:>12}", end='')
    print()
    print("-" * (5 + 6 + 10 + 12 * len(headers[3:])))
    
    # 打印数据行
    for r in sorted_results:
        print(f"{r['batch_size']:>5} {r['prompt_len']:>6} {r['total_ms']:>10.2f}", end='')
        for stage in STAGES:
            time_ms = r['stage_time_ms'].get(stage, 0)
            print(f" {time_ms:>12.2f}", end='')
        print()
    
    print("=" * 100)


if __name__ == "__main__":
    # 分析所有 .pkl 文件
    pkl_params = [(1,64),(1,128),(1,256),(1,512),(1,1024),(4,256),(8,256)]
    results = analyze_all_profiles(pkl_params=pkl_params)
    
    # 打印汇总表格
    print_summary_table(results)
    
    # 绘制图表1：固定 batch_size=1，不同 prompt_len
    satges_plot(results, fix_param='batch_size', sort_param="prompt_len", fixed_value=1, title="stages time")
    
    # 绘制图表2：固定 prompt_len=256，不同 batch_size
    satges_plot(results, fix_param="prompt_len", sort_param='batch_size', fixed_value=256, title="stages time")
    
