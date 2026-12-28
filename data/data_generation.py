import numpy as np
import pandas as pd
import math
import hashlib
import json
from pathlib import Path


def get_deterministic_seed(prob, n, dist, inst_id):
    seed_str = f"{prob}_{n}_{dist}_{inst_id}"
    return int(hashlib.md5(seed_str.encode('utf-8')).hexdigest(), 16) % (2 ** 32)


def generate_all_instances():
    # ==========================================
    # 1. 基础算例参数设定 (Base Testbed)
    # ==========================================
    problems = ['P3', 'P4']
    n_list = [20, 50, 100, 200]
    Wd_list = [0.25, 0.35, 0.45]
    v_list = [1.5, 2.0, 3.0]
    dist_list = ['Uniform', 'Right-skewed', 'Left-skewed']
    num_instances = 10

    all_instances = []

    print("开始生成基础算例 (Base Testbed)...")
    for prob in problems:
        for n in n_list:
            for dist in dist_list:
                for inst_id in range(1, num_instances + 1):

                    # 设定固定的随机数种子
                    seed = get_deterministic_seed(prob, n, dist, inst_id)
                    np.random.seed(seed)

                    # 生成 p_j
                    if prob == 'P3':
                        p_j = np.full(n, 15)
                    else:
                        p_j = np.random.randint(5, 26, size=n)

                    # 生成独立的 w_j
                    if dist == 'Uniform':
                        w_j = np.random.uniform(0.05, 0.6, size=n)
                    elif dist == 'Right-skewed':
                        w_j = np.random.beta(2, 5, size=n) * 0.55 + 0.05
                    elif dist == 'Left-skewed':
                        w_j = np.random.beta(5, 2, size=n) * 0.55 + 0.05

                    # 遍历车辆参数
                    for Wd in Wd_list:
                        for v in v_list:
                            T_d = 2 * math.ceil(np.sum(p_j) / n)
                            T_t = v * T_d

                            all_instances.append({
                                'Testbed': 'Base',
                                'Problem': prob,
                                'n': n,
                                'Distribution': dist,
                                'Wt': 1.0,
                                'Wd': Wd,
                                'v': v,
                                'Instance_ID': inst_id,
                                'T_d': T_d,
                                'T_t': float(T_t),
                                'p_j': p_j.tolist(),
                                'w_j': np.round(w_j, 4).tolist()
                            })

    # ==========================================
    # 2. 相关性压力测试算例设定 (Correlated Testbed)
    # ==========================================
    print("开始生成相关性压力测试算例 (Correlated Testbed)...")
    correlated_Wd = Wd_list[1]
    correlated_v = 2.0

    for n in n_list:
        for inst_id in range(1, num_instances + 1):
            # 设定固定的随机数种子 (标识为 Correlated)
            seed = get_deterministic_seed('P4', n, 'Correlated', inst_id)
            np.random.seed(seed)

            # 生成 p_j (P4)
            p_j = np.random.randint(5, 26, size=n)

            # 引入 Uniform 噪声 epsilon
            epsilon = np.random.uniform(-0.02, 0.02, size=n)

            # 线性映射公式生成正相关 w_j
            w_j_raw = ((p_j - 5) / 20) * 0.55 + 0.05 + epsilon

            # 使用 np.clip 完美实现公式中的 min(0.6, max(0.05, ...)) 截断
            w_j = np.clip(w_j_raw, 0.05, 0.6)

            # 计算时间和周期
            T_d = 2 * math.ceil(np.sum(p_j) / n)
            T_t = correlated_v * T_d

            all_instances.append({
                'Testbed': 'Correlated',
                'Problem': 'P4',
                'n': n,
                'Distribution': 'Correlated',
                'Wt': 1.0,
                'Wd': correlated_Wd,
                'v': correlated_v,
                'Instance_ID': inst_id,
                'T_d': T_d,
                'T_t': float(T_t),
                'p_j': p_j.tolist(),
                'w_j': np.round(w_j, 4).tolist()
            })

    # ==========================================
    # 3. 不同生产与配送时间比例 (Time Ratio Testbed)
    # ==========================================
    print("开始生成不同生产与配送时间比例算例 (Time Ratio Testbed)...")

    # 复用主体算例中的工件数据，High 水平已经包含在 Base 中。
    # 使用保存后的四位小数重量判定无人机配送资格。
    selected_base = [inst for inst in all_instances
                     if inst['Testbed'] == 'Base'
                     and inst['Distribution'] == 'Uniform'
                     and inst['Wd'] == Wd_list[1]
                     and inst['v'] == 2.0]

    for inst in selected_base:
        p_j = np.array(inst['p_j'])
        w_j = np.array(inst['w_j'])

        if inst['Problem'] == 'P3':
            T_d_list = [('High', 45), ('Low', 15)]
        else:
            eligible = w_j <= inst['Wd']
            p_min = int(np.min(p_j[eligible])) if np.any(eligible) else int(np.min(p_j))
            T_d_list = [('High', 3 * math.ceil(np.sum(p_j) / inst['n'])),
                        ('Low', p_min)]

        for level, T_d in T_d_list:
            new_inst = inst.copy()
            new_inst.update({
                'Testbed': 'Time_Ratio',
                'Time_Level': level,
                'T_d': T_d,
                'T_t': float(inst['v'] * T_d)
            })
            all_instances.append(new_inst)

    # ==========================================
    # 4. 紧实例扰动算例 (Perturbed Testbed, P4)
    # ==========================================
    print("开始生成紧实例扰动算例 (Perturbed Testbed)...")
    delta_list = [0.05, 0.10]
    epsilon = 0.01
    n = 20

    # Remark 1: epsilon = 0.01, n = 7
    p_1 = np.array([epsilon, 1, epsilon, epsilon, epsilon, 1, 1 + 2 * epsilon])
    w_1 = np.array([1, 3, 3, 2, 2, 2, 2], dtype=float)

    # Remark 3: n = 20; 使用调整后的 Wd 保持所有工件均可由无人机配送。
    p_3 = np.array([1 / (n - 1) ** 3] * (n - 1) + [1.0])
    w_3 = np.array([1 / (n - 1)] * (n - 1) + [1 / (2 * (n - 1))])

    examples = [
        (1, p_1, w_1, 7.0, 1.5, 3.0, epsilon),
        (3, p_3, w_3, 1.0, 1.1 / (n - 1), 1.0, 2 / n)
    ]

    for remark, p_original, w_original, Wt, Wd, T_t, T_d in examples:
        n = len(p_original)
        for delta in delta_list:
            for inst_id in range(1, num_instances + 1):
                # 不同紧实例、扰动水平和实例编号采用不同固定种子。
                seed = get_deterministic_seed('P4', n, f'Perturbed_R{remark}_{delta}', inst_id)
                np.random.seed(seed)

                xi = np.random.uniform(-delta, delta, size=n)
                eta = np.random.uniform(-delta, delta, size=n)
                p_j = p_original * (1 + xi)
                w_j = w_original * (1 + eta)

                # Remark 1: 唯一可由无人机配送的工件保持原加工时间，
                # 从而保证 p_min >= T_d。
                if remark == 1:
                    p_j[0] = p_original[0]

                all_instances.append({
                    'Testbed': 'Perturbed',
                    'Problem': 'P4',
                    'n': n,
                    'Distribution': 'Perturbed',
                    'Wt': Wt,
                    'Wd': Wd,
                    'v': float(T_t / T_d),
                    'Instance_ID': inst_id,
                    'T_d': T_d,
                    'T_t': T_t,
                    # 保留完整精度，不对扰动数据进行四位小数截断。
                    'p_j': p_j.tolist(),
                    'w_j': w_j.tolist(),
                    'Remark': remark,
                    'Perturbation': delta
                })

    return pd.DataFrame(all_instances)


def save_instances(dataset_df, output_dir=None):
    # 默认保存到脚本所在目录，避免从其他目录运行时写错位置。
    output_dir = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parent
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保留旧文件名和原有 JSON records 格式；新增算例单独保存。
    base_columns = ['Testbed', 'Problem', 'n', 'Distribution', 'Wt', 'Wd', 'v',
                    'Instance_ID', 'T_d', 'T_t', 'p_j', 'w_j']
    groups = [
        ('Base', 'P3', 'base_instances_P3.json', [], 1080),
        ('Base', 'P4', 'base_instances_P4.json', [], 1080),
        ('Correlated', 'P4', 'correlated_instances_P4.json', [], 40),
        ('Time_Ratio', 'P3', 'time_ratio_instances_P3.json', ['Time_Level'], 80),
        ('Time_Ratio', 'P4', 'time_ratio_instances_P4.json', ['Time_Level'], 80),
        ('Perturbed', 'P4', 'perturbed_instances_P4.json', ['Remark', 'Perturbation'], 40)
    ]
    assert len(dataset_df) == 2400

    for testbed, prob, filename, extra_columns, expected in groups:
        group = dataset_df[(dataset_df['Testbed'] == testbed) & (dataset_df['Problem'] == prob)]
        group = group[base_columns + extra_columns].copy()
        assert len(group) == expected, (filename, len(group), expected)
        if 'Remark' in group:
            group['Remark'] = group['Remark'].astype(int)
        # 原有文件的记录数组结构不变。json.dump 保留浮点数精度。
        with (output_dir / filename).open('w', encoding='utf-8') as f:
            json.dump(group.to_dict(orient='records'), f, indent=4, allow_nan=False)
        print(f"- {filename}: {len(group)} 个")


if __name__ == "__main__":
    dataset_df = generate_all_instances()
    print(f"数据生成完毕！总算例数: {len(dataset_df)} (预期 2400)")
    save_instances(dataset_df)
    print("数据已成功分类保存。")
