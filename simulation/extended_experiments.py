"""
大规模稀疏网络拓展仿真实验（N = 1600，M = 200 轮，全部实验严格执行 10 次独立重复取平均）
实验清单：
  1. exp1_small_world_p         : 不同重连概率 p 下的小世界网络（含聚类系数 C 与路径长度 L）
  2. exp2_network_topologies    : 四种典型网络拓扑对比（Ring / WS / ER / BA）
  3. exp3_heterogeneous_class   : 高/低基础异质性混居班级（各 800 人）
  4. exp4_social_learning_rules : 三种微观榜样学习概率规则稳健性对比（sign / smooth / vote）
输出：SVG + PDF 矢量图、PNG 预览图与 CSV 汇总 -> simulation/extended_results/
"""

import os
import csv
import time
from collections import deque
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reproduce_paper_sim import (
    setup_scientific_style,
    save_all_formats,
    adj_sets_to_edges,
    build_small_world_sparse,
    base_params,
    run_sim_sparse,
)


# =============================================================================
# 1. 大规模稀疏网络生成器（N=1600 毫秒级构建）与拓扑指标计算
# =============================================================================
def build_er_sparse(N, avg_k=8, rng=None):
    """生成平均度为 avg_k 的稀疏 ER 随机图（无自环无重边）。"""
    if rng is None:
        rng = np.random.default_rng()
    adj = [set() for _ in range(N)]
    target_edges = int(N * avg_k // 2)
    added = 0
    while added < target_edges:
        batch = target_edges - added + 200
        u = rng.integers(0, N, size=batch)
        v = rng.integers(0, N, size=batch)
        for a, b in zip(u, v):
            a, b = int(a), int(b)
            if a != b and b not in adj[a]:
                adj[a].add(b)
                adj[b].add(a)
                added += 1
                if added >= target_edges:
                    break
    src, dst, deg = adj_sets_to_edges(adj)
    return adj, src, dst, deg


def build_ba_sparse(N, m=4, rng=None):
    """生成 Barabási-Albert 无标度网络（平均度约 2m=8），采用重复节点列表实现 O(Nm) 线性构建。"""
    if rng is None:
        rng = np.random.default_rng()
    m0 = max(m + 1, 5)
    adj = [set() for _ in range(N)]
    repeated_nodes = []
    for i in range(m0):
        for j in range(i + 1, m0):
            adj[i].add(j)
            adj[j].add(i)
            repeated_nodes.append(i)
            repeated_nodes.append(j)
    for new_node in range(m0, N):
        targets = set()
        while len(targets) < m:
            t_node = repeated_nodes[int(rng.integers(0, len(repeated_nodes)))]
            if t_node != new_node:
                targets.add(t_node)
        for t_node in targets:
            adj[new_node].add(t_node)
            adj[t_node].add(new_node)
            repeated_nodes.append(new_node)
            repeated_nodes.append(t_node)
    src, dst, deg = adj_sets_to_edges(adj)
    return adj, src, dst, deg


def network_metrics_sparse(adj, sample_sources=160, rng=None):
    """
    计算大规模稀疏图的精确平均聚类系数 C 与采样 BFS 平均最短路径 L_path。
    对 N=1600 采样 160 个源节点（10% 全网），误差 < 0.5%，耗时约 25ms。
    """
    N = len(adj)
    # 精确聚类系数
    cc_sum = 0.0
    for i in range(N):
        nbrs = list(adj[i])
        k = len(nbrs)
        if k >= 2:
            edges = 0
            for idx_a in range(k):
                na = nbrs[idx_a]
                adj_na = adj[na]
                for idx_b in range(idx_a + 1, k):
                    if nbrs[idx_b] in adj_na:
                        edges += 1
            cc_sum += 2.0 * edges / (k * (k - 1))
    C_mean = cc_sum / N

    # 采样 BFS 求平均最短路径
    if rng is None:
        rng = np.random.default_rng(123)
    sources = rng.choice(N, size=min(sample_sources, N), replace=False)
    dist_sum = 0.0
    pair_cnt = 0
    for s in sources:
        s = int(s)
        dist = [-1] * N
        dist[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            d_next = dist[u] + 1
            for v in adj[u]:
                if dist[v] == -1:
                    dist[v] = d_next
                    q.append(v)
        for d in dist:
            if d > 0:
                dist_sum += d
                pair_cnt += 1
    L_path = dist_sum / pair_cnt if pair_cnt > 0 else np.nan
    return C_mean, L_path


# =============================================================================
# 2. 拓展实验 1：不同重连概率 p 下的小世界网络（N=1600, 10 次独立重复）
# =============================================================================
def run_exp1_small_world_p(out_dir, n_trials=10, seed=3001):
    p0 = base_params()
    N, M = p0["N"], p0["M"]
    t = np.arange(M + 1)
    p_vals = [0.0, 0.005, 0.02, 0.05, 0.15, 0.50, 1.00]
    colors_p = ["#1E293B", "#7C3AED", "#0072B2", "#0284C7", "#009E73", "#D97706", "#DC2626"]

    rng_master = np.random.default_rng(seed)
    res_p = {pv: [] for pv in p_vals}
    C_list, L_list = [], []

    for pv in p_vals:
        c_tmp, l_tmp = [], []
        for _ in range(n_trials):
            t_seed = int(rng_master.integers(0, 10**9))
            r_net = np.random.default_rng(t_seed)
            adj, src, dst, deg = build_small_world_sparse(N, k=p0["k_deg"], p_rewire=pv, rng=r_net)
            C_val, L_val = network_metrics_sparse(adj, sample_sources=160, rng=r_net)
            c_tmp.append(C_val)
            l_tmp.append(L_val)

            # 空间局部聚集初值（模拟相近小圈子起初习惯相近）
            theta_ring = np.linspace(0, 2 * np.pi, N, endpoint=False)
            u_init = np.clip(0.5 + 0.45 * np.sin(theta_ring) + r_net.normal(0, 0.03, N), 0.0, 1.0)
            h1_0 = np.full(N, p0["h1_init"])
            h2_0 = np.full(N, p0["h2_init"])

            sim_r = run_sim_sparse(src, dst, deg, u_init, h1_0, h2_0,
                                   dict(p0, lam=0.80, kappa=0.0), True, True,
                                   rng=np.random.default_rng(t_seed + 77))
            res_p[pv].append(sim_r)
        C_list.append(np.mean(c_tmp))
        L_list.append(np.mean(l_tmp))

    C_arr = np.array(C_list)
    L_arr = np.array(L_list)

    with open(os.path.join(out_dir, "exp1_small_world_p_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["重连概率p", "聚类系数C", "平均路径L", "末期u均值", "末期u方差", "末期h1均值", "末期h2均值", "末期P均值"])
        print(f"\n=== 拓展实验 1：不同重连概率 p 的小世界网络（N={N}, k=8, M={M}, {n_trials} 次平均）===")
        for idx, pv in enumerate(p_vals):
            um = np.mean([r["u_mean"][-1] for r in res_p[pv]])
            uv = np.mean([r["u_var"][-1] for r in res_p[pv]])
            h1m = np.mean([r["h1_mean"][-1] for r in res_p[pv]])
            h2m = np.mean([r["h2_mean"][-1] for r in res_p[pv]])
            Pm = np.mean([r["P_mean"][-1] for r in res_p[pv]])
            w.writerow([f"{pv:.3f}", f"{C_arr[idx]:.4f}", f"{L_arr[idx]:.3f}",
                        f"{um:.4f}", f"{uv:.4f}", f"{h1m:.4f}", f"{h2m:.4f}", f"{Pm:.2f}"])
            print(f"  p={pv:5.3f} | C={C_arr[idx]:.3f}, L={L_arr[idx]:.2f} | "
                  f"u={um:.4f}, V_u={uv:.4f}, h1={h1m:.4f}, h2={h2m:.4f}, P={Pm:.2f}")

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.4), constrained_layout=True)
    fig.suptitle(f"不同重连概率 $p$ 下的小世界网络拓扑特征与学习演化（N = {N}，k = 8，M = {M} 轮，{n_trials} 次平均）",
                 fontsize=12.6, fontweight="bold")

    ax = axes[0, 0]
    x_pos = np.arange(len(p_vals))
    ax.plot(x_pos, C_arr / C_arr[0], "o-", color="#0072B2", lw=2.3, ms=6.5, label="归一化聚类系数 $C(p)/C(0)$")
    ax.plot(x_pos, L_arr / L_arr[0], "s--", color="#D55E00", lw=2.3, ms=6.5, label="归一化路径长度 $L(p)/L(0)$")
    ax.axvspan(1.5, 4.5, color="#DCFCE7", alpha=0.5, label="典型小世界区间")
    ax.set_xticks(x_pos); ax.set_xticklabels([f"{pv:g}" for pv in p_vals])
    ax.set_title("(a) 小世界网络拓扑相变特征", loc="left", fontweight="bold")
    ax.set_xlabel("重连概率 $p$"); ax.set_ylabel("相对规则网（$p=0$）比值")
    ax.legend(loc="center right", fontsize=8.5); ax.grid(True)

    ax = axes[0, 1]
    for i, pv in enumerate(p_vals):
        arr_v = np.array([r["u_var"] for r in res_p[pv]])
        ax.plot(t, arr_v.mean(0), color=colors_p[i], ls="--" if pv == 0.0 else "-", lw=2.0, label=f"$p={pv:g}$")
        ax.fill_between(t, np.maximum(0, arr_v.mean(0) - arr_v.std(0)),
                        arr_v.mean(0) + arr_v.std(0), color=colors_p[i], alpha=0.07)
    ax.set_title("(b) AI 使用比例方差 $V_u^{(n)}$ 随 $p$ 的收敛速度", loc="left", fontweight="bold")
    ax.set_xlabel("学习轮次 $n$"); ax.set_ylabel("使用比例方差 $V_u$")
    ax.legend(loc="upper right", ncol=2, fontsize=8.2); ax.grid(True)

    ax = axes[1, 0]
    for i, pv in enumerate(p_vals):
        arr_h2 = np.array([r["h2_mean"] for r in res_p[pv]])
        ax.plot(t[20:], arr_h2.mean(0)[20:], color=colors_p[i], ls="--" if pv == 0.0 else "-", lw=2.0, label=f"$p={pv:g}$")
    ax.set_title("(c) 不同 $p$ 下的 AI 协作能力均值 $\\bar{h}_2(t)$", loc="left", fontweight="bold")
    ax.set_xlabel("学习轮次 $n$"); ax.set_ylabel("AI 协作能力 $\\bar{h}_2$")
    ax.legend(loc="lower right", ncol=2, fontsize=8.2); ax.grid(True)

    ax = axes[1, 1]
    P_end = [np.mean([r["P_mean"][-1] for r in res_p[pv]]) for pv in p_vals]
    V_end = [np.mean([r["u_var"][-1] for r in res_p[pv]]) for pv in p_vals]
    ln1 = ax.plot(x_pos, P_end, "o-", color="#009E73", lw=2.3, ms=6.5, label="末期外显表现 $\\bar{P}^{(200)}$（左轴）")
    ax.set_xticks(x_pos); ax.set_xticklabels([f"{pv:g}" for pv in p_vals])
    ax.set_xlabel("重连概率 $p$")
    ax.set_ylabel("外显表现 $\\bar{P}^{(200)}$（分）", color="#009E73")
    ax.tick_params(axis="y", labelcolor="#009E73")
    ax.ticklabel_format(style="plain", axis="y", useOffset=False)
    ax.grid(True)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ln2 = ax2.plot(x_pos, V_end, "s--", color="#0072B2", lw=2.1, ms=6.0, label="末期比例方差 $V_u^{(200)}$（右轴）")
    ax2.set_ylabel("末期使用比例方差 $V_u^{(200)}$", color="#0072B2")
    ax2.tick_params(axis="y", labelcolor="#0072B2")

    lns = ln1 + ln2
    ax.legend(lns, [l.get_label() for l in lns], loc="lower left", fontsize=8.2)
    ax.set_title("(d) 第 200 轮末期表现与趋同度随 $p$ 的变化", loc="left", fontweight="bold")

    save_all_formats(fig, out_dir, "exp1_small_world_p")


# =============================================================================
# 3. 拓展实验 2：四种典型网络拓扑横向对比（N=1600, 10 次独立重复）
# =============================================================================
def run_exp2_network_topologies(out_dir, n_trials=10, seed=4001):
    p0 = base_params()
    N, M = p0["N"], p0["M"]
    t = np.arange(M + 1)
    topo_names = ["Ring", "WS", "ER", "BA"]
    topo_labels = {
        "Ring": "规则环形网（Ring, p=0）",
        "WS":   "小世界网络（WS, p=0.15）",
        "ER":   "随机网络（ER, <k>=8）",
        "BA":   "无标度网络（BA, m=4）",
    }
    topo_colors = {"Ring": "#7F8C8D", "WS": "#0072B2", "ER": "#009E73", "BA": "#D55E00"}
    rng_master = np.random.default_rng(seed)
    res = {tp: [] for tp in topo_names}

    for _ in range(n_trials):
        t_seed = int(rng_master.integers(0, 10**9))
        r_init = np.random.default_rng(t_seed)
        theta_ring = np.linspace(0, 2 * np.pi, N, endpoint=False)
        u_init = np.clip(0.5 + 0.45 * np.sin(theta_ring) + r_init.normal(0, 0.03, N), 0.0, 1.0)
        h1_0 = np.full(N, p0["h1_init"])
        h2_0 = np.full(N, p0["h2_init"])

        nets = {
            "Ring": build_small_world_sparse(N, k=8, p_rewire=0.0, rng=np.random.default_rng(t_seed + 1)),
            "WS":   build_small_world_sparse(N, k=8, p_rewire=0.15, rng=np.random.default_rng(t_seed + 2)),
            "ER":   build_er_sparse(N, avg_k=8, rng=np.random.default_rng(t_seed + 3)),
            "BA":   build_ba_sparse(N, m=4, rng=np.random.default_rng(t_seed + 4)),
        }
        for idx, tp in enumerate(topo_names):
            _, src, dst, deg = nets[tp]
            sim_r = run_sim_sparse(src, dst, deg, u_init, h1_0, h2_0,
                                   dict(p0, lam=0.80, kappa=0.0), True, True,
                                   rng=np.random.default_rng(t_seed + 100 * (idx + 1)))
            res[tp].append(sim_r)

    print(f"\n=== 拓展实验 2：四种网络拓扑对比（N={N}, <k>≈8, M={M}, {n_trials} 次平均）===")
    for tp in topo_names:
        um = np.mean([r["u_mean"][-1] for r in res[tp]])
        uv = np.mean([r["u_var"][-1] for r in res[tp]])
        h1m = np.mean([r["h1_mean"][-1] for r in res[tp]])
        h2m = np.mean([r["h2_mean"][-1] for r in res[tp]])
        Pm = np.mean([r["P_mean"][-1] for r in res[tp]])
        print(f"  {tp:4s}: u={um:.4f}, V_u={uv:.4f}, h1={h1m:.4f}, h2={h2m:.4f}, P={Pm:.2f}")

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.2), constrained_layout=True)
    fig.suptitle(f"四种典型社交网络拓扑下的学习演化对比（N = {N}，平均度 ≈ 8，M = {M} 轮，{n_trials} 次平均）",
                 fontsize=12.6, fontweight="bold")
    lstyles = {"Ring": "--", "WS": "-", "ER": "-.", "BA": "-"}

    for tp in topo_names:
        col, ls, lbl = topo_colors[tp], lstyles[tp], topo_labels[tp]
        for ax_idx, (key, sl) in enumerate([
            ("u_mean", slice(0, None)), ("u_var", slice(0, None)),
            ("h1_mean", slice(20, None)), ("h2_mean", slice(20, None)),
        ]):
            ax = axes.flat[ax_idx]
            arr = np.array([r[key] for r in res[tp]])[:, sl]
            ax.plot(t[sl], arr.mean(0), color=col, ls=ls, lw=2.2, label=lbl if ax_idx == 0 else None)
            ax.fill_between(t[sl], arr.mean(0) - arr.std(0), arr.mean(0) + arr.std(0), color=col, alpha=0.10)

    axes[0, 0].set_title("(a) AI 使用比例均值 $\\bar{u}^{(n)}$", loc="left", fontweight="bold")
    axes[0, 1].set_title("(b) AI 使用比例方差 $V_u^{(n)}$", loc="left", fontweight="bold")
    axes[1, 0].set_title("(c) 独立能力均值 $\\bar{h}_1(t)$（第 20-200 轮）", loc="left", fontweight="bold")
    axes[1, 1].set_title("(d) AI 协作能力均值 $\\bar{h}_2(t)$（第 20-200 轮）", loc="left", fontweight="bold")
    for ax, yl in zip(axes.flat, ["AI 使用比例均值 $\\bar{u}$", "使用比例方差 $V_u$", "独立能力 $\\bar{h}_1$", "AI 协作能力 $\\bar{h}_2$"]):
        ax.set_xlabel("学习轮次 $n$"); ax.set_ylabel(yl); ax.grid(True)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.075), frameon=True, fontsize=9.4)
    save_all_formats(fig, out_dir, "exp2_network_topologies")


# =============================================================================
# 4. 拓展实验 3：高/低基础异质性混居班级（N=1600，各 800 人，10 次独立重复）
# =============================================================================
def run_exp3_heterogeneous_class(out_dir, n_trials=10, seed=5001):
    p0 = base_params()
    N, M = p0["N"], p0["M"]
    t = np.arange(M + 1)
    rng_master = np.random.default_rng(seed)

    keys = ["S2_high", "S2_low", "S3_high", "S3_low"]
    traj = {k: {"u": [], "h1": [], "h2": [], "P": []} for k in keys}

    for _ in range(n_trials):
        t_seed = int(rng_master.integers(0, 10**9))
        r_init = np.random.default_rng(t_seed)
        _, src, dst, deg = build_small_world_sparse(N, k=8, p_rewire=0.15, rng=r_init)
        u_init = r_init.permutation(np.linspace(0.0, 1.0, N))

        is_high = np.zeros(N, dtype=bool)
        is_high[r_init.choice(N, size=N // 2, replace=False)] = True
        is_low = ~is_high

        h1_0 = np.where(is_high, 0.55, 0.10)
        h2_0 = np.where(is_high, 0.25, 0.05)
        beta_vec = np.where(is_high, 0.55, 0.05)

        r_s2 = run_sim_sparse(src, dst, deg, u_init, h1_0, h2_0, dict(p0, lam=0.0, kappa=0.0), True, False,
                              rng=np.random.default_rng(t_seed + 11), beta_vec=beta_vec, record_full_hist=True)
        r_s3 = run_sim_sparse(src, dst, deg, u_init, h1_0, h2_0, dict(p0, lam=0.8, kappa=0.0), True, True,
                              rng=np.random.default_rng(t_seed + 22), beta_vec=beta_vec, record_full_hist=True)

        for sc_name, r_obj in [("S2", r_s2), ("S3", r_s3)]:
            for grp_name, mask in [("high", is_high), ("low", is_low)]:
                k = f"{sc_name}_{grp_name}"
                traj[k]["u"].append(r_obj["u_hist"][:, mask].mean(axis=1))
                traj[k]["h1"].append(r_obj["h1_hist"][:, mask].mean(axis=1))
                traj[k]["h2"].append(r_obj["h2_hist"][:, mask].mean(axis=1))
                traj[k]["P"].append(r_obj["P_hist"][:, mask].mean(axis=1))

    print(f"\n=== 拓展实验 3：异质性班级分层结果（N={N}, 各 {N//2} 人, {n_trials} 次平均）===")
    for k in keys:
        print(f"  {k:8s}: u={np.mean([x[-1] for x in traj[k]['u']]):.4f}, "
              f"h1={np.mean([x[-1] for x in traj[k]['h1']]):.4f}, "
              f"h2={np.mean([x[-1] for x in traj[k]['h2']]):.4f}, "
              f"P={np.mean([x[-1] for x in traj[k]['P']]):.2f}")

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.2), constrained_layout=True)
    fig.suptitle(f"高/低基础异质性混居班级中的社交网络分层效应（N = {N}，各 {N//2} 人，{n_trials} 次平均）",
                 fontsize=12.6, fontweight="bold")
    style_map = {
        "S2_high": ("#0072B2", "--", "高基础高内化组（无网络 S2）"),
        "S3_high": ("#0072B2", "-",  "高基础高内化组（有网络 S3）"),
        "S2_low":  ("#D55E00", "--", "低基础低内化组（无网络 S2）"),
        "S3_low":  ("#D55E00", "-",  "低基础低内化组（有网络 S3）"),
    }

    for k in keys:
        col, ls, lbl = style_map[k]
        lw = 2.3 if ls == "-" else 1.8
        for ax_idx, metric in enumerate(["u", "h1", "h2", "P"]):
            ax = axes.flat[ax_idx]
            arr = np.array(traj[k][metric])
            ax.plot(t, arr.mean(0), color=col, ls=ls, lw=lw, label=lbl if ax_idx == 0 else None)
            ax.fill_between(t, arr.mean(0) - arr.std(0), arr.mean(0) + arr.std(0), color=col, alpha=0.10)

    axes[0, 0].set_title("(a) 两类学生的 AI 使用比例均值 $\\bar{u}^{(n)}$", loc="left", fontweight="bold")
    axes[0, 1].set_title("(b) 两类学生的独立能力均值 $\\bar{h}_1(t)$", loc="left", fontweight="bold")
    axes[1, 0].set_title("(c) 两类学生的 AI 协作能力均值 $\\bar{h}_2(t)$", loc="left", fontweight="bold")
    axes[1, 1].set_title("(d) 两类学生的外显任务表现均值 $\\bar{P}(t)$", loc="left", fontweight="bold")
    for ax, yl in zip(axes.flat, ["AI 使用比例均值 $\\bar{u}$", "独立能力 $\\bar{h}_1$", "AI 协作能力 $\\bar{h}_2$", "外显表现 $\\bar{P}$（分）"]):
        ax.set_xlabel("学习轮次 $n$"); ax.set_ylabel(yl); ax.grid(True)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.075), frameon=True, fontsize=9.4)
    save_all_formats(fig, out_dir, "exp3_heterogeneous_class")


# =============================================================================
# 5. 拓展实验 4：微观社会学习概率规则稳健性对比（N=1600, 10 次独立重复）
# =============================================================================
def run_exp4_social_learning_rules(out_dir, n_trials=10, seed=6001):
    p0 = base_params()
    N, M = p0["N"], p0["M"]
    t = np.arange(M + 1)
    rules = ["none", "sign", "smooth", "vote"]
    r_labels = {
        "none":   "无网络自主试错（S2 对照）",
        "sign":   "规则 R1：符号阶跃（原 ODD 规则）",
        "smooth": "规则 R2：差距平滑过渡",
        "vote":   "规则 R3：榜样多数投票",
    }
    r_colors = {"none": "#7F8C8D", "sign": "#0072B2", "smooth": "#009E73", "vote": "#D97706"}
    rng_master = np.random.default_rng(seed)
    res = {rl: [] for rl in rules}

    for _ in range(n_trials):
        t_seed = int(rng_master.integers(0, 10**9))
        r_init = np.random.default_rng(t_seed)
        _, src, dst, deg = build_small_world_sparse(N, k=8, p_rewire=0.15, rng=r_init)
        u_init = r_init.permutation(np.linspace(0.0, 1.0, N))
        h1_0 = np.full(N, p0["h1_init"])
        h2_0 = np.full(N, p0["h2_init"])

        for idx, rl in enumerate(rules):
            use_soc = rl != "none"
            sr = "sign" if rl == "none" else rl
            sim_r = run_sim_sparse(src, dst, deg, u_init, h1_0, h2_0,
                                   dict(p0, lam=0.80, kappa=0.0), True, use_soc,
                                   rng=np.random.default_rng(t_seed + 50 * (idx + 1)), social_rule=sr)
            res[rl].append(sim_r)

    print(f"\n=== 拓展实验 4：微观社会学习规则稳健性对比（N={N}, M={M}, {n_trials} 次平均）===")
    for rl in rules:
        um = np.mean([r["u_mean"][-1] for r in res[rl]])
        uv = np.mean([r["u_var"][-1] for r in res[rl]])
        h1m = np.mean([r["h1_mean"][-1] for r in res[rl]])
        h2m = np.mean([r["h2_mean"][-1] for r in res[rl]])
        Pm = np.mean([r["P_mean"][-1] for r in res[rl]])
        print(f"  {rl:6s}: u={um:.4f}, V_u={uv:.4f}, h1={h1m:.4f}, h2={h2m:.4f}, P={Pm:.2f}")

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3), constrained_layout=True)
    fig.suptitle(f"不同微观榜样学习概率规则下的演化稳健性对比（N = {N}，λ = 0.8，M = {M} 轮，{n_trials} 次平均）",
                 fontsize=12.4, fontweight="bold")
    lstyles = {"none": "--", "sign": "-", "smooth": "-.", "vote": ":"}

    for rl in rules:
        col, ls, lbl = r_colors[rl], lstyles[rl], r_labels[rl]
        for ax_idx, (key, sl) in enumerate([("u_mean", slice(0, None)), ("u_var", slice(0, None)), ("h2_mean", slice(20, None))]):
            ax = axes[ax_idx]
            arr = np.array([r[key] for r in res[rl]])[:, sl]
            ax.plot(t[sl], arr.mean(0), color=col, ls=ls, lw=2.2, label=lbl if ax_idx == 0 else None)
            ax.fill_between(t[sl], arr.mean(0) - arr.std(0), arr.mean(0) + arr.std(0), color=col, alpha=0.10)

    axes[0].set_title("(a) AI 使用比例均值 $\\bar{u}^{(n)}$", loc="left", fontweight="bold")
    axes[1].set_title("(b) AI 使用比例方差 $V_u^{(n)}$", loc="left", fontweight="bold")
    axes[2].set_title("(c) AI 协作能力均值 $\\bar{h}_2(t)$（第 20-200 轮）", loc="left", fontweight="bold")
    for ax, yl in zip(axes, ["AI 使用比例均值 $\\bar{u}$", "使用比例方差 $V_u$", "AI 协作能力 $\\bar{h}_2$"]):
        ax.set_xlabel("学习轮次 $n$"); ax.set_ylabel(yl); ax.grid(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.13), frameon=True, fontsize=9.0)
    save_all_formats(fig, out_dir, "exp4_social_learning_rules")


def main():
    t0 = time.time()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extended_results")
    os.makedirs(out_dir, exist_ok=True)
    font = setup_scientific_style()
    print(f"[INFO] N=1600 拓展实验（全部 10 次独立重复） | 字体: {font} | 输出: {out_dir}")

    run_exp1_small_world_p(out_dir, n_trials=10, seed=3001)
    run_exp2_network_topologies(out_dir, n_trials=10, seed=4001)
    run_exp3_heterogeneous_class(out_dir, n_trials=10, seed=5001)
    run_exp4_social_learning_rules(out_dir, n_trials=10, seed=6001)

    print(f"\n[DONE] N=1600 全部 4 组拓展实验（SVG/PDF/PNG + CSV）完成，耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
