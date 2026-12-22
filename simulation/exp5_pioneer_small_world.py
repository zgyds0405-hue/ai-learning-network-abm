"""
拓展实验 5：局部先驱扩散（打破信息茧房）情景下，不同重连概率 p 的小世界网络对比
规模：N = 1600 学习者（k = 8），M = 200 轮，严格 10 次独立重复取平均。
机制：严格沿用 ODD 方程 (1)-(12)，令社会领先容差 theta = 0（仅当低于朋友圈均值时产生紧迫感）；
      全校 95% 学生初始处于传统低 AI 茧房（u=0.05），仅局部相邻 5%（80 人实验班）为高效先驱（u=0.65）。
输出：SVG + PDF 矢量图、PNG 预览图与 CSV 汇总 -> simulation/extended_results/
"""

import os
import csv
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reproduce_paper_sim import (
    setup_scientific_style,
    save_all_formats,
    build_small_world_sparse,
    base_params,
    run_sim_sparse,
)
from extended_experiments import network_metrics_sparse


def run_exp5_pioneer_diffusion(out_dir, n_trials=10, seed=7001):
    p0 = base_params()
    N, M = p0["N"], p0["M"]
    t = np.arange(M + 1)

    p_vals = [0.0, 0.005, 0.02, 0.05, 0.15, 0.50, 1.00]
    colors_p = ["#1E293B", "#7C3AED", "#0072B2", "#0284C7", "#009E73", "#D97706", "#DC2626"]

    # 严格 ODD 参数：仅将 theta 设为 0.0（落后于朋友圈均值才打破茧房），eta=0.10, lam=0.90, kappa=0.20
    sim_params = dict(
        p0,
        theta=0.0,
        lam=0.90,
        kappa=0.20,
        eta=0.10,
        delta_P=0.5,
    )

    n_pioneers = int(0.05 * N)  # 80 名连续相邻的先驱节点（实验班）
    rng_master = np.random.default_rng(seed)

    adopt_curves = {pv: [] for pv in p_vals}   # u_i >= 0.30 的采纳比例
    u_curves = {pv: [] for pv in p_vals}
    h1_curves = {pv: [] for pv in p_vals}
    h2_curves = {pv: [] for pv in p_vals}
    P_curves = {pv: [] for pv in p_vals}
    T50_list = {pv: [] for pv in p_vals}       # 采纳率首次达到 50% 的轮次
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

            # 95% 传统低 AI 茧房 + 5% 局部连续先驱者
            u_init = np.full(N, 0.05)
            h1_0 = np.full(N, 0.20)
            h2_0 = np.full(N, 0.05)

            u_init[:n_pioneers] = 0.65
            h1_0[:n_pioneers] = 0.25
            h2_0[:n_pioneers] = 0.50

            sim_r = run_sim_sparse(
                src, dst, deg, u_init, h1_0, h2_0, sim_params,
                allow_adjust=True, use_social=True,
                rng=np.random.default_rng(t_seed + 99),
                record_full_hist=True,
            )
            adopt = (sim_r["u_hist"] >= 0.30).mean(axis=1)
            adopt_curves[pv].append(adopt)
            u_curves[pv].append(sim_r["u_mean"])
            h1_curves[pv].append(sim_r["h1_mean"])
            h2_curves[pv].append(sim_r["h2_mean"])
            P_curves[pv].append(sim_r["P_mean"])

            hit = np.where(adopt >= 0.50)[0]
            T50_list[pv].append(float(hit[0]) if len(hit) > 0 else float(M))

        C_list.append(np.mean(c_tmp))
        L_list.append(np.mean(l_tmp))

    C_arr = np.array(C_list)
    L_arr = np.array(L_list)

    # 保存 CSV 汇总
    csv_path = os.path.join(out_dir, "exp5_pioneer_small_world_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([
            "重连概率p", "聚类系数C", "平均路径L",
            "第100轮采纳率", "第200轮采纳率", "半数采纳轮次T50",
            "第100轮h2", "第200轮h2", "第100轮P", "第200轮P"
        ])
        print(f"\n=== 拓展实验 5：局部先驱扩散（打破信息茧房，N={N}, M={M}, {n_trials} 次平均）===")
        for idx, pv in enumerate(p_vals):
            ad100 = np.mean([a[100] for a in adopt_curves[pv]])
            ad200 = np.mean([a[-1] for a in adopt_curves[pv]])
            t50 = np.mean(T50_list[pv])
            h2_100 = np.mean([x[100] for x in h2_curves[pv]])
            h2_200 = np.mean([x[-1] for x in h2_curves[pv]])
            P_100 = np.mean([x[100] for x in P_curves[pv]])
            P_200 = np.mean([x[-1] for x in P_curves[pv]])
            w.writerow([
                f"{pv:.3f}", f"{C_arr[idx]:.4f}", f"{L_arr[idx]:.2f}",
                f"{ad100:.4f}", f"{ad200:.4f}", f"{t50:.1f}",
                f"{h2_100:.4f}", f"{h2_200:.4f}", f"{P_100:.2f}", f"{P_200:.2f}"
            ])
            print(f"  p={pv:5.3f} | L={L_arr[idx]:6.2f} | 采纳率(100/200)={ad100*100:5.1f}%/{ad200*100:5.1f}% | "
                  f"T50={t50:5.1f} | h2(200)={h2_200:.4f} | P(100/200)={P_100:.2f}/{P_200:.2f}")

    # 绘制 2x2 科研矢量图
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.5), constrained_layout=True)
    fig.suptitle(f"局部先驱扩散（打破信息茧房）情景下不同重连概率 $p$ 的小世界效应（N = {N}，{n_trials} 次平均）",
                 fontsize=12.6, fontweight="bold")

    # (a) 高效习惯采纳率（u >= 0.30 占比）
    ax = axes[0, 0]
    for i, pv in enumerate(p_vals):
        arr = np.array(adopt_curves[pv]) * 100.0
        ls = "--" if pv == 0.0 else "-"
        ax.plot(t, arr.mean(0), color=colors_p[i], ls=ls, lw=2.2, label=f"$p={pv:g}$")
        ax.fill_between(t, np.maximum(0, arr.mean(0) - arr.std(0)),
                        np.minimum(100, arr.mean(0) + arr.std(0)), color=colors_p[i], alpha=0.10)
    ax.axhline(50, color="#64748B", lw=0.9, ls=":")
    ax.set_title("(a) 高效 AI 协作习惯采纳率（$u_i \\geq 0.30$ 占比）", loc="left", fontweight="bold")
    ax.set_xlabel("学习轮次 $n$")
    ax.set_ylabel("全群采纳比例（%）")
    ax.set_ylim(0, 105)
    ax.legend(loc="lower right", ncol=2, fontsize=8.3)
    ax.grid(True)

    # (b) 群体 AI 协作能力 h2 演化
    ax = axes[0, 1]
    for i, pv in enumerate(p_vals):
        arr = np.array(h2_curves[pv])
        ls = "--" if pv == 0.0 else "-"
        ax.plot(t, arr.mean(0), color=colors_p[i], ls=ls, lw=2.2, label=f"$p={pv:g}$")
        ax.fill_between(t, arr.mean(0) - arr.std(0), arr.mean(0) + arr.std(0), color=colors_p[i], alpha=0.10)
    ax.set_title("(b) 群体 AI 协作能力均值 $\\bar{h}_2(t)$", loc="left", fontweight="bold")
    ax.set_xlabel("学习轮次 $n$")
    ax.set_ylabel("AI 协作能力 $\\bar{h}_2$")
    ax.legend(loc="lower right", ncol=2, fontsize=8.3)
    ax.grid(True)

    # (c) 群体外显表现 P 演化
    ax = axes[1, 0]
    for i, pv in enumerate(p_vals):
        arr = np.array(P_curves[pv])
        ls = "--" if pv == 0.0 else "-"
        ax.plot(t, arr.mean(0), color=colors_p[i], ls=ls, lw=2.2, label=f"$p={pv:g}$")
        ax.fill_between(t, arr.mean(0) - arr.std(0), arr.mean(0) + arr.std(0), color=colors_p[i], alpha=0.10)
    ax.set_title("(c) 群体外显综合任务表现 $\\bar{P}(t)$", loc="left", fontweight="bold")
    ax.set_xlabel("学习轮次 $n$")
    ax.set_ylabel("外显表现 $\\bar{P}$（分）")
    ax.legend(loc="lower right", ncol=2, fontsize=8.3)
    ax.grid(True)

    # (d) 拓扑路径长度 L(p) 与半数采纳时间 T50 / 第 100 轮表现对比
    ax = axes[1, 1]
    x_pos = np.arange(len(p_vals))
    P_100_arr = [np.mean([x[100] for x in P_curves[pv]]) for pv in p_vals]
    T50_arr = [np.mean(T50_list[pv]) for pv in p_vals]

    ln1 = ax.plot(x_pos, P_100_arr, "o-", color="#009E73", lw=2.3, ms=6.5, label="第 100 轮外显表现 $\\bar{P}^{(100)}$（左轴）")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{pv:g}" for pv in p_vals])
    ax.set_xlabel("重连概率 $p$")
    ax.set_ylabel("第 100 轮外显表现 $\\bar{P}^{(100)}$（分）", color="#009E73")
    ax.tick_params(axis="y", labelcolor="#009E73")
    ax.grid(True)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ln2 = ax2.plot(x_pos, T50_arr, "s--", color="#D55E00", lw=2.2, ms=6.0, label="半数采纳所需轮次 $T_{50}$（右轴）")
    ax2.set_ylabel("半数采纳所需轮次 $T_{50}$（越低越快）", color="#D55E00")
    ax2.tick_params(axis="y", labelcolor="#D55E00")

    lns = ln1 + ln2
    ax.legend(lns, [l.get_label() for l in lns], loc="center right", fontsize=8.3)
    ax.set_title("(d) 重连概率 $p$ 对扩散速度与中期成绩的决定性影响", loc="left", fontweight="bold")

    save_all_formats(fig, out_dir, "exp5_pioneer_small_world_p")


def main():
    t0 = time.time()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extended_results")
    os.makedirs(out_dir, exist_ok=True)
    font = setup_scientific_style()
    print(f"[INFO] 运行拓展实验 5（局部先驱扩散）| 字体: {font}")
    run_exp5_pioneer_diffusion(out_dir, n_trials=10, seed=7001)
    print(f"[DONE] 拓展实验 5 完成，耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
