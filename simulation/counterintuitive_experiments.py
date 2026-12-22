"""
反直觉机制专项仿真实验（严格保持网络规模 N = 1600, 平均度 k = 8，全部 10 次独立重复取平均）
对应四个实验：
  1. ci1_goodhart_poison     : 评分扭曲下的古德哈特效应（平时分 ↑ vs 期末闭卷分 ↓，含 (β, w2/w1) 危险区相图）
  2. ci2_scaffolding_test    : 同伴技巧支架 κ 的早期红利与长期反噬检验（导师-新手混居 + 极端 AI 权重对照）
  3. ci3_patience_paradox    : 复查周期 L 的耐心悖论（固定 Δ_P 与等比 Δ_P = 0.5*L/3 双对照，M = 400 轮）
  4. ci4_homophily_paradox   : 异质性班级分层抱团 vs 跨组混班（“鸡头效应”导致削峰而非填谷，含 θ=0 机制对照）

输出：SVG + PDF 矢量图、PNG 预览图与 CSV 汇总 -> simulation/counterintuitive_results/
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
    adj_sets_to_edges,
    build_small_world_sparse,
    base_params,
    run_sim_sparse,
)


def make_paired_sw(N, k_deg, p_rewire, n_trials, seed):
    rng = np.random.default_rng(seed)
    trials = []
    for _ in range(n_trials):
        t_seed = int(rng.integers(0, 10**9))
        r = np.random.default_rng(t_seed)
        _, src, dst, deg = build_small_world_sparse(N, k=k_deg, p_rewire=p_rewire, rng=r)
        u_init = r.permutation(np.linspace(0.0, 1.0, N))
        trials.append((t_seed, src, dst, deg, u_init))
    return trials


def build_two_group_sbm(N, is_high, avg_k=8, q_mix=0.5, rng=None):
    """两社群随机块模型（总平均度精确约等于 avg_k）：q_mix 为跨组连边比例。"""
    if rng is None:
        rng = np.random.default_rng()
    idx_h = np.where(is_high)[0]
    idx_l = np.where(~is_high)[0]
    total_edges = int(N * avg_k // 2)
    n_cross = int(round(total_edges * q_mix))
    n_within = total_edges - n_cross
    n_hh = n_within // 2
    n_ll = n_within - n_hh
    adj = [set() for _ in range(N)]

    def add_edges(g1, g2, target, same=False):
        cnt = 0
        while cnt < target:
            a = int(g1[rng.integers(0, len(g1))])
            b = int(g2[rng.integers(0, len(g2))])
            if same and a == b:
                continue
            if b not in adj[a]:
                adj[a].add(b)
                adj[b].add(a)
                cnt += 1

    add_edges(idx_h, idx_h, n_hh, same=True)
    add_edges(idx_l, idx_l, n_ll, same=True)
    add_edges(idx_h, idx_l, n_cross, same=False)
    return adj_sets_to_edges(adj)


# =============================================================================
# 实验 CI-1：评分扭曲下的古德哈特效应（平时综合分 ↑ vs 期末无 AI 闭卷分 ↓）
# =============================================================================
def run_ci1_goodhart(out_dir, n_trials=10, seed=8101):
    p0 = base_params()
    N, M = p0["N"], p0["M"]
    t = np.arange(M + 1)
    trials = make_paired_sw(N, p0["k_deg"], p0["p_rewire"], n_trials, seed)
    h1_0 = np.full(N, p0["h1_init"])
    h2_0 = np.full(N, p0["h2_init"])

    # 代表性 AI 友好型作业权重：w1=15, w2=75, w3=20（满分 110）
    w_ai = dict(A_coef=15.0, B_coef=75.0, C_coef=20.0, P_sat=110.0)
    lam_list = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    # (a)(b) 固定 w_ai，对比 beta=0.15（半瓶水内化）与 beta=0.48（高内化）
    res_lam = {}
    for bv in [0.15, 0.48]:
        res_lam[bv] = {lv: [] for lv in lam_list}
        for t_seed, src, dst, deg, u0 in trials:
            for idx, lv in enumerate(lam_list):
                p = dict(p0, **w_ai, beta=bv, lam=lv, kappa=0.0)
                r = run_sim_sparse(src, dst, deg, u0, h1_0, h2_0, p, True, lv > 0.0,
                                   rng=np.random.default_rng(t_seed + 100 * idx + int(bv * 1000)))
                res_lam[bv][lv].append(r)

    # (c) 轨迹对比：S1 固定比例 vs S2 无网络 vs S3(λ=1.0)（beta=0.15, w_ai）
    traj_sc = {"S1": [], "S2": [], "S3": []}
    for t_seed, src, dst, deg, u0 in trials:
        p_base = dict(p0, **w_ai, beta=0.15, kappa=0.0)
        traj_sc["S1"].append(run_sim_sparse(src, dst, deg, u0, h1_0, h2_0, dict(p_base, lam=0.0), False, False, rng=np.random.default_rng(t_seed + 1)))
        traj_sc["S2"].append(run_sim_sparse(src, dst, deg, u0, h1_0, h2_0, dict(p_base, lam=0.0), True, False, rng=np.random.default_rng(t_seed + 2)))
        traj_sc["S3"].append(run_sim_sparse(src, dst, deg, u0, h1_0, h2_0, dict(p_base, lam=1.0), True, True, rng=np.random.default_rng(t_seed + 3)))

    # (d) 2D 相图：(beta, w2) 在 w1+w2=100, w3=15 下寻找 S3(λ=1) 相对 S2 的“ΔP>0 且 Δh1<0”危险岛
    betas_g = np.array([0.00, 0.05, 0.10, 0.15, 0.25, 0.40])
    w2_vals = np.array([10, 30, 50, 70, 85])
    dP_grid = np.zeros((len(w2_vals), len(betas_g)))
    dh1_grid = np.zeros_like(dP_grid)
    for r_i, w2v in enumerate(w2_vals):
        w1v = 100.0 - float(w2v)
        for c_j, bv in enumerate(betas_g):
            dp_tmp, dh1_tmp = [], []
            for t_seed, src, dst, deg, u0 in trials[:6]:
                p_g = dict(p0, A_coef=w1v, B_coef=float(w2v), C_coef=15.0, P_sat=115.0, beta=float(bv), kappa=0.0)
                r2 = run_sim_sparse(src, dst, deg, u0, h1_0, h2_0, dict(p_g, lam=0.0), True, False, rng=np.random.default_rng(t_seed + 31 * r_i + 7 * c_j))
                r3 = run_sim_sparse(src, dst, deg, u0, h1_0, h2_0, dict(p_g, lam=1.0), True, True, rng=np.random.default_rng(t_seed + 31 * r_i + 7 * c_j + 99))
                dp_tmp.append(r3["P_mean"][-1] - r2["P_mean"][-1])
                dh1_tmp.append(r3["h1_mean"][-1] - r2["h1_mean"][-1])
            dP_grid[r_i, c_j] = np.mean(dp_tmp)
            dh1_grid[r_i, c_j] = np.mean(dh1_tmp)

    # 保存 CSV 与打印摘要
    print(f"\n=== CI-1：古德哈特效应 / 评分扭曲（N={N}, k=8, M={M}, {n_trials} 次平均）===")
    with open(os.path.join(out_dir, "ci1_goodhart_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["情景(w=15,75,20,b=0.15)", "u_200", "h1_200", "h2_200", "P_200", "闭卷分_w1*h1"])
        for sc in ["S1", "S2", "S3"]:
            um = np.mean([r["u_mean"][-1] for r in traj_sc[sc]])
            h1m = np.mean([r["h1_mean"][-1] for r in traj_sc[sc]])
            h2m = np.mean([r["h2_mean"][-1] for r in traj_sc[sc]])
            Pm = np.mean([r["P_mean"][-1] for r in traj_sc[sc]])
            w.writerow([sc, f"{um:.4f}", f"{h1m:.4f}", f"{h2m:.4f}", f"{Pm:.2f}", f"{15*h1m:.3f}"])
            print(f"  {sc}: u={um:.4f}, h1={h1m:.4f}, h2={h2m:.4f}, P={Pm:.2f}, closed(w1*h1)={15*h1m:.3f}")
    print("  危险区（ΔP>0 且 Δh1<0，S3 相对 S2）:")
    for r_i, w2v in enumerate(w2_vals):
        for c_j, bv in enumerate(betas_g):
            if dP_grid[r_i, c_j] > 0 and dh1_grid[r_i, c_j] < 0:
                print(f"    w1={int(100-w2v)}, w2={int(w2v)}, beta={bv:.2f}: dP={dP_grid[r_i,c_j]:+.3f}, dh1={dh1_grid[r_i,c_j]:+.5f}")

    # 绘图
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), constrained_layout=True)
    fig.suptitle(f"评分权重与内化效率对社会学习效果的影响（N = {N}，k = 8，M = {M} 轮，{n_trials} 次独立重复）",
                 fontsize=12.6, fontweight="bold")

    # (a) beta=0.15 下 P_mean 与 h1_mean
    ax = axes[0, 0]
    P_l = [np.mean([r["P_mean"][-1] for r in res_lam[0.15][lv]]) for lv in lam_list]
    h1_l = [np.mean([r["h1_mean"][-1] for r in res_lam[0.15][lv]]) for lv in lam_list]
    ln1 = ax.plot(lam_list, P_l, "o-", color="#0072B2", lw=2.3, ms=6.5, label="外显表现 $\\bar{P}^{(200)}$（左轴）")
    ax.set_xlabel("社会参考强度 $\\lambda$"); ax.set_ylabel("外显表现均值 $\\bar{P}^{(200)}$", color="#0072B2")
    ax.tick_params(axis="y", labelcolor="#0072B2"); ax.grid(True)
    ax.set_ylim(min(P_l) - 0.14, max(P_l) + 0.06)
    ax.ticklabel_format(style="plain", axis="y", useOffset=False)
    ax2 = ax.twinx(); ax2.spines["top"].set_visible(False)
    ln2 = ax2.plot(lam_list, h1_l, "s--", color="#DC2626", lw=2.3, ms=6.5, label="独立能力 $\\bar{h}_1^{(200)}$（右轴）")
    ax2.set_ylabel("独立能力均值 $\\bar{h}_1^{(200)}$", color="#DC2626")
    ax2.tick_params(axis="y", labelcolor="#DC2626")
    ax2.set_ylim(min(h1_l) - 0.00035, max(h1_l) + 0.00018)
    ax2.ticklabel_format(style="plain", axis="y", useOffset=False)
    lns = ln1 + ln2
    ax.legend(lns, [l.get_label() for l in lns], loc="lower center", ncol=2, fontsize=7.9)
    ax.set_title("(a) $\\beta = 0.15$ 下外显表现与独立能力随 $\\lambda$ 的变化", loc="left", fontweight="bold")

    # (b) beta=0.48 对照
    ax = axes[0, 1]
    P_h = [np.mean([r["P_mean"][-1] for r in res_lam[0.48][lv]]) for lv in lam_list]
    h1_h = [np.mean([r["h1_mean"][-1] for r in res_lam[0.48][lv]]) for lv in lam_list]
    ln1 = ax.plot(lam_list, P_h, "o-", color="#009E73", lw=2.3, ms=6.5, label="外显表现 $\\bar{P}^{(200)}$（左轴）")
    ax.set_xlabel("社会参考强度 $\\lambda$"); ax.set_ylabel("外显表现均值 $\\bar{P}^{(200)}$", color="#009E73")
    ax.tick_params(axis="y", labelcolor="#009E73"); ax.grid(True)
    ax.ticklabel_format(style="plain", axis="y", useOffset=False)
    ax2 = ax.twinx(); ax2.spines["top"].set_visible(False)
    ln2 = ax2.plot(lam_list, h1_h, "s--", color="#1E3A8A", lw=2.3, ms=6.5, label="独立能力 $\\bar{h}_1^{(200)}$（右轴）")
    ax2.set_ylabel("独立能力均值 $\\bar{h}_1^{(200)}$", color="#1E3A8A")
    ax2.tick_params(axis="y", labelcolor="#1E3A8A")
    ax2.ticklabel_format(style="plain", axis="y", useOffset=False)
    lns = ln1 + ln2
    ax.legend(lns, [l.get_label() for l in lns], loc="lower right", fontsize=8.1)
    ax.set_title("(b) $\\beta = 0.48$ 下外显表现与独立能力随 $\\lambda$ 的变化", loc="left", fontweight="bold")

    # (c) 演化轨迹：S1 vs S2 vs S3
    ax = axes[1, 0]
    sc_styles = [
        ("S1", "#64748B", "--", "S1：固定比例（$u=0.50$）"),
        ("S2", "#D97706", "-.", "S2：自主试错（$I_{\\mathrm{soc}}=0$）"),
        ("S3", "#DC2626", "-",  "S3：社交策略参考（$\\lambda=1.0$）"),
    ]
    for sc, col, ls, lbl in sc_styles:
        arr = np.array([r["h1_mean"] for r in traj_sc[sc]])
        ax.plot(t[15:], arr.mean(0)[15:], color=col, ls=ls, lw=2.2, label=lbl)
        ax.fill_between(t[15:], arr.mean(0)[15:] - arr.std(0)[15:], arr.mean(0)[15:] + arr.std(0)[15:], color=col, alpha=0.10)
    ax.set_xlabel("学习轮次 $n$"); ax.set_ylabel("独立能力均值 $\\bar{h}_1(t)$")
    ax.set_title("(c) 不同情景下独立能力均值演化（$w_1:w_2:w_3=15:75:20$）", loc="left", fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.2); ax.grid(True)

    # (d) 2D 热力图
    ax = axes[1, 1]
    vmax = max(abs(dh1_grid.min()), abs(dh1_grid.max()), 1e-4)
    im = ax.imshow(dh1_grid * 1000.0, origin="lower", aspect="auto", cmap="RdBu", vmin=-vmax * 1000, vmax=vmax * 1000)
    ax.set_xticks(np.arange(len(betas_g))); ax.set_xticklabels([f"{b:.2f}" for b in betas_g])
    ax.set_yticks(np.arange(len(w2_vals))); ax.set_yticklabels([f"{int(100-w2)}:{int(w2)}" for w2 in w2_vals])
    ax.set_xlabel("AI 知识内化效率 $\\beta$"); ax.set_ylabel("评分权重比 $w_1:w_2$")
    ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)
    for r_i in range(len(w2_vals)):
        for c_j in range(len(betas_g)):
            v = dh1_grid[r_i, c_j] * 1000.0
            trap = (dP_grid[r_i, c_j] > 0) and (dh1_grid[r_i, c_j] < 0)
            txt = f"{v:+.2f}" + ("★" if trap else "")
            tc = "white" if abs(v) > vmax * 550 else "#111827"
            ax.text(c_j, r_i, txt, ha="center", va="center", fontsize=7.5, color=tc, fontweight="bold" if trap else "normal")
    cbar = fig.colorbar(im, ax=ax, shrink=0.92, pad=0.03)
    cbar.set_label("$10^3 \\times \\Delta\\bar{h}_1^{(200)}$（S3 相对 S2）", fontsize=8.5)
    ax.set_title("(d) $\\Delta\\bar{h}_1^{(200)}$ 分布（★ 表示 $\\Delta\\bar{P}>0$ 且 $\\Delta\\bar{h}_1<0$）", loc="left", fontweight="bold")

    save_all_formats(fig, out_dir, "ci1_goodhart_poison")


# =============================================================================
# 实验 CI-2：同伴技巧支架 κ 的早期红利与长期反噬检验
# =============================================================================
def run_ci2_scaffolding(out_dir, n_trials=10, seed=8201):
    p0 = base_params()
    N, M = p0["N"], p0["M"]
    t = np.arange(M + 1)
    trials = make_paired_sw(N, p0["k_deg"], p0["p_rewire"], n_trials, seed)
    kap_vals = [0.0, 0.3, 0.6, 0.9]
    colors_k = ["#475569", "#0072B2", "#009E73", "#DC2626"]

    # 极端 AI 权重 + 25% 导师(h1=0.70,h2=0.85,b=0.48) + 75% 零基础新手(h1=0.05,h2=0.05,b_low)
    w_ext = dict(A_coef=15.0, B_coef=80.0, C_coef=10.0, P_sat=105.0, a=0.05, eps=0.01, delta_P=1.0)
    res_low = {kv: {"h1": [], "h2": [], "P": [], "u": []} for kv in kap_vals}
    res_mid = {kv: {"h1": [], "h2": [], "P": [], "u": []} for kv in kap_vals}

    for t_seed, src, dst, deg, u0 in trials:
        r_m = np.random.default_rng(t_seed + 5)
        is_m = r_m.random(N) < 0.25
        beg = ~is_m
        h1_m = np.where(is_m, 0.70, 0.05)
        h2_m = np.where(is_m, 0.85, 0.05)

        for idx, kv in enumerate(kap_vals):
            # 组 A：零内化新手 (b_low=0.00)
            b_a = np.where(is_m, 0.48, 0.00)
            ra = run_sim_sparse(src, dst, deg, u0, h1_m, h2_m,
                                dict(p0, **w_ext, kappa=kv, lam=0.8), True, True,
                                rng=np.random.default_rng(t_seed + 10 * idx + 1),
                                beta_vec=b_a, record_full_hist=True)
            for mk, hk in [("h1", "h1_hist"), ("h2", "h2_hist"), ("P", "P_hist"), ("u", "u_hist")]:
                res_low[kv][mk].append(ra[hk][:, beg].mean(axis=1))

            # 组 B：弱内化新手 (b_low=0.12)
            b_b = np.where(is_m, 0.48, 0.12)
            rb = run_sim_sparse(src, dst, deg, u0, h1_m, h2_m,
                                dict(p0, **{**w_ext, "a": 0.08, "delta_P": 0.5, "kappa": kv, "lam": 0.8}), True, True,
                                rng=np.random.default_rng(t_seed + 10 * idx + 51),
                                beta_vec=b_b, record_full_hist=True)
            for mk, hk in [("h1", "h1_hist"), ("h2", "h2_hist"), ("P", "P_hist"), ("u", "u_hist")]:
                res_mid[kv][mk].append(rb[hk][:, beg].mean(axis=1))

    print(f"\n=== CI-2：同伴技巧支架 κ 检验（N={N}, 25%导师+75%新手, {n_trials} 次平均）===")
    with open(os.path.join(out_dir, "ci2_scaffolding_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["组别", "kappa", "t15_h2", "t15_P", "t200_u", "t200_h1", "t200_h2", "t200_P"])
        for gname, d in [("b_low=0.00(a=0.05)", res_low), ("b_low=0.12(a=0.08)", res_mid)]:
            print(f"  {gname}:")
            for kv in kap_vals:
                t15_h2 = np.mean([x[15] for x in d[kv]["h2"]])
                t15_P = np.mean([x[15] for x in d[kv]["P"]])
                t200_u = np.mean([x[-1] for x in d[kv]["u"]])
                t200_h1 = np.mean([x[-1] for x in d[kv]["h1"]])
                t200_h2 = np.mean([x[-1] for x in d[kv]["h2"]])
                t200_P = np.mean([x[-1] for x in d[kv]["P"]])
                w.writerow([gname, kv, f"{t15_h2:.4f}", f"{t15_P:.2f}", f"{t200_u:.4f}", f"{t200_h1:.4f}", f"{t200_h2:.4f}", f"{t200_P:.2f}"])
                print(f"    kap={kv:.1f} | t=15: h2={t15_h2:.4f}, P={t15_P:.2f} | t=200: u={t200_u:.4f}, h1={t200_h1:.4f}, h2={t200_h2:.4f}, P={t200_P:.2f}")

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.4), constrained_layout=True)
    fig.suptitle(f"同伴技巧支架强度 $\\kappa$ 对低基础学习者能力演化的影响（N = {N}，k = 8，{n_trials} 次独立重复）",
                 fontsize=12.4, fontweight="bold")
    for i, kv in enumerate(kap_vals):
        c = colors_k[i]
        ls = "--" if kv == 0.0 else "-"
        axes[0, 0].plot(t[:60], np.mean(res_low[kv]["h2"], 0)[:60], color=c, ls=ls, lw=2.1, label=f"$\\kappa={kv:.1f}$")
        axes[0, 1].plot(t, np.mean(res_low[kv]["h1"], 0), color=c, ls=ls, lw=2.1, label=f"$\\kappa={kv:.1f}$")
        axes[1, 0].plot(t[:60], np.mean(res_mid[kv]["P"], 0)[:60], color=c, ls=ls, lw=2.1, label=f"$\\kappa={kv:.1f}$")
        axes[1, 1].plot(t, np.mean(res_mid[kv]["h1"], 0), color=c, ls=ls, lw=2.1, label=f"$\\kappa={kv:.1f}$")

    axes[0, 0].set_title("(a) $\\beta_{\\mathrm{low}}=0.00$：AI 协作能力均值 $\\bar{h}_2(t)$（第 0–59 轮）", loc="left", fontweight="bold")
    axes[0, 1].set_title("(b) $\\beta_{\\mathrm{low}}=0.00$：独立能力均值 $\\bar{h}_1(t)$（第 0–200 轮）", loc="left", fontweight="bold")
    axes[1, 0].set_title("(c) $\\beta_{\\mathrm{low}}=0.12$：外显表现均值 $\\bar{P}(t)$（第 0–59 轮）", loc="left", fontweight="bold")
    axes[1, 1].set_title("(d) $\\beta_{\\mathrm{low}}=0.12$：独立能力均值 $\\bar{h}_1(t)$（第 0–200 轮）", loc="left", fontweight="bold")
    for ax, yl in zip(axes.flat, ["AI 协作能力均值 $\\bar{h}_2$", "独立能力均值 $\\bar{h}_1$", "外显表现均值 $\\bar{P}$", "独立能力均值 $\\bar{h}_1$"]):
        ax.set_xlabel("学习轮次 $n$"); ax.set_ylabel(yl); ax.grid(True); ax.legend(loc="lower right", fontsize=8.4)

    save_all_formats(fig, out_dir, "ci2_scaffolding_test")


# =============================================================================
# 实验 CI-3：复查周期 L 的「耐心悖论」（M = 400 轮）
# =============================================================================
def run_ci3_patience(out_dir, n_trials=10, seed=8301):
    p0 = base_params()
    N = p0["N"]
    M_long = 400
    trials = make_paired_sw(N, p0["k_deg"], p0["p_rewire"], n_trials, seed)
    h1_0 = np.full(N, p0["h1_init"])
    h2_0 = np.full(N, p0["h2_init"])
    L_vals = [1, 2, 3, 5, 8, 12]

    # 主情景：时间尺度不对称（w=30,50,30, beta=0.05, delta2=0.08 > delta1=0.02）
    trap_kw = dict(A_coef=30.0, B_coef=50.0, C_coef=30.0, P_sat=110.0, beta=0.05, delta2=0.08, M=M_long, lam=0.8)
    # 对照情景：基准评分低内化（w=100,10,20, beta=0.00）
    base_kw = dict(A_coef=100.0, B_coef=10.0, C_coef=20.0, P_sat=122.0, beta=0.00, M=M_long, lam=0.8)

    data = {}
    for sname, kw, scaled in [
        ("trap_fixed", trap_kw, False),
        ("trap_scaled", trap_kw, True),
        ("base_fixed", base_kw, False),
        ("base_scaled", base_kw, True),
    ]:
        data[sname] = {Lv: {"u": [], "h1": [], "h2": [], "P": []} for Lv in L_vals}
        for t_seed, src, dst, deg, u0 in trials:
            for idx, Lv in enumerate(L_vals):
                dP = 0.5 * Lv / 3.0 if scaled else 0.5
                p = dict(p0, **kw, L=Lv, delta_P=dP)
                r = run_sim_sparse(src, dst, deg, u0, h1_0, h2_0, p, True, True,
                                   rng=np.random.default_rng(t_seed + 17 * idx + len(sname)))
                data[sname][Lv]["u"].append(r["u_mean"][-1])
                data[sname][Lv]["h1"].append(r["h1_mean"][-1])
                data[sname][Lv]["h2"].append(r["h2_mean"][-1])
                data[sname][Lv]["P"].append(r["P_mean"][-1])

    print(f"\n=== CI-3：复查周期 L 的耐心悖论（N={N}, k=8, M={M_long}, {n_trials} 次平均）===")
    with open(os.path.join(out_dir, "ci3_patience_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["情景", "L", "delta_P", "u_400", "h1_400", "h2_400", "P_400"])
        for sname in ["trap_scaled", "trap_fixed", "base_fixed", "base_scaled"]:
            print(f"  {sname}:")
            scaled = "scaled" in sname
            for Lv in L_vals:
                dP = 0.5 * Lv / 3.0 if scaled else 0.5
                um = np.mean(data[sname][Lv]["u"])
                h1m = np.mean(data[sname][Lv]["h1"])
                h2m = np.mean(data[sname][Lv]["h2"])
                Pm = np.mean(data[sname][Lv]["P"])
                w.writerow([sname, Lv, f"{dP:.3f}", f"{um:.4f}", f"{h1m:.4f}", f"{h2m:.4f}", f"{Pm:.2f}"])
                print(f"    L={Lv:2d} (dP={dP:.2f}) | u={um:.4f}, h1={h1m:.4f}, h2={h2m:.4f}, P={Pm:.2f}")

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), constrained_layout=True)
    fig.suptitle(f"评价与试用周期 $L$ 对群体使用比例与双能力稳态的影响（N = {N}，k = 8，M = {M_long} 轮，{n_trials} 次独立重复）",
                 fontsize=12.6, fontweight="bold")

    # (a) 等比 Δ_P：AI 使用比例 vs 独立能力
    ax = axes[0, 0]
    u_ts = [np.mean(data["trap_scaled"][Lv]["u"]) for Lv in L_vals]
    h1_ts = [np.mean(data["trap_scaled"][Lv]["h1"]) for Lv in L_vals]
    ln1 = ax.plot(L_vals, u_ts, "o-", color="#D97706", lw=2.3, ms=6.5, label="AI 使用比例 $\\bar{u}^{(400)}$（左轴）")
    ax.set_xlabel("评价/试用周期 $L$（轮）"); ax.set_ylabel("AI 使用比例均值 $\\bar{u}^{(400)}$", color="#D97706")
    ax.set_xticks(L_vals); ax.tick_params(axis="y", labelcolor="#D97706"); ax.grid(True)
    ax2 = ax.twinx(); ax2.spines["top"].set_visible(False)
    ln2 = ax2.plot(L_vals, h1_ts, "s--", color="#0072B2", lw=2.3, ms=6.5, label="独立能力 $\\bar{h}_1^{(400)}$（右轴）")
    ax2.set_ylabel("独立能力均值 $\\bar{h}_1^{(400)}$", color="#0072B2"); ax2.tick_params(axis="y", labelcolor="#0072B2")
    lns = ln1 + ln2; ax.legend(lns, [l.get_label() for l in lns], loc="center right", fontsize=8.2)
    ax.set_title("(a) 等比门槛（$\\Delta_P=0.5L/3$）：使用比例与独立能力", loc="left", fontweight="bold")

    # (b) 等比 Δ_P：外显表现
    ax = axes[0, 1]
    P_ts = [np.mean(data["trap_scaled"][Lv]["P"]) for Lv in L_vals]
    P_ts_sd = [np.std(data["trap_scaled"][Lv]["P"]) for Lv in L_vals]
    ax.errorbar(L_vals, P_ts, yerr=P_ts_sd, fmt="o-", color="#009E73", lw=2.3, ms=6.8, capsize=3.5)
    ax.axvline(3, color="#DC2626", ls=":", lw=1.4, label="峰值 $L=3$")
    ax.set_xticks(L_vals); ax.set_xlabel("评价/试用周期 $L$（轮）"); ax.set_ylabel("外显表现均值 $\\bar{P}^{(400)}$")
    ax.legend(loc="lower center", fontsize=8.4); ax.grid(True)
    ax.set_title("(b) 等比门槛（$\\Delta_P=0.5L/3$）：外显表现均值 $\\bar{P}^{(400)}$", loc="left", fontweight="bold")

    # (c) 固定 Δ_P=0.5
    ax = axes[1, 0]
    u_tf = [np.mean(data["trap_fixed"][Lv]["u"]) for Lv in L_vals]
    h1_tf = [np.mean(data["trap_fixed"][Lv]["h1"]) for Lv in L_vals]
    ln1 = ax.plot(L_vals, u_tf, "o-", color="#DC2626", lw=2.3, ms=6.5, label="AI 使用比例 $\\bar{u}^{(400)}$（左轴）")
    ax.set_xlabel("评价/试用周期 $L$（轮）"); ax.set_ylabel("AI 使用比例均值 $\\bar{u}^{(400)}$", color="#DC2626")
    ax.set_xticks(L_vals); ax.tick_params(axis="y", labelcolor="#DC2626"); ax.grid(True)
    ax2 = ax.twinx(); ax2.spines["top"].set_visible(False)
    ln2 = ax2.plot(L_vals, h1_tf, "s--", color="#1E3A8A", lw=2.3, ms=6.5, label="独立能力 $\\bar{h}_1^{(400)}$（右轴）")
    ax2.set_ylabel("独立能力均值 $\\bar{h}_1^{(400)}$", color="#1E3A8A"); ax2.tick_params(axis="y", labelcolor="#1E3A8A")
    lns = ln1 + ln2; ax.legend(lns, [l.get_label() for l in lns], loc="center right", fontsize=8.2)
    ax.set_title("(c) 固定门槛（$\\Delta_P=0.5$）：使用比例与独立能力", loc="left", fontweight="bold")

    # (d) 基准权重 β=0.00 下两种门槛口径对比
    ax = axes[1, 1]
    h1_bf = [np.mean(data["base_fixed"][Lv]["h1"]) for Lv in L_vals]
    h1_bs = [np.mean(data["base_scaled"][Lv]["h1"]) for Lv in L_vals]
    ax.plot(L_vals, h1_bf, "o-", color="#0072B2", lw=2.3, ms=6.5, label="固定门槛 $\\Delta_P=0.5$")
    ax.plot(L_vals, h1_bs, "s--", color="#D55E00", lw=2.3, ms=6.5, label="等比门槛 $\\Delta_P=0.5L/3$")
    ax.set_xticks(L_vals); ax.set_xlabel("评价/试用周期 $L$（轮）"); ax.set_ylabel("独立能力均值 $\\bar{h}_1^{(400)}$")
    ax.legend(loc="lower left", fontsize=8.4); ax.grid(True)
    ax.set_title("(d) 基准权重（$\\beta=0$）：两种门槛口径下独立能力对比", loc="left", fontweight="bold")

    save_all_formats(fig, out_dir, "ci3_patience_paradox")


# =============================================================================
# 实验 CI-4（原提议 5）：异质性班级分层抱团 vs 跨组混班（“鸡头效应 / 削峰而非填谷”）
# =============================================================================
def run_ci4_homophily(out_dir, n_trials=10, seed=8401):
    p0 = base_params()
    N, M = p0["N"], p0["M"]
    q_vals = [0.00, 0.05, 0.15, 0.30, 0.50, 0.70, 0.85]
    rng_master = np.random.default_rng(seed)

    # 3 组对照：基准(θ=2.0)、AI评分(θ=2.0)、机制对照(基准, θ=0.0 验证“鸡头效应”消失)
    configs = [
        ("base_th2", dict(A_coef=100.0, B_coef=10.0, C_coef=20.0, P_sat=130.0, theta=2.0, lam=0.8)),
        ("ai_th2",   dict(A_coef=30.0,  B_coef=50.0, C_coef=30.0, P_sat=110.0, theta=2.0, lam=0.8)),
        ("base_th0", dict(A_coef=100.0, B_coef=10.0, C_coef=20.0, P_sat=130.0, theta=0.0, lam=0.8)),
    ]
    res = {cn: {qv: {"uh": [], "ul": [], "h1h": [], "h1l": [], "Ph": [], "Pl": []} for qv in q_vals} for cn, _ in configs}

    for _ in range(n_trials):
        t_seed = int(rng_master.integers(0, 10**9))
        r_init = np.random.default_rng(t_seed)
        u0 = r_init.permutation(np.linspace(0.0, 1.0, N))
        is_high = np.zeros(N, dtype=bool)
        is_high[r_init.choice(N, size=N // 2, replace=False)] = True
        is_low = ~is_high
        h1_0 = np.where(is_high, 0.55, 0.10)
        h2_0 = np.where(is_high, 0.25, 0.05)
        b_vec = np.where(is_high, 0.55, 0.05)

        for qi, qv in enumerate(q_vals):
            src, dst, deg = build_two_group_sbm(N, is_high, avg_k=8, q_mix=qv, rng=np.random.default_rng(t_seed + 100 + qi))
            for ci, (cn, kw) in enumerate(configs):
                p = dict(p0, **kw, kappa=0.0)
                r = run_sim_sparse(src, dst, deg, u0, h1_0, h2_0, p, True, True,
                                   rng=np.random.default_rng(t_seed + 1000 + qi * 10 + ci),
                                   beta_vec=b_vec, record_full_hist=True)
                d = res[cn][qv]
                d["uh"].append(r["u_hist"][-1, is_high].mean())
                d["ul"].append(r["u_hist"][-1, is_low].mean())
                d["h1h"].append(r["h1_hist"][-1, is_high].mean())
                d["h1l"].append(r["h1_hist"][-1, is_low].mean())
                d["Ph"].append(r["P_hist"][-1, is_high].mean())
                d["Pl"].append(r["P_hist"][-1, is_low].mean())

    print(f"\n=== CI-4：分层抱团 vs 跨组混班（N={N}, 800高+800低, {n_trials} 次平均）===")
    with open(os.path.join(out_dir, "ci4_homophily_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["情景", "q_mix", "u_high", "h1_high", "P_high", "u_low", "h1_low", "P_low", "gap_h1"])
        for cn, _ in configs:
            print(f"  {cn}:")
            for qv in q_vals:
                d = res[cn][qv]
                uh, h1h, Ph = np.mean(d["uh"]), np.mean(d["h1h"]), np.mean(d["Ph"])
                ul, h1l, Pl = np.mean(d["ul"]), np.mean(d["h1l"]), np.mean(d["Pl"])
                gap = h1h - h1l
                w.writerow([cn, f"{qv:.2f}", f"{uh:.4f}", f"{h1h:.4f}", f"{Ph:.2f}", f"{ul:.4f}", f"{h1l:.4f}", f"{Pl:.2f}", f"{gap:.4f}"])
                print(f"    q={qv:.2f} | HIGH: u={uh:.4f}, h1={h1h:.4f}, P={Ph:.2f} | LOW: u={ul:.4f}, h1={h1l:.4f}, P={Pl:.2f} | gap={gap:.4f}")

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), constrained_layout=True)
    fig.suptitle(f"异质性双社群网络中跨组连边比例 $q_{{\\mathrm{{mix}}}}$ 对分层演化结果的影响（N = {N}，k = 8，{n_trials} 次独立重复）",
                 fontsize=12.4, fontweight="bold")

    # (a) 基准权重：高/低基础组 AI 使用比例 u
    ax = axes[0, 0]
    ax.plot(q_vals, [np.mean(res["base_th2"][q]["uh"]) for q in q_vals], "o-", color="#0072B2", lw=2.3, ms=6.5, label="高基础组（$\\theta=2.0$）")
    ax.plot(q_vals, [np.mean(res["base_th0"][q]["uh"]) for q in q_vals], "s--", color="#009E73", lw=2.0, ms=5.8, label="高基础组（$\\theta=0.0$）")
    ax.plot(q_vals, [np.mean(res["base_th2"][q]["ul"]) for q in q_vals], "^-", color="#D55E00", lw=2.2, ms=6.2, label="低基础组（$\\theta=2.0$）")
    ax.axvline(0.50, color="#64748B", ls=":", lw=1.2, label="随机混合（$q_{\\mathrm{mix}}=0.5$）")
    ax.set_xlabel("跨组连边比例 $q_{\\mathrm{mix}}$（$0$：完全同质，$0.5$：随机混合）"); ax.set_ylabel("AI 使用比例均值 $\\bar{u}^{(200)}$")
    ax.legend(loc="center left", fontsize=7.9); ax.grid(True)
    ax.set_title("(a) 基准权重下高/低基础组 AI 使用比例 $\\bar{u}^{(200)}$", loc="left", fontweight="bold")

    # (b) 基准权重：高/低组外显表现 P 变化
    ax = axes[0, 1]
    Ph_b = [np.mean(res["base_th2"][q]["Ph"]) for q in q_vals]
    Pl_b = [np.mean(res["base_th2"][q]["Pl"]) for q in q_vals]
    ln1 = ax.plot(q_vals, Ph_b, "o-", color="#0072B2", lw=2.3, ms=6.5, label="高基础组 $\\bar{P}^{(200)}$（左轴）")
    ax.set_xlabel("跨组连边比例 $q_{\\mathrm{mix}}$"); ax.set_ylabel("高基础组外显表现 $\\bar{P}^{(200)}$", color="#0072B2")
    ax.set_ylim(min(Ph_b) - 0.35, max(Ph_b) + 0.12)
    ax.tick_params(axis="y", labelcolor="#0072B2"); ax.grid(True)
    ax2 = ax.twinx(); ax2.spines["top"].set_visible(False)
    ln2 = ax2.plot(q_vals, Pl_b, "^--", color="#D55E00", lw=2.2, ms=6.2, label="低基础组 $\\bar{P}^{(200)}$（右轴）")
    ax2.set_ylabel("低基础组外显表现 $\\bar{P}^{(200)}$", color="#D55E00"); ax2.tick_params(axis="y", labelcolor="#D55E00")
    ax2.set_ylim(min(Pl_b) - 0.035, max(Pl_b) + 0.015)
    lns = ln1 + ln2; ax.legend(lns, [l.get_label() for l in lns], loc="lower center", ncol=2, fontsize=7.8)
    ax.set_title("(b) 基准权重（100:10:20）：两类群体外显表现 $\\bar{P}^{(200)}$", loc="left", fontweight="bold")

    # (c) AI 评分权重
    ax = axes[1, 0]
    Ph_a = [np.mean(res["ai_th2"][q]["Ph"]) for q in q_vals]
    Pl_a = [np.mean(res["ai_th2"][q]["Pl"]) for q in q_vals]
    ln1 = ax.plot(q_vals, Ph_a, "o-", color="#1E3A8A", lw=2.3, ms=6.5, label="高基础组 $\\bar{P}^{(200)}$（左轴）")
    ax.set_xlabel("跨组连边比例 $q_{\\mathrm{mix}}$"); ax.set_ylabel("高基础组外显表现 $\\bar{P}^{(200)}$", color="#1E3A8A")
    ax.set_ylim(min(Ph_a) - 0.45, max(Ph_a) + 0.15)
    ax.tick_params(axis="y", labelcolor="#1E3A8A"); ax.grid(True)
    ax2 = ax.twinx(); ax2.spines["top"].set_visible(False)
    ln2 = ax2.plot(q_vals, Pl_a, "^--", color="#DC2626", lw=2.2, ms=6.2, label="低基础组 $\\bar{P}^{(200)}$（右轴）")
    ax2.set_ylabel("低基础组外显表现 $\\bar{P}^{(200)}$", color="#DC2626"); ax2.tick_params(axis="y", labelcolor="#DC2626")
    ax2.set_ylim(min(Pl_a) - 0.04, max(Pl_a) + 0.015)
    lns = ln1 + ln2; ax.legend(lns, [l.get_label() for l in lns], loc="lower center", ncol=2, fontsize=7.8)
    ax.set_title("(c) 权重 30:50:30：两类群体外显表现 $\\bar{P}^{(200)}$", loc="left", fontweight="bold")

    # (d) 独立能力及组间差值变化分解
    ax = axes[1, 1]
    base_h1h = np.array([np.mean(res["base_th2"][q]["h1h"]) for q in q_vals])
    base_h1l = np.array([np.mean(res["base_th2"][q]["h1l"]) for q in q_vals])
    ax.plot(q_vals, (base_h1h - base_h1h[0]) * 1000, "o-", color="#0072B2", lw=2.3, ms=6.5, label="高基础组 $\\Delta\\bar{h}_{1,\\mathrm{high}}$")
    ax.plot(q_vals, (base_h1l - base_h1l[0]) * 1000, "^-", color="#D55E00", lw=2.2, ms=6.2, label="低基础组 $\\Delta\\bar{h}_{1,\\mathrm{low}}$")
    ax.plot(q_vals, ((base_h1h - base_h1l) - (base_h1h[0] - base_h1l[0])) * 1000, "s--", color="#475569", lw=2.0, ms=5.8, label="组间差值 $\\Delta(\\bar{h}_{1,\\mathrm{high}}-\\bar{h}_{1,\\mathrm{low}})$")
    ax.axhline(0.0, color="#334155", lw=0.9, ls=":")
    ax.set_xlabel("跨组连边比例 $q_{\\mathrm{mix}}$"); ax.set_ylabel("相对 $q_{\\mathrm{mix}}=0$ 的变化量（$\\times 10^{-3}$）")
    ax.legend(loc="lower left", fontsize=8.0); ax.grid(True)
    ax.set_title("(d) 基准权重：独立能力及其组间差值的相对变化", loc="left", fontweight="bold")

    save_all_formats(fig, out_dir, "ci4_homophily_paradox")


def main():
    t0 = time.time()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "counterintuitive_results")
    os.makedirs(out_dir, exist_ok=True)
    font = setup_scientific_style()
    print(f"[INFO] 反直觉专项仿真（N=1600, k=8, 10 次独立重复） | 字体: {font} | 输出: {out_dir}")

    run_ci1_goodhart(out_dir, n_trials=10, seed=8101)
    run_ci2_scaffolding(out_dir, n_trials=10, seed=8201)
    run_ci3_patience(out_dir, n_trials=10, seed=8301)
    run_ci4_homophily(out_dir, n_trials=10, seed=8401)

    print(f"\n[DONE] 全部 4 组反直觉仿真（SVG/PDF/PNG + CSV）完成，耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
