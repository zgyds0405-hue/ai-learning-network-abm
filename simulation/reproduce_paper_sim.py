"""
论文（ODD 规范报告第 8 节）全部 4 组基准仿真脚本 —— 大规模稀疏网络版（N = 1600）
规模：N = 1600 学习者（小世界网络 k=8, p=0.15），M = 200 轮，10 次配对独立重复。
采用稀疏边表 (src, dst) + NumPy bincount 向量化加速，输出 SVG + PDF 矢量图、PNG 预览与 CSV。
"""

import os
import csv
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def setup_scientific_style():
    candidate_fonts = [
        "PingFang SC", "Hiragino Sans GB", "Heiti TC", "STHeiti",
        "Songti SC", "Arial Unicode MS", "SimHei", "DejaVu Sans"
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = None
    for name in candidate_fonts:
        if name in available:
            chosen = name
            break
    if chosen:
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["svg.fonttype"] = "path"
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.linewidth"] = 0.9
    plt.rcParams["xtick.direction"] = "out"
    plt.rcParams["ytick.direction"] = "out"
    plt.rcParams["xtick.major.width"] = 0.8
    plt.rcParams["ytick.major.width"] = 0.8
    plt.rcParams["grid.color"] = "#D0D7DE"
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["grid.linewidth"] = 0.55
    plt.rcParams["grid.alpha"] = 0.65
    plt.rcParams["legend.frameon"] = True
    plt.rcParams["legend.framealpha"] = 0.92
    plt.rcParams["legend.edgecolor"] = "#CBD5E1"
    plt.rcParams["font.size"] = 10.2
    plt.rcParams["axes.titlesize"] = 11.2
    plt.rcParams["axes.labelsize"] = 10.2
    plt.rcParams["legend.fontsize"] = 8.8
    return chosen


def save_all_formats(fig, out_dir, stem):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{stem}.{ext}"), bbox_inches="tight")
    plt.close(fig)


PALETTE_SC = {
    "S1": "#7F8C8D",
    "S2": "#D97706",
    "S3": "#0072B2",
    "S4": "#009E73",
}

SC_LABELS = {
    "S1": "无网络：固定比例（S1）",
    "S2": "无网络：自主试错（S2, λ=0）",
    "S3": "有网络：策略参考（S3, λ=0.8, κ=0）",
    "S4": "有网络：策略+支架（S4, λ=0.8, κ=0.3）",
}

SEQ_COLORS_6 = ["#94A3B8", "#E69F00", "#56B4E9", "#009E73", "#0072B2", "#1E3A8A"]
SEQ_COLORS_4 = ["#D55E00", "#E69F00", "#0072B2", "#009E73"]


# =============================================================================
# 稀疏网络构建（返回 adj_sets, src, dst, deg）
# =============================================================================
def adj_sets_to_edges(adj_sets):
    N = len(adj_sets)
    deg = np.array([len(s) for s in adj_sets], dtype=np.float64)
    total_e = int(deg.sum())
    src = np.empty(total_e, dtype=np.int32)
    dst = np.empty(total_e, dtype=np.int32)
    pos = 0
    for i, nbrs in enumerate(adj_sets):
        k = len(nbrs)
        if k > 0:
            src[pos:pos + k] = i
            dst[pos:pos + k] = list(nbrs)
            pos += k
    return src, dst, deg


def build_small_world_sparse(N, k=8, p_rewire=0.15, rng=None):
    """快速构建 N=1600 无向无自环 Watts-Strogatz 小世界网络。"""
    if rng is None:
        rng = np.random.default_rng()
    adj = [set() for _ in range(N)]
    half_k = k // 2
    for i in range(N):
        for offset in range(1, half_k + 1):
            j = (i + offset) % N
            adj[i].add(j)
            adj[j].add(i)
    if p_rewire > 0.0:
        for i in range(N):
            for offset in range(1, half_k + 1):
                j = (i + offset) % N
                if j in adj[i] and rng.random() < p_rewire:
                    # 随机采样非邻接且非自身节点
                    for _ in range(20):
                        new_j = int(rng.integers(0, N))
                        if new_j != i and new_j not in adj[i]:
                            adj[i].remove(j)
                            adj[j].remove(i)
                            adj[i].add(new_j)
                            adj[new_j].add(i)
                            break
    src, dst, deg = adj_sets_to_edges(adj)
    return adj, src, dst, deg


def base_params():
    return dict(
        N=1600,
        k_deg=8,
        p_rewire=0.15,
        a=0.25,
        beta=0.48,
        c=0.55,
        eps=0.10,
        delta1=0.02,
        delta2=0.03,
        A_coef=100.0,
        B_coef=10.0,
        C_coef=20.0,
        tau=1.0,
        M=200,
        L=3,
        delta_P=0.5,
        theta=2.0,
        P_sat=122.0,
        lam=0.80,
        kappa=0.0,
        eta=0.05,
        sigma=0.0,
        substeps=5,
        h1_init=0.20,
        h2_init=0.10,
    )


def compute_P(h1, h2, p):
    return p["A_coef"] * h1 + p["B_coef"] * h2 + p["C_coef"] * h1 * h2


def rk4_round_sparse(h1, h2, u, src, dst, deg_safe, has_nbr, kappa, p, beta_vec=None):
    """基于稀疏边表 (src, dst) 的高效 RK4 积分（适用于 N=1600 及以上）。"""
    N = len(h1)
    dt = p["tau"] / p["substeps"]
    a = p["a"]
    beta = p["beta"] if beta_vec is None else beta_vec
    c = p["c"]
    eps, d1, d2 = p["eps"], p["delta1"], p["delta2"]
    has_kappa = kappa > 0.0

    def deriv(y1, y2):
        if has_kappa:
            pos_diff = np.maximum(y2[dst] - y2[src], 0.0)
            bar_h2_plus = np.bincount(src, weights=pos_diff, minlength=N) / deg_safe
            bar_h2_plus[~has_nbr] = 0.0
            eps_eff = eps + (1.0 - eps) * kappa * bar_h2_plus
        else:
            eps_eff = eps
        dy1 = (a * (1.0 - u) + beta * u * y2) * (1.0 - y1) - d1 * y1
        dy2 = c * u * (eps_eff + (1.0 - eps_eff) * y1) * (1.0 - y2) - d2 * y2
        return dy1, dy2

    y1, y2 = h1, h2
    for _ in range(p["substeps"]):
        k1_1, k1_2 = deriv(y1, y2)
        k2_1, k2_2 = deriv(y1 + 0.5 * dt * k1_1, y2 + 0.5 * dt * k1_2)
        k3_1, k3_2 = deriv(y1 + 0.5 * dt * k2_1, y2 + 0.5 * dt * k2_2)
        k4_1, k4_2 = deriv(y1 + dt * k3_1, y2 + dt * k3_2)
        y1 = np.clip(y1 + (dt / 6.0) * (k1_1 + 2.0 * k2_1 + 2.0 * k3_1 + k4_1), 0.0, 1.0)
        y2 = np.clip(y2 + (dt / 6.0) * (k1_2 + 2.0 * k2_2 + 2.0 * k3_2 + k4_2), 0.0, 1.0)
    return y1, y2


def run_sim_sparse(src, dst, deg, u_init, h1_init_vec, h2_init_vec, params,
                   allow_adjust=True, use_social=True, rng=None,
                   beta_vec=None, social_rule="sign", record_full_hist=False):
    """
    稀疏边表向量化仿真核心（N=1600, M=200 单次运行约 0.06 秒）。
    """
    if rng is None:
        rng = np.random.default_rng()
    p = params
    N, M, L = p["N"], p["M"], p["L"]
    E = len(src)
    lam = p["lam"] if use_social else 0.0
    kappa = p["kappa"] if use_social else 0.0
    sigma = p["sigma"]
    has_nbr = deg > 0
    deg_safe = np.where(has_nbr, deg, 1.0)

    h1 = h1_init_vec.copy()
    h2 = h2_init_vec.copy()
    u = u_init.copy()
    q = np.zeros(N, dtype=np.int8)
    m = np.zeros(N, dtype=np.int32)
    u_old = u.copy()
    G_base = np.zeros(N, dtype=np.float64)
    z_fail = np.zeros(N, dtype=np.int8)
    z_curr = np.zeros(N, dtype=np.int8)

    # 滚动窗口保存最近 L+1 轮的 P_hist 即可（或按需存全历史）
    P_ring = np.zeros((L + 1, N), dtype=np.float64)
    P_now = compute_P(h1, h2, p)
    P_ring[0] = P_now

    h1_mean = np.zeros(M + 1)
    h2_mean = np.zeros(M + 1)
    P_mean = np.zeros(M + 1)
    u_mean = np.zeros(M + 1)
    u_var = np.zeros(M + 1)
    h1_mean[0], h2_mean[0], P_mean[0] = h1.mean(), h2.mean(), P_now.mean()
    u_mean[0], u_var[0] = u.mean(), u.var()

    if record_full_hist:
        h1_hist = np.zeros((M + 1, N), dtype=np.float64)
        h2_hist = np.zeros((M + 1, N), dtype=np.float64)
        u_hist = np.zeros((M + 1, N), dtype=np.float64)
        P_hist = np.zeros((M + 1, N), dtype=np.float64)
        h1_hist[0], h2_hist[0], u_hist[0], P_hist[0] = h1, h2, u, P_now
    else:
        h1_hist = h2_hist = u_hist = P_hist = None

    for n in range(1, M + 1):
        h1, h2 = rk4_round_sparse(h1, h2, u, src, dst, deg_safe, has_nbr, kappa, p, beta_vec=beta_vec)
        P_now = compute_P(h1, h2, p)
        P_prev_L = P_ring[(n - L) % (L + 1)] if n >= L else P_ring[0]
        P_ring[n % (L + 1)] = P_now
        m += 1

        if allow_adjust:
            u_next = u.copy()
            q_next = q.copy()
            m_next = m.copy()
            u_old_next = u_old.copy()
            G_base_next = G_base.copy()
            z_fail_next = z_fail.copy()
            z_curr_next = z_curr.copy()

            reg_ready = (q == 0) & (m >= L)
            if np.any(reg_ready):
                G_all = P_now - P_prev_L
                if use_social and E > 0:
                    if sigma > 0.0:
                        P_tilde_e = P_now[dst] + rng.normal(0.0, sigma, size=E)
                    else:
                        P_tilde_e = P_now[dst]
                    P_nbr_mean = np.bincount(src, weights=P_tilde_e, minlength=N) / deg_safe
                    cond_lead = np.where(has_nbr, P_now < P_nbr_mean + p["theta"], P_now < p["P_sat"])
                else:
                    P_tilde_e = None
                    cond_lead = P_now < p["P_sat"]

                trig_mask = reg_ready & (G_all <= p["delta_P"]) & cond_lead
                trig_idx = np.where(trig_mask)[0]
                if len(trig_idx) > 0:
                    # 默认自主探索方向
                    z_all = np.where(
                        z_fail != 0,
                        -z_fail,
                        np.where(rng.random(N) < 0.5, 1, -1)
                    ).astype(np.int8)

                    if use_social and lam > 0.0 and E > 0:
                        better_e = P_tilde_e > P_now[src]
                        better_cnt = np.bincount(src, weights=better_e, minlength=N)
                        has_better = better_cnt > 0
                        cnt_safe = np.where(has_better, better_cnt, 1.0)

                        if social_rule == "sign":
                            u_sum = np.bincount(src, weights=better_e * u[dst], minlength=N)
                            diff_u = (u_sum / cnt_safe) - u
                            valid_s = has_better & (np.abs(diff_u) > 1e-12)
                            s_dir = np.where(diff_u > 0, 1, -1).astype(np.int8)
                            follow = rng.random(N) < 0.5 * (1.0 + lam)
                            z_social = np.where(follow, s_dir, -s_dir).astype(np.int8)
                            z_all = np.where(valid_s, z_social, z_all)
                        elif social_rule == "smooth":
                            u_sum = np.bincount(src, weights=better_e * u[dst], minlength=N)
                            diff_u = np.clip((u_sum / cnt_safe) - u, -1.0, 1.0)
                            p_plus = 0.5 * (1.0 + lam * diff_u)
                            z_social = np.where(rng.random(N) < p_plus, 1, -1).astype(np.int8)
                            z_all = np.where(has_better, z_social, z_all)
                        elif social_rule == "vote":
                            more_e = better_e & (u[dst] > u[src] + 1e-12)
                            less_e = better_e & (u[dst] < u[src] - 1e-12)
                            more_cnt = np.bincount(src, weights=more_e, minlength=N)
                            less_cnt = np.bincount(src, weights=less_e, minlength=N)
                            s_vote = (more_cnt - less_cnt) / cnt_safe
                            p_plus = 0.5 * (1.0 + lam * s_vote)
                            z_social = np.where(rng.random(N) < p_plus, 1, -1).astype(np.int8)
                            z_all = np.where(has_better, z_social, z_all)

                    z_vec = z_all[trig_idx]
                    z_vec = np.where(u[trig_idx] <= 1e-12, 1, z_vec)
                    z_vec = np.where(u[trig_idx] >= 1.0 - 1e-12, -1, z_vec)

                    u_old_next[trig_idx] = u[trig_idx]
                    G_base_next[trig_idx] = G_all[trig_idx]
                    u_next[trig_idx] = np.clip(u[trig_idx] + p["eta"] * z_vec, 0.0, 1.0)
                    q_next[trig_idx] = 1
                    m_next[trig_idx] = 0
                    z_curr_next[trig_idx] = z_vec

            trial_done = (q == 1) & (m >= L)
            if np.any(trial_done):
                td_idx = np.where(trial_done)[0]
                G_trial = P_now[td_idx] - P_prev_L[td_idx]
                keep = G_trial > np.maximum(p["delta_P"], G_base[td_idx])
                u_next[td_idx] = np.where(keep, u[td_idx], u_old[td_idx])
                z_fail_next[td_idx] = np.where(keep, 0, z_curr[td_idx]).astype(np.int8)
                q_next[td_idx] = 0
                m_next[td_idx] = 0

            u, q, m = u_next, q_next, m_next
            u_old, G_base, z_fail, z_curr = u_old_next, G_base_next, z_fail_next, z_curr_next

        h1_mean[n] = h1.mean()
        h2_mean[n] = h2.mean()
        P_mean[n] = P_now.mean()
        u_mean[n] = u.mean()
        u_var[n] = u.var()
        if record_full_hist:
            h1_hist[n], h2_hist[n], u_hist[n], P_hist[n] = h1, h2, u, P_now

    return dict(
        h1_mean=h1_mean, h2_mean=h2_mean, P_mean=P_mean,
        u_mean=u_mean, u_var=u_var,
        h1_final=h1, h2_final=h2, P_final=P_now, u_final=u,
        h1_hist=h1_hist, h2_hist=h2_hist, u_hist=u_hist, P_hist=P_hist,
    )


def make_paired_trials_sparse(N, k_deg, p_rewire, h1_init, h2_init, n_trials, seed):
    rng = np.random.default_rng(seed)
    trials = []
    for _ in range(n_trials):
        t_seed = int(rng.integers(0, 10**9))
        r = np.random.default_rng(t_seed)
        _, src, dst, deg = build_small_world_sparse(N, k=k_deg, p_rewire=p_rewire, rng=r)
        u_init = r.permutation(np.linspace(0.0, 1.0, N))
        h1_0 = np.full(N, h1_init)
        h2_0 = np.full(N, h2_init)
        trials.append((t_seed, src, dst, deg, u_init, h1_0, h2_0))
    return trials


def generate_paper_figures(out_dir):
    p0 = base_params()
    N, M = p0["N"], p0["M"]
    t = np.arange(M + 1)
    n_trials = 10
    trials = make_paired_trials_sparse(
        N, p0["k_deg"], p0["p_rewire"], p0["h1_init"], p0["h2_init"],
        n_trials=n_trials, seed=2026
    )

    # --- 图 1：有网络 vs 无网络 ---
    configs = {
        "S1": (False, False, 0.0, 0.0),
        "S2": (True,  False, 0.0, 0.0),
        "S3": (True,  True,  0.8, 0.0),
        "S4": (True,  True,  0.8, 0.3),
    }
    res1 = {sc: [] for sc in configs}
    for t_seed, src, dst, deg, u_init, h1_0, h2_0 in trials:
        for idx, (sc, (allow_adj, use_soc, lam, kap)) in enumerate(configs.items()):
            p = dict(p0, lam=lam, kappa=kap)
            r = run_sim_sparse(src, dst, deg, u_init, h1_0, h2_0, p,
                               allow_adjust=allow_adj, use_social=use_soc,
                               rng=np.random.default_rng(t_seed + 100 * (idx + 1)))
            res1[sc].append(r)

    with open(os.path.join(out_dir, "paper_table5_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["情景", "末期u均值", "末期u方差", "末期h1均值", "末期h2均值", "末期P均值"])
        print(f"=== [N={N}] 表 5：有网络 vs 无网络（M={M}，{n_trials} 次重复）===")
        for sc in configs:
            um = np.mean([r["u_mean"][-1] for r in res1[sc]])
            uv = np.mean([r["u_var"][-1] for r in res1[sc]])
            h1m = np.mean([r["h1_mean"][-1] for r in res1[sc]])
            h2m = np.mean([r["h2_mean"][-1] for r in res1[sc]])
            Pm = np.mean([r["P_mean"][-1] for r in res1[sc]])
            w.writerow([SC_LABELS[sc], f"{um:.4f}", f"{uv:.4f}", f"{h1m:.4f}", f"{h2m:.4f}", f"{Pm:.2f}"])
            print(f"  {sc}: u={um:.4f}, V_u={uv:.4f}, h1={h1m:.4f}, h2={h2m:.4f}, P={Pm:.2f}")

    fig, axes = plt.subplots(2, 3, figsize=(14.0, 8.0), constrained_layout=True)
    fig.suptitle(f"有网络与无网络情景下的长期演化对比（N = {N}，M = {M} 轮，{n_trials} 次独立重复）",
                 fontsize=13.5, fontweight="bold")
    lstyles = {"S1": "--", "S2": "-.", "S3": "-", "S4": "-"}
    lwidths = {"S1": 1.7, "S2": 2.0, "S3": 2.3, "S4": 2.3}

    ax = axes[0, 0]
    for sc in configs:
        arr = np.array([r["u_mean"] for r in res1[sc]])
        m, s = arr.mean(0), arr.std(0)
        ax.plot(t, m, color=PALETTE_SC[sc], ls=lstyles[sc], lw=lwidths[sc], label=SC_LABELS[sc])
        ax.fill_between(t, m - s, m + s, color=PALETTE_SC[sc], alpha=0.14)
    ax.set_title("(a) 群体 AI 使用比例均值 $\\bar{u}^{(n)}$", loc="left", fontweight="bold")
    ax.set_xlabel("学习轮次 $n$"); ax.set_ylabel("AI 使用比例均值 $\\bar{u}$"); ax.grid(True)

    ax = axes[0, 1]
    for sc in configs:
        arr = np.array([r["u_var"] for r in res1[sc]])
        m, s = arr.mean(0), arr.std(0)
        ax.plot(t, m, color=PALETTE_SC[sc], ls=lstyles[sc], lw=lwidths[sc])
        ax.fill_between(t, np.maximum(0, m - s), m + s, color=PALETTE_SC[sc], alpha=0.14)
    ax.set_title("(b) AI 使用比例方差 $V_u^{(n)}$（趋同程度）", loc="left", fontweight="bold")
    ax.set_xlabel("学习轮次 $n$"); ax.set_ylabel("使用比例方差 $V_u$"); ax.grid(True)

    ax = axes[0, 2]
    bins = np.linspace(0.0, 1.0, 25)
    for sc, alpha, lw in [("S1", 0.14, 1.1), ("S2", 0.22, 1.5), ("S3", 0.28, 2.0), ("S4", 0.24, 2.0)]:
        u_all = np.concatenate([r["u_final"] for r in res1[sc]])
        ax.hist(u_all, bins=bins, density=True, histtype="stepfilled",
                alpha=alpha, color=PALETTE_SC[sc], edgecolor=PALETTE_SC[sc], lw=lw)
    ax.set_title("(c) 末期（第 200 轮）使用比例分布密度", loc="left", fontweight="bold")
    ax.set_xlabel("末期 AI 使用比例 $u_i^{(200)}$"); ax.set_ylabel("概率密度"); ax.grid(True)

    ax = axes[1, 0]
    for sc in configs:
        arr = np.array([r["h1_mean"] for r in res1[sc]])
        m, s = arr.mean(0), arr.std(0)
        ax.plot(t, m, color=PALETTE_SC[sc], ls=lstyles[sc], lw=lwidths[sc])
        ax.fill_between(t, m - s, m + s, color=PALETTE_SC[sc], alpha=0.14)
    ax.set_title("(d) 独立能力均值 $\\bar{h}_1(t)$", loc="left", fontweight="bold")
    ax.set_xlabel("学习轮次 $n$"); ax.set_ylabel("独立能力 $\\bar{h}_1$"); ax.grid(True)
    axins = ax.inset_axes([0.38, 0.16, 0.57, 0.48])
    for sc in configs:
        arr = np.array([r["h1_mean"] for r in res1[sc]])
        axins.plot(t[40:], arr.mean(0)[40:], color=PALETTE_SC[sc], ls=lstyles[sc], lw=1.6)
    axins.set_title("第 40-200 轮局部放大", fontsize=8.0)
    axins.tick_params(labelsize=7.5); axins.grid(True, alpha=0.5)

    ax = axes[1, 1]
    for sc in configs:
        arr = np.array([r["h2_mean"] for r in res1[sc]])
        m, s = arr.mean(0), arr.std(0)
        ax.plot(t, m, color=PALETTE_SC[sc], ls=lstyles[sc], lw=lwidths[sc])
        ax.fill_between(t, m - s, m + s, color=PALETTE_SC[sc], alpha=0.14)
    ax.set_title("(e) AI 协作能力均值 $\\bar{h}_2(t)$", loc="left", fontweight="bold")
    ax.set_xlabel("学习轮次 $n$"); ax.set_ylabel("AI 协作能力 $\\bar{h}_2$"); ax.grid(True)

    ax = axes[1, 2]
    for sc, lbl in [("S3", "有网络 S3 相对无网络 S2"), ("S4", "有网络 S4 相对无网络 S2")]:
        dP = np.array([r3["P_mean"] - r2["P_mean"] for r3, r2 in zip(res1[sc], res1["S2"])])
        m, s = dP.mean(0), dP.std(0)
        ax.plot(t, m, color=PALETTE_SC[sc], lw=2.2, label=lbl)
        ax.fill_between(t, m - s, m + s, color=PALETTE_SC[sc], alpha=0.16)
    ax.axhline(0.0, color="#334155", lw=0.9, ls=":")
    ax.set_title("(f) 外显表现网络净效应 $\\Delta\\bar{P}(t)$", loc="left", fontweight="bold")
    ax.set_xlabel("学习轮次 $n$"); ax.set_ylabel("相对 S2 净差值（分）")
    ax.legend(loc="lower right", fontsize=8.5); ax.grid(True)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.055),
               frameon=True, fontsize=9.6)
    save_all_formats(fig, out_dir, "fig1_network_vs_nonetwork")

    # --- 图 2：不同社会参考强度 lambda ---
    lam_list = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    res2 = {lv: [] for lv in lam_list}
    for t_seed, src, dst, deg, u_init, h1_0, h2_0 in trials:
        for idx, lv in enumerate(lam_list):
            p = dict(p0, lam=lv, kappa=0.0)
            r = run_sim_sparse(src, dst, deg, u_init, h1_0, h2_0, p,
                               allow_adjust=True, use_social=(lv > 0.0),
                               rng=np.random.default_rng(t_seed + 500 * (idx + 1)))
            res2[lv].append(r)

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.2), constrained_layout=True)
    fig.suptitle(f"不同社会参考强度 $\\lambda$ 下群体习惯与双能力的演化（N = {N}，M = {M} 轮）",
                 fontsize=13.2, fontweight="bold")
    for i, lv in enumerate(lam_list):
        col = SEQ_COLORS_6[i]
        ls = "--" if lv == 0.0 else "-"
        lw = 1.9 if lv == 0.0 else 2.1
        lbl = f"$\\lambda = {lv:.1f}$" + ("（无网络参考）" if lv == 0.0 else "")
        arr_u = np.array([r["u_mean"] for r in res2[lv]])
        axes[0, 0].plot(t, arr_u.mean(0), color=col, ls=ls, lw=lw, label=lbl)
        axes[0, 0].fill_between(t, arr_u.mean(0) - arr_u.std(0), arr_u.mean(0) + arr_u.std(0), color=col, alpha=0.09)
        arr_v = np.array([r["u_var"] for r in res2[lv]])
        axes[0, 1].plot(t, arr_v.mean(0), color=col, ls=ls, lw=lw)
        axes[0, 1].fill_between(t, np.maximum(0, arr_v.mean(0) - arr_v.std(0)), arr_v.mean(0) + arr_v.std(0), color=col, alpha=0.09)
        axes[1, 0].plot(t[20:], np.mean([r["h1_mean"] for r in res2[lv]], 0)[20:], color=col, ls=ls, lw=lw)
        axes[1, 1].plot(t[20:], np.mean([r["h2_mean"] for r in res2[lv]], 0)[20:], color=col, ls=ls, lw=lw)
    axes[0, 0].set_title("(a) AI 使用比例均值 $\\bar{u}^{(n)}$", loc="left", fontweight="bold")
    axes[0, 1].set_title("(b) AI 使用比例方差 $V_u^{(n)}$", loc="left", fontweight="bold")
    axes[1, 0].set_title("(c) 独立能力均值 $\\bar{h}_1(t)$（第 20-200 轮）", loc="left", fontweight="bold")
    axes[1, 1].set_title("(d) AI 协作能力均值 $\\bar{h}_2(t)$（第 20-200 轮）", loc="left", fontweight="bold")
    for ax, yl in zip(axes.flat, ["AI 使用比例均值 $\\bar{u}$", "使用比例方差 $V_u$", "独立能力 $\\bar{h}_1$", "AI 协作能力 $\\bar{h}_2$"]):
        ax.set_xlabel("学习轮次 $n$"); ax.set_ylabel(yl); ax.grid(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.075), frameon=True, fontsize=9.4)
    save_all_formats(fig, out_dir, "fig2_lambda_evolution")

    # --- 图 3：多参数敏感性（10 次独立重复平均） ---
    sub_trials = trials
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), constrained_layout=True)
    fig.suptitle(f"不同参数设置下社交网络中的独立能力 $\\bar{{h}}_1$（实线）与 AI 协作能力 $\\bar{{h}}_2$（虚线，N = {N}）",
                 fontsize=12.8, fontweight="bold")
    for i, bv in enumerate([0.05, 0.20, 0.48, 0.70]):
        h1_a, h2_a = [], []
        for t_seed, src, dst, deg, u_init, h1_0, h2_0 in sub_trials:
            r = run_sim_sparse(src, dst, deg, u_init, h1_0, h2_0, dict(p0, beta=bv, lam=0.8, kappa=0.0), True, True,
                               rng=np.random.default_rng(t_seed + 10 * i + 1))
            h1_a.append(r["h1_mean"]); h2_a.append(r["h2_mean"])
        axes[0, 0].plot(t, np.mean(h1_a, 0), color=SEQ_COLORS_4[i], ls="-", lw=2.1, label=f"$\\beta={bv:.2f}$")
        axes[0, 0].plot(t, np.mean(h2_a, 0), color=SEQ_COLORS_4[i], ls="--", lw=1.8)
    axes[0, 0].set_title("(a) AI 知识内化效率 $\\beta$ 的影响", loc="left", fontweight="bold")
    axes[0, 0].legend(loc="lower right", ncol=2, title="知识内化效率", title_fontsize=8.5)

    for i, kv in enumerate([0.0, 0.25, 0.50, 0.85]):
        h1_a, h2_a = [], []
        for t_seed, src, dst, deg, u_init, h1_0, h2_0 in sub_trials:
            p = dict(p0, lam=0.8, kappa=kv, h1_init=0.05, h2_init=0.05, eps=0.05)
            r = run_sim_sparse(src, dst, deg, u_init, np.full(N, 0.05), np.full(N, 0.05), p, True, True,
                               rng=np.random.default_rng(t_seed + 20 * i + 2))
            h1_a.append(r["h1_mean"]); h2_a.append(r["h2_mean"])
        axes[0, 1].plot(t[:100], np.mean(h1_a, 0)[:100], color=SEQ_COLORS_4[i], ls="-", lw=2.0, label=f"$\\kappa={kv:.2f}$")
        axes[0, 1].plot(t[:100], np.mean(h2_a, 0)[:100], color=SEQ_COLORS_4[i], ls="--", lw=1.9)
    axes[0, 1].set_title("(b) 同伴技巧支架 $\\kappa$ 的影响（低基础起步）", loc="left", fontweight="bold")
    axes[0, 1].legend(loc="lower right", ncol=2, title="技巧支架强度", title_fontsize=8.5)

    for i, ev in enumerate([0.02, 0.05, 0.10, 0.20]):
        h1_a, h2_a = [], []
        for t_seed, src, dst, deg, u_init, h1_0, h2_0 in sub_trials:
            r = run_sim_sparse(src, dst, deg, u_init, h1_0, h2_0, dict(p0, lam=0.8, kappa=0.0, eta=ev), True, True,
                               rng=np.random.default_rng(t_seed + 30 * i + 3))
            h1_a.append(r["h1_mean"]); h2_a.append(r["h2_mean"])
        axes[1, 0].plot(t[20:], np.mean(h1_a, 0)[20:], color=SEQ_COLORS_4[i], ls="-", lw=2.1, label=f"$\\eta={ev:.2f}$")
        axes[1, 0].plot(t[20:], np.mean(h2_a, 0)[20:], color=SEQ_COLORS_4[i], ls="--", lw=1.9)
    axes[1, 0].set_title("(c) 单步试探幅度 $\\eta$ 的影响（第 20-200 轮）", loc="left", fontweight="bold")
    axes[1, 0].legend(loc="center right", ncol=2, title="试探步长", title_fontsize=8.5)

    for i, sv in enumerate([0.0, 2.0, 6.0, 12.0]):
        h1_a, h2_a = [], []
        for t_seed, src, dst, deg, u_init, h1_0, h2_0 in sub_trials:
            r = run_sim_sparse(src, dst, deg, u_init, h1_0, h2_0, dict(p0, lam=0.8, kappa=0.0, sigma=sv), True, True,
                               rng=np.random.default_rng(t_seed + 40 * i + 4))
            h1_a.append(r["h1_mean"]); h2_a.append(r["h2_mean"])
        axes[1, 1].plot(t[20:], np.mean(h1_a, 0)[20:], color=SEQ_COLORS_4[i], ls="-", lw=2.1, label=f"$\\sigma={sv:.1f}$")
        axes[1, 1].plot(t[20:], np.mean(h2_a, 0)[20:], color=SEQ_COLORS_4[i], ls="--", lw=1.9)
    axes[1, 1].set_title("(d) 邻居成绩观测噪声 $\\sigma$ 的影响（第 20-200 轮）", loc="left", fontweight="bold")
    axes[1, 1].legend(loc="center right", ncol=2, title="观测噪声标准差", title_fontsize=8.5)

    for ax in axes.flat:
        ax.set_xlabel("学习轮次 $n$")
        ax.set_ylabel("能力均值（实线 $\\bar{h}_1$ / 虚线 $\\bar{h}_2$）")
        ax.grid(True)
    save_all_formats(fig, out_dir, "fig3_parameter_sensitivity")

    # --- 图 4：(beta, lambda) 稳态相图 ---
    betas = np.array([0.00, 0.10, 0.20, 0.35, 0.50, 0.65])
    lams = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    U_g = np.zeros((len(lams), len(betas)))
    H1_g = np.zeros_like(U_g)
    H2_g = np.zeros_like(U_g)
    for i, lv in enumerate(lams):
        for j, bv in enumerate(betas):
            uv, h1v, h2v = [], [], []
            for t_seed, src, dst, deg, u_init, h1_0, h2_0 in trials:
                r = run_sim_sparse(src, dst, deg, u_init, h1_0, h2_0,
                                   dict(p0, beta=float(bv), lam=float(lv), kappa=0.0),
                                   True, lv > 0.0, rng=np.random.default_rng(t_seed + i * 31 + j * 7))
                uv.append(r["u_mean"][-1]); h1v.append(r["h1_mean"][-1]); h2v.append(r["h2_mean"][-1])
            U_g[i, j], H1_g[i, j], H2_g[i, j] = np.mean(uv), np.mean(h1v), np.mean(h2v)

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3), constrained_layout=True)
    fig.suptitle(f"参数平面 $(\\beta,\\ \\lambda)$ 上第 200 轮群体稳态相图（N = {N}）",
                 fontsize=13.0, fontweight="bold")
    specs = [
        (U_g,  "(a) 末期 AI 使用比例 $\\bar{u}^{(200)}$", "YlGnBu", "{:.2f}"),
        (H1_g, "(b) 末期独立能力 $\\bar{h}_1^{(200)}$",   "viridis", "{:.3f}"),
        (H2_g, "(c) 末期 AI 协作能力 $\\bar{h}_2^{(200)}$", "cividis", "{:.3f}"),
    ]
    for ax, (mat, title, cmap, fmt) in zip(axes, specs):
        im = ax.imshow(mat, origin="lower", aspect="auto", cmap=cmap)
        ax.set_xticks(np.arange(len(betas))); ax.set_xticklabels([f"{b:.2f}" for b in betas])
        ax.set_yticks(np.arange(len(lams))); ax.set_yticklabels([f"{l:.1f}" for l in lams])
        ax.set_xlabel("AI 知识内化效率 $\\beta$"); ax.set_ylabel("社会参考强度 $\\lambda$")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)
        mid = 0.5 * (mat.min() + mat.max())
        for r_i in range(len(lams)):
            for c_j in range(len(betas)):
                val = mat[r_i, c_j]
                tc = "white" if ((cmap == "YlGnBu" and val > mid) or (cmap in ("viridis", "cividis") and val < mid)) else "#111111"
                ax.text(c_j, r_i, fmt.format(val), ha="center", va="center", fontsize=7.8, color=tc, fontweight="semibold")
        cbar = fig.colorbar(im, ax=ax, shrink=0.92, pad=0.03)
        cbar.ax.tick_params(labelsize=8.2)
    save_all_formats(fig, out_dir, "fig4_phase_heatmap")


def main():
    t0 = time.time()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_results")
    os.makedirs(out_dir, exist_ok=True)
    font = setup_scientific_style()
    print(f"[INFO] N=1600 论文基准实验复现 | 字体: {font} | 输出: {out_dir}")
    generate_paper_figures(out_dir)
    print(f"[DONE] N=1600 论文 4 组仿真图（SVG/PDF/PNG）与 CSV 完成，耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
