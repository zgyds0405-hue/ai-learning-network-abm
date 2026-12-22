"""首轮 RK4 步长比较和基准边界检查。在随附 simulation 目录直接运行。"""
from pathlib import Path
import csv
import numpy as np
import reproduce_paper_sim as core


def check():
    p = core.base_params()
    n = p["N"]
    trials = core.make_paired_trials_sparse(n, p["k_deg"], p["p_rewire"],
        p["h1_init"], p["h2_init"], n_trials=1, seed=2026)
    trial_seed, src, dst, deg, u0, h10, h20 = trials[0]
    assert p["tau"] == 1 and p["substeps"] == 5
    valid = deg > 0
    safe = np.where(valid, deg, 1.0)
    # 使用同一网络、初值和练习比例。只比较第一轮，不执行轮末决策。
    def step(k):
        return core.rk4_round_sparse(h10, h20, u0, src, dst, safe, valid,
            p["kappa"], dict(p, substeps=k))
    coarse, fine = step(5), step(10)
    errors = [float(np.max(np.abs(a - b))) for a, b in zip(coarse, fine)]
    assert [f"{e:.2e}" for e in errors] == ["3.09e-08", "4.45e-08"]
    assert core.compute_P(0., 0., p) == 0.
    assert core.compute_P(1., 1., p) == 130.
    # S1 沿用正文的基准实验及其随机数设置，逐人、逐轮检查。
    result = core.run_sim_sparse(src, dst, deg, u0, h10, h20, dict(p, lam=0., kappa=0.),
        allow_adjust=False, use_social=False, rng=np.random.default_rng(trial_seed + 100),
        record_full_hist=True)
    assert result["u_hist"].shape == (p["M"]+1, n)
    assert np.all(result["u_hist"] == u0[None,:])
    for field in ["h1_hist", "h2_hist", "u_hist"]:
        y = result[field]
        assert np.all(np.isfinite(y)) and np.all((y >= 0.) & (y <= 1.))
    out = Path(__file__).resolve().parent / "check"
    out.mkdir(exist_ok=True)
    with (out/"numerics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["主种子","首组种子","人数","首轮步长","加密步长","独立能力最大绝对差",
                    "协作能力最大绝对差","S1比例不变的轮数（不含初始）","基准评分下界","基准评分上界"])
        w.writerow([2026,trial_seed,n,p["tau"]/5,p["tau"]/10,*errors,p["M"],
                    core.compute_P(0.,0.,p),core.compute_P(1.,1.,p)])
    print("First-round maximum differences", errors)
    print("S1 fixed-share and bounded-state checks passed. Baseline score endpoints 0, 130.")


if __name__ == "__main__":
    check()

