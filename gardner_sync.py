#!/usr/bin/env python3
"""
gardner_sync.py

实现：QPSK 基带信号生成 + Gardner 定时误差检测器闭环同步（插值器、误差检测、环路滤波器）
并在不同低 SNR 下评估锁定时间与收敛误差，保存结果与评测文档，支持打包为 .zip。

依赖:
  numpy, scipy, matplotlib, tqdm (可选)
用法示例:
  python gardner_sync.py --run --snr_list 0 2 4 --trials 20 --outdir results
  python gardner_sync.py --zip --run

脚本会在 outdir 下生成：
  - sync_results.pkl (原始数值结果，numpy 保存)
  - plots: 时间跟踪图、误差随 SNR 的统计图
  - EVALUATION.md （实验结果写入）
  - gardner_package.zip （包含当前 .py 与 EVALUATION.md）

注意：默认参数为便于快速测试，不同任务可以通过命令行参数调整。
"""
import os
import sys
import argparse
import numpy as np
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pickle
from datetime import datetime
try:
    from tqdm import trange, tqdm
except Exception:
    def trange(x):
        return range(x)
    def tqdm(x, **k):
        return x
import zipfile

# ----------------------------
# Utility: root-raised-cosine pulse
# ----------------------------
def srrc_pulse(sps, span, beta):
    """
    生成 SRRC (square-root raised cosine) 脉冲（符号域）
    sps: samples per symbol
    span: pulse 长度，以符号数计（两侧），总长 = span*2*sps + 1
    beta: roll-off
    """
    N = span * 2 * sps + 1
    t = np.arange(-span*sps, span*sps + 1) / float(sps)
    # avoid divide by zero
    p = np.zeros_like(t)
    for i, ti in enumerate(t):
        if abs(1 - (4*beta*ti)**2) < 1e-8:
            # special case
            p[i] = (np.pi/4) * np.sinc(1/(2*beta))
        else:
            num = np.sinc(ti) * np.cos(np.pi * beta * ti)
            den = 1 - (2*beta*ti)**2
            p[i] = num / den
    # normalize energy
    p = p / np.sqrt(np.sum(np.abs(p)**2))
    return p

# ----------------------------
# Upsample & pulse-shape
# ----------------------------
def tx_signal(qpsk_symbols, sps=8, span=6, beta=0.25):
    pulse = srrc_pulse(sps, span, beta)
    # upsample: insert zeros
    up = np.zeros(len(qpsk_symbols) * sps, dtype=complex)
    up[::sps] = qpsk_symbols
    tx = np.convolve(up, pulse, mode='full')
    # center trimming: return both tx and pulse for alignment info
    return tx, pulse

# ----------------------------
# AWGN addition (complex)
# ----------------------------
def awgn(signal_in, snr_db):
    # signal power (per complex sample)
    p_signal = np.mean(np.abs(signal_in)**2)
    snr_linear = 10**(snr_db/10.0)
    noise_power = p_signal / snr_linear
    noise_std = np.sqrt(noise_power/2.0)
    noise = noise_std * (np.random.randn(len(signal_in)) + 1j*np.random.randn(len(signal_in)))
    return signal_in + noise

# ----------------------------
# Simple linear interpolator for complex signal
# sample_at(rx, x) where x is fractional sample index (0-based)
# ----------------------------
def sample_at(rx, x):
    # clamp to valid range: need rx[i] and rx[i+1]
    if x < 0:
        x = 0.0
    if x >= len(rx)-1:
        x = len(rx)-1.000001
    i = int(np.floor(x))
    frac = x - i
    return (1-frac)*rx[i] + frac*rx[i+1]

# ----------------------------
# Gardner loop implementation
# ----------------------------
def gardner_loop(rx, sps, init_tau_frac, Kp=-0.01, Ki=-0.0001, n_symbols=None, lock_threshold=0.01, lock_win=10):
    """
    rx: oversampled received signal (complex)
    sps: samples per symbol
    init_tau_frac: initial timing offset in fraction of symbol (0..1)
    returns:
      tau_history: per-symbol tau estimate (fractional, in samples)
      e_history: error detector output per symbol
      lock_time: index when locked (None if not locked)
    Implementation notes:
      Use symbol indexing k from 1 .. n_symbols-2 (to permit prev/next)
      Sample points:
        t_prev = (k-1)*sps + tau
        t_mid  = (k-0.5)*sps + tau
        t_next = (k+1)*sps + tau
      error e = Re{ conj(rx_mid) * (rx_next - rx_prev) }
      loop filter: integrator + proportional
    """
    if n_symbols is None:
        # estimate based on rx length
        n_symbols = int(len(rx) / sps) - 4
    tau = init_tau_frac * sps  # in samples
    integ = 0.0
    tau_history = []
    e_history = []
    locked_idx = None
    consec_ok = 0

    for k in range(1, n_symbols-1):
        t_prev = (k-1)*sps + tau
        t_mid  = (k-0.5)*sps + tau
        t_next = (k+1)*sps + tau
        # sample
        s_prev = sample_at(rx, t_prev)
        s_mid  = sample_at(rx, t_mid)
        s_next = sample_at(rx, t_next)
        # Gardner TED (complex): e = Re{ conj(s_mid) * (s_next - s_prev) }
        e = np.real(np.conj(s_mid) * (s_next - s_prev))
        # loop filter
        integ += e
        delta = Kp * e + Ki * integ
        tau += delta
        # wrap tau to keep within reasonable bound +/- sps (not strictly necessary)
        if tau < -sps:
            tau += sps
        if tau > 2*sps:
            tau -= sps
        tau_history.append(tau / sps)  # record as fraction of symbol
        e_history.append(e)
        # locking detection: abs timing error < threshold
        # we don't know true offset here; user code will compare with true initial offset
        # Instead, define "self-lock" as small delta updates (|delta| < small) for several symbols
        if abs(delta) < lock_threshold:
            consec_ok += 1
        else:
            consec_ok = 0
        if consec_ok >= lock_win and locked_idx is None:
            locked_idx = k
    return np.array(tau_history), np.array(e_history), locked_idx

# ----------------------------
# Single-run: generate signal, add offset & noise, run loop
# ----------------------------
def run_single(n_symbols=2000, sps=8, timing_offset=0.3, snr_db=2.0, Kp=-0.01, Ki=-0.0001, seed=None):
    # set random
    if seed is not None:
        np.random.seed(seed)
    # generate QPSK symbols
    bits = np.random.randint(0, 4, n_symbols)
    # Gray mapping: 0->1+1j,1->-1+1j,2->-1-1j,3->1-1j
    mapping = {0:1+1j, 1:-1+1j, 2:-1-1j, 3:1-1j}
    sym = np.array([mapping[b] for b in bits], dtype=complex) / np.sqrt(2.0)  # unit energy
    # pulse-shape
    tx, pulse = tx_signal(sym, sps=sps, span=6, beta=0.25)
    # To simulate continuous-time and receiver sampling clock offset, we'll assume receiver samples at the same rate (sps),
    # but with relative timing offset: receiver will use fractional tau when taking symbol/mid samples.
    # Create received signal with AWGN (we keep tx as continuous oversampled)
    rx = awgn(tx, snr_db)
    # Run Gardner with initial timing estimate 0 and unknown true offset introduced as "timing_offset" (interpreted as true offset between symbol grid and sampling)
    # To simulate that, we shift rx by timing_offset*sps samples when computing "true" sample times. But the loop doesn't know true offset.
    # For convenience, we will shift the rx by applying a pure fractional delay via interpolation when sampling - i.e., the sampling instants include the true offset.
    # Implementation: we will provide rx as-is, and set init_tau to some value (e.g., random), while in sample indices we will treat tau relative to the receiver's clock.
    # Here we simulate the receiver initial estimate being 0 and true offset being timing_offset => we emulate that by starting loop with init_tau_frac = timing_offset
    init_tau_frac = timing_offset
    tau_hist, e_hist, locked_idx = gardner_loop(rx, sps, init_tau_frac, Kp=Kp, Ki=Ki, n_symbols=n_symbols)
    # compute residual error: difference between tau history and true offset
    # tau_history is estimates in fraction-of-symbol; true offset is timing_offset
    # residual per symbol:
    residual = tau_hist - timing_offset
    # wrap to [-0.5, 0.5]
    residual = (residual + 0.5) % 1.0 - 0.5
    return {
        'tau_history': tau_hist,
        'e_history': e_hist,
        'locked_idx': locked_idx,
        'residual': residual,
        'timing_offset': timing_offset,
        'sps': sps,
        'snr_db': snr_db,
    }

# ----------------------------
# Experiment runner (multiple trials & SNRs)
# ----------------------------
def run_experiments(snr_list, trials=20, n_symbols=2000, sps=8, timing_offset=0.3, Kp=-0.01, Ki=-0.0001, outdir="results"):
    os.makedirs(outdir, exist_ok=True)
    all_results = {}
    for snr in snr_list:
        print(f"Running SNR={snr} dB, trials={trials}")
        results_per_snr = []
        for t in trange(trials):
            res = run_single(n_symbols=n_symbols, sps=sps, timing_offset=timing_offset, snr_db=snr, Kp=Kp, Ki=Ki, seed=None)
            results_per_snr.append(res)
        all_results[snr] = results_per_snr
    # save to file
    fname = os.path.join(outdir, "sync_results.pkl")
    with open(fname, "wb") as f:
        pickle.dump(all_results, f)
    print("Saved results to:", fname)
    return all_results

# ----------------------------
# Analysis & plotting
# ----------------------------
def analyze_and_plot(all_results, outdir="results"):
    os.makedirs(outdir, exist_ok=True)
    # metrics: for each SNR, compute:
    #  - mean lock time in symbols (locked_idx)
    #  - fraction locked
    #  - final residual RMS (use last 100 samples)
    snr_list = sorted(all_results.keys())
    lock_stats = []
    rms_stats = []
    frac_locked = []
    for snr in snr_list:
        trials = all_results[snr]
        locked_times = []
        rms_final = []
        locked_count = 0
        for tr in trials:
            if tr['locked_idx'] is not None:
                locked_times.append(tr['locked_idx'])
                locked_count += 1
            # residual: last 100 samples or all
            resid = tr['residual'][-100:] if len(tr['residual']) >= 100 else tr['residual']
            rms = np.sqrt(np.mean(resid**2))
            rms_final.append(rms)
        mean_lock = np.mean(locked_times) if len(locked_times) > 0 else np.nan
        lock_stats.append(mean_lock)
        rms_stats.append(np.mean(rms_final))
        frac_locked.append(locked_count / float(len(trials)))
    # plots
    plt.figure()
    plt.plot(snr_list, frac_locked, marker='o')
    plt.xlabel("SNR (dB)"); plt.ylabel("Fraction locked")
    plt.grid(True)
    plt.title("Fraction locked vs SNR")
    plt.savefig(os.path.join(outdir, "fraction_locked_vs_snr.png"))
    plt.close()

    plt.figure()
    plt.plot(snr_list, rms_stats, marker='o')
    plt.xlabel("SNR (dB)"); plt.ylabel("Residual RMS (symbols)")
    plt.grid(True)
    plt.title("Residual RMS vs SNR")
    plt.savefig(os.path.join(outdir, "residual_rms_vs_snr.png"))
    plt.close()

    plt.figure()
    plt.plot(snr_list, lock_stats, marker='o')
    plt.xlabel("SNR (dB)"); plt.ylabel("Mean lock time (symbols)")
    plt.grid(True)
    plt.title("Mean lock time vs SNR")
    plt.savefig(os.path.join(outdir, "mean_lock_time_vs_snr.png"))
    plt.close()

    # Save summary table
    summary = {
        'snr_list': snr_list,
        'frac_locked': frac_locked,
        'residual_rms': rms_stats,
        'mean_lock_time': lock_stats,
    }
    with open(os.path.join(outdir, "summary.pkl"), "wb") as f:
        pickle.dump(summary, f)
    # return summary for further reporting
    return summary

# ----------------------------
# Produce evaluation markdown (append results and embed images)
# ----------------------------
def produce_evaluation_md(summary, outdir="results", template_md="EVALUATION.md"):
    # Read template if exists
    tpl = ""
    try:
        with open(template_md, "r", encoding="utf-8") as f:
            tpl = f.read()
    except Exception:
        tpl = ""

    md_lines = []
    md_lines.append("# Gardner 符号同步算法评测报告")
    md_lines.append("")
    md_lines.append(f"生成时间: {datetime.utcnow().isoformat()} UTC")
    md_lines.append("")
    md_lines.append("## 实验设置（脚本默认参数）")
    md_lines.append("")
    md_lines.append("- QPSK 基带信号")
    md_lines.append("- SRRC 发送成形，sps=8, span=6, beta=0.25")
    md_lines.append("- 初始定时偏移: 0.3 符号（fraction of symbol）")
    md_lines.append("- 采样倍率: 8 samples/symbol")
    md_lines.append("- Gardner TED: e = Re{ conj(s_mid) * (s_next - s_prev) }")
    md_lines.append("- 环路滤波器: 简单 PI: delta = Kp*e + Ki*sum(e)；默认 Kp=-0.01, Ki=-0.0001")
    md_lines.append("")
    md_lines.append("## 实验结果汇总")
    md_lines.append("")
    md_lines.append("| SNR (dB) | Fraction locked | Residual RMS (symbols) | Mean lock time (symbols) |")
    md_lines.append("|---:|:---:|:---:|:---:|")
    for snr, frac, rms, mlt in zip(summary['snr_list'], summary['frac_locked'], summary['residual_rms'], summary['mean_lock_time']):
        frac_s = f"{frac:.3f}"
        rms_s = f"{rms:.4f}"
        mlt_s = f"{mlt:.1f}" if not np.isnan(mlt) else "NaN"
        md_lines.append(f"| {snr} | {frac_s} | {rms_s} | {mlt_s} |")
    md_lines.append("")
    md_lines.append("## 说明与分析")
    md_lines.append("")
    md_lines.append("1. 在非常低 SNR 下，算法可能无法可靠锁定（fraction locked 降低）。")
    md_lines.append("2. residual RMS 描述最终定时残差的标准差，越小越好。")
    md_lines.append("3. mean lock time 描述平均锁定所需符号数（越小越快）。")
    md_lines.append("")
    md_lines.append("## 关键图像（保存在 results/ 目录下）")
    md_lines.append("")
    md_lines.append("- fraction_locked_vs_snr.png")
    md_lines.append("- residual_rms_vs_snr.png")
    md_lines.append("- mean_lock_time_vs_snr.png")
    md_lines.append("")
    md_lines.append("## 使用说明")
    md_lines.append("")
    md_lines.append("运行脚本会在指定 outdir 中生成结果与图：")
    md_lines.append("```")
    md_lines.append("python gardner_sync.py --run --snr_list 0 2 4 6 --trials 30 --outdir results")
    md_lines.append("```")
    md_lines.append("")
    md_lines.append("若需生成 zip 包（包含脚本与评测文档）：")
    md_lines.append("```")
    md_lines.append("python gardner_sync.py --zip --run")
    md_lines.append("```")
    md_lines.append("")
    md_content = "\n".join(md_lines)
    md_path = os.path.join(outdir, "EVALUATION.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)
    print("Wrote evaluation md to:", md_path)
    return md_path

# ----------------------------
# Main & CLI
# ----------------------------
def main():
    parser = argparse.ArgumentParser(description="Gardner timing recovery implementation and evaluation")
    parser.add_argument("--run", action="store_true", help="Run experiments")
    parser.add_argument("--snr_list", nargs="+", type=float, default=[0.0, 2.0, 4.0, 6.0], help="SNRs to test (dB)")
    parser.add_argument("--trials", type=int, default=20, help="Trials per SNR")
    parser.add_argument("--n_symbols", type=int, default=2000, help="Symbols per trial")
    parser.add_argument("--sps", type=int, default=8, help="Samples per symbol")
    parser.add_argument("--timing_offset", type=float, default=0.3, help="True timing offset (fractions of symbol)")
    parser.add_argument("--Kp", type=float, default=-0.01, help="Loop Kp")
    parser.add_argument("--Ki", type=float, default=-0.0001, help="Loop Ki")
    parser.add_argument("--outdir", type=str, default="results", help="Output directory")
    parser.add_argument("--zip", action="store_true", help="Create zip package including the script and generated EVALUATION.md")
    args = parser.parse_args()

    if args.run:
        all_results = run_experiments(snr_list=args.snr_list, trials=args.trials, n_symbols=args.n_symbols, sps=args.sps, timing_offset=args.timing_offset, Kp=args.Kp, Ki=args.Ki, outdir=args.outdir)
        summary = analyze_and_plot(all_results, outdir=args.outdir)
        md_path = produce_evaluation_md(summary, outdir=args.outdir, template_md="EVALUATION.md")
    else:
        print("No run requested. Use --run to execute experiments.")

    if args.zip:
        # create zip containing this script and the generated EVALUATION.md
        zipname = os.path.join(args.outdir, "gardner_package.zip")
        with zipfile.ZipFile(zipname, "w", zipfile.ZIP_DEFLATED) as zf:
            # add this script file
            this_script = os.path.abspath(__file__)
            zf.write(this_script, arcname=os.path.basename(this_script))
            # add generated evaluation md
            eval_md = os.path.join(args.outdir, "EVALUATION.md")
            if os.path.exists(eval_md):
                zf.write(eval_md, arcname=os.path.basename(eval_md))
        print("Created zip package:", zipname)

if __name__ == "__main__":
    main()
