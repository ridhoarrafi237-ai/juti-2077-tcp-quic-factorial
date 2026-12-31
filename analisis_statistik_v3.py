#!/usr/bin/env python3
"""
analisis_statistik_v3.py (Final Gabungan)
Analisis statistik lengkap untuk eksperimen v3 (2x2 {TCP, QUIC} x {Reno, CUBIC}):
- Batch 1: 2 MiB, Bernoulli loss {0%, 0.1%, 0.5%, 1%, 3%, 5%, 10%}, n=20 blok (560 run)
- Batch 2a: 512 KiB, Bernoulli loss {0%, 1%, 3%, 5%, 10%}, n=20 blok (400 run)
- Batch 2b: 2 MiB, Gilbert-Elliott gemodel (p=2%, r=25%, 1-h=50%, 1-k=0.5%), n=20 blok (80 run)

Menghasilkan:
- laporan_statistik_v3.txt          : Laporan teks lengkap (deskriptif, 2x2 ANOVA, pairwise,
                                      Brown-Forsythe, handshake, audit spurious/outlier/sensitivitas,
                                      ringkasan s1_pkt, ANCOVA Gilbert-Elliott, dan audit ping)
- ringkasan_deskriptif_v3.csv       : 52 baris x 30 kolom (termasuk hs_max, s1_pkt_mean, ss_retrans_mean)
- ringkasan_anova2x2_v3.csv         : 26 baris x 16 kolom
- ringkasan_pairwise_v3.csv         : 65 baris x 19 kolom
- ringkasan_brown_forsythe_v3.csv   : 13 baris x 11 kolom (FCT 4-grup, QUIC vs TCP, dan log(FCT) 4-grup)
"""

import os
import re
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf


def holm_bonferroni(pvals):
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    prev = 0.0
    for rank, (idx, p) in enumerate(indexed):
        val = min(1.0, max(prev, (m - rank) * p))
        adj[idx] = val
        prev = val
    return adj


def tost_paired_log(a, b, delta_ratio=0.10):
    """
    TOST pada selisih log(a) - log(b) dengan margin rasio [1 - delta_ratio, 1 + delta_ratio],
    memakai batas log(1 - delta_ratio) dan log(1 + delta_ratio).
    """
    diff = np.log(a) - np.log(b)
    n = len(diff)
    df = n - 1
    mean_d = np.mean(diff)
    se = np.std(diff, ddof=1) / np.sqrt(n)
    low_b = np.log(1.0 - delta_ratio)
    high_b = np.log(1.0 + delta_ratio)
    t1 = (mean_d - low_b) / se
    p1 = 1.0 - stats.t.cdf(t1, df)
    t2 = (mean_d - high_b) / se
    p2 = stats.t.cdf(t2, df)
    p_tost = max(p1, p2)
    t90 = stats.t.ppf(0.95, df)
    ci90_ratio = (np.exp(mean_d - t90 * se), np.exp(mean_d + t90 * se))
    return p_tost, np.exp(mean_d), ci90_ratio


def analyze_dataset(df, dataset_name, scenario_order):
    out = []
    out.append("=" * 92)
    out.append(f"DATASET: {dataset_name} (N={len(df)}, blocks={df['block'].nunique()})")
    out.append("=" * 92)

    combos = [("TCP", "RENO"), ("TCP", "CUBIC"), ("QUIC", "RENO"), ("QUIC", "CUBIC")]
    summary_rows = []

    # 1. Deskriptif per skenario & konfigurasi
    out.append("\n[1] RINGKASAN DESKRIPTIF (FCT, Handshake, Transfer, CPU, Realized Loss, Paket & Retrans)")
    for sc in scenario_order:
        sub = df[df["loss_label"] == sc]
        out.append(
            f"\n--- Skenario: {sc} (payload={sub['payload_bytes'].iloc[0]} B, "
            f"target={sub['target_loss_pct'].iloc[0]}%) ---"
        )
        for st, cc in combos:
            g = sub[(sub["stack"] == st) & (sub["cc"] == cc)].sort_values("block")
            fct = g["fct_s"].values
            hs = g["handshake_s"].values
            tr = g["transfer_s"].values
            cpu = g["cpu_busy_pct"].values
            l_s1 = g["s1_eth1_realized_loss_pct"].values
            l_h1 = g["h1_eth0_realized_loss_pct"].values
            s1_pkt = pd.to_numeric(g["s1_eth1_sent_pkt"], errors="coerce")
            ss_retrans = pd.to_numeric(g["ss_retrans_total"], errors="coerce")
            q25, q50, q75 = np.percentile(fct, [25, 50, 75])
            iqr = q75 - q25
            cv = np.std(fct, ddof=1) / np.mean(fct) * 100.0
            gm = np.exp(np.mean(np.log(fct)))
            row = {
                "dataset": dataset_name,
                "loss_label": sc,
                "payload_bytes": int(sub["payload_bytes"].iloc[0]),
                "stack": st,
                "cc": cc,
                "n": len(g),
                "fct_mean": np.mean(fct),
                "fct_sd": np.std(fct, ddof=1),
                "fct_median": q50,
                "fct_iqr": iqr,
                "fct_q25": q25,
                "fct_q75": q75,
                "fct_min": np.min(fct),
                "fct_max": np.max(fct),
                "fct_cv_pct": cv,
                "fct_gmean": gm,
                "hs_mean": np.mean(hs),
                "hs_sd": np.std(hs, ddof=1),
                "hs_median": np.median(hs),
                "hs_max": np.max(hs),
                "tr_mean": np.mean(tr),
                "tr_sd": np.std(tr, ddof=1),
                "tr_median": np.median(tr),
                "cpu_mean": np.mean(cpu),
                "cpu_sd": np.std(cpu, ddof=1),
                "cpu_max": np.max(cpu),
                "s1_loss_mean": np.mean(l_s1),
                "h1_loss_mean": np.mean(l_h1),
                "s1_pkt_mean": float(s1_pkt.mean()),
                "ss_retrans_mean": float(ss_retrans.mean()) if ss_retrans.notna().any() else np.nan,
            }
            summary_rows.append(row)
            retrans_str = f" retrans={row['ss_retrans_mean']:.2f}" if not np.isnan(row["ss_retrans_mean"]) else ""
            out.append(
                f"  {st:4s}-{cc:5s}: FCT={row['fct_mean']:.4f}+-{row['fct_sd']:.4f}s "
                f"(med={q50:.4f}, IQR={iqr:.4f}, [{row['fct_min']:.4f}-{row['fct_max']:.4f}], CV={cv:.2f}%, GM={gm:.4f}) | "
                f"HS={row['hs_mean']*1000:.2f}+-{row['hs_sd']*1000:.2f}ms (med={row['hs_median']*1000:.2f}, max={row['hs_max']*1000:.1f}) | "
                f"TR={row['tr_mean']:.4f}+-{row['tr_sd']:.4f}s (med={row['tr_median']:.4f}) | "
                f"CPU={row['cpu_mean']:.1f}% (max {row['cpu_max']:.1f}%) | "
                f"loss_s1={row['s1_loss_mean']:.3f}% loss_h1={row['h1_loss_mean']:.3f}% "
                f"s1_pkt={row['s1_pkt_mean']:.0f}{retrans_str}"
            )

    # 2. Model Interaksi 2x2 (Stack x CC) dengan Block Fixed Effects pada log(FCT) dan log(Transfer)
    out.append("\n[2] MODEL INTERAKSI 2x2 WITHIN-BLOCK (OLS pada log(FCT) & log(Transfer) ~ Stack * CC + C(block))")
    anova_rows = []
    for metric_col, metric_lbl in [("fct_s", "log(FCT)"), ("transfer_s", "log(Transfer)")]:
        p_stack_list, p_cc_list, p_int_list = [], [], []
        temp_res = []
        for sc in scenario_order:
            sub = df[df["loss_label"] == sc].copy()
            sub["y"] = np.log(sub[metric_col])
            model = smf.ols("y ~ C(stack, Sum) * C(cc, Sum) + C(block)", data=sub).fit()
            aov = sm.stats.anova_lm(model, typ=2)
            p_st = float(aov.loc["C(stack, Sum)", "PR(>F)"])
            f_st = float(aov.loc["C(stack, Sum)", "F"])
            p_cc = float(aov.loc["C(cc, Sum)", "PR(>F)"])
            f_cc = float(aov.loc["C(cc, Sum)", "F"])
            p_in = float(aov.loc["C(stack, Sum):C(cc, Sum)", "PR(>F)"])
            f_in = float(aov.loc["C(stack, Sum):C(cc, Sum)", "F"])

            p_ord_model = smf.ols("y ~ C(stack, Sum) * C(cc, Sum) + C(block) + C(order_in_block)", data=sub).fit()
            aov_ord = sm.stats.anova_lm(p_ord_model, typ=2)
            f_ord = float(aov_ord.loc["C(order_in_block)", "F"])
            p_ord = float(aov_ord.loc["C(order_in_block)", "PR(>F)"])

            gm_quic = np.exp(sub[sub["stack"] == "QUIC"]["y"].mean())
            gm_tcp = np.exp(sub[sub["stack"] == "TCP"]["y"].mean())
            gm_cubic = np.exp(sub[sub["cc"] == "CUBIC"]["y"].mean())
            gm_reno = np.exp(sub[sub["cc"] == "RENO"]["y"].mean())

            p_stack_list.append(p_st)
            p_cc_list.append(p_cc)
            p_int_list.append(p_in)
            temp_res.append(
                (sc, metric_lbl, f_st, p_st, f_cc, p_cc, f_in, p_in, f_ord, p_ord, gm_quic / gm_tcp, gm_cubic / gm_reno)
            )

        p_st_h = holm_bonferroni(p_stack_list)
        p_cc_h = holm_bonferroni(p_cc_list)
        p_in_h = holm_bonferroni(p_int_list)
        out.append(f"\n  -- Respons: {metric_lbl} (Holm-Bonferroni m={len(scenario_order)}) --")
        for idx, rec in enumerate(temp_res):
            sc, ml, f_st, p_st, f_cc, p_cc, f_in, p_in, f_ord, p_ord, r_st, r_cc = rec
            anova_rows.append({
                "dataset": dataset_name, "metric": ml, "loss_label": sc,
                "F_stack": f_st, "p_stack": p_st, "p_stack_holm": p_st_h[idx], "gm_ratio_QUIC_TCP": r_st,
                "F_cc": f_cc, "p_cc": p_cc, "p_cc_holm": p_cc_h[idx], "gm_ratio_CUBIC_RENO": r_cc,
                "F_inter": f_in, "p_inter": p_in, "p_inter_holm": p_in_h[idx],
                "F_order": f_ord, "p_order": p_ord,
            })
            out.append(
                f"  {sc:14s}: Stack F={f_st:7.2f} p={p_st:.4g} (pH={p_st_h[idx]:.4g}, GM Q/T={r_st:.3f}) | "
                f"CC F={f_cc:6.2f} p={p_cc:.4g} (pH={p_cc_h[idx]:.4g}, GM C/R={r_cc:.3f}) | "
                f"Int F={f_in:6.2f} p={p_in:.4g} (pH={p_in_h[idx]:.4g}) | "
                f"Order F={f_ord:5.2f} p={p_ord:.4f}"
            )

    # 3. Kontras Berpasangan Terkontrol (Paired t-test pada log(FCT), linear FCT, Wilcoxon, TOST)
    out.append("\n[3] KONTRAS BERPASANGAN TERKONTROL (Paired log-FCT, Paired linear FCT, Wilcoxon, TOST)")
    contrasts = [
        ("QUIC-RENO vs TCP-RENO", ("QUIC", "RENO"), ("TCP", "RENO")),
        ("QUIC-CUBIC vs TCP-CUBIC", ("QUIC", "CUBIC"), ("TCP", "CUBIC")),
        ("TCP-CUBIC vs TCP-RENO", ("TCP", "CUBIC"), ("TCP", "RENO")),
        ("QUIC-CUBIC vs QUIC-RENO", ("QUIC", "CUBIC"), ("QUIC", "RENO")),
        ("QUIC-RENO vs TCP-CUBIC (v2 pair)", ("QUIC", "RENO"), ("TCP", "CUBIC")),
    ]
    pairwise_rows = []
    for cname, (s1, c1), (s2, c2) in contrasts:
        p_log_list, p_lin_list, p_wilc_list = [], [], []
        tmp = []
        for sc in scenario_order:
            sub = df[df["loss_label"] == sc]
            a = sub[(sub["stack"] == s1) & (sub["cc"] == c1)].sort_values("block")["fct_s"].values
            b = sub[(sub["stack"] == s2) & (sub["cc"] == c2)].sort_values("block")["fct_s"].values
            ld = np.log(a) - np.log(b)
            t_log, p_log = stats.ttest_rel(np.log(a), np.log(b))
            se_l = np.std(ld, ddof=1) / np.sqrt(len(ld))
            tc = stats.t.ppf(0.975, len(ld) - 1)
            gm_ratio = np.exp(np.mean(ld))
            ci_ratio = (np.exp(np.mean(ld) - tc * se_l), np.exp(np.mean(ld) + tc * se_l))

            d_lin = a - b
            _, p_lin = stats.ttest_rel(a, b)
            se_lin = np.std(d_lin, ddof=1) / np.sqrt(len(d_lin))
            ci_lin = (np.mean(d_lin) - tc * se_lin, np.mean(d_lin) + tc * se_lin)
            w_shap, p_shap = stats.shapiro(ld)
            _, p_wilc = stats.wilcoxon(a, b)
            p_tost10, _, ci90_r = tost_paired_log(a, b, 0.10)
            p_tost15, _, _ = tost_paired_log(a, b, 0.15)

            p_log_list.append(p_log)
            p_lin_list.append(p_lin)
            p_wilc_list.append(p_wilc)
            tmp.append(
                (sc, gm_ratio, ci_ratio, t_log, p_log, np.mean(d_lin), ci_lin, p_lin, w_shap, p_shap, p_wilc, p_tost10, p_tost15, ci90_r)
            )

        p_log_h = holm_bonferroni(p_log_list)
        p_lin_h = holm_bonferroni(p_lin_list)
        p_wilc_h = holm_bonferroni(p_wilc_list)
        out.append(f"\n  -- Kontras: {cname} (ratio = A/B, diff = A-B) --")
        for idx, rec in enumerate(tmp):
            sc, gmr, cir, tl, pl, md, cil, plin, ws, ps, pw, pt10, pt15, ci90r = rec
            pairwise_rows.append({
                "dataset": dataset_name, "contrast": cname, "loss_label": sc,
                "gm_ratio": gmr, "ci95_ratio_lo": cir[0], "ci95_ratio_hi": cir[1],
                "t_log": tl, "p_log": pl, "p_log_holm": p_log_h[idx],
                "mean_diff_s": md, "ci95_diff_lo": cil[0], "ci95_diff_hi": cil[1],
                "p_lin": plin, "p_lin_holm": p_lin_h[idx],
                "shapiro_log_p": ps, "p_wilc": pw, "p_wilc_holm": p_wilc_h[idx],
                "p_tost_10pct": pt10, "p_tost_15pct": pt15,
            })
            out.append(
                f"  {sc:14s}: GM_ratio={gmr:.3f} [{cir[0]:.3f},{cir[1]:.3f}] p_log={pl:.4g} (pH={p_log_h[idx]:.4g}) | "
                f"diff={md:+.3f}s [{cil[0]:+.3f},{cil[1]:+.3f}] | "
                f"Wilc pH={p_wilc_h[idx]:.4g} | Shap_log p={ps:.3f} | TOST10={pt10:.3f} TOST15={pt15:.3f}"
            )

    # 4. Brown-Forsythe dispersi (4 grup FCT, 4 grup log(FCT), dan QUIC vs TCP)
    out.append("\n[4] UJI HOMOGENITAS VARIANSI BROWN-FORSYTHE (FCT & log(FCT))")
    bf4_p, bf_st_p, bf_log_p = [], [], []
    bf_tmp = []
    bf_rows = []
    for sc in scenario_order:
        sub = df[df["loss_label"] == sc]
        groups = [sub[(sub["stack"] == st) & (sub["cc"] == cc)]["fct_s"].values for st, cc in combos]
        groups_log = [np.log(g) for g in groups]
        f4, p4 = stats.levene(*groups, center="median")
        f4l, p4l = stats.levene(*groups_log, center="median")
        q_all = sub[sub["stack"] == "QUIC"]["fct_s"].values
        t_all = sub[sub["stack"] == "TCP"]["fct_s"].values
        fst, pst = stats.levene(q_all, t_all, center="median")
        bf4_p.append(p4)
        bf_log_p.append(p4l)
        bf_st_p.append(pst)
        bf_tmp.append((sc, f4, p4, f4l, p4l, fst, pst))

    bf4_h = holm_bonferroni(bf4_p)
    bf_log_h = holm_bonferroni(bf_log_p)
    bf_st_h = holm_bonferroni(bf_st_p)
    for idx, (sc, f4, p4, f4l, p4l, fst, pst) in enumerate(bf_tmp):
        bf_rows.append({
            "dataset": dataset_name,
            "loss_label": sc,
            "F4": f4,
            "p4": p4,
            "p4_holm": bf4_h[idx],
            "F_st": fst,
            "p_st": pst,
            "p_st_holm": bf_st_h[idx],
            "F4_log": f4l,
            "p4_log": p4l,
            "p4_log_holm": bf_log_h[idx],
        })
        out.append(
            f"  {sc:14s}: 4-group FCT F={f4:.3f} p={p4:.4g} (pH={bf4_h[idx]:.4g}) | "
            f"4-group log(FCT) F={f4l:.3f} p={p4l:.4g} (pH={bf_log_h[idx]:.4g}) | "
            f"QUIC vs TCP F={fst:.3f} p={pst:.4g} (pH={bf_st_h[idx]:.4g})"
        )

    # 5. Handshake comparison (QUIC vs TCP)
    out.append("\n[5] PEMISAHAN HANDSHAKE (QUIC 1-RTT vs TCP+TLS1.3 2-RTT)")
    for sc in scenario_order:
        sub = df[df["loss_label"] == sc]
        q_hs = sub[sub["stack"] == "QUIC"]["handshake_s"].values
        t_hs = sub[sub["stack"] == "TCP"]["handshake_s"].values
        _, p_u = stats.mannwhitneyu(q_hs, t_hs, alternative="two-sided")
        out.append(
            f"  {sc:14s}: QUIC HS mean={np.mean(q_hs)*1000:.2f}ms (med={np.median(q_hs)*1000:.2f}, max={np.max(q_hs)*1000:.1f}) vs "
            f"TCP HS mean={np.mean(t_hs)*1000:.2f}ms (med={np.median(t_hs)*1000:.2f}, max={np.max(t_hs)*1000:.1f}) | MWU p={p_u:.4g}"
        )

    return (
        "\n".join(out),
        pd.DataFrame(summary_rows),
        pd.DataFrame(anova_rows),
        pd.DataFrame(pairwise_rows),
        pd.DataFrame(bf_rows),
    )


def audit_anomalies_and_sensitivity(b1, b2p, b2g):
    out = []
    out.append("\n" + "=" * 92)
    out.append("AUDIT KHUSUS: SPURIOUS RETRANS (0%), OUTLIER EKSTREM (10%), PAKET, GE ANCOVA, & PING")
    out.append("=" * 92)

    # A. Spurious retransmission di 0% loss (Batch 1 dan Batch 2a)
    for name, df in [("Batch1 (2 MiB)", b1), ("Batch2a (512 KiB)", b2p)]:
        z_tcp = df[(df["loss_label"] == "0%") & (df["stack"] == "TCP")].copy()
        z_tcp["ss_retrans_total"] = pd.to_numeric(z_tcp["ss_retrans_total"], errors="coerce").fillna(0)
        z_tcp["ss_rtt_ms"] = pd.to_numeric(z_tcp["ss_rtt_ms"], errors="coerce")
        z_tcp["ss_minrtt_ms"] = pd.to_numeric(z_tcp["ss_minrtt_ms"], errors="coerce")
        spur = z_tcp[
            (z_tcp["ss_retrans_total"] > 0)
            & (z_tcp["s1_eth1_dropped_pkt"] == 0)
            & (z_tcp["h1_eth0_dropped_pkt"] == 0)
        ]
        clean = z_tcp[z_tcp["ss_retrans_total"] == 0]
        out.append(f"\n[A] Spurious Retransmission pada 0% loss — {name}:")
        out.append(
            f"  Total TCP runs at 0%: {len(z_tcp)} | "
            f"Spurious (retrans>0, tc_drop=0): {len(spur)} ({len(spur)/len(z_tcp)*100:.1f}%)"
        )
        for cc in ["RENO", "CUBIC"]:
            all_c = z_tcp[z_tcp["cc"] == cc]
            sp_c = spur[spur["cc"] == cc]
            cl_c = clean[clean["cc"] == cc]
            out.append(
                f"    TCP-{cc}: spurious={len(sp_c)}/20 "
                f"(retrans range {int(sp_c['ss_retrans_total'].min()) if len(sp_c) else 0}-"
                f"{int(sp_c['ss_retrans_total'].max()) if len(sp_c) else 0}), "
                f"FCT_spur={sp_c['fct_s'].mean():.4f}s vs FCT_clean={cl_c['fct_s'].mean():.4f}s, "
                f"ss_rtt_ms=[{all_c['ss_rtt_ms'].min():.1f}-{all_c['ss_rtt_ms'].max():.1f}]ms, "
                f"minrtt=[{all_c['ss_minrtt_ms'].min():.2f}-{all_c['ss_minrtt_ms'].max():.2f}]ms"
            )
        if name == "Batch1 (2 MiB)":
            out.append("  Detail run spurious tertinggi (top 6 by ss_rtt_ms):")
            for _, r in spur.sort_values("ss_rtt_ms", ascending=False).head(6).iterrows():
                out.append(
                    f"    b{int(r['block']):02d} TCP-{r['cc']} FCT={r['fct_s']:.4f}s HS={r['handshake_s']:.4f}s "
                    f"retrans={int(r['ss_retrans_total'])} minrtt={r['ss_minrtt_ms']:.2f}ms rtt={r['ss_rtt_ms']:.2f}ms"
                )

    # B. Outlier ekstrem Batch 1 10% loss & sensitivitas
    out.append("\n[B] Audit Outlier Ekstrem Batch 1 (10% Loss) & Analisis Sensitivitas:")
    sub10 = b1[b1["loss_label"] == "10%"].copy()
    for st, cc in [("TCP", "RENO"), ("TCP", "CUBIC"), ("QUIC", "RENO"), ("QUIC", "CUBIC")]:
        g = sub10[(sub10["stack"] == st) & (sub10["cc"] == cc)]
        q1, q3 = np.percentile(g["fct_s"], [25, 75])
        hi = q3 + 1.5 * (q3 - q1)
        outs = g[(g["fct_s"] > hi) | (g["handshake_s"] > 1.0)]
        if len(outs):
            out.append(f"  Flagged {st}-{cc} (IQR upper fence={hi:.2f}s or HS>1s):")
            for _, r in outs.iterrows():
                out.append(
                    f"    b{int(r['block']):02d}#{int(r['order_in_block'])} FCT={r['fct_s']:.4f}s "
                    f"HS={r['handshake_s']:.4f}s TR={r['transfer_s']:.4f}s "
                    f"loss_s1={r['s1_eth1_realized_loss_pct']:.2f}% loss_h1={r['h1_eth0_realized_loss_pct']:.2f}% "
                    f"retrans={r['ss_retrans_total']}"
                )

    sub10_sens = sub10[~sub10["block"].isin([8, 15])].copy()
    sub10_sens["y"] = np.log(sub10_sens["fct_s"])
    m_sens = smf.ols("y ~ C(stack, Sum) * C(cc, Sum) + C(block)", data=sub10_sens).fit()
    aov_sens = sm.stats.anova_lm(m_sens, typ=2)
    out.append("\n  Sensitivitas 10% (tanpa blok 8 & 15, n=18 blok):")
    for st, cc in [("TCP", "RENO"), ("TCP", "CUBIC"), ("QUIC", "RENO"), ("QUIC", "CUBIC")]:
        g = sub10_sens[(sub10_sens["stack"] == st) & (sub10_sens["cc"] == cc)]
        out.append(
            f"    {st:4s}-{cc:5s}: mean={g['fct_s'].mean():.4f}+-{g['fct_s'].std(ddof=1):.4f}s, "
            f"med={g['fct_s'].median():.4f}s, TR_mean={g['transfer_s'].mean():.4f}s"
        )
    out.append(
        f"    2x2 log(FCT) (n=18): Stack F={aov_sens.loc['C(stack, Sum)', 'F']:.2f} "
        f"(p={aov_sens.loc['C(stack, Sum)', 'PR(>F)']:.4g}), "
        f"CC F={aov_sens.loc['C(cc, Sum)', 'F']:.2f} "
        f"(p={aov_sens.loc['C(cc, Sum)', 'PR(>F)']:.4g}), "
        f"Int F={aov_sens.loc['C(stack, Sum):C(cc, Sum)', 'F']:.2f} "
        f"(p={aov_sens.loc['C(stack, Sum):C(cc, Sum)', 'PR(>F)']:.4g})"
    )
    for lbl, (s1, c1), (s2, c2) in [
        ("QUIC-CUBIC vs TCP-CUBIC (n=18)", ("QUIC", "CUBIC"), ("TCP", "CUBIC")),
        ("TCP-CUBIC vs TCP-RENO (n=18)", ("TCP", "CUBIC"), ("TCP", "RENO")),
        ("QUIC-RENO vs TCP-RENO (n=18)", ("QUIC", "RENO"), ("TCP", "RENO")),
    ]:
        a = sub10_sens[(sub10_sens["stack"] == s1) & (sub10_sens["cc"] == c1)].sort_values("block")["fct_s"].values
        b = sub10_sens[(sub10_sens["stack"] == s2) & (sub10_sens["cc"] == c2)].sort_values("block")["fct_s"].values
        _, p_l = stats.ttest_rel(np.log(a), np.log(b))
        _, p_w = stats.wilcoxon(a, b)
        out.append(f"    {lbl}: GM_ratio={np.exp(np.mean(np.log(a)-np.log(b))):.3f}, p_log={p_l:.4g}, p_Wilc={p_w:.4g}")

    # C. Ringkasan overhead paket (s1_eth1_sent_pkt) & ANCOVA Gilbert-Elliott (realized loss)
    out.append("\n[C] Ringkasan Paket Terkirim (s1_eth1_sent_pkt) & ANCOVA Gilbert-Elliott (Batch 2b):")
    for sc in ["0%", "10%"]:
        sub_sc = b1[b1["loss_label"] == sc]
        tcp_pkt = sub_sc[sub_sc["stack"] == "TCP"]["s1_eth1_sent_pkt"].mean()
        quic_pkt = sub_sc[sub_sc["stack"] == "QUIC"]["s1_eth1_sent_pkt"].mean()
        out.append(
            f"  Batch 1 {sc:3s} s1_eth1_sent_pkt: TCP mean={tcp_pkt:.1f}, QUIC mean={quic_pkt:.1f} "
            f"(rasio QUIC/TCP={quic_pkt/tcp_pkt:.3f}x)"
        )

    ge_df = b2g.copy()
    ge_df["y"] = np.log(ge_df["fct_s"])
    m_ge = smf.ols(
        "y ~ C(stack, Sum) * C(cc, Sum) + s1_eth1_realized_loss_pct + h1_eth0_realized_loss_pct + C(block)",
        data=ge_df,
    ).fit()
    aov_ge = sm.stats.anova_lm(m_ge, typ=2)
    out.append("  GE ANCOVA (log(FCT) ~ Stack * CC + s1_eth1_realized_loss_pct + h1_eth0_realized_loss_pct + C(block)):")
    for term, label in [
        ("C(stack, Sum)", "Stack"),
        ("C(cc, Sum)", "CC"),
        ("C(stack, Sum):C(cc, Sum)", "Stack:CC"),
        ("s1_eth1_realized_loss_pct", "s1_eth1_realized_loss_pct"),
        ("h1_eth0_realized_loss_pct", "h1_eth0_realized_loss_pct"),
    ]:
        out.append(f"    {label:26s}: F={aov_ge.loc[term, 'F']:6.2f}, p={aov_ge.loc[term, 'PR(>F)']:.6g}")

    # D. Ringkasan audit ping 30 paket dari file audit
    out.append("\n[D] Ringkasan Audit Ping 30 Paket Setelah Warmup (dari audit_v3_*.txt):")
    for fname in ["audit_v3_batch1.txt", "audit_v3_batch2_payload.txt", "audit_v3_batch2_ge.txt"]:
        if not os.path.exists(fname):
            continue
        txt = open(fname, "r", encoding="utf-8").read()
        blocks_txt = txt.split("SKENARIO: ")[1:]
        out.append(f"  File: {fname}")
        for bt in blocks_txt:
            sc_name = bt.splitlines()[0].strip()
            m_loss = re.search(r"(\d+) packets transmitted, (\d+) received, ([0-9.]+)% packet loss", bt)
            m_rtt = re.search(r"rtt min/avg/max/mdev = ([0-9.]+)/([0-9.]+)/([0-9.]+)/([0-9.]+) ms", bt)
            if m_loss and m_rtt:
                out.append(
                    f"    {sc_name}: loss={m_loss.group(3)}% ({m_loss.group(2)}/{m_loss.group(1)}), "
                    f"RTT min/avg/max/mdev = {m_rtt.group(1)}/{m_rtt.group(2)}/{m_rtt.group(3)}/{m_rtt.group(4)} ms"
                )

    return "\n".join(out)


def main():
    b1 = pd.read_csv("hasil_eksperimen_v3_batch1.csv")
    b2p = pd.read_csv("hasil_eksperimen_v3_batch2_payload.csv")
    b2g = pd.read_csv("hasil_eksperimen_v3_batch2_ge.csv")

    rep1, sum1, aov1, pw1, bf1 = analyze_dataset(
        b1, "Batch 1 (2 MiB Bernoulli)", ["0%", "0.1%", "0.5%", "1%", "3%", "5%", "10%"]
    )
    rep2, sum2, aov2, pw2, bf2 = analyze_dataset(
        b2p, "Batch 2a (512 KiB Bernoulli)", ["0%", "1%", "3%", "5%", "10%"]
    )
    rep3, sum3, aov3, pw3, bf3 = analyze_dataset(
        b2g, "Batch 2b (2 MiB Gilbert-Elliott)", ["GE_2_25_50_0.5"]
    )
    rep_anom = audit_anomalies_and_sensitivity(b1, b2p, b2g)

    full_report = "\n\n".join([rep1, rep2, rep3, rep_anom])
    with open("laporan_statistik_v3.txt", "w", encoding="utf-8") as f:
        f.write(full_report)

    pd.concat([sum1, sum2, sum3], ignore_index=True).to_csv("ringkasan_deskriptif_v3.csv", index=False)
    pd.concat([aov1, aov2, aov3], ignore_index=True).to_csv("ringkasan_anova2x2_v3.csv", index=False)
    pd.concat([pw1, pw2, pw3], ignore_index=True).to_csv("ringkasan_pairwise_v3.csv", index=False)
    pd.concat([bf1, bf2, bf3], ignore_index=True).to_csv("ringkasan_brown_forsythe_v3.csv", index=False)

    print(full_report)


if __name__ == "__main__":
    main()
