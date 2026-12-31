# JUTI #2077 — Factorial Evaluation of Kernel TCP and User-Space QUIC

Replication package for the manuscript:

> **Factorial Performance Evaluation of Kernel TCP and User-Space QUIC under Reno and CUBIC Congestion Control Across Packet Loss Regimes**
> Submitted to *JUTI: Jurnal Ilmiah Teknologi Informasi* (Submission #2077)

## Authors
- **Muhammad Ridho Arrafi** (ORCID: `0009-0005-4569-8427`)
- **Ichwan Nul Ichsan** (*Corresponding Author*, `ichwannul.ichsan90@upi.edu`)
- **Galura Muhammad Suranegara** (ORCID: `0000-0002-1329-8825`)

Telecommunication Systems Study Program, Universitas Pendidikan Indonesia Kampus Daerah Purwakarta, Purwakarta, Indonesia.

## Repository Contents

### Raw Experimental Datasets (`N = 1,040` runs)
- `hasil_eksperimen_v3_batch1.csv` — Batch 1: 2 MiB Bernoulli loss sweep (0%, 0.1%, 0.5%, 1%, 3%, 5%, 10%; 20 blocks × 4 cells × 7 scenarios = **560 runs**)
- `hasil_eksperimen_v3_batch2_payload.csv` — Batch 2a: 512 KiB Bernoulli loss sweep (0%, 1%, 3%, 5%, 10%; 20 blocks × 4 cells × 5 scenarios = **400 runs**)
- `hasil_eksperimen_v3_batch2_ge.csv` — Batch 2b: 2 MiB Gilbert–Elliott burst-loss model (`GE_2_25_50_0.5`, ~4.1667% theoretical steady-state loss; 20 blocks × 4 cells = **80 runs**)

### Statistical Analysis Script & Archived Outputs
- `analisis_statistik_v3.py` — Full statistical pipeline (within-block 2×2 OLS ANOVA on `log(FCT)` and `log(transfer_s)`, paired contrasts, Wilcoxon signed-rank, Shapiro–Wilk, TOST, Brown–Forsythe, Holm–Bonferroni correction, anomaly/sensitivity audits, and Gilbert–Elliott ANCOVA)
- `laporan_statistik_v3.txt` — Complete text report generated from the script (includes Section `[D]` post-warmup 30-packet ICMP ping audit summary captured from the original run logs)
- `ringkasan_deskriptif_v3.csv` — Descriptive statistics summary (52 rows × 30 columns)
- `ringkasan_anova2x2_v3.csv` — 2×2 factorial ANOVA and order-effect diagnostics (26 rows × 16 columns)
- `ringkasan_pairwise_v3.csv` — Controlled paired contrasts (65 rows × 19 columns)
- `ringkasan_brown_forsythe_v3.csv` — Variance homogeneity tests (13 rows × 11 columns)

### Packet-Capture Audit Summaries (sample blocks `b01`–`b02`)
- `audit_pcap_v3_summary.csv` — Per-capture summary metrics for 104 sample `.pcap.gz` records (100 populated captures; 4 empty 0-packet captures in Batch 2a TCP: `0pct_524288_b01_tcp_reno`, `0pct_524288_b02_tcp_cubic`, `0pct_524288_b02_tcp_reno`, and `3pct_524288_b01_tcp_reno`)
- `audit_pcap_v3_timeseries.csv` — Binned packet-byte time series for the sample captures (1,780 rows)

## Experimental Environment & Controls
- **Host / VM:** VirtualBox VM (2 vCPUs, 1.9 GiB RAM), Ubuntu 22.04.5 LTS, Linux kernel `5.15.0-204-generic`, Python 3.10.12, OpenSSL 3.0.2
- **Emulator & Stacks:** Mininet + Open vSwitch (`h1–s1–h2`), Linux kernel TCP vs. Python `aioquic` v1.3.0
- **Shaping:** 50 Mbps HTB per link, 40 ms nominal base RTT, bidirectional `netem` loss (`limit 1000`) on `h1-eth0` and `s1-eth1`
- **Parity Controls:** `TSO`/`GSO`/`GRO` off; `net.ipv4.tcp_no_metrics_save = 1`; route `advmss 1200` (`ss_advmss = ss_mss = 1188` B vs. QUIC `max_datagram_size = 1200` B); `cc_match = 100%`; TLS 1.3 AES-256-GCM (`TLS_AES_256_GCM_SHA384` / `AES_256_GCM_SHA384`); master seed `20261230`

## Reproducing the Statistical Analysis
Requires Python 3.10+ with `numpy`, `pandas`, `scipy`, and `statsmodels`:

```bash
pip install numpy pandas scipy statsmodels
python3 analisis_statistik_v3.py
```

Running the script reproduces all four `ringkasan_*.csv` files identically and regenerates `laporan_statistik_v3.txt` (omitting only Section `[D]` unless the raw `audit_v3_*.txt` ping logs are present in the same directory).

## Additional Materials
Experimental harness scripts and raw pre-run audit logs are available upon reasonable request from the corresponding author (`ichwannul.ichsan90@upi.edu`).
