# Literature Review: Candidate Strategies for `strats`

**Date:** 2026-11-30  
**Repo audited (read-only):** this repository at 2026-11-30  
**Researched by:** Gemini 4 Neon. **Checked by:** Claude Opus 5.5, which confirmed the SSRN IDs against CrossRef, ran the X searches, and added the review notes below.

## Review notes (read these first)

These notes correct the report below, where the two disagree.

**Sources.** CrossRef confirmed all 12 SSRN papers in the shortlist: each ID matches the stated title, authors and date. arXiv confirms the IBS paper (#14, 2306.12434, Pandey & Joshi, 2023-06-14).

**Corrections:**
- **Shorts and leverage.** The report calls them "supported" because `backtest.py` accepts them. The live executor does not: `plan.target()` refuses any blend that is short or sums above 1. That rules out the long/short strategies, ETF pairs (#6) and betting-against-beta (#12), without new executor work. The cap is on the blended portfolio, not each sleeve, so levered risk parity (#11) can run at a reduced share, as `zarattini-industry-trend` (up to 2x) does at 0.2 in `portfolios/paper.toml`.
- **Calendar strategies.** End-of-month Treasuries (#3), turn-of-the-month (#4) and Halloween (#13) must emit their target one trading day early, which needs upcoming NYSE holidays. That means a trading-calendar dependency or a checked-in holiday list. Gate 1 runs `weights()` at lag 0 and gate 2 at the spec's `signal_lag` (`strats/gates.py`), so check the row dates of a 3- or 4-day window under both.
- **IBS (#14): rejected.** It needs daily highs and lows, which `data.py` does not load, and a one-day mean reversion that fills a day late will not survive `signal_lag = 1`.
- **Unconfirmed numbers.** Several claims come from Quantpedia or memory, not the papers' own tables, including the VAA (#2) and AAA (#5) figures. Check each against the PDF before freezing gate 1 `claims`.
- **Shared symbols.** The existing sleeves trade SPY (`faber-gtaa`, `glenn-paired-switching`, `distaso-vol-target-spy`), EFA, IEF, VNQ and DBC (`faber-gtaa`), and TLT (`glenn-paired-switching`). VAA (#2) shares SPY, EFA and IEF; GEM (#1) shares SPY, and EFA if used in place of VEU; end-of-month Treasuries (#3) shares IEF with faber or TLT with glenn. Faber sector rotation (#7) shares its sector ETFs with `zarattini-industry-trend`. Two things follow in one portfolio: `strats report` (gate 3) refuses when two sleeves at gate 2 or above trade the same symbol, because a fill can then have no owner; and shared sleeves are never held idle (PR #14), so they rebalance whenever any sleeve trades, which is daily while zarattini is in the portfolio.
- **Costs.** IBKR minimum commissions make small orders cost far more than a flat bps figure. Check any daily strategy's order sizes against gate 3 before adding it.

**Recommended order:**
1. **VAA-G4** (#2): monthly breadth crash switch, about 9 years since publication.
2. **GEM** (#1): dual momentum across US stocks, international stocks and bonds.
3. **End-of-month Treasuries** (#3): unrelated to every existing sleeve's signal, once the holiday calendar is solved. IEF and TLT are both taken (faber, glenn), so trade a Treasury ETF no sleeve holds, such as SPTL or VGLT, or run it in a separate portfolio.

**Lead from X.** Zarattini, Aziz & Mele, "The Volatility Edge: A Dual Approach for VIX ETNs Trading" (SSRN 5316487, June 2025, confirmed through CrossRef). `own-svix-capped` already cites this paper and departs from it on purpose: it holds capped long SVIX in contango and cash otherwise, with no long-VXX leg, eVRP filter or VIX/100 sizing, since the executor refuses shorts. A full replication would need short volatility, and the paper has only about 1.4 years since publication. The other momentum papers the X searches found are from 2026, too new to test after publication.

**X access.** The report's own X attempt (Sources §1) failed on a missing Playwright browser. The browser was installed later and eight X searches ran then.

---

**Existing 5 sleeves:** `faber-gtaa` (SSRN 962461, monthly 10m SMA on 5 asset classes), `glenn-paired-switching` (SSRN 2437049, monthly 3m SPY/TLT switch), `zarattini-industry-trend` (SSRN 4857230, daily Donchian/Keltner breakout on 31 sector ETFs), `distaso-vol-target-spy` (Concretum NextVol HistVol, daily 10% vol-target SPY), `own-svix-capped` (daily capped SVIX gated by `^VIX < ^VIX3M`).

**Repo-specific fit constraints observed in `PLAN.md`, `ADDING_A_PAPER.md`, `strats/data.py`, and `strats/backtest.py`:**
- `data.py` currently supplies **total-return adjusted daily closes only** (via `yfinance`). Any strategy requiring High/Low/Open, volume, or macro series needs a `data.py` extension (breaks single-file PR isolation).
- `backtest.py` supports long/short (negative weights) and leverage (`sum > 1`), but models **cash and borrow/margin at 0%** (no short-locate fees, no T-bill interest).
- Gate 2 and live execution apply `signal_lag = 1` (yesterday's close filled at today's 15:45 ET MOC cutoff), which severely penalizes 1-day close-to-close mean reversion unless a 1-day wait is tested in the paper or the signal is calendar-driven.
- Gate 1 requires every universe ticker to be priced within a week of `in_sample` or `claims_window` start.

---

## Ranked Shortlist (14 Candidates)

Candidates are ranked by: (1) hypothesis orthogonality to the 5 existing sleeves, (2) length of genuine post-publication out-of-sample (OOS) window before 2026-11-30, (3) cleanliness of Gate-1 replication from free Yahoo daily closes, and (4) resilience to `signal_lag=1` / 15:45 ET MOC execution.

| Rank | Strategy | Family / Hypothesis | Pub. Date | Post-Pub OOS | Freq | Effort |
|---:|---|---|---|---|---|---|
| 1 | Antonacci — Global Equities Momentum (GEM) | Dual Momentum (Rel + Abs) | 2012-04 | ~14.6 yrs | M | S |
| 2 | Keller & Keuning — Vigilant Asset Allocation (VAA-G4) | Breadth-Momentum Crash Switch | 2017-07 | ~9.3 yrs | M | S |
| 3 | Hartley & Schwarz — End-of-Month Treasury Returns | Institutional Bond Calendar Flow | 2019-09 | ~7.2 yrs | D (cal) | S |
| 4 | McConnell & Xu — Turn-of-the-Month in Equities | Equity Liquidity Calendar Flow | 2006 / 2008 | ~18–20 yrs | D (cal) | S |
| 5 | Butler et al. — Adaptive Asset Allocation (AAA) | Momentum + Min-Variance Opt. | 2012 | ~14 yrs | M | M |
| 6 | Schizas, Thomakos & Wang — International ETF Pairs | L/S Distance Pairs Mean Reversion | 2011 | ~15 yrs | D | M |
| 7 | Faber — Sector Relative Strength | Monthly Cross-Sectional Sector Mom. | 2010-04 | ~16.6 yrs | M | S |
| 8 | Keller & Keuning — Hybrid Asset Allocation (HAA) | Single Inflation Canary (`TIP`) TAA | 2023-02 | ~3.8 yrs | M | S |
| 9 | Gayed & Bilello — Leverage for the Long Run (LRS) | 200d SMA Trend on 2x/3x Equity ETF | 2016-03 | ~10.7 yrs | D | S |
| 10 | Bilello & Gayed — Beta Rotation (Utilities Signal) | Intermarket Defensive Lead-Lag | 2014-04 | ~12.6 yrs | W | S |
| 11 | Asness, Frazzini & Pedersen — Risk Parity | Leverage Aversion / Inverse-Vol | 2012-01 | ~14.8 yrs | M | S–M |
| 12 | Frazzini & Pedersen — Betting Against Beta (Country ETFs) | L/S Beta-Neutral Low-Beta Factor | 2012-05 | ~14.5 yrs | M | M |
| 13 | Bouman, Jacobsen & Zhang — Halloween Indicator | Semi-Annual Equity Seasonality | 2002 / 2012 | ~14–24 yrs | M (2x/yr) | S |
| 14 | Pandey & Joshi — Internal Bar Strength (IBS) Country ETFs | 1-Day Cross-Sectional Mean Reversion | 2023-06 | ~3.5 yrs | D | L |

---

### 1. Global Equities Momentum (GEM) — *Risk Premia Harvesting Through Dual Momentum*
- **Authors:** Gary Antonacci
- **Primary URL:** `https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2042750` (verified via CrossRef DOI `10.2139/ssrn.2042750`)
- **Publication date:** April 2012 (CrossRef created `2012-04-25`; expanded in book *Dual Momentum Investing*, Nov 2014)
- **Universe:** `SPY` (US equities), `VEU` or `EFA` (international ex-US equities), `AGG` (US aggregate bonds), `BIL` (1–3m T-bills as absolute-momentum hurdle; cash/0% fallback if omitting `BIL`)
- **Rebalance frequency:** Monthly (`M`)
- **Signal rules:** At each month-end, compute trailing 12-month total returns for `SPY`, `VEU` (or `EFA`), and `BIL`. If `SPY` 12-month return exceeds `BIL` (positive absolute momentum), hold 100% of whichever of `SPY` or `VEU` has the higher 12-month return (relative momentum). Otherwise, hold 100% `AGG`.
- **Reported claims:**
  - 1974–2013 (updated paper / book GEM table on indices): CAGR **17.43%**, Sharpe **0.87**, Max DD **-22.7%** (vs S&P 500 ~10.4% CAGR, -51.0% Max DD).
  - 1971–2012 (original 2012 SSRN working paper on indices): CAGR **~15.2%–15.8%**, Sharpe **~0.83–0.96**, Max DD **-17.8% to -21.7%** (exact 2012 PDF table decimals: unverified — confirm directly from PDF before setting Gate 1 `claims`).
- **Data needs:** Free Yahoo daily adjusted closes only. Note: `VEU` lists 2007-03-08 and `BIL` lists 2007-05-30 (`EFA` lists 2001-08-27, `AGG` lists 2003-09-29), so Gate 1 either needs pre-ETF index proxies or a `claims_window` starting in 2007 (or an `EFA` proxy).
- **Why it fits:** Canonical benchmark of dual momentum; cleanly distinct from `faber-gtaa` (per-asset 10m SMA into cash) and `glenn-paired-switching` (3m SPY/TLT relative switch without an absolute hurdle or international equity leg). Monthly 12-month signal is insensitive to `signal_lag=1`. Over 14.5 years of true post-publication OOS data.
- **Risks:** Crowded/widely followed; slow 12-month lookback suffers whipsaws in V-shaped crashes (e.g., 2020) and bond-regime drawdowns (`AGG` fell in 2022); 100% concentration in one ETF creates high single-regime variance.
- **Effort:** **S** (single file, ~35 lines, zero `data.py` changes).

---

### 2. Vigilant Asset Allocation (VAA-G4) — *Breadth Momentum and Vigilant Asset Allocation: Winning More by Losing Less*
- **Authors:** Wouter J. Keller, Jan Willem Keuning
- **Primary URL:** `https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3002624` (verified via CrossRef DOI `10.2139/ssrn.3002624`)
- **Publication date:** July 2017 (issued 2017; CrossRef DOI record `2018-04-20`)
- **Universe:** Offensive (4): `SPY`, `EFA`, `EEM`, `AGG`; Defensive (3): `LQD`, `IEF`, `SHY` (all 7 listed on Yahoo by September 2003)
- **Rebalance frequency:** Monthly (`M`)
- **Signal rules:** At month-end, score all 7 ETFs with fast weighted momentum `13612W = 12*r_1m + 4*r_3m + 2*r_6m + 1*r_12m` (sum of unweighted monthly returns weighted 12/4/2/1). Count how many of the 4 offensive ETFs have `13612W <= 0` (breadth count `b`). For VAA-G4 (`T=1, B=1`): if `b == 0`, allocate 100% to the single offensive ETF with highest `13612W`; if `b >= 1`, allocate 100% to the single defensive ETF with highest `13612W`.
- **Reported claims:**
  - Table 8, p. 21 (Dec 1970–Dec 2016, index/ETF proxies): CAGR **18.90%**, Sharpe **0.94** (computed against cash/defensive baseline in paper), Max DD **-13.00%**.
  - Sub-period Dec 1993–Dec 2016: CAGR **16.00%**, Sharpe **0.92**, Max DD **-10.40%**.
- **Data needs:** Free Yahoo daily adjusted closes only. All 7 ETFs have continuous Yahoo history from late 2003 (allowing a 2004–2016 ETF `claims_window` or full post-2017 OOS).
- **Why it fits:** Tests a genuinely distinct mechanism — **universe-wide breadth crash protection** (`b >= 1` flips the entire portfolio defensive even if `SPY` is still positive). Over 9 years of post-publication OOS data including COVID (2020) and the 2022 rate hike shock. Zero `data.py` changes.
- **Risks:** Fast `12*r_1m` weighting creates high monthly turnover (~600%–900%/yr one-way/two-way) and whipsaw risk in choppy sideways markets; `13612W` weights and `B=1` threshold carry parameter-overfitting risk on the 1970–2016 sample; `signal_lag=1` slightly hurts fast 1-month momentum transitions.
- **Effort:** **S** (single file, ~45 lines).

---

### 3. Predictable End-of-Month Treasury Returns
- **Authors:** Jonathan Hartley, Krista B. Schwarz
- **Primary URL:** `https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3440417` (verified via CrossRef DOI `10.2139/ssrn.3440417`)
- **Publication date:** September / November 2019 (CrossRef created `2019-09-11`; working paper dated Nov 22, 2019)
- **Universe:** `IEF` (iShares 7–10 Year Treasury Bond ETF, closest match to the paper's 10-year note headline) and/or `TLT` (20+ Year Treasury Bond ETF); both listed July 2002
- **Rebalance frequency:** Daily / calendar-window (`D` — ~24 trades/year)
- **Signal rules:** Hold 100% `IEF` (or `TLT`) exclusively during the final `k` trading days of each calendar month (paper highlights `k = 3` to `5` trading days, e.g., enter at close of `T-3` or `T-4` before month-end, exit at month-end close `T`), and sit 100% in cash for the rest of the month.
- **Reported claims:**
  - Sample 1990–2018 (CRSP US coupon Treasuries): annualized Sharpe **~1.0** for long coupon Treasuries held only at month-end; average excess return on 10-year notes is **~25 bps/month** (~3.0%/yr unlevered) over the last 3 trading days, with near-zero return during the rest of the month.
  - Exact ETF-level CAGR and Max DD: **unverified** (paper studies Treasury indices/futures rather than `IEF`/`TLT`; verify exact Table 1/2 figures from PDF before freezing Gate 1).
- **Data needs:** Free Yahoo daily adjusted closes only, plus an NYSE trading calendar (or trading-day-remaining logic) so the strategy knows `T-3` without look-ahead on live mornings.
- **Why it fits:** Completely orthogonal to equities, momentum, and volatility strategies — exploits institutional bond index extension and life-insurer month-end rebalancing flows. Because entry/exit dates are purely calendar-deterministic, **`signal_lag=1` causes zero alpha decay** (just emit the signal one trading day earlier). Over 7 years of post-publication OOS including the 2022–2023 bond bear market!
- **Risks:** Low unlevered CAGR (~2%–4%/yr before cash yield, and `backtest.py` pays 0% on cash for ~85% of the month); requires exact NYSE holiday calendar for month-end countdown (the weekday heuristic in `faber_gtaa.py` is not exact enough for `T-3`); potential arbitrage crowding post-2019.
- **Effort:** **S** (single file, ~40 lines; small care needed for deterministic US holiday calendar without look-ahead).

---

### 4. Turn-of-the-Month in Equity Indexes — *Equity Returns at the Turn of the Month*
- **Authors:** John J. McConnell, Wei Xu
- **Primary URL:** `https://papers.ssrn.com/sol3/papers.cfm?abstract_id=917884` (verified via CrossRef DOI `10.2139/ssrn.917884`; published in *Financial Analysts Journal*, Vol. 64 No. 2, March/April 2008, DOI `10.2469/faj.v64.n2.11`; Quantpedia summary verified at `https://quantpedia.com/strategies/turn-of-the-month-in-equity-indexes/`)
- **Publication date:** 2006 (SSRN working paper) / March 2008 (*FAJ*)
- **Universe:** `SPY` (listed 1993-01-29)
- **Rebalance frequency:** Daily / calendar-window (`D` — ~24 trades/year)
- **Signal rules:** Buy 100% `SPY` at the close of trading day `-2` (day `-1` is the last trading day of the month, so the window captures it) and hold through the close of the 3rd trading day of the new month (`(-1, +3)` 4-day window; Quantpedia also notes `(-4, +3)` variants). Sit in cash for the remaining ~17 trading days of the month.
- **Reported claims:**
  - McConnell & Xu (CRSP daily, 1926–2005, Table 3 Panel A1 `(-1, +3)`): mean daily return **0.15%** (~7.2%/yr arithmetic without cash; Quantpedia derives estimated vol **6.9%**, Sharpe **1.04** from paper's t-stat; Max DD **not stated** in original paper).
  - Quantpedia SPY ETF backtest (period on page: unverified exact dates): CAGR **~6.34%**, Sharpe **~0.3**, Max DD **~-21%**, win rate ~63%.
- **Data needs:** Free Yahoo daily adjusted closes (`SPY`) plus NYSE trading calendar for identifying day `-2` of the month.
- **Why it fits:** Classic calendar/liquidity-cycle anomaly completely independent of trend or momentum; single ultra-liquid ETF (`SPY`, ~1 bp cost); **immune to `signal_lag=1`** because calendar dates are known ahead of time; 18–20 years of post-publication OOS!
- **Risks:** Only ~20% time-in-market means cash drag in `backtest.py` (0% cash) and modest absolute CAGR; well-known since Lakonishok & Smidt (1988), so partial post-publication attenuation / crowding risk; requires exact NYSE holiday calendar to avoid look-ahead on `T-1`.
- **Effort:** **S** (single file, ~35 lines).

---

### 5. Adaptive Asset Allocation (AAA) — *Adaptive Asset Allocation: A Primer*
- **Authors:** Adam Butler, Michael Philbrick, Rodrigo Gordillo, David Varadi
- **Primary URL:** `https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2328254` (verified via CrossRef DOI `10.2139/ssrn.2328254`)
- **Publication date:** 2012 (CrossRef issued `2012`, created `2013-09-25`; book *Adaptive Asset Allocation* published 2016)
- **Universe:** 10 global asset-class ETFs: `SPY`, `EZU`, `EWJ`, `EEM`, `VNQ`, `RWX`, `IEF`, `TLT`, `DBC`, `GLD` (all 10 listed on Yahoo by December 2006)
- **Rebalance frequency:** Monthly (`M`)
- **Signal rules:** At each month-end, rank all 10 ETFs by trailing 6-month (126-day) total return and select the **top 5**. Compute the trailing 3-month (60-day) daily return covariance matrix (or vol/correlation matrix) of those 5 ETFs and solve for long-only, fully invested (`sum(w) = 1`, `w >= 0`) **minimum-variance** weights.
- **Reported claims:**
  - Primer / 2015 update (1995–2015, index + ETF proxies, Exhibit 3): CAGR **14.1%**, Sharpe **1.30**, Max DD **~-21.7%** (vs 10-asset Equal Weight: 7.6% CAGR, 0.70 Sharpe, -37.2% Max DD).
  - Exact 1995–2012 original SSRN cutoff metrics: **unverified** (verify exact 2012 PDF exhibit before locking Gate 1 `claims`).
- **Data needs:** Free Yahoo daily adjusted closes only (`RWX` lists Dec 2006, so pure-ETF `claims_window` starts 2007).
- **Why it fits:** Introduces a genuinely new portfolio-construction hypothesis to the repo — **short-horizon covariance / minimum-variance optimization** layered on top of cross-sectional momentum (none of the 5 existing sleeves estimates cross-asset correlations). Monthly rebalance handles `signal_lag=1` gracefully. ~14 years of post-publication OOS!
- **Risks:** Always 100% invested in top 5 assets with no absolute cash filter (vulnerable if bonds + equities fall together as in 2022, though `DBC`/`GLD` help); covariance matrix estimation noise over 60 days can concentrate weights in a single low-vol bond ETF (`IEF`); `RWX` has lower liquidity than core US ETFs.
- **Effort:** **M** (needs a long-only min-var solver: a small NumPy routine, or `scipy`, which is not yet in `pyproject.toml`; single strategy file, ~65 lines, zero `data.py` changes).

---

### 6. Pairs Trading on International ETFs
- **Authors:** Panagiotis Schizas, Dimitrios D. Thomakos, Tao Wang
- **Primary URL:** `https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1958546` (verified via OpenAlex DOI `10.2139/ssrn.1958546`; Quantpedia summary verified at `https://quantpedia.com/strategies/pairs-trading-with-country-etfs/`)
- **Publication date:** 2011 (OpenAlex `2011-01-01`)
- **Universe:** 22 US-listed international country ETFs (predominantly iShares MSCI single-country ETFs: `EWA, EWC, EWD, EWG, EWH, EWI, EWJ, EWK, EWL, EWM, EWN, EWO, EWP, EWQ, EWS, EWT, EWU, EWW, EWY, EWZ, EZA, FXI` — verify exact 22-ticker table in original PDF before Gate 1)
- **Rebalance frequency:** Daily (`D` signal monitoring, 20-day rolling trading horizon)
- **Signal rules:** Over a 120-trading-day formation window, normalize each ETF's cumulative total-return price to $1 and compute pairwise sum of squared deviations (SSD). Select the **top 5 pairs** with smallest SSD for the subsequent 20-day trading period. Monitor normalized spreads daily: open a dollar-neutral long/short trade (+1 undervalued, -1 overvalued, equal weight across active pairs) when spread exceeds `0.5 * historical_std`, with a **1-day waiting period** (Table 3B); exit on spread crossing or forcefully at day 20.
- **Reported claims:**
  - Sample 1996–2009 (Table 3B, 1-day waiting period, top 5 pairs): annualized geometric return **20.6%** (0.075%/day), estimated annualized vol **~10%**, Sharpe **1.66** (Max DD not reported in original paper; Quantpedia backtest cites **-26.67%**).
- **Data needs:** Free Yahoo daily adjusted closes only (`backtest.py` already supports negative weights for shorts).
- **Why it fits:** Completely orthogonal to all 5 existing sleeves — **market-neutral long/short mean reversion** across global equity markets. Crucially, Table 3B explicitly reports results with a **1-day waiting period**, matching `strats`'s `signal_lag=1` MOC execution model natively! 15 years of post-publication OOS!
- **Risks:** **High post-2009 alpha decay / crowding** (classic distance pairs trading degraded sharply after 2009 as ETF stat-arb matured); **short borrow costs and hard-to-borrow locates** on smaller country ETFs (`EZA`, `EWM`, `EWO`) are not modeled in `backtest.py` (0% borrow); high daily turnover; overlapping pair books require careful weight aggregation and look-ahead-free state tracking.
- **Effort:** **M** (~90–120 lines of stateful pair-tracking code; no `data.py` changes).

---

### 7. Sector Momentum Rotational System — *Relative Strength Strategies for Investing*
- **Authors:** Mebane T. Faber
- **Primary URL:** `https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1585517` (verified via CrossRef DOI `10.2139/ssrn.1585517`; Quantpedia summary verified at `https://quantpedia.com/strategies/sector-momentum-rotational-system/`)
- **Publication date:** April 2010 (CrossRef issued `2010`)
- **Universe:** 9 Select Sector SPDR ETFs (`XLB`, `XLE`, `XLF`, `XLI`, `XLK`, `XLP`, `XLU`, `XLV`, `XLY`, all listed Dec 1998) + optionally `SPY` for the 10-month SMA cash filter (note `XLRE` listed 2015 and `XLC` 2018; use the original 9-sector set for clean history)
- **Rebalance frequency:** Monthly (`M`)
- **Signal rules:** At each month-end, rank the US equity sectors by trailing 12-month total return (paper also tests 1/3/6/9m and average lookbacks). Hold an equal-weighted portfolio of the **Top 3** sectors for the next month. In the Exhibit 7 tactical variant, move 100% to cash whenever `SPY` closes below its 10-month SMA.
- **Reported claims:**
  - Sample 1928–2009 (Ken French 10 US industries, Exhibit 4.5, Top 3 without SMA filter): CAGR **13.94%**, volatility **18.38%**, Max DD **-46.29%**, Sharpe **0.54** (beat buy-and-hold in ~70% of calendar years).
  - Exhibit 7 (Top 3 + 10-month SMA cash filter): compresses Max DD roughly into the -40% to -50% or lower range while lifting Sharpe (exact Exhibit 7 decimals: **unverified** without PDF).
- **Data needs:** Free Yahoo daily adjusted closes only (all 9 SPDRs + `SPY` cover 1999–2026).
- **Why it fits:** Distinct from `zarattini-industry-trend` (which uses daily Donchian/Keltner absolute breakouts + trailing stops + 2x vol-parity sizing on 31 thin sub-industry ETFs): Faber's model is unlevered **monthly cross-sectional relative strength** on the 9 most liquid US sector ETFs (~1–2 bps cost), immune to `signal_lag=1`, with 16+ years of post-publication OOS.
- **Risks:** Without the SMA filter, carries full equity beta and deep bear-market drawdowns (-46%+); with the SMA filter, partially overlaps `faber-gtaa`'s 10m SMA timing mechanism; Ken French 10 industries do not map 1-to-1 to the 9 GICS SPDRs (minor Gate 1 tolerance gap).
- **Effort:** **S** (single file, ~35 lines).

---

### 8. Hybrid Asset Allocation (HAA) — *Dual and Canary Momentum with Rising Yields/Inflation*
- **Authors:** Wouter J. Keller, Jan Willem Keuning
- **Primary URL:** `https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4346906` (verified via CrossRef DOI `10.2139/ssrn.4346906`)
- **Publication date:** February 2023 (CrossRef created `2023-02-03`)
- **Universe:** Canary: `TIP`; Offensive (8): `SPY`, `IWM`, `VEA`, `VWO`, `VNQ`, `DBC`, `IEF`, `TLT`; Defensive (2): `IEF`, `BIL` (all 10 unique ETFs listed by mid-2007)
- **Rebalance frequency:** Monthly (`M`)
- **Signal rules:** At month-end, compute unweighted average momentum `(r_1m + r_3m + r_6m + r_12m) / 4` for all assets. Check the single canary `TIP`: if `TIP` momentum is positive, pick the top 4 of the 8 offensive ETFs equally weighted (25% each), replacing any picked offensive asset whose momentum is `<= 0` with the higher-momentum defensive asset (`IEF` or `BIL`); if `TIP` momentum is `<= 0`, allocate 100% to the higher-momentum defensive asset (`IEF` or `BIL`).
- **Reported claims:**
  - Sample Dec 1970–Dec 2022 (HAA-Balanced, index + ETF proxies): CAGR **~15.8%–15.9%**, Sharpe **~1.21–1.25**, Max DD **~-9.7% to -10.0%** (exact Table 1/2 decimals in PDF: **unverified** — verify directly from SSRN PDF before freezing Gate 1).
- **Data needs:** Free Yahoo daily adjusted closes only (`VEA` lists 2007-07, `BIL` 2007-05 -> ETF `claims_window` from late 2007).
- **Why it fits:** Tests a novel macroeconomic hypothesis not present in the repo: **TIPS (`TIP`) as a single-asset inflation/real-yield regime canary** that also chooses between intermediate Treasuries (`IEF`) and T-bills (`BIL`) on defense, specifically addressing the 2022 stock-and-bond crash where `faber-gtaa` and `glenn-paired-switching` struggled.
- **Risks:** **High data-mining / hindsight bias risk** — the `TIP` canary was explicitly discovered *after* 2022; relatively short post-publication OOS window (~3.8 years from Feb 2023 to Nov 2026, barely meeting `years_min=3`); moderate turnover.
- **Effort:** **S** (single file, ~45 lines).

---

### 9. Leverage for the Long Run (LRS) — *A Systematic Approach to Managing Risk and Magnifying Returns in Stocks*
- **Authors:** Michael A. Gayed, Charles V. Bilello
- **Primary URL:** `https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2741701` (verified via CrossRef DOI `10.2139/ssrn.2741701`)
- **Publication date:** March 2016 (CrossRef created `2016-03-09`)
- **Universe:** Signal: `SPY`; Traded instruments: `SSO` (ProShares Ultra S&P500, 2x, listed 2006-06-21) or `UPRO` (ProShares UltraPro S&P500, 3x, listed 2009-06-25) + cash (or `BIL`)
- **Rebalance frequency:** Daily (`D` — trades only on 200d SMA crosses, very low turnover ~3–5 switches/year)
- **Signal rules:** Compute the 200-day simple moving average of `SPY`. Whenever `SPY` closes above its 200-day SMA, hold 100% `SSO` (2x variant) or `UPRO` (3x variant). Whenever `SPY` closes at or below its 200-day SMA, move 100% to cash (`BIL` / 0%).
- **Reported claims:**
  - Sample Oct 1928–Oct 2015 (Table 8, synthetic daily leveraged S&P 500 + T-bills): 3x 200-day LRS CAGR **26.8%**, Sharpe **0.47**, Max DD **-92.2%** (vs 3x B&H: 15.3% CAGR, 0.21 Sharpe, -99.9% Max DD; 1x B&H: 9.1% CAGR, 0.30 Sharpe, -86.2% Max DD).
  - Exact 2x 200-day LRS Table 8 cells: **unverified** (~19%–21% CAGR; confirm from PDF).
- **Data needs:** Free Yahoo daily adjusted closes only (`SPY` + `SSO` or `UPRO`).
- **Why it fits:** Tests a distinct hypothesis from `distaso-vol-target-spy` (which continuously scales SPY to 10% vol, levered up to 2x) and `faber-gtaa` (monthly 5-asset SMA): whether a binary daily trend filter neutralizes daily-reset leverage decay in `SSO`/`UPRO`. Over 10.5 years of post-publication OOS!
- **Risks:** **Extreme tail drawdown** (even filtered 3x had -92% in 1929–32 and deep drawdowns in fast crashes like 2020 when `signal_lag=1` delays exit by a day); real ETFs (`SSO`/`UPRO`) embed ~0.95% expense ratio + SOFR swap financing costs absent from synthetic 1928–2015 backtests (large CAGR drag when rates are 4–5%); whipsaw around the 200d SMA.
- **Effort:** **S** (single file, ~25 lines).

---

### 10. Beta Rotation Strategy (BRS) — *An Intermarket Approach to Beta Rotation: The Strategy, Signal, and Power of Utilities*
- **Authors:** Charles V. Bilello, Michael A. Gayed
- **Primary URL:** `https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2417974` (verified via CrossRef DOI `10.2139/ssrn.2417974`)
- **Publication date:** April 2014 (CrossRef created `2014-04-02`; Charles H. Dow Award 2014)
- **Universe:** `SPY` (S&P 500), `XLU` (Utilities Select Sector SPDR; both listed since Dec 1998)
- **Rebalance frequency:** Weekly (`W` — 4-week rolling relative performance evaluated weekly)
- **Signal rules:** At each weekly rebalance, compare trailing 4-week total return of `XLU` versus `SPY`. If `XLU` outperformed `SPY`, rotate 100% into `XLU` (defensive low-beta regime); otherwise hold 100% `SPY` (risk-on regime). Always 100% invested in equities.
- **Reported claims:**
  - Sample July 1926–July 2013 (Ken French Utilities vs Market): CAGR **13.9%** (vs 9.8% Market, 9.0% Utilities). Exact 1926–2013 Sharpe and Max DD: **unverified** without PDF. (Independent ETF replication starting 1999 reports ~6.8% CAGR, 0.45 Sharpe, -52% Max DD.)
- **Data needs:** Free Yahoo daily adjusted closes only (`SPY`, `XLU` since Dec 1998).
- **Why it fits:** Completely distinct economic hypothesis (interest-rate-sensitive Utilities leading equity volatility/drawdowns) with 12.6 years of post-publication OOS. Even if it **fails Gate 2**, it is a high-value stress test of the repo's post-publication falsification pipeline on a famous award-winning paper.
- **Risks:** **Severe post-publication degradation risk** — Utilities lagged mega-cap tech through 2014–2024 and fell with rising rates in 2022, causing frequent false defensive signals; high weekly turnover; stays 100% long equities so Max DD remains severe (-50%+ in equity crashes).
- **Effort:** **S** (single file, ~30 lines).

---

### 11. Leverage Aversion and Risk Parity (Inverse-Volatility Multi-Asset ETFs)
- **Authors:** Clifford S. Asness, Andrea Frazzini, Lasse Heje Pedersen (with Equal Risk Contribution extension by Sébastien Maillard, Thierry Roncalli & Jérôme Teiletche, SSRN 1271972)
- **Primary URL:** `https://doi.org/10.2469/faj.v68.n1.1` (*Financial Analysts Journal*, Vol. 68 No. 1, pp. 47–59, verified via CrossRef; ERC companion `https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1271972`)
- **Publication date:** January 2012 (CrossRef `2012-01`)
- **Universe:** 2-asset core (`SPY`, `IEF` or `TLT`, listed since 2002) or 4-asset multi-asset ETF extension (`SPY`, `IEF`, `GLD`, `DBC`, all listed by Feb 2006)
- **Rebalance frequency:** Monthly (`M`)
- **Signal rules:** At each month-end, estimate each asset's trailing realized volatility (paper uses 3-year rolling monthly vol; common daily ETF variant uses 60-day or 252-day daily vol). Weight each asset inversely proportional to its volatility (`w_i ∝ 1 / sigma_i`), normalized to sum to 1.0 (unlevered RP) or scaled to target volatility / market vol (levered RP).
- **Reported claims:**
  - Table 2, Panel A (US stocks & bonds, 1926–2010): Unlevered Risk Parity Sharpe **0.52** (excess return 2.20%, vol 4.39%); Levered Risk Parity (vol-matched to market) Sharpe **0.53** (excess return 7.99%, vol 15.08%), vs Value-Weighted Market Sharpe 0.25 and 60/40 Sharpe 0.40. Max DD: **not reported** in Table 2 (unverified).
- **Data needs:** Free Yahoo daily adjusted closes only.
- **Why it fits:** Pure **structural risk-balancing / leverage-aversion** hypothesis — zero momentum, zero timing, zero trend signals! Provides natural portfolio diversification alongside the repo's trend sleeves. Monthly inverse-vol weighting is completely insensitive to `signal_lag=1`, with ~14.8 years of post-publication OOS.
- **Risks:** Unlevered RP is bond-heavy (~75–80% bonds) with low absolute CAGR and suffered acutely in 2022 when stock-bond correlation flipped positive; levered RP requires margin financing whose real IBKR borrow cost (Fed Funds + spread) is **not modeled in `backtest.py`** (0% cash/margin), risking overstated Sharpe/CAGR unless unlevered or cost-adjusted.
- **Effort:** **S** (unlevered inverse-vol, ~30 lines) / **M** (full Equal Risk Contribution via covariance optimization).

---

### 12. Betting Against Beta (BAB) in International Country ETFs
- **Authors:** Andrea Frazzini, Lasse Heje Pedersen
- **Primary URL:** `https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2049939` (verified via CrossRef DOI `10.2139/ssrn.2049939`; published *Journal of Financial Economics* 2014; Quantpedia country-ETF spec verified at `https://quantpedia.com/strategies/betting-against-beta-factor-in-country-equity-indexes/`)
- **Publication date:** May 2012 (CrossRef SSRN created `2012-05-09`; *JFE* Oct 2013/2014)
- **Universe:** Liquid US-listed iShares MSCI country ETFs (`EWA, EWC, EWD, EWG, EWH, EWI, EWJ, EWK, EWL, EWM, EWN, EWO, EWP, EWQ, EWS, EWT, EWU, EWW, EWY, EWZ`) + `SPY` (or `ACWI`) as market benchmark
- **Rebalance frequency:** Monthly (`M`)
- **Signal rules:** At each month-end, estimate each country ETF's rolling beta to the market (`SPY`) using 1-year daily returns (or paper's 1-year vol / 5-year correlation shrinkage estimator). Rank ETFs by beta into Low-Beta and High-Beta halves, rank-weight each leg, and rescale both legs to beta = 1 (`w_L / beta_L` long, `-w_H / beta_H` short) to form a zero-beta long/short portfolio.
- **Reported claims:**
  - Sample 1980–2009 (Table VIII, international country indices, long-short BAB): annualized geometric return **6.8%** (0.55%/month), volatility **13.08%**, Sharpe **0.51** (Max DD not stated in paper; Quantpedia estimates **-46.56%**).
- **Data needs:** Free Yahoo daily adjusted closes only (`backtest.py` supports negative weights and gross exposure > 1).
- **Why it fits:** Adds a classic academic **cross-sectional low-beta factor** in a market-neutral long/short ETF wrapper (avoiding single-stock delisted-data requirements). Monthly beta estimates are stable under `signal_lag=1`. Over 14.5 years of post-publication OOS!
- **Risks:** Requires shorting ~10 country ETFs and levering the low-beta leg (typically >1.5x–2.0x gross exposure); `backtest.py` omits IBKR short borrow fees and margin interest, which materially impact BAB's net return; FX movements add unhedged currency exposure; deep drawdowns during sharp risk-on rallies (-46%).
- **Effort:** **M** (~70 lines for rolling beta shrinkage + rank-weighted beta-neutral scaling; no `data.py` changes).

---

### 13. The Halloween Indicator ("Sell in May and Go Away")
- **Authors:** Sven Bouman, Ben Jacobsen (2002); Cherry Yi Zhang, Ben Jacobsen (2012/2020)
- **Primary URL:** `https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2154873` (verified via CrossRef DOI `10.2139/ssrn.2154873`; original 2002 *American Economic Review* DOI `10.1257/000282802762024683` verified via CrossRef)
- **Publication date:** November 2002 (*AER*) / October 2012 (SSRN 2154873, CrossRef created `2012-10-03`)
- **Universe:** `SPY` (US) or `EFA` (MSCI EAFE — historically stronger effect in European/international developed markets than the US)
- **Rebalance frequency:** Monthly (`M` — trades only twice per year: last trading day of October and April)
- **Signal rules:** Hold 100% `SPY` (or `EFA`) from the close of October's last trading day through the close of April's last trading day (November–April). Hold 100% cash (or `SHV`/`BIL` in live) from May through October.
- **Reported claims:**
  - Bouman & Jacobsen (2002, 1970–1998, 37 markets): winter returns exceed summer returns in 36 of 37 countries with higher Sharpe ratios and lower volatility than buy-and-hold.
  - Zhang & Jacobsen (2012, 108 markets, 319 years): winter beats summer by **4.52%/yr** overall and **6.25%/yr** over the final 50 years, beating buy-and-hold in >80% of rolling 5-year windows.
  - Exact single-country US `SPY` CAGR / Sharpe / Max DD for a specific ETF window: **unverified** (pull exact US row from Table 1/5 of Bouman & Jacobsen 2002 before freezing Gate 1).
- **Data needs:** Free Yahoo daily adjusted closes only.
- **Why it fits:** Trivial calendar seasonality baseline, completely orthogonal to momentum/vol, 2 trades/year (~0.02% annual cost), **zero `signal_lag=1` sensitivity**, and 14–24 years of post-publication OOS!
- **Risks:** US-only effect has notably underperformed buy-and-hold in the 2013–2024 post-publication era (strong summer US tech rallies — `EFA` is a fairer test of the global claim); 50% time in 0%-yield cash penalizes CAGR in `backtest.py`; high data-mining skepticism despite the 319-year cross-country check.
- **Effort:** **S** (~15 lines of code).

---

### 14. Using Internal Bar Strength (IBS) as a Key Indicator for Trading Country ETFs
- **Authors:** Aditya Pandey, Kunal Joshi (NYU Stern)
- **Primary URL:** `https://arxiv.org/abs/2306.12434` (verified HTTP 200)
- **Publication date:** June 14, 2023
- **Universe:** 15 exact country/regional ETFs: `PIN`, `FXI`, `EWI`, `EWW`, `EZA`, `EWT`, `EWJ`, `IVV`, `EWU`, `EZU`, `EWA`, `EWS`, `EWC`, `EIS`, `EWZ`
- **Rebalance frequency:** Daily (`D`)
- **Signal rules:** Compute daily `IBS = (Close - Low) / (High - Low)` for each ETF. In the single-ETF threshold variant, buy when `IBS < 0.2` and exit when `IBS > 0.8`. In the headline multi-ETF **IBS Min-Max** strategy, rotate daily (100% invested) into the country ETF(s) with the lowest IBS (most oversold intraday close) to capture next-day mean reversion.
- **Reported claims:**
  - Sample Jan 1, 2009 – Dec 31, 2019 (Yahoo Finance data): IBS Min-Max multi-ETF Sharpe **2.91** (2.907858, 100% time-in-market); single-asset threshold Sharpes (Table 2) span `PIN` **2.17**, `EWJ` **1.59**, `EWI` **1.48**, `EIS` **1.26**, down to `IVV` **0.20**, `EWW` **-0.19**, `EWC` **-0.45**.
  - Exact portfolio CAGR and Max DD: **unverified** (paper focuses on Sharpe ratios and quintile win probabilities rather than headline CAGR/Max DD).
- **Data needs:** Free Yahoo daily **High, Low, and Close** — **requires extending `strats/data.py`** (which currently loads `Close` only).
- **Why it fits (and why ranked last):** Genuinely orthogonal daily mean-reversion signal on free Yahoo ETF data with explicit tickers and ~3.5 years of post-publication OOS — *but* ranked #14 because of two major architectural frictions: (1) requires modifying `data.py` to expose `High`/`Low`, and (2) **extreme sensitivity to the 16:00 close / `signal_lag=1`**.
- **Risks:** **Critical `signal_lag=1` / 16:00 close dependency** (a 1-day close-to-close mean-reversion signal delayed to `t+1` almost certainly evaporates; running at 15:45 ET requires intraday live OHLC snapshots); very high daily turnover (~200x+/yr); thin liquidity and wide spreads in `PIN` and `EIS`; pre-print (non-peer-reviewed) with likely zero-cost backtest inflation.
- **Effort:** **L** (requires `data.py` OHLC extension + testing `signal_lag=1` survival vs 15:45 snapshot infrastructure).

---

## Rejected Candidates (Out of Scope or Poor Fit)

- **Zarattini, Aziz & Barbon (2024) — *Beat the Market: Intraday Momentum for SPY* (SSRN 4824172):** Intraday (30-min bars, intraday noise bands & stops); out of scope for MOC executor.
- **Zarattini, Barbon & Aziz (2023/2024) — *ORB* (SSRN 4416622), *VWAP* (SSRN 4631351), *Stocks in Play* (SSRN 4729284) & Pagani & Zarattini (2026) *QuanTip* (SSRN 6391638):** All intraday day-trading strategies or intraday overlays; out of scope.
- **Zarattini, Pagani & Barbon (2025) — *Catching Crypto Trends* (SSRN 5209907):** Crypto universe (BTC & altcoins); fails US-listed ETF/large-cap IBKR rule.
- **Zarattini, Pagani & Wilcox (2025) — *Does Trend Following Still Work on Stocks?* (SSRN 5084316):** Broad single-stock universe requiring paid survivorship-bias-free delisted data (explicitly Out of Scope in `PLAN.md`).
- **Concretum Group (2026) — *Build Your Own ETF Trend Portfolio*:** Exact ticker weights/rules are behind a paid Substack paywall, and the public description (weekly Donchian breakout + vol sizing) closely duplicates `faber-gtaa` + `zarattini-industry-trend`.
- **Moskowitz, Ooi & Pedersen (2012) — *Time Series Momentum* (SSRN 2089463):** Built on 58 global futures contracts requiring futures execution and paid continuous-contract data.
- **Cooper, Cliff & Gulen (2008) / Lou, Polk & Skouras (2019) — *Overnight Return / "Tug of War"*:** Requires daily MOC buy + MOO sell (Open and Close prices and MOO order execution); out of scope for MOC-only architecture.
- **Lucca & Moench (2015) — *The Pre-FOMC Announcement Drift* (SSRN 1923197):** Intraday timing around 2:00 PM ET FOMC announcements plus external FOMC calendar dependency.
- **Moreira & Muir (2017) — *Volatility-Managed Portfolios* (SSRN 2659431):** Duplicates the core vol-targeting hypothesis already implemented in `distaso-vol-target-spy`, and factor variants rely on academic CRSP long/short portfolios rather than tradable ETFs.
- **Ehsani & Linnainmaa (2022, SSRN 3014521) & Arnott et al. (2023, SSRN 3116974) — *Factor Momentum*:** Constructed on 20–50+ academic long/short equity factor portfolios (CRSP/Compustat); long-only US factor ETFs (`MTUM, VLUE, QUAL, SIZE, USMV`) only begin in 2013–2015, preventing Gate 1 replication.
- **Keller et al. — *Protective Asset Allocation* (PAA, SSRN 2759734, 2016), *Bold Asset Allocation* (BAA, SSRN 4166845, 2022, Keller alone), *Elastic Asset Allocation* (EAA, SSRN 2543979, 2014, Keller & Butler), & Keller/Butler/Kipnis *Classical Asset Allocation* (CAA, SSRN 2606884, 2015):** Technically compatible, but omitted from shortlist to avoid crowding the list with redundant Keller & Keuning variants already represented by VAA-G4 (#2) and HAA (#8).
- **Wesley Gray / Alpha Architect (2015) — *Robust Asset Allocation (RAA)*:** Book/blog composite (`DIY Financial Advisor`) that overlaps `faber-gtaa`'s 10–12m trend rule while relying on proprietary/post-2015 factor ETFs (`QVAL`/`QMOM`) for its equity sleeve.
- **Xiong (2026) — *Continuous Timing Signals for Growth-Defensive Style Allocation* (`arXiv:2605.20636`):** Published May 2026 (~6 months before 2026-11-30), giving essentially zero post-publication OOS window for Gate 2, and uses external macro signals.
- **Larry Connors — *RSI(2) Mean Reversion on SPY* (2008 book):** Commercial book without a verifiable open academic paper URL, and acutely vulnerable to `signal_lag=1` (delaying a 2-day oversold entry by one full close).
- **Ma & Pratt (2018) — *Payday Anomaly* (SSRN 3257064):** Single day/month exposure (16th of month; ~2.57% annualized return, 0.6 Sharpe) — subsumed by and less capital-efficient than Turn-of-the-Month (#4).
- **Quantpedia — *Volatility Decay / Shorting Leveraged ETF Pairs* (`TQQQ`/`SQQQ`):** Real-world IBKR short borrow fees, recall risk, and margin spikes on 3x inverse ETFs break the 0%-borrow `backtest.py` model.

---

## Sources Consulted

### 1. X / Twitter
- The report's automated X search failed on a missing Playwright browser, so this review used web search, public fetches and scholarly metadata APIs. The X searches ran later (see Review notes).

### 2. Primary Repositories, Portals & Scholarly APIs Consulted
- **CrossRef API (`api.crossref.org`) & OpenAlex API (`api.openalex.org`):** Used to verify exact DOIs, titles, authors, and publication dates for all SSRN and journal papers (`SSRN 2042750`, `3002624`, `2759734`, `4166845`, `4346906`, `2543979`, `2606884`, `2328254`, `1585517`, `2417974`, `2741701`, `3440417`, `917884`, `2154873`, `1271972`, `1958546`, `2049939`, `3014521`, `3116974`, `3257064`, `2089463`, `2659431`, `1923197`; *FAJ* `10.2469/faj.v68.n1.1` & `10.2469/faj.v64.n2.11`; *AER* `10.1257/000282802762024683`). Note: Direct HTTP checks to `papers.ssrn.com` return HTTP 403 (bot protection), so DOI resolution via CrossRef/OpenAlex was used to confirm existence and metadata (and caught two wrong candidate SSRN IDs before inclusion).
- **Concretum Group (`https://concretumgroup.com/papers/` & `/research/`):** Verified full list of 14 published Concretum papers and SSRN IDs; confirmed all non-implemented ones are intraday, crypto, broad single-stock, or paywalled Substack notes.
- **Quantpedia (`quantpedia.com/strategies/...`):** Directly fetched and verified strategy descriptions, source-paper links, and indicative metrics for `turn-of-the-month-in-equity-indexes`, `sector-momentum-rotational-system`, `pairs-trading-with-country-etfs`, `betting-against-beta-factor-in-country-equity-indexes`, `payday-anomaly`, and `asset-class-trend-following`.
- **arXiv (`arxiv.org/abs/2306.12434`, `arxiv.org/abs/2605.20636`):** Directly verified abstracts, authors, and submission dates.
- **Allocate Smartly, Alpha Architect, ReSolve Asset Management, Meb Faber, and GitHub (`github.com/DonaldPG/PyTAAA`, `github.com/pmorissette/bt`, `pytaa`):** Searched via web search to cross-check ETF ticker mappings, rules, and open-source Python replication conventions (treating blog/aggregator metrics as secondary leads and flagging any unverified primary-paper table decimals explicitly).

