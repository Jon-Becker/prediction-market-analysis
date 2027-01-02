"""Cross-platform market efficiency, jump-diffusion, and order-flow microstructure comparison."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Union

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.common.analysis import Analysis, AnalysisOutput
from src.common.interfaces.chart import line_chart

_Dir = Union[Path, str, None]
_BASE = Path(__file__).parent.parent.parent.parent
_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")
DEFAULT_VR_HORIZONS: tuple[int, ...] = (2, 4, 8, 16)
DEFAULT_BUCKET_SECONDS: float = 60.0
_IS2, _HP, _N_BUCKETS = 1.0 / math.sqrt(2.0), 0.5 * math.pi, 10
_VR_C = "horizon n_obs variance_ratio theta_hat z_stat z_star p_value regime".split()
_BK_C = "bucket_idx bucket_low bucket_high trade_count total_volume amihud realized_vol rv bv jump_var rel_jump_share".split()
_JK = "rv bv jump_var rel_jump_share rs_pos rs_neg semivar_asymmetry realized_vol n_returns".split()
_KK = "lambda intercept se_nw t_stat_nw p_value_nw r2 lags n_obs".split()
_CK = "gini top_10pct_share total_volume mean_volume n_trades".split()
_VK = "vpin vpin_mean vpin_std vpin_last bucket_volume n_buckets window".split()
_EMPTY = ["market_id", "ts", "prob", "sign", "vol"]
_CN = (
    "0.185777706184603153 3.1611237438705656 113.86415415105016 377.48523768530202 3209.3775891384695|"
    "1.0 23.60129095234412 244.02463793444417 1282.6165260773723 2844.2368334391706|"
    "2.1531153547440385e-8 0.5641884969886701 8.883149794388376 66.11919063714163 298.63513819740013"
    " 881.9522212417691 1712.0476126340706 2051.0783778260715 1230.3393547979973|"
    "1.0 15.744926110709835 117.6939508913125 537.1811018620099 1621.3895745666902 3290.7992357334596"
    " 4362.619090143247 3439.3676741437216 1230.3393548037494"
)
_CA, _CB, _CC, _CD = (np.fromstring(s, sep=" ") for s in _CN.split("|"))


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    y = np.abs(z) * _IS2
    e, m1 = np.empty_like(y), y <= 0.46875
    if np.any(m1):
        y1 = y[m1]
        e[m1] = 1.0 - y1 * (np.polyval(_CA, y1 * y1) / np.polyval(_CB, y1 * y1))
    if np.any(~m1):
        y2 = np.minimum(y[~m1], 27.3)
        e[~m1] = np.exp(-y2 * y2) * (np.polyval(_CC, y2) / np.polyval(_CD, y2))
    return np.where(z >= 0.0, 1.0 - 0.5 * e, 0.5 * e)


def _dot(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.einsum("i,i->", a, b))


def _cf(v: Any) -> float | None:
    return float(v) if (v is not None and math.isfinite(float(v))) else None


def _san(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _san(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [_san(v) for v in (o.tolist() if isinstance(o, np.ndarray) else o)]
    return bool(o) if isinstance(o, (bool, np.bool_)) else (_cf(o) if isinstance(o, (np.floating, float)) else o)


def _to_utc_sec(values: Any) -> np.ndarray:
    arr = np.asarray(values)
    if arr.size == 0 or np.issubdtype(arr.dtype, np.number):
        return arr.astype(np.float64, copy=False)
    if any(isinstance(v, (int, float, np.number)) for v in values):
        return np.array([float(v) if isinstance(v, (int, float, np.number)) else np.nan for v in values])
    return (pd.DatetimeIndex(pd.to_datetime(values, utc=True)) - _EPOCH).total_seconds().to_numpy(np.float64)


def _bucket_panel(ts: np.ndarray, pr: np.ndarray, vol: np.ndarray, mk: np.ndarray, dt: float) -> tuple[Any, ...]:
    if ts.size < 2:
        z = np.empty(0, dtype=np.float64)
        return z, np.empty(0), z, z
    idx = np.argsort(ts, kind="mergesort")
    ts, pr, vol, mk = ts[idx], pr[idx], vol[idx], mk[idx]
    gs = np.flatnonzero(np.r_[True, (mk[1:] != mk[:-1]) | (np.floor(ts[1:] / dt) != np.floor(ts[:-1] / dt))])
    bm = mk[gs]
    sm = bm[1:] == bm[:-1]
    return np.diff(pr[gs])[sm], bm[1:][sm], np.add.reduceat(vol, gs)[1:][sm], pr[gs][1:][sm]


def regular_bucket_returns(
    timestamps: Any, prices: Any, volumes: Any = None, bucket_seconds: float = DEFAULT_BUCKET_SECONDS
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate irregular ticks into regular UTC time-bucket returns (dp, bar_vol, bar_prob)."""
    if bucket_seconds <= 0.0 or not math.isfinite(bucket_seconds):
        raise ValueError("bucket_seconds must be positive and finite")
    ts, pr = _to_utc_sec(timestamps), np.asarray(prices, dtype=np.float64)
    vol = np.ones_like(pr) if volumes is None else np.asarray(volumes, dtype=np.float64)
    m = np.isfinite(ts) & np.isfinite(pr) & np.isfinite(vol) & (vol >= 0.0)
    dp, _, bv, bp = _bucket_panel(ts[m], pr[m], vol[m], np.zeros(int(np.count_nonzero(m)), np.int8), bucket_seconds)
    return dp, bv, bp


def lo_mackinlay_variance_ratio(returns, horizons=DEFAULT_VR_HORIZONS, *, market_ids=None) -> pd.DataFrame:
    """Lo-MacKinlay (1988) multi-horizon VR(q) with heteroskedasticity-robust Z*(q) and p-value."""
    ql = [int(q) for q in horizons]
    if not ql or any(q < 2 for q in ql):
        raise ValueError("horizons must be non-empty with all q >= 2")
    r = np.ascontiguousarray(returns, dtype=np.float64)
    mk = np.asarray(market_ids) if (market_ids is not None and np.asarray(market_ids).size == r.size) else None
    m = np.isfinite(r)
    n_tot = int(np.count_nonzero(m))
    r, mk = (r, mk) if n_tot == r.size else (r[m], mk[m] if mk is not None else None)
    na_vr = (np.nan, np.nan, np.nan, np.nan, np.nan, "insufficient_data")
    if n_tot < 2:
        return pd.DataFrame([(q, 0, *na_vr) for q in ql], columns=_VR_C)
    single = mk is None or bool(np.all(mk == mk[0]))
    starts = np.array([0]) if single else np.flatnonzero(np.r_[True, mk[1:] != mk[:-1]])
    lens = np.array([n_tot]) if single else np.append(starts[1:], n_tot) - starts
    sq, pfx, ss1 = np.zeros_like(r), np.zeros(n_tot + 1, dtype=np.float64), 0.0
    for k in np.flatnonzero(lens >= 2):
        s0, s1 = int(starts[k]), int(starts[k] + lens[k])
        d = r[s0:s1] - float(np.mean(r[s0:s1]))
        sq[s0:s1], pfx[s0 + 1 : s1 + 1], ss1 = d * d, np.cumsum(d), ss1 + _dot(d, d)
    n_obs, df, vq = int(np.sum(lens)), int(np.sum(np.maximum(lens - 1, 0))), [q for q in ql if np.any(lens >= 2 * q)]
    if ss1 <= 0.0 or df < 1 or not vq:
        return pd.DataFrame([(q, df, *na_vr) for q in ql], columns=_VR_C)
    va, inv_d, deltas = ss1 / df, 1.0 / (ss1 * ss1), np.zeros(max(vq))
    rid = None if single else np.repeat(np.arange(lens.size), lens)
    for j in range(1, deltas.size):
        sj = slice(None) if single else (rid[j:] == rid[:-j])
        deltas[j] = _dot(sq[j:][sj], sq[:-j][sj]) * inv_d if (single or np.any(sj)) else 0.0
    rows = []
    for q in ql:
        lk = lens[lens >= 2 * q]
        if q not in vq or not lk.size:
            rows.append((q, df, *na_vr))
            continue
        md, d0 = float(q * np.sum((lk - q + 1) * (1.0 - q / lk))), pfx[q:] - pfx[:-q]
        m0 = None if single else rid[: n_tot - q + 1]
        dq = d0 if single else np.where((m0 == rid[q - 1 :]) & (lens[m0] >= 2 * q), d0, 0.0)
        vr, w = (_dot(dq, dq) / md) / va, 2.0 * (q - np.arange(1, q, dtype=np.float64)) / q
        th = _dot(w * w, deltas[1:q])
        zh = (vr - 1.0) / math.sqrt(2.0 * (2 * q - 1) * (q - 1) / (3.0 * q * n_obs))
        zs = (vr - 1.0) / math.sqrt(th) if th > 0.0 else np.nan
        pv = math.erfc(abs(zs) * _IS2) if th > 0.0 else np.nan
        reg = "random_walk" if (th <= 0.0 or pv >= 0.05) else ("mean_reverting" if vr < 1.0 else "momentum")
        rows.append((q, df, vr, th, zh, zs, pv, reg))
    return pd.DataFrame(rows, columns=_VR_C)


def jump_diffusion_decomposition(returns: Any) -> dict[str, float | int | None]:
    """Barndorff-Nielsen & Shephard (2004) jump-diffusion decomposition and semivariances."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = int(r.size)
    rv, bv = (_dot(r, r) if n else 0.0), (_HP * _dot(np.abs(r[1:]), np.abs(r[:-1])) if n >= 2 else 0.0)
    pos, neg = (np.maximum(r, 0.0), np.minimum(r, 0.0)) if n else (np.empty(0), np.empty(0))
    rp, rn = (_dot(pos, pos), _dot(neg, neg)) if n else (0.0, 0.0)
    jv = max(rv - bv, 0.0)
    vals = (rv, bv, jv, jv / rv if rv > 0 else None, rp, rn, (rp - rn) / rv if rv > 0 else None, math.sqrt(rv), n)
    return dict(zip(_JK, vals))


def kyle_lambda_nw(
    price_changes: Any, signed_volumes: Any, *, max_lag: int | None = None, fit_intercept: bool = True
) -> dict[str, float | int | None]:
    """Kyle (1985) price impact dp_t = alpha + lambda * Q_t + eps_t with Newey-West HAC SE."""
    dp, qv = np.asarray(price_changes, dtype=np.float64), np.asarray(signed_volumes, dtype=np.float64)
    n = min(dp.size, qv.size)
    m = np.isfinite(dp[:n]) & np.isfinite(qv[:n])
    dp, qv, n = dp[:n][m], qv[:n][m], int(np.count_nonzero(m))
    if n <= (2 if fit_intercept else 1):
        return dict(zip(_KK, (None, None if fit_intercept else 0.0, None, None, None, None, 0, n)))
    qm, ym = (float(np.mean(qv)), float(np.mean(dp))) if fit_intercept else (0.0, 0.0)
    qc, yc = qv - qm, dp - ym
    sxx = _dot(qc, qc)
    if sxx <= 0.0:
        return dict(zip(_KK, (None, ym, None, None, None, None, 0, n)))
    lam = _dot(qc, yc) / sxx
    resid, syy = yc - lam * qc, _dot(yc, yc)
    r2 = max(0.0, min(1.0, 1.0 - _dot(resid, resid) / syy)) if syy > 0.0 else 0.0
    nw = min(int(4.0 * ((n / 100.0) ** (2.0 / 9.0))) if max_lag is None else max(0, int(max_lag)), n - 1)
    qe = qv * resid
    s00, s01, s11 = _dot(resid, resid), _dot(resid, qe), _dot(qe, qe)
    for lg in range(1, nw + 1):
        w, rl, ql_ = 1.0 - lg / (nw + 1.0), resid[:-lg], qe[:-lg]
        s00, s01 = s00 + 2.0 * w * _dot(resid[lg:], rl), s01 + w * (_dot(resid[lg:], ql_) + _dot(qe[lg:], rl))
        s11 += 2.0 * w * _dot(qe[lg:], ql_)
    a01, a11 = (-qm / sxx, 1.0 / sxx) if fit_intercept else (0.0, 1.0 / sxx)
    se = math.sqrt(max(a01 * (a01 * s00 + 2.0 * a11 * s01) + a11 * a11 * s11, 0.0))
    ts = (lam / se) if se > 0.0 else None
    pv = math.erfc(abs(ts) * _IS2) if ts is not None else None
    return dict(zip(_KK, (lam, ym - lam * qm, se, ts, pv, r2, nw, n)))


def roll_implied_spread(price_changes: Any) -> dict[str, float | int | None]:
    """Roll (1984) implied effective spread: 2 * sqrt(max(0, -Cov(dp_t, dp_{t-1})))."""
    dp = np.asarray(price_changes, dtype=np.float64)
    dp = dp[np.isfinite(dp)]
    n = int(dp.size)
    if n < 3:
        return {"spread": None, "cov1": None, "n_obs": n}
    dc = dp - float(np.mean(dp))
    cov1 = _dot(dc[1:], dc[:-1]) / (n - 1)
    return {"spread": 2.0 * math.sqrt(max(0.0, -cov1)), "cov1": cov1, "n_obs": n}


def volume_clock_vpin(
    price_changes: Any, volumes: Any, *, bucket_volume: float | None = None, n_buckets: int = 50, window: int = 20
) -> dict[str, Any]:
    """Single-pass O(N) vectorized volume-clock VPIN (Easley-Lopez de Prado-O'Hara 2012 BVC)."""
    dp, vol = np.asarray(price_changes, dtype=np.float64), np.asarray(volumes, dtype=np.float64)
    n = min(dp.size, vol.size)
    m = np.isfinite(dp[:n]) & np.isfinite(vol[:n]) & (vol[:n] > 0.0)
    dp, vol, n = dp[:n][m], vol[:n][m], int(np.count_nonzero(m))
    cv, tv = (np.cumsum(vol), float(np.sum(vol))) if n >= 2 else (np.empty(0, dtype=np.float64), 0.0)
    vs = float(bucket_volume) if (bucket_volume and bucket_volume > 0.0) else (tv / n_buckets if n >= 2 else None)
    na = int(math.floor(tv / vs + 1e-12)) if (vs and vs > 0.0) else 0
    arr = np.empty(0, dtype=np.float64)
    if n >= 2 and n_buckets >= 1 and window >= 1 and na >= window and vs is not None:
        sig = float(np.std(dp, ddof=1))
        buy = vol * _norm_cdf((dp / sig) if sig > 0.0 else np.zeros_like(dp))
        cb, edges = np.cumsum(buy), np.arange(1, na, dtype=np.float64) * vs
        idx = np.minimum(np.searchsorted(cv, edges, side="left"), n - 1)
        pidx = np.maximum(idx - 1, 0)
        pv, pb = np.where(idx > 0, cv[pidx], 0.0), np.where(idx > 0, cb[pidx], 0.0)
        ceb = np.concatenate(([0.0], pb + buy[idx] * ((edges - pv) / vol[idx]), [float(cb[-1])]))
        csi = np.empty(na + 1, dtype=np.float64)
        csi[0] = 0.0
        np.cumsum(np.abs(2.0 * np.diff(ceb) - vs), out=csi[1:])
        arr = (csi[window:] - csi[:-window]) / (window * vs)
    vm = _cf(np.mean(arr)) if arr.size else None
    vsd = float(np.std(arr, ddof=1)) if arr.size > 1 else (0.0 if arr.size else None)
    return dict(zip(_VK, (arr, vm, vsd, _cf(arr[-1]) if arr.size else None, vs, na, int(window))))


def amihud_illiquidity(abs_returns: Any, volumes: Any) -> float:
    """Amihud (2002) illiquidity ratio E[|r_t| / v_t] over positive-volume observations."""
    ar, vol = np.asarray(abs_returns, dtype=np.float64), np.asarray(volumes, dtype=np.float64)
    n = min(ar.size, vol.size)
    m = np.isfinite(ar[:n]) & np.isfinite(vol[:n]) & (vol[:n] > 0.0)
    return float(np.mean(ar[:n][m] / vol[:n][m])) if np.any(m) else float("nan")


def volume_concentration(volumes: Any) -> dict[str, float | int | None]:
    """Exact Gini coefficient and Top-10% whale volume share from a single sorted pass."""
    v = np.asarray(volumes, dtype=np.float64)
    v = v[np.isfinite(v) & (v > 0.0)]
    n = int(v.size)
    if n == 0:
        return dict(zip(_CK, (None, None, 0.0, None, 0)))
    vs, tot = np.sort(v), float(np.sum(v))
    gini = max(0.0, min(1.0, (2.0 * _dot(np.arange(1, n + 1, dtype=np.float64), vs) / (n * tot)) - (n + 1.0) / n))
    top10 = max(0.0, min(1.0, float(np.sum(vs[-max(1, int(math.ceil(0.10 * n))) :])) / tot))
    return dict(zip(_CK, (gini, top10, tot, tot / n, n)))


def _bucket_micro(r: np.ndarray, vol: np.ndarray, pr: np.ndarray, nb: int) -> pd.DataFrame:
    if r.size == 0:
        return pd.DataFrame(columns=_BK_C)
    bi, ar = np.clip(np.floor(pr * nb).astype(np.intp), 0, nb - 1), np.abs(r)
    rv_b, cnt_b = np.bincount(bi, weights=r * r, minlength=nb), np.bincount(bi, minlength=nb)
    vol_b, pv = np.bincount(bi, weights=vol, minlength=nb), vol > 0.0
    bv_b = _HP * np.bincount(bi[1:], weights=ar[1:] * ar[:-1], minlength=nb) if r.size >= 2 else np.zeros(nb)
    an, ac = np.bincount(bi[pv], weights=ar[pv] / vol[pv], minlength=nb), np.bincount(bi[pv], minlength=nb)
    rv_m, bv_m = np.where(cnt_b > 0, rv_b, np.nan), np.where(cnt_b > 0, bv_b, np.nan)
    j_b = np.where(cnt_b > 0, np.maximum(rv_b - bv_b, 0.0), np.nan)
    ami = np.divide(an, ac, out=np.full(nb, np.nan), where=ac > 0)
    rvol = np.where(cnt_b > 0, np.sqrt(np.maximum(rv_m, 0.0)), np.nan)
    rjs = np.divide(j_b, rv_m, out=np.full(nb, np.nan), where=(cnt_b > 0) & (rv_m > 0.0))
    idx = np.arange(nb, dtype=np.intp)
    cols = (idx, idx / nb, (idx + 1) / nb, cnt_b.astype(int), vol_b, ami, rvol, rv_m, bv_m, j_b, rjs)
    return pd.DataFrame(dict(zip(_BK_C, cols)), columns=_BK_C)


class EfficiencyJumpMicrostructureAnalysis(Analysis):
    """Cross-platform Kalshi vs Polymarket efficiency, jump-diffusion, and order-flow microstructure."""

    def __init__(
        self,
        kalshi_trades_dir: _Dir = None,
        polymarket_trades_dir: _Dir = None,
        polymarket_markets_dir: _Dir = None,
        polymarket_blocks_dir: _Dir = None,
        horizons: Sequence[int] = DEFAULT_VR_HORIZONS,
        bucket_seconds: float | None = None,
    ):
        super().__init__("efficiency_and_jump_microstructure", "Cross-platform efficiency, jump, and microstructure")
        qt = tuple(int(q) for q in horizons)
        if not qt or any(q < 2 for q in qt) or (bucket_seconds or 0.0) < 0 or not math.isfinite(bucket_seconds or 0.0):
            raise ValueError("Invalid horizons or bucket_seconds")
        self.kalshi_trades_dir = Path(kalshi_trades_dir or _BASE / "data/kalshi/trades")
        self.polymarket_trades_dir = Path(polymarket_trades_dir or _BASE / "data/polymarket/trades")
        self.polymarket_markets_dir = Path(polymarket_markets_dir or _BASE / "data/polymarket/markets")
        self.polymarket_blocks_dir = Path(polymarket_blocks_dir or _BASE / "data/polymarket/blocks")
        self.horizons, self.bucket_seconds = qt, bucket_seconds

    def _load_kalshi(self, con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
        d = self.kalshi_trades_dir
        if not (d.exists() and any(d.glob("*.parquet"))):
            return pd.DataFrame(columns=_EMPTY)
        q = (
            "SELECT ticker AS market_id, EPOCH(CAST(created_time AS TIMESTAMPTZ)) AS ts, CAST(yes_price AS DOUBLE)/100.0 AS prob, "
            "IF(LOWER(taker_side)='yes',1.0,-1.0) AS sign, GREATEST(COALESCE(CAST(count AS DOUBLE),0.0),0.0) AS vol "
            "FROM read_parquet(?) WHERE yes_price BETWEEN 1 AND 99 ORDER BY ticker, ts"
        )
        return con.execute(q, [str(d / "*.parquet")]).df()

    def _load_polymarket(self, con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
        dirs = (self.polymarket_markets_dir, self.polymarket_trades_dir, self.polymarket_blocks_dir)
        ok = [d.exists() and any(d.glob("*.parquet")) for d in dirs]
        if not (ok[0] and ok[1]):
            return pd.DataFrame(columns=_EMPTY)
        t_rows: list[tuple[str, str, bool]] = []
        m_rows = con.execute("SELECT id, clob_token_ids FROM read_parquet(?)", [str(dirs[0] / "*.parquet")]).fetchall()
        for mid, cid in m_rows:
            try:
                toks = json.loads(cid) if isinstance(cid, str) else cid
                if toks and len(toks) == 2:
                    t_rows.extend([(str(mid), str(toks[0]), True), (str(mid), str(toks[1]), False)])
            except (json.JSONDecodeError, ValueError, TypeError):
                continue
        if not t_rows:
            return pd.DataFrame(columns=_EMPTY)
        con.register("ptok", pd.DataFrame(t_rows, columns=["market_id", "token_id", "is_t0"]))
        j_sql, ts_e, ord_s = "", "NULL::DOUBLE", "block_number"
        if ok[2]:
            bq = "CREATE TEMP TABLE pblk AS SELECT block_number, EPOCH(CAST(timestamp AS TIMESTAMPTZ)) AS ts FROM read_parquet(?)"
            con.execute(bq, [str(dirs[2] / "*.parquet")])
            j_sql, ts_e, ord_s = "INNER JOIN pblk b ON t.block_number=b.block_number", "b.ts", "ts, block_number"
        q = (
            f"WITH raw AS (SELECT tr.market_id, {ts_e} AS ts, t.block_number, tr.is_t0, "
            "CAST(IF(t.maker_asset_id='0',t.maker_amount,t.taker_amount) AS DOUBLE)/CAST(IF(t.maker_asset_id='0',t.taker_amount,t.maker_amount) AS DOUBLE) AS rp, "
            "IF((t.maker_asset_id!='0')=tr.is_t0,1.0,-1.0) AS sign, CAST(IF(t.maker_asset_id='0',t.maker_amount,t.taker_amount) AS DOUBLE)/1e6 AS vol "
            f"FROM read_parquet(?) t INNER JOIN ptok tr ON IF(t.maker_asset_id='0',t.taker_asset_id,t.maker_asset_id)=tr.token_id {j_sql} "
            "WHERE (t.maker_asset_id='0' OR t.taker_asset_id='0') AND t.taker_amount>0 AND t.maker_amount>0) SELECT market_id, ts, IF(is_t0,rp,1.0-rp) AS prob, sign, vol "
            f"FROM raw WHERE rp BETWEEN 0.01 AND 0.99 ORDER BY market_id, {ord_s}"
        )
        return con.execute(q, [str(dirs[1] / "*.parquet")]).df()

    def _analyze_platform(self, df: pd.DataFrame) -> tuple[Any, ...]:
        z = np.empty(0, dtype=np.float64)
        raw = [df[c].to_numpy() for c in _EMPTY] if not df.empty else [np.empty(0), z, z, z, z]
        mkts, ts = raw[0], _to_utc_sec(raw[1])
        prob, sign, vol = raw[2].astype(float), raw[3].astype(float), raw[4].astype(float)
        sm = (mkts[1:] == mkts[:-1]) if mkts.size >= 2 else np.empty(0, dtype=bool)
        dp_tr, v_tr, q_tr = np.diff(prob)[sm], vol[1:][sm], (sign[1:] * vol[1:])[sm]
        fin = np.isfinite(ts)
        span = float(np.nanmax(ts) - np.nanmin(ts)) if np.any(fin) else 0.0
        min_s = 2.0 * max(self.horizons) * DEFAULT_BUCKET_SECONDS
        auto_t = self.bucket_seconds is None and np.all(fin) and span >= min_s
        if np.any(fin) and (auto_t or bool(self.bucket_seconds)):
            dt = float(self.bucket_seconds) if self.bucket_seconds else DEFAULT_BUCKET_SECONDS
            r_b, m_vr, v_b, p_b = _bucket_panel(ts[fin], prob[fin], vol[fin], mkts[fin], dt)
            mode, eff_dt = ("time_bucket" if r_b.size > 0 else "none"), dt
        else:
            r_b, m_vr, v_b, p_b = dp_tr, mkts[1:][sm], v_tr, prob[1:][sm]
            mode, eff_dt = ("trade_level" if dp_tr.size > 0 else "none"), 0.0
        vp, rl = volume_clock_vpin(dp_tr, v_tr), roll_implied_spread(dp_tr)
        ms = kyle_lambda_nw(dp_tr, q_tr)
        ms["amihud_overall"] = _cf(amihud_illiquidity(np.abs(r_b), v_b))
        ms["roll_spread"], ms["roll_cov1"] = rl["spread"], rl["cov1"]
        ms["vpin_mean"], ms["vpin_std"], ms["vpin_last"] = vp["vpin_mean"], vp["vpin_std"], vp["vpin_last"]
        ms["concentration"] = volume_concentration(vol)
        vr = lo_mackinlay_variance_ratio(r_b, self.horizons, market_ids=m_vr)
        return vr, mode, eff_dt, jump_diffusion_decomposition(r_b), _bucket_micro(r_b, v_b, p_b, _N_BUCKETS), ms

    def run(self) -> AnalysisOutput:
        """Execute cross-platform efficiency, jump-diffusion, and order-flow comparison."""
        with duckdb.connect() as con:
            con.execute("SET TimeZone = 'UTC'")
            with self.progress("Loading Kalshi microstructure"):
                k_df = self._load_kalshi(con)
            with self.progress("Loading Polymarket microstructure"):
                p_df = self._load_polymarket(con)
        kr, pr = self._analyze_platform(k_df), self._analyze_platform(p_df)
        vr_df = pd.concat([kr[0].assign(platform="kalshi"), pr[0].assign(platform="polymarket")])[["platform", *_VR_C]]
        kv, pv = kr[0].set_index("horizon")["variance_ratio"], pr[0].set_index("horizon")["variance_ratio"]
        qs = sorted(set(self.horizons))
        c_rows = [{"horizon": q, "kalshi_vr": _cf(kv[q]), "polymarket_vr": _cf(pv[q]), "random_walk": 1.0} for q in qs]
        cols = {"kalshi_vr": "#10B981", "polymarket_vr": "#3B82F6", "random_walk": "#6B7280"}
        kw: dict[str, Any] = {"title": "Cross-Platform Efficiency: VR(q)", "strokeDasharrays": [None, None, "5 5"]}
        chart = line_chart(c_rows, "horizon", list(cols), xLabel="Horizon q", yLabel="VR(q)", colors=cols, **kw)
        km, pm = ({int(r.bucket_idx): r for r in b.itertuples()} for b in (kr[4], pr[4]))
        b_cmp = []
        for i in range(_N_BUCKETS):
            row: dict[str, Any] = {"bucket": f"{i * 10}-{(i + 1) * 10}%"}
            for pl, mp in (("kalshi", km), ("polymarket", pm)):
                for k in ("amihud", "rel_jump_share", "realized_vol"):
                    row[f"{pl}_{k}"] = _cf(getattr(mp[i], k)) if i in mp else None
            b_cmp.append(row)
        vr_m = {p: {"mode": r[1], "bucket_seconds": r[2]} for p, r in (("kalshi", kr), ("polymarket", pr))}
        m_in = {"variance_ratio": vr_m, "jump_decomposition": {"kalshi": kr[3], "polymarket": pr[3]}}
        m_in.update({"bucket_comparison": b_cmp, "kalshi_microstructure": kr[5], "polymarket_microstructure": pr[5]})
        fig = self._render_figure(vr_df, kr[4], pr[4])
        return AnalysisOutput(figure=fig, data=vr_df, chart=chart, metadata=_san(m_in))

    def _render_figure(self, vr_df: pd.DataFrame, k_b: pd.DataFrame, p_b: pd.DataFrame) -> Figure:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
        plotted_vr, ax2r, plotted = False, ax2.twinx(), False
        vr_s = (("kalshi", "Kalshi", "#10B981", "o-"), ("polymarket", "Polymarket", "#3B82F6", "s-"))
        for plat, lbl, col, mkr in vr_s:
            sub = vr_df[vr_df["platform"] == plat]
            if not sub.empty and sub["variance_ratio"].notna().any():
                ax1.plot(sub["horizon"], sub["variance_ratio"], mkr, color=col, lw=2, label=lbl)
                sig = sub[sub["p_value"] < 0.05]
                if not sig.empty:
                    ax1.scatter(sig["horizon"], sig["variance_ratio"], color=col, s=45, zorder=5)
                plotted_vr = True
        ax1.axhline(1.0, color="#6B7280", ls="--", lw=1.2, label="Random Walk (1.0)")
        if not plotted_vr:
            ax1.text(0.5, 0.5, "Insufficient observations", ha="center", va="center", transform=ax1.transAxes)
        ax1.set(xlabel="Horizon (q)", ylabel="Variance Ratio VR(q)", title="Lo-MacKinlay Variance Ratio")
        ax1.legend(loc="best")
        ax1.grid(True, alpha=0.3)
        specs = (("amihud", ax2, "o-", "Amihud", 0), ("rel_jump_share", ax2r, "x:", "Jump %", 1))
        for lbl, bdf, cols in (("Kalshi", k_b, ("#10B981", "#059669")), ("Polymarket", p_b, ("#3B82F6", "#1D4ED8"))):
            for col_y, ax_y, sty, sfx, ci in specs:
                s = bdf[bdf[col_y].notna()] if not bdf.empty else bdf
                if not s.empty:
                    x_m, yv = 50.0 * (s["bucket_low"] + s["bucket_high"]), 100.0 * s[col_y] if ci else s[col_y]
                    ax_y.plot(x_m, yv, sty, color=cols[ci], lw=1.8, label=f"{lbl} {sfx}")
                    plotted = True
        ax2.set(xlabel="Probability (%)", ylabel="Amihud E[|r|/v]", title="Illiquidity & Jump Share")
        ax2.grid(True, alpha=0.3)
        ax2r.set_ylabel("Relative Jump Share J/RV (%)")
        (h1, l1), (h2, l2) = ax2.get_legend_handles_labels(), ax2r.get_legend_handles_labels()
        if plotted:
            ax2.legend(h1 + h2, l1 + l2, loc="best", fontsize=8)
        else:
            ax2.text(0.5, 0.5, "No bucket returns available", ha="center", va="center", transform=ax2.transAxes)
        fig.tight_layout()
        return fig
