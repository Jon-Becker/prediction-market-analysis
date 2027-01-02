"""Cross-platform Hasbrouck VAR(p) price impact, order-sign long memory, and wallet concentration."""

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

_Dir, _Sc = Union[Path, str, None], Union[Sequence[int], None]
_BASE = Path(__file__).parent.parent.parent.parent
_ALAGS, _DSC = (1, 2, 4, 8, 16, 32, 64, 128), (8, 16, 32, 64, 128, 256, 512, 1024)
DEFAULT_ACF_LAGS, DEFAULT_DFA_SCALES = _ALAGS, _DSC
DEFAULT_VAR_HORIZON, DEFAULT_MAX_VAR_LAGS, _EMPTY = 20, 5, ["market_id", "ts", "prob", "sign", "vol"]
_VK = (
    "lags horizon n_obs aic irf cum_irf unit_irf impact_0 impact_horizon long_run_impact unit_long_run_impact "
    "perm_var transitory_var pricing_error_std perm_flow_share perm_share transitory_share spectral_radius is_stationary"
).split()
_MK = "lags acf gamma acf_r2 hurst_acf hurst_dfa dfa_r2 markov_persistence buy_vol_share net_sign_mean signed_vol_imbalance n_obs".split()
_WK = (
    "n_makers n_takers n_active_wallets maker_hhi taker_hhi wallet_top_1pct_share wallet_top_10pct_share "
    "maker_top_10pct_share taker_top_10pct_share mean_wallet_imbalance vol_weighted_wallet_imbalance "
    "maker_imbalance_mean taker_imbalance_mean two_sided_mm_share directional_whale_share"
).split()
_CK = "n_trades total_volume trade_hhi trade_top_1pct_share trade_top_10pct_share buy_vol_share signed_vol_imbalance has_wallet_data".split()
_OK = (
    "platform n_trades var_lags n_var_obs impact_0 impact_horizon long_run_impact perm_var transitory_var "
    "perm_flow_share perm_share acf_1 gamma acf_r2 hurst_acf hurst_dfa dfa_r2 markov_persistence buy_vol_share "
    "net_sign_mean signed_vol_imbalance trade_hhi trade_top_10pct_share n_makers n_takers maker_hhi taker_hhi "
    "wallet_top_1pct_share wallet_top_10pct_share self_trade_ratio mean_wallet_imbalance "
    "vol_weighted_wallet_imbalance maker_imbalance_mean taker_imbalance_mean two_sided_mm_share directional_whale_share"
).split()


def _cf(v: Any) -> float | None:
    return fv if (v is not None and math.isfinite(fv := float(v))) else None


def _dot(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.einsum("i,i->", a, b))


def _top(v: np.ndarray, f: float) -> float:
    n, tot = v.size, float(np.sum(v))
    k = max(1, int(math.ceil(f * n)))
    return float(np.sum(np.partition(v, n - k)[-k:]) / tot) if (n and tot > 0.0) else math.nan


def _san(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _san(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [_san(v) for v in (o.tolist() if isinstance(o, np.ndarray) else o)]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    return int(o) if isinstance(o, (int, np.integer)) else (_cf(o) if isinstance(o, (float, np.floating)) else o)


def _seg(mk: np.ndarray | None, n: int) -> tuple[bool, np.ndarray, np.ndarray]:
    if mk is None or n == 0 or bool(np.all(mk == mk[0])):
        return True, np.array([0], dtype=np.int64), np.array([n], dtype=np.int64)
    st = np.flatnonzero(np.r_[True, mk[1:] != mk[:-1]]).astype(np.int64)
    return False, st, np.r_[st[1:], n].astype(np.int64)


def _ll(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    m = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    if int(np.count_nonzero(m)) < 2:
        return math.nan, math.nan
    lx, ly = np.log(x[m]), np.log(y[m])
    dx, dy = lx - lx.mean(), ly - ly.mean()
    if (sxx := _dot(dx, dx)) <= 1e-30:
        return math.nan, math.nan
    sl = _dot(dx, dy) / sxx
    sst = _dot(dy, dy)
    return sl, float(min(max(1.0 - _dot(dy - sl * dx, dy - sl * dx) / sst, 0.0), 1.0)) if sst > 1e-30 else 0.0


def hasbrouck_var_impact(
    dp: Any, signed_flow: Any, *, lags: int | None = None, max_lags: int = 5, horizon: int = 20, market_ids: Any = None
) -> dict[str, Any]:
    """Hasbrouck (1991) bivariate VAR(p) price-impact IRF and permanent/transitory variance decomposition."""
    dp_a, q_a = np.ascontiguousarray(dp, dtype=np.float64), np.ascontiguousarray(signed_flow, dtype=np.float64)
    mk_raw = None if market_ids is None else np.asarray(market_ids)
    bad = dp_a.ndim != 1 or q_a.ndim != 1 or dp_a.size != q_a.size or horizon < 0 or max_lags < 1
    if bad or (lags is not None and lags < 1) or (mk_raw is not None and mk_raw.size != dp_a.size):
        raise ValueError("Invalid dp, signed_flow, lags, max_lags, horizon, or market_ids")
    nan, z = math.nan, np.full(horizon + 1, np.nan, dtype=np.float64)
    empty = dict(zip(_VK, (0, horizon, 0, nan, z.copy(), z.copy(), z.copy()) + (nan,) * 11 + (False,)))
    fin = np.isfinite(dp_a) & np.isfinite(q_a)
    dp_f, q_f, mk_f = dp_a[fin], q_a[fin], (None if mk_raw is None else mk_raw[fin])
    if dp_f.size < 4:
        return empty
    single, st, en = _seg(mk_f, dp_f.size)
    pos = None if single else (np.arange(dp_f.size, dtype=np.int64) - np.repeat(st, en - st))
    fit, cp, best = None, 0, math.inf
    for p in [int(lags)] if lags is not None else range(1, int(max_lags) + 1):
        idx = np.arange(p, dp_f.size, dtype=np.int64) if single else np.flatnonzero(pos >= p)
        if (n_e := idx.size) <= 2 * p + 2:
            continue
        x = np.column_stack([np.ones(n_e)] + [arr[idx - j] for j in range(1, p + 1) for arr in (dp_f, q_f)])
        y = np.column_stack((dp_f[idx], q_f[idx]))
        xtx = x.T @ x
        b = np.linalg.solve(xtx, x.T @ y) if np.linalg.cond(xtx) <= 1e12 else np.linalg.lstsq(x, y, rcond=None)[0]
        u = y - x @ b
        s00, s01, s11 = _dot(u[:, 0], u[:, 0]), _dot(u[:, 0], u[:, 1]), _dot(u[:, 1], u[:, 1])
        det_u, dn = s00 * s11 - s01 * s01, float(n_e - 2 * p - 1)
        if min(s00, s11, det_u / float(n_e * n_e), det_u / (dn * dn)) > 1e-30 and np.all(np.isfinite(b)):
            sig = np.array([[s00 / dn, s01 / dn], [s01 / dn, s11 / dn]], dtype=np.float64)
            aic = math.log(det_u / float(n_e * n_e)) + (8.0 * float(p)) / float(n_e)
            if lags is not None or aic < best:
                best, fit, cp = aic, (b, sig, aic, n_e), p
    if fit is None:
        return empty
    b, sig, aic, n_e = fit
    comp = np.zeros((2 * cp, 2 * cp), dtype=np.float64)
    comp[:2, :], comp[2:, : 2 * (cp - 1)] = b[1:, :].T, np.eye(2 * (cp - 1), dtype=np.float64)
    rho, u11 = float(np.max(np.abs(np.linalg.eigvals(comp)))), math.sqrt(float(sig[1, 1]))
    u01 = float(sig[0, 1]) / u11
    u00 = math.sqrt(max(float(sig[0, 0]) - u01 * u01, 0.0))
    m_sum = np.eye(2, dtype=np.float64) - b[1:, :].T.reshape(2, cp, 2).sum(axis=1)
    ok_bn = rho < 0.999 and abs(float(np.linalg.det(m_sum))) > 1e-12
    gam = np.linalg.solve(m_sum.T, np.array([1.0, 0.0])) if ok_bn else np.full(2, nan)
    c_inf, pv = (float(gam[0] * u01 + gam[1] * u11), float((gam[0] * u00) ** 2)) if ok_bn else (nan, nan)
    pv = pv + c_inf * c_inf if ok_bn else nan
    beta = np.array([1.0 - gam[0], -gam[1]]) if ok_bn else np.zeros(2)
    tv = float((beta @ sig) @ beta) if ok_bn else 0.0
    tol_g = 1e-16 * (1.0 + float(np.dot(gam, gam))) if ok_bn else 0.0
    a_m = [b[1 + 2 * j : 3 + 2 * j, :].T.copy() for j in range(cp)]
    pbuf, irf = [np.zeros((2, 2)) for _ in range(cp)], np.empty(horizon + 1, dtype=np.float64)
    pbuf[0], irf[0] = np.eye(2, dtype=np.float64), u01
    for k in range(1, (2048 if ok_bn else horizon) + 1):
        pk = sum((pbuf[(k - j) % cp] @ a_m[j - 1] for j in range(1, min(k, cp) + 1)), np.zeros((2, 2)))
        pbuf[k % cp] = pk
        if k <= horizon:
            irf[k] = float(pk[0, 0] * u01 + pk[0, 1] * u11)
        if ok_bn:
            beta = beta + pk[0]
            tv += (inc := float((beta @ sig) @ beta))
            if inc <= 1e-16 * max(tv, 1e-30) and float(np.dot(pk[0], pk[0])) <= tol_g:
                break
    cirf, tot_v = np.cumsum(irf), (pv + tv if ok_bn else nan)
    pfs = float(min(max((c_inf * c_inf) / pv, 0.0), 1.0)) if (ok_bn and pv > 1e-30) else nan
    ps_v, ts_v = (pv / tot_v, tv / tot_v) if (ok_bn and tot_v > 1e-30) else (nan, nan)
    v1 = (cp, horizon, n_e, aic, irf, cirf, irf / u11, float(irf[0]), float(cirf[-1]), c_inf)
    v2 = (c_inf / u11 if ok_bn else nan, pv, tv if ok_bn else nan, math.sqrt(max(tv, 0.0)) if ok_bn else nan)
    return dict(zip(_VK, v1 + v2 + (pfs, ps_v, ts_v, rho, rho < 0.999)))


def dfa1_hurst(signs: Any, scales: Sequence[int] = _DSC, *, market_ids: Any = None) -> dict[str, Any]:
    """Vectorized single-pass O(N) DFA-1 Hurst exponent with panel boundary isolation."""
    s_raw, sc_list = np.ascontiguousarray(signs, dtype=np.float64), sorted({int(s) for s in scales})
    mk_raw = None if market_ids is None else np.asarray(market_ids)
    if s_raw.ndim != 1 or not sc_list or min(sc_list) < 4 or (mk_raw is not None and mk_raw.size != s_raw.size):
        raise ValueError("Invalid signs, scales, or market_ids")
    s_f, mk_f = s_raw[(fin := np.isfinite(s_raw))], (None if mk_raw is None else mk_raw[fin])
    empty = {"hurst_dfa": math.nan, "dfa_r2": math.nan, "dfa_scales": [], "dfa_fluctuations": np.empty(0)}
    if s_f.size < 8:
        return empty
    _, st, en = _seg(mk_f, s_f.size)
    profs, vs, vf = [np.cumsum(s_f[a:b] - float(np.mean(s_f[a:b]))) for a, b in zip(st, en)], [], []
    for sc in sc_list:
        u, suu, rss_t, cnt = np.arange(sc, dtype=np.float64) - 0.5 * (sc - 1.0), sc * (sc * sc - 1.0) / 12.0, 0.0, 0
        for prof in profs:
            if (b := prof.size // sc) > 0:
                w = prof[: b * sc].reshape(b, sc).copy()
                w -= w.mean(axis=1, keepdims=True)
                w -= (np.einsum("ij,j->i", w, u) / suu)[:, None] * u[None, :]
                rss_t, cnt = rss_t + float(np.einsum("ij,ij->", w, w)), cnt + b * sc
        if cnt > 0 and rss_t > 0.0:
            vs.append(float(sc))
            vf.append(math.sqrt(rss_t / float(cnt)))
    if len(vs) < 2:
        return empty
    hv, r2 = _ll(np.asarray(vs, dtype=np.float64), np.asarray(vf, dtype=np.float64))
    return {"hurst_dfa": hv, "dfa_r2": r2, "dfa_scales": [int(v) for v in vs], "dfa_fluctuations": np.asarray(vf)}


def order_sign_long_memory(
    signs: Any, volumes: Any = None, *, lags: Any = _ALAGS, dfa_scales: Any = _DSC, market_ids: Any = None
) -> dict[str, Any]:
    """Lillo-Farmer (2004) / Bouchaud et al. (2004) order-sign ACF, DFA-1 Hurst, Markov persistence, and OFI."""
    s_raw, lag_list = np.ascontiguousarray(signs, dtype=np.float64), [int(lg) for lg in lags]
    v_raw = np.ones(s_raw.size) if volumes is None else np.ascontiguousarray(volumes, dtype=np.float64)
    mk_raw = None if market_ids is None else np.asarray(market_ids)
    bad = s_raw.ndim != 1 or not lag_list or min(lag_list) < 1 or v_raw.ndim != 1 or v_raw.size != s_raw.size
    if bad or (mk_raw is not None and mk_raw.size != s_raw.size):
        raise ValueError("Invalid signs, volumes, lags, or market_ids")
    fin = np.isfinite(s_raw) & np.isfinite(v_raw) & (v_raw >= 0.0)
    s_f, v_f, mk_f = s_raw[fin], v_raw[fin], (None if mk_raw is None else mk_raw[fin])
    n, acf = s_f.size, np.full(len(lag_list), np.nan, dtype=np.float64)
    if n < 2:
        return dict(zip(_MK, (lag_list, acf) + (math.nan,) * 9 + (n,)))
    single, st, en = _seg(mk_f, n)
    xc, slen = s_f - float(np.mean(s_f)), en - st
    var_s = _dot(xc, xc) / float(n)
    rid = None if single else np.repeat(np.arange(st.size, dtype=np.int64), slen)
    pos = None if single else (np.arange(n, dtype=np.int64) - np.repeat(st, slen))
    for i_l, lg in enumerate(lag_list):
        if var_s > 1e-30 and single and n > lg:
            acf[i_l] = _dot(xc[:-lg], xc[lg:]) / (float(n - lg) * var_s)
        elif var_s > 1e-30 and not single and (i0 := np.flatnonzero(pos + lg < slen[rid])).size:
            acf[i_l] = _dot(xc[i0], xc[i0 + lg]) / (float(i0.size) * var_s)
    sl, acf_r2 = _ll(np.asarray(lag_list, dtype=np.float64), acf)
    gam, tot_v = (-sl if math.isfinite(sl) else math.nan), float(np.sum(v_f))
    vp = (np.ones(n - 1, dtype=bool) if single else (rid[1:] == rid[:-1])) & (s_f[1:] != 0.0) & (s_f[:-1] != 0.0)
    dfa = dfa1_hurst(s_f, dfa_scales, market_ids=mk_f) if dfa_scales else {"hurst_dfa": math.nan, "dfa_r2": math.nan}
    mk_v = float(np.count_nonzero(vp & (s_f[1:] == s_f[:-1])) / np.count_nonzero(vp)) if np.any(vp) else math.nan
    bs_v, sv_v = (float(np.sum(v_f[s_f > 0.0]) / tot_v), _dot(s_f, v_f) / tot_v) if tot_v > 0 else (math.nan, math.nan)
    v1 = (lag_list, acf, gam, acf_r2, 1.0 - 0.5 * gam if math.isfinite(gam) else math.nan)
    return dict(zip(_MK, v1 + (dfa["hurst_dfa"], dfa["dfa_r2"], mk_v, bs_v, float(np.mean(s_f)), sv_v, n)))


def _sum_w(
    mv: np.ndarray, mb: np.ndarray, ms: np.ndarray, tv: np.ndarray, tb: np.ndarray, ts_v: np.ndarray
) -> dict[str, Any]:
    wv, wi = mv + tv, np.abs((mb + tb) - (ms + ts_v)) / (mv + tv)
    mp, tp, sm, st_s, tot_w = mv[mv > 0.0], tv[tv > 0.0], float(np.sum(mv)), float(np.sum(tv)), float(np.sum(mv + tv))
    mh = _dot(mp, mp) / (sm * sm) if sm > 0.0 else math.nan
    th = _dot(tp, tp) / (st_s * st_s) if st_s > 0.0 else math.nan
    mi = float(np.sum(np.abs(mb - ms)) / sm) if sm > 0.0 else math.nan
    ti = float(np.sum(np.abs(tb - ts_v)) / st_s) if st_s > 0.0 else math.nan
    vwi, dws = (_dot(wv, wi) / tot_w, float(np.sum(wv[wi >= 0.75]) / tot_w)) if tot_w > 0.0 else (math.nan, math.nan)
    w1 = (int(mp.size), int(tp.size), int(wv.size), mh, th, _top(wv, 0.01), _top(wv, 0.10))
    w2 = (_top(mp, 0.10), _top(tp, 0.10), float(np.mean(wi)), vwi, mi, ti, float(np.mean(wi < 0.25)), dws)
    return dict(zip(_WK, w1 + w2))


def wallet_flow_concentration(volumes: Any, signs: Any, *, maker: Any = None, taker: Any = None) -> dict[str, Any]:
    """Trade-size and Polymarket wallet-level concentration, self-trade ratio, and directional imbalance."""
    v_raw, s_raw = np.ascontiguousarray(volumes, dtype=np.float64), np.ascontiguousarray(signs, dtype=np.float64)
    if v_raw.ndim != 1 or s_raw.ndim != 1 or v_raw.size != s_raw.size:
        raise ValueError("volumes and signs must be 1D arrays of equal length")
    v, s = v_raw[(ok := np.isfinite(v_raw) & np.isfinite(s_raw) & (v_raw >= 0.0))], s_raw[ok]
    thhi = _dot(v, v) / (tot_v * tot_v) if (tot_v := float(np.sum(v)) if v.size else 0.0) > 0.0 else math.nan
    bs, svi = (float(np.sum(v[s > 0.0]) / tot_v), _dot(s, v) / tot_v) if tot_v > 0.0 else (math.nan, math.nan)
    out: dict[str, Any] = dict(zip(_CK, (v.size, tot_v, thhi, _top(v, 0.01), _top(v, 0.10), bs, svi, False)))
    if maker is None or taker is None:
        return out
    m_arr, t_arr = np.asarray(maker)[ok], np.asarray(taker)[ok]
    if m_arr.size != v.size or t_arr.size != v.size:
        raise ValueError("maker and taker must match length of volumes")
    cat = pd.concat([pd.Series(m_arr, copy=False), pd.Series(t_arr, copy=False)], ignore_index=True, copy=False)
    codes, uniq = pd.factorize(cat, sort=False, use_na_sentinel=False)
    norm = pd.Series(uniq).fillna("").astype(str).str.strip().str.lower().to_numpy()
    valid_u = ~np.isin(norm, ("", "none", "nan"))
    if not bool(np.any(valid_u)):
        return out
    lut = np.full(uniq.size, -1, dtype=np.int64)
    u_codes = pd.factorize(norm[valid_u], sort=False)[0]
    lut[valid_u], n = u_codes, v.size
    inv, uc = lut[codes], (int(u_codes.max()) + 1 if u_codes.size else 0)
    m_ok, t_ok = inv[:n] >= 0, inv[n:] >= 0
    self_m = m_ok & t_ok & (inv[:n] == inv[n:])
    sp = [(inv[:n][m_ok], v[m_ok] * (s[m_ok] < 0.0)), (inv[:n][m_ok], v[m_ok] * (s[m_ok] > 0.0))]
    sp += [(inv[n:][t_ok], v[t_ok] * (s[t_ok] > 0.0)), (inv[n:][t_ok], v[t_ok] * (s[t_ok] < 0.0))]
    mb, ms, tb, ts_v = (np.bincount(idx, weights=w, minlength=uc) for idx, w in sp)
    out.update(_sum_w(mb + ms, mb, ms, tb + ts_v, tb, ts_v))
    sr = float(np.sum(v[self_m]) / tot_v) if tot_v > 0.0 else math.nan
    out["has_wallet_data"], out["self_trade_ratio"], out["self_trade_count_ratio"] = True, sr, float(np.mean(self_m))
    return out


class OrderFlowPersistenceImpactAnalysis(Analysis):
    """Cross-platform Hasbrouck VAR(p) price impact, order-sign long memory, and wallet concentration."""

    def __init__(
        self,
        kalshi_trades_dir: _Dir = None,
        polymarket_trades_dir: _Dir = None,
        polymarket_markets_dir: _Dir = None,
        polymarket_blocks_dir: _Dir = None,
        max_lags: int = DEFAULT_MAX_VAR_LAGS,
        horizon: int = DEFAULT_VAR_HORIZON,
        acf_lags: Sequence[int] = _ALAGS,
        dfa_scales: _Sc = _DSC,
    ):
        super().__init__("order_flow_persistence_impact", "Cross-platform Hasbrouck VAR(p) impact")
        self.kalshi_trades_dir = Path(kalshi_trades_dir or _BASE / "data/kalshi/trades")
        self.polymarket_trades_dir = Path(polymarket_trades_dir or _BASE / "data/polymarket/trades")
        self.polymarket_markets_dir = Path(polymarket_markets_dir or _BASE / "data/polymarket/markets")
        self.polymarket_blocks_dir = Path(polymarket_blocks_dir or _BASE / "data/polymarket/blocks")
        self.max_lags, self.horizon, self.acf_lags = max_lags, horizon, tuple(int(lg) for lg in acf_lags)
        self.dfa_scales = None if dfa_scales is None else tuple(int(sc) for sc in dfa_scales)

    def _load_kalshi(self, con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
        if not (self.kalshi_trades_dir.exists() and any(self.kalshi_trades_dir.glob("*.parquet"))):
            return pd.DataFrame(columns=_EMPTY)
        q = "SELECT ticker market_id, EPOCH(CAST(created_time AS TIMESTAMPTZ)) ts, CAST(yes_price AS DOUBLE)/100.0 prob, IF(LOWER(taker_side)='yes',1.0,-1.0) sign, GREATEST(COALESCE(CAST(count AS DOUBLE),0.0),0.0) vol FROM read_parquet(?) WHERE yes_price BETWEEN 1 AND 99 ORDER BY 1, 2"
        return con.execute(q, [str(self.kalshi_trades_dir / "*.parquet")]).df()

    def _load_polymarket(
        self, con: duckdb.DuckDBPyConnection, include_wallets: bool = False
    ) -> tuple[pd.DataFrame, dict[str, Any] | None]:
        dirs = (self.polymarket_markets_dir, self.polymarket_trades_dir, self.polymarket_blocks_dir)
        if not all(d.exists() and any(d.glob("*.parquet")) for d in dirs[:2]):
            return pd.DataFrame(columns=_EMPTY), None
        t_rows: list[tuple[str, str, bool]] = []
        mq = "SELECT id, clob_token_ids FROM read_parquet(?)"
        for mid, cid in con.execute(mq, [str(dirs[0] / "*.parquet")]).fetchall():
            try:
                toks = json.loads(cid) if isinstance(cid, str) else cid
                if toks and len(toks) == 2:
                    t_rows += [(str(mid), str(toks[0]).strip(), True), (str(mid), str(toks[1]).strip(), False)]
            except (json.JSONDecodeError, ValueError, TypeError):
                continue
        if not t_rows:
            return pd.DataFrame(columns=_EMPTY), None
        ptok = pd.DataFrame(t_rows, columns=["market_id", "token_id", "is_t0"]).drop_duplicates("token_id")
        con.register("ptok", ptok)
        dq = "DESCRIBE SELECT * FROM read_parquet(?)"
        cols = {r[0].lower() for r in con.execute(dq, [str(dirs[1] / "*.parquet")]).fetchall()}
        has_w, has_b = ("maker" in cols and "taker" in cols), (dirs[2].exists() and any(dirs[2].glob("*.parquet")))
        m_s = "LOWER(TRIM(CAST(maker AS VARCHAR)))" if has_w else "NULL::VARCHAR"
        t_s = "LOWER(TRIM(CAST(taker AS VARCHAR)))" if has_w else "NULL::VARCHAR"
        log_c = "COALESCE(log_index, 0)" if "log_index" in cols else "0"
        ts_c = "timestamp" if "timestamp" in cols else "NULL::TIMESTAMP AS timestamp"
        ts_fb = "EPOCH(CAST(t.timestamp AS TIMESTAMPTZ))" if "timestamp" in cols else "CAST(t.block_number AS DOUBLE)"
        if has_b:
            bq = "CREATE TEMP TABLE pblk AS SELECT block_number, MIN(EPOCH(CAST(timestamp AS TIMESTAMPTZ))) ts FROM read_parquet(?) GROUP BY 1"
            con.execute(bq, [str(dirs[2] / "*.parquet")])
        j_sql = "LEFT JOIN pblk b ON t.block_number=b.block_number" if has_b else ""
        ts_e = f"COALESCE(b.ts,{ts_fb})" if has_b else ts_fb
        pq = f"CREATE TEMP TABLE _pt AS WITH r AS (SELECT block_number, {log_c} lc, {ts_c}, TRIM(CAST(maker_asset_id AS VARCHAR)) ma, TRIM(CAST(taker_asset_id AS VARCHAR)) ta, CAST(maker_amount AS DOUBLE) m_amt, CAST(taker_amount AS DOUBLE) t_amt, {m_s} maker, {t_s} taker FROM read_parquet(?)), f AS (SELECT block_number, lc, timestamp, (ma='0') m0, IF(ma='0',ta,ma) tok, IF(ma='0',m_amt,t_amt)/IF(ma='0',t_amt,m_amt) rp, IF(ma='0',m_amt,t_amt)/1e6 vol, maker, taker FROM r WHERE (ma='0' OR ta='0') AND t_amt>0 AND m_amt>0) SELECT tr.market_id, {ts_e} ts, t.block_number, t.lc, IF(tr.is_t0,t.rp,1.0-t.rp) prob, IF((NOT t.m0)=tr.is_t0,1.0,-1.0) sign, t.vol, t.maker, t.taker FROM f t INNER JOIN ptok tr ON t.tok=tr.token_id {j_sql} WHERE t.rp>0.0 AND t.rp<1.0"
        con.execute(pq, [str(dirs[1] / "*.parquet")])
        sel = "*" if include_wallets else "market_id, ts, prob, sign, vol"
        df = con.execute(f"SELECT {sel} FROM _pt ORDER BY 1, 2 NULLS LAST, 3, 4").df()
        w_res, sc_c = None, "maker=taker"
        if has_w:
            wq = f"WITH s AS (SELECT maker w, SUM(vol) mv, SUM(IF(sign<0,vol,0.0)) mb, SUM(IF(sign>0,vol,0.0)) ms, 0.0 tv, 0.0 tb, 0.0 ts_v, SUM(IF({sc_c},vol,0.0)) sv, SUM(IF({sc_c},1,0)) sc FROM _pt WHERE maker IS NOT NULL AND maker!='' GROUP BY 1 UNION ALL SELECT taker, 0.0, 0.0, 0.0, SUM(vol), SUM(IF(sign>0,vol,0.0)), SUM(IF(sign<0,vol,0.0)), 0.0, 0 FROM _pt WHERE taker IS NOT NULL AND taker!='' GROUP BY 1) SELECT SUM(mv) mv, SUM(mb) mb, SUM(ms) ms, SUM(tv) tv, SUM(tb) tb, SUM(ts_v) ts_v, SUM(sv) sv, SUM(sc) sc FROM s GROUP BY w"
            agg = con.execute(wq).df()
            if not agg.empty:
                w_res = _sum_w(*(agg[c].to_numpy(float) for c in ("mv", "mb", "ms", "tv", "tb", "ts_v")))
                tot_v = float(agg["mv"].sum())
                sr = float(agg["sv"].sum() / tot_v) if tot_v > 0 else math.nan
                scr = float(agg["sc"].sum() / len(df))
                w_res["has_wallet_data"], w_res["self_trade_ratio"], w_res["self_trade_count_ratio"] = True, sr, scr
        con.execute("DROP TABLE _pt")
        return df, w_res

    def run(self) -> AnalysisOutput:
        """Execute cross-platform Hasbrouck VAR(p), order-sign long memory, and wallet concentration analysis."""
        with duckdb.connect() as con:
            con.execute("SET TimeZone = 'UTC'")
            with self.progress("Loading Kalshi order flow"):
                k_df = self._load_kalshi(con)
            with self.progress("Loading Polymarket order flow"):
                p_df, p_wallet = self._load_polymarket(con)
        res_map, rows, wcols = {}, [], ("n_makers", "n_takers") + tuple(_OK[25:])
        for plat, df, sql_w in (("kalshi", k_df, None), ("polymarket", p_df, p_wallet)):
            if df.empty:
                vr, mr, cr = hasbrouck_var_impact([], []), order_sign_long_memory([]), wallet_flow_concentration([], [])
            else:
                mkts, prob, sign, vol = (df[c].to_numpy() for c in ("market_id", "prob", "sign", "vol"))
                prob, sign, vol = prob.astype(float), sign.astype(float), vol.astype(float)
                sm = mkts[1:] == mkts[:-1] if mkts.size >= 2 else np.empty(0, dtype=bool)
                dp_m, q_m, mk_m = np.diff(prob)[sm], (sign[1:] * vol[1:])[sm], mkts[1:][sm]
                vr = hasbrouck_var_impact(dp_m, q_m, max_lags=self.max_lags, horizon=self.horizon, market_ids=mk_m)
                mr = order_sign_long_memory(sign, vol, lags=self.acf_lags, dfa_scales=self.dfa_scales, market_ids=mkts)
                cr = {**wallet_flow_concentration(vol, sign), **(sql_w or {})}
            res_map[plat] = {"var_impact": vr, "long_memory": mr, "concentration": cr}
            acf_1 = float(mr["acf"][0]) if mr["acf"].size > 0 else math.nan
            wvals = tuple(cr.get(k, None if k in ("n_makers", "n_takers") else math.nan) for k in wcols)
            r1 = (plat, len(df), vr["lags"], vr["n_obs"], vr["impact_0"], vr["impact_horizon"], vr["long_run_impact"])
            r2 = (vr["perm_var"], vr["transitory_var"], vr["perm_flow_share"], vr["perm_share"], acf_1)
            r3 = tuple(mr[k] for k in _MK[2:-1]) + (cr["trade_hhi"], cr["trade_top_10pct_share"]) + wvals
            rows.append(r1 + r2 + r3)
        out_df = pd.DataFrame(rows, columns=_OK)
        kv, pv = res_map["kalshi"]["var_impact"], res_map["polymarket"]["var_impact"]
        kc, pc = [_cf(v) for v in kv["cum_irf"]], [_cf(v) for v in pv["cum_irf"]]
        c_rows = [{"horizon": h, "kalshi_cum_irf": kc[h], "polymarket_cum_irf": pc[h]} for h in range(self.horizon + 1)]
        cols = {"kalshi_cum_irf": "#10B981", "polymarket_cum_irf": "#3B82F6"}
        t_s, x_s, y_s = "Cross-Platform Hasbrouck Cumulative Price Impact IRF", "Horizon k", "Cum. Price Impact"
        chart = line_chart(
            c_rows, "horizon", ["kalshi_cum_irf", "polymarket_cum_irf"], title=t_s, xLabel=x_s, yLabel=y_s, colors=cols
        )
        k_lm, p_lm = res_map["kalshi"]["long_memory"], res_map["polymarket"]["long_memory"]
        ps = [("perm_flow_share", kv, pv), ("hurst_dfa", k_lm, p_lm), ("markov_persistence", k_lm, p_lm)]
        res_map["summary_diff"] = {
            f"{k}_diff": (b[k] - a[k]) if (_cf(a[k]) is not None and _cf(b[k]) is not None) else math.nan
            for k, a, b in ps
        }
        kt, pt = (kv, k_lm, res_map["kalshi"]["concentration"]), (pv, p_lm, res_map["polymarket"]["concentration"])
        return AnalysisOutput(figure=self._render_figure(kt, pt), data=out_df, chart=chart, metadata=_san(res_map))

    def _render_figure(self, k_res: tuple[dict[str, Any], ...], p_res: tuple[dict[str, Any], ...]) -> Figure:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
        ax1r, plotted_l = ax1.twinx(), False
        for lbl, (vr, mr, _), col in (("Kalshi", k_res, "#10B981"), ("Polymarket", p_res, "#3B82F6")):
            ci, acf = vr["cum_irf"], mr["acf"]
            if ci.size > 0 and np.any(np.isfinite(ci)):
                ax1.plot(np.arange(ci.size), ci, "o-", color=col, lw=2.0, ms=3.5, label=f"{lbl} Cum. IRF")
                plotted_l = True
            if acf.size > 0 and np.any(ok := np.isfinite(acf)):
                ax1r.plot(np.asarray(mr["lags"])[ok], acf[ok], "x--", color=col, lw=1.4, alpha=0.8, label=f"{lbl} ACF")
                plotted_l = True
        ax1.axhline(0.0, color="#6B7280", ls=":", lw=1.0)
        if not plotted_l:
            ax1.text(0.5, 0.5, "Insufficient observations", ha="center", va="center", transform=ax1.transAxes)
        ax1.set(xlabel="Horizon k / Lag l", ylabel="Hasbrouck Cum. Price Impact", title="Price Impact IRF & Sign ACF")
        ax1r.set_ylabel("Order-Sign Autocorrelation C(l)")
        ax1.grid(True, alpha=0.3)
        hl = [a + b for a, b in zip(ax1.get_legend_handles_labels(), ax1r.get_legend_handles_labels())]
        ax1.legend(*hl, loc="best", fontsize=8) if hl[0] else None
        (kv, km, kc), (pv, pm, pc) = k_res, p_res
        labels = ["Perm Flow\nShare", "Markov\nPersist.", "Trade\nTop-10%"]
        kv_l = [_cf(kv["perm_flow_share"]), _cf(km["markov_persistence"]), _cf(kc["trade_top_10pct_share"])]
        pv_l = [_cf(pv["perm_flow_share"]), _cf(pm["markov_persistence"]), _cf(pc["trade_top_10pct_share"])]
        if pc.get("has_wallet_data"):
            labels += ["Wallet\nTop-10%", "Maker\nImbal.", "Taker\nImbal."]
            kv_l += [None, None, None]
            pv_l += [_cf(pc.get(k)) for k in ("wallet_top_10pct_share", "maker_imbalance_mean", "taker_imbalance_mean")]
        xp, bw = np.arange(len(labels), dtype=np.float64), 0.36
        ax2.bar(xp - bw / 2, [0.0 if v is None else v for v in kv_l], width=bw, color="#10B981", label="Kalshi")
        ax2.bar(xp + bw / 2, [0.0 if v is None else v for v in pv_l], width=bw, color="#3B82F6", label="Polymarket")
        if pc.get("has_wallet_data") and _cf(pc.get("maker_hhi")) is not None:
            bx = {"boxstyle": "round", "facecolor": "white", "alpha": 0.85}
            txt = f"Poly HHI (M/T): {pc['maker_hhi']:.3f} / {pc['taker_hhi']:.3f}"
            ax2.text(0.98, 0.96, txt, ha="right", va="top", transform=ax2.transAxes, fontsize=8, bbox=bx)
        ax2.set(xticks=xp, xticklabels=labels, ylim=(0.0, 1.12), ylabel="Share / Ratio [0, 1]", title="Microstructure")
        ax2.legend(loc="upper left", fontsize=8)
        ax2.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        return fig
