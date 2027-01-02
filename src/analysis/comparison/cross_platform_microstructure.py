"""Cross-platform Hayashi-Yoshida (2005) lead-lag and calibration microstructure comparison."""

from __future__ import annotations

import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Union

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.common.analysis import Analysis, AnalysisOutput
from src.common.interfaces.chart import UnitType, line_chart

_Dir = Union[Path, str, None]
_BASE = Path(__file__).parent.parent.parent.parent
_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")
_PL = (-300.0, -120.0, -60.0, -30.0, -10.0, -5.0, -2.0, -1.0)
DEFAULT_LAGS_SECONDS: tuple[float, ...] = _PL + (0.0,) + tuple(-x for x in reversed(_PL))
_TILE, _PAR_MIN, _WORKERS = 32_768, 50_000, 7
_CAL_KEYS = (
    "trade_count total_volume brier_score log_loss ece miscalibration "
    "vol_weighted_brier vol_weighted_log_loss vol_weighted_ece vol_weighted_miscalibration"
).split()
_CAL_SQL = (
    "WITH c AS (SELECT *, LEAST(GREATEST(prob, ?), 1.0 - ?) AS pc FROM {t}) "
    "SELECT LEAST(CAST(FLOOR(prob * ?) AS INTEGER), ? - 1) AS bucket_idx, COUNT(*) AS trade_count, "
    "SUM(vol) AS total_volume, AVG(prob) AS implied_prob, AVG(won) AS win_rate, "
    "AVG(POWER(prob - won, 2)) AS brier_score, AVG(-(won*LN(pc)+(1.0-won)*LN(1.0-pc))) AS log_loss, "
    "SUM(vol*prob)/NULLIF(SUM(vol),0.0) AS vol_implied_prob, SUM(vol*won)/NULLIF(SUM(vol),0.0) AS vol_win_rate, "
    "SUM(vol*POWER(prob-won,2))/NULLIF(SUM(vol),0.0) AS vol_weighted_brier, "
    "SUM(vol*(-(won*LN(pc)+(1.0-won)*LN(1.0-pc))))/NULLIF(SUM(vol),0.0) AS vol_weighted_log_loss FROM c GROUP BY 1 ORDER BY 1"
)


def _pq(d: Path) -> str | None:
    return str(d / "*.parquet") if d.exists() and any(d.glob("*.parquet")) else None


def _to_utc_sec(values: Any) -> np.ndarray:
    arr = np.asarray(values)
    if np.issubdtype(arr.dtype, np.number):
        return arr.astype(np.float64, copy=False)
    if pd.api.types.is_datetime64_any_dtype(arr.dtype):
        dt = pd.DatetimeIndex(arr)
        dt = dt.tz_localize("UTC") if dt.tz is None else dt.tz_convert("UTC")
        return (dt - _EPOCH).total_seconds().to_numpy(dtype=np.float64)
    out = np.empty(len(values))
    for i, v in enumerate(values):
        if isinstance(v, (int, float, np.number)):
            out[i] = float(v)
        elif isinstance(v, (pd.Timestamp, datetime, str)):
            t = pd.Timestamp(v)
            t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
            out[i] = (t - _EPOCH).total_seconds()
        else:
            out[i] = np.nan
    return out


def _clean(t: Any, x: Any) -> tuple[np.ndarray, np.ndarray]:
    ta, xa = _to_utc_sec(t), np.asarray(x, dtype=np.float64)
    m = np.isfinite(ta) & np.isfinite(xa)
    ta, xa = ta[m], xa[m]
    if ta.size < 2:
        return np.empty(0), np.empty(0)
    if not np.all(ta[1:] > ta[:-1]):
        idx = np.argsort(ta, kind="mergesort")
        ta, xa = ta[idx], xa[idx]
        if not np.all(ta[1:] > ta[:-1]):
            ut, first, cnt = np.unique(ta, return_index=True, return_counts=True)
            if not np.all(cnt == 1):
                return np.ascontiguousarray(ut), np.ascontiguousarray(np.add.reduceat(xa, first) / cnt)
    return np.ascontiguousarray(ta), np.ascontiguousarray(xa)


def _hy_covs(tx: np.ndarray, vx: np.ndarray, ty: np.ndarray, vy: np.ndarray, lags: np.ndarray) -> np.ndarray:
    n, m = tx.size, ty.size
    if n < 2 or m < 2 or lags.size == 0:
        return np.full(lags.shape, np.nan)
    order, swapped = np.argsort(lags), n > m
    sl = np.ascontiguousarray(lags[order], dtype=np.float64)
    if swapped:
        tx, vx, ty, vy, sl, n, m = ty, vy, tx, vx, np.ascontiguousarray(-sl[::-1]), m, n
    dx, p = np.ascontiguousarray(vx[1:] - vx[:-1]), np.concatenate(([0.0], np.cumsum(vy[1:] - vy[:-1])))
    bn = min(n - 1, _TILE)

    def _eval(sub: np.ndarray) -> np.ndarray:
        out_s, fin_l = np.zeros(sub.size), sub[np.isfinite(sub)]
        if fin_l.size == 0:
            return np.full(sub.size, np.nan)
        lmin, lmax = float(fin_l[0]), float(fin_l[-1])
        tsh, db, rb, lb = np.empty(bn + 1), np.empty(bn), np.empty(bn, dtype=np.intp), np.empty(bn, dtype=np.intp)
        for c0 in range(0, n - 1, _TILE):
            c1 = min(c0 + _TILE, n - 1)
            cn, txc, dxc = c1 - c0, tx[c0 : c1 + 1], dx[c0:c1]
            lo, hi = int(np.searchsorted(ty, txc[0] + lmin, "right")), int(np.searchsorted(ty, txc[-1] + lmax, "left"))
            if lo >= m or hi <= 0:
                continue
            slo, shi = max(lo - 1, 0), min(hi + 1, m)
            tys, ps, sm1 = ty[slo:shi], p[slo:shi], shi - slo - 1
            tsc, rc, lc, dc = tsh[: cn + 1], rb[:cn], lb[:cn], db[:cn]
            for k, lv in enumerate(sub):
                lvf = float(lv)
                if not np.isfinite(lvf):
                    out_s[k] = np.nan
                    continue
                np.add(txc, lvf, out=tsc)
                ic = np.searchsorted(tys, tsc, "left")
                ar = ic[:-1]
                np.minimum(ic[1:], sm1, out=rc)
                np.subtract(ar, 1, out=lc)
                lc += tys[np.minimum(ar, sm1)] == tsc[:-1]
                np.maximum(lc, 0, out=lc)
                np.subtract(ps[rc], ps[lc], out=dc)
                out_s[k] += float(np.einsum("i,i->", dxc, dc))
        return out_s

    if sl.size <= 2 or n < _PAR_MIN:
        os_ = _eval(sl)
    else:
        ch = [c for c in np.array_split(sl, min(_WORKERS, sl.size)) if c.size > 0]
        with ThreadPoolExecutor(max_workers=len(ch)) as ex:
            os_ = np.concatenate(list(ex.map(_eval, ch)))
    out = np.empty_like(os_)
    out[order] = os_[::-1] if swapped else os_
    return out


def _locf(tx: np.ndarray, vx: np.ndarray, ty: np.ndarray, vy: np.ndarray, step: float, lag: float) -> float:
    t0, t1 = max(float(tx[0]), float(ty[0]) + lag), min(float(tx[-1]), float(ty[-1]) + lag)
    if tx.size < 2 or ty.size < 2 or step <= 0.0 or not (np.isfinite(step) and np.isfinite(lag)) or t1 <= t0 + step:
        return float("nan")
    g = np.arange(t0, t1, step)
    dx, dy = np.diff(vx[np.searchsorted(tx, g, "right") - 1]), np.diff(vy[np.searchsorted(ty, g - lag, "right") - 1])
    den = float(np.sqrt(np.einsum("i,i->", dx, dx) * np.einsum("i,i->", dy, dy)))
    return float(np.einsum("i,i->", dx, dy) / den) if den > 0.0 and np.isfinite(den) else float("nan")


def _nanmean_cols(rows: list[Any]) -> np.ndarray:
    a = np.asarray(rows, dtype=np.float64)
    cnt = np.sum(np.isfinite(a), axis=0)
    return np.divide(np.nansum(a, axis=0), cnt, out=np.full(a.shape[1], np.nan), where=cnt > 0)


def hayashi_yoshida_covariance(t_x: Any, x: Any, t_y: Any, y: Any, lag: float | timedelta = 0.0) -> float:
    """Hayashi-Yoshida (2005) asynchronous covariance at lag (positive = X leads Y)."""
    ls = lag.total_seconds() if isinstance(lag, timedelta) else float(lag)
    return float(_hy_covs(*_clean(t_x, x), *_clean(t_y, y), np.array([ls]))[0]) if np.isfinite(ls) else float("nan")


def locf_grid_correlation(t_x: Any, x: Any, t_y: Any, y: Any, grid_step: float, lag: float = 0.0) -> float:
    """Previous-tick (LOCF) regular-grid Pearson correlation at the given step and lag."""
    return _locf(*_clean(t_x, x), *_clean(t_y, y), grid_step, lag)


def _hy_curve(
    pairs: Sequence[tuple[np.ndarray, ...]], lags: Sequence[float | timedelta], step_ov: float | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = np.array([v.total_seconds() if isinstance(v, timedelta) else float(v) for v in lags])
    z0 = np.flatnonzero(np.isclose(raw, 0.0, atol=1e-12))
    la, idx0 = (raw, int(z0[0])) if z0.size else (np.append(raw, 0.0), raw.size)
    valid = [p for p in pairs if p[0].size >= 2 and p[2].size >= 2]
    out: dict[str, Any] = dict.fromkeys(
        ("optimal_lag", "peak_corr", "zero_lag_corr", "locf_zero_lag_corr", "epps_attenuation")
    )
    out.update(grid_step=step_ov, n_x=int(sum(p[0].size for p in pairs)), n_y=int(sum(p[2].size for p in pairs)))
    if not valid or raw.size == 0:
        return pd.DataFrame(columns=["lag", "hy_cov", "hy_corr", "locf_corr"]), out
    med = min(float(np.median(np.diff(valid[0][0]))), float(np.median(np.diff(valid[0][2]))))
    step = step_ov if step_ov is not None else max(med, 1e-6)
    cov_a = _nanmean_cols([_hy_covs(tx, vx, ty, vy, la) for tx, vx, ty, vy in valid])
    loc_a = _nanmean_cols([[_locf(tx, vx, ty, vy, step, float(lg)) for lg in la] for tx, vx, ty, vy in valid])
    vxm = float(np.mean([np.einsum("i,i->", np.diff(vx), np.diff(vx)) for _, vx, _, _ in valid]))
    vym = float(np.mean([np.einsum("i,i->", np.diff(vy), np.diff(vy)) for _, _, _, vy in valid]))
    den = float(np.sqrt(vxm * vym))
    cor_a = cov_a / den if den > 0.0 and np.isfinite(den) else np.full_like(cov_a, np.nan)
    sl = slice(None) if z0.size else slice(None, -1)
    covs, corrs, locs = cov_a[sl], cor_a[sl], loc_a[sl]
    zh = float(cor_a[idx0]) if np.isfinite(cor_a[idx0]) else None
    zl = float(loc_a[idx0]) if np.isfinite(loc_a[idx0]) else None
    fin = np.isfinite(corrs)
    best = int(np.flatnonzero(fin)[int(np.argmax(corrs[fin]))]) if np.any(fin) else None
    out["optimal_lag"] = float(la[sl][best]) if best is not None else None
    out["peak_corr"] = float(corrs[best]) if best is not None else None
    out["zero_lag_corr"], out["locf_zero_lag_corr"], out["grid_step"] = zh, zl, float(step)
    out["epps_attenuation"] = (zh - zl) if (zh is not None and zl is not None) else None
    return pd.DataFrame({"lag": la[sl], "hy_cov": covs, "hy_corr": corrs, "locf_corr": locs}), out


def hayashi_yoshida_lead_lag(
    t_x: Any,
    x: Any,
    t_y: Any,
    y: Any,
    lags: Sequence[float | timedelta] = DEFAULT_LAGS_SECONDS,
    *,
    locf_grid_step: float | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Estimate HY lead-lag correlation curve vs LOCF baseline (positive lag = X leads Y)."""
    return _hy_curve([(*_clean(t_x, x), *_clean(t_y, y))], lags, locf_grid_step)


def compute_calibration_metrics(bdf: pd.DataFrame) -> dict[str, float | int | None]:
    """Aggregate exact overall Brier, Log-Loss, ECE, and Miscalibration from bucket statistics."""
    res: dict[str, Any] = {**dict.fromkeys(_CAL_KEYS), "trade_count": 0, "total_volume": 0.0}
    if bdf.empty or float(bdf["trade_count"].sum()) <= 0.0:
        return res
    nt, vt = float(bdf["trade_count"].sum()), float(bdf["total_volume"].sum())
    vw = ("total_volume", "vol_implied_prob", "vol_win_rate", "vol_weighted_brier", "vol_weighted_log_loss")
    for pfx, wc, pc, yc, bc, lc in (
        ("", "trade_count", "implied_prob", "win_rate", "brier_score", "log_loss"),
        ("vol_weighted_", *vw),
    ):
        if pfx and (vt <= 0.0 or pc not in bdf.columns):
            continue
        w, mis = bdf[wc].to_numpy(dtype=np.float64), (bdf[yc] - bdf[pc]).to_numpy(dtype=np.float64)
        res["total_volume" if pfx else "trade_count"] = vt if pfx else int(round(nt))
        res["vol_weighted_brier" if pfx else "brier_score"] = float(np.average(bdf[bc], weights=w))
        res["vol_weighted_log_loss" if pfx else "log_loss"] = float(np.average(bdf[lc], weights=w))
        res[f"{pfx}ece"] = float(np.average(np.abs(mis), weights=w))
        res[f"{pfx}miscalibration"] = float(np.average(mis, weights=w))
    return res


class CrossPlatformMicrostructureAnalysis(Analysis):
    """Cross-platform Kalshi vs Polymarket calibration and Hayashi-Yoshida lead-lag microstructure."""

    def __init__(
        self,
        kalshi_trades_dir: _Dir = None,
        kalshi_markets_dir: _Dir = None,
        polymarket_trades_dir: _Dir = None,
        polymarket_markets_dir: _Dir = None,
        polymarket_blocks_dir: _Dir = None,
        market_pairs: dict[str, str] | Sequence[tuple[str, str]] | None = None,
        lags: Sequence[float | timedelta] | None = None,
        n_buckets: int = 10,
        prob_clip: float = 1e-6,
        locf_grid_step: float | None = None,
    ):
        super().__init__("cross_platform_microstructure", "Cross-platform HY lead-lag and calibration comparison")
        if n_buckets < 1 or not (0.0 < prob_clip < 0.5):
            raise ValueError("n_buckets must be >= 1 and prob_clip must be in (0, 0.5)")
        self.kalshi_trades_dir = Path(kalshi_trades_dir or _BASE / "data/kalshi/trades")
        self.kalshi_markets_dir = Path(kalshi_markets_dir or _BASE / "data/kalshi/markets")
        self.polymarket_trades_dir = Path(polymarket_trades_dir or _BASE / "data/polymarket/trades")
        self.polymarket_markets_dir = Path(polymarket_markets_dir or _BASE / "data/polymarket/markets")
        self.polymarket_blocks_dir = Path(polymarket_blocks_dir or _BASE / "data/polymarket/blocks")
        self.market_pairs = list(market_pairs.items()) if isinstance(market_pairs, dict) else list(market_pairs or [])
        self.lags = tuple(lags) if lags is not None else DEFAULT_LAGS_SECONDS
        self.n_buckets, self.prob_clip, self.locf_grid_step = int(n_buckets), float(prob_clip), locf_grid_step

    def _finish_table(
        self,
        con: duckdb.DuckDBPyConnection,
        tbl: str,
        col: str,
        ids: Sequence[str] | None,
        has_ts: bool,
        pcol: str = "prob",
        cond: str = "",
    ) -> tuple[Any, ...]:
        bdf = con.execute(_CAL_SQL.format(t=tbl), [self.prob_clip, self.prob_clip, self.n_buckets, self.n_buckets]).df()
        pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if ids and has_ts:
            con.register(f"{tbl}_f", pd.DataFrame({col: list(ids)}))
            t_and = f" AND t.{cond}" if cond else ""
            q = f"SELECT t.{col}, t.ts, SUM(t.{pcol}*t.vol)/NULLIF(SUM(t.vol),0.0) AS p FROM {tbl} t INNER JOIN {tbl}_f f ON t.{col}=f.{col} WHERE t.ts IS NOT NULL AND t.{pcol} IS NOT NULL{t_and} GROUP BY 1,2 ORDER BY 1,2"
            rows = con.execute(q).fetchnumpy()
            pairs = {k: (rows["ts"][m], rows["p"][m]) for k in ids if np.any(m := rows[col] == k)}
        if not has_ts:
            return bdf, pairs, (np.empty(0), np.empty(0))
        a_and = f" AND {cond}" if cond else ""
        agg_q = f"SELECT ts, SUM({pcol}*vol)/NULLIF(SUM(vol),0.0) AS p FROM {tbl} WHERE ts IS NOT NULL AND {pcol} IS NOT NULL{a_and} GROUP BY 1 ORDER BY 1"
        agg = con.execute(agg_q).fetchnumpy()
        return bdf, pairs, (agg["ts"], agg["p"])

    def _load_kalshi(self, con: duckdb.DuckDBPyConnection, tickers: Sequence[str] | None) -> tuple[Any, ...]:
        mg, tg = _pq(self.kalshi_markets_dir), _pq(self.kalshi_trades_dir)
        if not (mg and tg):
            return pd.DataFrame(), {}, (np.empty(0), np.empty(0))
        con.execute(
            "CREATE TEMP TABLE km AS SELECT ticker, LOWER(result) AS r FROM read_parquet(?) WHERE LOWER(status)='finalized' AND LOWER(r) IN ('yes','no')",
            [mg],
        )
        con.execute(
            "CREATE TEMP TABLE kp AS WITH r AS (SELECT t.ticker, EPOCH(CAST(t.created_time AS TIMESTAMP)) AS ts, s.side, IF(s.side=0,IF(LOWER(t.taker_side)='yes',t.yes_price,t.no_price),IF(LOWER(t.taker_side)='yes',t.no_price,t.yes_price)) AS price, CAST((LOWER(t.taker_side)=m.r)=(s.side=0) AS DOUBLE) AS won, GREATEST(COALESCE(CAST(t.count AS DOUBLE),1.0),0.0) AS vol FROM read_parquet(?) t INNER JOIN km m ON t.ticker=m.ticker CROSS JOIN (VALUES (0),(1)) s(side)) SELECT ticker, ts, side, CAST(price AS DOUBLE)/100.0 AS prob, won, vol FROM r WHERE price BETWEEN 1 AND 99",
            [tg],
        )
        return self._finish_table(con, "kp", "ticker", tickers, True, "prob", "side=0")

    def _load_polymarket(self, con: duckdb.DuckDBPyConnection, mids: Sequence[str] | None) -> tuple[Any, ...]:
        mg, tg, bg = _pq(self.polymarket_markets_dir), _pq(self.polymarket_trades_dir), _pq(self.polymarket_blocks_dir)
        if not (mg and tg):
            return pd.DataFrame(), {}, (np.empty(0), np.empty(0))
        t_rows: list[tuple[str, str, bool, bool]] = []
        for mid, tj, pj in con.execute(
            "SELECT id, clob_token_ids, outcome_prices FROM read_parquet(?) WHERE closed=true", [mg]
        ).fetchall():
            try:
                pr = (json.loads(pj) if isinstance(pj, str) else pj) if pj else None
                p0, p1 = (float(pr[0]), float(pr[1])) if (pr and len(pr) == 2) else (0.5, 0.5)
                win = 0 if (p0 > 0.99 and p1 < 0.01) else (1 if (p0 < 0.01 and p1 > 0.99) else None)
                toks = (json.loads(tj) if isinstance(tj, str) else tj) if tj else None
                if win is not None and toks and len(toks) == 2:
                    t_rows.extend([(str(mid), str(toks[0]), win == 0, True), (str(mid), str(toks[1]), win == 1, False)])
            except (json.JSONDecodeError, ValueError, TypeError):
                continue
        if not t_rows:
            return pd.DataFrame(), {}, (np.empty(0), np.empty(0))
        con.register("ptr", pd.DataFrame(t_rows, columns=["market_id", "token_id", "won", "is_t0"]))
        if bg:
            con.execute(
                "CREATE TEMP TABLE pb AS SELECT block_number, EPOCH(CAST(CAST(timestamp AS TIMESTAMPTZ) AS TIMESTAMP)) AS ts FROM read_parquet(?)",
                [bg],
            )
        bj, tse = ("INNER JOIN pb b ON t.block_number=b.block_number", "b.ts") if bg else ("", "NULL::DOUBLE")
        con.execute(
            f"CREATE TEMP TABLE pp AS SELECT market_id, ts, IF(side=0,rp,1.0-rp) AS prob, IF(side=0,IF(is_t0,rp,1.0-rp),NULL) AS t0_prob, won, vol FROM (SELECT tr.market_id, {tse} AS ts, s.side, tr.is_t0, CAST(IF(t.maker_asset_id='0',t.maker_amount,t.taker_amount) AS DOUBLE)/CAST(IF(t.maker_asset_id='0',t.taker_amount,t.maker_amount) AS DOUBLE) AS rp, CAST((tr.won=(s.side=0)) AS DOUBLE) AS won, CAST(IF(t.maker_asset_id='0',t.maker_amount,t.taker_amount) AS DOUBLE)/1e6 AS vol FROM read_parquet(?) t INNER JOIN ptr tr ON IF(t.maker_asset_id='0',t.taker_asset_id,t.maker_asset_id)=tr.token_id {bj} CROSS JOIN (VALUES (0),(1)) s(side) WHERE t.taker_amount>0 AND t.maker_amount>0) WHERE rp BETWEEN 0.01 AND 0.99",
            [tg],
        )
        return self._finish_table(con, "pp", "market_id", mids, bool(bg), "t0_prob")

    def run(self) -> AnalysisOutput:
        """Execute single-scan calibration and asynchronous Hayashi-Yoshida lead-lag comparison."""
        with duckdb.connect() as con:
            con.execute("SET TimeZone = 'UTC'")
            with self.progress("Loading Kalshi microstructure"):
                k_b, k_p, k_agg = self._load_kalshi(con, [tk for tk, _ in self.market_pairs] or None)
            with self.progress("Loading Polymarket microstructure"):
                p_b, p_p, p_agg = self._load_polymarket(con, [mid for _, mid in self.market_pairs] or None)

        matched = [
            (tk, mid, *_clean(*k_p[tk]), *_clean(*p_p[mid]))
            for tk, mid in self.market_pairs
            if tk in k_p and mid in p_p
        ]
        if matched:
            ll_df, ll_sum = _hy_curve([(a, b, c, d) for _, _, a, b, c, d in matched], self.lags, self.locf_grid_step)
            pair_sums = {
                f"{tk}::{mid}": _hy_curve([(a, b, c, d)], self.lags, self.locf_grid_step)[1]
                for tk, mid, a, b, c, d in matched
            }
            ll_sum["mode"] = "paired"
        else:
            ll_df, ll_sum = _hy_curve([(*_clean(*k_agg), *_clean(*p_agg))], self.lags, self.locf_grid_step)
            pair_sums, ll_sum["mode"] = {}, "aggregate"

        k_cal, p_cal = compute_calibration_metrics(k_b), compute_calibration_metrics(p_b)
        k_map = {int(r["bucket_idx"]): r for _, r in k_b.iterrows()} if not k_b.empty else {}
        p_map = {int(r["bucket_idx"]): r for _, r in p_b.iterrows()} if not p_b.empty else {}
        keys = ("implied_prob", "win_rate", "brier_score", "log_loss", "trade_count")
        cal_rows = []
        for i in sorted(set(k_map) | set(p_map)):
            row: dict[str, Any] = {"bucket_low": i / self.n_buckets, "bucket_high": (i + 1) / self.n_buckets}
            for pfx, r in (("kalshi", k_map.get(i)), ("polymarket", p_map.get(i))):
                for k in keys:
                    dst = "trades" if k == "trade_count" else k
                    val = None if r is None else (int(r[k]) if dst == "trades" else float(r[k]))
                    row[f"{pfx}_{dst}"] = 0 if (r is None and dst == "trades") else val
            cal_rows.append(row)

        fig = self._render_figure(ll_df, k_b, p_b, {"kalshi": k_cal, "polymarket": p_cal}, ll_sum)
        cdf = ll_df.replace([np.inf, -np.inf], np.nan)

        def _f(v: Any) -> float | None:
            return None if pd.isna(v) else float(v)

        c_data = [
            {"lag": float(r.lag), "hy_corr": _f(r.hy_corr), "locf_corr": _f(r.locf_corr)} for r in cdf.itertuples()
        ]
        chart = line_chart(
            c_data,
            "lag",
            ["hy_corr", "locf_corr"],
            title="Cross-Platform Lead-Lag (HY vs LOCF)",
            strokeDasharrays=[None, "5 5"],
            yUnit=UnitType.NUMBER,
            xLabel="Lag (s)",
            yLabel="Correlation",
        )
        meta = {
            "lead_lag": ll_sum,
            "pair_lead_lag": pair_sums,
            "calibration": {"kalshi": k_cal, "polymarket": p_cal},
            "calibration_comparison": cal_rows,
        }
        return AnalysisOutput(figure=fig, data=ll_df, chart=chart, metadata=meta)

    def _render_figure(
        self, ll_df: pd.DataFrame, k_b: pd.DataFrame, p_b: pd.DataFrame, cal_d: dict[str, Any], sum_d: dict[str, Any]
    ) -> Figure:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
        if not ll_df.empty and ll_df["hy_corr"].notna().any():
            ax1.plot(ll_df["lag"], ll_df["hy_corr"], "o-", lw=2, label="Hayashi-Yoshida")
            if ll_df["locf_corr"].notna().any():
                ax1.plot(ll_df["lag"], ll_df["locf_corr"], "--", lw=1.5, label="LOCF Grid")
            if sum_d.get("optimal_lag") is not None:
                ax1.axvline(sum_d["optimal_lag"], color="#D65F5F", ls=":", label=f"Opt={sum_d['optimal_lag']:.1f}s")
            ax1.legend(loc="best")
        else:
            ax1.text(0.5, 0.5, "Insufficient overlapping events", ha="center", va="center", transform=ax1.transAxes)
        ax1.axhline(0.0, color="#9CA3AF", lw=0.8)
        ax1.set(xlabel="Lag (s; positive = Kalshi leads)", ylabel="Correlation", title="Asynchronous Lead-Lag")
        ax1.grid(True, alpha=0.3)

        plotted = False
        for lbl, bdf, mkr in (("Kalshi", k_b, "o-"), ("Polymarket", p_b, "s-")):
            b_cal = cal_d[lbl.lower()].get("brier_score")
            if not bdf.empty and b_cal is not None:
                ax2.plot(100.0 * bdf["implied_prob"], 100.0 * bdf["win_rate"], mkr, lw=2, label=f"{lbl} ({b_cal:.4f})")
                plotted = True
        if plotted:
            ax2.plot([0, 100], [0, 100], "--", color="#6B7280", lw=1.2, label="Perfect Calibration")
            ax2.legend(loc="upper left")
        else:
            ax2.text(0.5, 0.5, "No resolved trades available", ha="center", va="center", transform=ax2.transAxes)
        ax2.set(
            xlabel="Implied Probability (%)",
            ylabel="Actual Win Rate (%)",
            title="Calibration",
            xlim=(0, 100),
            ylim=(0, 100),
        )
        ax2.grid(True, alpha=0.3)
        fig.tight_layout()
        return fig
