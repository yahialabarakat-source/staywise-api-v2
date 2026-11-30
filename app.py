"""Staywise forecasting API.
Reads an uploaded CSV in memory, forecasts monthly demand with Holt-Winters
exponential smoothing, and returns JSON. Nothing is written to disk."""
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit
CORS(app, origins=os.environ.get("ALLOWED_ORIGIN", "*"))


class UserError(Exception):
    """A problem the user can fix. The message is shown on the website."""


@app.errorhandler(UserError)
def _user_error(e):
    return jsonify(error=str(e)), 400


@app.errorhandler(RequestEntityTooLarge)
def _too_big(e):
    return jsonify(error="The file is larger than 10 MB."), 413


@app.errorhandler(Exception)
def _crash(e):
    if isinstance(e, HTTPException):
        return e
    app.logger.exception("Unexpected error")
    return jsonify(error="The server could not finish the forecast. Check the file and the column choices."), 500


@app.get("/")
def health():
    return jsonify(status="ok")


def numbers(col):
    if not pd.api.types.is_numeric_dtype(col):  # strip currency signs, commas, spaces
        col = col.astype(str).str.replace(r"[^0-9.\-]", "", regex=True)
    return pd.to_numeric(col, errors="coerce")


def clean(df, date_col, value_col):
    dates = pd.to_datetime(df[date_col], errors="coerce", format="mixed")
    if dates.notna().mean() < 0.5:
        raise UserError(f"Most values in the column \u201c{date_col}\u201d are not dates. Choose the date column (dates like 2025-03-14 work best).")
    vals = numbers(df[value_col]) if value_col else pd.Series(1.0, index=df.index)
    ok = dates.notna() & vals.notna()
    if not ok.any():
        raise UserError("No usable rows were found. Check the date and number columns.")
    return dates[ok], vals[ok]


def monthly(dates, vals):
    s = vals.groupby(dates.dt.to_period("M")).sum()
    daily = pd.Series(dates.unique()).sort_values().diff().dt.days.median() <= 20
    dropped = None
    if daily and not dates.max().is_month_end:  # the last month is incomplete
        dropped = str(s.index[-1])
        s = s.iloc[:-1]
    if len(s) == 0:
        raise UserError("There is not enough data after removing the incomplete last month.")
    missing = pd.period_range(s.index[0], s.index[-1], freq="M").difference(s.index)
    if len(missing):
        raise UserError("These months have no rows: " + ", ".join(map(str, missing[:6])) + ". Fill the gaps or trim the file so the months are continuous.")
    return s, dropped


def fit_hw(y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mode = "mul" if (y > 0).all() else "add"
        model = ExponentialSmoothing(np.asarray(y, dtype=float), trend="add", damped_trend=True, seasonal=mode,
                                     seasonal_periods=12, initialization_method="estimated")
        # The extra "brute force" starting search is slow on a small server. Keep it only for data with empty months.
        return model.fit(use_brute=mode == "add")


def run(y, h, backtest=True):
    n = len(y)
    if n < 24:
        raise UserError(f"At least 24 months of history are needed to learn the yearly pattern. This data has {n}.")
    fit = fit_hw(y)
    fc = np.clip(fit.forecast(h), 0, None)
    sigma = float(np.std(fit.resid, ddof=1))
    k = np.arange(1, h + 1)
    half = 1.2816 * sigma * np.sqrt(k)  # approximate 80% range
    months = [str(y.index[-1] + int(i)) for i in k]
    acc = None
    if backtest and n >= 30:  # hide the last 6 months, forecast them, compare with what happened
        test = y.iloc[-6:].values
        pred = np.clip(fit_hw(y.iloc[:-6]).forecast(6), 0, None)
        naive = y.iloc[-18:-12].values  # same month one year earlier
        total = float(np.abs(test).sum()) or 1.0
        acc = {"months_tested": 6,
               "model_error_pct": round(100 * float(np.abs(pred - test).sum()) / total, 1),
               "baseline_error_pct": round(100 * float(np.abs(naive - test).sum()) / total, 1)}
    return {"history": [[str(p), round(float(v), 1)] for p, v in y.items()],
            "forecast": [[m, round(float(f), 1), round(float(max(f - b, 0)), 1), round(float(f + b), 1)]
                         for m, f, b in zip(months, fc, half)],
            "accuracy": acc}


def fill_months(dates, vals, index):
    """Monthly totals on a fixed list of months. A month with no rows counts as zero."""
    return vals.groupby(dates.dt.to_period("M")).sum().reindex(index, fill_value=0.0)


def thin_note(m):
    mean, zeros = float(m.mean()), float((m == 0).mean())
    spread = float(m.std() / mean) if mean > 0 else 0.0
    if mean < 5:
        raise UserError(f"Too few room nights to forecast (about {mean:.1f} a month).")
    if mean < 100 or zeros > 0.25 or spread > 0.8:
        return (f"Low volume or very uneven: about {mean:.0f} room nights a month, {zeros * 100:.0f}% of months with none, "
                f"and large swings between months. Treat this forecast as rough, because it can fall to zero.")
    return None


LEVELS = ("up2", "up1", "flat", "down")


def read_events(p):
    """Events arrive as JSON [{date, impact}]. Only the month and impact level are used."""
    try:
        raw, given = json.loads(p.get("events") or "[]"), json.loads(p.get("assumed") or "{}")
    except ValueError:
        raise UserError("The event settings could not be read.")
    raw = raw if isinstance(raw, list) else []
    given = given if isinstance(given, dict) else {}
    assumed = {"up2": 8.0, "up1": 4.0, "flat": 0.0, "down": -4.0}
    for k in LEVELS:
        try:
            v = float(given.get(k, assumed[k]))
            if np.isfinite(v):
                assumed[k] = min(max(v, -50.0), 100.0)
        except (TypeError, ValueError):
            pass
    events = []
    for e in raw[:500]:
        if not isinstance(e, dict) or e.get("impact") not in LEVELS:
            continue
        ts = pd.to_datetime(str(e.get("date", "")), errors="coerce", format="%Y-%m-%d")
        if pd.notna(ts):
            events.append({"month": str(ts.to_period("M")), "impact": e["impact"]})
    return events, assumed


def learn_effects(y, events, assumed):
    """Effect of one event on a month's demand, in percent, per impact level.
    Uses the user's assumption, unless the data has 3+ past months with events at that level,
    in which case it uses the median gap between actual demand and the model's fitted value."""
    eff = {k: {"pct": assumed[k], "source": "your assumption"} for k in LEVELS}
    past = {e["month"] for e in events} & set(y.index.astype(str))
    if not past:
        return eff
    fitted = np.asarray(fit_hw(y).fittedvalues, dtype=float)
    ratio = pd.Series(np.asarray(y, dtype=float) / np.where(fitted > 0, fitted, np.nan) - 1, index=y.index.astype(str))
    for k in ("up2", "up1", "down"):
        vals = ratio.reindex(sorted({e["month"] for e in events if e["impact"] == k} & past)).dropna()
        if len(vals) >= 3:
            eff[k] = {"pct": round(float(np.clip(vals.median(), -0.5, 0.5)) * 100, 1),
                      "source": f"learned from {len(vals)} past months with events"}
    return eff


def adjust(entry, events, eff):
    """Forecast for a month = baseline x (1 + sum of the percentages of that month's events)."""
    for key in ("demand", "revenue"):
        s = entry[key]
        if s is None:
            continue
        s["baseline"] = [r[1] for r in s["forecast"]]
        s["effect_pct"] = []
        for r in s["forecast"]:
            pct = sum(eff[e["impact"]]["pct"] for e in events if e["month"] == r[0])
            pct = min(max(pct, -50.0), 50.0)  # many stacked events cannot move one month by more than 50%
            r[1:] = [round(v * max(1 + pct / 100, 0), 1) for v in r[1:]]
            s["effect_pct"].append(round(pct, 1))


@app.post("/api/forecast")
def api_forecast():
    t0 = time.time()
    f, p = request.files.get("file"), request.form
    if f is None:
        raise UserError("No file was received.")
    try:
        df = pd.read_csv(f.stream, sep=None, engine="python", encoding="utf-8-sig")
    except Exception:
        raise UserError("The file could not be read as a CSV.")
    dcol, vcol, rcol, tcol, bcol = (p.get(k, "") for k in ("date_col", "value_col", "revenue_col", "type_col", "board_col"))
    h = min(max(p.get("horizon", type=int, default=6), 1), 12)
    if not dcol:
        raise UserError("Choose the date column.")
    events, assumed = read_events(p)
    for c in (dcol, vcol, rcol, tcol, bcol):
        if c and c not in df.columns:
            raise UserError(f"The column \u201c{c}\u201d was not found in the file.")

    def series_for(sub, index=None):
        d, v = clean(sub, dcol, vcol)
        if index is None:
            m, dropped = monthly(d, v)
            thin = None
        else:  # board types: months with no rows count as zero, on the same months as the total
            m, dropped = fill_months(d, v, index), None
            thin = thin_note(m)
        out = {"demand": run(m, h, index is None), "revenue": None, "thin": thin}
        if rcol:
            d2, v2 = clean(sub, dcol, rcol)
            out["revenue"] = run(monthly(d2, v2)[0] if index is None else fill_months(d2, v2, index), h, index is None)
        return out, dropped, len(d), m

    total, dropped, used, ym = series_for(df)
    series, skipped = {"All": total}, {}
    if tcol:
        key = df[tcol].astype(str).str.strip()
        for name in key.value_counts().index[:8]:
            if time.time() - t0 > 200:
                skipped[name] = "Skipped to keep the server from timing out. Try again, or forecast fewer breakdowns."
                continue
            try:
                series[name] = series_for(df[key == name])[0]
            except UserError as e:
                skipped[name] = str(e)
    boards, skipped_boards = {}, {}
    if bcol:
        key = df[bcol].astype(str).str.strip()
        for name in [n for n in key.value_counts().index if n not in ("", "nan")][:6]:
            if time.time() - t0 > 200:
                skipped_boards[name] = "Skipped to keep the server from timing out. Try again, or forecast fewer breakdowns."
                continue
            try:
                boards[name] = series_for(df[key == name], ym.index)[0]
            except UserError as e:
                skipped_boards[name] = str(e)
            except Exception:
                skipped_boards[name] = "The model could not be fitted on this board type."
    eff = learn_effects(ym, events, assumed)
    for entry in list(series.values()) + list(boards.values()):
        adjust(entry, events, eff)
    fc_months = {r[0] for r in total["demand"]["forecast"]}
    applied = sum(e["month"] in fc_months for e in events)
    hist = total["demand"]["history"]
    meta = {"months": len(hist), "start": hist[0][0], "end": hist[-1][0], "rows_total": len(df),
            "rows_used": used, "dropped_partial_month": dropped, "horizon": h}
    return jsonify(meta=meta, series=series, skipped=skipped, boards=boards, skipped_boards=skipped_boards,
                   effects=eff, events_applied=applied)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
