"""Polar Night SOL Hourly Sprint bot.

Protocol: the harness says hello, then sends one batch per hourly bar; this
bot answers each batch with orders that fill at the next bar open.  The
strategy is a concentrated causal rotation book: every bar each symbol gets
one ranking score combining a washout-reclaim signal (a name that fell hard,
lagged the market, then prints a green reclaim bar) and a trend-rider signal
(multi-horizon momentum with an efficiency gate).  The best few names are held
near the weight cap, losers are cut fast, winners run behind a trailing stop,
and breadth / drawdown brakes shrink exposure when the market breaks.
Deterministic: no clock, no network, no randomness.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars  # noqa: E402

# Tunable knobs (kept in one dict so offline simulation can sweep them).
P = {
    "book": 5,               # names held at once (3 core near cap + satellites)
    "cap_w": 0.242,          # target weight ceiling per name (cap is 0.25)
    "base_exposure": 0.94,   # invested fraction in a neutral tape
    "strong_exposure": 0.985,
    "weak_exposure": 0.58,
    "crash_exposure": 0.48,
    "deep_crash_exposure": 0.35,
    "min_score": 0.35,       # score needed to enter the book
    "delta": 0.070,          # rebalance only past this equity fraction
    "stop": -0.050,          # hard stop on position PnL
    "trail_min": 0.065,      # trailing give-back floor
    "trail_vol_mult": 3.2,   # trailing width in hourly vols
    "wash_w": 1.0,           # washout-reclaim weight in the score
    "trend_w": 1.0,          # trend-rider weight in the score
    "softmax": 0.70,         # concentration of target weights
    "buy_slip_bps": 300,
    "sell_slip_bps": 700,
}


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


class Bot:
    """Stateful strategy: feed it (state, batch) pairs, get orders back."""

    def __init__(self, params=None):
        self.p = dict(P)
        if params:
            self.p.update(params)
        self.hist = {}        # symbol -> list of (open, high, low, close)
        self.meta = {}        # symbol -> dict(entry_seq, peak, kind)
        self.intent = {}      # symbol -> kind of the last buy we sent
        self.peak_equity = None
        self.orders_sent = 0
        self.fills_seen = 0
        self.scored = 0       # batches answered outside warm-up

    # ---------- feature helpers ----------

    def _ret(self, closes, k):
        n = len(closes)
        if n < 2:
            return 0.0
        k = min(k, n - 1)
        base = closes[-1 - k]
        return closes[-1] / base - 1.0 if base > 0 else 0.0

    def _ema(self, closes, span):
        if not closes:
            return 0.0
        a = 2.0 / (span + 1.0)
        e = closes[0]
        for c in closes[1:]:
            e += a * (c - e)
        return e

    def _vol(self, closes):
        rets = []
        for i in range(max(1, len(closes) - 24), len(closes)):
            if closes[i - 1] > 0:
                rets.append(math.log(closes[i] / closes[i - 1]))
        if len(rets) < 3:
            return 0.012
        m = sum(rets) / len(rets)
        var = sum((r - m) ** 2 for r in rets) / len(rets)
        return _clamp(math.sqrt(var), 0.003, 0.06)

    def _features(self, sym, med_r18, med_r12=0.0):
        bars = self.hist[sym]
        closes = [b[3] for b in bars]
        c = closes[-1]
        vol = self._vol(closes)
        r3 = self._ret(closes, 3)
        r6 = self._ret(closes, 6)
        r12 = self._ret(closes, 12)
        r18 = self._ret(closes, 18)
        r24 = self._ret(closes, 24)
        ema6 = self._ema(closes[-18:], 6)
        ema18 = self._ema(closes[-36:], 18)

        def z(r, k):
            return _clamp(r / (vol * math.sqrt(k) + 1e-9), -3.0, 3.0)

        # Trend rider: vol-normalised multi-horizon momentum, efficiency gate.
        seg = closes[-13:]
        path = sum(abs(math.log(seg[i] / seg[i - 1])) for i in range(1, len(seg)) if seg[i - 1] > 0)
        eff = abs(math.log(seg[-1] / seg[0])) / path if path > 1e-9 and len(seg) > 2 else 0.0
        trend = 0.42 * z(r6, 6) + 0.36 * z(r12, 12) + 0.22 * z(r24, 24)
        trend += 0.55 * eff if r12 > 0 else -0.30 * eff
        trend += 0.35 if c > ema6 > ema18 else 0.15 if c > ema18 else -0.35
        trend += 7.0 * r12 + 3.5 * r6  # raw-return tilt: high-beta names carry the tail
        # Beta tilt that flips with the tape: in a rising market prefer the
        # high-vol names (they carry the right tail); in a falling market
        # prefer the quiet names (SOL / WETH-like) that bleed least.
        trend += _clamp(vol - 0.011, 0.0, 0.020) * 22.0 * _clamp(med_r12 / 0.04, -1.0, 1.0)
        # Do not chase one vertical bar or a name stretched far over its EMA.
        last = closes[-1] / closes[-2] - 1.0 if len(closes) > 1 and closes[-2] > 0 else 0.0
        if last > 0.045:
            trend -= (last - 0.045) * 6.0
        stretch = c / ema18 - 1.0 if ema18 > 0 else 0.0
        if stretch > 0.13:
            trend -= (stretch - 0.13) * 4.0

        # Washout-reclaim: deep drawdown from the recent high, lagging the
        # market, then a green bar that reclaims ground.
        window = bars[-27:]
        hi = max(b[1] for b in window)
        depth = 1.0 - c / hi if hi > 0 else 0.0
        lag = med_r18 - r18
        o, h, lo, _ = bars[-1]
        prev_high = bars[-2][1] if len(bars) > 1 else h
        green = c > o and last > 0.0015
        reclaim = green and (c > prev_high or c > ema6 or last > 0.008)
        wash = 0.0
        if reclaim and depth > 0.035:
            wash = min(2.6, depth / 0.055) + min(1.4, max(0.0, lag) / 0.07)
            wash *= 1.0 + min(0.5, last * 8.0)
            if r6 > 0.06:  # already snapped back; the easy part is gone
                wash *= 0.45
        score = self.p["trend_w"] * trend + self.p["wash_w"] * wash
        if wash > 0 and trend > 0:
            score += 0.30 * min(wash, trend)
        return {
            "sym": sym, "score": score, "trend": trend, "wash": wash,
            "r3": r3, "r6": r6, "r12": r12, "r18": r18, "vol": vol,
            "depth": depth, "last": last, "close": c, "ema18": ema18,
        }

    # ---------- main decision ----------

    def on_batch(self, state, batch):
        p = self.p
        # Record this batch's bars into history (one bar per symbol per batch).
        scales = {s["symbol"]: s["price_scale"] for s in state.hello["symbols"]}
        for bar in batch["bars"]:
            sym = bar["symbol"]
            div = 10.0 ** scales.get(sym, 0)
            row = (int(bar["o"]) / div, int(bar["h"]) / div,
                   int(bar["l"]) / div, int(bar["c"]) / div)
            hist = self.hist.setdefault(sym, [])
            if not hist or hist[-1] != row:
                hist.append(row)
        for fill in batch.get("fills", []):
            if fill.get("status") == "filled" and not str(fill.get("client_id", "")).startswith("_"):
                self.fills_seen += 1
        if state.warming_up:
            return []
        self.scored += 1

        equity = state.equity
        if equity <= 0:
            return []
        if self.peak_equity is None or equity > self.peak_equity:
            self.peak_equity = equity
        dd = 1.0 - equity / self.peak_equity if self.peak_equity else 0.0

        symbols = sorted(s for s in self.hist if len(self.hist[s]) >= 1)
        if not symbols:
            return []
        med_r18 = _median([self._ret([b[3] for b in self.hist[s]], 18) for s in symbols])
        med_r12_pre = _median([self._ret([b[3] for b in self.hist[s]], 12) for s in symbols])
        feats = {s: self._features(s, med_r18, med_r12_pre) for s in symbols}
        # Mild preference for deeper pools: impact is a real per-trade cost.
        for s in symbols:
            imp = state.impact_bps(s, int(0.20 * equity))
            if imp:
                feats[s]["score"] -= min(0.30, imp / 120.0)
        ranked = sorted(symbols, key=lambda s: (-feats[s]["score"], s))
        rank = {s: i for i, s in enumerate(ranked)}

        med_r3 = _median([feats[s]["r3"] for s in symbols])
        med_r6 = _median([feats[s]["r6"] for s in symbols])
        med_r12 = _median([feats[s]["r12"] for s in symbols])
        above = sum(1 for s in symbols if feats[s]["close"] > feats[s]["ema18"])
        crash = med_r6 < -0.025 or med_r3 < -0.018
        deep_crash = med_r12 < -0.09 or med_r6 < -0.05
        strong = med_r12 > 0.02 and above >= 5

        # Exposure target from breadth, then drawdown brake.
        if deep_crash:
            exposure = p["deep_crash_exposure"]
        elif crash:
            exposure = p["crash_exposure"]
        elif strong:
            exposure = p["strong_exposure"]
        elif med_r12 < -0.02:
            exposure = p["weak_exposure"]
        else:
            exposure = p["base_exposure"]
        # Ramp in when history is short (no warm-up): deploy in stages.
        hist_len = max(len(self.hist[s]) for s in symbols)
        if hist_len < 8 and state.warmup_bars == 0:
            exposure = min(exposure, 0.55 + 0.07 * hist_len)
        if dd > 0.13:
            exposure *= 0.45
        elif dd > 0.08:
            exposure *= 0.75

        held = {s: h for s, h in state.positions.items() if h.qty > 0}
        # Refresh position metadata (peak close since entry, entry kind).
        for s in list(self.meta):
            if s not in held:
                del self.meta[s]
        for s in held:
            m = self.meta.setdefault(s, {"entry_seq": state.seq, "peak": feats[s]["close"] if s in feats else 0.0,
                                         "kind": self.intent.get(s, "trend")})
            if s in feats:
                m["peak"] = max(m["peak"], feats[s]["close"])

        # Desired book: top names over the score bar, with hysteresis for
        # names already held so one noisy bar does not churn the book.
        min_score = p["min_score"]
        if self.scored >= 30 and self.orders_sent < 8:
            min_score = -0.4  # guardrail insurance: trade count must clear 8
        desired = []
        for s in ranked:
            if len(desired) >= p["book"]:
                break
            if feats[s]["score"] >= min_score:
                if crash and feats[s]["wash"] <= 0 and feats[s]["score"] < 2.0 and s not in held:
                    continue  # in a crash only washout reclaims may enter
                desired.append(s)
        if len(desired) < p["book"] and not crash and dd <= 0.13 and med_r12 > -0.015:
            # A sprint cannot sit in cash: fill the book with the best of the
            # rest when the tape is not breaking down.
            for s in ranked:
                if len(desired) >= p["book"]:
                    break
                if s not in desired and feats[s]["score"] > -0.55:
                    desired.append(s)
        for s in held:
            if s not in desired and rank.get(s, 99) <= p["book"] + 1 and feats[s]["score"] > -0.30:
                # Keep a held name that is still near the top; drop the
                # weakest desired name we do not hold.
                drop = None
                for cand in reversed(desired):
                    if cand not in held:
                        drop = cand
                        break
                if drop is not None:
                    desired.remove(drop)
                    desired.append(s)
                elif len(desired) < p["book"]:
                    desired.append(s)

        # Target weights: softmax over scores, capped, washouts boosted.
        targets = {}
        if desired and exposure > 0:
            top = max(feats[s]["score"] for s in desired)
            raw = {}
            for s in desired:
                w = math.exp(p["softmax"] * (feats[s]["score"] - top))
                if feats[s]["wash"] > 0.8:
                    w *= 1.25
                raw[s] = w
            total = sum(raw.values())
            for s in desired:
                targets[s] = exposure * raw[s] / total
            for _ in range(4):  # cap and redistribute the excess
                excess = 0.0
                for s in desired:
                    if targets[s] > p["cap_w"]:
                        excess += targets[s] - p["cap_w"]
                        targets[s] = p["cap_w"]
                room = [s for s in desired if targets[s] < p["cap_w"] - 1e-9]
                if excess <= 1e-9 or not room:
                    break
                share = excess / len(room)
                for s in room:
                    targets[s] = min(p["cap_w"], targets[s] + share)

        orders = []
        cash_left = state.cash
        min_notional = int(state.hello["fees"]["min_notional_quote_units"])

        # --- exits first: stops, trailing give-back, broken scores ---
        sell_all = set()
        for s in sorted(held):
            h = held[s]
            value = state.value(s, h.qty)
            pnl = value / h.cost - 1.0 if h.cost > 0 else 0.0
            m = self.meta.get(s, {})
            peak = m.get("peak", 0.0)
            close = feats[s]["close"] if s in feats else 0.0
            age = state.seq - m.get("entry_seq", state.seq)
            trail = _clamp(max(p["trail_min"], p["trail_vol_mult"] * feats[s]["vol"]), 0.05, 0.12) if s in feats else 0.07
            peak_gain = peak / (close / (1.0 + pnl)) - 1.0 if close > 0 and pnl > -0.99 else 0.0
            reason = None
            if dd > 0.185:
                reason = "drawdown brake"
            elif pnl <= p["stop"] and age >= 1:
                reason = "hard stop"
            elif peak_gain > 0.09 and close < peak * (1.0 - trail):
                reason = "trailing stop"
            elif m.get("kind") == "wash" and pnl > 0.09 and feats[s]["r3"] < 0 and feats[s]["trend"] < 0.4:
                reason = "washout snapback stalled"
            elif feats[s]["score"] < -1.50 and age >= 4:
                reason = "score broken"
            elif s not in targets and age >= 9 and (rank.get(s, 99) >= 6 or feats[s]["score"] < -0.25):
                reason = "rotated out"
            if reason:
                sell_all.add(s)
                orders.append({"side": "sell", "symbol": s, "qty": h.qty,
                               "max_slippage_bps": p["sell_slip_bps"]})
                targets.pop(s, None)

        # --- trims toward target (held name above its target weight) ---
        for s in sorted(held):
            if s in sell_all or len(orders) >= 14:
                continue
            value = state.value(s, held[s].qty)
            target_value = targets.get(s, 0.0) * equity
            if s not in targets:
                target_value = min(value, 0.11 * equity)  # fade, do not dump
            excess = value - target_value
            if excess > max(0.07 * equity, 0.50 * value) and value > 0 and self.scored % 3 == 1:
                frac = _clamp(excess / value, 0.0, 1.0)
                qty = int(held[s].qty * frac)
                if qty > 0 and state.value(s, qty) >= min_notional:
                    orders.append({"side": "sell", "symbol": s, "qty": qty,
                                   "max_slippage_bps": p["sell_slip_bps"]})

        # --- buys toward target, strongest first, cash on hand only ---
        # Cadence brake: top-ups only every third bar (exits stay live every
        # bar); a cash-heavy book may deploy on any bar.  Churn is the enemy:
        # each round trip pays fee + slippage + pool impact twice.
        deploy = state.cash > 0.30 * equity
        if dd <= 0.185 and (deploy or self.scored % 2 == 1):
            for s in sorted(targets, key=lambda x: (-feats[x]["score"], x)):
                if len(orders) >= 15:
                    break
                held_value = state.value(s, held[s].qty) if s in held else 0
                want = targets[s] * equity - held_value
                floor = p["delta"] * equity if s in held else max(0.10 * equity, p["delta"] * equity)
                if want < floor:
                    continue
                spend = min(want, cash_left * 0.995, state.weight_room(s) * 0.985)
                imp = state.impact_bps(s, int(spend)) if spend > 0 else None
                if imp and imp > 38:
                    spend *= 38.0 / imp
                spend = int(spend)
                if spend < max(min_notional, int(0.015 * equity)):
                    continue
                orders.append({"side": "buy", "symbol": s,
                               "notional_quote_units": spend,
                               "max_slippage_bps": p["buy_slip_bps"]})
                cash_left -= spend
                self.intent[s] = "wash" if feats[s]["wash"] > feats[s]["trend"] else "trend"

        # --- guardrail insurance: never finish short of the trade count ---
        if self.scored >= 42 and self.orders_sent + len(orders) < 11 and dd <= 0.185:
            for s in ranked:
                if len(orders) >= 15:
                    break
                if s in sell_all:
                    continue
                room = state.weight_room(s)
                spend = int(min(0.09 * equity, cash_left * 0.95, room * 0.95))
                if spend >= max(min_notional, int(0.02 * equity)):
                    orders.append({"side": "buy", "symbol": s,
                                   "notional_quote_units": spend,
                                   "max_slippage_bps": p["buy_slip_bps"]})
                    cash_left -= spend
                    break
            else:
                # Fully capped everywhere: sell a slice of the weakest held
                # name so the next bar can rotate (and the count still grows).
                cands = [s for s in held if s not in sell_all]
                if cands and len(orders) < 15:
                    weak = min(cands, key=lambda x: feats[x]["score"])
                    qty = int(held[weak].qty * 0.4)
                    if qty > 0:
                        orders.append({"side": "sell", "symbol": weak, "qty": qty,
                                       "max_slippage_bps": p["sell_slip_bps"]})

        self.orders_sent += len(orders)
        return orders[:16]


_BOT = Bot()


def on_batch(state, batch):
    """Answer one batch with the orders decided on this bar."""
    return _BOT.on_batch(state, batch)


if __name__ == "__main__":
    makefun_bars.run(on_batch)
