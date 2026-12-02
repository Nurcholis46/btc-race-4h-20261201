"""BTC scalp-race bot for make.fun btc-race-4h-20261201-1000 (bars-replay/v1).

Strategy, in one paragraph: hold a core long position in tranches to capture
drift (on 1-minute bars with ~25 bps round-trip costs, churn destroys value;
only sustained exposure earns), protect it with wide tail stops that do not
whipsaw (hard stop, trailing stop from the peak close, and a time-based exit
for a position still underwater late in its life), take a partial profit on
strength and refill the tranche, and keep the filled-trade count on pace for
the race guardrail (>= 20 filled trades in 240 bars) with small trim/rebuy
refreshes and dip scalps while flat. Every decision uses only bars seen so
far in this run; there is no randomness, no clock, no network, no file I/O.

Runs as: python3 -P -s /bot/main.py  (PYTHONHASHSEED=0), Python stdlib only.
The wire protocol is spoken by the vendored kit shim (vendor/makefun_bars.py).

Determinism: every order is a pure function of the hello message and the bars
seen so far in this run, computed in IEEE-754 double precision in a fixed
operation order. Two executions on the same window therefore produce
byte-identical action logs, which the grader requires. Order client ids are
sequential (t1, t2, ...) so fills can be matched back to decisions without
any clock or randomness.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

# ---------------------------------------------------------------- parameters
# Sizes are in whole USDC; converted to quote units from hello at start.
TRANCHE_USDC = 190          # one core tranche
TRANCHES_UP = 5             # tranche cap while price >= regime EMA (max ~950 USDC)
TRANCHES_DN = 3             # tranche cap while price < regime EMA (risk-scaled)
MAX_EXPOSURE_BPS = 9000     # never target more than 90% of equity in the position
TRANCHE_GAP = 6             # bars between scheduled tranche adds
DIP_ADD_BPS = 10            # add a tranche early if close is this far under avg entry
KNIFE_BARS = 10             # falling-knife filter lookback
KNIFE_BPS = -40             # skip buys if the last KNIFE_BARS return is at/below this

HARD_SL_BPS = 150           # exit all if position is this far under its cost
TRAIL_BPS = 180             # exit all if close falls this far under the peak close (after profit)
LOSER_AGE = 170             # time-based exit: age in bars ...
LOSER_BPS = 70              # ... while still this far underwater -> exit all
PARTIAL_TP_BPS = 120        # sell PARTIAL_TP_FRAC once when this far over cost
PARTIAL_TP_FRAC_NUM = 40    # 40/100 of the position
PARTIAL_TP_FRAC_DEN = 100

REGIME_SPAN = 60            # regime EMA span (bars)
FAST_SPAN = 12              # fast EMA span, used to time pacing trims into strength
REENTRY_SLOPE_BARS = 20     # re-entry after a stop needs the regime EMA not falling over this span

# Pacing budget: the guardrail counts FILLED trades, not orders sent, so the
# bot tracks fills reported back in each batch and spends its remaining
# budget only when the projected count at bar 240 would fall short. The
# target sits above the guardrail minimum so a few rejections (max_slippage,
# no_bar) cannot drop the window under 20 fills.
PACE_TARGET = 26            # filled trades to reach by bar 240 (guardrail needs 20; buffer for rejections)
PACE_SIZE_USDC = 105        # trim/rebuy refresh size (just over the 100 USDC minimum)
PACE_MIN_GAP = 8            # minimum bars between fills before pacing acts in the first 240 bars
LATE_MIN = 20               # after bar 240: keep at least this many fills in the trailing 240 bars
LATE_GAP = 24               # ... acting only after this many bars without a fill
REBUY_MAX_BPS = 8           # rebuy a trim only if close is at most this far over the trim close ...
REBUY_WAIT = 4              # ... or after waiting this many bars
TRIM_WAIT = 10              # a due trim waits at most this many bars for strength

SCALP_SIZE_USDC = 105       # flat-regime pacing scalp size
SCALP_TP_BPS = 20
SCALP_SL_BPS = 20
SCALP_HOLD = 6              # bars; scalps always time-exit

SLIP_BUY = 100              # max_slippage_bps per order kind
SLIP_REBUY = 100
SLIP_TRIM = 150
SLIP_TP = 150
SLIP_EXIT = 300             # exits must fill: widest tolerance
SLIP_SCALP_BUY = 80
SLIP_SCALP_SELL = 250


class Ema:
    """Exponential moving average seeded with the simple mean of its first span."""

    def __init__(self, span):
        self.span = span
        self.k = 2.0 / (span + 1)
        self.buf = []
        self.value = None

    def push(self, x):
        if self.value is None:
            self.buf.append(x)
            if len(self.buf) == self.span:
                self.value = sum(self.buf) / self.span
                self.buf = []
            return self.value
        self.value += self.k * (x - self.value)
        return self.value


class Bot:
    def __init__(self):
        self.symbol = None
        self.min_notional = 0
        self.usdc = 1  # quote units per USDC, set from hello
        self.closes = []
        self.ema_fast = Ema(FAST_SPAN)
        self.ema_regime = Ema(REGIME_SPAN)
        self.regime_hist = []
        self.down_streak = 0
        # fill bookkeeping (counted from batch fills, never assumed)
        self.fills_count = 0
        self.fills_log = []  # scored bar index j at which each fill was reported
        self.last_fill_j = -1000
        self.order_seq = 0
        self.order_kind = {}  # client_id -> kind, for fill bookkeeping
        # position bookkeeping
        self.mode = "flat"  # flat | core | scalp
        self.tranches_filled = 0
        self.last_buy_sent_j = -1000
        self.first_fill_j = -1
        self.peak_close = 0.0
        self.tp_done = False
        self.want_flat = False
        self.stopped = False
        self.rebuy_pending = False
        self.trim_close = 0.0
        self.trim_j = -1
        self.trim_due_j = -1
        self.scalp_entry_j = -1
        self.held_before = False

    # ------------------------------------------------------------ utilities
    def units(self, usdc):
        return usdc * self.usdc

    def next_id(self, kind):
        self.order_seq += 1
        cid = "t%d" % self.order_seq
        self.order_kind[cid] = kind
        return cid

    def buy_order(self, notional, slip, kind):
        return {
            "side": "buy",
            "symbol": self.symbol,
            "notional_quote_units": notional,
            "max_slippage_bps": slip,
            "client_id": self.next_id(kind),
        }

    def sell_order(self, qty, slip, kind):
        return {
            "side": "sell",
            "symbol": self.symbol,
            "qty": qty,
            "max_slippage_bps": slip,
            "client_id": self.next_id(kind),
        }

    def knife(self, close):
        if len(self.closes) <= KNIFE_BARS:
            return False
        return (close / self.closes[-1 - KNIFE_BARS] - 1.0) * 10000.0 <= KNIFE_BPS

    def reentry_ok(self, close, regime_value):
        if regime_value is None or len(self.regime_hist) <= REENTRY_SLOPE_BARS:
            return False
        then = self.regime_hist[-1 - REENTRY_SLOPE_BARS]
        if then is None:
            return False
        return close > regime_value and regime_value >= then

    def pace_needed(self, j):
        gap = j - self.last_fill_j
        if j < 240:
            expected = PACE_TARGET * (j + 1) / 240.0
            return gap >= PACE_MIN_GAP and self.fills_count < expected - 2
        trailing = 0
        for t in self.fills_log:
            if t > j - 240:
                trailing += 1
        return trailing < LATE_MIN and gap >= LATE_GAP

    def reset_position_bookkeeping(self):
        self.tranches_filled = 0
        self.first_fill_j = -1
        self.peak_close = 0.0
        self.tp_done = False
        self.want_flat = False
        self.rebuy_pending = False
        self.trim_due_j = -1
        self.scalp_entry_j = -1

    # ------------------------------------------------------------ fill intake
    def intake_fills(self, batch, j):
        for fill in batch.get("fills", []):
            if fill.get("status") != "filled":
                continue
            cid = fill.get("client_id", "")
            if cid.startswith("_"):
                continue  # the replay's own end-of-window flatten is not our trade
            self.fills_count += 1
            self.fills_log.append(j)
            self.last_fill_j = j
            kind = self.order_kind.pop(cid, "")
            if kind == "core_buy":
                self.tranches_filled += 1
            elif kind == "trim_sell":
                self.rebuy_pending = True
            elif kind == "tp_sell":
                self.tp_done = True
                if self.tranches_filled > 2:
                    self.tranches_filled -= 2
                elif self.tranches_filled > 1:
                    self.tranches_filled = 1

    # ------------------------------------------------------------ main logic
    def on_batch(self, state, batch):
        if self.symbol is None:
            self.symbol = state.hello["symbols"][0]["symbol"]
            self.min_notional = int(state.hello["fees"]["min_notional_quote_units"])
            self.usdc = 10 ** int(state.hello["capital"]["quote_scale"])
        j = state.seq - state.warmup_bars

        bar = None
        for b in batch.get("bars", []):
            if b.get("symbol") == self.symbol:
                bar = b
                break
        close_raw = state.close(self.symbol)
        if bar is not None and close_raw is not None:
            close = float(close_raw)
            self.closes.append(close)
            fast_value = self.ema_fast.push(close)
            regime_value = self.ema_regime.push(close)
            self.regime_hist.append(regime_value)
            if len(self.closes) >= 2:
                if close < self.closes[-2]:
                    self.down_streak += 1
                else:
                    self.down_streak = 0
        else:
            close = float(close_raw) if close_raw is not None else 0.0
            fast_value = self.ema_fast.value
            regime_value = self.ema_regime.value

        self.intake_fills(batch, j)

        if state.warming_up or close_raw is None:
            return []

        holding = state.positions.get(self.symbol)
        qty = holding.qty if holding else 0
        cost = holding.cost if holding else 0
        pos_value = state.value(self.symbol, qty) if qty > 0 else 0

        if qty > 0:
            self.held_before = True
            if self.first_fill_j < 0:
                self.first_fill_j = j
            if close > self.peak_close:
                self.peak_close = close
        elif self.held_before:
            # Position just went flat: clear per-position bookkeeping.
            self.held_before = False
            was_want_flat = self.want_flat
            self.reset_position_bookkeeping()
            if was_want_flat:
                self.stopped = True
            if self.mode != "flat":
                self.mode = "flat"

        # ---------------------------------------------------- scalp position
        if qty > 0 and self.mode == "scalp":
            pnl_bps = (pos_value * 10000 // cost - 10000) if cost > 0 else 0
            held = j - self.scalp_entry_j
            if pnl_bps >= SCALP_TP_BPS or pnl_bps <= -SCALP_SL_BPS or held >= SCALP_HOLD:
                return [self.sell_order(qty, SLIP_SCALP_SELL, "scalp_sell")]
            return []

        # ---------------------------------------------------- core position
        if qty > 0:
            if self.mode != "core":
                self.mode = "core"
            pnl_bps = (pos_value * 10000 // cost - 10000) if cost > 0 else 0
            age = j - self.first_fill_j if self.first_fill_j >= 0 else 0
            if not self.want_flat:
                if pnl_bps <= -HARD_SL_BPS:
                    self.want_flat = True
                elif self.peak_close > 0 and cost > 0 and pos_value > cost and \
                        (close / self.peak_close - 1.0) * 10000.0 <= -TRAIL_BPS:
                    self.want_flat = True
                elif age >= LOSER_AGE and pnl_bps <= -LOSER_BPS:
                    self.want_flat = True
            if self.want_flat:
                return [self.sell_order(qty, SLIP_EXIT, "exit_sell")]

            if bar is None:
                return []

            # Partial take-profit, once per position; tranches refill afterwards.
            if not self.tp_done and pnl_bps >= PARTIAL_TP_BPS:
                sell_qty = qty * PARTIAL_TP_FRAC_NUM // PARTIAL_TP_FRAC_DEN
                if sell_qty > 0 and state.value(self.symbol, sell_qty) >= self.min_notional:
                    return [self.sell_order(sell_qty, SLIP_TP, "tp_sell")]

            # Rebuy a pacing trim, only if the price has not run away from the trim.
            if self.rebuy_pending:
                waited = j - self.trim_j
                if state.cash >= self.min_notional and not self.knife(close) and (
                    close <= self.trim_close * (1.0 + REBUY_MAX_BPS / 10000.0) or waited >= REBUY_WAIT
                ):
                    self.rebuy_pending = False
                    spend = min(self.units(PACE_SIZE_USDC), state.cash, state.weight_room(self.symbol))
                    if spend >= self.min_notional:
                        self.last_buy_sent_j = j
                        return [self.buy_order(spend, SLIP_REBUY, "rebuy")]
                return []

            # Add tranches: on a dip under average entry, or on schedule.
            cap = TRANCHES_UP if (regime_value is None or close >= regime_value) else TRANCHES_DN
            dip = cost > 0 and pnl_bps <= -DIP_ADD_BPS
            if self.tranches_filled < cap and not self.knife(close) and (
                (dip and j - self.last_buy_sent_j >= 3) or j - self.last_buy_sent_j >= TRANCHE_GAP
            ):
                room = state.equity * MAX_EXPOSURE_BPS // 10000 - pos_value
                spend = min(self.units(TRANCHE_USDC), room, state.cash, state.weight_room(self.symbol))
                if spend >= self.min_notional:
                    self.last_buy_sent_j = j
                    return [self.buy_order(spend, SLIP_BUY, "core_buy")]

            # Pacing trim: sell a small slice into strength, rebuy it back shortly after.
            if self.pace_needed(j) and pos_value >= self.units(PACE_SIZE_USDC) + self.min_notional + self.units(5):
                if self.trim_due_j < 0:
                    self.trim_due_j = j + TRIM_WAIT
                strong = fast_value is None or close >= fast_value
                if strong or j >= self.trim_due_j:
                    sell_qty = qty * self.units(PACE_SIZE_USDC) // pos_value
                    if sell_qty > 0 and state.value(self.symbol, sell_qty) >= self.min_notional:
                        self.trim_close = close
                        self.trim_j = j
                        self.trim_due_j = -1
                        return [self.sell_order(sell_qty, SLIP_TRIM, "trim_sell")]
            return []

        # ---------------------------------------------------- flat
        if bar is None:
            return []
        if not self.stopped:
            if not self.knife(close):
                spend = min(self.units(TRANCHE_USDC), state.cash, state.weight_room(self.symbol))
                if spend >= self.min_notional:
                    self.mode = "core"
                    self.last_buy_sent_j = j
                    return [self.buy_order(spend, SLIP_BUY, "core_buy")]
            return []
        if self.reentry_ok(close, regime_value) and not self.knife(close):
            spend = min(self.units(TRANCHE_USDC), state.cash, state.weight_room(self.symbol))
            if spend >= self.min_notional:
                self.mode = "core"
                self.stopped = False
                self.last_buy_sent_j = j
                return [self.buy_order(spend, SLIP_BUY, "core_buy")]
            return []
        if self.pace_needed(j) and state.cash >= self.units(SCALP_SIZE_USDC):
            if self.down_streak >= 2 or j - self.last_fill_j >= PACE_MIN_GAP + 10:
                self.mode = "scalp"
                self.scalp_entry_j = j + 1
                return [self.buy_order(self.units(SCALP_SIZE_USDC), SLIP_SCALP_BUY, "scalp_buy")]
        return []


bot = Bot()


def on_batch(state, batch):
    return bot.on_batch(state, batch)


if __name__ == "__main__":
    makefun_bars.run(on_batch)
