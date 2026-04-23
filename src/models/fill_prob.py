"""
src/models/fill_prob.py

Monte Carlo-based fill probability model for limit orders.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ---------------------------------------------------------------------------
# Supporting types
# ---------------------------------------------------------------------------

class OrderSide(str, Enum):
    BID = "bid"
    ASK = "ask"


@dataclass
class OrderBookLevel:
    price: float
    quantity: int  # total resting quantity at this level


@dataclass
class OrderBookState:
    """Minimal order-book snapshot consumed by FillProbabilityModel."""

    bids: list[OrderBookLevel] = field(default_factory=list)   # descending price
    asks: list[OrderBookLevel] = field(default_factory=list)   # ascending price

    # Arrival rates (orders/second) — calibrated externally.
    bid_arrival_rate: float = 10.0   # aggressive sell orders that hit bids
    ask_arrival_rate: float = 10.0   # aggressive buy  orders that lift asks

    # Per-second probability that any single resting unit is cancelled.
    bid_cancel_prob: float = 0.05
    ask_cancel_prob: float = 0.05

    # Average size of each incoming aggressive order (shares / contracts).
    avg_trade_size: int = 100


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class FillProbabilityModel:
    """
    Simulates N Monte Carlo paths of order arrivals and cancellations to
    estimate the probability and expected time that a resting limit order
    fully fills within a given horizon.

    Parameters
    ----------
    order_book : OrderBookState
        Current order-book snapshot with calibrated arrival/cancel rates.
    dt : float
        Simulation time-step in seconds (default 0.1 s).
    seed : int | None
        Optional RNG seed for reproducibility.
    """

    def __init__(
        self,
        order_book: OrderBookState,
        dt: float = 0.1,
        seed: Optional[int] = None,
    ) -> None:
        self.order_book = order_book
        self.dt = dt
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def estimate_fill_prob(
        self,
        side: OrderSide,
        price: float,
        quantity: int,
        horizon_seconds: float,
        n_paths: int = 1000,
    ) -> float:
        """
        Estimate the probability that *quantity* units fill completely within
        *horizon_seconds* for a resting limit order at *price* on *side*.

        Returns
        -------
        float
            Probability in [0, 1].
        """
        fill_times = self._simulate_fill_times(
            side=side,
            price=price,
            quantity=quantity,
            horizon_seconds=horizon_seconds,
            n_paths=n_paths,
        )
        return float(np.sum(fill_times <= horizon_seconds)) / n_paths

    def expected_fill_time(
        self,
        side: OrderSide,
        price: float,
        quantity: int,
        horizon_seconds: float = 3600.0,
        n_paths: int = 1000,
    ) -> float:
        """
        Estimate the mean time (seconds) until *quantity* units fill entirely.
        Paths that do not fill within *horizon_seconds* are censored at that
        value, giving an upper-bounded mean.

        Returns
        -------
        float
            Mean fill time in seconds.
        """
        fill_times = self._simulate_fill_times(
            side=side,
            price=price,
            quantity=quantity,
            horizon_seconds=horizon_seconds,
            n_paths=n_paths,
        )
        return float(np.mean(fill_times))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_side_params(self, side: OrderSide) -> tuple[float, float]:
        """Return (arrival_rate, cancel_prob) for the requested side."""
        ob = self.order_book
        if side == OrderSide.BID:
            return ob.bid_arrival_rate, ob.bid_cancel_prob
        return ob.ask_arrival_rate, ob.ask_cancel_prob

    def _queue_ahead(self, side: OrderSide, price: float) -> int:
        """
        Total resting quantity that must be consumed before our order fills.

        BID  — aggressive sellers hit from the best (highest) bid downward.
        ASK  — aggressive buyers  lift from the best (lowest)  ask upward.
        At our own price level we conservatively assume we sit at the back.
        """
        ob = self.order_book
        total = 0
        if side == OrderSide.BID:
            for level in ob.bids:
                if level.price > price:
                    total += level.quantity
                elif level.price == price:
                    total += level.quantity   # back of queue at our price
                    break
                else:
                    break
        else:  # ASK
            for level in ob.asks:
                if level.price < price:
                    total += level.quantity
                elif level.price == price:
                    total += level.quantity
                    break
                else:
                    break
        return total

    # ------------------------------------------------------------------
    # Core Monte Carlo engine
    # ------------------------------------------------------------------

    def _simulate_fill_times(
        self,
        side: OrderSide,
        price: float,
        quantity: int,
        horizon_seconds: float,
        n_paths: int,
    ) -> np.ndarray:
        """
        Vectorised Monte Carlo simulation over *n_paths* independent paths.

        State per path
        --------------
        queue    : resting quantity ahead of our order (must reach 0 first)
        unfilled : remaining quantity in our order

        Per time-step *dt*
        ------------------
        1. **Arrivals** — draw Poisson(arrival_rate * dt) aggressive orders,
           each of size avg_trade_size.  Volume first burns *queue*; any
           surplus then fills *unfilled*.
        2. **Cancellations** — model as Binomial(queue, cancel_prob * dt):
           cancelled units are removed from *queue*.

        Returns
        -------
        np.ndarray, shape (n_paths,)
            Fill times in seconds; paths that never fill are censored at
            *horizon_seconds*.
        """
        dt = self.dt
        ob = self.order_book
        arrival_rate, cancel_prob = self._get_side_params(side)
        avg_size  = max(1, ob.avg_trade_size)
        steps     = max(1, int(np.ceil(horizon_seconds / dt)))
        lam       = arrival_rate * dt
        p_cancel  = float(np.clip(cancel_prob * dt, 0.0, 1.0))

        queue     = np.full(n_paths, float(self._queue_ahead(side, price)))
        unfilled  = np.full(n_paths, float(quantity))
        fill_time = np.full(n_paths, horizon_seconds)
        active    = np.ones(n_paths, dtype=bool)

        for step in range(steps):
            if not np.any(active):
                break

            t = (step + 1) * dt

            # 1. Arrivals (Poisson number of aggressive orders)
            n_arrivals = self.rng.poisson(lam, size=n_paths)
            volume     = (n_arrivals * avg_size).astype(float)

            burn_queue  = np.minimum(volume, queue)
            queue      -= burn_queue
            residual    = volume - burn_queue

            # Residual volume fills our order only where queue is exhausted
            fill_now    = np.where(queue <= 0.0, np.minimum(residual, unfilled), 0.0)
            unfilled   -= fill_now

            # 2. Cancellations (Bernoulli per unit → Binomial)
            if p_cancel > 0.0 and np.any(queue > 0.0):
                q_int     = np.maximum(queue, 0.0).astype(np.int64)
                cancelled = self.rng.binomial(q_int, p_cancel).astype(float)
                queue     = np.maximum(queue - cancelled, 0.0)

            # 3. Record fill time for newly completed paths
            just_filled         = active & (unfilled <= 0.0)
            fill_time[just_filled] = t
            active[just_filled]    = False

        return fill_time


# ---------------------------------------------------------------------------
# Quick smoke-test  (python fill_prob.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ob = OrderBookState(
        bids=[
            OrderBookLevel(price=99.90, quantity=500),
            OrderBookLevel(price=99.80, quantity=1200),
        ],
        asks=[
            OrderBookLevel(price=100.10, quantity=300),
            OrderBookLevel(price=100.20, quantity=800),
        ],
        bid_arrival_rate=8.0,
        ask_arrival_rate=12.0,
        bid_cancel_prob=0.03,
        ask_cancel_prob=0.04,
        avg_trade_size=150,
    )

    model = FillProbabilityModel(order_book=ob, dt=0.1, seed=42)

    prob = model.estimate_fill_prob(
        side=OrderSide.ASK,
        price=100.10,
        quantity=300,
        horizon_seconds=60.0,
        n_paths=2000,
    )
    print(f"Fill probability (60 s): {prob:.4f}")

    eft = model.expected_fill_time(
        side=OrderSide.ASK,
        price=100.10,
        quantity=300,
        horizon_seconds=300.0,
        n_paths=2000,
    )
    print(f"Expected fill time:      {eft:.2f} s")
