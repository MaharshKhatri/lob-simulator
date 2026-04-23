"""
Avellaneda-Stoikov Market Making Model
Reference: "High-frequency trading in a limit order book" (2008)
"""

import math
from typing import Tuple


class AvellanedaStoikovMarketMaker:
    """
    Market maker based on the Avellaneda-Stoikov (2008) model.

    The model derives optimal bid/ask quotes by solving a stochastic control
    problem that balances inventory risk against expected profit from the spread.

    Parameters
    ----------
    gamma : float
        Risk-aversion coefficient (> 0). Higher values penalise inventory
        accumulation more aggressively and widen/skew quotes faster.
    sigma : float
        Volatility of the mid-price process (annualised or consistent with T).
    kappa : float
        Order-arrival intensity parameter (> 0). Reflects how sensitive
        incoming order flow is to the quoted spread.
    T : float
        Total time horizon of the trading session (same units as
        ``time_remaining`` passed to :meth:`get_quotes`).
    initial_inventory : int
        Starting inventory position. Defaults to 0.
    """

    def __init__(
        self,
        gamma: float = 0.1,
        sigma: float = 0.2,
        kappa: float = 1.5,
        T: float = 1.0,
        initial_inventory: int = 0,
    ) -> None:
        if gamma <= 0:
            raise ValueError(f"gamma must be positive, got {gamma}")
        if sigma <= 0:
            raise ValueError(f"sigma must be positive, got {sigma}")
        if kappa <= 0:
            raise ValueError(f"kappa must be positive, got {kappa}")
        if T <= 0:
            raise ValueError(f"T must be positive, got {T}")

        self.gamma = gamma
        self.sigma = sigma
        self.kappa = kappa
        self.T = T
        self.inventory: int = initial_inventory

    # ------------------------------------------------------------------
    # Core pricing
    # ------------------------------------------------------------------

    def reservation_price(
        self,
        mid_price: float,
        inventory: int,
        time_remaining: float,
    ) -> float:
        """
        Compute the reservation (indifference) price.

            r = s - q * gamma * sigma^2 * (T - t)

        Parameters
        ----------
        mid_price : float
            Current mid-price ``s``.
        inventory : int
            Current inventory position ``q``.
        time_remaining : float
            Time left in the session ``(T - t)``.

        Returns
        -------
        float
            Reservation price ``r``.
        """
        return mid_price - inventory * self.gamma * (self.sigma ** 2) * time_remaining

    def optimal_spread(self, time_remaining: float) -> float:
        """
        Compute the full optimal spread around the reservation price.

            spread = gamma * sigma^2 * (T - t) + (2/gamma) * ln(1 + gamma/kappa)

        Each side is half this value.

        Parameters
        ----------
        time_remaining : float
            Time left in the session ``(T - t)``.

        Returns
        -------
        float
            Total optimal spread.
        """
        inventory_component = self.gamma * (self.sigma ** 2) * time_remaining
        arrival_component = (2.0 / self.gamma) * math.log(1.0 + self.gamma / self.kappa)
        return inventory_component + arrival_component

    def get_quotes(
        self,
        mid_price: float,
        inventory: int,
        time_remaining: float,
    ) -> Tuple[float, float]:
        """
        Return optimal bid and ask quotes.

        Formulae
        --------
        half_spread = gamma * sigma^2 * (T-t) / 2  +  (1/gamma) * ln(1 + gamma/kappa)

        bid = r - half_spread
        ask = r + half_spread

        Parameters
        ----------
        mid_price : float
            Current observable mid-price.
        inventory : int
            Current inventory position (used for skewing the reservation price).
        time_remaining : float
            Remaining time in the session (must be >= 0).

        Returns
        -------
        Tuple[float, float]
            ``(bid_price, ask_price)``

        Raises
        ------
        ValueError
            If ``time_remaining`` is negative.
        """
        if time_remaining < 0:
            raise ValueError(f"time_remaining must be >= 0, got {time_remaining}")

        r = self.reservation_price(mid_price, inventory, time_remaining)

        half_spread = (
            self.gamma * (self.sigma ** 2) * time_remaining / 2.0
            + (1.0 / self.gamma) * math.log(1.0 + self.gamma / self.kappa)
        )

        bid_price = r - half_spread
        ask_price = r + half_spread

        return bid_price, ask_price

    # ------------------------------------------------------------------
    # Inventory management
    # ------------------------------------------------------------------

    def on_bid_fill(self, quantity: int = 1) -> None:
        """
        Update internal inventory when a bid order is filled (we bought).

        Parameters
        ----------
        quantity : int
            Number of units filled (positive). Defaults to 1.
        """
        if quantity <= 0:
            raise ValueError(f"Fill quantity must be positive, got {quantity}")
        self.inventory += quantity

    def on_ask_fill(self, quantity: int = 1) -> None:
        """
        Update internal inventory when an ask order is filled (we sold).

        Parameters
        ----------
        quantity : int
            Number of units filled (positive). Defaults to 1.
        """
        if quantity <= 0:
            raise ValueError(f"Fill quantity must be positive, got {quantity}")
        self.inventory -= quantity

    def reset_inventory(self, value: int = 0) -> None:
        """Reset inventory to ``value`` (default 0)."""
        self.inventory = value

    # ------------------------------------------------------------------
    # Convenience wrapper using internal inventory state
    # ------------------------------------------------------------------

    def get_quotes_stateful(
        self,
        mid_price: float,
        time_remaining: float,
    ) -> Tuple[float, float]:
        """
        Like :meth:`get_quotes` but uses the internally tracked
        ``self.inventory`` automatically.

        Parameters
        ----------
        mid_price : float
            Current observable mid-price.
        time_remaining : float
            Remaining time in the session.

        Returns
        -------
        Tuple[float, float]
            ``(bid_price, ask_price)``
        """
        return self.get_quotes(mid_price, self.inventory, time_remaining)

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"AvellanedaStoikovMarketMaker("
            f"gamma={self.gamma}, sigma={self.sigma}, kappa={self.kappa}, "
            f"T={self.T}, inventory={self.inventory})"
        )
