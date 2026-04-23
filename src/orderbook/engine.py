from __future__ import annotations

import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Dict, List, Optional, Tuple

try:
    from sortedcontainers import SortedDict
    _USE_SORTED = True
except ImportError:
    _USE_SORTED = False


class OrderSide(Enum):
    BID = "bid"
    ASK = "ask"


class OrderType(Enum):
    LIMIT = "limit"
    MARKET = "market"


@dataclass
class Order:
    side: OrderSide
    price: float
    quantity: int
    order_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    order_type: OrderType = OrderType.LIMIT


@dataclass
class Trade:
    buy_order_id: str
    sell_order_id: str
    price: float
    quantity: int


@dataclass
class _OrderEntry:
    order_id: str
    quantity: int


class _PurePythonSortedDict:
    def __init__(self, reverse: bool = False) -> None:
        self._data: Dict[float, Deque[_OrderEntry]] = {}
        self._keys: List[float] = []
        self._reverse = reverse

    def __contains__(self, key: float) -> bool:
        return key in self._data

    def __getitem__(self, key: float) -> Deque[_OrderEntry]:
        return self._data[key]

    def __setitem__(self, key: float, value: Deque[_OrderEntry]) -> None:
        if key not in self._data:
            self._keys.append(key)
            self._keys.sort(reverse=self._reverse)
        self._data[key] = value

    def __delitem__(self, key: float) -> None:
        del self._data[key]
        self._keys.remove(key)

    def __len__(self) -> int:
        return len(self._keys)

    def __bool__(self) -> bool:
        return bool(self._keys)

    def peekitem(self, index: int = -1) -> Tuple[float, Deque[_OrderEntry]]:
        k = self._keys[index]
        return k, self._data[k]


def _make_book(reverse: bool = False):
    if _USE_SORTED:
        return SortedDict(lambda k: -k if reverse else k)
    return _PurePythonSortedDict(reverse=reverse)


class LimitOrderBook:
    def __init__(self) -> None:
        self._bids = _make_book(reverse=True)
        self._asks = _make_book(reverse=False)
        self._order_index: Dict[str, Tuple[OrderSide, float]] = {}
        self._last_trade_price: Optional[float] = None

    def _get_book(self, side: OrderSide):
        return self._bids if side == OrderSide.BID else self._asks

    def _add_to_book(self, side: OrderSide, order: Order) -> None:
        book = self._get_book(side)
        if order.price not in book:
            book[order.price] = deque()
        book[order.price].append(_OrderEntry(order.order_id, order.quantity))
        self._order_index[order.order_id] = (side, order.price)

    def _best_price(self, book) -> Optional[float]:
        if not book:
            return None
        if _USE_SORTED:
            return book.peekitem(0)[0]
        return book.peekitem(0)[0]

    def place_order(self, order: Order) -> List[Trade]:
        trades: List[Trade] = []
        remaining = order.quantity

        opposite_book = self._get_book(
            OrderSide.ASK if order.side == OrderSide.BID else OrderSide.BID
        )

        while remaining > 0 and opposite_book:
            best_price, level = opposite_book.peekitem(0)

            if order.side == OrderSide.BID and best_price > order.price:
                break
            if order.side == OrderSide.ASK and best_price < order.price:
                break

            while level and remaining > 0:
                resting = level[0]
                filled = min(remaining, resting.quantity)

                buy_id = order.order_id if order.side == OrderSide.BID else resting.order_id
                sell_id = resting.order_id if order.side == OrderSide.BID else order.order_id

                trades.append(Trade(buy_id, sell_id, best_price, filled))
                self._last_trade_price = best_price
                remaining -= filled
                resting.quantity -= filled

                if resting.quantity == 0:
                    level.popleft()
                    self._order_index.pop(resting.order_id, None)

            if not level:
                del opposite_book[best_price]

        if remaining > 0 and order.order_type == OrderType.LIMIT:
            leftover = Order(
                side=order.side,
                price=order.price,
                quantity=remaining,
                order_id=order.order_id,
                order_type=order.order_type,
            )
            self._add_to_book(order.side, leftover)

        return trades

    def cancel_order(self, order_id: str) -> bool:
        if order_id not in self._order_index:
            return False

        side, price = self._order_index.pop(order_id)
        book = self._get_book(side)

        if price not in book:
            return False

        level: Deque[_OrderEntry] = book[price]
        original_len = len(level)
        book[price] = deque(e for e in level if e.order_id != order_id)

        if not book[price]:
            del book[price]

        return len(book.get(price, [])) < original_len if price in book else True

    def get_best_bid(self) -> Optional[float]:
        return self._best_price(self._bids)

    def get_best_ask(self) -> Optional[float]:
        return self._best_price(self._asks)

    def get_depth_at_price(self, side: OrderSide, price: float) -> int:
        book = self._get_book(side)
        if price not in book:
            return 0
        return sum(e.quantity for e in book[price])

    def get_mid_price(self) -> Optional[float]:
        best_bid = self.get_best_bid()
        best_ask = self.get_best_ask()

        if best_bid is not None and best_ask is not None:
            return (best_bid + best_ask) / 2.0
        if best_bid is not None:
            return best_bid
        if best_ask is not None:
            return best_ask
        return self._last_trade_price
