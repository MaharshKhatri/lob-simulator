from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto


class OrderSide(Enum):
    BID = auto()
    ASK = auto()


class OrderType(Enum):
    LIMIT = auto()
    MARKET = auto()
    CANCEL = auto()


@dataclass
class Order:
    order_id: str
    side: OrderSide
    price: float
    quantity: float
    timestamp: datetime
    order_type: OrderType = OrderType.LIMIT

    def __post_init__(self) -> None:
        if not isinstance(self.side, OrderSide):
            raise TypeError(f"side must be an OrderSide, got {type(self.side)}")
        if not isinstance(self.order_type, OrderType):
            raise TypeError(f"order_type must be an OrderType, got {type(self.order_type)}")
        if self.price < 0:
            raise ValueError(f"price must be non-negative, got {self.price}")
        if self.quantity <= 0:
            raise ValueError(f"quantity must be positive, got {self.quantity}")


@dataclass
class Trade:
    buy_order_id: str
    sell_order_id: str
    price: float
    quantity: float
    timestamp: datetime

    def __post_init__(self) -> None:
        if self.price <= 0:
            raise ValueError(f"price must be positive, got {self.price}")
        if self.quantity <= 0:
            raise ValueError(f"quantity must be positive, got {self.quantity}")
