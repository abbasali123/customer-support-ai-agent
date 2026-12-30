"""Order data access. `DbOrderAPI` reads the local DB; `HttpOrderAPI` calls an external service."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

import httpx
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker
from tenacity import retry, stop_after_attempt, wait_exponential

from support_agent.db import OrderRow


class OrderRecord(BaseModel):
    id: str
    customer_id: str
    status: str
    total: float
    currency: str = "USD"
    items: list[dict] = []
    carrier: str = ""
    tracking_number: str = ""
    estimated_delivery: datetime | None = None
    delivered_at: datetime | None = None
    placed_at: datetime | None = None


class OrderAPI(Protocol):
    def get_order(self, order_id: str) -> OrderRecord | None: ...
    def list_orders(self, customer_id: str) -> list[OrderRecord]: ...


class DbOrderAPI:
    def __init__(self, session_factory: sessionmaker) -> None:
        self._sf = session_factory

    def get_order(self, order_id: str) -> OrderRecord | None:
        with self._sf() as s:
            row = s.get(OrderRow, order_id.strip().upper())
            return OrderRecord.model_validate(row, from_attributes=True) if row else None

    def list_orders(self, customer_id: str) -> list[OrderRecord]:
        with self._sf() as s:
            rows = s.scalars(
                select(OrderRow)
                .where(OrderRow.customer_id == customer_id)
                .order_by(OrderRow.placed_at.desc())
            )
            return [OrderRecord.model_validate(r, from_attributes=True) for r in rows]


class HttpOrderAPI:
    """Expects `GET {base}/orders/{id}` and `GET {base}/customers/{id}/orders` returning JSON."""

    def __init__(
        self, base_url: str, api_key: str | None = None, client: httpx.Client | None = None
    ) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.Client(
            base_url=base_url.rstrip("/"), headers=headers, timeout=10
        )

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=0.2, max=2), reraise=True)
    def _get(self, path: str) -> httpx.Response:
        resp = self._client.get(path)
        if resp.status_code >= 500:
            resp.raise_for_status()  # retried
        return resp

    def get_order(self, order_id: str) -> OrderRecord | None:
        resp = self._get(f"/orders/{order_id.strip()}")
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return OrderRecord.model_validate(resp.json())

    def list_orders(self, customer_id: str) -> list[OrderRecord]:
        resp = self._get(f"/customers/{customer_id}/orders")
        resp.raise_for_status()
        return [OrderRecord.model_validate(o) for o in resp.json()]
