"""Fictional demo data (customers, orders, invoices). Production data comes from real systems."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from support_agent.db import CustomerRow, InvoiceRow, MemoryRow, OrderRow

CUSTOMERS = [
    ("C-1001", "Maya Chen", "maya.chen@example.com", "plus"),
    ("C-1002", "Liam Okafor", "liam.okafor@example.com", "standard"),
    ("C-1003", "Sofia Marin", "sofia.marin@example.com", "standard"),
]


def seed_demo_data(session: Session, now: datetime | None = None) -> bool:
    """Insert sample data if the database has no customers. Returns True if it seeded."""
    if session.scalar(select(CustomerRow.id).limit(1)):
        return False
    now = now or datetime.now(UTC)
    d = lambda days: now + timedelta(days=days)  # noqa: E731

    for cid, name, email, tier in CUSTOMERS:
        session.add(CustomerRow(id=cid, name=name, email=email, tier=tier))
    session.flush()

    orders = [
        # Maya: one in transit, one delivered recently (refund-eligible), one old (outside window)
        dict(
            id="BC-48213",
            customer_id="C-1001",
            status="shipped",
            total=89.97,
            carrier="UPS",
            tracking_number="1Z999AA10123456784",
            estimated_delivery=d(2),
            placed_at=d(-3),
            items=[{"name": "Trail Running Shoes", "qty": 1, "price": 89.97}],
        ),
        dict(
            id="BC-47102",
            customer_id="C-1001",
            status="delivered",
            total=129.00,
            carrier="FedEx",
            tracking_number="772899001234",
            delivered_at=d(-6),
            placed_at=d(-11),
            items=[{"name": "Noise-Cancelling Headphones", "qty": 1, "price": 129.00}],
        ),
        dict(
            id="BC-39001",
            customer_id="C-1001",
            status="delivered",
            total=42.50,
            carrier="UPS",
            tracking_number="1Z999AA10999999991",
            delivered_at=d(-75),
            placed_at=d(-80),
            items=[{"name": "Yoga Mat", "qty": 1, "price": 42.50}],
        ),
        # Liam: processing order and a high-value delivered order
        dict(
            id="BC-48300",
            customer_id="C-1002",
            status="processing",
            total=34.98,
            placed_at=d(-1),
            estimated_delivery=d(5),
            items=[{"name": "Coffee Grinder", "qty": 1, "price": 34.98}],
        ),
        dict(
            id="BC-46555",
            customer_id="C-1002",
            status="delivered",
            total=899.00,
            carrier="DHL",
            tracking_number="JD014600003SE",
            delivered_at=d(-4),
            placed_at=d(-9),
            items=[{"name": "27-inch 4K Monitor", "qty": 1, "price": 899.00}],
        ),
        # Sofia: delayed package (estimated date has passed)
        dict(
            id="BC-47777",
            customer_id="C-1003",
            status="shipped",
            total=59.00,
            carrier="USPS",
            tracking_number="9400111899223344556677",
            estimated_delivery=d(-7),
            placed_at=d(-14),
            items=[{"name": "Desk Lamp", "qty": 2, "price": 29.50}],
        ),
    ]
    for o in orders:
        session.add(OrderRow(**o))
    session.flush()

    invoices = [
        ("INV-9001", "C-1001", "BC-48213", 89.97, "paid", d(-3)),
        ("INV-9002", "C-1001", "BC-47102", 129.00, "paid", d(-11)),
        ("INV-9003", "C-1002", "BC-46555", 899.00, "paid", d(-9)),
        ("INV-9004", "C-1002", None, 9.99, "open", d(-2)),  # Plus membership fee
        ("INV-9005", "C-1003", "BC-47777", 59.00, "paid", d(-14)),
    ]
    for iid, cid, oid, amount, status, issued in invoices:
        session.add(
            InvoiceRow(
                id=iid,
                customer_id=cid,
                order_id=oid,
                amount=amount,
                status=status,
                issued_at=issued,
            )
        )
    session.add(MemoryRow(customer_id="C-1001", fact="Prefers email contact."))
    session.commit()
    return True
