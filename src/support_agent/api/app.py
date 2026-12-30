"""FastAPI service.

Auth: if API_KEY is set, customer endpoints need `X-API-Key`. Staff endpoints (tickets, refund
decisions, metrics, memory deletion) need ADMIN_API_KEY (falls back to API_KEY). /health is open.
In production the customer endpoints sit behind your own auth that maps a logged-in user to
`customer_id`; never let end users choose an arbitrary id.
"""

from __future__ import annotations

import hmac
import logging

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from support_agent import __version__
from support_agent.config import Settings, get_settings
from support_agent.errors import NotFoundError, SupportAgentError, ValidationError
from support_agent.factory import build_service
from support_agent.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationOut,
    CustomerOut,
    MetricsOut,
    RefundOut,
    TicketOut,
)
from support_agent.service import SupportService

logger = logging.getLogger(__name__)


class DecisionIn(BaseModel):
    decided_by: str = Field(default="staff", min_length=1, max_length=100)


def _check(provided: str | None, expected) -> None:
    if expected and not hmac.compare_digest(
        (provided or "").encode(), expected.get_secret_value().encode()
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


def create_app(service: SupportService | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    holder: dict[str, SupportService] = {}
    if service:
        holder["svc"] = service

    def get_service() -> SupportService:
        if "svc" not in holder:  # lazy: /health works without credentials
            holder["svc"] = build_service(settings)
        return holder["svc"]

    def customer_auth(x_api_key: str | None = Header(default=None)) -> None:
        _check(x_api_key, settings.api_key)

    def staff_auth(x_api_key: str | None = Header(default=None)) -> None:
        _check(x_api_key, settings.staff_key)

    app = FastAPI(title="Customer Support AI Agent", version=__version__)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(NotFoundError)
    async def _nf(_, exc: NotFoundError):
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(ValidationError)
    async def _ve(_, exc: ValidationError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(SupportAgentError)
    async def _se(_, exc: SupportAgentError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "version": __version__,
            "demo_mode": settings.demo_mode,
            "mcp": settings.use_mcp,
            "missing_credentials": settings.missing_credentials(),
        }

    # ----- customer-facing -----
    @app.post("/chat", response_model=ChatResponse, dependencies=[Depends(customer_auth)])
    def chat(body: ChatRequest, svc: SupportService = Depends(get_service)):
        return svc.chat(body.customer_id, body.message, body.conversation_id)

    @app.get(
        "/customers/{customer_id}/conversations/{conversation_id}",
        response_model=ConversationOut,
        dependencies=[Depends(customer_auth)],
    )
    def conversation(
        customer_id: str, conversation_id: int, svc: SupportService = Depends(get_service)
    ):
        return svc.get_conversation(conversation_id, customer_id)

    # ----- staff -----
    staff = [Depends(staff_auth)]

    @app.get("/customers", response_model=list[CustomerOut], dependencies=staff)
    def customers(svc: SupportService = Depends(get_service)):
        return svc.list_customers()

    @app.get("/customers/{customer_id}/memory", dependencies=staff)
    def memory(customer_id: str, svc: SupportService = Depends(get_service)):
        return {"customer_id": customer_id, "facts": svc.get_memory(customer_id)}

    @app.delete("/customers/{customer_id}/memory", dependencies=staff)
    def forget(customer_id: str, svc: SupportService = Depends(get_service)):
        return {"deleted": svc.delete_memory(customer_id)}

    @app.get("/tickets", response_model=list[TicketOut], dependencies=staff)
    def tickets(
        status: str | None = None,
        escalated: bool | None = None,
        svc: SupportService = Depends(get_service),
    ):
        return svc.list_tickets(status, escalated)

    @app.post("/tickets/{ticket_id}/resolve", response_model=TicketOut, dependencies=staff)
    def resolve(ticket_id: int, svc: SupportService = Depends(get_service)):
        return svc.resolve_ticket(ticket_id)

    @app.get("/refunds", response_model=list[RefundOut], dependencies=staff)
    def refunds(status: str | None = None, svc: SupportService = Depends(get_service)):
        return svc.list_refunds(status)

    @app.post("/refunds/{refund_id}/approve", response_model=RefundOut, dependencies=staff)
    def approve(
        refund_id: int, body: DecisionIn | None = None, svc: SupportService = Depends(get_service)
    ):
        return svc.decide_refund(refund_id, True, (body or DecisionIn()).decided_by)

    @app.post("/refunds/{refund_id}/reject", response_model=RefundOut, dependencies=staff)
    def reject(
        refund_id: int, body: DecisionIn | None = None, svc: SupportService = Depends(get_service)
    ):
        return svc.decide_refund(refund_id, False, (body or DecisionIn()).decided_by)

    @app.get("/metrics", response_model=MetricsOut, dependencies=staff)
    def metrics(
        days: int = Query(default=30, ge=1, le=365), svc: SupportService = Depends(get_service)
    ):
        return svc.metrics(days)

    return app


def app_factory() -> FastAPI:  # uvicorn --factory support_agent.api.app:app_factory
    return create_app()
