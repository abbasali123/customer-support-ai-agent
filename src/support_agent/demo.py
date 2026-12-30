"""Offline demo mode: a deterministic stand-in for the chat model (no API keys needed).

It implements just enough of the LangChain surface (`with_structured_output(...).invoke(msgs)`) for
every real code path - triage, routing, tool loop, RAG, refund approval, escalation, memory,
monitoring - to run. Triage uses keyword rules and the specialists follow a small scripted policy.
This is NOT real language-model quality and is never used in production.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel

from support_agent.kb import terms
from support_agent.schemas import AgentAction, Category, MemoryUpdate, Triage

_ORDER_ID = re.compile(r"\bBC-\d{4,6}\b", re.I)
_AMOUNT = re.compile(r"\$\s?(\d+(?:\.\d{1,2})?)")
_OBS = re.compile(r"^\[(\d+)\] (\w+)\((.*?)\) -> (.*)$", re.M)


def _block(text: str, tag: str) -> str:
    m = re.search(rf"<{tag}>\n?(.*?)\n?</{tag}>", text, re.S)
    return m.group(1) if m else ""


def _has(text: str, pattern: str) -> bool:
    return re.search(pattern, text, re.I) is not None


class _Structured:
    def __init__(self, schema: type[BaseModel]) -> None:
        self.schema = schema

    def invoke(self, messages: list[Any], *_: Any, **__: Any) -> BaseModel:
        system, human = str(messages[0].content), str(messages[-1].content)
        name = self.schema.__name__
        if name == "Triage":
            return self._triage(_block(human, "customer_message"))
        if name == "AgentAction":
            return self._act(system, human)
        if name == "MemoryUpdate":
            return self._memory(_block(human, "customer_message"))
        raise ValueError(f"DemoLLM cannot produce {name}")

    # ---------------- triage ----------------
    def _triage(self, msg: str) -> Triage:
        if _has(msg, r"password|log ?in|sign ?in|locked|\bapp\b|crash|checkout|website|error|2fa"):
            cat = Category.TECHNICAL
        elif _has(
            msg, r"refund|money back|charge|invoice|payment|membership|billing|promo|\bplus\b"
        ):
            cat = Category.BILLING
        elif _has(msg, r"\border\b|package|parcel|delivery|deliver|tracking|arrive|BC-\d+|cancel"):
            cat = Category.ORDERS
        else:
            cat = Category.GENERAL
        strong = _has(msg, r"furious|unacceptable|ridiculous|worst|outrageous|disgusting|scam")
        complaint = strong or _has(
            msg, r"terrible|awful|angry|disappointed|useless|never again|fed up"
        )
        negative = complaint or _has(msg, r"frustrat|upset|still waiting|not happy|annoy")
        urgency = (
            "high"
            if (strong or _has(msg, r"urgent|asap|immediately|right now"))
            else ("medium" if negative or _has(msg, r"\bstill\b|again") else "low")
        )
        return Triage(
            category=cat,
            is_complaint=complaint,
            sentiment="negative"
            if negative
            else ("positive" if _has(msg, r"thank|great|love") else "neutral"),
            urgency=urgency,
            wants_human=_has(
                msg,
                r"real person|human|speak (to|with) (a |an )?(agent|manager|someone|person|supervisor)"
                r"|talk to (a |an )?(agent|manager|person|supervisor)|\bmanager\b|supervisor",
            ),
            legal_or_safety=_has(
                msg, r"lawyer|\bsue\b|legal action|fraud|caught fire|unsafe|breach|hacked"
            ),
            summary=" ".join(msg.split())[:140],
        )

    # ---------------- specialists ----------------
    def _act(self, system: str, human: str) -> AgentAction:
        role = (re.search(r"You are the (\w+)", system) or [None, "GENERAL"])[1].lower()
        msg = _block(human, "customer_message")
        history = _block(human, "history")
        obs = {
            m.group(2): (m.group(4), m.group(3))
            for m in _OBS.finditer(_block(human, "observations"))
        }
        memory = system.split("WHAT WE REMEMBER ABOUT THEM:")[-1]
        email_pref = "email" in memory.lower() and "prefers" in memory.lower()
        planner = {
            "orders": self._orders,
            "billing": self._billing,
            "technical": self._technical,
        }.get(role, self._general)
        return planner(msg, history, obs, email_pref)

    @staticmethod
    def _order_id(msg: str, history: str) -> str:
        """An id in the message wins; history is used only for follow-ups like 'that order'."""
        follow_up = _has(msg, r"\b(that|this|the same) (order|one)\b|\bit\b")
        m = _ORDER_ID.search(msg) or (_ORDER_ID.search(history) if follow_up else None)
        return m.group(0).upper() if m else ""

    @staticmethod
    def _pick_order(orders: list[dict], msg: str, want_delivered: bool) -> str:
        for o in orders:  # an item name mentioned by the customer wins
            for it in o.get("items", []):
                words = [w for w in terms(it["name"]) if len(w) > 3]
                if any(w in msg.lower() for w in words):
                    return o["id"]
        pool = [o for o in orders if (o["status"] == "delivered") == want_delivered] or orders
        return pool[0]["id"] if pool else ""

    @staticmethod
    def _json(raw: str) -> Any:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    def _orders(self, msg, history, obs, email_pref) -> AgentAction:
        if _has(msg, r"\bcancel"):
            return AgentAction(
                final_answer="I can't cancel orders myself, so I'll bring in a teammate who can.",
                needs_human=True,
            )
        oid = self._order_id(msg, history)
        if "lookup_order" not in obs:
            if oid:
                return AgentAction(tool="lookup_order", order_id=oid, thought="check the order")
            if "list_orders" not in obs:
                return AgentAction(tool="list_orders", thought="find the customer's orders")
            orders = self._json(obs["list_orders"][0]) or []
            if not orders:
                return AgentAction(final_answer="I can't see any orders on your account yet.")
            return AgentAction(
                tool="lookup_order", order_id=self._pick_order(orders, msg, want_delivered=False)
            )
        raw = obs["lookup_order"][0]
        data = self._json(raw)
        if data is None:  # tool error
            return AgentAction(
                final_answer="I couldn't find that order on your account. Could you double-check "
                "the order number (it looks like BC-12345)?"
            )
        if data.get("delayed") and "create_ticket" not in obs:
            return AgentAction(
                tool="create_ticket",
                subject=f"Delayed package for order {data['id']}",
                description=f"Carrier {data.get('carrier')} tracking {data.get('tracking_number')} "
                "is past the estimated delivery date.",
                priority="high",
            )
        return AgentAction(final_answer=self._order_answer(data, obs, email_pref))

    def _order_answer(self, d: dict, obs: dict, email_pref: bool) -> str:
        item = (d.get("items") or [{}])[0].get("name", "your items")
        status = d["status"]
        if status == "shipped":
            est = (d.get("estimated_delivery") or "")[:10]
            text = (
                f"Your order {d['id']} ({item}) has shipped with {d.get('carrier') or 'the carrier'}"
                f" (tracking {d.get('tracking_number')})."
            )
            if d.get("delayed"):
                tid = self._json(obs["create_ticket"][0]) if "create_ticket" in obs else None
                ref = f" ticket #{tid['ticket_id']}" if isinstance(tid, dict) else " a ticket"
                text += (
                    f" It was due {est} and is running late, so I'm sorry about that. "
                    f"I've opened{ref} so the team can investigate with the carrier."
                )
            elif est:
                text += f" Estimated delivery: {est}."
        elif status == "delivered":
            text = f"Your order {d['id']} ({item}) was delivered on {(d.get('delivered_at') or '')[:10]}."
        elif status == "processing":
            est = (d.get("estimated_delivery") or "")[:10]
            text = f"Your order {d['id']} ({item}) is being prepared and hasn't shipped yet."
            text += f" Estimated delivery: {est}." if est else ""
        else:
            text = f"Your order {d['id']} is currently '{status}'."
        if email_pref:
            text += " I'll keep updates coming by email, as you prefer."
        return text

    def _billing(self, msg, history, obs, email_pref) -> AgentAction:
        wants_refund = _has(
            msg,
            r"refund my|please refund|refund (order|BC-)|want (a )?refund|need (a )?refund|get (a )?refund|request (a )?refund"
            r"|money back|refund (me|for|the)|would like (a )?refund",
        )
        if wants_refund:
            oid = self._order_id(msg, history)
            if "request_refund" in obs:
                raw, _ = obs["request_refund"]
                data = self._json(raw)
                if data is None:
                    reason = raw.removeprefix("ERROR: ")
                    return AgentAction(
                        final_answer=f"I'm sorry, I couldn't submit that refund: {reason}"
                    )
                return AgentAction(
                    final_answer=f"I've submitted refund request #{data['refund_id']} for "
                    f"${data['amount']:.2f}. It's pending approval by our team."
                )
            if not oid:
                if "list_orders" not in obs:
                    return AgentAction(tool="list_orders", thought="find the order to refund")
                orders = self._json(obs["list_orders"][0]) or []
                oid = self._pick_order(orders, msg, want_delivered=True)
                if not oid:
                    return AgentAction(final_answer="Which order would you like refunded?")
            if "lookup_order" not in obs:
                return AgentAction(tool="lookup_order", order_id=oid)
            order = self._json(obs["lookup_order"][0])
            if order is None:
                return AgentAction(
                    final_answer="I couldn't find that order on your account. Please check the number."
                )
            amount = float(_AMOUNT.search(msg).group(1)) if _AMOUNT.search(msg) else order["total"]
            return AgentAction(
                tool="request_refund",
                order_id=order["id"],
                amount=min(amount, order["total"]),
                reason=" ".join(msg.split())[:300],
            )
        if _has(msg, r"charged twice|double|duplicate|invoice|unexpected charge|charge"):
            if "list_invoices" not in obs:
                return AgentAction(tool="list_invoices")
            if "search_knowledge_base" not in obs:
                return AgentAction(tool="search_knowledge_base", query=msg)
            invoices = self._json(obs["list_invoices"][0]) or []
            summary = "; ".join(
                f"{i['id']}: ${i['amount']:.2f} ({i['status']})" for i in invoices[:4]
            )
            kb = self._kb_answer(obs["search_knowledge_base"][0], msg)
            return AgentAction(
                final_answer=f"Here's what I see on your account: {summary or 'no invoices'}. {kb}"
            )
        return self._general(msg, history, obs, email_pref)

    def _technical(self, msg, history, obs, email_pref) -> AgentAction:
        if "search_knowledge_base" not in obs:
            return AgentAction(tool="search_knowledge_base", query=msg)
        answer = self._kb_answer(obs["search_knowledge_base"][0], msg)
        if _has(
            msg, r"already tried|still (not|can't|cannot|doesn't|won't)|didn't work|not working"
        ) and ("create_ticket" not in obs):
            return AgentAction(
                tool="create_ticket",
                subject="Technical issue persists after troubleshooting",
                description=msg[:500],
            )
        if "create_ticket" in obs:
            tid = self._json(obs["create_ticket"][0])
            ref = f" I've opened ticket #{tid['ticket_id']} for our technical team." if tid else ""
            return AgentAction(final_answer=f"{answer}{ref}")
        return AgentAction(final_answer=answer, needs_human=answer.startswith("I couldn't find"))

    def _general(self, msg, history, obs, email_pref) -> AgentAction:
        if "search_knowledge_base" not in obs:
            return AgentAction(tool="search_knowledge_base", query=msg)
        answer = self._kb_answer(obs["search_knowledge_base"][0], msg)
        return AgentAction(final_answer=answer, needs_human=answer.startswith("I couldn't find"))

    @staticmethod
    def _kb_answer(raw: str, query: str) -> str:
        """Extractive answer: the sentences that overlap the question most, from the top passages."""
        passages = _Structured._json(raw)
        q = set(terms(query))
        if not isinstance(passages, list) or not passages or not q:
            return "I couldn't find that in our help center."
        scored = []
        for rank, p in enumerate(passages[:3]):
            for i, sent in enumerate(re.split(r"(?<=[.!?])\s+", p["text"])):
                overlap = len(q & set(terms(sent)))
                if overlap:
                    scored.append((overlap - 0.1 * rank, rank, i, sent))
        if not scored:
            return "I couldn't find that in our help center."
        best = sorted(scored, key=lambda x: -x[0])[:2]
        return " ".join(s for _, _, _, s in sorted(best, key=lambda x: (x[1], x[2])))

    # ---------------- memory ----------------
    def _memory(self, msg: str) -> MemoryUpdate:
        facts = []
        if m := re.search(r"prefer (email|phone|sms|text)", msg, re.I):
            facts.append(f"Prefers {m.group(1).lower()} contact.")
        elif _has(msg, r"(contact|reach|email) me (by|via|over) email"):
            facts.append("Prefers email contact.")
        if m := re.search(r"I (?:use|have) (?:an? )?(iphone|android)", msg, re.I):
            facts.append(f"Uses {m.group(1).title()}.")
        return MemoryUpdate(facts=facts)


class DemoLLM:
    """Duck-typed stand-in for a LangChain chat model."""

    def with_structured_output(self, schema: type[BaseModel], **_: Any) -> _Structured:
        return _Structured(schema)
