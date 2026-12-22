"""Deterministic mock tools for demos/tests."""

from __future__ import annotations

from typing import Any


class ToolError(Exception):
    pass


class MockTools:
    def __init__(
        self,
        bills: dict[str, dict[str, Any]] | None = None,
        limits: dict[str, dict[str, Any]] | None = None,
        fail_next: int = 0,
    ):
        self.bills = bills if bills is not None else {
            "CARD_1234": {"bill_amount": 880000, "due_date": "2025-12-10"},
            "CARD_5678": {"bill_amount": 115000, "due_date": "2025-12-25"},
        }
        self.limits = limits if limits is not None else {
            "CARD_1234": {"available_limit": 3000000, "total_limit": 5000000},
            "CARD_5678": {"available_limit": 5000000, "total_limit": 10000000},
        }
        self.fail_next = fail_next
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def call(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((tool, dict(args)))
        if self.fail_next > 0:
            self.fail_next -= 1
            raise ToolError("simulated_backend_error")

        card_no = args.get("card_no")
        if not card_no:
            raise ToolError("missing_arg:card_no")
        card_id = f"CARD_{card_no}"

        if tool == "query_bill":
            if card_id not in self.bills:
                raise ToolError("card_not_found")
            if args.get("bill_type") not in ("current", "previous"):
                raise ToolError("invalid_arg:bill_type")
            return dict(self.bills[card_id])
        if tool == "query_limit":
            if card_id not in self.limits:
                raise ToolError("card_not_found")
            return dict(self.limits[card_id])
        if tool == "report_loss":
            return {"status": "loss_reported", "card_no": card_no}
        if tool == "query_refund_progress":
            if not args.get("order_no"):
                raise ToolError("missing_arg:order_no")
            return {"status": "processing", "order_no": args["order_no"]}
        if tool == "apply_refund":
            if not args.get("order_no") or not args.get("amount"):
                raise ToolError("missing_arg")
            return {
                "refund_id": f"RF{args['order_no']}",
                "refund_amount": int(args["amount"]),
            }
        raise ToolError(f"unknown_tool:{tool}")
