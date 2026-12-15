"""A minimal Gemini function-calling example for looking up fake orders."""

import json
import os

from dotenv import load_dotenv
from google import genai


ORDERS = {
    "A123": {"status": "shipped", "estimated_delivery": "2026-12-18"},
    "B456": {"status": "processing", "estimated_delivery": "2026-12-20"},
    "C789": {"status": "delivered", "estimated_delivery": "2026-12-12"},
    "D234": {"status": "out for delivery", "estimated_delivery": "2026-12-15"},
    "E567": {"status": "delayed", "estimated_delivery": "2026-12-22"},
    "F890": {"status": "cancelled", "estimated_delivery": None},
}


def lookup_order_status(order_id: str) -> dict:
    """Return the status and estimated delivery date for a fake order."""
    order = ORDERS.get(order_id.upper())
    if order is None:
        return {"order_id": order_id, "found": False}
    return {"order_id": order_id.upper(), "found": True, **order}


LOOKUP_ORDER_TOOL = {
    "type": "function",
    "name": "lookup_order_status",
    "description": "Look up the current status and estimated delivery of an order.",
    "parameters": {
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "The order identifier, such as A123.",
            }
        },
        "required": ["order_id"],
    },
}


def main() -> None:
    load_dotenv()
    if not os.getenv("GEMINI_API_KEY"):
        raise SystemExit(
            "GEMINI_API_KEY is missing. Add your Google AI Studio key to the .env file."
        )

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    question = input("Ask about an order ID (for example, A123): ").strip()
    if not question:
        raise SystemExit("Enter an order ID to continue.")

    first_turn = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=question,
        tools=[LOOKUP_ORDER_TOOL],
        system_instruction=(
            "Use the order lookup result as the source of truth. If found is false, "
            "say the order was not found. Do not invent a status or delivery date."
        ),
    )

    # Show the full first response so the proposed tool call is easy to inspect.
    print("First response (raw JSON):")
    print(json.dumps(first_turn.model_dump(mode="json"), indent=2))

    function_calls = [
        step
        for step in first_turn.steps or []
        if step.type == "function_call"
    ]
    if not function_calls:
        raise SystemExit("The model did not request a function call.")

    # This example defines one tool. Dispatch the call locally, then return its result.
    call = function_calls[0]
    if call.name != "lookup_order_status":
        raise SystemExit(f"Unexpected tool requested: {call.name}")

    order_data = lookup_order_status(call.arguments["order_id"])
    print(f"\nRunning {call.name}({call.arguments!r})")
    print(f"Tool result: {json.dumps(order_data)}")

    final_turn = client.interactions.create(
        model="gemini-3.5-flash-lite",
        previous_interaction_id=first_turn.id,
        input=[
            {
                "type": "function_result",
                "name": call.name,
                "call_id": call.id,
                "result": [
                    {"type": "text", "text": json.dumps(order_data)}
                ],
            }
        ],
        tools=[LOOKUP_ORDER_TOOL],
    )

    print("\nFinal answer:")
    print(final_turn.output_text or "(The model returned no text.)")


if __name__ == "__main__":
    main()
