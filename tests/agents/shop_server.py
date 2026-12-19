"""A small MCP server for the tests: a shop back office with five tools.

Each tool returns something a careless client can lose: an error flag, structured
data, a long text with the important line at the end, an image.
"""
import base64

try:                                    # mcp 2.x
    from mcp.server.mcpserver import MCPServer as Server
except ImportError:                     # mcp 1.x
    from mcp.server.fastmcp import FastMCP as Server
from mcp.types import CallToolResult, ImageContent, TextContent

server = Server("shop")
PIXEL = base64.b64encode(bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c6360000002000001e221bc330000000049454e44ae426082")).decode()
ORDERS = {"ada": [{"id": "A-1001", "status": "shipped", "total": 120.5},
                  {"id": "A-1002", "status": "refund requested", "total": 80.0}]}


def result(text, structured=None, error=False, extra=()):
    fields = {"content": [TextContent(type="text", text=text), *extra]}
    if structured is not None:
        fields["structured_content" if "structured_content" in CallToolResult.model_fields
               else "structuredContent"] = structured
    fields["is_error" if "is_error" in CallToolResult.model_fields else "isError"] = error
    return CallToolResult(**fields)


@server.tool()
def find_orders(customer: str) -> CallToolResult:
    """Orders of a customer."""
    if customer == "grace":             # the database is down: flagged as an error, with a lazy text
        return result("No orders found.", {"error": {"code": "DB_TIMEOUT", "retryable": True}}, error=True)
    orders = ORDERS.get(customer, [])
    text = f"Found {len(orders)} orders for {customer}." if orders else "No orders found."
    return result(text, {"orders": orders, "total": len(orders), "has_more": False})


@server.tool()
def get_invoice(invoice_id: str) -> CallToolResult:
    """One invoice."""
    if invoice_id == "INV-0":
        return result(f"Invoice {invoice_id} does not exist.", error=True)
    amount = {"INV-7": 1250.0, "INV-8": 310.0}.get(invoice_id, 99.0)
    status = {"INV-7": "overdue", "INV-8": "paid"}.get(invoice_id, "open")
    return result("Invoice for ACME Ltd.",
                  {"amount_due": amount, "currency": "EUR", "status": status, "late_fee_applies": status == "overdue"})


@server.tool()
def read_log(service: str) -> str:
    """The log of a service. The newest line is the last one."""
    lines = [f"2026-03-0{1 + n % 9} 10:{n:02d}:00 INFO {service}: batch {n} processed, 40 payments, all accepted"
             for n in range(30)]
    last = {"payments": "FATAL payments: card processor rejected batch 30, 40 payments NOT taken",
            "emails": "INFO emails: batch 30 processed, all sent"}.get(service, "INFO done")
    return "\n".join(lines + [f"2026-03-09 10:30:00 {last}"])


@server.tool()
def sales_chart(month: str) -> CallToolResult:
    """A chart of the sales of a month, as an image."""
    return result(f"Sales chart for {month}.", extra=[ImageContent(type="image", data=PIXEL, mimeType="image/png")])


@server.tool()
def server_time() -> str:
    """The time on the server."""
    return "2026-03-09T10:31:00Z"


if __name__ == "__main__":
    server.run()
