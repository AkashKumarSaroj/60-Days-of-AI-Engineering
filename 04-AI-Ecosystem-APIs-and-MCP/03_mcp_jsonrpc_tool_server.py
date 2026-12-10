from typing import Any, Callable, Dict


class MCPToolServer:
    """Minimal Model Context Protocol (MCP) JSON-RPC 2.0 tool registry & dispatcher (Day 25)."""

    def __init__(self) -> None:
        self._tools: Dict[str, Dict[str, Any]] = {}
        self._handlers: Dict[str, Callable[..., Any]] = {}

    def register_tool(self, name: str, description: str, handler: Callable[..., Any]) -> None:
        self._tools[name] = {"name": name, "description": description}
        self._handlers[name] = handler

    def handle_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        req_id = request.get("id", 1)
        method = request.get("method")
        params = request.get("params", {})

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": list(self._tools.values())}}

        if method == "tools/call":
            tool_name = params.get("name")
            args = params.get("arguments", {})
            if tool_name not in self._handlers:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"}}
            output = self._handlers[tool_name](**args)
            return {"jsonrpc": "2.0", "id": req_id, "result": {"content": output}}

        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32600, "message": "Unsupported JSON-RPC method"}}


if __name__ == "__main__":
    server = MCPToolServer()
    server.register_tool(
        name="estimate_token_cost",
        description="Calculates inference cost in USD given token count and rate per 1K tokens.",
        handler=lambda tokens, rate_per_1k=0.002: round((tokens / 1000.0) * rate_per_1k, 6),
    )

    print("1) Discovery:", server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}))
    print(
        "2) Execution:",
        server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "estimate_token_cost", "arguments": {"tokens": 12500, "rate_per_1k": 0.0015}},
            }
        ),
    )
