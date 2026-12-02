import json
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException
from mcp.server.fastmcp.exceptions import ToolError

import mcp_server


def _run_sync(coro):
    """Step an async coroutine to completion without requiring a socketpair-backed event loop."""
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


def test_mcp_server_configuration():
    assert mcp_server.mcp.name == "AI-DOC_ASSISTANT_MCP"
    assert mcp_server.mcp.settings.json_response is True
    assert mcp_server.mcp.settings.host == "127.0.0.1"
    assert mcp_server.mcp.settings.port == 8000


def test_mcp_list_tools_registers_search_tool():
    tools = _run_sync(mcp_server.mcp.list_tools())
    tool_names = [tool.name for tool in tools]
    assert "search_tool" in tool_names

    search_tool_info = next(tool for tool in tools if tool.name == "search_tool")
    assert search_tool_info.description == "Search relevant document chunks."
    assert search_tool_info.inputSchema["required"] == ["q"]
    assert search_tool_info.inputSchema["properties"]["q"]["type"] == "string"
    assert search_tool_info.inputSchema["properties"]["k"]["type"] == "integer"
    assert search_tool_info.inputSchema["properties"]["k"]["default"] == 5


def test_search_tool_delegates_to_search_with_default_k():
    mock_chunks = [
        {"text": "Chunk A", "filename": "doc.pdf", "page": 1, "score": 0.91},
    ]
    with patch("mcp_server.search", new_callable=AsyncMock) as mock_search:
        mock_search.return_value = mock_chunks
        result = _run_sync(mcp_server.search_tool("what is FastAPI?"))

    mock_search.assert_awaited_once_with("what is FastAPI?", 5)
    assert result == mock_chunks


def test_search_tool_delegates_to_search_with_custom_k():
    mock_chunks = [
        {"text": "Chunk 1", "filename": "a.pdf", "page": 1, "score": 0.95},
        {"text": "Chunk 2", "filename": "b.pdf", "page": 2, "score": 0.87},
    ]
    with patch("mcp_server.search", new_callable=AsyncMock) as mock_search:
        mock_search.return_value = mock_chunks
        result = _run_sync(mcp_server.search_tool(q="vector search", k=2))

    mock_search.assert_awaited_once_with("vector search", 2)
    assert result == mock_chunks


def test_mcp_call_tool_search_tool_returns_serialized_chunks():
    mock_chunks = [
        {"text": "Found text", "filename": "report.pdf", "page": 3, "score": 0.88},
    ]
    with patch("mcp_server.search", new_callable=AsyncMock) as mock_search:
        mock_search.return_value = mock_chunks
        content_blocks = _run_sync(
            mcp_server.mcp.call_tool("search_tool", {"q": "revenue", "k": 3})
        )

    mock_search.assert_awaited_once_with("revenue", 3)
    assert len(content_blocks) == 1
    assert content_blocks[0].type == "text"
    assert json.loads(content_blocks[0].text) == mock_chunks[0]


def test_mcp_call_tool_empty_results():
    with patch("mcp_server.search", new_callable=AsyncMock) as mock_search:
        mock_search.return_value = []
        content_blocks = _run_sync(
            mcp_server.mcp.call_tool("search_tool", {"q": "missing topic"})
        )

    mock_search.assert_awaited_once_with("missing topic", 5)
    assert content_blocks == []


def test_mcp_call_tool_unknown_tool_raises_tool_error():
    with pytest.raises(ToolError):
        _run_sync(mcp_server.mcp.call_tool("nonexistent_tool", {}))


def test_mcp_call_tool_propagates_validation_error():
    with patch("mcp_server.search", new_callable=AsyncMock) as mock_search:
        mock_search.side_effect = HTTPException(
            status_code=422, detail="Search query cannot be empty"
        )
        with pytest.raises(ToolError, match="Search query cannot be empty"):
            _run_sync(mcp_server.mcp.call_tool("search_tool", {"q": ""}))
