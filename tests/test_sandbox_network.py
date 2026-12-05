import pytest

from src.agent_smith.models.sandbox_config import SandboxConfig
from src.agent_smith.sandbox.worker import SandboxWorker


class TestSandboxNetworkGuard:
    """Tests for M2-06: network block via sys.addaudithook and MCP tools."""

    def test_socket_import_blocked_by_default_allowlist(self) -> None:
        """By default, importing `socket` or `urllib.request` is blocked."""
        with SandboxWorker() as worker:
            res_sock = worker.execute("import socket")
            assert res_sock.success is False
            assert res_sock.error is not None
            assert "SandboxImportError" in res_sock.error

            res_urllib = worker.execute("import urllib.request")
            assert res_urllib.success is False
            assert res_urllib.error is not None
            assert "SandboxImportError" in res_urllib.error

    @pytest.mark.parametrize(
        "code_snippet,expected_event",
        [
            (
                "import socket\n"
                "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n",
                "socket.__new__",
            ),
            (
                "import socket\n"
                "socket.getaddrinfo('example.com', 80)\n",
                "socket.getaddrinfo",
            ),
            (
                "import socket\n"
                "socket.gethostbyname('localhost')\n",
                "socket.gethostbyname",
            ),
            (
                "import socket\n"
                "socket.gethostname()\n",
                "socket.gethostname",
            ),
            (
                "import urllib.request\n"
                "urllib.request.urlopen('http://127.0.0.1:8000')\n",
                "urllib.Request",
            ),
            (
                "import http.client\n"
                "conn = http.client.HTTPConnection('127.0.0.1', 8000)\n"
                "conn.connect()\n",
                "http.client.connect",
            ),
        ],
    )
    def test_audit_hook_blocks_outbound_and_inbound_network_operations(
        self,
        code_snippet: str,
        expected_event: str,
    ) -> None:
        """Even if `socket`, `urllib.*`, or `http.*` are in authorized_imports,
        the `NetworkAuditGuard` audit hook blocks every socket/HTTP operation.
        """
        config = SandboxConfig(
            authorized_imports=[
                "socket",
                "urllib",
                "urllib.*",
                "http",
                "http.*",
            ]
        )
        with SandboxWorker(config=config) as worker:
            res = worker.execute(code_snippet)
            assert res.success is False
            assert res.error is not None
            assert "SandboxSecurityError" in res.error
            assert "Network access is disabled" in res.error
            assert expected_event in res.error

    def test_audit_hook_blocks_connect_and_bind_on_preexisting_socket(
        self,
    ) -> None:
        """Verify `socket.connect` and `socket.bind` events are denied."""
        config = SandboxConfig(authorized_imports=["sys"])
        with SandboxWorker(config=config) as worker:
            res_connect = worker.execute(
                "import sys\n"
                "sys.audit('socket.connect', None, ('127.0.0.1', 80))\n"
            )
            assert res_connect.success is False
            assert res_connect.error is not None
            assert "SandboxSecurityError" in res_connect.error
            assert "socket.connect" in res_connect.error

            res_bind = worker.execute(
                "import sys\n"
                "sys.audit('socket.bind', None, ('0.0.0.0', 8080))\n"
            )
            assert res_bind.success is False
            assert res_bind.error is not None
            assert "SandboxSecurityError" in res_bind.error
            assert "socket.bind" in res_bind.error

    def test_mcp_tools_still_work_via_parent_while_network_is_blocked(
        self,
    ) -> None:
        """MCP tool proxies execute in the parent process over the IPC pipe
        even when the child process has `NetworkAuditGuard` enforced.
        """

        def mcp_fetch_tool(endpoint: str) -> str:
            # Simulates an MCP tool running in the parent process (which could
            # communicate over stdio or streamable HTTP with an MCP server).
            return f"mcp_response_from:{endpoint}"

        config = SandboxConfig(authorized_imports=["socket", "json"])
        with SandboxWorker(
            config=config,
            tools={"mcp_fetch": mcp_fetch_tool},
        ) as worker:
            # 1. Direct network call from LLM code in child fails
            res_net = worker.execute(
                "import socket\n"
                "socket.getaddrinfo('localhost', 80)\n"
            )
            assert res_net.success is False
            assert res_net.error is not None
            assert "SandboxSecurityError" in res_net.error

            # 2. Tool call delegated via parent pipe succeeds in the very next
            # step (and within the same block after catching or before)
            res_tool = worker.execute(
                "data = mcp_fetch('/testbed/status')\n"
                "print(data)\n"
            )
            assert res_tool.success is True
            assert (
                res_tool.stdout.strip() == "mcp_response_from:/testbed/status"
            )
