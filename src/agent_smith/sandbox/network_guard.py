import sys
from contextlib import contextmanager
from typing import Any, Iterator, Tuple

from src.agent_smith.sandbox.builtins_guard import SandboxSecurityError

# Prefix families of CPython audit events associated with networking.
_NETWORK_EVENT_PREFIXES = (
    "socket.",
    "urllib.",
    "http.",
    "ftplib.",
    "smtplib.",
    "poplib.",
    "imaplib.",
    "telnetlib.",
    "nntplib.",
)

# Explicit socket audit events emitted by CPython's `_socket` / `socket` module
_EXPLICIT_NETWORK_EVENTS = frozenset(
    {
        "socket.__new__",
        "socket.bind",
        "socket.connect",
        "socket.connect_ex",
        "socket.getaddrinfo",
        "socket.gethostbyaddr",
        "socket.gethostbyname",
        "socket.gethostbyname_ex",
        "socket.gethostname",
        "socket.getnameinfo",
        "socket.getservbyname",
        "socket.getservbyport",
        "socket.sendmsg",
        "socket.sendto",
        "socket.sethostname",
        "urllib.Request",
        "http.client.connect",
        "http.client.send",
    }
)


class NetworkAuditGuard:
    """Process-level network guard powered by `sys.addaudithook`.

    When active (`with guard.enforce():`), any outbound or inbound network
    operation (including `socket.__new__`, `socket.connect`, `socket.bind`,
    `socket.getaddrinfo`, `socket.sendto`, `urllib.Request`, `http.client.*`,
    etc.) inside the sandbox child process is denied with
    `SandboxSecurityError`.

    Because the audit hook is installed only in the sandbox child process,
    the parent process (which hosts the MCP client and tool execution)
    retains full access to IPC pipes and network sockets.
    """

    def __init__(self) -> None:
        self._active: bool = False
        self._installed: bool = False

    def install(self) -> None:
        """Register the network audit hook with `sys.addaudithook` once."""
        if not self._installed:
            sys.addaudithook(self._audit_hook)
            self._installed = True

    @contextmanager
    def enforce(self) -> Iterator[None]:
        """Enable network audit enforcement for the enclosed block."""
        prev = self._active
        self._active = True
        try:
            yield
        finally:
            self._active = prev

    def _audit_hook(self, event: str, args: Tuple[Any, ...]) -> None:
        if not self._active:
            return

        if event in _EXPLICIT_NETWORK_EVENTS or event.startswith(
            _NETWORK_EVENT_PREFIXES
        ):
            raise SandboxSecurityError(
                f"Network access is disabled inside the sandbox "
                f"(blocked audit event '{event}')."
            )
