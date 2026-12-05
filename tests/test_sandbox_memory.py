from src.agent_smith.models.sandbox_config import SandboxConfig
from src.agent_smith.sandbox.worker import SandboxWorker


class TestSandboxMemoryLimit:
    """Tests for M2-08: memory limit enforcement and recovery."""

    def test_acceptance_criteria_huge_string_allocation_blocked_and_recovers(
        self,
    ) -> None:
        """Acceptance criteria:
        `x = 'a' * 10**10` terminates with an explicit warning and the sandbox
        remains available for subsequent commands.
        """
        with SandboxWorker() as worker:
            res_oom = worker.execute("x = 'a' * 10**10")
            assert res_oom.success is False
            assert res_oom.memory_exceeded is True
            assert res_oom.error is not None
            assert "MemoryError" in res_oom.error
            assert "512 MB" in res_oom.error

            # Sandbox remains available immediately afterwards
            assert worker.is_alive is True
            res_after = worker.execute("y = 21 * 2\nprint(y)")
            assert res_after.success is True
            assert res_after.stdout.strip() == "42"

    def test_incremental_loop_allocation_exceeding_max_memory_mb_blocked(
        self,
    ) -> None:
        """Incremental memory growth inside a loop is caught when exceeding
        `max_memory_mb`, and the sandbox remains usable afterwards.
        """
        config = SandboxConfig(max_memory_mb=16)
        with SandboxWorker(config=config) as worker:
            # Allocate ~1 MB chunks in a loop until exceeding 16 MB
            res = worker.execute(
                "chunks = []\n"
                "chunk_size = 1024 * 1024\n"
                "for _ in range(40):\n"
                "    chunks.append('x' * chunk_size)\n"
            )
            assert res.success is False
            assert res.memory_exceeded is True
            assert res.error is not None
            assert "MemoryError" in res.error
            assert "16 MB" in res.error

            # Reset/reuse worker cleanly
            worker.reset_namespace()
            res_ok = worker.execute("print('sandbox alive')")
            assert res_ok.success is True
            assert res_ok.stdout.strip() == "sandbox alive"

    def test_worker_crash_or_oom_kill_relaunches_and_warns_llm(self) -> None:
        """If the child process dies abruptly (e.g. OS OOM killer / SIGKILL),
        the parent catches the broken pipe, relaunches the worker, and returns
        a clear MemoryError notice so the sandbox stays available.
        """
        with SandboxWorker() as worker:
            worker.start()
            assert worker._process is not None
            assert worker._parent_conn is not None

            # Simulate an abrupt OS kill of the child process while a step runs
            worker._process.kill()
            worker._process.join(timeout=1.0)

            res = worker.execute("print('recovered after kill')")
            assert res.success is True
            assert res.stdout.strip() == "recovered after kill"
            assert worker.is_alive is True
