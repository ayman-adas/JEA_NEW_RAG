import pytest
import asyncio
from unittest.mock import MagicMock, patch

from src.core.cronjob import (
    CoreCronScheduler,
    CronTask,
    cleanup_cache_task,
    cleanup_old_logs_task,
    sync_tickets_task,
)


def test_cron_task_execution():
    call_counter = 0

    def sample_func():
        nonlocal call_counter
        call_counter += 1
        return {"count": call_counter}

    task = CronTask(
        name="test_task",
        func=sample_func,
        interval_sec=60,
        description="A test task",
    )

    assert task.last_status == "pending"
    assert task.run_count == 0

    report = task.execute()
    assert report == {"count": 1}
    assert task.last_status == "success"
    assert task.run_count == 1
    assert task.last_run is not None
    assert task.next_run == task.last_run + 60


def test_cron_task_error_handling():
    def failing_func():
        raise RuntimeError("Something failed")

    task = CronTask(
        name="fail_task",
        func=failing_func,
        interval_sec=10,
    )

    report = task.execute()
    assert report["status"] == "error"
    assert "Something failed" in report["error"]
    assert task.last_status == "error"
    assert task.last_error == "Something failed"


def test_scheduler_task_registration():
    scheduler = CoreCronScheduler(enabled=False)
    assert "sync_indexes" in scheduler.tasks
    assert "cleanup_cache" in scheduler.tasks
    assert "check_health" in scheduler.tasks
    assert "sync_tickets" in scheduler.tasks
    assert "cleanup_logs" in scheduler.tasks
    assert "sync_external_data" in scheduler.tasks


    custom_task = CronTask("custom", lambda: {"ok": True}, interval_sec=120)
    scheduler.register(custom_task)
    assert "custom" in scheduler.tasks

    scheduler.unregister("custom")
    assert "custom" not in scheduler.tasks


def test_scheduler_run_task():
    scheduler = CoreCronScheduler(enabled=False)
    executed = False

    def dummy():
        nonlocal executed
        executed = True
        return {"executed": True}

    scheduler.register(CronTask("dummy", dummy, 10))
    res = scheduler.run_task("dummy")
    assert executed is True
    assert res == {"executed": True}

    with pytest.raises(ValueError):
        scheduler.run_task("non_existent_task")


def test_cleanup_cache_task():
    result = cleanup_cache_task()
    assert result["status"] == "ok"
    assert "current_entries" in result


def test_sync_tickets_task():
    result = sync_tickets_task()
    assert result["status"] in ("ok", "skipped")


def test_cleanup_old_logs_task(tmp_path):
    # Test file cleanup logic
    test_file = tmp_path / "old.log"
    test_file.write_text("log content")

    with patch("src.core.cronjob.LOGS_DIR", tmp_path), patch("src.core.cronjob.CHUNKING_LOGS_DIR", tmp_path / "empty"):
        res = cleanup_old_logs_task(max_days=0)  # max_days=0 will prune files older than 0 sec
        assert res["status"] == "ok"


def test_scheduler_lifecycle():
    async def _test():
        scheduler = CoreCronScheduler(enabled=True)
        assert not scheduler._running

        await scheduler.start()
        assert scheduler._running
        assert scheduler._task_handle is not None

        await scheduler.stop()
        assert not scheduler._running
        assert scheduler._task_handle is None

    asyncio.run(_test())

