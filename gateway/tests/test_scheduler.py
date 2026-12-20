"""Direct tests for the gateway queue (`scheduler.Scheduler`).

`test_gateway.py` covers the queue only through HTTP. These tests pin the
rules themselves — 1-based positions, the wait estimate, the `queue_max`
bound, one active job per owner, and what cancelling refunds — with no
fleet, database, or network: the scheduler only reads `fleet.online` and
calls `usage.refund`, so both are small fakes here.
"""

import asyncio

import pytest

from config import Settings
from scheduler import AlreadyActive, Job, QueueFull, Scheduler

IP = "203.0.113.10"  # TEST-NET-3, reserved for documentation
DAY = "2026-01-01"


class FakeFleet:
    """Only `online` is read by the scheduler's wait estimate."""

    def __init__(self, online=1):
        self.online = online


class FakeUsage:
    """Records refunds instead of touching a database."""

    def __init__(self):
        self.refunds = []

    def refund(self, owner, did, ip, day):
        self.refunds.append((owner, did, ip, day))


def make_scheduler(queue_max=60, online=1):
    usage = FakeUsage()
    scheduler = Scheduler(Settings(queue_max=queue_max), FakeFleet(online), usage)
    return scheduler, usage


async def submit(scheduler, owner):
    return await scheduler.submit(owner, f"did-{owner}", IP, DAY, {"owner": owner})


def test_submit_queues_job_and_marks_owner_active():
    scheduler, _ = make_scheduler()

    async def scenario():
        job = await submit(scheduler, "alice")
        other = await submit(scheduler, "bob")

        assert job.status == "queued"
        assert job.owner == "alice"
        assert job.payload == {"owner": "alice"}
        assert job.id != other.id
        assert scheduler.q == [job, other]
        assert scheduler.active == {"alice": job.id, "bob": other.id}
        assert scheduler.jobs[job.id] is job

    asyncio.run(scenario())


def test_position_is_one_based_and_zero_when_not_queued():
    scheduler, _ = make_scheduler()

    async def scenario():
        first = await submit(scheduler, "alice")
        second = await submit(scheduler, "bob")
        third = await submit(scheduler, "carol")

        assert scheduler.position(first) == 1
        assert scheduler.position(second) == 2
        assert scheduler.position(third) == 3
        assert scheduler.position(None) == 0

        unknown = Job(
            id="no-such-job",
            owner="mallory",
            did="did-mallory",
            ip=IP,
            day=DAY,
            payload={},
            created=0.0,
        )
        assert scheduler.position(unknown) == 0

        # A running job has left the queue, so it has no position and
        # everyone behind it moves up.
        scheduler.q.remove(first)
        first.status = "running"
        assert scheduler.position(first) == 0
        assert scheduler.position(second) == 1
        assert scheduler.position(third) == 2

    asyncio.run(scenario())


def test_wait_seconds_for_queued_jobs_and_a_new_arrival():
    scheduler, _ = make_scheduler()

    async def scenario():
        # Empty queue, default 60s average, one worker online: a new
        # arrival waits for its own job.
        assert scheduler.wait_seconds(None) == 60

        first = await submit(scheduler, "alice")
        second = await submit(scheduler, "bob")

        assert scheduler.wait_seconds(first) == 60
        assert scheduler.wait_seconds(second) == 120
        # A new arrival queues behind both of them.
        assert scheduler.wait_seconds(None) == 180

    asyncio.run(scenario())


def test_wait_seconds_divides_by_online_workers():
    scheduler, _ = make_scheduler(online=2)

    async def scenario():
        await submit(scheduler, "alice")
        await submit(scheduler, "bob")
        third = await submit(scheduler, "carol")

        # Three jobs ahead of completion at 60s each, two workers.
        assert scheduler.wait_seconds(third) == 90
        assert scheduler.wait_seconds(None) == 120

    asyncio.run(scenario())


def test_wait_seconds_without_workers_uses_learned_average():
    scheduler, _ = make_scheduler(online=0)
    scheduler.avg_seconds = 30.0

    async def scenario():
        job = await submit(scheduler, "alice")

        # No workers online must not divide by zero: the estimate falls
        # back to a single worker at the learned average.
        assert scheduler.wait_seconds(job) == 30
        assert scheduler.wait_seconds(None) == 60

        # The estimate never drops below a second.
        scheduler.avg_seconds = 0.2
        assert scheduler.wait_seconds(job) == 1

    asyncio.run(scenario())


def test_submit_rejects_with_queue_full_at_queue_max():
    scheduler, _ = make_scheduler(queue_max=2)

    async def scenario():
        await submit(scheduler, "alice")
        await submit(scheduler, "bob")

        with pytest.raises(QueueFull):
            await submit(scheduler, "carol")

        # The rejected job was not queued or marked active.
        assert [job.owner for job in scheduler.q] == ["alice", "bob"]
        assert "carol" not in scheduler.active

    asyncio.run(scenario())


def test_running_job_does_not_count_toward_queue_max():
    scheduler, _ = make_scheduler(queue_max=1)

    async def scenario():
        first = await submit(scheduler, "alice")
        scheduler.q.remove(first)
        first.status = "running"

        second = await submit(scheduler, "bob")
        assert scheduler.position(second) == 1

    asyncio.run(scenario())


def test_submit_rejects_second_active_job_for_same_owner():
    scheduler, _ = make_scheduler()

    async def scenario():
        await submit(scheduler, "alice")

        with pytest.raises(AlreadyActive):
            await submit(scheduler, "alice")

        assert [job.owner for job in scheduler.q] == ["alice"]

    asyncio.run(scenario())


def test_already_active_takes_precedence_over_queue_full():
    scheduler, _ = make_scheduler(queue_max=1)

    async def scenario():
        await submit(scheduler, "alice")

        # The queue is also full, but the owner check runs first.
        with pytest.raises(AlreadyActive):
            await submit(scheduler, "alice")

    asyncio.run(scenario())


def test_cancel_queued_job_refunds_and_frees_the_owner():
    scheduler, usage = make_scheduler()

    async def scenario():
        await submit(scheduler, "alice")
        cancelled = await submit(scheduler, "bob")
        third = await submit(scheduler, "carol")

        assert await scheduler.cancel(cancelled.id, "bob") is True

        assert cancelled.status == "cancelled"
        assert usage.refunds == [("bob", "did-bob", IP, DAY)]
        assert "bob" not in scheduler.active
        assert scheduler.position(third) == 2

        # Cancelling again is a no-op and does not refund twice.
        assert await scheduler.cancel(cancelled.id, "bob") is False
        assert usage.refunds == [("bob", "did-bob", IP, DAY)]

        # The owner is free to submit again, at the back of the queue.
        resubmitted = await submit(scheduler, "bob")
        assert scheduler.position(resubmitted) == 3

    asyncio.run(scenario())


def test_cancel_unknown_job_or_wrong_owner_does_nothing():
    scheduler, usage = make_scheduler()

    async def scenario():
        job = await submit(scheduler, "alice")

        assert await scheduler.cancel("no-such-job", "alice") is False
        assert await scheduler.cancel(job.id, "mallory") is False

        assert job.status == "queued"
        assert scheduler.position(job) == 1
        assert scheduler.active == {"alice": job.id}
        assert usage.refunds == []

    asyncio.run(scenario())


def test_cancel_running_job_is_refused_without_refund():
    scheduler, usage = make_scheduler()

    async def scenario():
        job = await submit(scheduler, "alice")
        scheduler.q.remove(job)
        job.status = "running"

        assert await scheduler.cancel(job.id, "alice") is False

        assert job.status == "running"
        assert scheduler.active == {"alice": job.id}
        assert usage.refunds == []

        # Still active, so the owner cannot queue a second job either.
        with pytest.raises(AlreadyActive):
            await submit(scheduler, "alice")

    asyncio.run(scenario())
