"""Direct tests for the gateway queue (`scheduler.Scheduler`).

`test_gateway.py` covers the queue only through HTTP. These tests pin the
rules themselves — 1-based positions, the wait estimate, the `queue_max`
bound, one active job per owner, and what cancelling refunds — with no
database or network: the HTTP client is never used by these paths, the
backends are just URLs marked healthy, and usage is a fake that records
refunds.
"""

import asyncio

import pytest

from config import Settings
from scheduler import AlreadyActive, Job, QueueFull, Scheduler

IP = "203.0.113.10"  # TEST-NET-3, reserved for documentation
DAY = "2026-01-01"


class FakeUsage:
    """Records refunds instead of touching a database."""

    def __init__(self):
        self.refunds = []

    def refund(self, owner, did, ip, day):
        self.refunds.append((owner, did, ip, day))


def make_scheduler(queue_max=60, online=1):
    backends = [f"http://gpu{i}:8811" for i in range(online)]
    usage = FakeUsage()
    scheduler = Scheduler(
        Settings(backends=backends, queue_max=queue_max), http=None, usage=usage
    )
    for backend in scheduler.backends:
        backend.ok = True
    return scheduler, usage


def make_job(owner):
    return Job(owner=owner, did=f"did-{owner}", ip=IP, day=DAY, body={"owner": owner})


def submit(scheduler, owner):
    job = make_job(owner)
    asyncio.run(scheduler.submit(job))
    return job


def test_submit_queues_job_and_marks_owner_active():
    scheduler, _ = make_scheduler()

    job = submit(scheduler, "alice")
    other = submit(scheduler, "bob")

    assert job.status == "queued"
    assert job.owner == "alice"
    assert job.body == {"owner": "alice"}
    assert job.id != other.id
    assert list(scheduler.q) == [job, other]
    assert scheduler.active == {"alice": job.id, "bob": other.id}
    assert scheduler.jobs[job.id] is job


def test_position_is_one_based_and_zero_when_not_queued():
    scheduler, _ = make_scheduler()
    first = submit(scheduler, "alice")
    second = submit(scheduler, "bob")
    third = submit(scheduler, "carol")

    assert scheduler.position(first) == 1
    assert scheduler.position(second) == 2
    assert scheduler.position(third) == 3
    assert scheduler.position(make_job("mallory")) == 0

    # A running job has left the queue, so it has no position and
    # everyone behind it moves up.
    scheduler.q.remove(first)
    first.status = "running"
    assert scheduler.position(first) == 0
    assert scheduler.position(second) == 1
    assert scheduler.position(third) == 2


def test_wait_seconds_for_queued_jobs_and_a_new_arrival():
    scheduler, _ = make_scheduler()

    # Empty queue, default 60s average, one backend online: a new
    # arrival waits for its own job.
    assert scheduler.wait_seconds() == 60

    first = submit(scheduler, "alice")
    second = submit(scheduler, "bob")

    assert scheduler.wait_seconds(first) == 60
    assert scheduler.wait_seconds(second) == 120
    # A new arrival queues behind both of them.
    assert scheduler.wait_seconds() == 180


def test_wait_seconds_divides_by_online_backends():
    scheduler, _ = make_scheduler(online=2)
    submit(scheduler, "alice")
    submit(scheduler, "bob")
    third = submit(scheduler, "carol")

    # Three jobs at the 60s average, spread over two backends.
    assert scheduler.wait_seconds(third) == 90
    assert scheduler.wait_seconds() == 120


def test_wait_seconds_without_backends_uses_learned_average():
    scheduler, _ = make_scheduler(online=0)
    scheduler.avg = 30.0
    job = submit(scheduler, "alice")

    # No backends online must not divide by zero: the estimate falls
    # back to a single backend at the learned average.
    assert scheduler.wait_seconds(job) == 30
    assert scheduler.wait_seconds() == 60


def test_submit_rejects_with_queue_full_at_queue_max():
    scheduler, _ = make_scheduler(queue_max=2)
    submit(scheduler, "alice")
    submit(scheduler, "bob")
    rejected = make_job("carol")

    with pytest.raises(QueueFull):
        asyncio.run(scheduler.submit(rejected))

    # The rejected job was not queued, marked active, or remembered.
    assert [job.owner for job in scheduler.q] == ["alice", "bob"]
    assert "carol" not in scheduler.active
    assert rejected.id not in scheduler.jobs


def test_running_job_does_not_count_toward_queue_max():
    scheduler, _ = make_scheduler(queue_max=1)
    first = submit(scheduler, "alice")
    scheduler.q.remove(first)
    first.status = "running"

    second = submit(scheduler, "bob")
    assert scheduler.position(second) == 1


def test_submit_rejects_second_active_job_for_same_owner():
    scheduler, _ = make_scheduler()
    first = submit(scheduler, "alice")

    with pytest.raises(AlreadyActive) as excinfo:
        submit(scheduler, "alice")

    # The error names the job that is already active, so the caller can
    # point the owner at it.
    assert excinfo.value.run_id == first.id
    assert [job.owner for job in scheduler.q] == ["alice"]


def test_already_active_takes_precedence_over_queue_full():
    scheduler, _ = make_scheduler(queue_max=1)
    submit(scheduler, "alice")

    # The queue is also full, but the owner check runs first.
    with pytest.raises(AlreadyActive):
        submit(scheduler, "alice")


def test_cancel_queued_job_refunds_and_frees_the_owner():
    scheduler, usage = make_scheduler()
    submit(scheduler, "alice")
    cancelled = submit(scheduler, "bob")
    third = submit(scheduler, "carol")

    assert scheduler.cancel(cancelled) is True

    assert cancelled.status == "cancelled"
    assert usage.refunds == [("bob", "did-bob", IP, DAY)]
    assert "bob" not in scheduler.active
    assert scheduler.position(third) == 2

    # Cancelling again is a no-op and does not refund twice.
    assert scheduler.cancel(cancelled) is False
    assert usage.refunds == [("bob", "did-bob", IP, DAY)]

    # The owner is free to submit again, at the back of the queue.
    resubmitted = submit(scheduler, "bob")
    assert scheduler.position(resubmitted) == 3


def test_cancel_running_job_is_refused_without_refund():
    scheduler, usage = make_scheduler()
    job = submit(scheduler, "alice")
    scheduler.q.remove(job)
    job.status = "running"

    assert scheduler.cancel(job) is False

    assert job.status == "running"
    assert scheduler.active == {"alice": job.id}
    assert usage.refunds == []

    # Still active, so the owner cannot queue a second job either.
    with pytest.raises(AlreadyActive):
        submit(scheduler, "alice")


def test_cancel_finished_job_is_refused_without_refund():
    scheduler, usage = make_scheduler()
    job = submit(scheduler, "alice")
    scheduler._finish(job, "done")

    assert scheduler.cancel(job) is False
    assert job.status == "done"
    assert "alice" not in scheduler.active
    assert usage.refunds == []
