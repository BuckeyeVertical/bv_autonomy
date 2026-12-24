import asyncio

import pytest

from bv_autonomy.components.camera.newest import Newest


async def test_only_the_newest_item_is_kept_and_it_is_taken_once():
    newest = Newest()
    newest.put(1)
    newest.put(2)
    assert await newest.take(timeout=0) == 2
    assert await newest.take(timeout=0.001) is None
    assert newest.count == 2


async def test_taking_waits_for_the_next_item():
    newest = Newest()
    taking = asyncio.create_task(newest.take())
    await asyncio.sleep(0.001)
    assert not taking.done()
    newest.put(1)
    assert await asyncio.wait_for(taking, 2) == 1


async def test_anyone_can_wait_for_the_next_item_without_taking_it():
    newest = Newest()
    newest.put(1)
    waiting = [asyncio.create_task(newest.next(timeout=2)) for _ in range(2)]
    await asyncio.sleep(0.001)
    assert not any(task.done() for task in waiting)
    newest.put(2)
    assert await asyncio.gather(*waiting) == [2, 2]
    assert await newest.take(timeout=0) == 2
    assert await newest.next(timeout=0.001) is None


async def test_clearing_forgets_an_item_that_was_not_taken():
    newest = Newest()
    newest.put(1)
    newest.clear()
    assert await newest.take(timeout=0.001) is None


async def test_taking_can_be_cancelled_just_as_an_item_arrives():
    newest = Newest()
    taking = asyncio.create_task(newest.take(timeout=5))
    await asyncio.sleep(0.001)
    newest.put(1)
    await asyncio.sleep(0)
    taking.cancel()
    with pytest.raises(asyncio.CancelledError):
        await taking
