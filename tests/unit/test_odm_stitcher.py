from unittest.mock import AsyncMock

import pytest

from bv_autonomy.components.stitcher import odm_stitcher


@pytest.fixture
def docker(monkeypatch):
    """Stands in for the docker command, which finds the image unless a test says otherwise."""
    process = AsyncMock(returncode=0)
    process.communicate.return_value = (None, b"")
    monkeypatch.setattr(odm_stitcher.asyncio, "create_subprocess_exec", AsyncMock(return_value=process))
    return process


async def test_it_starts_when_docker_has_odm(docker, tmp_path):
    await odm_stitcher.OdmStitcher(tmp_path).start()


async def test_it_wont_start_without_odm_and_says_why(docker, tmp_path):
    docker.returncode = 1
    docker.communicate.return_value = (None, b"No such image: opendronemap/odm\n")
    with pytest.raises(RuntimeError, match="No such image: opendronemap/odm$"):
        await odm_stitcher.OdmStitcher(tmp_path).start()
