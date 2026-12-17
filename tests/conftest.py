import pytest

from queuesim.engine import Engine
from queuesim.reference import ReferenceEngine


@pytest.fixture(params=[ReferenceEngine, Engine], ids=["reference", "cpp"])
def engine_class(request):
    return request.param
