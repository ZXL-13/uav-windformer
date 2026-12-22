import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.inference import WindPredictor, prepare_data  # noqa: E402

DATA_PATH = ROOT / "data" / "wind_sample.csv"
CKPT_PATH = ROOT / "outputs" / "windformer.pt"


@pytest.fixture(scope="session")
def data_path() -> str:
    return str(DATA_PATH)


@pytest.fixture(scope="session")
def prepared():
    return prepare_data(DATA_PATH, split_mode="session")


@pytest.fixture(scope="session")
def predictor() -> WindPredictor:
    return WindPredictor.load(CKPT_PATH)
