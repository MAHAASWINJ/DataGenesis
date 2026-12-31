import os
import tempfile

# Isolate every test run from the user's workspace before anything reads the settings.
_HOME = tempfile.mkdtemp(prefix="dg-test-")
os.environ.update(DG_HOME=_HOME, DG_DATABASE_URL=os.environ.get("DG_TEST_DATABASE_URL", ""),
                  DG_MLFLOW_ENABLED="false", DG_LOG_LEVEL="ERROR")

import numpy as np
import pytest

from datagenesis.config import AugmentConfig, CorruptionConfig, EvolutionConfig, TrainConfig, settings
from datagenesis.data.corrupt import corrupt
from datagenesis.data.ingest import ingest
from datagenesis.data.sources import digits
from datagenesis.data.versions import VersionStore
from datagenesis.logs import configure

configure("ERROR")


@pytest.fixture(scope="session")
def home():
    return settings().home


@pytest.fixture(scope="session")
def store(home):
    return VersionStore(home)


@pytest.fixture(scope="session")
def root(store):
    """Real handwritten digits (bundled with scikit-learn): the small test dataset."""
    return ingest(store, digits())


@pytest.fixture(scope="session")
def damaged(store, root):
    return corrupt(store, root, CorruptionConfig(pool_size=600, imbalance_ratio=3, label_noise=0.15, duplicate_fraction=0.1, seed=1))


@pytest.fixture
def tiny_train():
    return TrainConfig(width=4, steps=12, batch_size=16, eval_every=4, checkpoint_every=4, flip=False, crop_pad=1)


@pytest.fixture
def tiny_evolution(tiny_train):
    return EvolutionConfig(initial_size=100, add_per_round=40, rounds=2, rollback=False, train=tiny_train,
                           augment=AugmentConfig(enabled=True, min_confidence=0.0))


@pytest.fixture
def rng():
    return np.random.default_rng(0)
