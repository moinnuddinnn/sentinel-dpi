import pytest
import torch

from risk.cortex.data.dataset import DPIGraphDataset
from risk.cortex.data.simulator import simulate
from risk.cortex.data.temporal import prepare_stream
from risk.cortex.models.multitask import MultiTaskChronos

from risk.cortex.explainability.context import (
    clone_frame,
    clone_memory,
    score,
)

torch.set_num_threads(2)


def prism_fixture():
    stream = prepare_stream(
        DPIGraphDataset(
            simulate(),
            target_indices=range(4),
            history_window=4,
        )
    )

    model = MultiTaskChronos(hidden_dim=8)
    model.eval()

    return model, stream


def test_graph_clone():
    _, stream = prism_fixture()

    frame = stream.frames[0]
    cloned = clone_frame(frame)

    cloned.graph["citizen"].x.zero_()

    assert not torch.equal(
        frame.graph["citizen"].x,
        cloned.graph["citizen"].x,
    )


def test_memory_clone():
    memory = {
        ("citizen", "c1"): (
            torch.ones(8), 1000
        )
    }

    copied = clone_memory(memory)

    copied[("citizen", "c1")][0].zero_()

    assert memory[("citizen", "c1")][0].sum() == 8


def test_scoring_does_not_update_memory():
    model, stream = prism_fixture()

    memory = {}

    first = score(model, stream.frames[0], memory)
    second = score(model, stream.frames[0], memory)

    assert first == second
    assert memory == {}


def test_training_mode_rejected():
    model, stream = prism_fixture()

    model.train()

    with pytest.raises(ValueError):
        score(model, stream.frames[0], {})
