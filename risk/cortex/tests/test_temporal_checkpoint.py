import torch

from risk.cortex.data.simulator import simulate
from risk.cortex.data.dataset import DPIGraphDataset
from risk.cortex.data.temporal import prepare_stream
from risk.cortex.models.chronos import ChronosHGT
from risk.cortex.inference.temporal_checkpoint import (
    load_temporal_checkpoint,
)


def test_temporal_checkpoint_roundtrip(tmp_path):
    stream = prepare_stream(
        DPIGraphDataset(
            simulate(),
            target_indices=range(3),
            history_window=4,
        )
    )

    model = ChronosHGT(hidden_dim=8)
    model.eval()

    path = tmp_path / "chronos.pt"

    torch.save({
        "model_name": "chronos_memory",
        "hidden_dim": 8,
        "history_window": 4,
        "use_memory": True,
        "state_dict": model.state_dict(),
        "calibration": {
            "scale": 1.0,
            "bias": 0.0,
        },
        "review_threshold": 0.5,
    }, path)

    restored, checkpoint = load_temporal_checkpoint(
        path
    )

    first_memory = {}
    second_memory = {}

    with torch.no_grad():
        for frame in stream.frames:
            first = model.step(frame, first_memory)

            second = restored.step(
                frame, second_memory
            )

            torch.testing.assert_close(
                first,
                second,
            )

    assert checkpoint["use_memory"]
    assert not restored.training
