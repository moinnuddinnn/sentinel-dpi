import torch

from risk.cortex.graph.sample import create_sample_graph
from risk.cortex.models.factory import create_model
from risk.cortex.inference.checkpoint import load_checkpoint


def test_checkpoint_roundtrip(tmp_path):
    graph = create_sample_graph()

    model = create_model("hgt", hidden_dim=16)
    model.eval()

    path = tmp_path / "hgt.pt"

    torch.save({
        "model_name": "hgt",
        "hidden_dim": 16,
        "history_window": 64,
        "state_dict": model.state_dict(),
        "calibration": {
            "scale": 1.0,
            "bias": 0.0,
        },
        "review_threshold": 0.5,
    }, path)

    restored, checkpoint = load_checkpoint(path)

    with torch.no_grad():
        original = model(graph)
        reconstructed = restored(graph)

    torch.testing.assert_close(
        original,
        reconstructed,
    )

    assert checkpoint["model_name"] == "hgt"
    assert not restored.training
