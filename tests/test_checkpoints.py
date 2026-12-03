import pytest
import torch

from brain_tumor.exceptions import CheckpointMismatchError, CheckpointNotFoundError
from brain_tumor.models import CNNANNHybrid, CustomCNN, TransferModel
from brain_tumor.utils import find_checkpoint, load_checkpoint, save_checkpoint


def test_roundtrip_gives_identical_outputs(tmp_path):
    torch.manual_seed(0)
    a = CustomCNN().eval()
    path = save_checkpoint(a, tmp_path / "m.pt", {"seed": 1})
    assert path.with_suffix(".json").is_file()
    b = load_checkpoint(CustomCNN(), path).eval()
    x = torch.randn(2, 1, 64, 64)
    assert torch.allclose(a(x), b(x))


def test_transfer_alias_keys_are_accepted(tmp_path):
    m = TransferModel("mobilenet_v2", pretrained=False)
    path = save_checkpoint(m, tmp_path / "t.pt")
    load_checkpoint(TransferModel("mobilenet_v2", pretrained=False), path)  # must not raise


def test_transfer_checkpoint_without_alias_keys_loads_and_matches(tmp_path):
    """Loading ``net.*`` already sets the aliased head tensors, so absent ``head.*`` keys are harmless."""
    torch.manual_seed(0)
    src = TransferModel("mobilenet_v2", pretrained=False).eval()
    stripped = {k: v for k, v in src.state_dict().items() if not k.startswith("head.")}
    torch.save(stripped, tmp_path / "nohead.pt")
    dst = load_checkpoint(TransferModel("mobilenet_v2", pretrained=False), tmp_path / "nohead.pt").eval()
    x = torch.randn(1, 3, 64, 64)
    assert torch.allclose(src(x), dst(x), atol=1e-6)


def test_alias_tolerance_does_not_hide_real_missing_keys(tmp_path):
    src = TransferModel("mobilenet_v2", pretrained=False)
    broken = {k: v for k, v in src.state_dict().items() if not k.startswith("net.features.0.")}
    torch.save(broken, tmp_path / "broken.pt")
    with pytest.raises(CheckpointMismatchError, match="missing keys"):
        load_checkpoint(TransferModel("mobilenet_v2", pretrained=False), tmp_path / "broken.pt")


def test_missing_keys_are_refused(tmp_path):
    """Regression test: the old app silently ran the hybrid with random conv layers."""
    flat_state = {k.replace("encoder.", "", 1): v for k, v in CNNANNHybrid().state_dict().items()}
    torch.save(flat_state, tmp_path / "wrong.pt")
    with pytest.raises(CheckpointMismatchError, match="missing keys"):
        load_checkpoint(CNNANNHybrid(), tmp_path / "wrong.pt")


def test_wrong_architecture_is_refused(tmp_path):
    save_checkpoint(CustomCNN(), tmp_path / "cnn.pt")
    with pytest.raises(CheckpointMismatchError):
        load_checkpoint(CNNANNHybrid(), tmp_path / "cnn.pt")


def test_missing_and_corrupt_files(tmp_path):
    with pytest.raises(CheckpointNotFoundError):
        load_checkpoint(CustomCNN(), tmp_path / "nope.pt")
    (tmp_path / "bad.pt").write_bytes(b"garbage")
    with pytest.raises(CheckpointMismatchError, match="Could not read"):
        load_checkpoint(CustomCNN(), tmp_path / "bad.pt")


def test_wrapped_state_dict_is_unwrapped(tmp_path):
    m = CustomCNN()
    torch.save({"state_dict": m.state_dict()}, tmp_path / "w.pt")
    load_checkpoint(CustomCNN(), tmp_path / "w.pt")


def test_find_checkpoint_priority_and_error(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (b / "x.pt").write_bytes(b"1")
    assert find_checkpoint([a, b], ["x.pt"]) == b / "x.pt"
    (a / "y.pt").write_bytes(b"1")
    assert find_checkpoint([a, b], ["x.pt", "y.pt"]) == a / "y.pt"  # earlier directory wins
    with pytest.raises(CheckpointNotFoundError, match="Looked in"):
        find_checkpoint([a], ["zzz.pt"])
