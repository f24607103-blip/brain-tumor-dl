import numpy as np
import pytest
import torch
import torch.nn.functional as F

from brain_tumor.explain import GradCAM, binarize, bootstrap_ci, evaluate_localization, heatmap_metrics
from brain_tumor.models import CNNANNHybrid, CustomCNN, build_model, get_spec


def test_cam_shape_range_and_class_selection():
    torch.manual_seed(0)
    model = CNNANNHybrid().eval()
    layer = get_spec("cnn_ann_hybrid").gradcam_layer(model)
    x = torch.randn(2, 1, 64, 64)
    with GradCAM(model, layer) as g:
        cam, logits, idx = g(x)
        cam2, _, idx2 = g(x, class_idx=torch.tensor([0, 1]))
    assert cam.shape == (2, 64, 64) and cam.min() >= 0 and cam.max() <= 1
    assert torch.equal(idx, logits.argmax(1)) and idx2.tolist() == [0, 1]
    assert cam2.shape == cam.shape


def test_hooks_are_removed_after_use():
    """Regression: the original implementation leaked a hook on every call."""
    model = CustomCNN().eval()
    layer = model.features[-1]
    for _ in range(3):
        with GradCAM(model, layer) as g:
            g(torch.randn(1, 1, 64, 64))
    assert len(layer._forward_hooks) == 0
    g = GradCAM(model, layer)
    g.remove()
    g.remove()  # idempotent
    with pytest.raises(RuntimeError, match="closed"):
        g(torch.randn(1, 1, 64, 64))


def test_matches_original_full_backward_hook_implementation():
    class Original:  # the notebook/app logic, verbatim
        def __init__(self, model, layer):
            self.model = model
            layer.register_forward_hook(lambda m, i, o: setattr(self, "a", o.detach()))
            layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "g", go[0].detach()))

        def __call__(self, x):
            self.model.zero_grad()
            logits = self.model(x)
            idx = logits.argmax(1)
            logits.gather(1, idx.view(-1, 1)).sum().backward()
            cam = F.relu((self.g.mean(dim=(2, 3), keepdim=True) * self.a).sum(1))
            cam = F.interpolate(cam.unsqueeze(1), size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
            cam = cam - cam.amin(dim=(1, 2), keepdim=True)
            return cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)

    torch.manual_seed(2)
    model = build_model("resnet50").eval()
    layer = get_spec("resnet50").gradcam_layer(model)
    x = torch.randn(2, 3, 112, 112)
    ref = Original(model, layer)(x)
    with GradCAM(model, layer) as g:
        new, _, _ = g(x)
    assert torch.allclose(ref, new, atol=1e-6)


def test_layer_outside_forward_pass_gives_clear_error():
    model = CustomCNN().eval()
    unused = torch.nn.Conv2d(1, 1, 3)
    with GradCAM(model, unused) as g, pytest.raises(RuntimeError, match="captured no"):
        g(torch.randn(1, 1, 64, 64))


def test_heatmap_metrics_perfect_and_disjoint():
    mask = np.zeros((20, 20))
    mask[5:10, 5:10] = 1
    cam = mask.copy()
    iou, chance, hit, area = heatmap_metrics(cam, mask, mode="fixed", threshold=0.5)
    assert iou == pytest.approx(1.0) and hit and area == pytest.approx(25 / 400) and chance < iou
    wrong = np.zeros((20, 20))
    wrong[15:19, 15:19] = 1
    iou2, _, hit2, _ = heatmap_metrics(wrong, mask)
    assert iou2 == 0 and not hit2


def test_binarize_modes():
    cam = np.linspace(0, 1, 100).reshape(10, 10)
    assert binarize(cam, "fixed", 0.5).sum() == 50  # values k/99 > 0.5  <=>  k >= 50
    assert binarize(cam, "percentile", percentile=90).sum() == 10
    with pytest.raises(ValueError):
        binarize(cam, "bogus")


def test_bootstrap_ci():
    lo, hi = bootstrap_ci(np.array([0.2, 0.4, 0.6, 0.8]), n_boot=500)
    assert 0.2 <= lo <= 0.5 <= hi <= 0.8
    assert all(np.isnan(v) for v in bootstrap_ci(np.array([])))


def test_evaluate_localization_columns(synthetic_data):
    from brain_tumor.data.preprocessing import to_model_input

    X, M, y = synthetic_data["test"]
    model = CustomCNN().eval()
    df = evaluate_localization(
        model,
        model.features[-1],
        X[:4],
        M[:4],
        y[:4],
        lambda im: to_model_input(im, 1),
        torch.device("cpu"),
        correct_only=False,
    )
    assert len(df) == 4 and {"iou", "chance_iou", "pointing_hit", "area_frac"} <= set(df.columns)
