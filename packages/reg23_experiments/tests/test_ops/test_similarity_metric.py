import pytest
import torch

import reg23_core
from reg23_experiments.experiments.helpers import string_to_sim_met
from reg23_experiments.ops import similarity_metric


def test_ncc():
    cuda_available = torch.cuda.is_available()

    # a = torch.tensor([1.56, 2.35, 3.361])
    # b = torch.tensor([1.7, 2.66, 3.11])
    a = torch.rand((100, 100), dtype=torch.float32)
    b = torch.rand((100, 100), dtype=torch.float32)
    vanilla_cpu = similarity_metric.ncc(a, b)
    cpu = reg23_core.normalised_cross_correlation(a, b)
    assert cpu.item() == pytest.approx(vanilla_cpu.item(), abs=1e-4)
    if cuda_available:
        vanilla_cuda = similarity_metric.ncc(a.cuda(), b.cuda())
        cuda = reg23_core.normalised_cross_correlation(a.cuda(), b.cuda())
        assert vanilla_cuda.item() == pytest.approx(vanilla_cpu.item(), abs=1e-4)
        assert cuda.item() == pytest.approx(vanilla_cpu.item(), abs=1e-4)

    b *= -1.
    vanilla_cpu = similarity_metric.ncc(a, b)
    cpu = reg23_core.normalised_cross_correlation(a, b)
    assert cpu.item() == pytest.approx(vanilla_cpu.item(), abs=1e-4)
    if cuda_available:
        vanilla_cuda = similarity_metric.ncc(a.cuda(), b.cuda())
        cuda = reg23_core.normalised_cross_correlation(a.cuda(), b.cuda())
        assert vanilla_cuda.item() == pytest.approx(vanilla_cpu.item(), abs=1e-4)
        assert cuda.item() == pytest.approx(vanilla_cpu.item(), abs=1e-4)

    b = torch.ones_like(a)
    vanilla_cpu = similarity_metric.ncc(a, b)
    cpu = reg23_core.normalised_cross_correlation(a, b)
    assert cpu.item() == pytest.approx(vanilla_cpu.item(), abs=1e-4)
    if cuda_available:
        vanilla_cuda = similarity_metric.ncc(a.cuda(), b.cuda())
        cuda = reg23_core.normalised_cross_correlation(a.cuda(), b.cuda())
        assert vanilla_cuda.item() == pytest.approx(vanilla_cpu.item(), abs=1e-4)
        assert cuda.item() == pytest.approx(vanilla_cpu.item(), abs=1e-4)


def skip_test_local_ncc():
    # cuda_available = torch.cuda.is_available()

    a = torch.rand((4, 4))
    b = a.clone()
    b[0:2, 2:4] *= -1.0
    b[2:4, 0:2] = 1.0
    res = similarity_metric.local_ncc(a, b, kernel_size=2)
    assert res.size() == torch.Size([])
    assert res.item() == pytest.approx(0.25 * (1.0 + -1.0 + 0.0 + 1.0))


def test_gradient_correlation():
    # cuda_available = torch.cuda.is_available()

    a = torch.rand((10, 10))
    b = torch.rand((10, 10))
    res = similarity_metric.gradient_correlation(a, b, gradient_method="sobel")
    res = similarity_metric.gradient_correlation(a, b, gradient_method="central_difference")

    b = torch.rand((100,))
    with pytest.raises(RuntimeError):
        res = similarity_metric.gradient_correlation(a, b)


def test_gradient_difference():
    a = torch.rand((10, 10))
    b = torch.rand((10, 10))
    res = similarity_metric.gradient_difference(a, b)

    w = torch.rand((10, 10))
    res = similarity_metric.gradient_difference(a, b, weights=w)

    b = torch.rand((100,))
    with pytest.raises(RuntimeError):
        res = similarity_metric.gradient_difference(a, b)


def test_mutual_information():
    a = torch.rand((3, 100, 100))

    b = a * 2.0
    res0 = similarity_metric.mutual_information(a, b, dim=(-2, -1))

    b = a * 2.0 + 0.5 * torch.rand_like(a)
    res1 = similarity_metric.mutual_information(a, b, dim=(-2, -1))
    assert((res1 < res0).all())

    b = a * 2.0 + 0.75 * torch.rand_like(a)
    res2 = similarity_metric.mutual_information(a, b, dim=(-2, -1))
    assert((res2 < res1).all())

    b = torch.rand_like(a)
    res3 = similarity_metric.mutual_information(a, b, dim=(-2, -1))
    assert((res3 < res2).all())



def test_mutual_information_tiny_weights():
    torch.manual_seed(0)
    a = 0.5 * torch.rand((1000,))
    b = 0.5 * torch.rand((1000,))
    # one value pair in its own bins, with a weight small enough that the product of the marginals underflows
    a[0] = 1.0
    b[0] = 1.0
    w = torch.ones_like(a)
    w[0] = 1e-30
    res = similarity_metric.mutual_information(a, b, weights=w)
    expected = similarity_metric.mutual_information(a.double(), b.double(), weights=w.double())
    assert res.item() == pytest.approx(expected.item(), abs=1e-4)


@pytest.mark.parametrize("weighted", [False, True])
def test_mutual_information_gradient_is_finite(weighted: bool):
    torch.manual_seed(0)
    a = torch.rand((50, 50), requires_grad=True)
    b = torch.rand((50, 50))
    w = torch.rand((50, 50)) if weighted else None
    similarity_metric.mutual_information(a, b, weights=w).backward()
    assert a.grad.isfinite().all()
    assert (a.grad != 0.0).any()


@pytest.mark.parametrize("value", [1.0, float("nan"), float("inf"), -float("inf")])
def test_mutual_information_degenerate_images(value: float):
    torch.manual_seed(0)
    a = torch.rand((3, 50, 50))
    b = a.clone()
    # a constant image, or an image of non-finite values, in one batch element only
    b[1] = value
    res = similarity_metric.mutual_information(a, b, dim=(-2, -1))
    assert res[1].item() == pytest.approx(0.0, abs=1e-5)
    assert res[0].item() == pytest.approx(similarity_metric.mutual_information(a[0], b[0]).item())
    assert res[2].item() > 1.0


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_mutual_information_single_non_finite_value(value: float):
    a = torch.rand((50, 50))
    b = a.clone()
    b[0, 0] = value
    assert similarity_metric.mutual_information(a, b).item() == 0.0


@pytest.mark.parametrize("value", [100.0, -100.0, float("nan"), float("inf")])
def test_mutual_information_ignores_zero_weighted_values(value: float):
    torch.manual_seed(0)
    a = torch.rand((50, 50))
    b = a + 0.3 * torch.rand((50, 50))
    w = torch.rand((50, 50))
    w[0, :] = 0.0
    expected = similarity_metric.mutual_information(a[1:], b[1:], weights=w[1:])
    a[0, :] = value
    b[0, :] = value
    res = similarity_metric.mutual_information(a, b, weights=w)
    assert res.item() == pytest.approx(expected.item(), abs=1e-5)


def test_mutual_information_zero_weights():
    a = torch.rand((2, 50, 50), requires_grad=True)
    b = torch.rand((2, 50, 50))
    w = torch.ones((2, 50, 50))
    w[0] = 0.0
    res = similarity_metric.mutual_information(a, b, weights=w, dim=(-2, -1))
    assert res[0].item() == 0.0
    assert res[1].item() > 0.0
    res.sum().backward()
    assert a.grad.isfinite().all()


def test_mutual_information_bin_counts():
    torch.manual_seed(0)
    a = torch.rand((50, 50))
    b = a + 0.3 * torch.rand((50, 50))
    # swapping the images along with their bin counts should make no difference
    res = similarity_metric.mutual_information(a, b, x_bins=16, y_bins=40)
    swapped = similarity_metric.mutual_information(b, a, x_bins=40, y_bins=16)
    assert res.item() == pytest.approx(swapped.item(), abs=1e-5)
    with pytest.raises(ValueError):
        similarity_metric.mutual_information(a, b, x_bins=1)
    with pytest.raises(ValueError):
        similarity_metric.mutual_information(a, b, y_bins=1)
    # the bin count given to the factory function should be used
    from_string = string_to_sim_met("mutual_information", mi_bin_count=16)(a, b)
    expected = similarity_metric.mutual_information(a, b, x_bins=16, y_bins=16)
    assert from_string.item() == pytest.approx(expected.item())
    assert from_string.item() != pytest.approx(similarity_metric.mutual_information(a, b).item())
