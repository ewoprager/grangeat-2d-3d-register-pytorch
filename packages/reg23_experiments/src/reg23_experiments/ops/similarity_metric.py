"""
Similarity metrics to use for image registration.

All similarity metrics take exactly two positional arguments: xs and ys. They must be tensors that are broadcastable
together.

All similarity metrics optionally take the keyword argument 'weights' which is a tensor or None by default. If given,
xs, ys and weights must be broadcastable together.
"""

import logging
from typing import Literal

import torch

__all__ = ["ncc", "gradient_correlation", "gradient_difference", "mutual_information"]

logger = logging.getLogger(__name__)


def _broadcast_together(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    if len(tensors) == 0:
        return ()
    dtype = tensors[0].dtype
    device = tensors[0].device
    assert all(t.dtype == dtype for t in tensors[1:])
    assert all(t.device == device for t in tensors[1:])
    size = torch.broadcast_shapes(*[t.size() for t in tensors])
    return tuple(t.broadcast_to(size) for t in tensors)


def _dim_to_full_nonneg(dim: int | torch.Size | tuple | None, *, dimensions: int) -> tuple[int, ...]:
    if dim is None:
        dim = tuple(range(dimensions))  #
    elif isinstance(dim, int):
        dim = (dim % dimensions,)
    else:
        dim = tuple(d % dimensions for d in dim)
    return dim


def ncc(  #
        xs: torch.Tensor,  #
        ys: torch.Tensor,  #
        *,  #
        weights: torch.Tensor | None = None,  #
        dim: int | torch.Size | tuple | None = None,  #
) -> torch.Tensor:
    if weights is None:
        xs, ys = _broadcast_together(xs, ys)
    else:
        xs, ys, weights = _broadcast_together(xs, ys, weights)
    size, dtype, device = xs.size(), xs.dtype, xs.device
    # convert the given `dim` parameter to a torch.Size with non-negative elements
    dim = _dim_to_full_nonneg(dim, dimensions=len(size))
    # determine the size of the returned value
    ret_size = torch.Size([s for i, s in enumerate(size) if i not in dim])
    if weights is None:
        sum_x = xs.sum(dim=dim)
        sum_y = ys.sum(dim=dim)
        sum_x2 = xs.square().sum(dim=dim)
        sum_y2 = ys.square().sum(dim=dim)
        sum_prod = (xs * ys).sum(dim=dim)
        n = float(xs.numel() // sum_x.numel())
        num = n * sum_prod - sum_x * sum_y
        den = (n * sum_x2 - sum_x.square()).sqrt() * (n * sum_y2 - sum_y.square()).sqrt()
        ret = num / (den + 1e-10)
    else:
        # filtering out ZNCC calculations where fewer than 2 value pairs are being used
        exclude_mask = weights.count_nonzero(dim=dim) < 2
        if (exclude_mask.numel() - exclude_mask.count_nonzero()) < 1:
            return torch.zeros(ret_size, dtype=dtype, device=device)
        sum_w = weights.sum(dim=dim)
        sum_wx = (weights * xs).sum(dim=dim)
        sum_wy = (weights * ys).sum(dim=dim)
        sum_wx2 = (weights * xs.square()).sum(dim=dim)
        sum_wy2 = (weights * ys.square()).sum(dim=dim)
        sum_prod = (weights * xs * ys).sum(dim=dim)
        num = sum_w * sum_prod - sum_wx * sum_wy
        # make sure excluded values are non-negative for sqrt
        sum_wx[exclude_mask] = 0.0
        sum_wy[exclude_mask] = 0.0
        den = (sum_w * sum_wx2 - sum_wx.square()).sqrt() * (sum_w * sum_wy2 - sum_wy.square()).sqrt()
        ret = num / (den + 1e-10)
        # make sure excluded values are zero
        ret[exclude_mask] = 0.0
    return ret


def gradient_correlation(  #
        xs: torch.Tensor,  #
        ys: torch.Tensor,  #
        *,  #
        weights: torch.Tensor | None = None,  #
        gradient_method: Literal["sobel", "central_difference"] = "sobel",  #
) -> torch.Tensor:
    """
    Evaluate the gradient correlation between the given tensors over the last two dimensions.
    :param xs:
    :param ys:
    :param weights:
    :param gradient_method:
    :return:
    """
    if weights is None:
        xs, ys = _broadcast_together(xs, ys)
    else:
        xs, ys, weights = _broadcast_together(xs, ys, weights)
    size, dtype, device = xs.size(), xs.dtype, xs.device

    assert len(size) >= 2
    ret_size = size[:-2]
    # make sure there is a batch dimension so we can safely flatten them
    if len(size) < 3:
        size = torch.Size([1, *size])
    # broadcast all tensors to the same shape
    xs = xs.broadcast_to(size)
    ys = ys.broadcast_to(size)
    if weights is not None:
        weights = weights.broadcast_to(size)
    # flatten batch dimensions
    xs = xs.flatten(end_dim=-3)
    ys = ys.flatten(end_dim=-3)
    if weights is not None:
        weights = weights.flatten(end_dim=-3)
    weights_x = weights
    weights_y = weights
    # size is now (N total batches, H, W)
    if gradient_method == "sobel":
        sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], dtype=dtype, device=device)
        sobel_y = sobel_x.t()
        sobel_x = sobel_x.unsqueeze(0).unsqueeze(0)
        sobel_y = sobel_y.unsqueeze(0).unsqueeze(0)
        xs = xs.unsqueeze(1)
        ys = ys.unsqueeze(1)
        gx_xs = torch.nn.functional.conv2d(xs, sobel_x)
        gy_xs = torch.nn.functional.conv2d(xs, sobel_y)
        gx_ys = torch.nn.functional.conv2d(ys, sobel_x)
        gy_ys = torch.nn.functional.conv2d(ys, sobel_y)
        if weights is not None:
            # take the geometric means of the weights that contribute to each value in the gradient images
            # need to deal with 0s separately as they cause the log to produce -infs that then turn into nans
            weights_kernel_x = sobel_x.abs()
            weights_kernel_y = sobel_y.abs()
            weights = weights.unsqueeze(1)

            zero_mask = weights.abs() < 1e-6
            safe_log_weights = torch.where(zero_mask, 1.0, weights).log()
            kernel_sum = weights_kernel_x.sum()

            weights_x = (torch.nn.functional.conv2d(safe_log_weights, weights_kernel_x) / kernel_sum).exp()
            weights_x_zero = torch.nn.functional.conv2d(zero_mask.float(), weights_kernel_x)
            weights_x = torch.where(weights_x_zero > 1e-6, 0.0, weights_x)

            weights_y = (torch.nn.functional.conv2d(safe_log_weights, weights_kernel_y) / kernel_sum).exp()
            weights_y_zero = torch.nn.functional.conv2d(zero_mask.float(), weights_kernel_y)
            weights_y = torch.where(weights_y_zero > 1e-6, 0.0, weights_y)
    else:  # gradient_method is "central_difference"
        gx_xs = torch.gradient(xs, dim=-2)[0]
        gy_xs = torch.gradient(xs, dim=-1)[0]
        gx_ys = torch.gradient(ys, dim=-2)[0]
        gy_ys = torch.gradient(ys, dim=-1)[0]
    return 0.5 * (  #
            ncc(gx_xs, gx_ys, weights=weights_x, dim=(-2, -1)) +  #
            ncc(gy_xs, gy_ys, weights=weights_y, dim=(-2, -1))  #
    ).view(ret_size)


def gradient_difference(  #
        fixed: torch.Tensor,  #
        moving: torch.Tensor,  #
        *,  #
        weights: torch.Tensor | None = None,  #
) -> torch.Tensor:
    if weights is None:
        fixed, moving = _broadcast_together(fixed, moving)
    else:
        fixed, moving, weights = _broadcast_together(fixed, moving, weights)
    size, dtype, device = fixed.size(), fixed.dtype, fixed.device

    assert len(size) >= 2
    ret_size = size[:-2]
    # make sure there is a batch dimension so we can safely flatten them
    if len(size) < 3:
        size = torch.Size([1, *size])
    # broadcast all tensors to the same shape
    fixed = fixed.broadcast_to(size)
    moving = moving.broadcast_to(size)
    if weights is not None:
        weights = weights.broadcast_to(size)
    # flatten batch dimensions
    fixed = fixed.flatten(end_dim=-3)
    moving = moving.flatten(end_dim=-3)
    if weights is not None:
        weights = weights.flatten(end_dim=-3)
    # size is now (N total batches, H, W)

    sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], dtype=dtype, device=device)
    sobel_y = sobel_x.t()
    sobel_x = sobel_x.unsqueeze(0).unsqueeze(0)
    sobel_y = sobel_y.unsqueeze(0).unsqueeze(0)
    fixed = fixed.unsqueeze(1)
    moving = moving.unsqueeze(1)
    gx_fixed = torch.nn.functional.conv2d(fixed, sobel_x)
    gy_fixed = torch.nn.functional.conv2d(fixed, sobel_y)
    gx_moving = torch.nn.functional.conv2d(moving, sobel_x)
    gy_moving = torch.nn.functional.conv2d(moving, sobel_y)

    g_delta_x = gx_fixed - gx_moving
    g_delta_y = gy_fixed - gy_moving

    if weights is None:
        var_gx_fixed = gx_fixed.var(dim=(-2, -1), keepdim=True)
        var_gy_fixed = gy_fixed.var(dim=(-2, -1), keepdim=True)

        hori = (var_gx_fixed / (var_gx_fixed + g_delta_x.square())).mean(dim=(-2, -1))
        vert = (var_gy_fixed / (var_gy_fixed + g_delta_y.square())).mean(dim=(-2, -1))
    else:
        # take the geometric means of the weights that contribute to each value in the gradient images
        # need to deal with 0s separately as they cause the log to produce -infs that then turn into nans
        weights_kernel_x = sobel_x.abs()
        weights_kernel_y = sobel_y.abs()
        weights = weights.unsqueeze(1)

        zero_mask = weights.abs() < 1e-6
        safe_log_weights = torch.where(zero_mask, 1.0, weights).log()
        kernel_sum = weights_kernel_x.sum()

        weights_x = (torch.nn.functional.conv2d(safe_log_weights, weights_kernel_x) / kernel_sum).exp()
        weights_x_zero = torch.nn.functional.conv2d(zero_mask.float(), weights_kernel_x)
        weights_x = torch.where(weights_x_zero > 1e-6, 0.0, weights_x)
        weight_x_sums = weights_x.sum(dim=(-2, -1), keepdim=True)

        weights_y = (torch.nn.functional.conv2d(safe_log_weights, weights_kernel_y) / kernel_sum).exp()
        weights_y_zero = torch.nn.functional.conv2d(zero_mask.float(), weights_kernel_y)
        weights_y = torch.where(weights_y_zero > 1e-6, 0.0, weights_y)
        weight_y_sums = weights_y.sum(dim=(-2, -1), keepdim=True)

        var_gx_fixed = gx_fixed.var(dim=(-2, -1), keepdim=True)
        var_gy_fixed = gy_fixed.var(dim=(-2, -1), keepdim=True)

        hori = (weights_x * var_gx_fixed / (var_gx_fixed + g_delta_x.square())).sum(dim=(-2, -1),
                                                                                      keepdim=True) / weight_x_sums
        vert = (weights_y * var_gy_fixed / (var_gy_fixed + g_delta_y.square())).sum(dim=(-2, -1),
                                                                                      keepdim=True) / weight_y_sums

    return 0.5 * (hori + vert).view(ret_size)


def mutual_information(  #
        xs: torch.Tensor,  #
        ys: torch.Tensor,  #
        *,  #
        weights: torch.Tensor | None = None,  #
        dim: int | tuple | torch.Size | None = None,  #
        x_bins: int = 64,  #
        y_bins: int = 64,  #
) -> torch.Tensor:
    """
    Evaluate the mutual information between xs and ys along the given dimensions.

    A weighting tensor can optionally be given to afford more importance to some values than others.

    Values with zero weight are ignored entirely, including when determining the range covered by the bins. Zero is
    returned where the mutual information is undefined: where all weights are zero, or where any value with non-zero
    weight is not finite.

    :param xs:
    :param ys:
    :param weights: (optional) a tensor of non-negative values with which to weight the evaluation
    :param dim: (default: all) dimensions along which to calculate the MI; all dimensions are used if not given
    :param x_bins: (default: 64) The number of equally-spaced bins in which to bin the values in xs
    :param y_bins: (default: 64) The number of equally-spaced bins in which to bin the values in ys
    :return: The mutual information in nats
    """
    if x_bins < 2 or y_bins < 2:
        raise ValueError(f"At least 2 bins are required along each axis; got x_bins={x_bins}, y_bins={y_bins}.")
    if weights is None:
        xs, ys = _broadcast_together(xs, ys)
    else:
        xs, ys, weights = _broadcast_together(xs, ys, weights)
    size, dtype, device = xs.size(), xs.dtype, xs.device
    dim = _dim_to_full_nonneg(dim, dimensions=len(size))
    # determine the size of the returned value
    ret_size = torch.Size([s for i, s in enumerate(size) if i not in dim])
    ret_dims = torch.Size([i for i in range(len(size)) if i not in dim])
    # only values with non-zero weight take part
    included = torch.ones_like(xs, dtype=torch.bool) if weights is None else weights > 0
    finite = xs.isfinite() & ys.isfinite()
    invalid_mask = (included & ~finite).sum(dim=dim) > 0
    included = included & finite
    # replace the ignored values so that they can't produce non-finite values or gradients
    xs = torch.where(included, xs, 0.0)
    ys = torch.where(included, ys, 0.0)

    def fractional_bins(values: torch.Tensor, bin_count: int) -> torch.Tensor:
        lower = torch.where(included, values, torch.inf).amin(dim=dim, keepdim=True)
        upper = torch.where(included, values, -torch.inf).amax(dim=dim, keepdim=True)
        # if no values are included, `lower` is inf
        lower = torch.where(lower.isfinite(), lower, 0.0)
        # if the values are constant (or none are included), avoid dividing by zero; everything goes in one bin
        extent = torch.where(upper > lower, upper - lower, 1.0)
        # clamping because ignored values may lie outside the range
        return ((values - lower) / extent * (bin_count - 1)).clamp(min=0.0, max=bin_count - 1)

    x_bins_f = fractional_bins(xs, x_bins)
    y_bins_f = fractional_bins(ys, y_bins)

    # moving the chosen dimensions to the back and flattening them
    x_bins_f = x_bins_f.permute(*ret_dims, *dim).flatten(start_dim=-len(dim))
    y_bins_f = y_bins_f.permute(*ret_dims, *dim).flatten(start_dim=-len(dim))
    if weights is not None:
        weights = weights.permute(*ret_dims, *dim).flatten(start_dim=-len(dim))

    x_bins_0 = x_bins_f.floor().long().clamp(max=x_bins - 2)
    y_bins_0 = y_bins_f.floor().long().clamp(max=y_bins - 2)

    x_bins_1 = x_bins_0 + 1
    y_bins_1 = y_bins_0 + 1

    x_alphas = x_bins_f - x_bins_0.float()
    y_alphas = y_bins_f - y_bins_0.float()

    contributions_00 = (1.0 - x_alphas) * (1.0 - y_alphas)
    contributions_01 = (1.0 - x_alphas) * y_alphas
    contributions_10 = x_alphas * (1.0 - y_alphas)
    contributions_11 = x_alphas * y_alphas

    if weights is not None:
        contributions_00 *= weights
        contributions_01 *= weights
        contributions_10 *= weights
        contributions_11 *= weights

    bins_00 = x_bins_0 * y_bins + y_bins_0
    bins_01 = x_bins_0 * y_bins + y_bins_1
    bins_10 = x_bins_1 * y_bins + y_bins_0
    bins_11 = x_bins_1 * y_bins + y_bins_1

    hist = torch.zeros((*ret_size, x_bins * y_bins), dtype=dtype, device=device)
    hist.scatter_add_(-1, bins_00, contributions_00)
    hist.scatter_add_(-1, bins_01, contributions_01)
    hist.scatter_add_(-1, bins_10, contributions_10)
    hist.scatter_add_(-1, bins_11, contributions_11)
    hist = hist.reshape(*ret_size, x_bins, y_bins)

    total = hist.sum(dim=(-2, -1), keepdim=True)
    p = hist / torch.where(total > 0.0, total, 1.0)
    px = p.sum(dim=-1, keepdim=True)
    py = p.sum(dim=-2, keepdim=True)

    # clamping keeps the values and gradients finite for empty bins; taking the logs separately avoids `px * py`
    # underflowing to zero
    def safe_log(t: torch.Tensor) -> torch.Tensor:
        return t.clamp_min(torch.finfo(dtype).tiny).log()

    ret = (p * (safe_log(p) - safe_log(px) - safe_log(py))).sum(dim=(-2, -1))
    return torch.where(invalid_mask, 0.0, ret)


if False:
    def local_ncc(xs: torch.Tensor, ys: torch.Tensor, *, kernel_size: int) -> torch.Tensor:
        """
        Divides the two input images into patches of size `kernel_size`, evaluates the ZNCC between each
        corresponding pair
        of patches and returns the mean of the resulting NCC values over all the patches.

        :param xs: [tensor of size (n, m)] one input image
        :param ys: [tensor of size (n, m)] another input image
        :param kernel_size:
        :return: The mean of the ZNCCs of the pairs of corresponding image patches.
        """
        # check tensor compatibility
        dtype = xs.dtype
        device = xs.device
        assert ys.dtype == dtype
        assert ys.device == device
        # broadcast all tensors to the same shape
        size = torch.broadcast_shapes(xs.size(), ys.size())
        xs = xs.broadcast_to(size)
        ys = ys.broadcast_to(size)
        assert len(size) == 2
        xs_patches = torch.nn.functional.unfold(xs.unsqueeze(0), kernel_size=kernel_size,
                                                stride=kernel_size)  # size = (kernel_size * kernel_size, patch number)
        ys_patches = torch.nn.functional.unfold(ys.unsqueeze(0), kernel_size=kernel_size,
                                                stride=kernel_size)  # size = (kernel_size * kernel_size, patch number)
        return ncc(xs_patches, ys_patches, dim=0).mean()


    def multiscale_ncc(xs: torch.Tensor, ys: torch.Tensor, *, kernel_size: int, llambda: float) -> torch.Tensor:
        return ncc(xs, ys) + llambda * local_ncc(xs, ys, kernel_size=kernel_size)


    def weighted_local_ncc(xs: torch.Tensor, ys: torch.Tensor, weights: torch.Tensor, *,
                           kernel_size: int) -> torch.Tensor:
        """
        Divides the two input images into patches of size `kernel_size`, evaluates the WZNCC between each
        corresponding pair
        of patches and returns the mean of the resulting NCC values over all the patches.

        :param xs: [tensor of size (n, m)] one input image
        :param ys: [tensor of size (n, m)] another input image
        :param weights: [tensor of size (n, m)] the image of weights
        :param kernel_size:
        :return: The mean of the WZNCCs of the pairs of corresponding image patches.
        """
        assert xs.size() == ys.size()
        assert len(xs.size()) == 2
        xs_patches = torch.nn.functional.unfold(xs.unsqueeze(0), kernel_size=kernel_size,
                                                stride=kernel_size)  # size = (kernel_size * kernel_size, patch number)
        ys_patches = torch.nn.functional.unfold(ys.unsqueeze(0), kernel_size=kernel_size,
                                                stride=kernel_size)  # size = (kernel_size * kernel_size, patch number)
        ws_patches = torch.nn.functional.unfold(weights.unsqueeze(0), kernel_size=kernel_size,
                                                stride=kernel_size)  # size = (kernel_size * kernel_size, patch number)
        patch_wznccs = weighted_ncc(xs_patches, ys_patches, ws_patches, dim=0)  # size = (patch number)
        patch_weights = ws_patches.mean(dim=0)  # size = (patch number)
        # return (patch_weights * patch_wznccs).sum() / patch_weights.sum()
        ret = (patch_weights * patch_wznccs).sum() / patch_weights.sum()
        return ret
