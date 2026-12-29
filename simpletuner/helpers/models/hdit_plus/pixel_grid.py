"""Pixel-size conditioning, within-cell supervision and final RGB rendering."""

import torch

from simpletuner.worker_protocol import HDIT_ENDPOINT_GRID_METRICS, HDIT_GRID_METRIC_SIZES


def validate_pixel_size(size, height=None, width=None):
    if type(size) is not int or size < 1:
        raise ValueError("HDiT+ pixel_size must be a positive integer.")
    if height is not None and (height % size or width % size):
        raise ValueError(f"HDiT+ {width}x{height} must contain whole {size}x{size} cells.")


def validate_pixel_batch(image, pixel_size):
    if not torch.is_tensor(pixel_size):
        validate_pixel_size(pixel_size, *image.shape[-2:])
        return
    if pixel_size.shape != (len(image),) or pixel_size.dtype != torch.long:
        raise ValueError("Expected one integer pixel_size per HDiT+ image.")
    for size in pixel_size.tolist():
        validate_pixel_size(size, *image.shape[-2:])


def _cells(image, size):
    batch, channels, height, width = image.shape
    return image.float().reshape(batch, channels, height // size, size, width // size, size)


def project_grid(image, pixel_size):
    """Render a single colour per cell after the solver has finished."""
    if pixel_size == 1:
        return image
    cells = _cells(image, pixel_size)
    return cells.mean((3, 5), keepdim=True).expand_as(cells).reshape_as(image).to(image.dtype)


def pixel_grid_variance(predictions, pixel_size, *, velocity_scale=None):
    """Per-image RGB variance within cells, with the same exit weights as the flow loss."""

    def per_exit(size, rows=None):
        def select(tensor):
            return tensor if rows is None else tensor.index_select(0, rows)

        scale = _cells(select(velocity_scale), size) if velocity_scale is not None else None

        def variance(image):
            cells = _cells(select(image), size)
            if scale is None:
                return cells.var(dim=(3, 5), correction=0).mean((1, 2, 3))
            # A pixel-art cell can span several noise patches. Center in RGB before weighting.
            residual = cells - cells.mean((3, 5), keepdim=True)
            return (residual / scale).square().mean((1, 2, 3, 4, 5))

        values = [variance(image) for image in predictions]
        if len(values) == 1:
            return values[0]
        return values[-1] + torch.stack(values[:-1]).mean(0)

    if not torch.is_tensor(pixel_size):
        return per_exit(pixel_size)
    groups = {}
    for row, size in enumerate(pixel_size.tolist()):
        groups.setdefault(size, []).append(row)
    if len(groups) == 1:
        return per_exit(next(iter(groups)))
    result = predictions[0].new_empty(len(pixel_size), dtype=torch.float32)
    for size, rows in groups.items():
        indices = torch.tensor(rows, device=result.device)
        result.index_copy_(0, indices, per_exit(size, indices))
    return result


def endpoint_grid_loss(image, velocity, sigma, r_sigma, pixel_size):
    """Measure the RGB endpoint seen by the solver, including the near-clean velocity floor."""
    endpoint = (r_sigma.reshape(-1) == 0) & (sigma > 0)
    rgb = image.float() - sigma.float()[:, None, None, None] * velocity
    variance = pixel_grid_variance((rgb,), pixel_size)
    penalty = variance.masked_fill(~endpoint, 0).mean()

    sizes = torch.as_tensor(pixel_size, device=image.device).expand_as(endpoint)
    bins = sizes.new_tensor(HDIT_GRID_METRIC_SIZES)
    masks = torch.cat((endpoint[:, None], endpoint[:, None] & (sizes[:, None] == bins)), dim=1)
    sums = variance.detach()[:, None].masked_fill(~masks, 0).sum(dim=0)
    counts = masks.sum(dim=0, dtype=torch.float32)
    return penalty, dict(zip(HDIT_ENDPOINT_GRID_METRICS, zip(sums, counts, strict=True), strict=True))
