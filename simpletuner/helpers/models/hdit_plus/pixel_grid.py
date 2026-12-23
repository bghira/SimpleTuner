"""Pixel-size conditioning, within-cell supervision and final RGB rendering."""

import torch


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


def pixel_grid_variance(predictions, pixel_size):
    """Per-image RGB variance within cells, with the same exit weights as the flow loss."""

    def variance(image, size):
        return _cells(image, size).var(dim=(3, 5), correction=0).mean((1, 2, 3))

    def per_exit(size, rows=None):
        values = [variance(image if rows is None else image.index_select(0, rows), size) for image in predictions]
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
