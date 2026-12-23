"""Shared, native analysis of decoded training pixels."""

from PIL import Image


class PixelGridError(ValueError):
    """The crop and cell geometry cannot be reconciled without resampling."""


class PixelAnalysis:
    @staticmethod
    def label(metadata):
        metadata = metadata or {}
        if metadata.get("pixel_size") is not None:
            return metadata["pixel_size"]
        nested = metadata.get("json_metadata")
        return nested.get("pixel_size") if isinstance(nested, dict) else None

    @staticmethod
    def inspect(image: Image.Image, pixel_size: int | None = None, *, measure_cells=False):
        from trainingsample import PixelGrid

        if pixel_size is not None and (type(pixel_size) is not int or pixel_size < 1):
            raise ValueError("pixel_size must be a positive integer.")
        rgb = image if image.mode == "RGB" else image.convert("RGB")
        return PixelGrid.analyze(rgb.tobytes(), *rgb.size, pixel_size, measure_cells=measure_cells)

    @classmethod
    def grid(cls, image, pixel_size=None, *, measure_cells=True):
        result = cls.inspect(image, pixel_size, measure_cells=measure_cells)
        return result if result.pixel_size is not None else None

    @staticmethod
    def uniform_flags(images):
        from trainingsample import PixelGrid

        return PixelGrid.uniform_batch(
            [(image if image.mode == "RGB" else image.convert("RGB")).tobytes() for image in images]
        )
