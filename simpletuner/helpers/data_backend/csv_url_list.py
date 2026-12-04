import fnmatch
import hashlib
import logging
import os
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Union

import pandas as pd
import requests
import torch

from simpletuner.helpers.data_backend.base import BaseDataBackend
from simpletuner.helpers.data_backend.dataset_types import DatasetType, ensure_dataset_type
from simpletuner.helpers.image_manipulation.load import load_image, load_video
from simpletuner.helpers.training import audio_file_extensions, image_file_extensions, video_file_extensions
from simpletuner.helpers.training.multi_process import should_log

logger = logging.getLogger("CSVDataBackend")
if should_log():
    logger.setLevel(os.environ.get("SIMPLETUNER_LOG_LEVEL", "INFO"))
else:
    logger.setLevel("ERROR")


def url_to_filename(url: str) -> str:
    return url.split("/")[-1]


def str_hash(filename: str) -> str:
    return str(hashlib.sha256(str(filename).encode()).hexdigest())


def path_to_hashed_path(path: Path, hash_filenames: bool) -> Path:
    path = Path(path).resolve()
    if hash_filenames:
        return path.parent.joinpath(str_hash(path.stem) + path.suffix)
    return path


def html_to_file_loc(parent_directory: Path, url: str, hash_filenames: bool) -> str:
    filename = url_to_filename(url)
    cached_loc = path_to_hashed_path(parent_directory.joinpath(filename), hash_filenames)
    return str(cached_loc.resolve())


class CSVDataBackend(BaseDataBackend):
    def __init__(
        self,
        accelerator,
        id: str,
        csv_file: Path,
        compress_cache: bool = False,
        url_column: str = "url",
        caption_column: str = "caption",
        image_cache_loc: Optional[str] = None,
        hash_filenames: bool = True,
    ):
        self.id = id
        self.type = "csv"
        self.compress_cache = compress_cache
        self.hash_filenames = hash_filenames
        self.csv_file = csv_file
        self.accelerator = accelerator
        self.url_column = url_column
        self.df = pd.read_csv(csv_file, index_col=url_column)
        self.df = self.df.groupby(level=0).last()  # deduplicate by index (image loc)
        self.caption_column = caption_column
        self.image_cache_loc = Path(image_cache_loc) if image_cache_loc is not None else None

    def read(self, location, as_byteIO: bool = False):
        already_hashed = False
        if isinstance(location, Path):
            location = str(location.resolve())
        if location.startswith("http"):
            if self.image_cache_loc is not None:
                # check for cache
                cached_loc = html_to_file_loc(self.image_cache_loc, location, self.hash_filenames)
                if os.path.exists(cached_loc):
                    # found cache
                    location = cached_loc
                    already_hashed = True
                else:
                    # actually go to website
                    data = requests.get(location, stream=True).raw.data
                    with open(cached_loc, "wb") as f:
                        f.write(data)
            else:
                data = requests.get(location, stream=True).raw.data
        if not location.startswith("http"):
            # read from local file
            hashed_location = path_to_hashed_path(location, hash_filenames=self.hash_filenames and not already_hashed)
            try:
                with open(hashed_location, "rb") as file:
                    data = file.read()
            except FileNotFoundError as e:
                from tqdm import tqdm

                tqdm.write(f"ask was for file {location} bound to {hashed_location}")
                raise e
        if not as_byteIO:
            return data
        return BytesIO(data)

    def write(self, filepath: Union[str, Path], data: Any) -> None:
        """
        Write the provided data to the specified filepath.
        """
        if isinstance(filepath, str):
            assert not filepath.startswith("http"), f"writing to {filepath} is not allowed as it has http in it"
            filepath = Path(filepath)

        filepath = path_to_hashed_path(filepath, self.hash_filenames)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "wb") as file:
            if isinstance(data, (dict, torch.Tensor)):
                return self.torch_save(data, file)
            if isinstance(data, str):
                data = data.encode("utf-8")
            file.write(data)

    def delete(self, filepath):
        if filepath in self.df.index:
            self.df.drop(filepath, inplace=True)

        filepath = path_to_hashed_path(filepath, self.hash_filenames)
        if os.path.exists(filepath):
            os.remove(filepath)
        if self.exists(filepath) or filepath in self.df.index:
            raise Exception(f"Failed to delete {filepath}")

    def exists(self, filepath):
        """Check if the file exists."""
        if isinstance(filepath, str) and "http" in filepath:
            return filepath in self.df.index
        else:
            filepath = path_to_hashed_path(filepath, self.hash_filenames)
            return os.path.exists(filepath)

    def open_file(self, filepath, mode):
        """Open the file in the specified mode."""
        return open(path_to_hashed_path(filepath, self.hash_filenames), mode)

    def list_files(self, file_extensions: list = None, instance_data_dir: str = None) -> tuple:
        """
        List all files matching the file extensions.
        Creates Path objects of each file found.
        """
        if not file_extensions:
            file_extensions = self._default_file_extensions()

        if instance_data_dir is None:
            filtered_paths = set(self.df.index)
            filtered_ids = set(filtered_paths)
        else:
            # Convert file extensions to patterns
            if file_extensions:
                patterns = [f"*.{ext.lower()}" for ext in file_extensions]
            else:
                patterns = ["*"]

            filtered_ids = set()
            for pattern in patterns:
                filtered_ids.update(filter(lambda id: fnmatch.fnmatch(id, pattern), list(self.df.index)))

            filtered_paths = set(filter(lambda id: "http" not in id and os.path.exists(id), filtered_ids))

        path_dict = {}
        for path in filtered_paths:
            if hasattr(path, "parent"):
                parent = str(Path(path).parent)
                if parent not in path_dict:
                    path_dict[parent] = []
                path_dict[parent].append(str(Path(path).absolute()))
            else:
                if "/" not in path_dict:
                    path_dict["/"] = []
                if os.path.splitext(str(path))[1] not in [".json", ".csv", ".parquet"]:
                    path_dict["/"].append(str(path))

        results = [(subdir, [], files) for subdir, files in path_dict.items()]
        results += [("", [], filtered_ids - filtered_paths)]
        return results

    def _default_file_extensions(self) -> List[str]:
        dataset_type = getattr(self, "dataset_type", DatasetType.IMAGE)
        try:
            normalized = ensure_dataset_type(dataset_type, default=DatasetType.IMAGE)
        except ValueError:
            normalized = DatasetType.IMAGE
        return list(audio_file_extensions) if normalized is DatasetType.AUDIO else list(image_file_extensions)

    def get_abs_path(self, sample_path: str) -> str:
        """
        Given a relative path of a sample, return the absolute path.
        If the sample is not found, return None.
        """
        if sample_path in self.df.index:
            abs_path = path_to_hashed_path(sample_path, self.hash_filenames)
            if os.path.exists(abs_path):
                return str(abs_path.resolve())
            else:
                logger.warning(f"File {abs_path} does not exist.")
                return None
        else:
            logger.warning(f"Sample path {sample_path} not found in CSV.")
            return None

    def read_image(self, filepath: str, delete_problematic_images: bool = False):
        """
        Read an image or video from the specified filepath.
        """
        if isinstance(filepath, str):
            filepath = filepath.replace("\x00", "")
        try:
            file_data = self.read(filepath, as_byteIO=True)
            ext = os.path.splitext(filepath)[1].lower().strip(".")

            # Determine dataset type to handle ambiguous extensions (e.g., .mpeg is both audio and video)
            dataset_type = getattr(self, "dataset_type", None)
            try:
                dataset_type_enum = ensure_dataset_type(dataset_type, default=DatasetType.IMAGE)
            except ValueError:
                dataset_type_enum = DatasetType.IMAGE

            is_video_dataset = dataset_type_enum is DatasetType.VIDEO
            is_video_extension = ext in video_file_extensions

            # Only load as audio if it's an audio dataset OR (audio extension AND not a video extension)
            should_load_as_audio = dataset_type_enum is DatasetType.AUDIO or (
                ext in audio_file_extensions and not is_video_extension
            )

            if should_load_as_audio and not is_video_dataset:
                from simpletuner.helpers.audio import load_audio

                image = load_audio(file_data)
            elif is_video_extension:
                image = load_video(file_data)
            else:
                image = load_image(file_data)
            return image
        except Exception as e:
            import traceback

            logger.error(f"Encountered error opening image {filepath}: {e}, traceback: {traceback.format_exc()}")
            if delete_problematic_images:
                logger.error("Deleting image, because --delete_problematic_images is provided.")
                self.delete(filepath)
            else:
                exit(1)
                raise e

    def read_image_batch(self, filepaths: list, delete_problematic_images: bool = False) -> list:
        """Read a batch of images (or videos) from the specified filepaths."""
        if not isinstance(filepaths, list):
            raise ValueError(f"read_image_batch must be given a list of image filepaths. we received: {filepaths}")
        output_images = []
        available_keys = []
        for filepath in filepaths:
            try:
                image_data = self.read_image(filepath, delete_problematic_images)
                if image_data is None:
                    logger.warning(f"Unable to load image '{filepath}', skipping.")
                    continue
                output_images.append(image_data)
                available_keys.append(filepath)
            except Exception as e:
                if delete_problematic_images:
                    logger.error(f"Deleting image '{filepath}', because --delete_problematic_images is provided. Error: {e}")
                else:
                    logger.warning(
                        f"A problematic image {filepath} is detected, but we are not allowed to remove it. Error: {e}"
                    )
        return (available_keys, output_images)

    def create_directory(self, directory_path):
        if os.path.exists(directory_path):
            return
        os.makedirs(directory_path, exist_ok=True)

    def torch_load(self, filename):
        """
        Load a torch tensor from a file.
        """
        stored_tensor = self.read(filename, as_byteIO=True)
        if self.compress_cache:
            try:
                stored_tensor = self._decompress_torch(stored_tensor)
            except Exception as e:
                logger.error(f"Failed to decompress torch file, falling back to passthrough: {e}")
        if hasattr(stored_tensor, "seek"):
            stored_tensor.seek(0)
        try:
            loaded_tensor = torch.load(stored_tensor, map_location="cpu")
        except Exception as e:
            logger.error(f"Failed to load corrupt torch file '{filename}': {e}")
            if "invalid load key" in str(e):
                self.delete(filename)
            raise e
        return loaded_tensor

    def torch_save(self, data, location: Union[str, Path, BytesIO]):
        """
        Save a torch object (tensor or dict) to a file or file-like object.
        """
        if isinstance(location, (str, Path)):
            location = path_to_hashed_path(location, self.hash_filenames)
            location = self.open_file(location, "wb")

        if self.compress_cache:
            compressed_data = self._compress_torch(data)
            location.write(compressed_data)
        else:
            torch.save(data, location)
        location.close()

    def write_batch(self, filepaths: list, data_list: list) -> None:
        """Write a batch of data to the specified filepaths."""
        for filepath, data in zip(filepaths, data_list):
            self.write(filepath, data)

    def save_state(self):
        self.df.to_csv(self.csv_file, index_label=self.url_column)

    def get_caption(self, image_path: str) -> str:
        if self.caption_column is None:
            raise ValueError("Cannot retrieve caption from csv, as one is not set.")
        return self.df.loc[image_path, self.caption_column]

    def get_instance_representation(self) -> dict:
        """Get a serializable representation of this backend instance."""
        return {
            "backend_type": "csv",
            "id": self.id,
            "csv_file": str(self.csv_file.resolve()),
            "compress_cache": self.compress_cache,
            "url_column": self.url_column,
            "caption_column": self.caption_column,
            "image_cache_loc": str(self.image_cache_loc.resolve()) if self.image_cache_loc else None,
            "hash_filenames": self.hash_filenames,
            # Note: accelerator and df are not serializable
        }

    @staticmethod
    def from_instance_representation(representation: dict) -> "CSVDataBackend":
        """Create a new CSVDataBackend instance from a serialized representation."""
        if representation.get("backend_type") != "csv":
            raise ValueError(f"Expected backend_type 'csv', got {representation.get('backend_type')}")

        # Extract parameters from representation
        return CSVDataBackend(
            id=representation["id"],
            csv_file=Path(representation["csv_file"]),
            accelerator=None,  # Will be set by subprocess if needed
            compress_cache=representation.get("compress_cache", False),
            url_column=representation.get("url_column", "url"),
            caption_column=representation.get("caption_column", "caption"),
            image_cache_loc=representation.get("image_cache_loc"),
            hash_filenames=representation.get("hash_filenames", True),
        )


def test_csv_manifest(
    path: str,
    caption_column: Optional[str] = None,
    url_column: Optional[str] = None,
    sample_rows: int = 5,
    *,
    max_bytes: int | None = None,
) -> Dict[str, Any]:
    """Read a small slice of a CSV manifest to validate accessibility and schema."""

    if not path:
        raise ValueError("CSV file path is required")

    try:
        target: str | BytesIO = path
        if max_bytes is not None:
            if path.startswith(("http://", "https://")):
                with requests.get(path, stream=True, timeout=(5, 10), headers={"Accept-Encoding": "identity"}) as response:
                    response.raise_for_status()
                    sample = response.raw.read(max_bytes, decode_content=True)
            else:
                with open(path, "rb") as source:
                    sample = source.read(max_bytes)
            target = BytesIO(sample)
        df = pd.read_csv(target, nrows=max(1, sample_rows))
    except Exception as exc:  # pragma: no cover - pandas raises varied subclasses
        raise ValueError(f"Failed to read CSV manifest: {exc}") from exc

    columns = list(df.columns)
    warnings = []

    if caption_column:
        if caption_column not in columns:
            warnings.append(f"Caption column '{caption_column}' not found in manifest")
    if url_column:
        if url_column not in columns:
            warnings.append(f"URL column '{url_column}' not found in manifest")

    return {
        "rows_sampled": int(df.shape[0]),
        "columns": columns,
        "caption_column": caption_column,
        "url_column": url_column,
        "warnings": warnings,
    }
