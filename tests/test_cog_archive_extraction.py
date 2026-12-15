import io
import os
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

from simpletuner.cog import SimpleTunerCogRunner


class TestCogArchiveExtraction(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = SimpleTunerCogRunner.__new__(SimpleTunerCogRunner)

    def test_extract_zip_allows_relative_dest_and_blocks_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            old_cwd = os.getcwd()
            os.chdir(td)
            try:
                rel_dest = Path("datasets") / "cog" / "job1"
                rel_dest.mkdir(parents=True)

                valid_zip = Path(td) / "valid.zip"
                with zipfile.ZipFile(valid_zip, "w") as zf:
                    zf.writestr("img1.png", b"pngdata")
                self.runner._extract_zip(valid_zip, rel_dest)
                self.assertEqual((rel_dest / "img1.png").read_bytes(), b"pngdata")

                evil_zip = Path(td) / "evil.zip"
                with zipfile.ZipFile(evil_zip, "w") as zf:
                    zf.writestr("../escape.txt", b"bad")
                with self.assertRaises(ValueError):
                    self.runner._extract_zip(evil_zip, rel_dest)
                self.assertFalse((rel_dest.parent / "escape.txt").exists())
            finally:
                os.chdir(old_cwd)

    def test_extract_tar_allows_relative_dest_and_blocks_symlink_escape(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            old_cwd = os.getcwd()
            os.chdir(td)
            try:
                rel_dest = Path("datasets") / "cog" / "job2"
                rel_dest.mkdir(parents=True)

                valid_tar = Path(td) / "valid.tar"
                with tarfile.open(valid_tar, "w") as tf:
                    data = b"hello"
                    info = tarfile.TarInfo("caption.txt")
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))
                self.runner._extract_tar(valid_tar, rel_dest)
                self.assertEqual((rel_dest / "caption.txt").read_bytes(), b"hello")

                sym_tar = Path(td) / "sym.tar"
                with tarfile.open(sym_tar, "w") as tf:
                    link = tarfile.TarInfo("link")
                    link.type = tarfile.SYMTYPE
                    link.linkname = str(Path(td).resolve())
                    tf.addfile(link)
                    payload = b"escaped"
                    member = tarfile.TarInfo("link/escaped.txt")
                    member.size = len(payload)
                    tf.addfile(member, io.BytesIO(payload))
                with self.assertRaises((ValueError, tarfile.TarError)):
                    self.runner._extract_tar(sym_tar, rel_dest)
                self.assertFalse((Path(td) / "escaped.txt").exists())
            finally:
                os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()
