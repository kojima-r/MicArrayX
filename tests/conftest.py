"""Small, deterministic fixtures; no downloaded audio or transfer functions."""
import struct
import zipfile

import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(2026)


@pytest.fixture
def tf_config():
    return {
        "tf": {
            3: {"position": (1, 0, 0), "mat": np.ones((2, 257), complex)},
            9: {"position": (0, 1, 0), "mat": np.array([[1] * 257, [-1] * 257], complex)},
        },
        "positions": [(3, 1, 0, 0), (9, 0, 1, 0)],
    }


@pytest.fixture
def tf_archive(tmp_path, tf_config):
    """Write actual HARK XML and binary matrices for the locally installed parser."""
    path = tmp_path / "tf.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "transferFunction/source.xml",
            '<root><config><nfft>512</nfft><samplingRate>22050</samplingRate></config>'
            '<positions coordinate="cartesian">'
            '<position id="3" x="1" y="0" z="0"/>'
            '<position id="9" x="0" y="1" z="0"/>'
            '</positions></root>',
        )
        archive.writestr(
            "transferFunction/microphones.xml",
            '<root><positions coordinate="cartesian">'
            '<position id="4" x="0" y="0" z="0"/>'
            '<position id="7" x="0.05" y="0" z="0"/>'
            '</positions></root>',
        )
        for index, value in tf_config["tf"].items():
            mat = value["mat"]
            header = b"HARK transfer function".ljust(32, b"\0")
            header += b"complex".ljust(32, b"\0")
            header += struct.pack("iii", 2, *mat.shape)
            archive.writestr(
                f"transferFunction/localization/tf{index:05d}.mat",
                header + mat.astype(np.complex64).tobytes(),
            )
    return path
