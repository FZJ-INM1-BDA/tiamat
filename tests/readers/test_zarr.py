import json
import sys
import zipfile
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

import tiamat.readers.zarr as zarr_reader
from tiamat.readers.zarr import OmeZarrReader

zarrcontent = {
    "attributes": {
        "ome": {
            "multiscales": [
                {
                    "axes": [
                        {"name": "x", "type": "space", "unit": "nanometer"},
                        {"name": "y", "type": "space", "unit": "nanometer"},
                        {"name": "z", "type": "space", "unit": "nanometer"},
                    ],
                    "datasets": [
                        {
                            "path": "0",
                            "coordinateTransformations": [{"scale": [1000.0, 1000.0, 1000.0], "type": "scale"}],
                        },
                        {
                            "path": "1",
                            "coordinateTransformations": [{"scale": [2000.0, 2000.0, 2000.0], "type": "scale"}],
                        },
                    ],
                    "coordinateTransformations": [],
                    "name": "multiresolution",
                    "type": "unknown",
                    "metadata": {},
                }
            ],
            "version": "0.5",
        }
    },
    "zarr_format": 3,
    "node_type": "group",
}

z0content = {
    "shape": [6000, 6000, 6000],
    "data_type": "uint8",
    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [6016, 6016, 6016]}},
    "chunk_key_encoding": {"configuration": {"separator": "."}, "name": "default"},
    "fill_value": 0,
    "codecs": [
        {
            "configuration": {
                "chunk_shape": [64, 64, 64],
                "codecs": [
                    {"configuration": {"endian": "little"}, "name": "bytes"},
                    {"configuration": {"level": 9}, "name": "gzip"},
                ],
                "index_codecs": [{"configuration": {"endian": "little"}, "name": "bytes"}],
                "index_location": "start",
            },
            "name": "sharding_indexed",
        }
    ],
    "dimension_names": ["x", "y", "z"],
    "zarr_format": 3,
    "node_type": "array",
}

z1content = {
    "shape": [3000, 3000, 3000],
    "data_type": "uint8",
    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [3008, 3008, 3008]}},
    "chunk_key_encoding": {"configuration": {"separator": "."}, "name": "default"},
    "fill_value": 0,
    "codecs": [
        {
            "configuration": {
                "chunk_shape": [64, 64, 64],
                "codecs": [
                    {"configuration": {"endian": "little"}, "name": "bytes"},
                    {"configuration": {"level": 9}, "name": "gzip"},
                ],
                "index_codecs": [{"configuration": {"endian": "little"}, "name": "bytes"}],
                "index_location": "start",
            },
            "name": "sharding_indexed",
        }
    ],
    "dimension_names": ["x", "y", "z"],
    "zarr_format": 3,
    "node_type": "array",
}


@pytest.fixture
def micron_zarrfile():
    with TemporaryDirectory(suffix=".ome.zarr") as dir:
        _zarrcontent = deepcopy(zarrcontent)
        for ms in _zarrcontent["attributes"]["ome"]["multiscales"]:
            for axis in ms["axes"]:
                axis["unit"] = "micrometer"
        (Path(dir) / "zarr.json").write_text(json.dumps(_zarrcontent))
        (Path(dir) / "0").mkdir()
        (Path(dir) / "1").mkdir()
        (Path(dir) / "0" / "zarr.json").write_text(json.dumps(z0content))
        (Path(dir) / "1" / "zarr.json").write_text(json.dumps(z1content))
        yield dir


@pytest.fixture
def pico_zarrfile():
    with TemporaryDirectory(suffix=".ome.zarr") as dir:
        _zarrcontent = deepcopy(zarrcontent)
        for ms in _zarrcontent["attributes"]["ome"]["multiscales"]:
            for axis in ms["axes"]:
                axis["unit"] = "picometer"
        (Path(dir) / "zarr.json").write_text(json.dumps(_zarrcontent))
        (Path(dir) / "0").mkdir()
        (Path(dir) / "1").mkdir()
        (Path(dir) / "0" / "zarr.json").write_text(json.dumps(z0content))
        (Path(dir) / "1" / "zarr.json").write_text(json.dumps(z1content))
        yield dir


@pytest.fixture
def nano_zarrfile():
    with TemporaryDirectory(suffix=".ome.zarr") as dir:
        (Path(dir) / "zarr.json").write_text(json.dumps(zarrcontent))
        (Path(dir) / "0").mkdir()
        (Path(dir) / "1").mkdir()
        (Path(dir) / "0" / "zarr.json").write_text(json.dumps(z0content))
        (Path(dir) / "1" / "zarr.json").write_text(json.dumps(z1content))
        yield dir


@pytest.mark.skipif(sys.version_info < (3, 11), reason="omezarr require 3.11 or above")
def test_nanospacing(nano_zarrfile):
    reader = OmeZarrReader(nano_zarrfile)
    metadata = reader.read_metadata()
    assert metadata.spacing == (1, 1, 1)


@pytest.mark.skipif(sys.version_info < (3, 11), reason="omezarr require 3.11 or above")
def test_microspacing(micron_zarrfile):
    reader = OmeZarrReader(micron_zarrfile)
    metadata = reader.read_metadata()
    assert metadata.spacing == (1e3, 1e3, 1e3)


@pytest.mark.skipif(sys.version_info < (3, 11), reason="omezarr require 3.11 or above")
def test_picospacing(pico_zarrfile):
    reader = OmeZarrReader(pico_zarrfile)
    metadata = reader.read_metadata()
    assert metadata.spacing == (1e-3, 1e-3, 1e-3)


@pytest.mark.skipif(sys.version_info >= (3, 11), reason="check < 3.11 results in import error")
def test_importerr(nano_zarrfile):
    with pytest.raises(ImportError):
        reader = OmeZarrReader(nano_zarrfile)
        metadata = reader.read_metadata()


class _FakeFuture:
    def __init__(self, value):
        self._value = value

    def result(self):
        return self._value


class _FakeReadResult:
    def __init__(self, value: bytes, state: str = "value"):
        self.value = value
        self.state = state


class _FakeView:
    def __init__(self, data):
        self._data = data

    def read(self):
        return _FakeFuture(self._data)


class _FakeDType:
    def __init__(self, dtype):
        self.numpy_dtype = np.dtype(dtype)


class _FakeTensorStore:
    def __init__(self, data):
        self._data = np.asarray(data)
        self.shape = self._data.shape
        self.dtype = _FakeDType(self._data.dtype)

    def __getitem__(self, item):
        return _FakeView(self._data[item])


class _FakeKvStore:
    def __init__(self, payload: dict):
        self._payload = payload

    def read(self, key: str):
        if key != "zarr.json":
            return _FakeFuture(_FakeReadResult(b"", state="missing"))
        return _FakeFuture(_FakeReadResult(json.dumps(self._payload).encode("utf-8")))


class _FakeTensorStoreModule:
    def __init__(self, payload: dict, arrays: dict[str, np.ndarray]):
        self._payload = payload
        self._arrays = arrays
        self.kvstore_specs = []
        self.open_specs = []
        self.KvStore = self._make_kvstore_api()

    def _make_kvstore_api(self):
        parent = self

        class _FakeKvStoreApi:
            @staticmethod
            def open(spec):
                parent.kvstore_specs.append(spec)
                return _FakeFuture(_FakeKvStore(parent._payload))

        return _FakeKvStoreApi

    def open(self, spec, read=True):
        assert read is True
        self.open_specs.append(spec)
        return _FakeFuture(_FakeTensorStore(self._arrays[spec["path"]]))


def _write_ome_zarr_json(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    payload = {
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {
            "ome": {
                "multiscales": [
                    {
                        "axes": ["y", "x"],
                        "datasets": [
                            {
                                "path": "0",
                                "coordinateTransformations": [
                                    {
                                        "type": "scale",
                                        "scale": [1.0, 1.0],
                                    }
                                ],
                            }
                        ],
                    }
                ]
            }
        },
    }
    (path / "zarr.json").write_text(json.dumps(payload), encoding="utf-8")


def test_check_file_accepts_ome_zarr_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(zarr_reader, "_TENSORSTORE_AVAILABLE", True)
    root = tmp_path / "sample.ome.zarr"
    _write_ome_zarr_json(root)

    assert OmeZarrReader.check_file(str(root)) == 10


def test_check_file_accepts_ome_zarr_zip(tmp_path, monkeypatch):
    monkeypatch.setattr(zarr_reader, "_TENSORSTORE_AVAILABLE", True)
    source = tmp_path / "source.ome.zarr"
    _write_ome_zarr_json(source)
    archive = tmp_path / "sample.ome.zarr.zip"

    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(source / "zarr.json", arcname="zarr.json")

    assert OmeZarrReader.check_file(str(archive)) == 10


def test_check_file_accepts_ozx(tmp_path, monkeypatch):
    monkeypatch.setattr(zarr_reader, "_TENSORSTORE_AVAILABLE", True)
    source = tmp_path / "source.ome.zarr"
    _write_ome_zarr_json(source)
    archive = tmp_path / "sample.ozx"

    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(source / "zarr.json", arcname="zarr.json")

    assert OmeZarrReader.check_file(str(archive)) == 10


def test_check_file_rejects_other_zip(tmp_path, monkeypatch):
    monkeypatch.setattr(zarr_reader, "_TENSORSTORE_AVAILABLE", True)
    source = tmp_path / "source.ome.zarr"
    _write_ome_zarr_json(source)
    archive = tmp_path / "sample.zip"

    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(source / "zarr.json", arcname="zarr.json")

    assert not OmeZarrReader.check_file(str(archive))


@pytest.mark.parametrize("suffix", [".ozx", ".ome.zarr.zip"])
def test_reader_reads_zipped_ome_zarr_label_image(tmp_path, suffix):
    """A real (tensorstore-written) zipped OME-Zarr label image with two levels, read end to end."""
    ts = pytest.importorskip("tensorstore")
    from tiamat import metadata as md
    from tiamat.io import ImageAccessor
    from tiamat.readers import get_reader

    root = tmp_path / "labels.ome.zarr"
    level0 = np.arange(64 * 96, dtype=np.uint8).reshape(64, 96) % 5
    levels = [level0, level0[::2, ::2]]
    for i, data in enumerate(levels):
        store = ts.open(
            {
                "driver": "zarr3",
                "kvstore": {"driver": "file", "path": str(root / str(i))},
                "metadata": {
                    "shape": list(data.shape),
                    "data_type": "uint8",
                    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [32, 32]}},
                },
            },
            create=True,
        ).result()
        store.write(data).result()
    attrs = {
        "ome": {
            "version": "0.5",
            "multiscales": [
                {
                    "name": "labels",
                    "axes": [
                        {"name": "y", "type": "space", "unit": "micrometer"},
                        {"name": "x", "type": "space", "unit": "micrometer"},
                    ],
                    "datasets": [
                        {"path": str(i), "coordinateTransformations": [{"type": "scale", "scale": [8.0 * 2**i] * 2}]}
                        for i in range(len(levels))
                    ],
                }
            ],
            "image-label": {"version": "0.5"},
        }
    }
    (root / "zarr.json").write_text(json.dumps({"zarr_format": 3, "node_type": "group", "attributes": attrs}))

    archive = tmp_path / f"labels{suffix}"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as zf:
        # root zarr.json first, as single-file OME-Zarr asks for
        zf.write(root / "zarr.json", arcname="zarr.json")
        for path in sorted(p for p in root.rglob("*") if p.is_file() and p != root / "zarr.json"):
            zf.write(path, arcname=path.relative_to(root).as_posix())

    reader = get_reader(str(archive))
    assert isinstance(reader, OmeZarrReader)

    metadata = reader.read_metadata()
    assert metadata.image_type == md.IMAGE_TYPE_SEGMENTATION
    assert tuple(metadata.shape) == (64, 96)
    assert tuple(metadata.spacing) == (8.0, 8.0)

    full = np.asarray(reader.read_image(ImageAccessor()))
    np.testing.assert_array_equal(full, level0)
    crop = np.asarray(reader.read_image(ImageAccessor(x=(10, 42), y=(5, 21))))
    np.testing.assert_array_equal(crop, level0[5:21, 10:42])


def test_reader_uses_tensorstore_for_metadata_and_slice_access(monkeypatch):
    payload = {
        "attributes": {
            "ome": {
                "version": "0.5",
                "multiscales": [
                    {
                        "axes": [
                            {"name": "y", "type": "space", "unit": "micrometer"},
                            {"name": "x", "type": "space", "unit": "micrometer"},
                        ],
                        "datasets": [
                            {
                                "path": "0",
                                "coordinateTransformations": [
                                    {
                                        "type": "scale",
                                        "scale": [1.0, 1.0],
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        }
    }
    fake_ts = _FakeTensorStoreModule(
        payload=payload,
        arrays={"0": np.arange(20, dtype=np.uint16).reshape(4, 5)},
    )

    monkeypatch.setattr(zarr_reader, "ts", fake_ts)
    monkeypatch.setattr(zarr_reader, "_TENSORSTORE_AVAILABLE", True)
    monkeypatch.setattr(zarr_reader.os.path, "exists", lambda _: True)
    monkeypatch.setattr(zarr_reader.os.path, "isdir", lambda _: True)

    reader = OmeZarrReader("/tmp/sample.ome.zarr")
    metadata = reader.read_metadata()

    assert metadata.shape == (4, 5)
    assert metadata.dtype == np.dtype(np.uint16)
    assert metadata.dimensions == ["y", "x"]
    assert metadata.spacing == (1.0, 1.0)
    assert metadata.scales == [(1.0, 1.0)]
    assert metadata.additional_metadata == payload["attributes"]

    level0 = reader._get_level_array(0)
    assert level0.shape == (4, 5)
    assert level0.ndim == 2
    assert level0.dtype == np.dtype(np.uint16)
    np.testing.assert_array_equal(level0[1:3, 2:5], np.array([[7, 8, 9], [12, 13, 14]], dtype=np.uint16))

    assert fake_ts.kvstore_specs == [{"driver": "file", "path": "/tmp/sample.ome.zarr/"}]
    assert fake_ts.open_specs == [
        {
            "driver": "zarr3",
            "kvstore": {"driver": "file", "path": "/tmp/sample.ome.zarr/"},
            "path": "0",
        }
    ]


def test_reader_uses_multiscales_as_scale_source_of_truth(monkeypatch):
    payload = {
        "attributes": {
            "ome": {
                "version": "0.5",
                "multiscales": [
                    {
                        "axes": [
                            {"name": "y", "type": "space", "unit": "micrometer"},
                            {"name": "x", "type": "space", "unit": "micrometer"},
                        ],
                        "datasets": [
                            {
                                "path": "0",
                                "coordinateTransformations": [
                                    {
                                        "type": "scale",
                                        "scale": [1.0, 1.0],
                                    }
                                ],
                            },
                            {
                                "path": "1",
                                "coordinateTransformations": [
                                    {
                                        "type": "scale",
                                        "scale": [4.0, 2.0],
                                    }
                                ],
                            },
                        ],
                    }
                ],
            }
        }
    }
    fake_ts = _FakeTensorStoreModule(
        payload=payload,
        arrays={
            "0": np.arange(24, dtype=np.uint16).reshape(4, 6),
            "1": np.arange(16, dtype=np.uint16).reshape(2, 8),
        },
    )

    monkeypatch.setattr(zarr_reader, "ts", fake_ts)
    monkeypatch.setattr(zarr_reader, "_TENSORSTORE_AVAILABLE", True)
    monkeypatch.setattr(zarr_reader.os.path, "exists", lambda _: True)
    monkeypatch.setattr(zarr_reader.os.path, "isdir", lambda _: True)

    reader = OmeZarrReader("/tmp/sample.ome.zarr")
    metadata = reader.read_metadata()

    assert metadata.spacing == (1.0, 1.0)
    assert metadata.scales == [(1.0, 1.0), (0.5, 0.25)]
    assert reader._level_factors(1) == [0.25, 0.5]


def test_reader_drops_channel_axis_and_uses_meta_order(monkeypatch):
    # OME-Zarr with an explicit channel axis and anisotropic x/y/z, mirroring the
    # multichannel image that crashed tiamat-ng's info endpoint. scales/spacing must
    # be spatial-only in META (x, y, z) order, with the channel axis dropped.
    payload = {
        "attributes": {
            "ome": {
                "version": "0.5",
                "multiscales": [
                    {
                        "axes": [
                            {"name": "c", "type": "channel"},
                            {"name": "x", "type": "space", "unit": "nanometer"},
                            {"name": "y", "type": "space", "unit": "nanometer"},
                            {"name": "z", "type": "space", "unit": "nanometer"},
                        ],
                        "datasets": [
                            {
                                "path": "0",
                                "coordinateTransformations": [
                                    {"type": "scale", "scale": [1.0, 1300.0, 1400.0, 50000.0]},
                                ],
                            },
                            {
                                "path": "1",
                                "coordinateTransformations": [
                                    {"type": "scale", "scale": [1.0, 2600.0, 5600.0, 50000.0]},
                                ],
                            },
                        ],
                    }
                ],
            }
        }
    }
    fake_ts = _FakeTensorStoreModule(
        payload=payload,
        arrays={
            "0": np.zeros((3, 8, 8, 2), dtype=np.uint8),
            "1": np.zeros((3, 4, 2, 2), dtype=np.uint8),
        },
    )

    monkeypatch.setattr(zarr_reader, "ts", fake_ts)
    monkeypatch.setattr(zarr_reader, "_TENSORSTORE_AVAILABLE", True)
    monkeypatch.setattr(zarr_reader.os.path, "exists", lambda _: True)
    monkeypatch.setattr(zarr_reader.os.path, "isdir", lambda _: True)

    reader = OmeZarrReader("/tmp/sample.ome.zarr")
    metadata = reader.read_metadata()

    # shape and dimensions keep every axis (channel included)
    assert metadata.shape == (3, 8, 8, 2)
    assert metadata.dimensions == ["c", "x", "y", "z"]

    # spacing is spatial-only, in (x, y, z) order (nanometer -> nanometer == *1e-3 micron)
    assert metadata.spacing == pytest.approx((1.3, 1.4, 50.0))

    # scales are spatial-only, (x, y, z) order, one per pyramid level
    assert metadata.scales == [(1.0, 1.0, 1.0), (0.5, 0.25, 1.0)]

    # the tile path projects level factors the same way (3 spatial components, no channel)
    assert reader._to_spatial_meta(reader._level_factors(1)) == (0.5, 0.25, 1.0)
