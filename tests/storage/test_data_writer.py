import json
import types
from pathlib import Path
from xml.etree import ElementTree as ET

import h5py
import numpy as np
import pytest

import tifffile

from asyncroscopy.data.data_writer import save_acquisition, save_acquisition_hdf5
from asyncroscopy.data.record import acting


class FakeDataServer:
    def __init__(self, save_path):
        self.save_path = str(save_path)

    def register_path(self, path: str) -> str:
        return path


def test_save_acquisition_hdf5_writes_data_and_xml_leaf_attrs(tmp_path):
    source = types.SimpleNamespace(
        data=np.array([[1, 2], [3, 4]], dtype=np.uint16),
        metadata=types.SimpleNamespace(
            metadata_as_xml="<root><detector>HAADF</detector><empty /></root>",
        ),
    )
    path = tmp_path / "acquisition.h5"

    save_acquisition_hdf5(
        path,
        [
            {
                "name": "images/HAADF",
                "source": source,
                "attrs": {"acquisition_type": "stem_image"},
            }
        ],
    )

    with h5py.File(path, "r") as h5:
        assert h5["images/HAADF"][()].tolist() == [[1, 2], [3, 4]]
        assert h5["images/HAADF"].attrs["acquisition_type"] == "stem_image"
        assert h5["images/HAADF"].attrs["detector"] == "HAADF"


def test_dict_dataset_attrs_are_written_as_attrs(tmp_path):
    data_server = FakeDataServer(tmp_path)
    # PyJEM returns raw pixels and, separately, a dict like the one from get_detectorsetting.
    # The dict is handed to save_acquisition via dataset_attrs and should land as
    # HDF5 attrs alongside the standard ones.
    metadata = {
        "ExposureTimeValue": 1000.0,
        "GainIndex": 5,
        "ImagingArea": {"X": 0, "Y": 0, "Width": 512, "Height": 512},
    }
    image = np.arange(4, dtype=np.uint16).reshape(2, 2)

    with acting("acquire.image"):
        path = save_acquisition(object(), data_server, "stem_image", ["HAADF"], [image], dataset_attrs=[metadata])

    with h5py.File(path, "r") as h5:
        dset = h5["image/HAADF"]
        assert dset[()].tolist() == [[0, 1], [2, 3]]
        assert dset.attrs["ExposureTimeValue"] == 1000.0
        assert dset.attrs["GainIndex"] == 5
        # nested dict values are json-encoded, like other non-scalar attrs
        assert json.loads(dset.attrs["ImagingArea"]) == metadata["ImagingArea"]
        # the standard attrs are still written alongside the detector metadata
        assert dset.attrs["acquisition_type"] == "acquire.image"
        assert dset.attrs["detector"] == "HAADF"
        assert h5.attrs["acquisition_type"] == "acquire.image" and h5.attrs["primary_array"] == "image/HAADF"
    plain = save_acquisition(object(), data_server, "stem_image", ["HAADF"], [image])
    with h5py.File(plain, "r") as h5:
        assert "acquisition_type" not in h5.attrs and "acquisition_type" not in h5["image/HAADF"].attrs


def test_save_acquisition_writes_scanned_images_as_ordered_image_detector_datasets(tmp_path):
    data_server = FakeDataServer(tmp_path)
    detectors = ["HAADF", "BF-S", "DF-S"]
    images = [np.full((2, 2), index, dtype=np.uint8) for index in range(len(detectors))]

    path = save_acquisition(object(), data_server, "stem_image", detectors, images)

    with h5py.File(path, "r") as h5:
        assert list(h5.keys()) == ["image"]
        assert list(h5["image"].keys()) == detectors
        for index, detector in enumerate(detectors):
            assert h5[f"image/{detector}"][()].tolist() == images[index].tolist()
            assert h5[f"image/{detector}"].attrs["detector"] == detector


def test_save_acquisition_tiff_writes_one_registered_file_per_detector(tmp_path):
    data_server = FakeDataServer(tmp_path)
    detectors = ["HAADF", "BF-S"]
    images = [np.full((2, 2), index, dtype=np.int16) for index in range(len(detectors))]
    # JEOL passes one dict per detector, like the one from get_detectorsetting. It should be
    # encoded as JSON into each TIFF's ImageDescription, with nested dicts included.
    attrs = [{"GainIndex": index, "ImagingArea": {"Width": 512}} for index in range(len(detectors))]

    keys = json.loads(save_acquisition(object(), data_server, "stem_image", detectors, images, dataset_attrs=attrs, output_format=".tiff"))

    assert len(keys) == len(detectors)
    for index, detector in enumerate(detectors):
        path = Path(keys[index])
        assert path.name.endswith(f"_{detector}.tiff") and path.parent == tmp_path
        assert path.exists()
        assert np.array_equal(tifffile.imread(path), images[index])
        with tifffile.TiffFile(path) as tif:
            described = json.loads(tif.pages[0].description)
            assert {k: described[k] for k in attrs[index]} == attrs[index] and described["kind"] == "stem_image" and len(described["id"]) == 32


# Metadata in the order AutoScript gives it: the same tags (X, Y, Diameter, DetectorName) occur in several blocks,
# and blocks repeat as siblings (Aperture, ScanningDetector).
AUTOSCRIPT_ORDER_XML = (
    "<Metadata>"
    "<Core><Guid>g-1</Guid><UserID>op</UserID></Core>"
    "<Optics>"
    "<Apertures><Aperture><Name>C2</Name><Diameter>7e-05</Diameter></Aperture>"
    "<Aperture><Name>OBJ</Name><Diameter>0</Diameter></Aperture></Apertures>"
    "<StemFieldOfView><X>1e-07</X><Y>1e-07</Y></StemFieldOfView>"
    "<BeamShift><X>2e-09</X><Y>-3e-09</Y></BeamShift>"
    "</Optics>"
    "<StageSettings><StagePosition><X>-0.000445</X><Y>-0.000179</Y><Z>1e-06</Z></StagePosition></StageSettings>"
    "<Detectors>"
    "<ScanningDetector><DetectorName>BF-S</DetectorName><Enabled>false</Enabled></ScanningDetector>"
    "<ScanningDetector><DetectorName>HAADF</DetectorName><Enabled>true</Enabled></ScanningDetector>"
    "<ImagingDetector><DetectorName>Flucam</DetectorName></ImagingDetector>"
    "</Detectors>"
    "<BinaryResult><PixelSize><X>1.95e-10</X><Y>1.95e-10</Y></PixelSize><Detector>HAADF</Detector></BinaryResult>"
    "</Metadata>"
)


def _adorned(xml: str):
    return types.SimpleNamespace(data=np.zeros((4, 4), dtype=np.uint16), metadata=types.SimpleNamespace(metadata_as_xml=xml))


def test_vendor_xml_is_kept_by_path_and_as_written(tmp_path):
    path = tmp_path / "acquisition.h5"
    save_acquisition_hdf5(path, [{"name": "image/HAADF", "source": _adorned(AUTOSCRIPT_ORDER_XML), "attrs": {"detector": "HAADF"}}])

    with h5py.File(path, "r") as h5:
        attrs = dict(h5["image/HAADF"].attrs)
    assert attrs["Metadata.Optics.BeamShift.X"] == "2e-09" and attrs["Metadata.Optics.BeamShift.Y"] == "-3e-09"
    assert attrs["Metadata.StageSettings.StagePosition.X"] == "-0.000445"
    assert attrs["Metadata.Optics.StemFieldOfView.X"] == "1e-07"
    assert attrs["Metadata.BinaryResult.PixelSize.X"] == "1.95e-10"
    assert attrs["Metadata.Optics.Apertures.Aperture[0].Diameter"] == "7e-05"
    assert attrs["Metadata.Optics.Apertures.Aperture[1].Name"] == "OBJ"
    assert attrs["Metadata.Detectors.ScanningDetector[1].DetectorName"] == "HAADF"
    # One ImagingDetector among its siblings: no index.
    assert attrs["Metadata.Detectors.ImagingDetector.DetectorName"] == "Flucam"
    assert attrs["vendor_metadata_xml"] == AUTOSCRIPT_ORDER_XML

    # The old flat keys are as before: the tag, with '_<attr count>' on a repeat, so old readers still find them.
    expected = {"detector": "HAADF"}
    leaves = [elem for elem in ET.fromstring(AUTOSCRIPT_ORDER_XML).iter() if elem.text and elem.text.strip()]
    for elem in leaves:
        expected[elem.tag if elem.tag not in expected else f"{elem.tag}_{len(expected)}"] = elem.text.strip()
    assert {key: attrs[key] for key in expected} == expected
    assert attrs["X"] == "1e-07" and attrs["Detector"] == "HAADF"
    # Nothing else was added: the flat keys, one path key per leaf, the XML.
    assert len(attrs) == len(expected) + len(leaves) + 1


def test_a_file_with_vendor_xml_registers_and_reads_in_tiled(tmp_path):
    import asyncio

    pytest.importorskip("tiled.server")
    from tiled.catalog import in_memory
    from tiled.client import Context, from_context
    from tiled.client.register import identity, register
    from tiled.server.app import build_app

    from asyncroscopy.data.data import ONE_NODE_PER_FILE_WALKER

    served = tmp_path / "data"
    served.mkdir()
    path = served / "stem_image_HAADF_1.h5"
    save_acquisition_hdf5(path, [{"name": "image/HAADF", "source": _adorned(AUTOSCRIPT_ORDER_XML), "attrs": {}}])
    catalog = in_memory(writable_storage=str(tmp_path / "w"), readable_storage=[str(served)])
    with Context.from_app(build_app(catalog)) as context:
        client = from_context(context)
        asyncio.run(register(client, path, walkers=[ONE_NODE_PER_FILE_WALKER], key_from_filename=identity))
        node = client[path.name]["image"]["HAADF"]
        assert node.read().shape == (4, 4)
        assert node.metadata["Metadata.StageSettings.StagePosition.X"] == "-0.000445"
        assert node.metadata["vendor_metadata_xml"] == AUTOSCRIPT_ORDER_XML
