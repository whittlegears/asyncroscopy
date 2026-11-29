"""Simple HDF5 acquisition writer."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from collections.abc import Iterable
from typing import Any
from xml.etree import ElementTree as ET

import h5py
import numpy as np
import tifffile

from asyncroscopy.data.dose_ledger import record_frame
from asyncroscopy.data.integrity import seal
from asyncroscopy.data.record import acting_role, current_sample, record_fields, sample_of

DEFAULT_ACQUISITION_DIR = "outputs/tiled_acquisitions"
# The dataset attr that keeps the vendor's metadata XML as it came, so a reader can parse it exactly.
VENDOR_METADATA_XML = "vendor_metadata_xml"


def acquisition_filename(
    device: Any,
    acquisition_type: str,
    detector: str,
    data_server: Any = None,
    extension: str = "h5",
) -> Path:
    """Create a timestamped acquisition filename(Tiled uses this to retrieve the data)"""
    save_directory = DEFAULT_ACQUISITION_DIR
    try:
        save_directory = device.acquisition_save_directory
    except AttributeError:
        pass
    if data_server is not None:
        save_directory = data_server.save_path

    directory = Path(save_directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")
    return directory / f"{acquisition_type}_{detector}_{stamp}.{extension.lower().lstrip('.')}"


def _write_tiff(source, path: Path, attrs: dict | None = None) -> None:
    """Write one image to ``path`` as TIFF.

    AutoScript adorned images save themselves natively (embedding their own
    metadata); anything else is a raw array (JEOL/twin) written via tifffile,
    with ``attrs`` (e.g. JEOL's get_detectorsetting() dict) json-encoded into the
    TIFF ImageDescription tag so the provenance survives the format.
    """
    if hasattr(source, "save"): # adorned images from AutoScript have a save method
        source.save(str(path))
    else:
        array = source.data if hasattr(source, "data") and not isinstance(source, np.ndarray) else source
        tifffile.imwrite(str(path), np.asarray(array), description=json.dumps(attrs) if attrs else None)


def save_acquisition(
    device: Any,
    data_server: Any,
    acquisition_type: str,
    detectors: str | list[str] | tuple[str, ...],
    data: Any,
    dataset_name: str = "image",
    dataset_attrs: dict | list[dict] | None = None,
    file_attrs: dict | None = None,
    output_format: str = ".h5",
) -> str:
    """Save one acquisition and return its DATA/Tiled key.

    ``.h5`` writes all detectors into one stacked file; ``.tiff`` writes one
    file per detector sharing a timestamp (TIFF cannot stack), registering each,
    and returns that file's key, or a JSON list of keys for several detectors.

    The file, and each dataset, records ``acquisition_type``: the action role of the command acquiring it
    (``acting_role``; left out outside such a command). An ``.h5`` file also records ``primary_array``, the
    dataset shown by default (the first one). A TIFF file is a single array.
    """
    if output_format not in (".h5", ".tiff"):
        raise ValueError(f"Unsupported output_format {output_format!r}; expected '.h5' or '.tiff'")
    detector_list = list(detectors) if isinstance(detectors, (list, tuple)) else [detectors]
    data_list = list(data) if isinstance(data, (list, tuple)) else [data]
    if not data_list:
        raise ValueError("save_acquisition called with no data to save (empty detector/data list)")
    attrs_list = dataset_attrs if isinstance(dataset_attrs, list) else [dataset_attrs] * len(data_list)
    # Use the value init_device stored and do not call device.get_name here. A device object made without Tango's own initialisation crashes on that call.
    instrument_id = getattr(device, "instrument_id", None) or type(device).__name__
    sample = current_sample(sample_of(device))
    _check_beam_held(device, [attrs_list[0] or {}], sample, instrument_id, acquisition_type)
    role = _role()

    if output_format == ".tiff":
        save_dir = data_server.save_path if data_server is not None else DEFAULT_ACQUISITION_DIR
        directory = Path(save_dir).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        stem = f"{acquisition_type}_{datetime.now().strftime('%Y%m%dT%H%M%S%f')}"
        keys = []
        for index, (source, detector) in enumerate(zip(data_list, detector_list)):
            path = directory / f"{stem}_{detector}.tiff"
            _write_tiff(source, path, {**role, **(attrs_list[index] or {}), **record_fields(instrument_id, acquisition_type, sample)})
            _seal(device, path, instrument_id)
            keys.append(_register(device, data_server, path, attrs_list[0] or {}, sample, instrument_id, ledger=index == 0))
        return keys[0] if len(keys) == 1 else json.dumps(keys)

    has_labeled_datasets = len(detector_list) > 1 or len(data_list) > 1
    detector_label = "_".join([str(detector) for detector in detector_list])
    # Naming statergy which is acts as a "key" for Tiled 
    path = acquisition_filename(device, acquisition_type, detector_label, data_server)


    datasets = []
    # Detector wise, Naming statergy which is acts as a "key" for Tiled 
    for index, source in enumerate(data_list):
        detector = str(detector_list[index]) if index < len(detector_list) else f"item_{index}"
        if dataset_name == "image" and isinstance(detectors, (list, tuple)):
            name = f"image/{detector}"
        else:
            name = f"{dataset_name}/{detector}" if has_labeled_datasets else dataset_name
        attrs = {**role, "detector": detector}
        attrs.update(attrs_list[index] or {})
        datasets.append({"name": name, "source": source, "attrs": attrs})

    described = {**role, "primary_array": datasets[0]["name"]}
    save_acquisition_hdf5(path, datasets, file_attrs={**(file_attrs or {}), **described, **record_fields(instrument_id, acquisition_type, sample)})
    _seal(device, path, instrument_id)
    return _register(device, data_server, path, attrs_list[0] or {}, sample, instrument_id)


def _register(device, data_server, path: Path, attrs: dict, sample: dict, instrument_id: str, ledger: bool = True, spots: list[dict] | None = None) -> str:
    """Register ``path`` with DATA (its key; the path without DATA) and put the exposure in the dose ledger. The beam
    reached the sample whether or not registration works, so a refused registration still leaves the exposure in the
    ledger, under the file's path, before the error goes on."""
    exposures = ([attrs] if spots is None else spots) if ledger else []
    try:
        key = data_server.register_path(str(path)) if data_server is not None else str(path)
    except Exception:
        for one in exposures:
            _ledger(device, one, sample, str(path), instrument_id)
        raise
    for one in exposures:
        _ledger(device, one, sample, key, instrument_id)
    return key


def _check_beam_held(device, exposures: list[dict], sample: dict, instrument_id: str, what: str, kept: Path | None = None) -> None:
    """Refuse to store an acquisition the beam was blanked or stopped during (the device's ``assert_beam_held``). The
    sample was still exposed until then, so its exposures go in the dose ledger first, marked discarded, under the
    quarantined file ``kept`` when there is one."""
    check = getattr(device, "assert_beam_held", None)
    if not callable(check):
        return
    try:
        check()
    except Exception as exc:
        reason = f"discarded: {exc}"
        for one in exposures:
            _ledger(device, one, sample, str(kept) if kept is not None else f"discarded {what}", instrument_id, discarded=reason)
        raise


def quarantine(path: Path) -> Path:
    """Move a vendor file that must not count as data into a ``discarded`` folder beside it (never deleted: it is
    the only record of what the instrument did); returns where it went."""
    path = Path(path)
    target = path.parent / "discarded" / path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    path.replace(target)
    return target


def save_acquisition_stream(
    device: Any,
    data_server: Any,
    acquisition_type: str,
    detector: str,
    dataset_name: str,
    rows: Iterable[np.ndarray],
    row_count: int,
    dataset_attrs: dict,
    spot_attrs: list[dict],
) -> str:
    """Save an acquisition too large to hold while it is taken, one row at a time, and return its DATA/Tiled key.

    The dataset is [row_count, *row.shape], created from the first row. ``rows`` may fill in ``dataset_attrs`` and
    ``spot_attrs`` (one dict per parked beam position, for the dose ledger) as it runs: both are read once it is done.
    If ``rows`` raises, the partial file is removed.
    """
    instrument_id = getattr(device, "instrument_id", None) or type(device).__name__
    sample = current_sample(sample_of(device))
    role = _role()
    path = acquisition_filename(device, acquisition_type, detector, data_server)
    try:
        with h5py.File(path, "w", track_order=True) as h5:
            for key, value in {**role, "primary_array": dataset_name, **record_fields(instrument_id, acquisition_type, sample)}.items():
                h5.attrs[key] = value if isinstance(value, (str, int, float, bool, np.number)) else json.dumps(value)
            dset = None
            for index, row in enumerate(rows):
                row = np.asarray(row)
                if dset is None:
                    dset = h5.create_dataset(dataset_name, shape=(row_count, *row.shape), dtype=row.dtype, chunks=(1, *row.shape))
                dset[index] = row
                h5.flush()
            if dset is None:
                raise ValueError("save_acquisition_stream called with no rows")
            _check_beam_held(device, list(spot_attrs), sample, instrument_id, acquisition_type)
            for key, value in {**role, "detector": detector, **dataset_attrs}.items():
                dset.attrs[key] = value if isinstance(value, (str, int, float, bool, np.number)) else json.dumps(value)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    _seal(device, path, instrument_id)
    return _register(device, data_server, path, {}, sample, instrument_id, spots=list(spot_attrs))


def record_vendor_file(device: Any, path: Path, frame_attrs: dict) -> str:
    """A file the vendor software wrote in a format Tiled does not serve (a Velox .emd): sealed and in the dose ledger
    as one frame (``frame_attrs``); its local path is its key."""
    instrument_id = getattr(device, "instrument_id", None) or type(device).__name__
    key = str(path)
    if callable(getattr(device, "assert_beam_held", None)):
        try:
            device.assert_beam_held()
        except Exception:
            kept = quarantine(Path(path)) if Path(path).exists() else None
            _check_beam_held(device, [frame_attrs], current_sample(sample_of(device)), instrument_id, "vendor file", kept=kept)
    _seal(device, Path(path), instrument_id)
    _ledger(device, frame_attrs, current_sample(sample_of(device)), key, instrument_id)
    return key


def _role() -> dict[str, str]:
    role = acting_role.get()
    return {"acquisition_type": role} if role else {}


def _report(device, message: str) -> None:
    """On the device's error stream; printed for a device object made without Tango's initialisation (no instrument_id),
    whose error stream would abort the process."""
    report = getattr(device, "error_stream", None) if (getattr(device, "instrument_id", None) or "error_stream" in vars(device)) else None
    if callable(report):
        report(message)
    else:
        print(message)


def _seal(device, path: Path, instrument_id: str) -> None:
    """Seal the file just written (its SHA-256 in the integrity manifest), so a later change to it is detected. The
    data is already saved, so a seal that cannot be written is reported on the device's error stream, not raised."""
    try:
        seal(path, key=Path(path).name, writer=instrument_id)
    except Exception as exc:
        _report(device, f"the integrity manifest did not seal {path}: {type(exc).__name__}: {exc}")


def _ledger(device, attrs: dict, sample: dict, key: str, instrument_id: str, discarded: str | None = None) -> None:
    """Add the frame to the dose ledger (the detectors saw one frame). The data is already saved, so a ledger that
    cannot be written is reported on the device's error stream, not raised: a caller that lost the key would take
    the frame again and double the real dose."""
    try:
        recorded = record_frame(attrs, sample.get("sample_load_id"), key, instrument_id, discarded=discarded)
    except Exception as exc:
        _report(device, f"the dose ledger did not record {key}: {type(exc).__name__}: {exc}")
        return
    if not recorded and callable(getattr(device, "frame_attrs", None)) and not attrs.get("dose_not_recorded"):
        _report(device, f"the dose ledger did not record {key}: its attributes do not say where or how it was taken "
                        f"({attrs.get('frame_attrs_error') or 'pass frame_attrs (or scan_frame_attrs) with the save'})")


def xml_leaf_paths(root: ET.Element) -> list[tuple[str, str]]:
    """(path, text) of each element of ``root`` that has text, in document order. The path joins the tags from the
    root down with '.' ('Metadata.Optics.BeamShift.X'). A tag that occurs more than once among its siblings gets its
    index there ('Metadata.Detectors.ScanningDetector[2].DetectorName'). The path has a '.', so it never takes the
    name of a flat key or of an asyncroscopy attr."""
    found: list[tuple[str, str]] = []

    def walk(elem: ET.Element, path: str) -> None:
        if elem.text and elem.text.strip():
            found.append((path, elem.text.strip()))
        tags = [child.tag for child in elem]
        seen: dict[str, int] = {}
        for child in elem:
            index = seen.get(child.tag, 0)
            seen[child.tag] = index + 1
            walk(child, f"{path}.{child.tag}[{index}]" if tags.count(child.tag) > 1 else f"{path}.{child.tag}")

    walk(root, root.tag)
    return found


def save_acquisition_hdf5(path: str | Path, datasets: list[dict], file_attrs: dict | None = None) -> None:
    """Save one acquisition event to one HDF5 file.
    
    Currently supported for AdornedImage datastrucutre, which comes from ThermoFisher TEM's
    """
    with h5py.File(path, "w", track_order=True) as h5:
        for key, value in (file_attrs or {}).items():
            h5.attrs[key] = value if isinstance(value, (str, int, float, bool, np.number)) else json.dumps(value)

        for item in datasets:
            # data is list of AdornedImage(Note: vendor is Thermofisher TEM's), which is typically imported as from autoscript_tem_microscope_client.structures import AdornedImage
            source = item.get("source", item.get("data"))
            data = source.data if hasattr(source, "data") and not isinstance(source, np.ndarray) else source
            name = item["name"]
            if "/" in name:
                group_name, dataset_name = name.rsplit("/", 1)
                group = h5[group_name] if group_name in h5 else h5.create_group(group_name, track_order=True)
                dset = group.create_dataset(dataset_name, data=data, compression=None)
            else:
                dset = h5.create_dataset(name, data=data, compression=None)

            for key, value in item.get("attrs", {}).items():
                dset.attrs[key] = value if isinstance(value, (str, int, float, bool, np.number)) else json.dumps(value)

            metadata = getattr(source, "metadata", None)
            metadata_xml = getattr(metadata, "metadata_as_xml", None) # typically called as : AdornedImage.metadata.metadata_as_xml
            if metadata_xml:
                root = ET.fromstring(metadata_xml)
                # Old keys first and unchanged: the tag, with '_<attr count>' on a repeat. Readers of the older files depend on these suffixes.
                for elem in root.iter():
                    if elem.text and elem.text.strip():
                        key = elem.tag
                        if key in dset.attrs:
                            key = f"{key}_{len(dset.attrs)}"
                        dset.attrs[key] = elem.text.strip()
                for key, text in xml_leaf_paths(root):
                    dset.attrs[key] = text
                dset.attrs[VENDOR_METADATA_XML] = metadata_xml
            elif isinstance(metadata, dict):
                for key, value in metadata.items():
                    dset.attrs[key] = value if isinstance(value, (str, int, float, bool, np.number)) else json.dumps(value)
