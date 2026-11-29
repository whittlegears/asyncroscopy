"""The EELS path as the Spectra 300 runs it today, for tests only.

* ``FakeGatan``: a stand-in for the Gatan DigitalMicrograph EELS server (``asyncroscopy/APIservers/GatanEELSserver``
  upstream), served by Pyro5 on 127.0.0.1 at a free port. It answers the same calls; its spectrum is made up.
* ``EELSBase`` and ``EELS``: a copy of the attribute and command interface of the EELS device at upstream commit
  06937bd, which the microscope's device servers still run: plain ``tango.server.command`` (no action_hints), exposure
  time and frame count as attributes only. Two changes: hardware_host has no default (the upstream default is the
  real Gatan PC), and the file is written here as that commit's ``save_acquisition`` writes it.
* ``SpectrumStore``: a DATA device reduced to what the EELS device calls (save_path, register_path), which registers
  each file with its own local Tiled server.
"""

from __future__ import annotations

import asyncio
import threading
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import Pyro5.api
import tango
from tango import AttrWriteType, DevState, DevVarFloatArray
from tango.server import Device, attribute, command, device_property

CHANNELS = 256
OFFSET_EV = -20.0
DISPERSION_EV = 0.25


@Pyro5.api.expose
class FakeGatan:
    """The Gatan server's calls. A zero-loss peak on a falling background, scaled by exposure and frames."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.spectroscopy_mode = False

    def check_server(self):
        return "EELS Pyro5 1 server running."

    def initialize_eels(self):
        self.calls.append(("initialize_eels",))
        self.spectroscopy_mode = True  # the real server returns nothing either

    def set_eels_offset(self, offset):
        self.calls.append(("set_eels_offset", offset))
        return f"EELS {offset}"

    def get_eels_spectrum(self, exposure_time, number_of_frames=1):
        self.calls.append(("get_eels_spectrum", exposure_time, number_of_frames))
        energy = OFFSET_EV + DISPERSION_EV * np.arange(CHANNELS)
        counts = 1e4 * np.exp(-0.5 * (energy / 1.0) ** 2) + 50.0 * np.exp(-np.clip(energy, 0, None) / 30.0)
        return (counts * exposure_time * number_of_frames).tolist(), OFFSET_EV, DISPERSION_EV

    def get_available_dispersions(self):
        return "0: 0.1, 1: 0.25, "

    def get_eels_dispersion(self):
        return "1", str(DISPERSION_EV)

    def set_eels_dispersion(self, dispersion_index):
        self.calls.append(("set_eels_dispersion", dispersion_index))

    def get_eels_aperture(self):
        return "2.5 mm"

    def set_eels_aperture(self, aperture_index):
        self.calls.append(("set_eels_aperture", aperture_index))

    def get_available_apertures(self):
        return "0: 2.5 mm, 1: 5 mm, "


def serve_fake_gatan() -> tuple[Pyro5.api.Daemon, FakeGatan, int]:
    """Start FakeGatan on 127.0.0.1 at a free port, as object eels_server, in a daemon thread."""
    daemon = Pyro5.api.Daemon(host="127.0.0.1", port=0)
    gatan = FakeGatan()
    daemon.register(gatan, objectId="eels_server")
    threading.Thread(target=daemon.requestLoop, daemon=True).start()
    return daemon, gatan, int(daemon.locationStr.rsplit(":", 1)[1])


class EELSBase(Device):
    """Hardware-independent Tango API for an EELS detector (06937bd)."""

    data_device_address = device_property(dtype=str, default_value="")

    exposure_time = attribute(label="Exposure Time", dtype=float, access=AttrWriteType.READ_WRITE, unit="s", format="%e",
                              min_value=1e-6, max_value=5, doc="Exposure time in seconds (e.g. 1e-3 = 1 ms)")
    number_of_frames = attribute(label="Number of Frames", dtype=int, access=AttrWriteType.READ_WRITE, min_value=1, max_value=5,
                                 doc="Number of frames to sum for one spectrum")
    offset = attribute(label="Energy Offset", dtype=float, access=AttrWriteType.READ_WRITE, unit="eV", format="%e",
                       doc="Configured EELS spectrum energy offset in electronvolts")

    def init_device(self) -> None:
        Device.init_device(self)
        self.set_state(DevState.ON)
        self._exposure_time = 1e-4
        self._number_of_frames = 1
        self._offset = float("nan")
        self._data_proxy = None

    def _get_data_proxy(self):
        if self._data_proxy is None and self.data_device_address:
            self._data_proxy = tango.DeviceProxy(self.data_device_address)
        return self._data_proxy

    def read_exposure_time(self) -> float:
        return self._exposure_time

    def write_exposure_time(self, value: float) -> None:
        self._exposure_time = float(value)

    def read_number_of_frames(self) -> int:
        return self._number_of_frames

    def write_number_of_frames(self, value: int) -> None:
        self._number_of_frames = int(value)

    def read_offset(self) -> float:
        return self._offset

    def write_offset(self, value: float) -> None:
        self._write_offset(float(value))
        self._offset = float(value)

    @command(dtype_out=bool)
    def initialize_eels(self) -> bool:
        """Initialize spectroscopy mode and verify the EELS hardware."""
        return self._initialize_eels()

    @command(dtype_out=str)
    def acquire_eels_spectrum(self) -> str:
        """Acquire a spectrum and return its DATA/Tiled key or local path."""
        return self._acquire_eels_spectrum()

    @command(dtype_out=str)
    def get_available_dispersions(self) -> str:
        return self._call_eels("get_available_dispersions")

    @command(dtype_out=DevVarFloatArray)
    def get_eels_dispersion(self) -> list[float]:
        index, dispersion = self._call_eels("get_eels_dispersion")
        return [float(index), float(dispersion)]

    @command(dtype_in=int)
    def set_eels_dispersion(self, dispersion_index: int) -> None:
        self._call_eels("set_eels_dispersion", int(dispersion_index))

    @command(dtype_out=str)
    def get_eels_aperture(self) -> str:
        return self._call_eels("get_eels_aperture")

    @command(dtype_in=int)
    def set_eels_aperture(self, aperture_index: int) -> None:
        self._call_eels("set_eels_aperture", int(aperture_index))

    @command(dtype_out=str)
    def get_available_apertures(self) -> str:
        return self._call_eels("get_available_apertures")


class EELS(EELSBase):
    """Gatan-backed EELS detector (06937bd), over Pyro."""

    hardware_host = device_property(dtype=str, default_value="")
    hardware_port = device_property(dtype=int, default_value=9091)

    def init_device(self) -> None:
        super().init_device()
        self._eels_uri = f"PYRO:eels_server@{self.hardware_host}:{self.hardware_port}"
        try:
            if not self.hardware_host or not self._call_eels("check_server"):
                raise ConnectionError("EELS server did not respond")
        except Exception as exc:
            self.set_state(DevState.FAULT)
            self.error_stream(f"Gatan EELS connection failed: {exc}")

    def _call_eels(self, method_name: str, *args):
        proxy = Pyro5.api.Proxy(self._eels_uri)
        try:
            return getattr(proxy, method_name)(*args)
        finally:
            proxy._pyroRelease()

    def _initialize_eels(self) -> bool:
        return self._call_eels("initialize_eels") is not False

    def _write_offset(self, offset: float) -> None:
        self._call_eels("set_eels_offset", float(offset))

    def _acquire_eels_spectrum(self) -> str:
        spectrum, start_energy, dispersion = self._call_eels("get_eels_spectrum", self.read_exposure_time(), self.read_number_of_frames())
        self._offset = float(start_energy)
        attrs = {"acquisition_type": "spectrum", "detector": "eels", "offset": float(start_energy), "start_energy": float(start_energy),
                 "dispersion": float(dispersion), "energy_units": "eV", "dispersion_units": "eV/channel",
                 "exposure_time": self.read_exposure_time(), "number_of_frames": self.read_number_of_frames()}
        data = self._get_data_proxy()
        path = Path(data.save_path) / f"spectrum_eels_{datetime.now().strftime('%Y%m%dT%H%M%S%f')}.h5"
        with h5py.File(path, "w", track_order=True) as h5:
            dset = h5.create_dataset("spectrum", data=np.asarray(spectrum))
            for key, value in attrs.items():
                dset.attrs[key] = value
        return data.register_path(str(path))


class SpectrumStore(Device):
    """What the EELS device asks of a DATA device: where to save, and to register the file with Tiled."""

    store_path = device_property(dtype=str, default_value="")

    save_path = attribute(dtype=str, access=AttrWriteType.READ)
    tiled_uri = attribute(dtype=str, access=AttrWriteType.READ)

    def init_device(self) -> None:
        from tiled.server import SimpleTiledServer

        Device.init_device(self)
        self._dir = Path(self.store_path).resolve()
        (self._dir / "files").mkdir(parents=True, exist_ok=True)
        self._tiled = SimpleTiledServer(directory=self._dir / "catalog", readable_storage=[self._dir / "files"])
        self.set_state(DevState.ON)

    def delete_device(self) -> None:
        self._tiled.close()

    def read_save_path(self) -> str:
        return str(self._dir / "files")

    def read_tiled_uri(self) -> str:
        return self._tiled.uri

    @command(dtype_in=str, dtype_out=str)
    def register_path(self, path: str) -> str:
        from tiled.client import from_uri
        from tiled.client.register import identity, register

        asyncio.run(register(from_uri(self._tiled.uri), path, walkers=["tiled.client.register:one_node_per_item"], key_from_filename=identity))
        return Path(path).name
