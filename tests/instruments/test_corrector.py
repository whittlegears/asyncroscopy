import json

import pytest
import tango

from asyncroscopy.instruments.electron_microscope.hardware.corrector_ceos import CEOSCorrector


def test_digital_twin_corrector_reports_ceos_compatible_info(corrector_proxy):
    payload = json.loads(corrector_proxy.get_info())

    assert payload["jsonrpc"] == "2.0"
    # It speaks the CEOS API but does not claim to be a CEOS corrector.
    assert payload["result"]["manufacturer"] == "asyncroscopy digital twin" and payload["result"]["emulates"] == "CEOS corrector API"
    assert payload["result"]["simulation"] is True
    assert corrector_proxy.state() == tango.DevState.ON


def test_digital_twin_tableau_and_correction_round_trip(corrector_proxy):
    initial = json.loads(corrector_proxy.acquire_tableau("Fast 1"))
    initial_c1 = initial["result"]["aberrations"]["C1"][0]

    response = json.loads(corrector_proxy.correct_aberration("C1 8e-9"))
    measured = json.loads(corrector_proxy.acquire_tableau("Fast 1"))

    assert response["result"]["corrected"] is True
    assert measured["result"]["aberrations"]["C1"][0] == pytest.approx(
        initial_c1 - 8e-9
    )


def test_simulation_coefficients_are_absolute_and_validate_shape(corrector_proxy):
    coefficients = json.loads(corrector_proxy.get_aberrations_coeff_sim())
    coefficients["C1"] = [12e-9]
    corrector_proxy.set_aberrations_coeff_sim(json.dumps(coefficients))

    updated = json.loads(corrector_proxy.get_aberrations_coeff_sim())
    assert updated["C1"] == pytest.approx([12e-9])

    coefficients["C1"] = [1.0, 2.0]
    with pytest.raises(tango.DevFailed):
        corrector_proxy.set_aberrations_coeff_sim(json.dumps(coefficients))


def test_only_the_twin_corrector_has_simulated_aberrations_and_only_for_the_operator():
    from asyncroscopy.instruments.electron_microscope.hardware.corrector_digital_twin import DigitalTwinCorrector
    from asyncroscopy.utils.commands import declared_hints

    names = ("set_aberrations_coeff_sim", "get_aberrations_coeff_sim")
    assert not set(names) & set(declared_hints(CEOSCorrector))
    assert all(declared_hints(DigitalTwinCorrector)[name]["operator_only"] is True for name in names)


def test_ceos_netstring_codec_round_trip():
    payload = {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "acquireTableau",
        "params": {"tabType": "Fast", "angle": 1.0},
    }

    encoded = CEOSCorrector._encode_netstring(payload)
    decoded = json.loads(CEOSCorrector._decode_netstring(encoded))

    assert decoded == payload


class FragmentedSocket:
    def __init__(self, chunks):
        self.chunks = list(chunks)

    def recv(self, _bufsize):
        return self.chunks.pop(0) if self.chunks else b""


def test_ceos_netstring_receiver_handles_fragmented_payload():
    raw = CEOSCorrector._encode_netstring({"result": {"ok": True}})
    socket = FragmentedSocket([raw[:3], raw[3:9], raw[9:]])

    assert CEOSCorrector._recv_netstring(socket) == raw


def test_the_ceos_corrector_sends_no_correction_until_its_writes_are_allowed():
    from types import SimpleNamespace

    sent = []
    device = SimpleNamespace(allow_writes=False, _call=lambda method, params=None: sent.append((method, params)) or "{}")
    device._correct_aberration = lambda name, values: CEOSCorrector._correct_aberration(device, name, values)
    for write in (CEOSCorrector._correct_aberration, CEOSCorrector._correct):
        with pytest.raises(tango.DevFailed) as refused:
            write(device, "C1", [1e-9])
        assert refused.value.args[0].reason == "CorrectorWritesOff"
    assert not sent
    device.allow_writes = True
    CEOSCorrector._correct_aberration(device, "C1", [1e-9])
    assert sent == [("correctAberration", {"name": "C1", "value": [1e-9]})]
    assert CEOSCorrector.TangoClassClass.device_property_list["allow_writes"][2] is False


def test_a_stopped_corrector_refuses_tableaux_measurements_and_corrections_until_clear_stop(corrector_proxy):
    corrector_proxy.stop()
    for call in (
        lambda: corrector_proxy.acquire_tableau("Fast 1"),
        lambda: corrector_proxy.measure_c1a1(),
        lambda: corrector_proxy.measure_aberrations(),
        lambda: corrector_proxy.correct_aberration("C1 1e-9"),
        lambda: corrector_proxy.correct([[1e-9], ["C1"]]),
    ):
        with pytest.raises(tango.DevFailed, match="clear_stop"):
            call()
    corrector_proxy.clear_stop()
    assert "result" in json.loads(corrector_proxy.acquire_tableau("Fast 1"))


def test_an_unreadable_stop_file_keeps_the_device_stopped(tmp_path, monkeypatch):
    from asyncroscopy.instruments.common import stop_latch

    monkeypatch.setenv(stop_latch.STOP_DIR_ENV, str(tmp_path))
    stop_latch.stop_path("asyncroscopy/corrector/default").write_text("{not json", encoding="utf-8")
    assert stop_latch.load("asyncroscopy/corrector/default")
    assert stop_latch.load("asyncroscopy/corrector/other") == ""
