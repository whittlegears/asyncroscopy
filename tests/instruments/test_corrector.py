import json

import pytest
import tango

from asyncroscopy.instruments.electron_microscope.hardware.corrector_ceos import (
    CEOSCorrector,
)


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
    from asyncroscopy.instruments.electron_microscope.hardware.corrector_digital_twin import (
        DigitalTwinCorrector,
    )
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


def test_a_correction_larger_than_the_step_limit_never_reaches_the_corrector(limited_corrector_proxy):
    before = json.loads(limited_corrector_proxy.measure_aberrations())["C1"][0]

    with pytest.raises(tango.DevFailed, match="max_step"):
        limited_corrector_proxy.correct(([20e-9], ["C1"]))
    with pytest.raises(tango.DevFailed, match="max_step"):
        limited_corrector_proxy.correct_aberration("C1 20e-9")

    assert json.loads(limited_corrector_proxy.measure_aberrations())["C1"][0] == pytest.approx(before)


def test_the_step_limit_is_the_length_of_x_and_y(limited_corrector_proxy):
    # 4 nm and 4 nm are each under the 5 nm A1 limit, but together 5.7 nm.
    with pytest.raises(tango.DevFailed, match="max_step"):
        limited_corrector_proxy.correct(([4e-9, 4e-9], ["A1"]))
    limited_corrector_proxy.correct(([3e-9, 3e-9], ["A1"]))


def test_small_steps_cannot_add_up_past_the_total_until_measured_again(limited_corrector_proxy):
    limited_corrector_proxy.measure_aberrations()
    limited_corrector_proxy.correct(([10e-9], ["C1"]))
    limited_corrector_proxy.correct(([10e-9], ["C1"]))
    with pytest.raises(tango.DevFailed, match="max_total_since_measurement"):
        limited_corrector_proxy.correct(([10e-9], ["C1"]))

    limited_corrector_proxy.measure_aberrations()  # measuring C1 again resets its total
    limited_corrector_proxy.correct(([-10e-9], ["C1"]))

    used = json.loads(limited_corrector_proxy.get_correction_limits())
    assert used["max_step"] == {"C1": 10e-9, "A1": 5e-9}
    assert used["applied_since_measurement"]["C1"] == pytest.approx(10e-9)


def test_limits_must_name_real_aberrations_and_be_positive():
    from asyncroscopy.instruments.electron_microscope.hardware.corrector import (
        _parse_limits,
    )

    with pytest.raises(ValueError, match="unknown aberrations"):
        _parse_limits('{"C 1": 1e-9}', "max_step")
    with pytest.raises(ValueError, match="> 0"):
        _parse_limits('{"C1": 0}', "max_step")


def test_the_ceos_driver_connects_fast_and_waits_long_for_replies(monkeypatch):
    from types import SimpleNamespace

    from asyncroscopy.instruments.electron_microscope.hardware import corrector_ceos

    reply = CEOSCorrector._encode_netstring({"jsonrpc": "2.0", "id": 1, "result": None})
    seen = {}

    class FakeSocket:
        remaining = reply

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def settimeout(self, seconds):
            seen["reply_timeout"] = seconds

        def sendall(self, data):
            pass

        def recv(self, size):
            chunk, self.remaining = self.remaining[:size], self.remaining[size:]
            return chunk

    def fake_connect(address, timeout):
        seen["connect_timeout"] = timeout
        return FakeSocket()

    monkeypatch.setattr(corrector_ceos.socket, "create_connection", fake_connect)
    device = SimpleNamespace(
        ceos_host="ceos.example", ceos_port=9092, connect_timeout_s=5.0, command_timeout_s=300.0, _message_id=1,
        _last_status="", set_state=lambda state: None, _encode_netstring=CEOSCorrector._encode_netstring,
        _recv_netstring=CEOSCorrector._recv_netstring, _decode_netstring=CEOSCorrector._decode_netstring,
        _rpc_error=CEOSCorrector._rpc_error,
    )

    CEOSCorrector._call(device, "getInfo")

    assert seen == {"connect_timeout": 5.0, "reply_timeout": 300.0}
