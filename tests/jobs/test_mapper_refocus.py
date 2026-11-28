"""Refocus during a map: the Mapper runs a Tuner job every N tiles.

The refocus Mapper (tests/conftest.py, asyncroscopy/mapper/refocus) maps the tuner twin,
whose specimen height changes across the stage, with the Tuner on the same twin. Done when:

* a map with a hidden focus error ends in focus, with one refocus per every_tiles tiles;
* the map's dose estimate counts each refocus's budget;
* a plan the Tuner would refuse is refused with the map, before anything moves;
* aborting the map during a refocus aborts the refocus, and the Tuner restores the focus;
* a dry run runs no refocus.
"""

from __future__ import annotations

import json
import time

import pytest
import tango

FOV = 1e-7
# 2 x 2 tiles of 100 nm at 20 % overlap, clear of every field the Tuner tests image on this twin
# (x from -400 to 400 nm, y at +/-150 nm), since the twin keeps the dose each spot has had.
BOX = [-0.9e-7, 0.9e-7, 2.6e-7, 2.6e-7 + FOV * 1.8]
PLAN = {"box_m": BOX, "fov_m": FOV, "overlap": 0.2, "imsize": 32, "dwell_s": 1e-6, "stitch": False}
REFOCUS = {"every_tiles": 2, "strategy": "image_metric", "dose_budget_e_per_a2": 1500.0}


def call(proxy, verb, payload):
    return json.loads(getattr(proxy, verb)(json.dumps(payload)))


def wait(proxy, job_id, timeout=300):
    deadline = time.time() + timeout
    while (status := call(proxy, "job_status", {"job_id": job_id}))["state"] not in {"done", "failed", "aborted"}:
        assert time.time() < deadline, status
        time.sleep(0.05)
    return status


@pytest.fixture(scope="module")
def mapper(tango_ctx):
    proxy = tango.DeviceProxy(tango_ctx.get_device_access("asyncroscopy/mapper/refocus"))
    proxy.set_timeout_millis(120_000)
    return proxy


@pytest.fixture(scope="module")
def tuner(tango_ctx):
    proxy = tango.DeviceProxy(tango_ctx.get_device_access("asyncroscopy/tuner/default"))
    proxy.set_timeout_millis(60_000)
    return proxy


@pytest.fixture
def twin(tango_ctx):
    """The tuner twin with a hidden 150 nm focus error, at zero defocus, beam blanked."""
    proxy = tango.DeviceProxy(tango_ctx.get_device_access("asyncroscopy/digitaltwin/tuner"))
    device = tango.Util.instance().get_device_by_name("asyncroscopy/digitaltwin/tuner")
    scan = tango.DeviceProxy(tango_ctx.get_device_access("asyncroscopy/scan/tuner"))
    # A map sets its own field and scan settings and leaves them; the Tuner tests on this twin expect theirs back.
    before = {"fov": proxy.get_fov(), "imsize": scan.imsize, "dwell_time": scan.dwell_time, "scan_region": list(scan.scan_region)}
    proxy.set_defocus(0.0)
    proxy.set_stigmator([0.0, 0.0])
    proxy.blank_beam()
    device.set_focus_error(150e-9, (0.0, 0.0))
    yield proxy, device
    device.set_focus_error(0.0, (0.0, 0.0))
    proxy.set_defocus(0.0)
    proxy.move_stage([0.0, 0.0, 0.0, 0.0, 0.0])
    proxy.set_fov(before["fov"])
    scan.imsize, scan.dwell_time, scan.scan_region = before["imsize"], before["dwell_time"], before["scan_region"]


def test_a_map_refocuses_every_n_tiles_and_ends_in_focus(mapper, twin):
    proxy, device = twin
    reserved = call(mapper, "reserve", {"plan": {**PLAN, "refocus": REFOCUS}})
    assert "error" not in reserved, reserved
    assert reserved["estimate"]["tiles"] == 4
    started = call(mapper, "start", {"reservation_id": reserved["reservation_id"]})
    status = wait(mapper, started["job_id"])
    results = call(mapper, "results", {"job_id": started["job_id"]})
    call(mapper, "release", {"reservation_id": reserved["reservation_id"]})

    assert status["state"] == "done", status
    refocus = results["summary"]["refocus"]
    assert (refocus["runs"], refocus["done"], refocus["failed"]) == (2, 2, 0)  # before tiles 0 and 2
    assert refocus["last"]["tile"] == 2 and refocus["last"]["dose_e_per_a2"] <= REFOCUS["dose_budget_e_per_a2"]
    # The last tile is a few tens of nanometres from the last refocus, and the specimen is nearly flat there.
    assert abs(device._focus_truth()["c1_m"]) < 10e-9
    assert json.loads(proxy.get_parameters())["beam_blanked"] is True


def test_the_dose_estimate_counts_every_refocus(mapper):
    plain = call(mapper, "reserve", {"plan": PLAN})
    call(mapper, "release", {"reservation_id": plain["reservation_id"]})
    refocusing = call(mapper, "reserve", {"plan": {**PLAN, "refocus": REFOCUS}})
    call(mapper, "release", {"reservation_id": refocusing["reservation_id"]})

    added = refocusing["estimate"]["max_dose_e_per_a2"] - plain["estimate"]["max_dose_e_per_a2"]
    assert refocusing["estimate"]["refocus_dose_e_per_a2"] == pytest.approx(added, rel=1e-6)
    assert added >= REFOCUS["dose_budget_e_per_a2"]  # at least one refocus budget per overlapping tile


@pytest.mark.parametrize("refocus, words", [
    ({"every_tiles": 2}, "dose_budget_e_per_a2"),
    ({"every_tiles": 0, "dose_budget_e_per_a2": 100.0}, "minimum of 1"),
    ({**REFOCUS, "fov_m": 2 * FOV}, "larger than"),
    ({**REFOCUS, "dose_budget_e_per_a2": 1e-3}, "Tuner"),  # the Tuner's own refusal, at the map's reserve
])
def test_a_refocus_plan_that_cannot_run_is_refused_at_reserve(mapper, refocus, words):
    reply = call(mapper, "reserve", {"plan": {**PLAN, "refocus": refocus}})
    assert reply["error"]["code"] == "plan_rejected", reply
    assert words in reply["error"]["message"]


def test_aborting_the_map_during_a_refocus_aborts_it_and_restores_the_focus(mapper, tuner, twin):
    proxy, _device = twin
    reserved = call(mapper, "reserve", {"plan": {**PLAN, "refocus": REFOCUS}})
    started = call(mapper, "start", {"reservation_id": reserved["reservation_id"]})
    deadline = time.time() + 60
    while not any(job["state"] == "running" for job in json.loads(tuner.get_jobs())["jobs"]):
        assert time.time() < deadline, "the first refocus never started"
        time.sleep(0.01)
    call(mapper, "abort", {"job_id": started["job_id"]})
    status = wait(mapper, started["job_id"])
    call(mapper, "release", {"reservation_id": reserved["reservation_id"]})

    assert status["state"] == "aborted", status
    assert json.loads(tuner.get_jobs())["jobs"] == []  # the refocus stopped and its reservation was freed
    assert proxy.get_defocus() == pytest.approx(0.0, abs=1e-12)  # the Tuner put back the defocus it started from


def test_a_dry_run_runs_no_refocus(mapper, tuner):
    reserved = call(mapper, "reserve", {"plan": {**PLAN, "refocus": REFOCUS, "dry_run": True}})
    assert "error" not in reserved, reserved
    started = call(mapper, "start", {"reservation_id": reserved["reservation_id"]})
    status = wait(mapper, started["job_id"])
    results = call(mapper, "results", {"job_id": started["job_id"]})
    call(mapper, "release", {"reservation_id": reserved["reservation_id"]})

    assert status["state"] == "done", status
    assert results["summary"]["refocus"]["runs"] == 0
