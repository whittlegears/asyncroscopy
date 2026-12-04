import pytest
import yaml

from startup_guis import mcp_gui, server_gui
from startup_scripts import run_mcp, run_servers


def test_server_gui_builds_server_yaml():
    config = run_servers.server_config_from_values(
        {
            'instrument': {
                'class_name': 'AutoScriptMicroscope',
                'file': 'asyncroscopy/instruments/electron_microscope/auto_script.py',
                'description': 'Real microscope',
            },
            'instrument_file': 'asyncroscopy/instruments/electron_microscope/auto_script.py',
            'hardware_host': '10.0.0.1',
            'hardware_port': '9095',
            'hardware_timeout_seconds': '120',
            'devices': {
                'data': {'module_name': 'asyncroscopy.data.data'},
                'scan': {'module_name': 'asyncroscopy.instruments.electron_microscope.hardware.scan'},
            },
            'enabled_devices': {'data': True, 'scan': False},
            'tango_host': 'localhost',
            'tango_port': '9094',
            'reset_database_file': True,
            'tiled_host': 'localhost',
            'tiled_port': '9091',
            'acquisition_dir': 'outputs/tiled_acquisitions',
            'tiled_autostart': True,
            'tiled_register_on_startup': False,
            'device_timeout_seconds': '120',
        }
    )

    assert config['instrument']['file'] == 'asyncroscopy/instruments/electron_microscope/auto_script.py'
    assert config['instrument']['hardware_host'] == '10.0.0.1'
    assert config['instrument']['hardware_port'] == 9095
    assert config['instrument']['timeout_seconds'] == 120
    assert config['devices'] == {'data': {'module_name': 'asyncroscopy.data.data'}}
    assert config['tango'] == {'host': 'localhost', 'port': 9094, 'reset_database_file': True}
    assert config['tiled']['register_on_startup'] is False
    assert config['device_timeout_seconds'] == 120


def test_server_gui_omits_hardware_host_port_for_digital_twin_file():
    config = run_servers.server_config_from_values(
        {
            'instrument': {
                'class_name': 'AutoScriptMicroscope',
                'file': 'asyncroscopy/instruments/electron_microscope/auto_script.py',
                'description': 'Real microscope',
                'hardware_host': '10.0.0.1',
                'hardware_port': 9095,
            },
            'instrument_file': 'asyncroscopy/instruments/electron_microscope/digital_twin.py',
            'hardware_host': '10.0.0.1',
            'hardware_port': '9095',
            'hardware_timeout_seconds': '120',
            'devices': {'data': {'module_name': 'asyncroscopy.data.data'}},
            'enabled_devices': {'data': True},
            'tango_host': 'localhost',
            'tango_port': '9094',
            'reset_database_file': True,
            'tiled_host': 'localhost',
            'tiled_port': '9091',
            'acquisition_dir': 'outputs/tiled_acquisitions',
            'tiled_autostart': True,
            'tiled_register_on_startup': False,
            'device_timeout_seconds': '120',
        }
    )

    assert config['instrument']['class_name'] == 'DigitalTwin'
    assert 'hardware_host' not in config['instrument']
    assert 'hardware_port' not in config['instrument']


def test_server_gui_reads_and_writes_line_and_combo_inputs():
    class FakeLineEdit:
        def __init__(self):
            self.value = ''

        def text(self):
            return self.value

        def setText(self, value):
            self.value = value

    class FakeComboBox:
        def __init__(self):
            self.value = ''

        def currentText(self):
            return self.value

        def setCurrentText(self, value):
            self.value = value

    class FakeGui:
        input_text = server_gui.ServerGui.input_text
        set_input_text = server_gui.ServerGui.set_input_text

    gui = FakeGui()
    gui.inputs = {'line': FakeLineEdit(), 'combo': FakeComboBox()}

    gui.set_input_text('line', 'localhost')
    gui.set_input_text('combo', server_gui.PROJECT_DIR / 'outputs' / 'tiled_acquisitions')

    assert gui.input_text('line') == 'localhost'
    assert gui.input_text('combo') == 'outputs/tiled_acquisitions'


def test_mcp_gui_builds_mcp_yaml():
    config = run_mcp.mcp_config_from_values(
        {
            'tango_host': '10.0.0.2',
            'tango_port': '9094',
            'name': 'Spectra300_MCP',
            'transport': 'streamable-http',
            'http_host': '0.0.0.0',
            'http_port': '8000',
            'data_device_address': 'asyncroscopy/data/default',
            'quiet': True,
            'blocked_classes': 'DataBase, DServer',
            'blocked_functions': '"*":\n  - Init\n  - Kill\n',
        }
    )

    assert config['tango'] == {'host': '10.0.0.2', 'port': 9094}
    assert config['mcp']['http_host'] == '0.0.0.0'
    assert config['mcp']['blocked_classes'] == ['DataBase', 'DServer']
    assert config['mcp']['blocked_functions'] == {'*': ['Init', 'Kill']}


def test_the_shipped_server_configs_name_instrument_files_that_exist():
    for path in run_servers.server_config_paths(run_servers.PROJECT_DIR / "configs"):
        file = yaml.safe_load(path.read_text())["instrument"]["file"]
        assert (run_servers.PROJECT_DIR / file).is_file(), (path.name, file)


def test_the_guis_define_no_config_logic_of_their_own():
    for name in ("server_config_from_values", "class_name_from_file", "project_path_text", "uses_hardware_connection"):
        assert getattr(server_gui, name, None) in (None, getattr(run_servers, name))
    for name in ("mcp_config_from_values", "parse_int_safe"):
        assert getattr(mcp_gui, name, None) in (None, getattr(run_mcp, name))
    assert not hasattr(server_gui, "DEVICE_MODULES") and not hasattr(server_gui, "INSTRUMENT_FILES")


@pytest.fixture
def server_window(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from startup_guis.qt_compat import QApplication

    app = QApplication.instance() or QApplication([])
    window = server_gui.ServerGui()
    yield window
    window.close()
    app.processEvents()


def test_a_loaded_config_offers_its_own_devices_ticked(server_window, tmp_path):
    path = tmp_path / "lab.yaml"
    config = dict(server_window.default_config)
    config["devices"] = {"data": {"module_name": "asyncroscopy.data.data"}, "lab_detector": {"module_name": "lab.detector"}}
    config["instrument"] = {**config["instrument"], "file": "asyncroscopy/instruments/electron_microscope/jeol.py"}
    path.write_text(yaml.safe_dump(config))

    server_window.load_config_from_path(path)

    assert set(server_window.device_checks) == {"data", "lab_detector"}
    assert all(checkbox.isChecked() for checkbox in server_window.device_checks.values())
    assert server_window.current_config()["instrument"]["file"] == "asyncroscopy/instruments/electron_microscope/jeol.py"
    assert server_window.current_config()["devices"] == config["devices"]
    server_window.device_checks["lab_detector"].setChecked(False)
    assert server_window.current_config()["devices"] == {"data": {"module_name": "asyncroscopy.data.data"}}


GOLD = "asyncroscopy/instruments/electron_microscope/polycrystalline_gold_digital_twin.py"


def test_the_instrument_class_is_the_one_that_subclasses_something():
    assert run_servers.class_name_from_file(GOLD) == "PolycrystallineGoldDigitalTwin"


def _devices_of(name):
    return yaml.safe_load((server_gui.CONFIG_DIR / name).read_text())["devices"]


def test_the_devices_are_exactly_the_loaded_configs_whatever_was_loaded_before(server_window):
    server_window.load_config_from_path(server_gui.CONFIG_DIR / "Spectra300.yaml")
    assert server_window.current_config()["devices"] == _devices_of("Spectra300.yaml")

    server_window.load_config_from_path(server_gui.CONFIG_DIR / "Test.yaml")
    assert set(server_window.device_checks) == set(_devices_of("Test.yaml"))
    assert server_window.current_config()["devices"] == _devices_of("Test.yaml")

    server_window.load_config_from_path(server_gui.CONFIG_DIR / "covalent-F200.yaml")
    assert "corrector" not in server_window.device_checks
    assert server_window.current_config()["devices"] == _devices_of("covalent-F200.yaml")


def test_the_config_list_offers_only_server_configs(server_window):
    combo = server_window.config_combo
    offered = {combo.itemText(i) for i in range(combo.count())}
    assert "DigitalTwin.yaml" in offered
    assert not offered & {"mcp.yaml", "gemma-llm.yaml", "Segmentation.yaml"}


def test_server_config_list_reads_yml_and_skips_configs_without_an_instrument(tmp_path):
    (tmp_path / "a.yaml").write_text("instrument: {file: x/twin.py}\ndevices: null\n")
    (tmp_path / "b.yml").write_text("instrument: {file: y/other.py}\n")
    (tmp_path / "mcp.yaml").write_text("mcp: {name: x}\n")
    (tmp_path / "broken.yaml").write_text("devices: [not, a, mapping")
    assert [p.name for p in run_servers.server_config_paths(tmp_path)] == ["a.yaml", "b.yml"]


def test_the_instrument_is_the_loaded_configs_with_no_picker(server_window):
    assert "instrument_file" not in server_window.inputs
    server_window.load_config_from_path(server_gui.CONFIG_DIR / "polycrystalline_gold.yaml")
    gold = yaml.safe_load((server_gui.CONFIG_DIR / "polycrystalline_gold.yaml").read_text())["instrument"]
    instrument = server_window.current_config()["instrument"]
    assert instrument["file"] == GOLD
    assert instrument["class_name"] == gold["class_name"]
    assert instrument["description"] == gold["description"]
    assert instrument["properties"] == gold["properties"]


@pytest.mark.parametrize(
    "text, problem",
    [
        ("", "no instrument: section"),
        ("- a\n- list\n", "not a YAML mapping"),
        ("mcp: {name: x}\n", "no instrument: section"),
        ("instrument: null\n", "no instrument: section"),
        ("instrument: {class_name: DigitalTwin}\n", "instrument: has no file"),
        (f"instrument: {{file: {GOLD}}}\ndevices: [stage, camera]\n", "devices: must be a mapping"),
        (f"instrument: {{file: {GOLD}}}\ndevices: {{5: {{module_name: x}}}}\n", "device names must be text"),
    ],
)
def test_a_config_run_servers_would_refuse_is_not_loaded(server_window, tmp_path, text, problem):
    before = server_window.current_config()
    path = tmp_path / "bad.yaml"
    path.write_text(text)

    server_window.load_config_from_path(path)

    assert server_window.current_config() == before
    assert f"Not loaded {path}: {problem}" in server_window.output.toPlainText()


def test_the_dropdown_never_names_a_config_that_is_not_loaded(server_window, tmp_path):
    combo = server_window.config_combo
    outside = tmp_path / "DigitalTwin.yaml"
    outside.write_text((server_gui.CONFIG_DIR / "Spectra300.yaml").read_text())

    server_window.load_config_from_path(outside)
    assert combo.currentText() == ""
    assert server_window.current_config()["instrument"]["file"].endswith("auto_script.py")

    combo.textActivated.emit("DigitalTwin.yaml")
    assert combo.currentText() == "DigitalTwin.yaml"
    assert server_window.current_config()["instrument"]["file"] == "asyncroscopy/instruments/electron_microscope/digital_twin.py"


def test_rebuilding_the_devices_leaves_no_old_checkbox_in_the_window(server_window):
    from startup_guis.shared import CheckBox

    for name in ("Spectra300.yaml", "Test.yaml", "covalent-F200.yaml"):
        server_window.load_config_from_path(server_gui.CONFIG_DIR / name)
    in_window = server_window.devices_section.findChildren(CheckBox)
    assert sorted(in_window, key=id) == sorted(server_window.device_checks.values(), key=id)


def test_an_instrument_file_that_does_not_parse_is_reported_not_guessed(tmp_path):
    broken = tmp_path / "broken_instrument.py"
    broken.write_text("class Broken(:\n")
    with pytest.raises(SyntaxError):
        run_servers.class_name_from_file(str(broken))
