#!/usr/bin/env python 
from __future__ import annotations 

import sys 
from pathlib import Path 

import yaml

PROJECT_DIR = Path(__file__).resolve().parents[1] 
if str(PROJECT_DIR) not in sys.path: 
    sys.path.insert(0, str(PROJECT_DIR)) 

# Import Qt through qt_compat so this GUI can use PyQt6 normally and PyQt5 on 
# legacy Windows 10 systems that cannot load Qt6. 
from startup_guis.qt_compat import (  # noqa: E402
    POINTING_HAND_CURSOR,
    VERTICAL,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    app_exec,
)
from startup_guis.shared import BODY_FONT, CONFIG_DIR, GENERATED_CONFIG_DIR, TITLE_FONT, CheckBox, CollapsibleSection, ManagedCommand, action_button, append_terminal_text, apply_theme, configure_splitter, configure_terminal, load_yaml, scrollable, section_label, write_yaml  # noqa: E402
from startup_scripts.run_servers import project_path_text, server_config_from_values, server_config_paths, server_config_problem  # noqa: E402


DEFAULT_CONFIG_PATH = CONFIG_DIR / 'DigitalTwin.yaml'
GENERATED_CONFIG_PATH = GENERATED_CONFIG_DIR / 'server_gui.yaml' 
class ServerGui(QMainWindow): 
    def __init__(self): 
        super().__init__() 
        self.setWindowTitle('Asyncroscopy Server Startup')
        self.resize(1020, 960)
        self.setMinimumSize(720, 560)
        self.command = ManagedCommand(self.enqueue_output, self.process_done) 
        self.default_config = load_yaml(DEFAULT_CONFIG_PATH) 
        self.device_config = self.default_config.get('devices') or {}
        self.inputs: dict[str, QLineEdit | QComboBox | QCheckBox] = {} 
        self.device_checks: dict[str, QCheckBox] = {} 
        self.build() 

    def build(self) -> None:
        apply_theme(self)
        root = QSplitter(VERTICAL)
        configure_splitter(root)
        controls = QWidget()
        terminal = QWidget()
        # The controls pane scrolls, so collapsing a section never stretches the
        # remaining fields and the terminal keeps whatever height it was given.
        root.addWidget(scrollable(controls))
        root.addWidget(terminal)
        root.setStretchFactor(0, 0)
        root.setStretchFactor(1, 1)
        root.setSizes([380, 580])
        container = QWidget()
        container.setObjectName('appRoot')
        wrapper = QVBoxLayout(container)
        wrapper.setContentsMargins(14, 14, 14, 14)
        wrapper.addWidget(root)
        self.setCentralWidget(container)

        self.build_controls(controls)
        self.build_terminal(terminal)

    def build_controls(self, parent: QWidget) -> None:
        layout = QVBoxLayout(parent)
        layout.setContentsMargins(0, 0, 12, 0)
        layout.setSpacing(10)
        title_layout = QHBoxLayout()
        title = QLabel('Asyncroscopy Server Startup')
        title.setFont(TITLE_FONT)
        title_layout.addWidget(title)
        title_layout.addStretch()
        self.config_combo = QComboBox()
        self.config_combo.setMinimumWidth(220)
        title_layout.addWidget(self.config_combo)
        layout.addLayout(title_layout)

        database = self.section('Database', expanded=False)
        self.add_row(database, 'Tango host', self.line_input('tango_host', self.default_config['tango'].get('host', 'localhost')))
        self.add_row(database, 'Tango port', self.line_input('tango_port', self.default_config['tango'].get('port', 9094)))
        reset_database = self.check_input('reset_database_file', 'Delete tango_database.db before start', bool(self.default_config['tango'].get('reset_database_file', False)))
        database.form.addRow('', reset_database)
        layout.addWidget(database)

        instrument = self.section('Instrument', expanded=False)
        default_instrument = self.default_config['instrument']
        self.add_row(instrument, 'Hardware host', self.line_input('hardware_host', default_instrument.get('hardware_host', '')))
        self.add_row(instrument, 'Hardware port', self.line_input('hardware_port', default_instrument.get('hardware_port', 9095)))
        self.add_row(instrument, 'Timeout (seconds)', self.line_input('hardware_timeout_seconds', default_instrument.get('timeout_seconds', 120)))
        self.add_row(instrument, 'Device startup timeout', self.line_input('device_timeout_seconds', self.default_config.get('device_timeout_seconds', 120)))
        layout.addWidget(instrument)

        tiled = self.default_config['tiled']

        data_server = self.section('Data server', expanded=False)
        self.add_row(data_server, 'Tiled host', self.line_input('tiled_host', tiled.get('host', 'localhost')))
        self.add_row(data_server, 'Tiled port', self.line_input('tiled_port', tiled.get('port', 9091)))
        self.add_row(data_server, 'Acquisition dir', self.path_input('acquisition_dir', tiled.get('acquisition_dir', 'outputs/tiled_acquisitions'), directory=True))
        autostart = self.check_input('tiled_autostart', 'Start Tiled HTTP server', bool(tiled.get('autostart', True)))
        data_server.form.addRow('', autostart)
        register_on_startup = self.check_input(
            'tiled_register_on_startup',
            'Register acquisition directory on startup (slow for large folders)',
            bool(tiled.get('register_on_startup', False)),
        )
        data_server.form.addRow('', register_on_startup)
        layout.addWidget(data_server)

        self.devices_section = self.section('Devices', layout_cls=QGridLayout, expanded=False)
        self.rebuild_device_checks()
        layout.addWidget(self.devices_section)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        start = action_button('Start', '#1f7a35', '#2ea043')
        stop = action_button('Stop', '#b42318', '#dc2626')
        load = QPushButton('Load config file')
        save = QPushButton('Save current config')
        start.clicked.connect(self.start)
        stop.clicked.connect(self.command.stop)
        load.clicked.connect(self.read_config)
        save.clicked.connect(self.save_config)
        for button in (start, stop, load, save):
            button.setFont(BODY_FONT)
            button.setMinimumHeight(40)
            actions.addWidget(button)
        layout.addLayout(actions)
        layout.addStretch()

        config_files = [p.name for p in server_config_paths(CONFIG_DIR)]
        self.config_combo.addItems(config_files)
        self.config_combo.setCurrentText(DEFAULT_CONFIG_PATH.name)
        # textActivated fires on every pick, so choosing the shown name again reloads it.
        self.config_combo.textActivated.connect(self.config_changed)

    def build_terminal(self, parent: QWidget) -> None:
        layout = QVBoxLayout(parent)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(section_label('Terminal output'))
        self.output = QTextEdit()
        configure_terminal(self.output)
        layout.addWidget(self.output)

    def rebuild_device_checks(self) -> None:
        """One ticked checkbox per device the loaded config defines; untick one to leave it out."""
        for checkbox in self.device_checks.values():
            self.devices_section.form.removeWidget(checkbox)
            checkbox.setParent(None)
            checkbox.deleteLater()
        self.device_checks = {}
        for key in self.device_config:
            self.add_device_check(key)

    def add_device_check(self, key: str) -> None:
        index = len(self.device_checks)
        checkbox = CheckBox(key)
        checkbox.setChecked(key in self.device_config)
        checkbox.stateChanged.connect(self.refresh_yaml)
        self.device_checks[key] = checkbox
        self.devices_section.form.addWidget(checkbox, index // 3, index % 3)

    def section(self, title: str, layout_cls=QFormLayout, expanded: bool = True) -> CollapsibleSection:
        return CollapsibleSection(title, layout_cls=layout_cls, expanded=expanded)

    def add_row(self, group: CollapsibleSection, label: str, widget: QWidget) -> None:
        group.form.addRow(label, widget)

    def line_input(self, key: str, value) -> QLineEdit: 
        widget = QLineEdit(str(value)) 
        widget.textChanged.connect(self.refresh_yaml) 
        self.inputs[key] = widget 
        return widget 

    def check_input(self, key: str, label: str, checked: bool) -> QCheckBox:
        widget = CheckBox(label)
        widget.setChecked(checked)
        widget.stateChanged.connect(self.refresh_yaml)
        self.inputs[key] = widget
        return widget

    def path_input(self, key: str, value, files: list[str] | None = None, directory: bool = False) -> QWidget: 
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        combo = QComboBox()
        combo.setEditable(True)
        combo.addItems(files or [str(value)])
        combo.setCurrentText(project_path_text(value))
        combo.currentTextChanged.connect(self.refresh_yaml)
        browse = QPushButton('Browse')
        browse.setCursor(POINTING_HAND_CURSOR)
        browse.clicked.connect(lambda: self.browse_path(combo, directory))
        layout.addWidget(combo, 1)
        layout.addWidget(browse, 0)
        self.inputs[key] = combo 
        return row 

    def browse_path(self, combo: QComboBox, directory: bool) -> None: 
        if directory: 
            path = QFileDialog.getExistingDirectory(self, 'Select directory', combo.currentText()) 
        else: 
            path, _ = QFileDialog.getOpenFileName(self, 'Select Python file', str(PROJECT_DIR), 'Python (*.py);;All files (*)') 
        if path: 
            combo.setCurrentText(project_path_text(path)) 

    def input_text(self, key: str) -> str: 
        widget = self.inputs[key] 
        if hasattr(widget, 'currentText'): 
            return widget.currentText() 
        return widget.text() 

    def set_input_text(self, key: str, value) -> None: 
        widget = self.inputs[key] 
        text = str(value) 
        if hasattr(widget, 'setCurrentText'): 
            widget.setCurrentText(project_path_text(text)) 
            return 
        widget.setText(text) 

    def current_config(self) -> dict:
        values = {
            'instrument_file': (self.default_config.get('instrument') or {}).get('file', ''),
            'hardware_host': self.input_text('hardware_host'),
            'hardware_port': self.input_text('hardware_port'), 
            'hardware_timeout_seconds': self.input_text('hardware_timeout_seconds'), 
            'tango_host': self.input_text('tango_host'), 
            'tango_port': self.input_text('tango_port'), 
            'reset_database_file': self.inputs['reset_database_file'].isChecked(), 
            'tiled_host': self.input_text('tiled_host'), 
            'tiled_port': self.input_text('tiled_port'), 
            'acquisition_dir': self.input_text('acquisition_dir'), 
            'tiled_autostart': self.inputs['tiled_autostart'].isChecked(), 
            'tiled_register_on_startup': self.inputs['tiled_register_on_startup'].isChecked(), 
            'device_timeout_seconds': self.input_text('device_timeout_seconds'), 
            'enabled_devices': {key: checkbox.isChecked() for key, checkbox in self.device_checks.items()}, 
            'devices': self.device_config, 
            'instrument': self.default_config.get('instrument') or {}, 
        } 
        return server_config_from_values(values) 

    def refresh_yaml(self) -> None: 
        pass 

    def save_config(self) -> None: 
        path, _ = QFileDialog.getSaveFileName(self, 'Save config', str(CONFIG_DIR / 'server_config.yaml'), 'YAML (*.yaml *.yml);;All files (*)') 
        if path: 
            write_yaml(Path(path), self.current_config()) 
            self.enqueue_output(f'Saved {path}\n') 

    def config_changed(self, filename: str) -> None: 
        if filename: 
            self.load_config_from_path(CONFIG_DIR / filename) 

    def load_config_from_path(self, path: Path | str) -> None: 
        """Load a server config, or leave everything as it was and say why it was not loaded."""
        path = Path(path)
        try:
            config = load_yaml(path)
            problem = server_config_problem(config)
        except (OSError, yaml.YAMLError) as error:
            problem = str(error)
        if problem:
            self.enqueue_output(f'Not loaded {path}: {problem}\n')
            return
        self.default_config = config 
        self.device_config = config.get('devices') or {}
        instrument = config.get('instrument', {})
        tango = config.get('tango', {})
        tiled = config.get('tiled', {})
        self.set_input_text('hardware_host', instrument.get('hardware_host', ''))
        self.set_input_text('hardware_port', instrument.get('hardware_port', '')) 
        self.set_input_text('hardware_timeout_seconds', instrument.get('timeout_seconds', 120)) 
        self.set_input_text('tango_host', tango.get('host', 'localhost')) 
        self.set_input_text('tango_port', tango.get('port', 9094)) 
        self.inputs['reset_database_file'].setChecked(bool(tango.get('reset_database_file', False))) 
        self.set_input_text('tiled_host', tiled.get('host', 'localhost')) 
        self.set_input_text('tiled_port', tiled.get('port', 9091)) 
        self.set_input_text('acquisition_dir', tiled.get('acquisition_dir', 'outputs/tiled_acquisitions')) 
        self.inputs['tiled_autostart'].setChecked(bool(tiled.get('autostart', True))) 
        self.inputs['tiled_register_on_startup'].setChecked(bool(tiled.get('register_on_startup', False))) 
        self.set_input_text('device_timeout_seconds', config.get('device_timeout_seconds', 120)) 
        self.rebuild_device_checks()
        self.refresh_yaml() 
        self.enqueue_output(f'Loaded {path}\n') 
        # The dropdown names a config only when that file is the one loaded; otherwise it is blank.
        in_configs = (CONFIG_DIR / path.name).resolve() == path.resolve()
        self.config_combo.blockSignals(True)
        if in_configs and self.config_combo.findText(path.name) != -1:
            self.config_combo.setCurrentText(path.name)
        else:
            self.config_combo.setCurrentIndex(-1)
        self.config_combo.blockSignals(False)

    def read_config(self) -> None: 
        path, _ = QFileDialog.getOpenFileName(self, 'Load config', str(CONFIG_DIR), 'YAML (*.yaml *.yml);;All files (*)') 
        if not path: 
            return 
        self.load_config_from_path(path) 

    def start(self) -> None: 
        config_path = write_yaml(GENERATED_CONFIG_PATH, self.current_config()) 
        self.command.start(['uv', 'run', 'python', '-u', 'startup_scripts/run_servers.py', '--yaml', str(config_path)]) 

    def enqueue_output(self, text: str) -> None: 
        append_terminal_text(self.output, text) 

    def process_done(self, returncode: int | None) -> None: 
        self.enqueue_output(f'\nProcess exited with return code {returncode}.\n') 


if __name__ == '__main__': 
    app = QApplication(sys.argv) 
    window = ServerGui() 
    window.show() 
    sys.exit(app_exec(app))
