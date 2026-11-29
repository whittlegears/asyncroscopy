# Action space and canonical roles

An agent program, an optimiser or a benchmark harness needs to know three things about an instrument before it can drive it: what it can control, what each command does, and what it can observe. Every asyncroscopy MCP endpoint answers all three in one document, its **action space**. Each tool in it also carries a **canonical role**. Two twins may name the same action differently, a STEM's `move_stage` and an AFM file's `move_xy`, but both have the role `stage.move`. So a controller written against roles runs on both without change.

## Reading it

The MCP server offers the native tool `action_space()` on the agent and the operator endpoint. It is low risk and read-only. Like `endpoint_info`, it is for programs, not models: the document lists every tool with its arguments and runs to tens of kilobytes, so the general agent never gives it to its model (`asyncroscopy/mcp/agent_tools.py`, `NOT_FOR_MODELS`).

From a shell:

```bash
uv run python -m asyncroscopy.mcp.action_space --url http://127.0.0.1:8000/mcp          # a table
uv run python -m asyncroscopy.mcp.action_space --url http://127.0.0.1:8000/mcp --json   # the document
```

In Python, `asyncroscopy.mcp.action_space.build(server)` makes the document for an `MCPServer` after `setup()`, and `fetch(url)` reads it from a running endpoint. The schema is `asyncroscopy/contracts/action_space.schema.json`.

## What it contains

| Section | Contents |
| :-- | :-- |
| `instruments` | Each device: its tool prefix, Tango class and address, and its kind flags: `stem` (scans images and blanks a beam), `probe` (approaches the sample with a probe) and `envelope` (runs jobs). |
| `actions` | Every tool. Each has its `role` and where the role came from (`role_source`: `annotation`, `rule` or `default`), a one-line `purpose` from the command's doc, its `risk` as the risk policy sees it, its `effect` (`act`, or `observe` for a pure read), and its `args`. An acquisition marked `primary` is the instrument's main observable. A command marked `unsupported` (its device always refuses it, as its `action_hints` say) appears only on the operator endpoint; agent endpoints do not offer it. |
| `args` | Each argument has a name, a JSON type, and whether it is `required`. Where known, it also has `units`, `min` and `max`, `enum` (the allowed values), `axis` (the stage axis a scalar sets) and `elements` (what each element of an array is, for example `[x, y, z, alpha, beta]`). `returns` describes a tool's result the same way. |
| `state` | What can be observed: each read tool (`get_*`, `State`, `Status`), and each readable Tango attribute, with units and range. Attributes are listed for Tango clients; an MCP client reads the matching tool. |
| `jobs` | Each job device: what its job does, its plan's JSON Schema (`plan_schema`, `null` when the device gives none), a valid `plan_example`, and its envelope tools. Run a job with `run_job`. |
| `roles` | The role vocabulary below, so the document explains itself. |
| `warnings` | Anything that could not be read, such as an invalid role annotation. |

Units and ranges come from, in order of preference:

1. the device's own `action_hints` attribute (a YAML instrument builds it from its file; the `ElectronMicroscope` base adds its `argument_hints`, the same ranges it enforces with `check_fov` and `check_defocus`, at the device's own `min_fov`, `max_fov` and `max_defocus` properties);
2. the tool's input schema, from the Tango command's types;
3. a unit named in the command's doc, such as "in metres" or "(pA)".

An excerpt for the STEM digital twin:

```json
{"tool": "DigitalTwin_move_stage", "device": "DigitalTwin", "command": "move_stage", "role": "stage.move", "role_source": "annotation",
 "purpose": "Move the stage to [x, y, z, alpha, beta], with x/y/z in meters and tilts in degrees.", "risk": "high", "effect": "act",
 "args": [{"name": "position", "type": "array", "items": "number", "required": true, "doc": "[x, y, z, alpha, beta]; ...",
           "elements": ["x", "y", "z", "alpha", "beta"], "units": ["m", "m", "m", "deg", "deg"]}]}
{"tool": "DigitalTwin_set_fov", "role": "optics.fov", "risk": "low", "effect": "act",
 "args": [{"name": "fov", "type": "number", "required": true, "units": "m", "min": 1e-09, "max": 0.0001}]}
```

The STEM's commands are declared on the `ElectronMicroscope` base with `asyncroscopy.utils.commands.command`, which carries each docstring to the MCP server as the `purpose` and declares the role and risk. A command declared with plain `tango.server.command` has no doc on the wire; its `purpose` is then the command's name plus what its argument is.

And for the AFM YAML twin (`asyncroscopy/instruments/yaml_sim/examples/afm.yaml`):

```json
{"tool": "AFMTwin_move_xy", "device": "AFMTwin", "command": "move_xy", "role": "stage.move", "role_source": "annotation",
 "purpose": "Move the coarse stage to (x_m, y_m). Refused while the tip is engaged; retract it first.", "risk": "high", "effect": "act",
 "args": [{"name": "x_m", "type": "number", "required": true, "units": "m", "min": -0.002, "max": 0.002, "doc": "Stage x", "axis": "x"},
          {"name": "y_m", "type": "number", "required": true, "units": "m", "min": -0.002, "max": 0.002, "doc": "Stage y", "axis": "y"}]}
{"tool": "AFMTwin_acquire_topography", "role": "acquire.image", "role_source": "annotation", "primary": true,
 "returns": {"type": "data key", "kind": "image", "units": "m"}}
```

## The role vocabulary

The vocabulary is short on purpose. Add a role only when a controller must tell apart two tools that the existing roles lump together.

| Role | A tool that |
| :-- | :-- |
| `stage.move`, `stage.read` | moves the sample stage (all axes, or one), or reads its position |
| `beam.blank`, `beam.unblank` | stops, or lets through, the probe beam: electrons, a laser, X-rays |
| `beam.place` | parks the beam or probe on one point of the field of view |
| `optics.focus`, `optics.fov` | sets the focus or defocus (or runs an autofocus), or the field of view |
| `optics.shift`, `optics.read` | moves the image or beam with a deflector (image shift), or reads the optics state (field of view, focus, image shift, stigmator, beam tilt) |
| `optics.aberration` | measures or corrects the lens aberrations |
| `acquire.image`, `acquire.spectrum`, `acquire.other` | acquires a 2-D image, a 1-D spectrum or curve, or anything else (an indent too); returns a data key |
| `detector.setup` | prepares or initializes a detector before it acquires |
| `probe.approach`, `probe.retract`, `probe.feedback` | brings a probe (tip, indenter) onto the sample, lifts it off, or switches its feedback loop |
| `sample.handle` | picks up, moves or dispenses with a handling robot |
| `job.run`, `job.reserve`, `job.revise`, `job.hold`, `job.start`, `job.step`, `job.status`, `job.abort`, `job.results`, `job.release` | runs a whole job (`run_job`), or is one verb of the job envelope (`job.step`: one step a job device runs on an instrument) |
| `safe_stop`, `stop.clear` | stops or switches off something (always low risk), or releases a latched stop |
| `calibration` | measures a calibration (beam current, scan frame) |
| `connection` | connects, disconnects or resyncs hardware, or starts or stops a supporting server |
| `setting.read`, `setting.set` | reads a setting or the status, or changes a setting |
| `data.read`, `data.write` | reads stored data by key (`view_data`, `list_data`), or adds to it (registers files, saves an analysis result) |
| `other` | does anything else |

An agent profile selects a model's device tools by these roles (`tools.roles`; see `asyncroscopy/agents/profiles/default.yaml`), so a command whose role is `other` reaches a model only through `find_tools` and `call_tool`. Declare a role on every command.

The vocabulary is in `asyncroscopy/core/names.py` and the rules in `asyncroscopy/mcp/action_roles.py`.

## How a tool gets its role

1. **An annotation.** A device that has an `action_hints` attribute names its commands' roles there, as JSON: `{"<command>": {"role": "...", "risk": "...", "args": [...], "returns": {...}, "primary": true}}`. A Python device declares them with `command(role=...)` on its base class (every device of the twin stack does, for every command); a YAML instrument builds the attribute from its file. An unknown role in an annotation is reported in `warnings`, and the rules decide instead.
2. **The rules** (for a third-party device that declares nothing) in `action_roles.role_for`, which reuse the safety policy's word lists (`asyncroscopy/safety/policy.py`). On a job device, the envelope verbs map to `job.*`. First, a read (`get_*`, `list_*`, or a name starting `read_` or `check_`) becomes `stage.read`, `optics.read` (a field-of-view, focus, stigmator, image- or beam-shift or beam-tilt word) or `setting.read`; whether it only observes is still the safety policy's call, so a `read_` or `check_` command it does not know stays acting. Before the stops, `clear_stop` becomes `stop.clear`, and `connect`, `disconnect`, `reconnect`, `resync`, `refresh`, `reload` or a server word (`server`, `service`, `daemon`) becomes `connection`, unless the name starts with `set` (`set_skills_service` is `setting.set`); so the emergency stop never stops a server. A plainly named stop becomes `beam.blank` (`blank_beam`, `laser_off`, `xray_off`), `probe.retract` (`retract_tip`) or `safe_stop`. An `acquire*` command becomes an image or a spectrum by its words. Then `calibrate` becomes `calibration`; `register` becomes `data.write` with a stored-data word (`path`, `file`, `data`, `directory`, `folder`), else `connection` (`register_stage` resyncs a device); `segment`/`analyze` becomes `data.write`; `initialize`/`setup` with a detector word becomes `detector.setup`; `feedback` becomes `probe.feedback`; `measure`/`correct` with an aberration (`aberrations`, `c1a1`) becomes `optics.aberration`; `aim` or an image or beam `shift` becomes `optics.shift`; placing the beam, or moving or placing a probe, becomes `beam.place`; `indent` becomes `acquire.other`; `pick`/`aspirate`/`dispense` becomes `sample.handle`. `move`/`goto` with a stage word becomes `stage.move`, `approach`/`engage` becomes `probe.approach`, a focus word becomes `optics.focus`, and `fov` or `scan_size` becomes `optics.fov`. Any other `set_*` command, and `configure`, `insert`, `retract`, `enable`, `disable`, `select` or `reset`, becomes `setting.set`. On a job device, `revise` becomes `job.revise` and `renew_lease` `job.hold`.
3. **Otherwise** the role is `other`.

### Annotating your commands

In a YAML instrument, a command or an acquisition may declare `role:`. The file is refused at load if the role is not in the vocabulary:

```yaml
commands:
  laser_on:
    doc: Switch the 532 nm laser on at the given power at the sample.
    input: {name: power_mw, min: 0.1, max: 50, units: mW}
    sets: {laser_power_mw: power_mw}
    role: beam.unblank   # the name alone tells a controller nothing
```

Most YAML commands need no annotation, because the file already says more than the name:

- An acquisition's role follows its `kind`.
- The stage settings of the `map:` section (given or inferred) give `set_stage_x_m` the role `stage.move` and `get_stage_x_m` the role `stage.read`, each with its `axis`.
- The map's `field_of_view` setting gives its `set_` command the role `optics.fov`.
- A command input that `sets` a stage setting carries that setting's axis. This is how `move_xy`'s `x_m` gets `axis: x`.
- The map's image acquisition is marked `primary`.

`raman.yaml` and `xrd.yaml` annotate `laser_on` and `xray_on` (`beam.unblank`) and `laser_off` and `xray_off` (`beam.blank`); `afm.yaml` its tip and stage commands. A command's role also sets its risk when the file gives no `risk:` (a stop role low, any other high), so annotate every command.

A backend method whose default only refuses is marked with `asyncroscopy.instruments.scanning_beam.refuses("<command>")`; a device class that does not override it serves `"unsupported": true` for that command in `action_hints`, and agent and monitor endpoints leave the command out (the operator endpoint still lists it).

A Python device declares its commands with `asyncroscopy.utils.commands.command(risk=..., role=..., stop=..., operator_only=...)` and serves them with `action_hints = action_hints_attribute()` (`Instrument` and the device bases already have it). `action_hints_attribute(extra=...)` adds what the device works out itself, such as units and ranges at its own limits.

A job device publishes its plan's schema by setting `PLAN_SCHEMA` to the name of a schema in `asyncroscopy/contracts`. The Mapper sets it to `"map_plan"`. The `plan_schema` attribute then serves the schema. A device that gives no schema still has its `plan_example`.

## A controller that knows only roles

`asyncroscopy/examples/role_controller.py` reads the action space and, using roles alone:

1. reads the stage (`stage.read`, one array with `elements`, or one value per `axis`);
2. lifts a probe if there is one (`probe.retract`), then moves the stage by a small offset (`stage.move`, filling the arguments from `elements` or `axis`);
3. acquires the main observable (the `primary` acquisition, else the first `acquire.image`, then `acquire.spectrum`). It brings the probe down (`probe.approach`) and lets the beam through (`beam.unblank`) only for the acquisition, and undoes both afterwards;
4. reads the result back through the `data.read` tool that takes a key (`view_data`).

On the STEM twin, these steps call `get_stage`, `move_stage`, `unblank_beam`, `acquire_scanned_image`, `blank_beam` and `view_data`. On the AFM twin, they call `get_stage_x_m`, `get_stage_y_m`, `retract_tip`, `move_xy`, `approach_tip`, `acquire_topography`, `retract_tip` and `view_data`. None of these names appears in the controller.

`tests/endpoints/test_action_space.py` runs the controller unchanged on both twins, in-process, with no stack running. Against a running stack (it moves the stage and acquires for real):

```bash
uv run python -m asyncroscopy.examples.role_controller --url http://127.0.0.1:8000/mcp
```

Telling which tool does what is the part that varies between twins. A program can do it from the roles, as here. An agent can do it from the `purpose`, `args` and `state` when a twin's commands fit no role.
