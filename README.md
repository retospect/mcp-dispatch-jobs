# mcp-dispatch-jobs

Declarative job capability manifests, entry-point discovery, and validation helpers.

Standard library only at runtime (`requires-python >= 3.11`, no dependencies, no extras).

## Surface (0.1 — Slice 1)

- `mcp_dispatch_jobs`: `API`, `API_MIN`, `GROUP`, `__version__`
- `mcp_dispatch_jobs.declare`: `Need`, `Cpu`, `Mem`, `Gpu`, `Tool`, `Secret`, `Kinds`, `Endpoint`, `Every`, `Health`, `Resident`, `Capability`
- `mcp_dispatch_jobs.discover`: `Discovery`, `discover`, `clear`
- `mcp_dispatch_jobs.testing`: `check_capability`, `check_manifest`

## Import contract

- `mcp_dispatch_jobs.declare` imports only the Python standard library.
- A family's manifest module imports only the Python standard library and `mcp_dispatch_jobs.declare`.

## Entry points

Register a family manifest module under the `mcp_dispatch_jobs.capabilities` group:

```toml
[project.entry-points."mcp_dispatch_jobs.capabilities"]
my-family = "my_family.capabilities"
```

The entry-point name must match the distribution's normalised project name, and the module must export `CAPABILITIES: tuple[Capability, ...]`.

## Development

Requires Python >= 3.11 (the test suite uses stdlib `tomllib`) and `pytest`. Run the suite from a checkout with `PYTHONPATH=src` (or after an editable install such as `pip install -e . --no-build-isolation`):

```sh
PYTHONPATH=src python3 -m pytest -q
```
