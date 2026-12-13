import sys
from importlib import import_module
from pathlib import Path

from t2i_interp.config._hydra_config import config_dir

WORKFLOWS = (
    (
        "steer",
        "Run steering sweeps",
        "t2i_interp.scripts.run_steer",
        "t2i-steer",
        "steer/run",
        "t2i-steer --config-name=steer/person_case",
    ),
    (
        "localise",
        "Run localisation ablation sweeps",
        "t2i_interp.scripts.run_localisation",
        "t2i-localise",
        "localisation/run",
        "t2i-localise --config-path=. --config-name=my_localise",
    ),
    (
        "sae",
        "Run SAE tools",
        "t2i_interp.scripts.run_sae",
        "t2i-sae",
        "sae/run",
        "t2i-sae --config-path=. --config-name=my_sae",
    ),
    (
        "stitch",
        "Run patching/stitching tools",
        "t2i_interp.scripts.run_stitch",
        "t2i-stitch",
        "stitch/run",
        "t2i-stitch --config-name=stitch/person_case",
    ),
)

_CONFIG_PREFIX = "t2i_interp/config"
_SHARED_CONFIGS = (
    "wandb.yaml",
    "report.yaml",
    "modules_to_pick.yaml",
    "modules_to_pick_flux.yaml",
)


def _print_usage() -> None:
    print("Usage: t2i <command> [args...]")
    print("       t2i --help")
    print("Available commands:")
    for name, desc, *_rest in WORKFLOWS:
        print(f"  {name:<10} {desc}")
    print("  agent      Serve the experiment interface over MCP")


def _wants_app_help(argv: list[str]) -> bool:
    flags = {a for a in argv[1:] if a.startswith("-")}
    return bool(flags & {"--help", "-h"}) and "--hydra-help" not in flags


def _rel(path: Path) -> str:
    return f"{_CONFIG_PREFIX}/{path.as_posix()}"


def _group_yaml(group: str) -> list[str]:
    folder = Path(config_dir()) / group
    if not folder.is_dir():
        return []
    return [_rel(Path(group) / p.name) for p in sorted(folder.glob("*.yaml"))]


def workflow_help(command: str) -> str:
    row = next(item for item in WORKFLOWS if item[0] == command)
    _name, desc, _mod, argv0, config_name, example = row
    group, default_stem = config_name.split("/", 1)
    default = _rel(Path(group) / f"{default_stem}.yaml")
    group_files = _group_yaml(group)
    others = [p for p in group_files if p != default]
    shared = [p for p in (_rel(Path(name)) for name in _SHARED_CONFIGS) if (Path(config_dir()) / Path(p).name).is_file()]

    lines = [
        f"{argv0}  -  {desc}",
        "",
        f"Default config:  {default}",
    ]
    if others:
        lines.append("Other configs:")
        lines.extend(f"  {p}" for p in others)
    lines.extend(
        [
            "Shared configs:",
            *[f"  {p}" for p in shared],
            "",
            "Example (override default config):",
            f"  {example}",
        ]
    )
    return "\n".join(lines)


def _print_stacked_help() -> None:
    _print_usage()
    print()
    print("Workflow configs (relative to the repo / package root):")
    for name, _desc, _mod, argv0, _cfg, _example in WORKFLOWS:
        print()
        print("=" * 72)
        print(f"$ {argv0} --help")
        print("=" * 72)
        print()
        print(workflow_help(name))
    print()
    print("Agent: DREAMREADER_AGENT_ROOT=./agent_runs t2i agent")


def _run_workflow(command: str) -> None:
    if _wants_app_help(sys.argv):
        print(workflow_help(command))
        sys.exit(0)
    dispatch = {name: import_path for name, _desc, import_path, _argv0, _cfg, _example in WORKFLOWS}
    import_module(dispatch[command]).main()


def steer_main() -> None:
    _run_workflow("steer")


def localise_main() -> None:
    _run_workflow("localise")


def sae_main() -> None:
    _run_workflow("sae")


def stitch_main() -> None:
    _run_workflow("stitch")


def main():
    if len(sys.argv) < 2:
        _print_usage()
        sys.exit(1)

    command = sys.argv[1]
    if command in {"--help", "-h", "help"}:
        _print_stacked_help()
        sys.exit(0)

    if command == "agent":
        from t2i_interp.agent.mcp_server import main as agent_main

        agent_main()
        return

    # Pop the command from argv so hydra doesnt accidentally consume it as an unparsed override
    sys.argv.pop(1)

    names = {name for name, *_rest in WORKFLOWS}
    if command not in names:
        print(f"Unknown command: '{command}'")
        print("Available commands: steer, localise, sae, stitch, agent")
        sys.exit(1)

    _run_workflow(command)


if __name__ == "__main__":
    main()
