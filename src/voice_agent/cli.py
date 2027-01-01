"""The `voice-agent` command.

Each subcommand is a module with a `main(argv, prog)` function. The command
imports the module of a subcommand only when the subcommand runs, because the
speech modules take seconds to import.
"""

import argparse
import importlib
import sys

from .launcher import app_enter
from .speech import models_source_set

# Subcommand name, module, and the summary that `voice-agent --help` shows.
SUBCOMMANDS = {
    "mictest": ("voice_agent.mictest", "practice call through the "
                                       "microphone and speakers"),
    "check": ("voice_agent.check", "check the agent's speech in a "
                                   "recorded call"),
    "daemon": ("voice_agent.daemon", "run the daemon that runs every call"),
    "attach": ("voice_agent.attach", "choose a call, follow the call, and "
                                     "steer the call"),
    "web": ("voice_agent.web", "print the address of the web page"),
    "mcp": ("voice_agent.mcp_server", "serve the calls to Claude over MCP"),
    "setup": ("voice_agent.setup", "build the Voice Agent app, and run the "
                                   "daemon at login"),
}

# The subcommands that open the microphone.
_MICROPHONE = ("attach", "mictest")


def main(argv: list[str] | None = None) -> None:
    """Run the subcommand named by the first argument."""
    parser = argparse.ArgumentParser(
        prog="voice-agent",
        description="Telephone voice agent with local speech models and "
                    "Claude.",
        epilog="subcommands:\n" + "\n".join(
            f"  {name:<10}{summary}"
            for name, (_, summary) in SUBCOMMANDS.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models-update", action="store_true",
                        help="download new versions of the speech models, "
                             "and any model missing from the cache")
    parser.add_argument("subcommand", choices=SUBCOMMANDS,
                        metavar="subcommand")
    parser.add_argument("arguments", nargs=argparse.REMAINDER,
                        help="arguments of the subcommand; pass --help after "
                             "the subcommand for its own help")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if argv is None and args.subcommand in _MICROPHONE:
        app_enter()
    models_source_set(args.models_update)
    module = importlib.import_module(SUBCOMMANDS[args.subcommand][0])
    module.main(args.arguments, prog=f"voice-agent {args.subcommand}")
