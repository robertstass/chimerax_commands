"""Reload shared utility modules, then re-run ChimeraX startup commands.

Load this script at startup with:
    open /full/path/to/chimerax_reload_scripts.py

In ChimeraX:
    reload scripts
"""

import importlib
import os
import sys


# Add other imported utility modules here as needed.
UTILITY_MODULES = (
    "chimerax_custom_utils.mask_utils",
    "chimerax_custom_utils.model_ids",
    "chimerax_custom_utils.spec_chunks",
)

# Stored on the session so reopening this file cannot reset the guard.
_RELOAD_FLAG = "_custom_scripts_reload_in_progress"


def _reload_utility(session, name):
    module = sys.modules.get(name)

    if module is None:
        session.logger.info(
            "Utility not yet imported (startup will import it): %s" % name
        )
        return

    source = getattr(module, "__file__", None)
    session.logger.info("Reloading %s from %s" % (name, source))

    # Avoid stale bytecode when editing files rapidly.
    # Only remove the cache for this particular module.
    cached = getattr(module, "__cached__", None)

    if cached and os.path.isfile(cached):
        try:
            os.remove(cached)
        except OSError as error:
            session.logger.warning(
                "Could not remove bytecode cache for %s: %s"
                % (name, error)
            )

    reloaded = importlib.reload(module)

    session.logger.info(
        "Reloaded %s (VERSION=%s)"
        % (name, getattr(reloaded, "VERSION", "not set"))
    )


def reload_scripts(session):
    """Reload utilities and replay existing startup commands."""

    # Prevent recursive reloads within the same ChimeraX session.
    if getattr(session, _RELOAD_FLAG, False):
        session.logger.warning(
            "Reload already running; nested call ignored."
        )
        return

    setattr(session, _RELOAD_FLAG, True)

    try:
        importlib.invalidate_caches()

        # 1. Reload shared Python utilities.
        for name in UTILITY_MODULES:
            _reload_utility(session, name)

        # 2. Re-execute ChimeraX startup commands.
        from chimerax.cmd_line.tool import CommandLine

        command_lines = session.tools.find_by_class(CommandLine)

        if not command_lines:
            raise RuntimeError(
                "ChimeraX Command Line tool is not available"
            )

        session.logger.info(
            "Re-executing ChimeraX startup commands..."
        )

        command_lines[0]._run_startup_commands()

        session.logger.status(
            "Utility modules and startup commands reloaded.",
            log=True
        )

    except Exception as error:
        session.logger.error(
            "Reload scripts failed: %s" % error
        )
        raise

    finally:
        setattr(session, _RELOAD_FLAG, False)


def register_command(logger):
    from chimerax.core.commands import CmdDesc, register

    desc = CmdDesc(
        synopsis=(
            "Reload shared Python utilities and "
            "re-execute startup commands."
        )
    )

    register(
        "reload scripts",
        desc,
        reload_scripts,
        logger=logger
    )


if "session" in globals() and hasattr(session, "logger"):
    register_command(session.logger)
