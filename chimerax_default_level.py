#Commands to add extra functionality to ChimeraX.
#Written by Robert Stass, Bowden group, STRUBI/OPIC (2026)

from chimerax.core.commands import (
    CmdDesc, AtomSpecArg, FloatArg, register
)
from chimerax.map import Volume


def chimerax_default_level(session, spec, factor=1.0):
    volumes = [
        model
        for model in spec.evaluate(session).models
        if isinstance(model, Volume)
    ]

    if not volumes:
        session.logger.warning("No volumes matched the specifier.")
        return

    for volume in volumes:
        levels = [volume.initial_surface_levels()[0][0] * factor]
        volume.set_parameters(surface_levels=levels)


desc = CmdDesc(
    required=[("spec", AtomSpecArg)],
    keyword=[("factor", FloatArg)],
    synopsis="Reset volume surface levels to their defaults, optionally scaled",
)

register("default level", desc, chimerax_default_level)
