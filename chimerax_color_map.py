#Commands to add extra functionality to ChimeraX.
#Written by Robert Stass, Bowden group, STRUBI/OPIC (2025)

"""
Hand out colours from a stored sequence, one call at a time.

    color map init viridis 8            # 8 colours sampled from a matplotlib colormap
    color map init #ff0000 #00ff00 #0000ff    # or an explicit list (names / commas also fine)
    color map init paired-10            # or a ChimeraX palette name (see `palette list`), e.g. blues 6
    color map #1                        # next colour in the sequence
    color map #1 1                      # first colour (1-based)
    color map sel 2                     # second colour, applied to the current selection

This is only a wrapper: it resolves a hex code and runs `color <spec> <hex>`.
After an explicit index the sequence carries on from the following colour, and it wraps
round after the last one.  Load at startup with `open /path/to/chimerax_color_map.py`.
The sequence helpers do not need ChimeraX (matplotlib only), so they can be tested with plain Python.
"""

import re

_STATE_ATTR = '_color_map_state'     # kept on the session so re-opening this file keeps the sequence


# ---------------------------------------------------------------------------------------------
# Pure helpers (no ChimeraX)
# ---------------------------------------------------------------------------------------------

def colors_from_colormap(name, n):
    """n '#rrggbb' strings sampled evenly along the matplotlib colormap `name`."""
    import matplotlib
    import matplotlib.colors
    if n < 1:
        raise ValueError("Number of colors must be at least 1, got %d." % n)
    try:
        cmap = matplotlib.colormaps[name]
    except KeyError:
        raise ValueError("Unknown matplotlib colormap or ChimeraX palette %r (matplotlib e.g. viridis, "
                         "plasma, tab10, Spectral, coolwarm, append _r to reverse; ChimeraX: see "
                         "`palette list`)." % name)
    if isinstance(cmap, matplotlib.colors.ListedColormap) and cmap.N <= 24:
        # qualitative maps (tab10, Set1, Paired ...): the first n distinct colours, not interpolated;
        # if n is larger than the map, the colours repeat from the start
        return [matplotlib.colors.to_hex(cmap.colors[i % cmap.N], keep_alpha=False) for i in range(n)]
    positions = [0.5] if n == 1 else [i / (n - 1) for i in range(n)]
    return [matplotlib.colors.to_hex(cmap(p), keep_alpha=False) for p in positions]


def resample(colors, n):
    """n colours spread evenly along a list of '#rrggbb' colours (linear interpolation)."""
    import numpy as np
    import matplotlib.colors
    rgb = np.array([matplotlib.colors.to_rgb(c) for c in colors])
    if n == 1:
        return [matplotlib.colors.to_hex(rgb[len(rgb) // 2])]
    x_old = np.linspace(0, 1, len(rgb))
    x_new = np.linspace(0, 1, n)
    out = np.stack([np.interp(x_new, x_old, rgb[:, k]) for k in range(3)], axis=1)
    return [matplotlib.colors.to_hex(c) for c in out]


def parse_color_list(tokens):
    """Hex codes (with or without '#') or matplotlib colour names -> '#rrggbb' strings."""
    import matplotlib.colors
    colors = []
    for token in tokens:
        text = '#' + token if re.fullmatch(r'[0-9a-fA-F]{6}', token) else token
        try:
            colors.append(matplotlib.colors.to_hex(text, keep_alpha=False))
        except ValueError:
            raise ValueError("Not a colour: %r (use hex codes such as #ff8800)." % token)
    return colors


def parse_init(text, palette_lookup=None):
    """Text after `color map init` -> list of '#rrggbb'.  Raises ValueError with a usage hint.

    `palette_lookup(text)` (optional) resolves a ChimeraX palette name (as in `palette list`,
    e.g. paired-10, blues-5, or cornflowerblue:red:gold) to a list of '#rrggbb', or None.
    Matplotlib names take priority; they are case sensitive, ChimeraX palette names are not.
    """
    import matplotlib
    tokens = text.replace(',', ' ').split()
    if not tokens:
        raise ValueError("Usage: color map init <colormap or palette name> <n>   or   "
                         "color map init <hex> <hex> ...")
    if len(tokens) == 2 and tokens[1].isdigit():
        name, n = tokens[0], int(tokens[1])
        if name in matplotlib.colormaps:
            return colors_from_colormap(name, n)
        if palette_lookup is not None and n >= 1:
            found = palette_lookup('%s-%d' % (name, n))          # ColorBrewer style: paired-8
            if found:
                return found
            found = palette_lookup(name)                         # fixed-length palette: spread n colours along it
            if found:
                return resample(found, n)
        return colors_from_colormap(name, n)                     # raises "Unknown colormap" with hints
    if len(tokens) == 1 and tokens[0] in matplotlib.colormaps:
        raise ValueError("Also give the number of colors, e.g. color map init %s 8" % tokens[0])
    try:
        return parse_color_list(tokens)
    except ValueError:
        if len(tokens) == 1 and palette_lookup is not None:
            found = palette_lookup(tokens[0])                    # e.g. paired-10 or a:b:c palette strings
            if found:
                return found
        raise


def split_spec_index(text):
    """'#1 3' -> ('#1', 3); '#1' -> ('#1', None).  A trailing whole number after whitespace is the index."""
    text = text.strip()
    match = re.fullmatch(r'(.*\S)\s+(\d+)', text)
    if match:
        return match.group(1), int(match.group(2))
    return text, None


def pick(colors, next_index, requested=None):
    """Returns (colour, new_next_index).  `requested` is 1-based; None means the next in sequence."""
    n = len(colors)
    if requested is None:
        i = next_index % n
    elif 1 <= requested <= n:
        i = requested - 1
    else:
        raise ValueError("Color index %d is out of range: the sequence has %d colors (1-%d)."
                         % (requested, n, n))
    return colors[i], (i + 1) % n


# ---------------------------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------------------------

def _chimerax_palette_lookup(session):
    """Resolve ChimeraX palette names (`palette list`) with the same parser the `color` command uses."""
    def lookup(text):
        import matplotlib.colors
        from chimerax.core.commands import ColormapArg
        try:
            cmap, _, rest = ColormapArg.parse(text, session)
        except Exception:
            return None
        if rest.strip():
            return None
        return [matplotlib.colors.to_hex(tuple(float(v) for v in c[:3])) for c in cmap.colors]
    return lookup


def color_map_init(session, colors):
    from chimerax.core.errors import UserError
    try:
        sequence = parse_init(colors, _chimerax_palette_lookup(session))
    except ValueError as error:
        raise UserError(str(error))
    setattr(session, _STATE_ATTR, {'colors': sequence, 'next': 0})
    session.logger.info("color map: %d colors: %s" % (len(sequence), ' '.join(sequence)))


def color_map(session, spec):
    from chimerax.core.commands import run
    from chimerax.core.errors import UserError

    state = getattr(session, _STATE_ATTR, None)
    if not state:
        raise UserError("No color map set up yet. Start with e.g. color map init viridis 8")
    spec, requested = split_spec_index(spec)
    if not spec or spec.isdigit():
        raise UserError("Usage: color map <atom-spec or sel> [index]   e.g.  color map #1 2")
    try:
        hex_code, new_next = pick(state['colors'], state['next'], requested)
    except ValueError as error:
        raise UserError(str(error))
    run(session, 'color %s %s' % (spec, hex_code))      # raises if the spec is invalid: sequence not advanced
    state['next'] = new_next
    n = len(state['colors'])
    session.logger.info("color map: %s -> color %d of %d (%s)"
                        % (spec, (new_next - 1) % n + 1, n, hex_code))


def register_command(logger):
    from chimerax.core.commands import CmdDesc, register, RestOfLine

    register('color map init',
             CmdDesc(required=[('colors', RestOfLine)],
                     synopsis='Set the color sequence: matplotlib colormap + count, or hex codes.'),
             color_map_init, logger=logger)
    register('color map',
             CmdDesc(required=[('spec', RestOfLine)],
                     synopsis='Color the spec with the next (or Nth, 1-based) color of the sequence.'),
             color_map, logger=logger)


if 'session' in globals() and hasattr(session, 'logger'):
    register_command(session.logger)
