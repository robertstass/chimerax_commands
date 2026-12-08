# Custom ChimeraX functions
Commands to add extra functionality to ChimeraX.  

Installation instructions can be found at the end of this file.  
Written by Robert Stass, Bowden group, STRUBI/OPIC (2025)

## soft edge mask
Add a soft edge to a mask. This binarizes a mask, extends it and adds a raised cosine soft edge. This is equivalent to relion's relion_mask_create function and CryoSPARC's Volume tools job but works directly in ChimeraX.  
Usage:   
```
soft edge mask #1 level 0.5 extend 2 width 12
```
To binarize at level 0.5, extend the mask by 2 pixels, and add a soft edge with a width of 12 pixels.  
Or

```
soft edge mask #1  
``` 
To use defaults (level=0.95, extend=0, width=12)  
Extension and shrinking follow RELION's `relion_mask_create` convention exactly (a voxel is added or removed only if its distance is strictly less than `extend` pixels), so integer extends give a mask one voxel shell smaller than earlier versions of this script did.  
`modelId` sets where the result goes, and several masks can be given at once (see **Outputs and modelId** below): `soft edge mask #1 extend 2 modelId #10`, `soft edge mask #1-3 width 12`.  
## lowpass
Fourier low-pass filter (ChimeraX only has a Gaussian filter). Cutoff is given as a resolution in Angstroms.  
```
lowpass #1 resolution 15
lowpass #1,2 resolution 8 edgeWidth 4
lowpass #1 resolution 20 type gaussian
lowpass #1 resolution 15 modelId #10
```
`modelId` sets where the result goes (see **Outputs and modelId** below); `lowpass #1,2 resolution 8` filters both maps and puts the results in submodels.  
The default `cosine` filter passes everything below the cutoff, removes everything above it and has a raised-cosine edge centred on 1/resolution that is `edgeWidth` Fourier pixels wide (default 2; 0 gives a brick wall that rings). `type relion` is the same shape but quantized exactly as RELION's `lowPassFilterMap` (cutoff rounded to a whole Fourier shell, edge half width int(edgeWidth/2) shells; identical to RELION for cubic maps). `type gaussian` is 0.5 at the cutoff. Voxel sizes may differ along the axes; the grid must be orthogonal. The box is treated as periodic, so density touching a box edge leaks to the opposite side.  
The same filter works outside ChimeraX (needs `pip install mrcfile numpy scipy`; run from this directory):
```
python chimerax_low_pass.py in.mrc out.mrc --resolution 15 [--edge-width 2] [--type cosine] [--angpix 1.1]
```
An existing output file is overwritten; a cutoff at or beyond Nyquist is an error.  

## Outputs and modelId
`automask`, `lowpass` and `soft edge mask` accept several input maps and a `modelId` keyword that says where the results go:

| Input maps | Without `modelId` | With `modelId #10` |
| --- | --- | --- |
| one (`#1`) | one new model, numbered by ChimeraX as usual | that model is `#10` (a submodel like `#10.2` works too) |
| several (`#1-3`, `#1,4,7`) | **submodels** of one new parent, the lowest unused top-level number: `#4.1`, `#4.2`, `#4.3` | submodels of `#10`: `#10.1`, `#10.2`, `#10.3` (`#10.2` gives `#10.2.1`, `#10.2.2`, ...) |

Inputs are taken in model-ID order, so output `.1` always belongs to the lowest-numbered input, whatever order you typed them in. Settings such as `resolution`, `width` or `level` apply to every map. The Log lists the models made. Everything is checked before any work starts: if any target ID is already in use (`#10.2` already exists, say), or a map cannot be processed (a non-orthogonal grid), the command stops with an error and makes no outputs at all. `#10` need not exist: ChimeraX refuses to add `#10.1` without a parent, so the command first makes an empty container model called `<command> outputs` (and any other missing parent, such as `#10` for `#10.2.1`), just before the first result is made. `for each` is still the tool when each map needs different settings, e.g. `for each #1-5 "soft edge mask #$ width 12 modelId #?"`. `focus mask create` does not have `modelId` yet (it makes two volumes per shape). The shared code is `chimerax_custom_utils/model_ids.py`, so adding this to another command that makes volumes takes a few lines.

## automask
Soft mask from a refined map, the recipe of RELION's `relion_mask_create` and cryoSPARC's Volume Tools / dynamic masking: **low-pass, threshold, extend, raised-cosine soft edge**.  
```
automask #1
automask #1 resolution 15 threshold 0.005 extend 3 width 12
automask #1 relativeThreshold 0.2 extend 6 width 12 units angstroms
automask #1 resolution 20 keepLargest true fillHoles true
automask #1 modelId #10
automask #1-3
```
* `resolution` (default 15 A; 0 = no filtering) is applied before thresholding, with RELION's filter (cutoff rounded to a whole Fourier shell, raised-cosine edge of `edgeWidth` shells, default 2).
* `threshold` is an absolute level on the **low-passed** map (RELION `--ini_threshold`, typically 0.002-0.02 for RELION maps). If omitted, `relativeThreshold` x the maximum of the low-passed map is used (default 0.2, cryoSPARC's dynamic-mask default). The Log reports the absolute level used.
* `extend` and `width` are in pixels (RELION's `--extend_inimask`, `--width_soft_edge`; cryoSPARC Volume Tools) or Angstroms with `units angstroms`. cryoSPARC refinement's near/far distances correspond to extend = near, width = far - near.
* Several maps (`automask #1-3`) each get their own mask with the same settings, placed as submodels (`#4.1-3`, or under `modelId #10`); see **Outputs and modelId** above. The Log reports threshold and equivalent RELION command for each map.
* `keepLargest` keeps only the largest connected piece of the binary mask; `fillHoles` fills internal cavities; `invert` gives 1 - mask. These are extras, off by default. The Log reports how many disconnected pieces the binary mask had.
* The Log also prints the equivalent `relion_mask_create` command line (checked against RELION's `mask_create.cpp`: low-pass, then binarize, then extend and soft edge, then invert). Differences from RELION: its command-line defaults are threshold 0.01, extend 0 and width 0 (ours are 0.2 x max, 3 and 8, and there is no relative threshold in RELION). RELION also refuses non-cubic maps for the low-pass; here the shell size is taken from the longest box side.
* Masks produced are not identical to masks generated by cryoSPARC's or RELION's automasking algorithms as these are resolution dependent.

## molmap cube 
Create a volume from an atomic model with a defined box size and pixel size. It's a variant of the molmap command that only creates cube shaped volumes. There are two main benefits. One is to quickly create appropriately sized templates for particle picking or refinement. The second is to help decide an appropriate box size (a box is displayed to easily compare the box size to the target particle).  
Usage:  
```
molmap cube #1 6 200 1.54
```
This creates a 6 Angstrom resolution map with a box size of 200x200x200 pixels at a pixel size of 1.54 Angstrom/pixel. 
## align center 
Aligns the center of atomic models and volumes with each other. The command accepts atomic models or volumes for either input. For volumes the center of mass is calculated. For atomic models, the average position of all the atoms is used to define the center. This is useful to quickly move maps and models around prior to fitting operations.  
Usage:
```
align center #2 to #1
```
or 
```
align center #1 
```
To move model #1 to the center of the current view.  
or
```
align center #2/A to #1 MoveAtomSubset True
```
This will move only chain A of model #2 instead of the whole model.
## rough fitmap
Fit an atomic model in a map without prior manual placement. This first aligns the model to the map with the align center command above. Then uses the fitmap command with global search option. Finally a standard non-search fitmap command can be run to refine the fit. It isn't always successful but I have generally found it to work quite well.  
```
rough fitmap #2 inmap #1
```
Or  
```
rough fitmap #2 inmap #1 search 50 radius 50 refine True
```
To set fitmap search and radius parameters and also repeat the standard fitmap command after rough fit is found. 
Or  
```
rough fitmap #2 inmap #1 sym True refine True
```
For a model with symmetry information in the file header (BIOMT). This doesn't use standard fitmap symmetry option (which is incompatible with global search) but instead pre-symmetrizes the model and fits that. Only works with files that have a BIOMT remark in the header.  
## fit opposite hand
Fit a copy of a model in a map with the handedness reversed. Start with a model that has been fit into a map (that you suspect may have the wrong handedness).
```
fit opposite hand #2 inmap #1 
```
Or 
```
fit opposite hand #2 inmap #1 SkipRoughFit True
```
To avoid first running the "rough fitmap" command above before a standard fitmap command (It often works without it). Other rough fit options can also be supplied.
## auto focus masks
Automatically place overlapping spheres or elongated ellipsoids around a soft cryo-EM mask. This is a two-stage workflow. `chimerax_auto_focus_masks.py` builds an approximately equal-area triangular mesh, preserving the specified point-group symmetry, and places independently adjustable shapes normal to its panels. **No volumetric masks are produced at this stage**, allowing the user to inspect and adjust the proposed shapes before saving any masks.

Open a soft mask containing values between 0 and 1, then run:

```commandline
auto focus masks #1 symmetry C3 separation 28 phase 0 radius 40 axialRadius 55 overlap 15
```

This creates a C3-symmetric mesh with a approximate separation of 28A. The two transverse ellipsoid radii are 40 Å; the long radius is 55 Å along the outward panel normal. `overlap 15` means the inward tip extends 15 Å into the mask beyond the panel plane. If the mesh doesn't look quite right, adjust the starting phase (degrees) to try a different arrangement. For ordinary spheres, omit `axialRadius` (or set it equal to `radius`). Defaults include C1 symmetry, mesh `separation 28` (neighbouring shapes about 28 Å apart; an explicit `panels` overrides it), `radius 40`, `axialRadius 55`, `overlap 15`, 70% transparency, mask `level 0.5`, 30 regularization iterations, vertex shapes on (`convexAngle -5`, `concaveAngle 33`, `axisShapes` on, `concaveRemovesPanels` on, `poleShapes` off, `localMaxima` off, `absoluteAngles` off) and `showVertices` on.

To use the defaults apart from symmetry:

```commandline
auto focus masks #1 symmetry C3
```

The deterministic meshing process is regularized to make panel surface areas as similar as practical, and the ChimeraX Log reports area variation. Further controls include `phase`, `regularizeIterations`, `shapeWeight`, `symmetrize`, `level`, `sampleStep`, `showNormals`, and `colorByArea`. Point-group identifiers supported by the mesher include Cn, Dn, T, O and I1-I4 (as well as I). This approach assumes a roughly star-shaped mask with a usable centre at the map box centre; deep concavities may require manual adjustments.

### Mesh coarseness: `panels` or `separation`
`panels N` sets a target number of triangles per symmetry unit. Because what matters is how far apart the shapes end up, `separation S` (Angstroms) is usually more portable: it asks for neighbouring panel centres (and so the shapes sitting on them) to be about S apart, whatever the symmetry, pixel size or mask complexity. The `auto focus masks` default is `separation 28`; an explicit `panels` overrides it.

* The mesh area is estimated first (same outermost-crossing surface the mesh uses, so closed internal cavities are ignored consistently), the panel count follows from `area / (1.299 S^2)`, and the spacing actually achieved is then measured on trial meshes (built without the slow area regularization) and the count rescaled, up to two refinements; the best size is then built once with full regularization.
* The Log reports surface area, achieved spacing and a **coverage factor**: shape footprint radius on the surface plane x sqrt(3) / spacing. At >= 1 a flat surface is fully covered; below 1 reduce `separation` or enlarge `radius`/`overlap`.
* The symmetric mesher can only make discrete sizes (steps of 2 x |G| triangles, so coarse for T, O and I). If the achieved spacing is more than 20% off the request the Log lists the nearest achievable options. Spacings under ~4 pixels trigger a warning.
* Open clefts and overhangs are not followed faithfully by a radial mesh (steep walls become slivers); there the achieved spacing is the number to trust, not the estimate.

### Vertex shapes (convex tips, deep pits, symmetry axes)
Besides one shape per panel, `auto focus masks` also places shapes normal to selected **mesh vertices**, so sharp tips are not left uncovered (panel normals fan away from a tip) and deep pits are not crowded by colliding panel shapes. Vertex classification is a property of the mesh only (independent of shape radius): each vertex gets the edge-length-weighted mean signed dihedral angle of its edges, minus the median over the mesh, so the thresholds mean "this much sharper than a typical vertex".

* **convex tip**: excess angle >= `convexAngle` (default -5 deg; may be zero or negative): gets a shape along the vertex normal in addition to the panel shapes.
* **deep concave pit**: excess angle <= -`concaveAngle` (default 33 deg): gets one vertex shape, and the panel shapes of the faces around it are removed (`concaveRemovesPanels false` keeps them).
* **symmetry axis**: any vertex fixed by a non-identity rotation (e.g. both poles of Cn, n>1) always gets one shape (`axisShapes false` disables). C1 and D1 meshes also pin two pole vertices, but these are not real axes, so they get no shape by default; `poleShapes true` adds them (shown teal in the debug view).
* **The two angle scales are not comparable, by design.** "Excess" is the vertex's mean dihedral angle minus the mesh median. A closed, mostly convex mesh has a clearly positive median (tens of degrees), so a convex tip only needs to sit slightly above it, while a concave vertex has to fall through zero and well below (its excess is large and negative). Concave thresholds are therefore naturally much larger than convex ones. The Log prints the median, the dihedral range and what each threshold means as a dihedral angle (e.g. `concave: dihedral <= -9 deg`). `absoluteAngles true` skips the median: convex if the vertex dihedral is >= `convexAngle` degrees, concave if <= -`concaveAngle` degrees.
* **Local maxima (opt-in).** By default every vertex that passes its threshold gets a shape. `localMaxima true` thins the flagged vertices: one is kept only if no directly connected neighbour of the same type has a higher score (the excess over the median, averaged over the symmetry orbit; exact ties go to the lower orbit id). This gives one shape per cluster of flagged vertices, but can drop a sharp vertex that sits next to a slightly stronger one.
* `vertexShapes false` turns all of this off. `showVertices` (default **true**) adds a "Vertex types (debug)" model under the mesh: orange = convex tip, purple = concave pit, yellow = on axis, pale orange/purple = flagged but dropped by `localMaxima true`, grey = ordinary. The Log reports counts, the dihedral range and each threshold as a dihedral angle to help tune them.

Selection is orbit-based and deterministic: with `mode unit` each symmetry-equivalent vertex is chosen exactly once (axis vertices are unique already). Vertex shapes are not produced in `mode selected`.

## focus mask create
`chimerax_focus_mask_create.py` converts reviewed shapes (from auto focus masks or a map eraser sphere) into volumetric soft masks on the grid of an existing input mask. **It produces two independent files per selected shape**: a soft mask of that shape alone (`_shape_only.mrc`) and a soft mask combining *that one shape* with the original mask (`_plus_shape.mrc`).

The input shape can be a **Map Eraser sphere**, a sphere/ellipsoid generated by `chimerax_auto_focus_masks.py`, or a **closed surface created by the ChimeraX `shape` command** (for example `shape sphere` or `shape ellipsoid`). Shape-command surfaces are rasterized using ChimeraX's surface masking functionality. Open surfaces may not define an unambiguous filled interior. Current model position/orientation is used, so shapes can be moved or rotated before creating the volumes.

Examples (replace the model IDs with the actual IDs in your session):

```commandline
focus mask create #1 shapes #15.1 width 12 saveMasks true
focus mask create #1 shapes #15.1-3,6-7 width 12 saveMasks true
focus mask create #1 shapes #15 width 12 saveMasks true
```

**Several masks.** `mask` accepts a model spec for more than one map, exactly as `shapes` does (`#5` with submodels `#5.1,#5.2,#5.3`, or `#5.1-3`). The rule is strict: the number of masks must be **1 or equal to the number of shapes**, otherwise the command stops with an error (before anything is built) that lists the counts and IDs. One mask is used for every shape, as before. With as many masks as shapes, both lists are sorted by model ID and paired in order (first mask with first shape, and so on), so each shape is combined with its own mask:

```commandline
focus mask create #5 shapes #15 width 12 saveMasks true
focus mask create #5.1-3 shapes #15.1-3 width 12 saveMasks true
```

Each pair is worked out on its own mask's grid (masks may have different boxes or pixel sizes, and each shape is rasterized on its mask's grid), `level`, `extend`, `width` and `keepSoft` apply to every pair, and the output volumes sit on the paired mask's grid and are named `Focus #15.2 shape (mask #5.2)`. Saved file names use the paired mask's own path (or `fileRoot`) plus the shape ID, so each mask's files start with that mask's name. Masks that were not opened from a file need `fileRoot` when saving. Only one mask's working arrays are held in memory at a time. Use `for each` (below) to make a matching set of shapes or masks.

Here `#1` is the input mask, `#15` is the shape collection and `#15.1-3,6-7` requests five individual shapes. Five selected shapes produce ten files. The output names include the shape model ID, for example `my_mask_shape_15_01_shape_only.mrc` and `my_mask_shape_15_01_plus_shape.mrc`. Sub-model numbers are zero-filled to the digits of the largest sibling number under the same parent (so `15.1` to `15.12` give `15_01` to `15_12` and sort in order even after wildcard expansion); the top-level model number is never padded. The `fileRoot`, `sphereAppend` and `fullAppend` keywords customize the filenames.

By default, `saveMasks` is false so generated volumes remain in ChimeraX for inspection. With `saveMasks true`, **`keepOneModel` defaults to true**: all requested files are saved, temporary volumes are closed, and **only the last shape's combined mask volume** stays open for inspection. `keepOneModel false` closes all generated volumes after saving; `keepModels true` retains all of them. This changes model retention only, never the number of files written. With `keepOneModel true` and `saveMasks false` nothing but the last shape's result survives, so earlier shapes are only rasterized and checked (no volumes are built for them); use `saveMasks true` or `keepModels true` to exercise the full path for every shape.

Example for a single manually positioned Map Eraser sphere:

```commandline
focus mask create #1 shapes #2 width 12 saveMasks true
```

**Input mask handling.** By default the input mask is binarized at `level` (now **0.95**) and given `extend`/`width` like the shapes. For an already-soft mask, binarizing at 0.5 dilates it by roughly half the width of its own soft edge (6 voxels for a 12-voxel edge). The Log warns if a soft mask is binarized below 0.9. With `keepSoft true` the mask values (clipped to 0-1) are instead used untouched in the union (`max(mask, softened shape)`), which preserves the original edge exactly whatever its profile; then `level`, `extend` and `width` apply only to the shapes.
For `extend >= 0` the combined (shape plus original) mask is computed as the voxelwise maximum of the softened shape and the softened original, which is identical to softening their union but needs the whole-object distance transform only once.


## for each
Run any ChimeraX command once per item of one or more sources (models, numeric ranges, lists), with the current values filled in. It is for commands that act on one thing at a time, so you do not need a Python script for each case.
```commandline
for each #1-5 "shape ellipsoid radius 40,40,55 center 0,0,5 rotation 0,0,0,0 coordinateSystem #$ modelId #?"
for each m in #1-5, r in 30:70:10 "shape sphere radius ${r} coordinateSystem #$ modelId #?.?"
for each a in 0:90:15 "turn y 15; save rot_${i:03d}.png"
for each c in red,green,blue "color #1 ${c}; save ${c}.png"
```
The first line runs the quoted command five times, with `#$` replaced by `#1`, `#2`, ... and `#?` by the next free model number (`#6`, `#7`, ...). Check what will run first with `dryRun true`, which only prints the expanded commands (including the output IDs). Several commands per iteration can be joined with `;` inside the quotes, and a command that needs quotes itself can use the other kind: `for each #1-3 'volume #$ name "x ${i}"'`.

**Sources.** Write one source, or several separated by commas as `name in source` (a single unnamed source is called `v`):

| Source | Gives |
| --- | --- |
| `#1-5`, `#5.1-3`, `sel` | models. Any model spec; sorted by ID, and a model whose parent is also named is left out, so `#5` is one model and `#5.1-3` is three. `submodels true` loops over the direct submodels of each named model instead (a model with none is skipped with a warning) |
| `0:90:15` | numbers from start to stop **inclusive** in steps of 15. `0:90` steps by 1, `90:0:-30` counts down, `0:90:n=7` gives 7 evenly spaced values |
| `red,green,blue` | a list. The delimiter is a comma; change it with `delimiter \|` (or any text). Quote items that contain it: `p in "0,0,5","10,0,5"`, or `p in 0,0,5\|10,0,5 delimiter \|` |

Several sources run in **lockstep**: the first value of each together, then the second, and so on. They must have the same number of values, or exactly one, which is then used every time; any other mismatch is an error before anything runs. Add `zip true` to relax that: the loop then stops at the shortest source (like Python's `zip`), and a warning names the values of the longer sources that were left unused, e.g. `for each m in #1-5, a in 0:90:15 "..." zip true` uses the first five angles and says that `75, 90` were not used. Sources with exactly one value are still used every time in zip mode. A model spec is never split at the delimiter (`#1,3,5-7` is one spec), and after a comma-and-space a piece only starts a new source if it begins with `name in`, so `c in red, green, blue` is one list.

**Placeholders in the command.**

| Placeholder | Becomes |
| --- | --- |
| `#$` | the current model of the first model source, e.g. `#3` or `#5.2` (`#$.1` is its submodel 1) |
| `${id}`, `${name}` | that model's number without `#`, or its name |
| `${m}`, `${m.name}` | the current value of source `m` (for a model source: `5.2`, or its name) |
| `${i}`, `${n}` | loop position (1, 2, 3, ...) and the number of iterations |
| `${a*2+1}`, `${i+10}` | arithmetic on numeric sources (and list items that are numbers), `i` and `n`: `+ - * / // %` and brackets |
| `${a:.1f}`, `${i:03d}` | Python-style number formats after a colon |
| `#?` | output IDs `#6`, `#7`, `#8`, ...: the lowest unused top-level number each time (ChimeraX's own default, now explicit) |
| `#?.?` | `#6.1`, `#6.2`, `#6.3`, ...: one new parent (next free top-level number), then submodels numbered inside it |
| `#10.?` | `#10.1`, `#10.2`, ...: the next free submodels of `#10` (new or existing) |

Each `?` means "the next free number". For patterns with several, all but the last are resolved once at the start (so `#?.?` is one new parent) and the last one counts up. The same pattern written twice in one command is the same ID, so `"shape ... modelId #?; color #? red"` colours the model it just made; different patterns (`#?` and `#?.?`) get different IDs. A parent that does not exist yet (`#6` for `#6.1`) is created as an empty model just before the command runs, because ChimeraX will not add `#6.1` without it (dry runs create nothing). IDs already handed out are remembered, so if one command fails the later outputs do not shift. Put it where the command takes a model ID, so the loop does not need to know that command's keywords.

Every iteration is expanded before the first command runs, so a bad placeholder, an unknown variable or a list item that is not a number (when used in arithmetic) is reported up front with the iteration it happens in. A warning is given if the command contains no placeholder (it would just repeat). Placeholders are expanded by the outermost loop only, so loops cannot be nested.

Other options: `zip true` (above), `stopOnError false` carries on after a failed command and reports every failure at the end (the default stops at the first and says where); `log false` stops echoing each command. The list of models is fixed before the first command runs, so models that the commands create are never looped over.

Combined with `focus mask create`: with masks `#1-5` open, this makes one ellipsoid per mask, collected as `#6.1`-`#6.5`, and then pairs them up (five masks, five shapes):
```commandline
for each #1-5 "shape ellipsoid radius 40,40,55 center 0,0,5 coordinateSystem #$ modelId #?.?"
focus mask create #1-5 shapes #6 width 12 saveMasks true
```

## align symmetry axis
Align the symmetry axis of a model to the Z axis. Cyclic symmetry only. To do this, you must supply specific atoms that define a plane perpendicular to the symmetry axis. For example, for C3 symmetry, supply 3 atoms with an atomspec such as #1/A-C:383@ca . For C4+ symmetries, these atoms must be co-planar. The script will only be as accurate as the atoms you supply, so choose wisely.  
Usage:  
```commandline
align symmetry axis #1/A-C:383@ca c3
```
## select by name
Select models by name, used like the `select` command: `add`, `subtract` and `intersect` work as they do there. A plain argument is a shell-style wildcard (`*`, `?`, `[abc]`) that must match the **whole** model name; `regex` takes an explicit regular expression that may match anywhere in the name (Python `re.search`).  
```commandline
select by name "J263_*.mrc"
select by name add "J263_*.mrc"
select by name subtract regex "J263_.*\\.mrc"
select by name intersect "*.mrc"
select by name "j263_*" caseSensitive false
```
Without `add`/`subtract`/`intersect` the current selection is replaced. If nothing matches, a plain call clears the selection (as does `intersect`), `add` and `subtract` change nothing, and a warning is logged. The Log lists the models that matched. Only model names are matched (not atom names), and submodels are included. To use a pattern that is literally `add`, quote it.  

Very long selections: ChimeraX fails with `RecursionError: maximum recursion depth exceeded` if a single command names too many models, so the models are split over several `select` commands of at most `MAX_MODELS_PER_COMMAND` (200, a constant in `chimerax_custom_utils/spec_chunks.py`, shared with `next model`/`previous model`; set it comfortably below the point where ChimeraX stumbles for you). A plain call replaces the selection with the first chunk and adds the rest, `add` and `subtract` simply repeat. `intersect` cannot be done chunk by chunk (it would keep only models in every chunk), so when it is too long it subtracts the selected models that do not match instead. A model that does not match but has matching submodels cannot be subtracted without taking those submodels with it, so it is left selected and a warning names it. Selections short enough for one command run exactly as before.  

## color map
Hand out colours from a stored sequence. First define the sequence, either from a matplotlib colormap (matplotlib ships with ChimeraX) split into `n` colours, or as an explicit list of hex codes (colour names and commas also work):
```commandline
color map init viridis 8
color map init #ff0000 #00ff00 #0000ff
```
Then colour things with the next colour in the sequence, or with the Nth (1-based):
```commandline
color map #1
color map #1 1
color map sel 2
```
`sel` or any atom spec can be used; this is only a wrapper that looks up the hex code and runs `color <spec> <hex>`. After an explicit index the sequence continues from the following colour, it wraps round after the last colour, and an index beyond the end is an error. The sequence only advances if the `color` command succeeds. Append `_r` to a colormap name to reverse it (`color map init plasma_r 6`). ChimeraX palette names (`palette list`, e.g. `paired-10`, `blues 6`, `bluered 5`) also work; matplotlib names are checked first (they are case sensitive, e.g. `Paired`), then ChimeraX palettes. Qualitative matplotlib maps (`tab10`, `Set1`) give their first `n` colours, repeating from the start if `n` is larger than the map. The sequence lives on the session, so reloading the script keeps it.  

## selectiontocsv
A script to output the current residue selection to a csv file. This includes coordinates in an output image.   
Usage:  
```commandline
selectiontocsv sel.csv width 700 height 700
~sel; save sel.png format png width 700 height 700
```
(an attributes tag can be used to write one row per atom, residue, chain or model.)
## cliplistrelative
Return the current clipping plane relative to a model.  
Usage:
```commandline
cliplistrelative coordinateSystem #1 position 0,0,0
```
Then apply the result with:  
```commandline
clip near -32 far -10 coordinateSystem #1 position 0,0,0
```

## moviekey
Write named timestamps for keyframes in a recorded movie to a csv file. 
```commandline
moviekey start keyframes.csv framerate 25
moviekey mark start
moviekey mark myevent
moviekey write
moviekey stop
```

## selectiontochromakey

Save the current selection as a flat-colour PNG image for chromakeying or segmentation. Unselected atoms, cartoons and surfaces are coloured to match the background.

Usage:

```commandline
selectiontochromakey selection.png width 900 height 700
```

Specify the selection and background colours:

```commandline
selectiontochromakey selection.png color #00FF00 background_color #FFFFFF
```

Include a selection outline:

```commandline
selectiontochromakey selection.png highlight true highlight_color black highlight_thickness 6
```

Save with a visible background instead of transparency:

```commandline
selectiontochromakey selection.png transparentBackground false
```

By default, the selection is coloured `#00FF00` on a `#FFFFFF` background. Original colours, lighting, silhouettes and selection highlighting are restored after saving.

## default level

Reset the surface level of one or more volumes to their initial default values. An optional factor can be used to multiply the default levels, making it easy to adjust the threshold relative to the original value.

Usage:
```
default level #1 factor 0.5
```

This sets the surface level of volume #1 to 0.5 times its initial default level. If no factor is provided, the original default level is restored.


## Residue shortcuts
A collection of commands including "to residue", "previous residue", "next residue", "first residue" and "last residue" to identify and scroll through residues of a chain. Additionally a button panel is created for quick access to each of these commands. 

Start by making an atomic selection with ctrl+click/drag or with the select command. If multiple residues are selected each command first goes to the first residue of the selection (except "last residue"). Then when a single residue is selected the commands can be used to move to the next residue in the chain or to skip to the beginning or end of the chain. The center of rotation (cofr) is set to the selected residue. A button is provided to reset the cofr for all models in the scene. 

The button panel can be moved into the top bar of ChimeraX. Right click the panel and select "Save tool position" to save the location for future sessions. If you don't want the button panel, comment out the call to create_button_panel() at the end of the chimerax_to_residue.py script. 

## Model shortcuts
A collection of commands including "next model", "previous model" to cycle through models. Additionally a button panel is created for quick access. 

An additional command can be used to keep model(s) always visible while cycling the rest.
```commandline
cycle models fix #1
```
By default every top-level model is cycled. To cycle over a subset instead, give a list (no argument resets to all models):
```commandline
cycle models list #3-8
cycle models list
```
Both commands accept any atom spec or `sel`; the top-level model each atom or model belongs to is used. Fixed models are a subset of the cycle list: a fixed model is only kept visible if it is also in the list. Each time next/previous model runs, visible models outside the list are hidden with `hide #!N models` (the `!` keeps the colour key in the model panel). If many models are visible outside the list, the `hide` is split over several commands (see `select by name` for the limit) to avoid a `RecursionError`.
The button panel can be moved into the top bar of ChimeraX. Right click the panel and select "Save tool position" to save the location for future sessions. If you don't want the button panel, comment out the call to create_button_panel() at the end of the chimerax_cycle_models.py script. 

## reload scripts 
Reload all the scripts above. This is useful if you edit the scripts themselves and want chimeraX to load the new version without restarting the whole program. It will reload all startup commands (see installation below).
```
reload scripts
```

## map eraser mask create (deprecated)
`chimerax_map_eraser_mask_create.py` and its `map eraser mask create` command are **deprecated** in favour of `chimerax_focus_mask_create.py`. Use `focus mask create` for Map Eraser spheres as well as other reviewed shapes. The old command may still be retained for legacy workflows.

## Auto-focus example test runner (development)
`tests/test_auto_focus_examples.py` is a standalone Python script intended to run *inside ChimeraX*, not with normal Python. It includes an editable `CASES` list at the top for the SARS-CoV-2 Spike, measles F, and EBV gB examples. The large maps/masks live outside this repository. Edit `DATA_ROOT` and the case filenames, then launch from a terminal:

```text
ChimeraX --script /path/to/tests/test_auto_focus_examples.py
```

It opens each density map and corresponding mask, runs `auto focus masks` with defaults except for the case's symmetry, and runs `focus mask create` with its numerical defaults (`keepOneModel true` is added to limit memory use). A CSV summary reports per-case triangle count and panel-area CV. By default (`VOLUMES_LAST_CASE_ONLY = True`) the slow `focus mask create` step runs only for the last case; earlier cases still run `auto focus masks`. Set it to `False` to create volumes for every case. By default `SAVE_MASKS = False`; set it to `True` at the top of the runner to write each shape's pair of MRC files to the external output directory. Previous cases are closed to keep memory use down; the last case can be left open for visual review.

## Tests
Plain-Python checks (no ChimeraX needed). Run them all with one command from the repository folder:
```
python run_tests.py                # every tests/test_*.py, one process each, with a summary
python run_tests.py for_each mask  # only tests whose file name contains one of these words
python run_tests.py -v             # also show the output of passing tests (-x stops at the first failure, -l lists them)
```
It exits with status 0 only if everything passed, so it can be used in scripts. Each test can also be run on its own, from anywhere:
```
python tests/test_mask_tools.py      # low-pass, automask, RELION cross-checks, low-pass command line
python tests/test_model_id_option.py   # several maps + modelId for automask, lowpass, soft edge mask (stand-in ChimeraX objects)
python tests/test_vertex_shapes.py   # vertex shapes, separation, angle scales, focus mask union
python tests/test_select_and_color_map.py   # select by name matching, color map sequence
python tests/test_cycle_models.py   # cycle list / fixed model planning
python tests/test_for_each.py   # for each: sources, lockstep, placeholders, output IDs, error handling
python tests/test_focus_multi_mask.py   # focus mask create with several masks (stand-in ChimeraX objects)
```
`tests/test_auto_focus_examples.py` runs inside ChimeraX on large maps kept outside the repository (see above), so `run_tests.py` skips it.

## Installation
Download the git repository. Open ChimeraX and go to Favourites -> Settings -> Startup.  
Add the following to the "Execute these commands at startup" box:  
```
open <full path to>/chimerax_custom_functions.cxc  
```
where `<full path to>` is the full path to the repository location.  
Then restart chimeraX.
