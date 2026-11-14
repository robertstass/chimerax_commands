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
To use defaults (level=0.5, extend=0, width=12)  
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
auto focus masks #1 symmetry C3 panels 16 unit 1 radius 50 axialRadius 85 overlap 25
```

This creates a C3-symmetric mesh with approximately 16 panels per protomer and places one elongated ellipsoid on each panel of symmetry unit 1. The two transverse ellipsoid radii are 50 Å; the long radius is 85 Å along the outward panel normal. `overlap 25` means the inward tip extends 25 Å into the mask beyond the panel plane. For ordinary spheres, omit `axialRadius` (or set it equal to `radius`). Defaults include C1 symmetry, approximately 16 panels per unit, 50 Å radius, 15 Å overlap, and 70% transparency.

To use the defaults apart from symmetry:

```commandline
auto focus masks #1 symmetry C3
```

The deterministic meshing process is regularized to make panel surface areas as similar as practical, and the ChimeraX Log reports area variation. Further controls include `phase`, `regularizeIterations`, `shapeWeight`, `symmetrize`, `level`, `sampleStep`, `showNormals`, and `colorByArea`. Point-group identifiers supported by the mesher include Cn, Dn, T, O and I1-I4 (as well as I). This approach assumes a roughly star-shaped mask with a usable centre at the map box centre; deep concavities may require manual adjustments.

## focus mask create
`chimerax_focus_mask_create.py` converts reviewed shapes into volumetric soft masks on the grid of an existing input mask. **It produces two independent files per selected shape**: a soft mask of that shape alone (`_sphere.mrc`) and a soft mask combining *that one shape* with the original mask (`_plus_sphere.mrc`). It does not union together all selected focus shapes. `width` and `extend` use the shared raised-cosine softening implementation from `chimerax_custom_utils.mask_utils`.

The input shape can be a **Map Eraser sphere**, a sphere/ellipsoid generated by `chimerax_auto_focus_masks.py`, or a **closed surface created by the ChimeraX `shape` command** (for example `shape sphere` or `shape ellipsoid`). Shape-command surfaces are rasterized using ChimeraX's surface masking functionality. Open surfaces may not define an unambiguous filled interior. Current model position/orientation is used, so shapes can be moved or rotated before creating the volumes.

Examples (replace the model IDs with the actual IDs in your session):

```commandline
focus mask create #1 shapes #15.1 width 12 saveMasks true
focus mask create #1 shapes #15.1-3,6-7 width 12 saveMasks true
focus mask create #1 shapes #15 width 12 saveMasks true
```

Here `#1` is the input mask, `#15` is the shape collection and `#15.1-3,6-7` requests five individual shapes. Five selected shapes produce ten files. The output names include the shape model ID, for example `my_mask_shape_15_1_sphere.mrc` and `my_mask_shape_15_1_plus_sphere.mrc`. The `fileRoot`, `sphereAppend` and `fullAppend` keywords customize the filenames.

By default, `saveMasks` is false so generated volumes remain in ChimeraX for inspection. With `saveMasks true`, **`keepOneModel` defaults to true**: all requested files are saved, temporary volumes are closed, and **only the last shape's combined mask volume** stays open for inspection. `keepOneModel false` closes all generated volumes after saving; `keepModels true` retains all of them. This changes model retention only, never the number of files written.

Example for a single manually positioned Map Eraser sphere:

```commandline
focus mask create #1 shapes #2 width 12 saveMasks true
```

## map eraser mask create (deprecated)
`chimerax_map_eraser_mask_create.py` and its `map eraser mask create` command are **deprecated** in favour of `chimerax_focus_mask_create.py`. Use `focus mask create` for Map Eraser spheres as well as other reviewed shapes. The old command may still be retained for legacy workflows.

## Auto-focus example test runner (development)
`test_auto_focus_examples.py` is a standalone Python script intended to run *inside ChimeraX*, not with normal Python. It includes an editable `CASES` list at the top for the SARS-CoV-2 Spike, measles F, and EBV gB examples. The large maps/masks live outside this repository. Edit `DATA_ROOT` and the case filenames, then launch from a terminal:

```text
ChimeraX --script /path/to/test_auto_focus_examples.py
```

It opens each density map and corresponding mask, runs `auto focus masks` with defaults except for the case's symmetry, and runs `focus mask create` with its numerical defaults (`keepOneModel true` is added to limit memory use). A CSV summary reports per-case triangle count and panel-area CV. By default `SAVE_MASKS = False`; set it to `True` at the top of the runner to write each shape's pair of MRC files to the external output directory. Previous cases are closed to keep memory use down; the last case can be left open for visual review.

## align symmetry axis
Align the symmetry axis of a model to the Z axis. Cyclic symmetry only. To do this, you must supply specific atoms that define a plane perpendicular to the symmetry axis. For example, for C3 symmetry, supply 3 atoms with an atomspec such as #1/A-C:383@ca . For C4+ symmetries, these atoms must be co-planar. The script will only be as accurate as the atoms you supply, so choose wisely.  
Usage:  
```commandline
align symmetry axis #1/A-C:383@ca c3
```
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
The button panel can be moved into the top bar of ChimeraX. Right click the panel and select "Save tool position" to save the location for future sessions. If you don't want the button panel, comment out the call to create_button_panel() at the end of the chimerax_cycle_models.py script. 

## reload scripts 
Reload all the scripts above. This is useful if you edit the scripts themselves and want chimeraX to load the new version without restarting the whole program. It will reload all startup commands (see installation below).
```
reload scripts
```
## Installation
Download the git repository. Open ChimeraX and go to Favourites -> Settings -> Startup.  
Add the following to the "Execute these commands at startup" box:  
```
open <full path to>/chimerax_custom_functions.cxc  
```
where `<full path to>` is the full path to the repository location.  
Then restart chimeraX.