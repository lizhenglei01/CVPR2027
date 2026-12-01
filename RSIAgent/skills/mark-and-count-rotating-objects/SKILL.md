---
name: mark-and-count-rotating-objects
description: Identify, mark, and count distinct repeated visual features on a rotatable 3D surface while keeping lookalike decoration and cross-view duplicates separate.
domain: osworld
---

# Identify, mark, and count rotating objects

## When to use

Use when a task asks for exact counts of repeated visible features on a rotatable 3D object and a single view cannot show every feature. Derive the target feature, section boundaries, exclusions, and required output from the task. This skill contains no object-specific counts or answer values.

## Procedure

1. Open the authorized viewer. If it has surface-anchored annotation, use it. Otherwise, when local read-only inspection is allowed, open `scripts/marker_viewer.html` in a browser and select the supplied model with its file chooser (or serve both files locally). Keep the original model and deliverable unchanged. Do not use browser developer tools, hidden answer files, evaluator code, or geometry/texture extraction as a substitute for viewing the object.
2. Before placing count markers, define the **visual unit** requested by the task. For flowers, a unit is one blossom: look for petals or lobes converging around one center or common base, and compare with clearer examples on the same object. A center need not be fully visible if overlapping views establish the petal structure. One blossom is one unit even when several petals are visible; two separate centers are two units even if their petals touch. Do not decide from color, size, symmetry, or a single pointed shape alone.
3. Compare every lookalike against that definition. A leaf usually follows a stem and has a tapered blade or vein; a scroll continues as a curling line; a border or isolated petal lacks its own blossom structure. A small rosette can still be a flower if it has a separate radial petal structure. Inspect borderline motifs from another angle. Record **confirmed**, **excluded**, or **uncertain**, with one visual reason for each uncertain or excluded lookalike. Do not silently change the definition midway or force an ambiguous motif into the count.
4. Establish region boundaries from the task and visible object before counting. If using a separate annotation viewer, first compare its orientation with the authorized viewer using recognizable structural landmarks; correct any mismatch before assigning upper, middle, or lower. Assign a feature to a region by the center of the complete motif, not by a leaf, stem, or petal that crosses a boundary. If the center itself lies on an unclear border, record that region assignment as uncertain. Distinguish feature classification from region assignment; they can fail separately.
5. Establish a repeatable start view using a distinctive surface landmark. Rotate through overlapping views in one direction. Whenever a new **confirmed** feature appears, click its center to give it one surface-anchored number and assign its region. On the next view, use the returning number to recognize it instead of recounting it. Keep uncertain features in a separate candidate list until resolved. Do not infer unseen features from symmetry.
6. Complete a full rotation until the start landmark and its numbered features return. Revisit overlap and seam areas. Check that each confirmed feature has one marker, each marker corresponds to one feature, and no marker sits on an excluded lookalike or a different region. Specifically audit broad motifs beside leaves, small rosettes, partly hidden features, and marks near region boundaries. Correct or remove a marker only with a visual reason.
7. Export the marker inventory. For every region, count unique confirmed marker IDs, not screenshot appearances. If the rotation did not close or any material feature remains undecidable, report a range or unresolved count rather than a false exact number. Keep screenshots and the inventory as evidence. Reopen the final saved deliverable to verify that its numbers match the inventory.

## Marker viewer

`scripts/marker_viewer.html` is a local, read-only GLB viewer for visual inspection. Open it as a local file and choose the authorized GLB, or serve both files from the same directory. Select a region and click a feature to place a numbered, surface-anchored marker; drag to rotate, scroll to zoom, and export the inventory as JSON. The viewer does not identify features or decide region membership. A marker is a counting aid, not independent proof that its target is the requested feature.

## Completion evidence

Report the feature definition, region boundaries, closed-rotation landmark, confirmed marker IDs per region, decisions on lookalike motifs, unresolved features, and final counts. Do not claim an exact count from unmarked per-view totals or from a score change alone.
