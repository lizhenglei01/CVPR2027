---
name: temporal-gif-delivery
description: Preserve a real, legible walkthrough while compressing an animated screen recording to a size limit.
domain: osworld
---

# Temporal GIF delivery

## When to use

Use when a task asks for an animated screen recording, walkthrough, or demonstration and also constrains file size, dimensions, or duration. Derive all numerical limits and required scenes from the current task; this skill contains no task-specific values.

## Procedure

1. Keep an untouched copy of the current deliverable. Inspect the saved animation itself: decoded frame count, each frame delay, total duration, dimensions, byte size, and a contact sheet or sampled frames. Check whether required scenes are actually visible and unobstructed.
2. Treat the animation as a time sequence. A single long-held still for each scene may show every destination but lose the recorded navigation and visual continuity. Preserve multiple genuinely distinct frames across the walkthrough, including transitions and brief settled views. Do not add identical frames merely to inflate the count; GIF encoders may merge them, and they do not improve the demonstration.
3. If the current file has discarded the source motion, recover the original recording or record the walkthrough again. Keep the requested viewport and content boundaries. Show each required scene long enough to read, and exclude unrelated desktop elements.
4. Fit the byte limit by reducing redundant temporal samples, palette size, and noisy color detail while keeping the required output dimensions and readable text. Do not solve a size problem by collapsing the result into a sequence of isolated screenshots. Work on a candidate copy until all constraints hold together.
5. Reopen the **final saved file** after the last export. Recount decoded frames and delays, measure its bytes and dimensions, and inspect the first, middle, last, and scene-transition frames. Compare its visible scenes with the source task. If optimization changed timing, merged frames, removed a scene, or hid content, revise and check again before delivery.

## Completion evidence

Report the measured final dimensions, bytes, decoded frame count, duration, and observed scene coverage. A valid file or a successful export command alone does not establish that the requested walkthrough survived compression.
