---
name: preserve-structured-spreadsheet-delivery
description: Repair an edited spreadsheet's delivery structure while preserving source-backed business decisions, prefilled content, and the distinction between records and explanatory notes.
domain: osworld
---

# Preserve structured spreadsheet delivery

## Applicability

Use when updating an existing structured spreadsheet from a template, request sheet, or business messages. The workbook contains prefilled content and a region intended for individual business records. Derive all values and permissions from the current task; this method contains no task answers.

## Procedure

1. Locate the requested saved workbook, an unmodified source template, and the available instructions. Keep a recoverable copy outside the deliverable. Inventory sheets, headers, prefilled records, blank fields, formulas, and notes. Compare logical cell content rather than ZIP bytes alone.
2. Identify what the task actually authorizes changing. Preserve the whole prefilled record, including originally blank fields, unless the task or an applicable source explicitly requires an update there. Do not treat a familiar extra label, status, or column as permission to extend every existing record.
3. Identify the business-record region from the template and source data. Each record must identify a real requested item using the sheet's fields. Distinguish a purchase, person, or transaction from an explanatory sentence, deadline, calculation narrative, or audit note.
4. Compare the edited workbook with the original. Make the smallest source-backed structural repairs. Restore unrequested additions to preserved records. Keep required business records and their supported values. When an agent-added explanation occupies the record region but is not itself a required business record, move that explanation into a separate handoff report outside the spreadsheet, preserving its text. Retain any notes or fields explicitly required by the user; do not indiscriminately clear nonempty cells.
5. Reconcile counts and identities against source requests. Reuse existing records rather than duplicating them. Do not change correct decisions, quantities, amounts, suppliers, or identifiers merely to make the sheet look uniform. If an unresolved business issue is independent of the structural repair, record it without guessing a new value.
6. Save to the requested deliverable path. Reopen that exact file and compare its logical contents with the before-state and template. Verify preserved records in their entirety, required new records, formulas and numeric types, and the separation of notes from business records. Write a concise repair report stating the evidence, exact changes, and checks actually performed.

## Completion checks

- Prefilled content, including blank fields, is unchanged except for explicitly authorized updates.
- Each populated business row represents a source-backed record; agent-added commentary is not mixed into those rows.
- Required records and supported business values remain present without duplication.
- The reopened saved workbook contains the repairs, and unrelated content remains unchanged.
- An unavailable template or ambiguous permission is reported specifically; it does not justify inventing records or silently deleting required information.
