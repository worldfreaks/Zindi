# Analysis conventions

Use the supplied 2025 snapshot and original guidance. Area references mean the police-force coding in the collision table, not an inferred municipal boundary. Match casualties to their associated vehicles with collision_index and vehicle_reference together. A casualty record, vehicle record and distinct collision are different units. Preserve identifiers as text and interpret codes from the actual workbook; its sheet names may differ from the filename year. Specification-dependent dictionary entries must not be silently collapsed.

The child time-window screen is an explicit analytical scenario: recorded casualty age0–15 inclusive; Monday–Friday;08:00 inclusive to09:00 exclusive OR15:00 inclusive to16:00 exclusive, using collision date/clock time. It is not a verified school-journey or term-time population. Age-1 is missing/out of range, not an infant age. Keep age0 as a valid recorded age.

Dates are interpreted day/month/year. Sunday-midnight questions use calendar date, not a renamed Saturday-evening shift. Do not invent UTC offsets or undocumented timestamp-transition rules from HH:MM fields alone. Timezone policy must be established before any UTC conversion.

When a question asks for adjusted serious totals, sum the non-fatal casualty serious-adjustment probabilities; do not round each record first or substitute collision probabilities. For adjusted serious plus fatalities, add the separately counted fatal casualties. Refer to the original severity guide for the interpretation and uncertainty, and retain its historical publication context. A guide's legacy column names are not an instruction to invent absent source fields.

Counts should be integers; requested percentages and estimated totals should be given to two decimal places after calculation. Equivalent fractions, correctly rounded units and higher-precision values are accepted. Only the requested content is mandatory. Provide source IDs with the relevant fields, keys, workbook sheet/rows or document paragraphs. Derived examples and narrative cautions in a reference are not extra required answer facts.
