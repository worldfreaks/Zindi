# Analysis definitions

This packet uses the original NB4232 Outer Hebrides 2019 point cloud and matching DSM/DTM. The native raster grid is EPSG:27700, 0.25 m cells. The LAZ header does not embed a CRS; for this exercise its supplied 27700 download provenance assigns the matching point XY to EPSG:27700. Preserve source elevations and distinguish point Z from surface-minus-terrain height.

StudyAreas is organiser-authored hypothetical geometry in EPSG:27700, with exact public UUIDs and names. It is legacy projected GeoJSON with an explicit crs member, not ordinary default-WGS84 coordinates. These areas are not official parcels, roads or administrative districts. No original survey file has been rewritten.

For raster analysis, read source values as float64 before DSM minus DTM. Use the intersection of valid-pixel masks at the identical original grid; do not resample. Include a pixel when its centre is on or inside the selected polygon, excluding hole interiors. Calculate selected raster support area from the selected pixel count and the native pixel width and height, using the grid units. For combined areas union the selection before counting pixels. Thresholds are inclusive >=. A geometric polygon area and centre-selected raster support area are different measurements.

Raw height differences retain negative and extreme values. Only when a question asks for the admissible statistic, retain 0 <= DSM-DTM <= 30 metres, inclusive, with no clipping/replacement. Percentiles use linear interpolation between sorted sample values (NumPy method="linear"). For point selections include polygon boundaries and exclude hole interiors. Count actual point records, not unique ground locations or objects. Do not infer a semantic label for an unexplained classification code.

Give requested areas in m² and percentages to two decimals unless an exact area is requested. Counts are integers. Preserve meaningful units and the distinction between observations and hypothetical assumptions. Support answers with source IDs and file/feature/metadata locations.
