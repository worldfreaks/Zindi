# Helsinki graph: source attribution and licences

AuthentiCity: A Multi-Source Provenance-Aware Knowledge Graph and Benchmark for 3D City Models, version 1.0 (2026), by Huynh Duc An Son Nguyen, Lukas Arzoumanidis and Youness Dehbi. Published through HafenCity University Hamburg / Zenodo. Copyright (C) 2026 Huynh Duc An Son Nguyen.

Source record: https://doi.org/10.5281/zenodo.21547211

The fused Helsinki graph and this derivative SQLite data projection are subject to the Open Database License 1.0: https://opendatacommons.org/licenses/odbl/1-0/

Upstream sources retain their own attribution and content terms:

* City of Helsinki / Helsinki Region Infoshare: Helsinki 3D city model, CityGML LoD2, source vintage 2019. CC BY 4.0: https://creativecommons.org/licenses/by/4.0/ . Provider: https://www.hel.fi/en/decision-making/information-on-helsinki/maps-and-geospatial-data/helsinki-3d . The AuthentiCity record identifies this specific upstream source and licence.
* Copyright OpenStreetMap contributors. Source extract: finland-260704.osm.pbf, 4 July 2026, as identified by AuthentiCity. ODbL 1.0: https://opendatacommons.org/licenses/odbl/1-0/ . Attribution information: https://www.openstreetmap.org/copyright .

Challenge adaptation: the supplied SQLite file is a projection of the Helsinki graph, not the complete upstream Neo4j dump or a current city census. It retains all Building and OSM-feature attributes in the stated projection. Geometry branches are retained for the 48 buildings selected by the documented question-independent hash rule. Consult the supplied projection description for exact coverage and coordinate conventions.

Retain these source notices and licence links when redistributing the database or a derivative database. Keep the upstream licences separate from the licence of independently supplied challenge code. A blanket CC BY or permissive software label does not replace the fused graph's ODbL terms.
