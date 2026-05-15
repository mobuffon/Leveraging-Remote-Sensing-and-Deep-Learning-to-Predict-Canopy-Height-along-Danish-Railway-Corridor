# Analysis 34 — Land-cover narrative scaffold

The thesis exploration document deliberately leaves the Copernicus CLC land-
cover analysis as a scaffold rather than a finished figure. The qualitative
narrative — "Vendsysselbanen passes through coastal forest, Østjyske through
agricultural patchwork" — is repeated elsewhere in the project but a quantitative
confirmation needs a Copernicus CLC raster (or HRL Forest layer) intersected
with the 100 m corridor buffer per line.

This analysis produces the comparison-table scaffold and identifies the exact
data product to fetch. The corridor pipeline does *not* currently fetch this
layer, so the result is left as a sketch.

| Layer                         | Provider     | Native resolution | Coverage     | License        |
|-------------------------------|--------------|-------------------|--------------|----------------|
| Copernicus CLC 2018           | EEA          | 100 m / vector    | EEA-39       | Open           |
| Copernicus HRL Forest 2018    | EEA          | 10 m              | EEA-39       | Open           |
| Basemap04 (GeoDanmark)        | SDFE         | vector            | Denmark      | Open (DAGI)    |
| HRL Imperviousness 2018       | EEA          | 10 m              | EEA-39       | Open           |

Analysis steps for the future implementation (out of scope for this thesis
iteration but documented for replicability):

1. Buffer the per-line track LineString by 100 m in EPSG:25832.
2. Zonal-statistics the chosen CLC/HRL Forest raster within each buffer.
3. Report % forest, % agricultural, % artificial per line.
4. Stratify by 1 km along-track to surface clusters of forest.
