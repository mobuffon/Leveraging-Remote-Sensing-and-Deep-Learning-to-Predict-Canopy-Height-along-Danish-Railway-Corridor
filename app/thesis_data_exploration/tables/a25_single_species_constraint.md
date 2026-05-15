# Analysis 25 — Single-species constraint (input-side note)

All STORMFALD_PARAMS constants used in the per-cell physics are Norway-spruce-
specific:

| Parameter            | Value          | Source                                |
|----------------------|----------------|---------------------------------------|
| Modulus of Rupture   | 40 MPa         | ForestGALES Norway-spruce lower bound |
| Stem form factor     | 0.42           | Magnussen 1983 (Norway spruce)        |
| Stem density         | 700 kg/m³      | Green-wood density, Norway spruce     |
| Allometric (a, b)    | (0.528, 1.268) | Mikkelsen Table 3.1 — *Norway spruce* |
| C_reg lookup         | per-soil×drainage | Nicoll & Gardiner 2003 / Hale 2015 — Norway spruce |

The corridor contains a mixed-species canopy but no per-cell species layer is
currently fed into the pipeline. Mikkelsen 2007 explicitly restricted his test
to monoculture Norway spruce (PDF p. 32). Broadleaves typically have higher
modulus of rupture (oak ≈ 95 MPa vs spruce 40 MPa), so per-cell `uh_break` is
likely underestimated on broadleaf-dominated cells by ≈ 50 %. The net direction
of the bias on the corridor depends on the species mix, which is unknown at the
cell level. This is tracked as A4 in `SUMMARY_260510.md` §11.1; the fix path is
to wire TreeSatAI species classification per cell, then fork STORMFALD_PARAMS
and C_REG_NORWAY_SPRUCE into per-species dicts.

This single-species constraint is an *input-side* limitation: the model
parameters are species-conditional, but the species input is missing.
