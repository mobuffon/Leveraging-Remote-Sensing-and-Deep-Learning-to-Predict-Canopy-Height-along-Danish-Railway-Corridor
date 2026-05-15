# Analysis 27 — Stand-count footnote

Mikkelsen 2007 reports both **38 stands** (PDF p. 13, narrative paragraph
introducing the validation set) and **37 stands** (Table 4.1 itself, also used
by `src/corridor/stormfald_validate.py:TABLE_41`).

The discrepancy resolves as:

- Giesegaard: 25 stands listed in Table 4.1.
- Ostrup: 12 stands listed in Table 4.1.
- Total Table 4.1 → 37.

The introductory paragraph on p. 13 names one additional Ostrup damaged stand
that does not appear in Table 4.1 itself — likely dropped during analysis
because of an inconsistent measurement record, but Mikkelsen does not document
the reason. The validation set actually used in his reliability scoring (and
mirrored by the corridor pipeline's `stormfald_validate.py`) is **37 stands**.

For citation purposes this means:
- Use *37 stands* when reporting the calibration set size (Table 4.1).
- Mention *38 stands in the narrative; 37 in Table 4.1* when documenting the
  reference dataset for transparency.
