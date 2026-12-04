"""Integer codes for solver outcomes and phase identities.

Status zero denotes success. The remaining statuses identify invalid roots,
stability or split failures, and non-finite properties. Active phases are
labelled 0 for gas and 1 for oil, with -1 used for inactive slots.
"""

OK, INVALID_ROOT, STABILITY_LIMIT, FLASH_LIMIT, NONFINITE_PROPERTY = range(5)
GAS, OIL = 0, 1
