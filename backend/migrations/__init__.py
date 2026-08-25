"""Ordered database migrations."""

from .v001_initial import upgrade as upgrade_v001

MIGRATIONS = ((1, upgrade_v001),)
