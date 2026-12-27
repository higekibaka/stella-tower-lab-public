"""Shared 4,960-structure catalogue; construct R2-native Preset objects."""
from functools import lru_cache
from stella.preset_catalogue import CATALOGUE_SIZE, catalogue_id, catalogue_structures, structure_pools


@lru_cache(maxsize=1)
def catalogue_presets():
    from .presets import Preset
    return tuple(Preset(f'C{i:04d}', structure_pools(s), 'catalogue4960')
                 for i,s in enumerate(catalogue_structures()))
