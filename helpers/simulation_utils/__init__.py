# helpers/simulation_utils/__init__.py
"""
Simulation utilities for running Brian2 neural network simulations.
"""

from .inputs import (
    create_controlled_input_indices,
    create_controlled_inputs,
    create_selective_background_drive,
    create_external_current_controller,
    setup_controlled_simulation,
    dispose_controlled_inputs,
)

from .execution import (
    execute_simulation,
    collect_ensure_ids,
)

from .helpers import (
    _g_var_from_syn,
    map_synapses_to_exc_inh,
)

from .builders import (
    build_network,
    build_vnc_network,
)

__all__ = [
    'create_controlled_input_indices',
    'create_controlled_inputs',
    'create_selective_background_drive',
    'create_external_current_controller',
    'setup_controlled_simulation',
    'dispose_controlled_inputs',
    'execute_simulation',
    'collect_ensure_ids',
    '_g_var_from_syn',
    'map_synapses_to_exc_inh',
    'build_network',
    'build_vnc_network',
]

__version__ = '1.0.0'

