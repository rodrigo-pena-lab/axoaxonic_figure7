# helpers/plot_utils/__init__.py
"""
Plot utilities for FlyBrian simulations.
"""

from .spike_raster import (
    plot_spike_raster,
    plot_spike_raster_indep,
    plot_spike_raster_indep_v2,
    plot_spike_raster_enhanced,
)

from .membrane_potentials import (
    plot_membrane_potentials,
    plot_membrane_potentials_indep,
)

from .conductances import (
    plot_conductances,
    plot_conductances_indep,
)

from .external_currents import (
    plot_external_currents,
    plot_external_currents_indep,
)

from .helpers import (
    generate_distinct_colors,
    generate_distinct_visual_styles,
    setup_simulation_figure,
    finalize_simulation_figure,
    combine_plots,
    get_variable_positions,
    get_variable_labels,
    _prepare_indep_plot,
    _prepare_indep_plot_with_colors,
    _copy_axis_content,
    _matplotlib_font_context,
)

__all__ = [
    'plot_spike_raster',
    'plot_spike_raster_indep',
    'plot_spike_raster_indep_v2',
    'plot_spike_raster_enhanced',
    'plot_membrane_potentials',
    'plot_membrane_potentials_indep',
    'plot_conductances',
    'plot_conductances_indep',
    'plot_external_currents',
    'plot_external_currents_indep',
    'generate_distinct_colors',
    'generate_distinct_visual_styles',
    'setup_simulation_figure',
    'finalize_simulation_figure',
    'combine_plots',
    'get_variable_positions',
    'get_variable_labels',
]

__version__ = '1.0.0'

