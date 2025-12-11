# helpers/plot_utils/helpers.py
from contextlib import contextmanager
import matplotlib.pyplot as plt
import numpy as np
import brian2 as b2
from program_constants import TEXT_SCALE

def _prepare_indep_plot_with_colors(runtime, state_mon, idx2id, neuron_names,
                                   positions=None, ensure_ids=None,
                                   max_neurons=None, manual_colors=None):
    """
    Enhanced utility for the *_indep helpers with manual color support.
    """
    if positions is None:
        positions = get_variable_positions(ensure_ids, idx2id, state_mon)[:max_neurons]
    
    labels = get_variable_labels(positions, idx2id, state_mon, neuron_names)
    
    colours = []
    recorded = list(state_mon.record)
    
    auto_colors = generate_distinct_colors(len(positions))
    auto_color_index = 0
    
    for i, pos in enumerate(positions):
        idx = recorded[pos]
        neuron_id = idx2id.get(idx) if idx2id else None
        
        if manual_colors and neuron_id in manual_colors:
            colours.append(manual_colors[neuron_id])
        else:
            colours.append(auto_colors[auto_color_index])
            auto_color_index += 1
    
    return positions, colours, labels


def _prepare_indep_plot(runtime, state_mon, idx2id, neuron_names,
                        positions=None, ensure_ids=None,
                        max_neurons=None):
    """
    Utility for the *_indep helpers.
    """
    if positions is None:
        positions = get_variable_positions(ensure_ids, idx2id, state_mon)[:max_neurons]
    colours = generate_distinct_colors(len(positions))
    labels  = get_variable_labels(positions, idx2id, state_mon, neuron_names)
    return positions, colours, labels


def generate_distinct_visual_styles(n_styles):
    """
    Generate n distinct visual styles using color + marker + size combinations.
    """
    base_colors = [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
        '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
        '#ff9896', '#c5b0d5',
    ]
    
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h', 'H', '+', 'x']
    
    sizes = [30, 50, 80]
    
    styles = []
    
    for i in range(n_styles):
        color_idx = i % len(base_colors)
        marker_idx = (i // len(base_colors)) % len(markers)
        size_idx = (i // (len(base_colors) * len(markers))) % len(sizes)
        
        styles.append({
            'color': base_colors[color_idx],
            'marker': markers[marker_idx], 
            'size': sizes[size_idx]
        })
    
    return styles

def generate_distinct_colors(n_colors):
    """
    Generate n distinct colors for visualization.
    """
    if n_colors <= 10:
        colors = plt.cm.tab10(np.linspace(0, 1, n_colors))
    elif n_colors <= 20:
        colors = plt.cm.tab20(np.linspace(0, 1, n_colors))
    else:
        colors = []
        colors.extend(plt.cm.tab10(np.linspace(0, 1, 10)))
        if n_colors > 10:
            colors.extend(plt.cm.Set3(np.linspace(0, 1, min(10, n_colors - 10))))
        if n_colors > 20:
            remaining = n_colors - 20
            hsv_colors = plt.cm.hsv(np.linspace(0, 0.9, remaining))
            colors.extend(hsv_colors)
        colors = colors[:n_colors]
    
    return colors

@contextmanager
def _matplotlib_font_context():
    """Context manager for matplotlib font scaling."""
    def get_font_size(param_value):
        if isinstance(param_value, (int, float)):
            return param_value
        size_map = {
            'xx-small': 5, 'x-small': 6, 'small': 8, 'medium': 10,
            'large': 12, 'x-large': 14, 'xx-large': 16,
            'smaller': 8, 'larger': 12
        }
        return size_map.get(param_value, 10)
    
    original_params = {
        'font.size': get_font_size(plt.rcParams['font.size']),
        'axes.titlesize': get_font_size(plt.rcParams['axes.titlesize']),
        'axes.labelsize': get_font_size(plt.rcParams['axes.labelsize']),
        'xtick.labelsize': get_font_size(plt.rcParams['xtick.labelsize']),
        'ytick.labelsize': get_font_size(plt.rcParams['ytick.labelsize']),
        'legend.fontsize': get_font_size(plt.rcParams['legend.fontsize']),
    }
    
    scaled_params = {k: v * TEXT_SCALE for k, v in original_params.items()}
    plt.rcParams.update(scaled_params)
    
    try:
        yield
    finally:
        plt.rcParams.update(original_params)

def _copy_axis_content(source_ax, target_ax):
    """
    Lightweight clone of *source_ax* into *target_ax*.
    """
    import matplotlib.lines   as mlines
    import matplotlib.patches as mpatches

    for ln in source_ax.get_lines():
        xdata = ln.get_xdata()
        ydata = ln.get_ydata()
        
        if len(ydata) == 2 and ydata[0] == ydata[1] and len(xdata) == 2:
            target_ax.axhline(
                y=ydata[0],
                color=ln.get_color(),
                linestyle=ln.get_linestyle(),
                linewidth=ln.get_linewidth(),
                alpha=ln.get_alpha(),
                label=ln.get_label()
            )
        elif len(xdata) == 2 and xdata[0] == xdata[1] and len(ydata) == 2:
            target_ax.axvline(
                x=xdata[0],
                color=ln.get_color(),
                linestyle=ln.get_linestyle(),
                linewidth=ln.get_linewidth(),
                alpha=ln.get_alpha(),
                label=ln.get_label()
            )
        else:
            target_ax.add_line(
                mlines.Line2D(
                    xdata, ydata,
                    color     = ln.get_color(),
                    linestyle = ln.get_linestyle(),
                    linewidth = ln.get_linewidth(),
                    alpha     = ln.get_alpha(),
                    marker    = ln.get_marker(),
                    markersize= ln.get_markersize(),
                    label     = ln.get_label(),
                )
            )

    for coll in source_ax.collections:
        if not hasattr(coll, "get_offsets"):
            continue
        offs = coll.get_offsets()
        if len(offs):
            target_ax.scatter(
                offs[:, 0], offs[:, 1],
                s      = coll.get_sizes(),
                c      = coll.get_facecolors(),
                alpha  = coll.get_alpha(),
                marker = coll.get_paths()[0] if coll.get_paths() else "o",
            )

    target_ax.set(
        xlabel = source_ax.get_xlabel(),
        ylabel = source_ax.get_ylabel(),
        title  = source_ax.get_title(),
        xlim   = source_ax.get_xlim(),
        ylim   = source_ax.get_ylim(),
    )

    if any(gl.get_visible()
           for gl in (source_ax.xaxis.get_gridlines()
                      + source_ax.yaxis.get_gridlines())):
        target_ax.grid(True, alpha=0.3)

    src_leg = source_ax.get_legend()
    if not src_leg:
        return

    handles, labels = target_ax.get_legend_handles_labels()

    for h_src, lbl in zip(
        src_leg.get_patches() + src_leg.get_lines(),
        [t.get_text() for t in src_leg.get_texts()],
    ):
        if (not lbl) or lbl.startswith('_') or lbl in labels:
            continue

        if isinstance(h_src, mpatches.Patch):
            h_new = mpatches.Patch(
                facecolor=h_src.get_facecolor(),
                edgecolor=h_src.get_edgecolor(),
                alpha     =h_src.get_alpha(),
                label     =lbl,
            )
        else:
            h_new = mlines.Line2D(
                [0], [0],
                color         =getattr(h_src, "get_color",   lambda: "k")(),
                linestyle     =getattr(h_src, "get_linestyle", lambda: "-")(),
                linewidth     =getattr(h_src, "get_linewidth", lambda: 2)(),
                marker        =getattr(h_src, "get_marker",  lambda: "")(),
                markersize    =getattr(h_src, "get_markersize", lambda: 6)(),
                markerfacecolor=getattr(h_src, "get_markerfacecolor", lambda: "k")(),
                markeredgecolor=getattr(h_src, "get_markeredgecolor", lambda: "k")(),
                markeredgewidth=getattr(h_src, "get_markeredgewidth", lambda: 1.0)(),
                alpha         =getattr(h_src, "get_alpha", lambda: 1.0)(),
                label         =lbl,
            )
        handles.append(h_new)
        labels.append(lbl)

    if handles:
        try:
            loc = src_leg._get_loc()
        except AttributeError:
            loc = "best"
        target_ax.legend(handles=handles, labels=labels,
                         loc=loc,
                         fontsize="small")

def setup_simulation_figure(n_panels=3, figsize=(12, 10)):
    """Create a figure with the specified number of panels for simulation plots."""
    from matplotlib.gridspec import GridSpec
    
    fig = plt.figure(figsize=figsize)
    RASTER_WIDTH_SCALE = 1.0
    
    if n_panels >= 2 and RASTER_WIDTH_SCALE != 1.0:
        gs = GridSpec(n_panels, 2, figure=fig, 
                     width_ratios=[RASTER_WIDTH_SCALE, 1.0-RASTER_WIDTH_SCALE],
                     height_ratios=[1]*n_panels, hspace=0.3, wspace=0.1)
        
        axes = [fig.add_subplot(gs[0, 0])]
        
        for i in range(1, n_panels):
            axes.append(fig.add_subplot(gs[i, :]))
    else:
        gs = GridSpec(n_panels, 1, figure=fig, hspace=0.3)
        axes = [fig.add_subplot(gs[i]) for i in range(n_panels)]
    
    return fig, axes

def finalize_simulation_figure(fig, axes, runtime):
    """Apply finishing touches to the simulation figure."""
    for ax in axes:
        ax.set_xlim(0, runtime/b2.ms)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def get_variable_positions(ensure_ids, idx2id, state_mon):
    recorded = list(state_mon.record)
    ensure_positions = []
    if ensure_ids and idx2id is not None:
        wanted = set(ensure_ids)
        for pos, idx in enumerate(recorded):
            if idx2id.get(idx) in wanted:
                ensure_positions.append(pos)
    remaining = [pos for pos in range(len(recorded)) if pos not in ensure_positions]
    ordered_positions = ensure_positions + remaining
    return ordered_positions

def get_variable_labels(positions, idx2id, state_mon, neuron_names=None):
    neuron_labels = []
    recorded = list(state_mon.record)
    for pos in positions:
        idx = recorded[pos]
        if idx2id is not None:
            nid = idx2id.get(idx, f"idx_{idx}")
            if neuron_names and nid in neuron_names:
                print(f"nid: {nid}")
                neuron_labels.append(f"{neuron_names[nid]} (ID: {nid})")
            else:
                neuron_labels.append(f"ID: {nid}")
        else:
            print(f"idx: {idx}")
            neuron_labels.append(f"Neuron {idx}")
    return neuron_labels

def combine_plots(*figures, figsize=None, titles=None):
    """
    Combine multiple individual figures into a single multi-panel figure.
    """
    n_plots = len(figures)
    if n_plots == 0:
        raise ValueError("At least one figure must be provided")
    
    with _matplotlib_font_context():
        if figsize is None:
            figsize = (12, 10) if n_plots >= 3 else (12, 6)
        
        combined_fig, combined_axes = setup_simulation_figure(n_plots, figsize=figsize)
        
        for i, (source_fig, target_ax) in enumerate(zip(figures, combined_axes)):
            source_ax = source_fig.axes[0]
            
            _copy_axis_content(source_ax, target_ax)
            
            if titles and i < len(titles):
                target_ax.set_title(titles[i])
                
        plt.tight_layout()
    
    for fig in figures:
        plt.close(fig)
        
    return combined_fig

