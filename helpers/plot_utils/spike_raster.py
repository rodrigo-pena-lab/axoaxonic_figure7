# helpers/plot_utils/spike_raster.py
from program_constants import MAX_NEURONS
from .helpers import (
    setup_simulation_figure,
    finalize_simulation_figure,
    _prepare_indep_plot_with_colors,
    generate_distinct_colors,
    generate_distinct_visual_styles,
    _prepare_indep_plot
)
import brian2 as b2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

DEFAULT_DOT_COLOR = 'gray'

def plot_spike_raster_enhanced(
        ax,
        spike_mon,
        title="Spike raster",
        *,
        neuron_styles=None,
        positions=None,
        neuron_labels=None,
        max_neurons=MAX_NEURONS,
        state_mon=None,
        y_axis_mode="adaptive",
        y_axis_range=None,
        show_legend=True
    ):
    """
    Enhanced spike raster with multi-dimensional visual encoding.
    """
    style_lookup = {}
    if neuron_styles is not None and positions is not None and state_mon is not None:
        recorded = list(state_mon.record)
        limit = min(len(neuron_styles), len(positions))
        style_lookup = {recorded[pos]: neuron_styles[i] for i, pos in enumerate(positions[:limit])}

    unique_indices = np.unique(spike_mon.i)
    for n_idx in unique_indices:
        t_mask = spike_mon.i == n_idx
        times = spike_mon.t[t_mask] / b2.ms
        
        if int(n_idx) in style_lookup:
            style = style_lookup[int(n_idx)]
            color = style['color']
            marker = style['marker']
            size = style['size']
        else:
            color = DEFAULT_DOT_COLOR
            marker = 'o'
            size = 3
        
        if y_axis_range is not None:
            highlight_neurons = set(y_axis_range)
            if int(n_idx) in highlight_neurons:
                size = max(size, 50)
        
        ax.scatter(times, np.full_like(times, n_idx), 
                  s=size, color=color, marker=marker, alpha=0.8)

    PADDING_SIZE = 500
    if y_axis_mode == "adaptive":
        if len(unique_indices) > 0:
            y_min = int(np.min(unique_indices))
            y_max = int(np.max(unique_indices))
            ax.set_ylim(y_min - PADDING_SIZE, y_max + PADDING_SIZE)
        
    elif y_axis_mode == "manual":
        if y_axis_range is not None:
            if isinstance(y_axis_range, (list, np.ndarray)):
                y_min = int(np.min(y_axis_range))
                y_max = int(np.max(y_axis_range))
                ax.set_ylim(y_min - PADDING_SIZE, y_max + PADDING_SIZE)
            elif isinstance(y_axis_range, tuple) and len(y_axis_range) == 2:
                ax.set_ylim(y_axis_range[0], y_axis_range[1])
        
    elif y_axis_mode == "full":
        if y_axis_range is not None and isinstance(y_axis_range, tuple):
            ax.set_ylim(y_axis_range[0], y_axis_range[1])
        elif state_mon is not None:
            recorded = list(state_mon.record)
            if len(recorded) > 0:
                y_min = int(np.min(recorded))
                y_max = int(np.max(recorded))
                ax.set_ylim(y_min - PADDING_SIZE, y_max + PADDING_SIZE)
        else:
            if len(unique_indices) > 0:
                y_min = int(np.min(unique_indices))
                y_max = int(np.max(unique_indices))
                ax.set_ylim(y_min - PADDING_SIZE, y_max + PADDING_SIZE)

    if neuron_labels and show_legend and positions and state_mon is not None:
        recorded = list(state_mon.record)
        legend_elems = []
        
        for i, pos in enumerate(positions[:len(neuron_labels)]):
            if i < len(neuron_styles):
                style = neuron_styles[i]
                legend_elem = plt.Line2D([0], [0], marker=style['marker'], color='w', 
                                       markerfacecolor=style['color'], markersize=8,
                                       label=neuron_labels[i], linestyle='None')
            else:
                legend_elem = mpatches.Patch(color=DEFAULT_DOT_COLOR, label=neuron_labels[i])
            legend_elems.append(legend_elem)
        
        num_items = len(legend_elems)
        if num_items <= 10:
            ncol = 1
        elif num_items <= 20:
            ncol = 2
        elif num_items <= 30:
            ncol = 3
        else:
            ncol = 4
        ax.legend(handles=legend_elems, bbox_to_anchor=(1.025, 1.12), 
                 loc="upper right", fontsize="small", ncol=ncol)

    ax.set_ylabel("Neuron index")
    ax.set_title(title)
    return ax

def plot_spike_raster_indep_v2(
    spike_mon, state_mon, runtime, *,
    idx2id=None, neuron_names=None,
    highlight_neuron_ids=None,
    show_neuron_ids=None,
    max_neurons=None,
    y_axis_mode="adaptive", 
    title="Spike raster",
    manual_colors=None,
    use_enhanced_styles=True,
    show_legend=True,
    **kwargs,
):
    """
    Enhanced spike raster plotting with multi-dimensional visual encoding.
    """
    recorded = list(state_mon.record)
    
    id2idx = {}
    if idx2id:
        id2idx = {nid: idx for idx, nid in idx2id.items()}
    
    if highlight_neuron_ids is not None:
        print(f"Number of neurons to highlight: {len(highlight_neuron_ids)}")
        highlight_indices = [id2idx[nid] for nid in highlight_neuron_ids if nid in id2idx]
        
        highlight_positions = []
        for idx in highlight_indices:
            if idx in recorded:
                highlight_positions.append(recorded.index(idx))
        
        if y_axis_mode == "full":
            y_axis_range = highlight_indices
        elif y_axis_mode == "manual":
            y_axis_range = highlight_indices
        else:
            y_axis_range = None
            
        positions = highlight_positions
        
        if use_enhanced_styles and len(positions) > 12:
            print(f"Using enhanced visual styles for {len(positions)} neurons")
            visual_styles = generate_distinct_visual_styles(len(positions))
            
            if manual_colors:
                for i, pos in enumerate(positions):
                    idx = recorded[pos]
                    neuron_id = idx2id.get(idx) if idx2id else None
                    if neuron_id in manual_colors:
                        visual_styles[i]['color'] = manual_colors[neuron_id]
            
            neuron_styles = visual_styles
            colours = None
        else:
            print(f"Using traditional color-only mode for {len(positions)} neurons")
            colours = []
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
            
            neuron_styles = None
        
        labels = []
        for pos in positions:
            idx = recorded[pos]
            nid = idx2id.get(idx, f"idx_{idx}") if idx2id else f"idx_{idx}"
            if neuron_names and nid in neuron_names:
                labels.append(f"{neuron_names[nid]} (ID: {nid})")
            else:
                labels.append(f"ID: {nid}")
                
    else:
        positions, colours, labels = _prepare_indep_plot_with_colors(
            runtime, state_mon, idx2id, neuron_names,
            None, None, max_neurons, manual_colors
        )
        y_axis_range = None
        neuron_styles = None

    fig, axes = setup_simulation_figure(1, figsize=(12, 40))
    ax = axes[0]
    
    if use_enhanced_styles and neuron_styles is not None:
        plot_spike_raster_enhanced(
            ax, spike_mon,
            title=title,
            neuron_styles=neuron_styles,
            positions=positions,
            neuron_labels=labels,
            state_mon=state_mon,
            y_axis_mode=y_axis_mode,
            y_axis_range=y_axis_range,
            show_legend=show_legend,
            **kwargs,
        )
    else:
        plot_spike_raster(
            ax, spike_mon,
            title=title,
            neuron_colors=colours,
            positions=positions,
            neuron_labels=labels,
            state_mon=state_mon,
            y_axis_mode=y_axis_mode,
            y_axis_range=y_axis_range,
            show_legend=show_legend,
            **kwargs,
        )
    
    finalize_simulation_figure(fig, axes, runtime)
    return fig

def plot_spike_raster_indep(
    spike_mon, state_mon, runtime, *,
    idx2id=None, neuron_names=None,
    positions=None, ensure_ids=None,
    max_neurons=None,
    y_axis_mode="adaptive", y_axis_range=None,
    **kwargs,
):
    """One-shot spike raster (single panel)."""
    positions, colours, labels = _prepare_indep_plot(
        runtime, state_mon, idx2id, neuron_names,
        positions, ensure_ids, max_neurons
    )

    fig, axes = setup_simulation_figure(1)
    ax = axes[0]
    plot_spike_raster(
        ax, spike_mon,
        neuron_colors=colours,
        positions=positions,
        neuron_labels=labels,
        state_mon=state_mon,
        y_axis_mode=y_axis_mode,
        y_axis_range=y_axis_range,
        **kwargs,
    )
    finalize_simulation_figure(fig, axes, runtime)
    return fig

def plot_spike_raster(
        ax,
        spike_mon,
        title="Spike raster",
        *,
        neuron_colors=None,
        positions=None,
        neuron_labels=None,
        max_neurons=MAX_NEURONS,
        state_mon=None,
        y_axis_mode="adaptive",
        y_axis_range=None,
        show_legend=True
    ):
    """
    Draw a spike raster with flexible y-axis control.
    """
    colour_lookup = {}
    if neuron_colors is not None and positions is not None and state_mon is not None:
        recorded = list(state_mon.record)
        limit = min(len(neuron_colors), len(positions))
        colour_lookup = {recorded[pos]: neuron_colors[i] for i, pos in enumerate(positions[:limit])}

    unique_indices = np.unique(spike_mon.i)
    for n_idx in unique_indices:
        t_mask = spike_mon.i == n_idx
        times = spike_mon.t[t_mask] / b2.ms
        colour = colour_lookup.get(int(n_idx), DEFAULT_DOT_COLOR)
        default_marker_size = 3
        marker_size = default_marker_size
        if y_axis_range is not None:
            highlight_neurons = set(y_axis_range)
            marker_size = 50 if int(n_idx) in highlight_neurons else default_marker_size
        
        ax.scatter(times, np.full_like(times, n_idx), 
                  s=marker_size, color=colour, marker='o')

    PADDING_SIZE = 100
    if y_axis_mode == "adaptive":
        print("Adaptively plotting spikes of neurons")
        if len(unique_indices) > 0:
            y_min = int(np.min(unique_indices))
            y_max = int(np.max(unique_indices))
            ax.set_ylim(y_min - 100, y_max + 100)
        
    elif y_axis_mode == "manual":
        print("Manually plotting spikes of neurons")
        print(f"y_axis_range: {y_axis_range}")
        if y_axis_range is not None:
            if isinstance(y_axis_range, (list, np.ndarray)):
                y_min = int(np.min(y_axis_range))
                y_max = int(np.max(y_axis_range))
                ax.set_ylim(y_min - 100, y_max + 100)
            elif isinstance(y_axis_range, tuple) and len(y_axis_range) == 2:
                ax.set_ylim(y_axis_range[0], y_axis_range[1])
        
    elif y_axis_mode == "full":
        print("Full plotting spikes of neurons")
        if y_axis_range is not None and isinstance(y_axis_range, tuple):
            ax.set_ylim(y_axis_range[0], y_axis_range[1])
        elif state_mon is not None:
            recorded = list(state_mon.record)
            if len(recorded) > 0:
                y_min = int(np.min(recorded))
                y_max = int(np.max(recorded))
                ax.set_ylim(y_min - 100, y_max + 100)
        else:
            if len(unique_indices) > 0:
                y_min = int(np.min(unique_indices))
                y_max = int(np.max(unique_indices))
                ax.set_ylim(y_min - 100, y_max + 100)

    if neuron_labels and show_legend and positions and state_mon is not None:
        recorded = list(state_mon.record)
        legend_elems = [
            mpatches.Patch(color=colour_lookup.get(recorded[pos], DEFAULT_DOT_COLOR), label=neuron_labels[i])
            for i, pos in enumerate(positions[:len(neuron_labels)])
        ]
        ax.legend(handles=legend_elems, bbox_to_anchor=(1.13, 1.16), loc="upper right", fontsize="small")
    
    ax.set_ylabel("Neuron index")
    ax.set_title(title)
    return ax

