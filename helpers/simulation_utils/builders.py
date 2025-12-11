# helpers/simulation_utils/builders.py
from typing import Dict, List, Tuple
import brian2 as b2
import pandas as pd
import numpy as np
from .helpers import validate_df_against_model
from ..df_utils import create_neuron_mapping, aggregate_duplicates
from fbConfig import flybrian_neuron_profiles
from neuron_models import create_neuron_group, get_neuron_model

def build_network(
    df: pd.DataFrame,
    params: dict = None,
    *,
    sample: int | None = None,
    ensure_ids: List[int] | None = None,
    nt_filter: List[str] | None = None,
) -> Tuple[b2.NeuronGroup, List[b2.Synapses], Dict[int, int], Dict[int, int]]:
    """
    Generic replacement for *build_vnc_network*.
    Creates *one* Synapses object per neurotransmitter that occurs in *df*.
    """
    if params is None:
        params = flybrian_neuron_profiles["new_churgin_projection_neuron"]
        
    # Optional sampling
    if sample is not None and sample < df["preId"].nunique():
        all_ids = pd.unique(pd.concat([df["preId"], df["postId"]]))
        
        if ensure_ids:
            available_ensure_ids = [nid for nid in ensure_ids if nid in all_ids]
            if available_ensure_ids:
                print(f"Ensuring {len(available_ensure_ids)} specific IDs are included in sample")
                remaining_sample = sample - len(available_ensure_ids)
                if remaining_sample > 0:
                    other_ids = [nid for nid in all_ids if nid not in available_ensure_ids]
                    if len(other_ids) > remaining_sample:
                        random_ids = pd.Series(other_ids).sample(n=remaining_sample, random_state=0).tolist()
                        keep_ids = available_ensure_ids + random_ids
                    else:
                        keep_ids = available_ensure_ids + other_ids
                else:
                    keep_ids = available_ensure_ids
            else:
                print("\033[91mWarning: None of the specified ensure_ids were found in the dataset\033[0m")
                keep_ids = pd.unique(
                    pd.concat([df["preId"], df["postId"]]).sample(n=sample, random_state=0)
                ).tolist()
        else:
            keep_ids = pd.unique(
                pd.concat([df["preId"], df["postId"]]).sample(n=sample, random_state=0)
            ).tolist()
        
        print("DF length before sampling: ", len(df))
        df = df[df["preId"].isin(keep_ids) & df["postId"].isin(keep_ids)].copy()
        print("DF length after sampling: ", len(df))

    # Mappings & neurons
    id2idx, idx2id = create_neuron_mapping(df)
    N = len(id2idx)

    model_type = params.get("model_type", "vnc_ac_gab_glu")
    print("Model type used: ", model_type)

    neurons = create_neuron_group(N, **params)

    if model_type == "hodgkin_huxley":
        print("HH neurons don't have a V_reset property, skipping initialization")
    else:
        initial_voltage = params.get("initial_voltage", "V_reset")
        neurons.v = initial_voltage

    # Aggregate, normalise & filter NTs
    agg = aggregate_duplicates(df)
    agg = agg.dropna(subset=["preNt"]).copy()
    agg["preNt"] = agg["preNt"].str.lower().str.strip()

    # Setting all neurons to have same tau_m
    try:
        idx_10000 = id2idx[10000]
        print(f"idx_10000: {idx_10000}")
    except KeyError:
        print(f"10000 not in id2idx")
        idx_10000 = None

    R_m = params.get('R_m')
    C_m = params.get('C_m')

    if R_m is not None and C_m is not None:
        neurons.tau_m = R_m * C_m
        print(f"Set tau_m = R_m * C_m = {R_m} * {C_m}")
    else:
        print(f"R_m or C_m not in params - R_m: {R_m}, C_m: {C_m}")

    # Check if all neuron IDs in aggregated_df are in our mapping
    all_pre_ids = set(agg['preId'].unique())
    all_post_ids = set(agg['postId'].unique())
    all_agg_ids = all_pre_ids | all_post_ids
    mapped_ids = set(id2idx.keys())

    missing_ids = all_agg_ids - mapped_ids
    if missing_ids:
        print(f"\033[91mERROR Found {len(missing_ids)} neuron IDs in aggregated data that are not in the mapping: {list(missing_ids)[:10]}... \033[0m")
        print(f"Total neuron IDs in aggregated data: {len(all_agg_ids)}")
        print(f"Total neuron IDs in mapping: {len(mapped_ids)}")

        agg = agg[
            agg['preId'].isin(mapped_ids) & 
            agg['postId'].isin(mapped_ids)
        ].copy()
        print(f"Connections after removing missing IDs: {len(agg)}")

    unique_nts = sorted(agg["preNt"].unique())
    print(f"Building synapses for NTs: {unique_nts}")

    # Validate against the neuron model
    validate_df_against_model(
        get_neuron_model(params.get("model_type", "vnc_ac_gab_glu")), unique_nts
    )

    # Build one Synapses object per NT
    synapses: List[b2.Synapses] = []

    for nt in unique_nts:
        sub   = agg[agg["preNt"] == nt]
        pre_i = sub["preId"].map(id2idx).to_numpy(dtype=int)
        post_i= sub["postId"].map(id2idx).to_numpy(dtype=int)
        w     = sub["weight"].to_numpy(dtype=float)

        abbr = nt[:3]
        on_pre_str = f"g_{abbr} += w"
        syn = b2.Synapses(
            neurons, neurons,
            model="w : siemens",
            on_pre=on_pre_str
        )
        syn.connect(i=pre_i, j=post_i)

        syn.w = (w * params[f"J_{abbr}"] / b2.nS) * b2.nS
        syn.add_attribute("nt_type")
        syn.add_attribute("g_name")
        syn.nt_type = nt
        syn.g_name = f"g_{abbr}"
        synapses.append(syn)

    return neurons, synapses, id2idx, idx2id


def build_vnc_network(
    df: pd.DataFrame,
    params: dict = None,
    *,
    sample: int | None = None,
    ensure_ids: List[int] = None,
) -> Tuple[b2.NeuronGroup, b2.Synapses, b2.Synapses, b2.Synapses, Dict[int, int], Dict[int, int]]:
    """
    Convert the connectivity DataFrame into Brian2 objects with separate AC, GABA, and GLU synapses.
    """
    if params is None:
        params = flybrian_neuron_profiles["churgin_projection_neuron"]
        
    if sample is not None and sample < df["preId"].nunique():
        all_ids = pd.unique(pd.concat([df["preId"], df["postId"]]))
        
        if ensure_ids:
            available_ensure_ids = [nid for nid in ensure_ids if nid in all_ids]
            if available_ensure_ids:
                print(f"Ensuring {len(available_ensure_ids)} specific IDs are included in sample")
                remaining_sample = sample - len(available_ensure_ids)
                if remaining_sample > 0:
                    other_ids = [nid for nid in all_ids if nid not in available_ensure_ids]
                    if len(other_ids) > remaining_sample:
                        random_ids = pd.Series(other_ids).sample(n=remaining_sample, random_state=0).tolist()
                        keep_ids = available_ensure_ids + random_ids
                    else:
                        keep_ids = available_ensure_ids + other_ids
                else:
                    keep_ids = available_ensure_ids
            else:
                print("\033[91mWarning: None of the specified ensure_ids were found in the dataset\033[0m")
                keep_ids = pd.unique(
                    pd.concat([df["preId"], df["postId"]]).sample(n=sample, random_state=0)
                )
        else:
            keep_ids = pd.unique(
                pd.concat([df["preId"], df["postId"]]).sample(n=sample, random_state=0)
            )
        
        print("DF length before sampling: ", len(df))
        df = df[df["preId"].isin(keep_ids) & df["postId"].isin(keep_ids)].copy()
        print("DF length after sampling: ", len(df))

    id2idx, idx2id = create_neuron_mapping(df)
    print("Length of idx2id mapping: ", len(idx2id))
    print("Length of id2idx mapping: ", len(id2idx))
    N = len(id2idx)

    ng_params = {
        "V_th": params["V_th"],
        "V_reset": params["V_reset"],
        "C_m": params["C_m"],
        "tau_m": params["tau_m"],
        "t_ref": params["t_ref"],
        "V_rest": params["V_rest"],
        "E_e_ac": params["E_e_ac"],
        "E_i_gab": params["E_i_gab"],
        "E_i_glu": params["E_i_glu"],
        "tau_d_e_ac": params["tau_d_e_ac"],
        "tau_d_i_gab": params["tau_d_i_gab"],
        "tau_d_i_glu": params["tau_d_i_glu"],
    }
    neurons = create_neuron_group(N, "vnc_ac_gab_glu", **ng_params)
    neurons.v = "V_reset + rand() * (V_th - V_reset)"

    aggregated_df = aggregate_duplicates(df)
    
    print(f"Total connections before NT filtering: {len(aggregated_df)}")
    aggregated_df = aggregated_df.dropna(subset=['preNt']).copy()
    print(f"Total connections after NT filtering: {len(aggregated_df)}")

    all_pre_ids = set(aggregated_df['preId'].unique())
    all_post_ids = set(aggregated_df['postId'].unique())
    all_agg_ids = all_pre_ids | all_post_ids
    mapped_ids = set(id2idx.keys())

    missing_ids = all_agg_ids - mapped_ids
    if missing_ids:
        print(f"\033[91mERROR Found {len(missing_ids)} neuron IDs in aggregated data that are not in the mapping: {list(missing_ids)[:10]}... \033[0m")
        print(f"Total neuron IDs in aggregated data: {len(all_agg_ids)}")
        print(f"Total neuron IDs in mapping: {len(mapped_ids)}")

        aggregated_df = aggregated_df[
            aggregated_df['preId'].isin(mapped_ids) & 
            aggregated_df['postId'].isin(mapped_ids)
        ].copy()
        print(f"Connections after removing missing IDs: {len(aggregated_df)}")

    if 'preNt' in aggregated_df.columns:
        aggregated_df['preNt_normalized'] = aggregated_df['preNt'].str.lower().str.strip()
        
        ac_df = aggregated_df[aggregated_df['preNt_normalized'].isin(['acetylcholine', 'ach'])].copy()
        gab_df = aggregated_df[aggregated_df['preNt_normalized'].isin(['gaba'])].copy()
        glu_df = aggregated_df[aggregated_df['preNt_normalized'].isin(['glutamate', 'glu'])].copy()
        
        recognized_nts = set(ac_df['preNt_normalized']) | set(gab_df['preNt_normalized']) | set(glu_df['preNt_normalized'])
        all_nts = set(aggregated_df['preNt_normalized'])
        unrecognized_nts = all_nts - recognized_nts
        
        if unrecognized_nts:
            print(f"Warning: Unrecognized neurotransmitters found: {unrecognized_nts}")
            print("These connections will be excluded from the simulation.")
            
        print(f"Unique neurotransmitters in data: {sorted(all_nts)}")
        
    else:
        raise ValueError("preNt column not found in DataFrame. Cannot proceed without neurotransmitter information.")

    print(f"Acetylcholine connections: {len(ac_df)}")
    print(f"GABA connections: {len(gab_df)}")  
    print(f"Glutamate connections: {len(glu_df)}")
    print(f"Total connections used: {len(ac_df) + len(gab_df) + len(glu_df)}")

    def _prepare_syn_df(sub: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(sub) == 0:
            return np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=float)
        pre_idx = sub["preId"].map(id2idx).to_numpy(dtype=int)
        post_idx = sub["postId"].map(id2idx).to_numpy(dtype=int)
        w = sub["weight"].to_numpy(dtype=float)

        max_valid_idx = len(id2idx) - 1
        invalid_pre = pre_idx[pre_idx > max_valid_idx]
        invalid_post = post_idx[post_idx > max_valid_idx]

        if len(invalid_pre) > 0:
            print(f"\033[91mERROR: Invalid pre-synaptic indices found: {invalid_pre[:5]}... (max valid: {max_valid_idx})\033[0m")

        if len(invalid_post) > 0:
            print(f"\033[91mERROR: Invalid post-synaptic indices found: {invalid_post[:5]}... (max valid: {max_valid_idx})\033[0m")

        return pre_idx, post_idx, w

    pre_ac, post_ac, w_ac = _prepare_syn_df(ac_df)
    pre_gab, post_gab, w_gab = _prepare_syn_df(gab_df)
    pre_glu, post_glu, w_glu = _prepare_syn_df(glu_df)

    ac_weights = w_ac * params["J_e_ac"] / b2.nS
    gab_weights = w_gab * params["J_i_gab"] / b2.nS
    glu_weights = w_glu * params["J_i_glu"] / b2.nS

    ac_syn = b2.Synapses(
        neurons,
        neurons,
        model="w : siemens",
        on_pre="g_e_ac += w",
    )

    gab_syn = b2.Synapses(
        neurons,
        neurons,
        model="w : siemens", 
        on_pre="g_i_gab += w",
    )

    glu_syn = b2.Synapses(
        neurons,
        neurons,
        model="w : siemens",
        on_pre="g_i_glu += w",
    )

    if len(pre_ac) > 0:
        ac_syn.connect(i=pre_ac, j=post_ac)
        ac_syn.w = ac_weights * b2.nS
        ac_syn.add_attribute("nt_type")
        ac_syn.nt_type = "acetylcholine"
        print(f"Connected {len(pre_ac)} acetylcholine synapses")
        
    if len(pre_gab) > 0:
        gab_syn.connect(i=pre_gab, j=post_gab)
        gab_syn.w = gab_weights * b2.nS
        gab_syn.add_attribute("nt_type")
        gab_syn.nt_type = "gaba"
        print(f"Connected {len(pre_gab)} GABA synapses")
        
    if len(pre_glu) > 0:
        glu_syn.connect(i=pre_glu, j=post_glu)
        glu_syn.w = glu_weights * b2.nS
        glu_syn.add_attribute("nt_type")
        glu_syn.nt_type = "glutamate"
        print(f"Connected {len(pre_glu)} glutamate synapses")

    return neurons, ac_syn, gab_syn, glu_syn, id2idx, idx2id

