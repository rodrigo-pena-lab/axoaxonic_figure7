# helpers/df_utils.py
"""
DataFrame utilities for connectivity data manipulation.

This module provides utilities for loading, cleaning, and transforming
connectivity DataFrames. All functions are independent of Brian2 and
visualization code for maximum reusability.
"""
from pathlib import Path
from typing import Sequence, Dict, Tuple, Any
import pandas as pd
import numpy as np

# Constants - use local paths
_ROOT = Path(__file__).resolve().parent.parent  # Figure4_standalone/
_CSV_FILES = [
    _ROOT / "data/unique_pairs_by_id_part1.csv",
    _ROOT / "data/unique_pairs_by_id_part2.csv",
]

# Global neurotransmitter classes
EXC_NTS = {"acetylcholine"}
INH_NTS = {"gaba", "glutamate"}


# ---------------------------------------------------------------------
#  CSV Loading Functions
# ---------------------------------------------------------------------

def load_connectivity(paths: Sequence[Path] | None = None) -> pd.DataFrame:
    """
    Read the two neuPrint CSV dumps and return one concatenated DataFrame.

    Parameters
    ----------
    paths
        Sequence of paths to CSV files. Defaults to the two standard files
        shipped with the repository.

    Returns
    -------
    pandas.DataFrame
        Combined connectivity table.
    """
    if paths is None:
        paths = _CSV_FILES

    dfs = [pd.read_csv(p) for p in paths]
    return pd.concat(dfs, ignore_index=True)


def create_neuron_names_from_instances(df: pd.DataFrame) -> Dict[int, str]:
    """
    Create a mapping from neuron IDs to instance names using only the instance column.
    """
    # Extract unique mappings from pre-synaptic neurons
    pre_neurons = df[["preId", "preInstance"]].rename(
        columns={"preId": "id", "preInstance": "instance"}
    )
    
    # Extract unique mappings from post-synaptic neurons  
    post_neurons = df[["postId", "postInstance"]].rename(
        columns={"postId": "id", "postInstance": "instance"}
    )
    
    # Combine and get unique ID-instance pairs
    all_neurons = (
        pd.concat([pre_neurons, post_neurons], ignore_index=True)
          .dropna(subset=["id", "instance"])
          .drop_duplicates(subset=["id"])
          .reset_index(drop=True)
    )
    
    print(f"Found {len(all_neurons)} neurons with valid instance names")
    
    # Create the mapping dictionary
    neuron_names: Dict[int, str] = {}
    missing_instances = 0
    
    for _, row in all_neurons.iterrows():
        neuron_id = int(row.id)
        instance_name = row.instance
        
        if pd.isna(instance_name) or str(instance_name).lower() in ['nan', 'none', '']:
            neuron_names[neuron_id] = f"ID_{neuron_id}"
            missing_instances += 1
        else:
            neuron_names[neuron_id] = str(instance_name)
    
    if missing_instances > 0:
        print(f"Warning: {missing_instances} neurons had missing instance names, using ID fallback")
    
    return neuron_names


# ---------------------------------------------------------------------
#  DataFrame Processing Functions
# ---------------------------------------------------------------------

def aggregate_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse duplicate rows (same preId-postId-NT) by summing total_weight.
    """
    return (
        df.groupby(["preId", "postId", "preNt"], as_index=False)["total_weight"]
        .sum()
        .rename(columns={"total_weight": "weight"})
    )


def clean_connectivity_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean connectivity DataFrame by removing rows with missing essential data.
    """
    print(f"Connectivity data before cleaning: {len(df)} rows")
    
    cleaned_df = (
        df.dropna(subset=["preId"])           
          .dropna(subset=["preType"])          
          .dropna(subset=["preInstance"])      
          .dropna(subset=["postId"])           
          .dropna(subset=["postType"])         
          .dropna(subset=["postInstance"])     
          .dropna(subset=["preNt"])            
          .dropna(subset=["postNt"])            
          .reset_index(drop=True)              
    )

    try:
        cleaned_df["preId"] = pd.to_numeric(cleaned_df["preId"], errors='coerce').astype('Int64')
        cleaned_df["postId"] = pd.to_numeric(cleaned_df["postId"], errors='coerce').astype('Int64')

        initial_length = len(cleaned_df)
        cleaned_df = cleaned_df.dropna(subset=["preId", "postId"]).copy()
        if len(cleaned_df) < initial_length:
            print(f"Removed {initial_length - len(cleaned_df)} rows due to invalid ID conversion")
    except Exception as e:
        print(f"Warning: Could not convert IDs to integers: {e}")
        print("Proceeding with object dtypes - memory usage may be higher")

    if 'preNt' in cleaned_df.columns:
        unknown_preNt_mask = cleaned_df['preNt'].str.lower().str.strip() == 'unknown'
        unknown_preNt_count = unknown_preNt_mask.sum()
        cleaned_df = cleaned_df[~unknown_preNt_mask].copy()
        if unknown_preNt_count > 0:
            print(f"Removed {unknown_preNt_count} rows with preNt = 'unknown'")
    
    if 'postNt' in cleaned_df.columns:
        unknown_postNt_mask = cleaned_df['postNt'].str.lower().str.strip() == 'unknown'
        unknown_postNt_count = unknown_postNt_mask.sum()
        cleaned_df = cleaned_df[~unknown_postNt_mask].copy()
        if unknown_postNt_count > 0:
            print(f"Removed {unknown_postNt_count} rows with postNt = 'unknown'")
    
    cleaned_df = cleaned_df.reset_index(drop=True)
    
    print(f"Connectivity data after cleaning: {len(cleaned_df)} rows")
    print(f"Removed {len(df) - len(cleaned_df)} rows total")
    
    return cleaned_df


def create_neuron_mapping(df: pd.DataFrame) -> Tuple[Dict[int, int], Dict[int, int]]:
    """
    Build continuous indices (0‥N-1) for every neuPrint ID.

    Returns
    -------
    id2idx : neuPrint-ID → compact index
    idx2id : compact index → neuPrint-ID
    """
    pre = df[["preId", "preType", "preInstance"]].rename(
        columns={"preId": "id", "preType": "type", "preInstance": "instance"}
    )
    post = df[["postId", "postType", "postInstance"]].rename(
        columns={"postId": "id", "postType": "type", "postInstance": "instance"}
    )

    all_neurons = (
        pd.concat([pre, post], ignore_index=True)
          .dropna(subset=["id"])
          .dropna(subset=["type"])
          .dropna(subset=["instance"])
          .drop_duplicates(subset=["id"])
          .reset_index(drop=True)
    )
    print(f"Total unique neuPrint IDs: {len(all_neurons)}")

    id2idx: Dict[int, int] = {int(row.id): idx for idx, row in all_neurons.iterrows()}
    idx2id: Dict[int, int] = {idx: nid for nid, idx in id2idx.items()}

    return id2idx, idx2id


def find_connected_neurons(df: pd.DataFrame, target_id: int) -> Dict[str, Any]:
    """
    Return all neurons and connections that touch target_id.
    """
    pre_conn_df = df[df["postId"] == target_id].copy()
    post_conn_df = df[df["preId"] == target_id].copy()

    pre_neurons = pre_conn_df["preId"].unique().tolist()
    post_neurons = post_conn_df["postId"].unique().tolist()

    both_pre_post = set(pre_neurons) & set(post_neurons)
    all_connected_ids = set(pre_neurons) | set(post_neurons) | {target_id}

    subnetwork_df = df[
        df["preId"].isin(all_connected_ids) & 
        df["postId"].isin(all_connected_ids)
    ].copy()

    print(
        f"[find_connected_neurons] target ID {target_id}\n"
        f"  • presynaptic: {len(pre_neurons):>3} neurons | {len(pre_conn_df):>4} connections\n"
        f"  • postsynaptic: {len(post_neurons):>3} neurons | {len(post_conn_df):>4} connections\n"
        f"  • both pre & post: {len(both_pre_post):>3} neurons\n"
        f"  • total unique neurons: {len(all_connected_ids)}\n"
        f"  • subnetwork rows: {len(subnetwork_df)}"
    )

    return {
        "pre_neurons": pre_neurons,
        "post_neurons": post_neurons,
        "both_pre_post": list(both_pre_post),
        "pre_conn_df": pre_conn_df,
        "post_conn_df": post_conn_df,
        "subnetwork_df": subnetwork_df,
        "all_connected_ids": list(all_connected_ids),
    }


def silence_specific_connections(
    df: pd.DataFrame,
    source_ids: list[int],
    target_id: int,
    exclude_source_ids: list[int] | None = None,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Silence specific connections from source neurons to a target neuron by setting weights to zero.
    """
    silenced_df = df.copy()
    
    if exclude_source_ids is not None:
        sources_to_silence = [sid for sid in source_ids if sid not in exclude_source_ids]
        print(f"Excluding {len(source_ids) - len(sources_to_silence)} source neurons from silencing")
    else:
        sources_to_silence = source_ids
    
    if not sources_to_silence:
        print(f"No connections to silence (all sources excluded)")
        return silenced_df
    
    connection_mask = (
        silenced_df['preId'].isin(sources_to_silence) & 
        (silenced_df['postId'] == target_id)
    )
    
    num_connections = connection_mask.sum()
    
    if num_connections > 0:
        silenced_connections = silenced_df[connection_mask].copy()
        unique_sources = silenced_connections['preId'].nunique()
        total_weight_removed = silenced_connections['total_weight'].sum()
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"SILENCED CONNECTIONS DETAILS")
            print(f"{'='*60}")
            print(f"{'Source ID':<12} {'Target ID':<12} {'NT Type':<15} {'Weight':<10}")
            print("-" * 60)
            
            for _, row in silenced_connections.iterrows():
                source_id = row['preId']
                target = row['postId']
                nt_type = row['preNt']
                weight = row['total_weight']
                print(f"{source_id:<12} {target:<12} {nt_type:<15} {weight:<10.2f}")
            
            print("=" * 60)
        
        silenced_df.loc[connection_mask, 'total_weight'] = 0.0
        
        print(f"\nSilenced {num_connections} connections from {unique_sources} source neurons to target {target_id}")
        print(f"Total synaptic weight removed: {total_weight_removed:.2f}")
        
        if exclude_source_ids:
            preserved_mask = (
                silenced_df['preId'].isin(exclude_source_ids) & 
                (silenced_df['postId'] == target_id)
            )
            num_preserved = preserved_mask.sum()
            if num_preserved > 0:
                print(f"Preserved {num_preserved} connections from {len(exclude_source_ids)} excluded sources")
    else:
        print(f"No connections found from specified sources to target {target_id}")
    
    return silenced_df


def get_excitatory_presynaptic_neurons(df: pd.DataFrame, target_id: int) -> list[int]:
    """
    Get list of excitatory neurons that are presynaptically connected to target neuron.
    """
    incoming_df = df[df["postId"] == target_id].copy()
    exc_incoming_df = incoming_df[incoming_df['preNt'].str.lower().isin(EXC_NTS)]
    exc_presynaptic_ids = exc_incoming_df['preId'].unique().tolist()
    
    print(f"Found {len(exc_presynaptic_ids)} excitatory presynaptic neurons connected to {target_id}")
    
    return exc_presynaptic_ids


# Export all functions
__all__ = [
    'load_connectivity',
    'create_neuron_names_from_instances',
    'aggregate_duplicates',
    'clean_connectivity_data',
    'create_neuron_mapping',
    'find_connected_neurons',
    'silence_specific_connections',
    'get_excitatory_presynaptic_neurons',
    'EXC_NTS',
    'INH_NTS',
]

