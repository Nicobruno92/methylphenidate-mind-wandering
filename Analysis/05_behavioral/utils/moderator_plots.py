"""
Moderator comparison plotting functions.

Functions for comparing moderator groups (ADHD, depth, sleep, etc.) 
in interaction analyses where the target is NOT mental state proportions.
"""

from typing import Dict, Optional, List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils.plotting import KEY_MENTAL_STATES, TREATMENT_PALETTE


def create_boxplot_by_moderator(
    data: pd.DataFrame,
    moderator_col: str,
    y: str,
    title: str,
    ylabel: str,
    moderator_palette: Dict[str, str],
    xlabel: str = None,
) -> plt.Figure:
    """
    Create boxplot comparing moderator groups (e.g., Low vs High ADHD).
    
    Simple comparison of the moderator levels on mental state proportions,
    without breaking down by treatment. Shows the main effect of the moderator.
    
    Parameters
    ----------
    data : pd.DataFrame
        Data with columns: ID, probe_response, moderator_col, y
    moderator_col : str
        Column for moderator groups (e.g., 'adhd_severity', 'depth_bin')
    y : str
        Value column (typically 'proportion')
    title : str
        Plot title
    ylabel : str
        Y-axis label
    moderator_palette : dict
        Colors for each moderator level
    xlabel : str, optional
        X-axis label. If None, uses moderator_col.
        
    Returns
    -------
    plt.Figure
    """
    import seaborn as sns
    
    # Get moderator categories
    mod_categories = [c for c in moderator_palette.keys() if c in data[moderator_col].unique()]
    
    # Aggregate by subject × moderator × mental state
    agg_data = data.groupby(["ID", moderator_col, "probe_response"])[y].mean().reset_index()
    
    # Create faceted plot: one panel per mental state
    mental_states = [s for s in KEY_MENTAL_STATES if s in data["probe_response"].unique()]
    n_states = len(mental_states)
    
    fig, axes = plt.subplots(1, n_states, figsize=(4 * n_states, 6), sharey=True)
    if n_states == 1:
        axes = [axes]
    
    for idx, state in enumerate(mental_states):
        state_data = agg_data[agg_data["probe_response"] == state]
        ax = axes[idx]
        
        # Skip if no data for this state
        if len(state_data) == 0:
            ax.set_title(f"{state}\n(no data)", fontsize=14)
            ax.set_xlabel(xlabel if xlabel else moderator_col.replace('_', ' ').title(), fontsize=14)
            if idx == 0:
                ax.set_ylabel(ylabel, fontsize=15)
            continue

        # Filter to categories that exist in this state
        state_categories = [c for c in mod_categories if c in state_data[moderator_col].unique()]

        if len(state_categories) == 0:
            ax.set_title(f"{state}\n(no categories)", fontsize=14)
            ax.set_xlabel(xlabel if xlabel else moderator_col.replace('_', ' ').title(), fontsize=14)
            if idx == 0:
                ax.set_ylabel(ylabel, fontsize=15)
            continue
        
        # Boxplot
        sns.boxplot(
            data=state_data, x=moderator_col, y=y,
            order=state_categories,
            palette=moderator_palette,
            width=0.5,
            ax=ax,
            showfliers=False
        )
        
        # Scatter points
        sns.stripplot(
            data=state_data, x=moderator_col, y=y,
            order=state_categories,
            color='black',
            jitter=0.15,
            alpha=0.5,
            size=5,
            ax=ax
        )
        
        ax.set_title(state, fontsize=16, fontweight='bold')
        ax.set_xlabel(xlabel if xlabel else moderator_col.replace('_', ' ').title(), fontsize=14)
        if idx == 0:
            ax.set_ylabel(ylabel, fontsize=15)
        else:
            ax.set_ylabel("")

        # Rotate x labels if needed
        if len(mod_categories) > 2:
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')

    fig.suptitle(title, fontsize=17, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    return fig


def create_treatment_by_moderator_boxplot(
    data: pd.DataFrame,
    moderator_col: str,
    title: str,
    ylabel: str,
    moderator_palette: Dict[str, str],
) -> plt.Figure:
    """
    Create boxplot showing treatment effect split by moderator groups.
    
    For each moderator level (e.g., Low ADHD, High ADHD), shows MPH vs Placebo.
    This visualizes the interaction: does treatment work differently in each group?
    
    Parameters
    ----------
    data : pd.DataFrame
        Data with columns: ID, treatment, moderator_col, probe_response, proportion
    moderator_col : str
        Column for moderator groups
    title : str
        Plot title
    ylabel : str
        Y-axis label  
    moderator_palette : dict
        Base colors for moderator levels (treatment hues derived from these)
        
    Returns
    -------
    plt.Figure
    """
    import seaborn as sns
    
    # Aggregate by subject × treatment × moderator × mental state
    agg_data = data.groupby(["ID", "treatment", moderator_col, "probe_response"])["proportion"].mean().reset_index()
    
    mental_states = [s for s in KEY_MENTAL_STATES if s in data["probe_response"].unique()]
    n_states = len(mental_states)
    
    fig, axes = plt.subplots(1, n_states, figsize=(4 * n_states, 6), sharey=True)
    if n_states == 1:
        axes = [axes]
    
    for idx, state in enumerate(mental_states):
        state_data = agg_data[agg_data["probe_response"] == state]
        ax = axes[idx]
        
        # Boxplot with treatment as hue, grouped by moderator
        sns.boxplot(
            data=state_data, x=moderator_col, y="proportion", hue="treatment",
            palette=TREATMENT_PALETTE,
            width=0.7,
            ax=ax,
            showfliers=False
        )
        
        # Individual points
        sns.stripplot(
            data=state_data, x=moderator_col, y="proportion", hue="treatment",
            dodge=True,
            jitter=0.15,
            alpha=0.5,
            size=4,
            ax=ax
        )
        
        ax.set_title(state, fontsize=16, fontweight='bold')
        ax.set_xlabel(moderator_col.replace('_', ' ').title(), fontsize=14)
        if idx == 0:
            ax.set_ylabel(ylabel, fontsize=15)
        else:
            ax.set_ylabel("")

        # Legend only on first panel
        if idx == 0:
            ax.legend(title="Treatment", loc='upper right', frameon=True)
        elif ax.get_legend():
            ax.get_legend().remove()

    fig.suptitle(title, fontsize=17, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    return fig


def create_simple_interaction_boxplot(
    data: pd.DataFrame,
    x: str,
    y: str,
    hue: str,
    title: str,
    ylabel: str,
    xlabel: str = None,
    palette: Optional[Dict[str, str]] = None,
    order: Optional[List[str]] = None,
    hue_order: Optional[List[str]] = None,
) -> plt.Figure:
    """
    Create simple interaction boxplot with hue (single panel, no facets).
    
    For showing interaction effects on continuous variables (e.g., depth scores).
    X categories are grouped by hue, shown side-by-side in one panel.
    
    Parameters
    ----------
    data : pd.DataFrame
        Data to plot
    x : str
        Column for x-axis categories (e.g., 'probe_response')
    y : str
        Column for y-axis values (e.g., 'mean_depth')
    hue : str
        Column for grouping/coloring (e.g., 'treatment')
    title : str
        Plot title
    ylabel : str
        Y-axis label
    xlabel : str, optional
        X-axis label
    palette : dict, optional
        Color palette for hue groups
    order : list, optional
        Order for x-axis categories
    hue_order : list, optional
        Order for hue groups
        
    Returns
    -------
    plt.Figure
    """
    import seaborn as sns
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # Determine orders if not provided
    if order is None:
        order = [v for v in data[x].unique() if pd.notna(v)]
    if hue_order is None:
        hue_order = [v for v in data[hue].unique() if pd.notna(v)]
    
    # Filter to existing categories
    existing_x = [c for c in order if c in data[x].values]
    existing_hue = [c for c in hue_order if c in data[hue].values]
    
    if len(existing_x) == 0 or len(existing_hue) == 0:
        ax.text(0.5, 0.5, "No data available", ha='center', va='center', transform=ax.transAxes)
        return fig
    
    # Box plot with hue
    sns.boxplot(
        data=data, x=x, y=y, hue=hue,
        order=existing_x,
        hue_order=existing_hue,
        palette=palette,
        width=0.7,
        ax=ax,
        showfliers=False
    )
    
    # Individual scatter points with dodge
    sns.stripplot(
        data=data, x=x, y=y, hue=hue,
        order=existing_x,
        hue_order=existing_hue,
        dodge=True,
        jitter=0.15,
        alpha=0.5,
        size=5,
        ax=ax,
        color='black'
    )
    
    # Styling
    ax.set_title(title, fontsize=17, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=15, fontweight='bold')
    ax.set_xlabel(xlabel if xlabel else x.replace('_', ' ').title(), fontsize=15)
    plt.xticks(rotation=45, ha='right')
    
    # Clean spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    # Legend
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[:len(existing_hue)], labels[:len(existing_hue)],
              title=hue.replace('_', ' ').title(),
              loc='upper right', frameon=True)
    
    plt.tight_layout()
    return fig


def create_simple_boxplot_comparison(
    data: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    ylabel: str,
    xlabel: str = None,
    palette: Optional[List[str]] = None,
    order: Optional[List[str]] = None,
) -> plt.Figure:
    """
    Create simple boxplot comparison without hue (no facets).
    
    For comparing groups directly when the dependent variable is a continuous
    measure (e.g., depth score, KSS) rather than mental state proportions.
    Shows one single panel with boxplots for each X category.
    
    Parameters
    ----------
    data : pd.DataFrame
        Data to plot
    x : str
        Column for x-axis (e.g., 'treatment' or 'probe_response')
    y : str
        Column for y-axis (continuous measure, e.g., 'mean_depth', 'kss')
    title : str
        Plot title
    ylabel : str
        Y-axis label
    xlabel : str, optional
        X-axis label. If None, uses x column name.
    palette : list, optional
        Colors for x categories. If None, uses default.
    order : list, optional
        Order of x categories.
        
    Returns
    -------
    plt.Figure
    """
    import seaborn as sns
    
    fig, ax = plt.subplots(figsize=(8, 7))
    
    # Determine order if not provided
    if order is None:
        order = data[x].unique().tolist()
    
    # Filter to existing categories
    existing = [c for c in order if c in data[x].values]
    if len(existing) == 0:
        ax.text(0.5, 0.5, "No data available", ha='center', va='center', transform=ax.transAxes)
        return fig
    
    # Box plot
    sns.boxplot(
        data=data, x=x, y=y,
        order=existing,
        palette=palette,
        width=0.5,
        ax=ax,
        showfliers=False
    )
    
    # Individual scatter points
    sns.stripplot(
        data=data, x=x, y=y,
        order=existing,
        color='black',
        jitter=0.15,
        alpha=0.5,
        size=6,
        ax=ax
    )
    
    # Labels
    ax.set_xlabel(xlabel if xlabel else x.replace('_', ' ').title(), fontsize=14, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=14, fontweight='bold')
    ax.set_title(title, fontsize=16, fontweight='bold')
    
    # Rotate x labels if needed
    if len(existing) > 2:
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    
    return fig


def create_simple_boxplot_paired(
    data: pd.DataFrame,
    x: str,
    y: str,
    id_col: str,
    title: str,
    ylabel: str,
    xlabel: str = None,
    palette: Optional[List[str]] = None,
    order: Optional[List[str]] = None,
) -> plt.Figure:
    """
    Create paired boxplot with connecting lines for same subjects.
    
    Similar to create_simple_boxplot_comparison but draws lines connecting
    paired subjects (e.g., Placebo → MPH for same participant).
    
    Parameters
    ----------
    data : pd.DataFrame
        Data to plot with ID column for pairing
    x : str
        Column for x-axis (typically 'treatment')
    y : str
        Column for y-axis (continuous measure)
    id_col : str
        Column identifying subjects (e.g., 'ID')
    title : str
        Plot title
    ylabel : str
        Y-axis label
    xlabel : str, optional
        X-axis label
    palette : list, optional
        Colors for x categories
    order : list, optional
        Order of x categories
        
    Returns
    -------
    plt.Figure
    """
    import seaborn as sns
    
    fig, ax = plt.subplots(figsize=(8, 7))
    
    # Determine order
    if order is None:
        order = data[x].unique().tolist()
    existing = [c for c in order if c in data[x].values]
    
    if len(existing) < 2:
        # Fallback to simple version
        return create_simple_boxplot_comparison(data, x, y, title, ylabel, xlabel, palette, order)
    
    # Box plot
    sns.boxplot(
        data=data, x=x, y=y,
        order=existing,
        palette=palette,
        width=0.4,
        ax=ax,
        showfliers=False,
        zorder=2
    )
    
    # Add jittered points and connect paired subjects
    rng = np.random.default_rng(42)
    jitter_range = 0.15
    
    # Get positions
    pos_data = []
    for i, cat in enumerate(existing):
        cat_data = data[data[x] == cat]
        for _, row in cat_data.iterrows():
            jitter = rng.uniform(-jitter_range, jitter_range)
            pos_data.append({
                id_col: row[id_col],
                'x': i + jitter,
                'y': row[y],
                'category': cat
            })
    
    pos_df = pd.DataFrame(pos_data)
    
    # Draw connecting lines for same subjects
    for subj in pos_df[id_col].unique():
        subj_data = pos_df[pos_df[id_col] == subj]
        if len(subj_data) == 2:
            sorted_data = subj_data.sort_values('x')
            ax.plot(sorted_data['x'].values, sorted_data['y'].values,
                    color='grey', alpha=0.3, linewidth=0.8, zorder=1)
    
    # Draw scatter points
    for i, cat in enumerate(existing):
        cat_points = pos_df[pos_df['category'] == cat]
        color = palette[i] if palette and i < len(palette) else 'black'
        ax.scatter(cat_points['x'], cat_points['y'],
                  c=color, alpha=0.6, s=50, zorder=3,
                  edgecolors='white', linewidth=0.5)
    
    # Labels
    ax.set_xlabel(xlabel if xlabel else x.replace('_', ' ').title(), fontsize=14, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=14, fontweight='bold')
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_xticks(range(len(existing)))
    ax.set_xticklabels(existing)
    
    plt.tight_layout()
    
    return fig
