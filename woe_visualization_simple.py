import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set style for seaborn
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)


def plot_woe_stability_seaborn(df_woe, selected_bins=None, figsize=(15, 10)):
    """
    Plot WOE stability over time using Seaborn - ONLY FIRST GRAPH
    
    Parameters:
    - df_woe: DataFrame with WOE data including 'date' column
    - selected_bins: List of bin names to plot (if None, plot all)
    - figsize: Figure size
    """
    
    if selected_bins is None:
        selected_bins = df_woe['bin_col'].unique()
    
    # Filter data for selected bins
    df_filtered = df_woe[df_woe['bin_col'].isin(selected_bins)].copy()
    
    # Create single plot - ONLY FIRST GRAPH
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    
    # Plot 1: WOE values over time
    for bin_name in selected_bins:
        bin_data = df_filtered[df_filtered['bin_col'] == bin_name]
        if not bin_data.empty:
            ax.plot(bin_data['date'], bin_data['woe'], 
                   marker='o', label=bin_name, linewidth=2, markersize=4)
    
    ax.set_title('WOE Values Over Time', fontsize=14, fontweight='bold')
    ax.set_xlabel('Date')
    ax.set_ylabel('WOE Value')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.show()
    return fig

def plot_woe_lines_no_date(df_woe, selected_bins=None, figsize=(15, 10)):
    """
    Plot WOE lines without date column - BIN VALUES ON X-AXIS, WOE ON Y-AXIS
    
    Parameters:
    - df_woe: DataFrame with columns ['bin_col', 'woe', 'ub_woe', 'lb_woe']
    - selected_bins: List of bin names to plot (if None, plot all)
    - figsize: Figure size
    """
    
    if selected_bins is None:
        selected_bins = df_woe['bin_col'].unique()
    
    # Filter data for selected bins
    df_filtered = df_woe[df_woe['bin_col'].isin(selected_bins)].copy()
    
    # Create single plot
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    
    # Get unique bin values for x-axis
    unique_bins = df_filtered['bin_col'].unique()
    
    # Create a mapping for x-axis positions
    bin_to_position = {bin_name: i for i, bin_name in enumerate(unique_bins)}
    
    # Colors for different data sequences
    colors = plt.cm.Set3(np.linspace(0, 1, len(df_filtered.groupby(df_filtered.index // len(unique_bins)))))
    
    # Plot WOE lines - each line represents a sequence of data points
    for i, (group_idx, group_data) in enumerate(df_filtered.groupby(df_filtered.index // len(unique_bins))):
        if len(group_data) == len(unique_bins):  # Only plot complete sequences
            x_positions = [bin_to_position[bin_name] for bin_name in group_data['bin_col']]
            y_values = group_data['woe'].values
            
            ax.plot(x_positions, y_values, 
                   marker='o', linewidth=2, markersize=6, 
                   color=colors[i % len(colors)], 
                   label=f'Sequence {i+1}' if i < 5 else None)  # Limit legend to first 5 sequences
    
    # Set x-axis labels to bin names
    ax.set_xticks(range(len(unique_bins)))
    ax.set_xticklabels(unique_bins, rotation=45, ha='right')
    
    ax.set_title('WOE Values by Bin', fontsize=14, fontweight='bold')
    ax.set_xlabel('Bin Values')
    ax.set_ylabel('WOE Value')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.show()
    
    return fig

# Example usage and test
if __name__ == "__main__":
    # Create sample data for testing
    def create_sample_woe_data():
        """Create sample WOE data for testing"""
        dates = pd.date_range('2024-09-30', '2024-10-30', freq='D')
        bins = ['(-inf, 177.95]', '(177.95, 329.82]', '(329.82, 491.09]', 
                '(491.09, 840.6]', '(840.6, 1818.95]', '(1818.95, 8344.77]']
        
        data = []
        for date in dates:
            for bin_col in bins:
                base_woe = np.random.normal(0, 1)
                lb_woe = base_woe - np.random.uniform(0.5, 2)
                ub_woe = base_woe + np.random.uniform(0.5, 2)
                
                if np.random.random() < 0.1:
                    lb_woe = np.nan
                if np.random.random() < 0.1:
                    ub_woe = np.nan
                
                data.append({
                    'date': date,
                    'bin_col': bin_col,
                    'woe': base_woe,
                    'lb_woe': lb_woe,
                    'ub_woe': ub_woe
                })
        
        return pd.DataFrame(data)
    
    # Create sample data
    df_woe_sample = create_sample_woe_data()
    
    print("Sample WOE data:")
    print(df_woe_sample.head(10))
    print(f"\nData shape: {df_woe_sample.shape}")
    
    # Select some bins for demonstration
    selected_bins = ['(-inf, 177.95]', '(177.95, 329.82]', '(329.82, 491.09]', 
                     '(491.09, 840.6]', '(840.6, 1818.95]']
    
    print(f"\nSelected bins: {selected_bins}")
    
    # Test the simplified functions
    print("\n1. Testing plot_woe_stability_seaborn (FIRST GRAPH ONLY)...")
    fig1 = plot_woe_stability_seaborn(df_woe_sample, selected_bins)
    
    print("\n2. Testing plot_woe_lines_no_date (BIN VALUES ON X-AXIS)...")
    fig2 = plot_woe_lines_no_date(df_woe_sample, selected_bins)
    
    print("\n=== SIMPLIFIED VERSION ===")
    print("Only includes:")
    print("1. plot_woe_stability_seaborn - First graph only (WOE values over time)")
    print("2. plot_woe_lines_no_date - Bin values on x-axis, WOE on y-axis")
    print("All other subplots and functions removed.")
