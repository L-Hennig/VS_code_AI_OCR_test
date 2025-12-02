import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys
import os

def plot_extracted_data(csv_path, output_image_path=None):
    """
    Plot the extracted data from CSV file.
    
    Args:
        csv_path: Path to the CSV file with extracted data
        output_image_path: Optional path to save the plot image
    """
    # Read the CSV file
    df = pd.read_csv(csv_path)
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Check if 'Series' column exists (new format) or not (old format)
    if 'Series' in df.columns:
        # New format with series separation
        series_names = df['Series'].unique()
        colors = plt.cm.tab10(range(len(series_names)))
        
        # Plot each series with different color
        for i, series in enumerate(series_names):
            series_data = df[df['Series'] == series]
            ax.plot(series_data['Time (h)'], series_data['CFU/mL'], 
                    marker='o', linestyle='-', linewidth=2, markersize=6,
                    label=series, color=colors[i])
    else:
        # Old format without series separation - plot all as one series
        ax.plot(df['Time (h)'], df['CFU/mL'], 
                marker='o', linestyle='-', linewidth=2, markersize=6,
                label='All Data', color='blue')
    
    # Set logarithmic scale for y-axis
    ax.set_yscale('log')
    
    # Convert y-axis to show log10 values (powers of 10)
    # Get the current y-limits
    ymin, ymax = ax.get_ylim()
    
    # Calculate the log10 range, starting from 0
    log_ymin = 0  # Force start at 0
    log_ymax = int(np.ceil(np.log10(ymax)))
    
    # Set custom y-ticks at powers of 10
    yticks = [10**i for i in range(log_ymin, log_ymax + 1)]
    ax.set_yticks(yticks)
    
    # Set y-tick labels to show the exponent (power)
    ax.set_yticklabels([str(i) for i in range(log_ymin, log_ymax + 1)])
    
    # Set y-axis limits to start from 10^0 = 1
    ax.set_ylim(bottom=10**log_ymin)
    
    # Labels and title
    ax.set_xlabel('Time (hours)', fontsize=12, fontweight='bold')
    ax.set_ylabel('log₁₀(CFU/mL)', fontsize=12, fontweight='bold')
    
    # Extract filename for title
    filename = os.path.basename(csv_path)
    ax.set_title(f'Growth Curves - {filename}', fontsize=14, fontweight='bold')
    
    # Add grid for better readability
    ax.grid(True, which='both', alpha=0.3, linestyle='--')
    
    # Add legend
    ax.legend(loc='best', framealpha=0.9, fontsize=10)
    
    # Tight layout to prevent label cutoff
    plt.tight_layout()
    
    # Save or show
    if output_image_path:
        plt.savefig(output_image_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {output_image_path}")
    else:
        plt.show()
    
    plt.close()

if __name__ == "__main__":
    # Check if CSV path was provided
    if len(sys.argv) < 2:
        print("Usage: python plot_results.py <csv_file_path> [output_image_path]")
        print("Example: python plot_results.py output_data/test-1_extracted.csv")
        print("Example: python plot_results.py output_data/test-1_extracted.csv output_plots/test-1_plot.png")
        sys.exit(1)
    
    csv_path = sys.argv[1]
    
    # Check if file exists
    if not os.path.exists(csv_path):
        print(f"Error: File '{csv_path}' not found!")
        sys.exit(1)
    
    # Optional output image path
    output_image_path = None
    if len(sys.argv) >= 3:
        output_image_path = sys.argv[2]
        # Create output directory if it doesn't exist
        output_dir = os.path.dirname(output_image_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
    
    print(f"Plotting data from: {csv_path}")
    plot_extracted_data(csv_path, output_image_path)
    
    if not output_image_path:
        print("Plot displayed. Close the window to exit.")
