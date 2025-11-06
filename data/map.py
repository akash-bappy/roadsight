#!/usr/bin/env python3
"""
Scatter Plot Generator for YOLO Model Performance
Creates scatter plots from wandb export CSV showing mAP50 vs mAP50-95 metrics.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

def load_and_process_data(csv_path):
    """Load and process the CSV data."""
    df = pd.read_csv(csv_path)
    
    # Extract model information manually for better control
    df['model_size'] = df['Name'].str.extract(r'yolo\d*([nsmxl])-validation')
    df['model_version'] = df['Name'].str.extract(r'(yolo\d+)[nsmxl]-validation')
    df['batch_size'] = df['Name'].str.extract(r'validation-(\d+)').astype(int)
    
    # Create combined model info
    df['model_full'] = df['model_version'] + df['model_size']
    df['model_display'] = df['model_full'].str.replace('yolo', 'YOLO').fillna('Unknown')
    
    return df

def create_scatter_plot(df, text_size=20, point_size=150):
    """Create scatter plot of mAP50 vs mAP50-95."""
    
    # Set up the plot style
    plt.style.use('default')
    
    # Create figure
    fig = plt.figure(figsize=(12, 9))
    fig.patch.set_facecolor('#F5F5F5')  # Set background color
    plt.gca().set_facecolor('#F5F5F5')  # Set axes background color
    
    # Extract model info directly from Name column for plotting
    df_plot = df.copy()
    df_plot['model_simple'] = df_plot['Name'].str.extract(r'(yolo\d+[nsmxl])')
    df_plot['model_simple'] = df_plot['model_simple'].fillna('unknown')
    
    # Get unique models for coloring
    unique_models = df_plot['model_simple'].unique()
    colors = plt.cm.Set1(np.linspace(0, 1, len(unique_models)))
    color_map = dict(zip(unique_models, colors))
    
    # Create scatter plot grouped by model
    for model in unique_models:
        if model == 'unknown':
            continue
            
        model_data = df_plot[df_plot['model_simple'] == model]
        
        # Different markers for different batch sizes
        batch_8 = model_data[model_data['batch_size'] == 8]
        batch_16 = model_data[model_data['batch_size'] == 16]
        
        if not batch_8.empty:
            plt.scatter(batch_8['avg_metrics/mAP50'], batch_8['avg_metrics/mAP50-95'], 
                       color=color_map[model], marker='o', s=point_size, alpha=0.7)
        
        if not batch_16.empty:
            plt.scatter(batch_16['avg_metrics/mAP50'], batch_16['avg_metrics/mAP50-95'], 
                       color=color_map[model], marker='^', s=point_size*1.2, alpha=0.7)
    
    # Customize the plot - no legend, larger text
    plt.xlabel('mAP50', fontsize=text_size, fontweight='bold')
    plt.ylabel('mAP50-95', fontsize=text_size, fontweight='bold')
    plt.title('YOLO Model Performance: mAP50 vs mAP50-95', fontsize=text_size+2, fontweight='bold')
    
    # Set tick label sizes
    plt.xticks(fontsize=text_size-2)
    plt.yticks(fontsize=text_size-2)
    
    # Add grid
    plt.grid(True, alpha=0.3)
    
    # Adjust layout
    plt.tight_layout()
    
    return plt

def create_simple_scatter_plot(df, text_size=20, point_size=150):
    """Create a simple scatter plot without legend for embedding."""
    
    fig = plt.figure(figsize=(10, 8))
    fig.patch.set_facecolor('#F5F5F5')  # Set background color
    plt.gca().set_facecolor('#F5F5F5')  # Set axes background color
    
    # Plot all models with the same style
    plt.scatter(df['avg_metrics/mAP50'], df['avg_metrics/mAP50-95'], 
               s=point_size, alpha=0.7, c='steelblue', edgecolors='navy', linewidth=1)
    
    # Customize the plot for embedding - larger text, no legend
    plt.xticks(fontsize=text_size)
    plt.yticks(fontsize=text_size)
    plt.grid(True, alpha=0.3)
    
    # Adjust layout
    plt.tight_layout()
    
    return plt

def main():
    """Main function to create scatter plots."""
    # Configuration
    TEXT_SIZE = 24  # Increased text size for better visibility
    POINT_SIZE = 500  # Adjust this value to change point sizes
    
    # Load data
    csv_path = '/home/ubuntu/Downloads/wandb_export_2025-09-24T18_56_51.473+03_00.csv'
    
    try:
        df = load_and_process_data(csv_path)
        print(f"Loaded {len(df)} model results")
        print("\nDataset preview:")
        print(df[['Name', 'model_display', 'batch_size', 'avg_metrics/mAP50', 'avg_metrics/mAP50-95']].head(10))
        
        # Create arrays from the data
        print("\n" + "="*60)
        print("CREATING ARRAYS FROM DATA")
        print("="*60)
        
        # Extract arrays
        model_names = df['Name'].tolist()
        map50_values = df['avg_metrics/mAP50'].tolist()
        map50_95_values = df['avg_metrics/mAP50-95'].tolist()
        batch_sizes = df['batch_size'].tolist()
        
        print("Model Names Array:")
        print(f"model_names = {model_names}")
        print(f"\nTotal models: {len(model_names)}")
        
        print("\nmAP50 Values Array:")
        print(f"map50_values = {map50_values}")
        
        print("\nmAP50-95 Values Array:")
        print(f"map50_95_values = {map50_95_values}")
        
        print("\nBatch Sizes Array:")
        print(f"batch_sizes = {batch_sizes}")
        
        # Print in a more readable format for copying
        print("\n" + "="*60)
        print("FORMATTED FOR COPYING")
        print("="*60)
        
        print("# Model Names")
        print("model_names = [")
        for i, name in enumerate(model_names):
            print(f'    "{name}",')
        print("]")
        
        print("\n# mAP50 Values")
        print("map50_values = [")
        for i, val in enumerate(map50_values):
            print(f'    {val},')
        print("]")
        
        print("\n# mAP50-95 Values") 
        print("map50_95_values = [")
        for i, val in enumerate(map50_95_values):
            print(f'    {val},')
        print("]")
        
        print("\n# Batch Sizes")
        print("batch_sizes = [")
        for i, val in enumerate(batch_sizes):
            print(f'    {val},')
        print("]")
        
        # Create visualizations
        print("\nCreating detailed scatter plot...")
        plt1 = create_scatter_plot(df, TEXT_SIZE, POINT_SIZE)
        plt1.savefig('model_performance_detailed.png', dpi=300, bbox_inches='tight')
        print("Saved: model_performance_detailed.png")
        plt1.show()
        
        # Create simple scatter plot for embedding
        print("\nCreating simple scatter plot...")
        plt2 = create_simple_scatter_plot(df, TEXT_SIZE, POINT_SIZE)
        plt2.savefig('model_performance_simple.png', dpi=300, bbox_inches='tight')
        print("Saved: model_performance_simple.png")
        plt2.show()
        
        # Print statistics
        print("\n" + "="*50)
        print("PERFORMANCE STATISTICS")
        print("="*50)
        print(f"mAP50 - Min: {df['avg_metrics/mAP50'].min():.4f}, Max: {df['avg_metrics/mAP50'].max():.4f}")
        print(f"mAP50-95 - Min: {df['avg_metrics/mAP50-95'].min():.4f}, Max: {df['avg_metrics/mAP50-95'].max():.4f}")
        
        # Best performing models
        best_map50 = df.loc[df['avg_metrics/mAP50'].idxmax()]
        best_map50_95 = df.loc[df['avg_metrics/mAP50-95'].idxmax()]
        
        print(f"\nBest mAP50: {best_map50['Name']} ({best_map50['avg_metrics/mAP50']:.4f})")
        print(f"Best mAP50-95: {best_map50_95['Name']} ({best_map50_95['avg_metrics/mAP50-95']:.4f})")
        
    except FileNotFoundError:
        print(f"Error: CSV file not found at {csv_path}")
        print("Please make sure the file exists or update the path.")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
