import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np
from scipy.optimize import curve_fit
from IPython.display import display, Image

# Set data paths

cleaned_data_path = r"C:\Users\pawar\OneDrive\Desktop\combined_bfi_reports.csv"

# ----------------------------
# EXPONENTIAL DECAY FUNCTIONS
# ----------------------------
def exponential_decay(x, a, b):
    """Exponential decay function: y = a * e^(-b*x)"""
    return a * np.exp(-b * x)

def fit_exponential_decay(weeks, revenue):
    """Fit exponential decay model to revenue data"""
    try:
        # Initial guess: a = first revenue, b = 0.5 (moderate decay)
        params, cov = curve_fit(exponential_decay, weeks, revenue, p0=[revenue[0], 0.5])
        
        # Calculate R-squared
        residuals = revenue - exponential_decay(weeks, *params)
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((revenue - np.mean(revenue))**2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        
        # Calculate half-life (weeks until revenue halves)
        half_life = np.log(2) / params[1] if params[1] != 0 else float('inf')
        
        return {
            'params': params,
            'r_squared': r_squared,
            'half_life': half_life,
            'model': lambda x: exponential_decay(x, *params)
        }
    except Exception as e:
        print(f"⚠️ Curve fitting error: {str(e)}")
        return None

# ----------------------------
# MAIN ANALYSIS
# ----------------------------
print("Preparing box office data...")
print(f"Using cleaned data from: {cleaned_data_path}")
df = pd.read_csv(cleaned_data_path)

# Clean financial data
for col in ['Total Gross to date', 'Weekend Gross']:
    df[col] = (df[col].astype(str)
                .str.replace(r'[^\d.]', '', regex=True)
                .replace('', '0')
                .astype(float))

# Convert dates and sort
df['Weekend_Date'] = pd.to_datetime(df['Weekend_Date'], errors='coerce')
df = df.dropna(subset=['Weekend_Date']).sort_values(['Film', 'Weekend_Date'])

# Selected films
films = [
    
   "Thunderbolts",
    "Sinners",
    "How to Train Your Dragon",
    "Mission: Impossible - The Final Reckoning",
    "Final Destination" ,
    "A Minecraft Movie",
    "Mickey 17",
    "Inside Out 2"
    


]

# Set professional plot style
plt.rcParams.update({
    'font.family': 'serif',
    'axes.facecolor': '#f8f8f8',
    'grid.color': '#dddddd',
    'grid.linestyle': '--',
    'grid.alpha': 0.5,
    'axes.titlepad': 15,
    'figure.autolayout': True
})

# Initialize data storage
performance_summary = []
decay_models = {}
normalized_data = {}
film_colors = plt.cm.tab10(np.linspace(0, 1, len(films)))
markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h']

# Diagnostic check
print("\nChecking film data availability:")
for film in films:
    matches = df[df['Film'].str.contains(film, case=False, na=False)]
    print(f" - {film}: {len(matches)} records")
    if matches.empty:
        print(f"   Warning: No data found! Check film name in CSV")

# Process each film
for i, film in enumerate(films):
    # Find matching films
    film_data = df[df['Film'].str.contains(film, case=False, na=False)].copy()
    
    if not film_data.empty:
        # Calculate weeks since release
        start_date = film_data['Weekend_Date'].min()
        film_data['Week'] = ((film_data['Weekend_Date'] - start_date).dt.days // 7 + 1)
        
        # Aggregate weekly gross
        weekly = film_data.groupby('Week')['Weekend Gross'].sum().reset_index()
        weekly = weekly[weekly['Week'] <= 12]
        
        if not weekly.empty:
            weekly['Gross (£M)'] = weekly['Weekend Gross'] / 1_000_000
            
            # Store data for later visualizations
            normalized_data[film] = weekly.copy()
            
            # Calculate performance metrics
            week1_gross = weekly[weekly['Week'] == 1]['Weekend Gross'].values[0] if 1 in weekly['Week'].values else np.nan
            week2_gross = weekly[weekly['Week'] == 2]['Weekend Gross'].values[0] if 2 in weekly['Week'].values else np.nan
            total_gross = film_data['Total Gross to date'].max()
            
            # Calculate decay percentage
            decay_pct = ((week1_gross - week2_gross) / week1_gross * 100) if week1_gross and week2_gross else np.nan
            
            # Add to performance summary
            performance_summary.append({
                'Film': film,
                'Week 1 Gross (£M)': week1_gross / 1_000_000 if week1_gross else np.nan,
                'Week 2 Gross (£M)': week2_gross / 1_000_000 if week2_gross else np.nan,
                'Decay (%)': decay_pct,
                'Total Gross (£M)': total_gross / 1_000_000
            })
            
            # Fit exponential decay model (if we have at least 2 data points)
            weeks = weekly['Week'].values
            revenue = weekly['Weekend Gross'].values
            
            if len(weeks) > 1:
                decay_model = fit_exponential_decay(weeks, revenue)
                if decay_model:
                    decay_models[film] = {
                        'weeks': weeks,
                        'revenue': revenue,
                        'model': decay_model,
                        'opening_gross': revenue[0]
                    }
            
        else:
            print(f"   Warning: No weekly data for {film}")
    else:
        print(f"   Warning: No records found for {film}")

# Create output directory
os.makedirs('blockbuster_results', exist_ok=True)

# =============================================
# 1. REVENUE DECAY VISUALIZATION (ACTUAL DATA)
# =============================================
print("\nCreating revenue decay visualization...")
fig1, ax1 = plt.subplots(figsize=(12, 7))
ax1.set_title('Blockbuster Revenue Decay (First 12 Weeks)', fontsize=18, fontweight='bold')
ax1.set_xlabel('Weeks Since Release', fontsize=14)
ax1.set_ylabel('Weekend Gross (£ Millions)', fontsize=14)
ax1.set_ylim(0, 14)
ax1.set_yticks(range(0, 15, 2))
ax1.set_xticks(range(1, 13))
ax1.grid(True, linestyle='--', alpha=0.3)

# Plot each film
for i, film in enumerate(films):
    if film in normalized_data:
        weekly = normalized_data[film]
        ax1.plot(weekly['Week'], 
                 weekly['Gross (£M)'], 
                 marker=markers[i % len(markers)],
                 linestyle='-',
                 linewidth=2.5,
                 markersize=10,
                 label=film,
                 color=film_colors[i],
                 markerfacecolor='white',
                 markeredgewidth=1.5)

ax1.legend(loc='best', fontsize=10, frameon=True, shadow=True)
plt.tight_layout()

# Save and display visualization
output_path = 'blockbuster_results/revenue_decay.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Revenue decay graph saved to '{output_path}'")
plt.show()

# =============================================
# 2. NORMALIZED REVENUE DECAY (PERCENTAGE)
# =============================================
print("\nCreating normalized revenue decay graph...")
fig2, ax2 = plt.subplots(figsize=(12, 7))
ax2.set_title('Normalized Revenue Decay (% of Opening Weekend)', fontsize=18, fontweight='bold')
ax2.set_xlabel('Weeks Since Release', fontsize=14)
ax2.set_ylabel('Revenue (% of Opening Weekend)', fontsize=14)
ax2.set_ylim(0, 110)
ax2.set_yticks(range(0, 110, 20))
ax2.set_yticklabels([f"{p}%" for p in range(0, 110, 20)])
ax2.set_xticks(range(1, 13))
ax2.grid(True, linestyle='--', alpha=0.3)

# Plot normalized data
for i, film in enumerate(films):
    if film in normalized_data:
        weekly = normalized_data[film]
        if 1 in weekly['Week'].values:
            opening_gross = weekly[weekly['Week'] == 1]['Weekend Gross'].values[0]
            weekly['Normalized'] = (weekly['Weekend Gross'] / opening_gross) * 100
            ax2.plot(weekly['Week'], 
                     weekly['Normalized'], 
                     marker=markers[i % len(markers)],
                     linestyle='-',
                     linewidth=2.5,
                     markersize=10,
                     label=film,
                     color=film_colors[i],
                     markerfacecolor='white',
                     markeredgewidth=1.5)

ax2.legend(loc='best', fontsize=10, frameon=True, shadow=True)
plt.tight_layout()

# Save and display visualization
norm_output_path = 'blockbuster_results/normalized_revenue_decay.png'
plt.savefig(norm_output_path, dpi=300, bbox_inches='tight')
print(f"Normalized revenue decay graph saved to '{norm_output_path}'")
plt.show()

# =============================================
# 3. EXPONENTIAL DECAY MODELS VISUALIZATION
# =============================================
if decay_models:
    print("\nCreating exponential decay models visualization...")
    fig3, ax3 = plt.subplots(figsize=(12, 7))
    ax3.set_title('Exponential Decay Models', fontsize=18, fontweight='bold')
    ax3.set_xlabel('Weeks Since Release', fontsize=14)
    ax3.set_ylabel('Weekend Gross (£ Millions)', fontsize=14)
    ax3.set_ylim(0, 14)
    ax3.set_yticks(range(0, 15, 2))
    ax3.set_xticks(range(1, 13))
    ax3.grid(True, linestyle='--', alpha=0.3)
    
    # Plot actual data and models
    for i, film in enumerate(films):
        if film in decay_models:
            data = decay_models[film]
            weekly = normalized_data[film]
            
            # Plot actual data
            ax3.plot(weekly['Week'], 
                     weekly['Gross (£M)'], 
                     marker=markers[i % len(markers)],
                     linestyle='',
                     markersize=10,
                     label=f'{film} (Actual)',
                     color=film_colors[i],
                     markerfacecolor='white',
                     markeredgewidth=1.5)
            
            # Plot smooth decay curve
            model = data['model']['model']
            weeks_smooth = np.linspace(1, 12, 100)
            revenue_smooth = model(weeks_smooth) / 1_000_000
            ax3.plot(weeks_smooth, revenue_smooth, 
                     '--', 
                     color=film_colors[i],
                     linewidth=2,
                     alpha=0.8,
                     label=f'{film} Model')
    
    ax3.legend(loc='best', fontsize=9, ncol=2, frameon=True, shadow=True)
    plt.tight_layout()
    
    # Save and display visualization
    model_output_path = 'blockbuster_results/decay_models.png'
    plt.savefig(model_output_path, dpi=300, bbox_inches='tight')
    print(f"Exponential decay models saved to '{model_output_path}'")
    plt.show()

    # =============================================
    # 4. HALF-LIFE COMPARISON CHART
    # =============================================
    print("\nCreating half-life comparison chart...")
    half_lives = {film: data['model']['half_life'] for film, data in decay_models.items()}
    sorted_films = sorted(half_lives.items(), key=lambda x: x[1], reverse=True)
    
    fig4, ax4 = plt.subplots(figsize=(10, 6))
    ax4.set_title('Revenue Half-Life Comparison', fontsize=16, fontweight='bold')
    bars = ax4.barh([f[0] for f in sorted_films], [f[1] for f in sorted_films], 
             color=[film_colors[films.index(f[0])] for f in sorted_films])
    ax4.set_xlabel('Weeks Until 50% Revenue Drop', fontsize=12)
    ax4.grid(axis='x', linestyle='--', alpha=0.3)
    
    # Add value labels
    for bar in bars:
        width = bar.get_width()
        ax4.text(width + 0.1, bar.get_y() + bar.get_height()/2, 
                 f'{width:.1f} weeks', 
                 ha='left', va='center')
    
    plt.tight_layout()
    half_life_path = 'blockbuster_results/half_life_comparison.png'
    plt.savefig(half_life_path, dpi=300, bbox_inches='tight')
    print(f"Half-life comparison saved to '{half_life_path}'")
    plt.show()

# =============================================
# PERFORMANCE SUMMARY
# =============================================
if performance_summary:
    print("\nPERFORMANCE SUMMARY")
    print("=" * 70)
    
    # Create DataFrame for summary
    summary_df = pd.DataFrame(performance_summary)
    
    # Format values for display
    formatted_df = summary_df.copy()
    formatted_df['Week 1 Gross (£M)'] = formatted_df['Week 1 Gross (£M)'].apply(
        lambda x: f"£{x:.2f}M" if not np.isnan(x) else "N/A")
    formatted_df['Week 2 Gross (£M)'] = formatted_df['Week 2 Gross (£M)'].apply(
        lambda x: f"£{x:.2f}M" if not np.isnan(x) else "N/A")
    formatted_df['Decay (%)'] = formatted_df['Decay (%)'].apply(
        lambda x: f"{x:.1f}%" if not np.isnan(x) else "N/A")
    formatted_df['Total Gross (£M)'] = formatted_df['Total Gross (£M)'].apply(
        lambda x: f"£{x:.2f}M" if not np.isnan(x) else "N/A")
    
    # Print formatted table
    print(formatted_df.to_string(index=False))
    
    # Save summary to CSV
    summary_df.to_csv('blockbuster_results/performance_summary.csv', index=False)
    print(f"\nPerformance summary saved to 'blockbuster_results/performance_summary.csv'")
    
    # Print key insights
    print("\nKEY INSIGHTS:")
    for film in films:
        film_data = next((item for item in performance_summary if item['Film'] == film), None)
        if film_data and not np.isnan(film_data.get('Decay (%)', np.nan)):
            decay = film_data['Decay (%)']
            total = film_data['Total Gross (£M)']
            
            if decay > 60:
                trend = "VERY STEEP"
            elif decay > 40:
                trend = "steep"
            else:
                trend = "moderate"
                
            print(f"- {film}: {trend} decay ({decay:.1f}% drop from Week 1 to Week 2), "
                  f"totaled £{total:.2f}M")
else:
    print("\nWarning: No performance data available")

print("\n" + "=" * 60)
print("  ANALYSIS COMPLETE")
print("=" * 60)

# Display saved images in notebook output
if os.path.exists('blockbuster_results'):
    print("\nDisplaying saved visualizations:")
    for plot_name in ['revenue_decay.png', 'normalized_revenue_decay.png', 
                     'decay_models.png', 'half_life_comparison.png']:
        plot_path = os.path.join('blockbuster_results', plot_name)
        if os.path.exists(plot_path):
            print(f"\n{plot_name}:")
            display(Image(filename=plot_path))
        else:
            print(f"\n⚠️ {plot_name} not found")
else:
    print("\n⚠️ Visualization directory not created - check for errors")