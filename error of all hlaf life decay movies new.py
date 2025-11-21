import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np
from scipy.optimize import curve_fit
import seaborn as sns
from matplotlib.ticker import ScalarFormatter
import warnings
import datetime

# Suppress curve_fit warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)

# ----------------------------
# EXPONENTIAL DECAY FUNCTIONS (ROBUST)
# ----------------------------
def exponential_decay(x, a, b):
    """Exponential decay function: y = a * e^(-b*x)"""
    return a * np.exp(-b * x)

def fit_exponential_decay(weeks, revenue, min_weeks):
    """Robust exponential decay model fitting with data smoothing and validation"""
    try:
        # Skip films with insufficient variation (flat revenue)
        if np.std(revenue) < 0.1 * np.mean(revenue):
            return None
            
        # Data smoothing to reduce noise
        smoothed_revenue = revenue.copy()
        if len(revenue) > 3:
            for i in range(1, len(revenue)-1):
                smoothed_revenue[i] = np.mean(revenue[i-1:i+2])
        
        # Smart initial parameter estimation
        if revenue[0] < 1000:  # Very small openings
            p0 = [revenue[0], 1.0]  # Assume faster decay
        else:
            # Estimate decay rate from week1-week2 drop
            if len(revenue) > 1 and revenue[1] > 0 and revenue[0] > 0:
                decay_rate = -np.log(revenue[1] / revenue[0])
                # Constrain to reasonable values
                decay_rate = max(0.1, min(decay_rate, 2.0))
                p0 = [revenue[0], decay_rate]
            else:
                p0 = [revenue[0], 0.5]  # Default moderate decay
        
        # Robust curve fitting with realistic constraints
        params, cov = curve_fit(
            exponential_decay,
            weeks,
            smoothed_revenue,
            p0=p0,
            bounds=([0.1, 0.01], [np.inf, 5]),  # Realistic bounds
            method='trf',  # Trust Region Reflective algorithm
            max_nfev=5000
        )
        
        # Calculate R-squared
        predictions = exponential_decay(weeks, *params)
        residuals = revenue - predictions
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((revenue - np.mean(revenue))**2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        
        # Calculate half-life with error propagation
        b = params[1]
        perr = np.sqrt(np.diag(cov))
        b_error = perr[1]
        half_life = np.log(2) / b
        half_life_err = (np.log(2) / (b**2)) * b_error
        
        # Validation checks
        if r_squared < 0.6:   # Poor model fit
            return None
        if half_life > 20:    # Unrealistically long half-life
            return None
        if b < 0.01:          # Unrealistically slow decay
            return None
        if half_life_err > half_life:  # Error larger than value
            return None
            
        return {
            'half_life': half_life,
            'half_life_error': half_life_err,
            'r_squared': r_squared
        }
    except Exception as e:
        # Print error details for debugging
        print(f"⚠️ Fit failed: {str(e)}")
        return None

# ----------------------------
# DATA PROCESSING
# ----------------------------
def load_and_clean_data(filepath):
    """Load and clean box office data"""
    print("Loading box office data...")
    df = pd.read_csv(filepath)
    
    # Clean financial columns
    for col in ['Total Gross to date', 'Weekend Gross']:
        df[col] = (df[col].astype(str)
                    .str.replace(r'[^\d.]', '', regex=True)
                    .replace('', '0')
                    .astype(float))
    
    # Convert and sort dates
    df['Weekend_Date'] = pd.to_datetime(df['Weekend_Date'], errors='coerce')
    df = df.dropna(subset=['Weekend_Date']).sort_values(['Film', 'Weekend_Date'])
    
    return df

def process_film(film_name, group, min_weeks=3, min_opening=100000):
    """Process data for a single film with enhanced validation"""
    group = group.copy()
    start_date = group['Weekend_Date'].min()
    group['Week'] = ((group['Weekend_Date'] - start_date).dt.days // 7 + 1)
    
    # Aggregate weekly gross
    weekly = group.groupby('Week')['Weekend Gross'].sum().reset_index()
    weekly = weekly[weekly['Week'] <= 12]  # Focus on first 12 weeks
    
    weeks_count = len(weekly)
    
    # Get week 1 gross if available
    if 1 in weekly['Week'].values:
        week1_gross = weekly[weekly['Week'] == 1]['Weekend Gross'].values[0]
    else:
        week1_gross = 0
    
    total_gross = group['Total Gross to date'].max()
    
    # Validate data quality
    if weeks_count == 0 or total_gross < week1_gross:  # Impossible scenarios
        return None
    
    # Determine data status
    if weeks_count < min_weeks:
        status = 'Insufficient'
    elif weeks_count == min_weeks:
        status = 'Preliminary'
    else:
        status = 'Complete'
    
    # Skip low-grossing films
    if week1_gross < min_opening:
        return None
    
    result = {
        'Film': film_name,
        'Weeks': weeks_count,
        'Week 1 Gross (£M)': week1_gross / 1_000_000,
        'Total Gross (£M)': total_gross / 1_000_000,
        'Data Status': status,
        'Latest Date': group['Weekend_Date'].max().strftime('%Y-%m-%d')
    }
    
    # Fit model only if enough data exists
    if weeks_count >= min_weeks:
        decay_model = fit_exponential_decay(
            weekly['Week'].values, 
            weekly['Weekend Gross'].values,
            min_weeks
        )
        if decay_model:
            result.update({
                'Half-Life (weeks)': decay_model['half_life'],
                'Half-Life Error': decay_model['half_life_error'],
                'R-squared': decay_model['r_squared']
            })
            return result
    
    # Add placeholder for films without model
    result.update({
        'Half-Life (weeks)': np.nan,
        'Half-Life Error': np.nan,
        'R-squared': np.nan
    })
    return result

# ----------------------------
# VISUALIZATION FUNCTIONS
# ----------------------------
def plot_top_films(top_films):
    """Visualize top films by revenue half-life with improved formatting"""
    if top_films.empty:
        print("No films available for visualization")
        return
    
    plt.figure(figsize=(12, 8))
    sns.set_style("whitegrid")
    top_films = top_films.sort_values('Half-Life (weeks)', ascending=True)
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(top_films)))
    max_hl = top_films['Half-Life (weeks)'].max() * 1.3
    
    # Plot bars with error bars
    for i, (_, row) in enumerate(top_films.iterrows()):
        plt.barh(
            y=i,
            width=row['Half-Life (weeks)'],
            xerr=row['Half-Life Error'],
            color=colors[i],
            alpha=0.85,
            capsize=5
        )
    
    # Formatting
    plt.yticks(range(len(top_films)), top_films['Film'], fontsize=10)
    plt.title(f'Top Films by Revenue Half-Life (Updated: {datetime.date.today()})', fontsize=18, pad=20)
    plt.xlabel('Half-Life (Weeks)', fontsize=14)
    plt.xlim(0, max_hl)
    
    # Add value labels with improved positioning
    for i, (_, row) in enumerate(top_films.iterrows()):
        text = f"{row['Half-Life (weeks)']:.1f} ± {row['Half-Life Error']:.1f}"
        plt.text(
            row['Half-Life (weeks)'] + max_hl * 0.02,  # Dynamic offset
            i,
            text,
            va='center',
            fontsize=9,
            bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=2)
        )
    
    plt.tight_layout()
    plt.savefig('blockbuster_results/top_films_half_life.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_half_life_vs_gross(filtered_results, top_films):
    """Visualize relationship between half-life and total gross"""
    if filtered_results.empty or top_films.empty:
        print("Insufficient data for visualization")
        return
    
    plt.figure(figsize=(12, 8))
    ax = sns.scatterplot(
        data=filtered_results,
        x='Half-Life (weeks)',
        y='Total Gross (£M)',
        size='Week 1 Gross (£M)',
        sizes=(30, 300),
        alpha=0.7,
        color='steelblue',
        edgecolor='w',
        linewidth=0.5
    )
    
    # Highlight top films
    top_film_names = top_films['Film'].tolist()
    top_points = filtered_results[filtered_results['Film'].isin(top_film_names)]
    sns.scatterplot(
        data=top_points,
        x='Half-Life (weeks)',
        y='Total Gross (£M)',
        s=120,
        color='red',
        alpha=1,
        edgecolor='k',
        linewidth=1,
        label='Top Films'
    )
    
    # Add regression line
    sns.regplot(
        data=filtered_results,
        x='Half-Life (weeks)',
        y='Total Gross (£M)',
        scatter=False,
        color='darkred',
        line_kws={'alpha': 0.5, 'linestyle': '--'}
    )
    
    # Add labels with simplified positioning
    for _, row in top_points.iterrows():
        plt.text(
            row['Half-Life (weeks)'] + 0.05,  # Small horizontal offset
            row['Total Gross (£M)'] + 0.2,    # Small vertical offset
            row['Film'],
            fontsize=9,
            alpha=0.9,
            bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=2)
        )
    
    plt.title('Revenue Half-Life vs. Total Box Office Earnings', fontsize=18)
    plt.xlabel('Revenue Half-Life (weeks)', fontsize=14)
    plt.ylabel('Total Gross (£ Millions)', fontsize=14)
    plt.legend(title='Film Status')
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig('blockbuster_results/half_life_vs_gross.png', dpi=300)
    plt.show()

def plot_performance_categories(filtered_results):
    """Visualize performance by category"""
    if filtered_results.empty:
        print("No data for performance categories")
        return None
    
    # Define category order
    category_order = [
        'Poor (0-1.5 wks)',
        'Average (1.5-2.0 wks)',
        'Good (2.0-2.5 wks)',
        'Excellent (>2.5 wks)'
    ]
    
    # Create performance categories
    filtered_results['Performance Category'] = pd.cut(
        filtered_results['Half-Life (weeks)'],
        bins=[0, 1.5, 2.0, 2.5, float('inf')],
        labels=category_order,
        right=False
    )
    
    # Calculate category statistics
    category_stats = filtered_results.groupby('Performance Category', observed=False).agg({
        'Total Gross (£M)': ['mean', 'median', 'count'],
        'Half-Life (weeks)': 'mean'
    }).reset_index()
    
    # Convert to categorical for proper ordering
    filtered_results['Performance Category'] = pd.Categorical(
        filtered_results['Performance Category'],
        categories=category_order,
        ordered=True
    )
    
    # Visualize
    plt.figure(figsize=(10, 6))
    sns.boxplot(
        x='Performance Category',
        y='Total Gross (£M)',
        data=filtered_results,
        palette='Set2',
        showfliers=False,
        order=category_order
    )
    
    # Add correct mean values from category_stats
    for i, category in enumerate(category_order):
        cat_data = category_stats[category_stats['Performance Category'] == category]
        if not cat_data.empty:
            mean_val = cat_data[('Total Gross (£M)', 'mean')].values[0]
            plt.text(
                i, 
                mean_val + 0.5, 
                f'£{mean_val:.1f}M', 
                ha='center', 
                va='bottom', 
                fontsize=10, 
                color='darkred', 
                weight='bold',
                bbox=dict(facecolor='white', alpha=0.7, pad=3)
            )
    
    plt.title('Total Gross by Film Performance Category', fontsize=16)
    plt.xlabel('Performance Category', fontsize=12)
    plt.ylabel('Total Gross (£ Millions)', fontsize=12)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('blockbuster_results/category_performance.png', dpi=300)
    plt.show()
    
    return category_stats

# ----------------------------
# FIT ERROR ANALYSIS
# ----------------------------
def generate_fit_error_table(filtered_results):
    """Generate table of films with highest fit errors relative to revenue"""
    if filtered_results.empty:
        print("No data for fit error analysis")
        return None
    
    # Calculate relative error percentage
    filtered_results['Relative Error (%)'] = (
        filtered_results['Half-Life Error'] / 
        filtered_results['Half-Life (weeks)']
    ) * 100
    
    # Create error categories
    filtered_results['Fit Quality'] = pd.cut(
        filtered_results['Relative Error (%)'],
        bins=[0, 10, 20, 50, 100, float('inf')],
        labels=[
            'Excellent (<10%)',
            'Good (10-20%)',
            'Moderate (20-50%)',
            'Poor (50-100%)',
            'Unreliable (>100%)'
        ],
        right=False
    )
    
    # Get films with highest relative errors
    high_error_films = filtered_results.sort_values(
        'Relative Error (%)', 
        ascending=False
    ).head(10)
    
    # Print table
    print("\n" + "="*70)
    print("FILMS WITH HIGHEST EXPONENTIAL FIT ERRORS (RELATIVE TO REVENUE):")
    print("="*70)
    print(high_error_films[[
        'Film', 
        'Half-Life (weeks)', 
        'Half-Life Error',
        'Relative Error (%)',
        'R-squared',
        'Fit Quality'
    ]].to_string(index=False))
    
    # Generate histogram of fit quality
    plt.figure(figsize=(10, 6))
    quality_counts = filtered_results['Fit Quality'].value_counts().sort_index()
    quality_counts.plot(kind='bar', color='skyblue', edgecolor='black')
    plt.title('Distribution of Exponential Fit Quality', fontsize=16)
    plt.xlabel('Fit Quality Category', fontsize=12)
    plt.ylabel('Number of Films', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, count in enumerate(quality_counts):
        plt.text(i, count + 0.5, str(count), 
                ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('blockbuster_results/fit_quality_distribution.png', dpi=300)
    plt.show()
    
    return filtered_results

# ----------------------------
# REPORTING FUNCTIONS
# ----------------------------
def generate_watchlist(results_df, min_opening=1.0):
    """Identify promising new releases to watch"""
    watchlist = results_df[
        (results_df['Data Status'].isin(['Insufficient', 'Preliminary'])) &
        (results_df['Week 1 Gross (£M)'] > min_opening)
    ]
    return watchlist.sort_values('Week 1 Gross (£M)', ascending=False)

def print_correlation_analysis(filtered_results):
    """Calculate and print key correlations with insights"""
    if filtered_results.empty:
        print("No data for correlation analysis")
        return
    
    corr_half_life_gross = filtered_results['Half-Life (weeks)'].corr(filtered_results['Total Gross (£M)'])
    corr_half_life_opening = filtered_results['Half-Life (weeks)'].corr(filtered_results['Week 1 Gross (£M)'])
    
    print("\n" + "="*50)
    print("CORE PERFORMANCE CORRELATIONS:")
    print("="*50)
    print(f"Half-Life vs. Total Gross: {corr_half_life_gross:.3f}")
    print(f"Half-Life vs. Opening Gross: {corr_half_life_opening:.3f}")
    print("\nINSIGHTS:")
    if corr_half_life_gross > 0.2:
        print("- Films with longer revenue half-lives tend to earn significantly more")
    elif corr_half_life_gross < -0.2:
        print("- Films with shorter half-lives earn more (front-loaded releases)")
    else:
        print("- Little correlation between staying power and total gross")
    
    if abs(corr_half_life_opening) < 0.1:
        print("- Opening weekend size has little correlation with staying power")
    elif corr_half_life_opening > 0.2:
        print("- Bigger openings correlate with longer staying power")
    elif corr_half_life_opening < -0.2:
        print("- Bigger openings correlate with shorter staying power")

# ----------------------------
# MAIN EXECUTION
# ----------------------------
def main():
    # Configuration
    DATA_PATH = r"C:\Users\pawar\OneDrive\Desktop\python.py data combining\combined_bfi_reports.csv" ## In your dashboard code's __main__ section:
    OUTPUT_DIR = 'blockbuster_results'
    
    # Setup environment
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    start_time = datetime.datetime.now()
    print(f"Analysis started at {start_time.strftime('%Y-%m-%d %H:%M')}")
    
    try:
        # Load and clean data
        df = load_and_clean_data(DATA_PATH)
        print(f"Loaded {len(df)} records")
        
        # Process all films
        film_results = []
        film_count = 0
        for film_name, film_group in df.groupby('Film'):
            film_data = process_film(film_name, film_group, min_weeks=3, min_opening=100000)
            if film_data:
                film_results.append(film_data)
                film_count += 1
        
        results_df = pd.DataFrame(film_results)
        print(f"Processed {film_count} films")
        
        # Save raw results
        results_df.to_csv(os.path.join(OUTPUT_DIR, 'all_films_analysis.csv'), index=False)
        print("Saved full analysis data")
        
        # Filter films for detailed analysis
        analysis_df = results_df[
            (results_df['Data Status'] == 'Complete') &
            (results_df['R-squared'] > 0.7) &
            (results_df['Total Gross (£M)'] > 0.5) &
            (results_df['Half-Life Error'] < 1.0) &  # Reasonable error
            (results_df['Half-Life (weeks)'] < 10)  # Realistic values
        ].copy()
        print(f"{len(analysis_df)} films qualified for detailed analysis")
        
        # Generate insights if we have data
        if not analysis_df.empty:
            # Get top films (min £1M gross)
            top_films = analysis_df[
                analysis_df['Total Gross (£M)'] > 1.0
            ].sort_values('Half-Life (weeks)', ascending=False).head(15)
            
            print(f"Found {len(top_films)} top films")
            
            # Generate visualizations
            plot_top_films(top_films)
            plot_half_life_vs_gross(analysis_df, top_films)
            category_stats = plot_performance_categories(analysis_df)
            
            # Print reports
            print_correlation_analysis(analysis_df)
            
            # NEW: Generate fit error analysis
            fit_error_results = generate_fit_error_table(analysis_df)
            
            # Print top films table
            print("\n" + "="*50)
            print("TOP FILMS BY REVENUE STAYING POWER:")
            print("="*50)
            print(top_films[['Film', 'Half-Life (weeks)', 'Total Gross (£M)', 'Data Status', 'Latest Date']]
                .sort_values('Half-Life (weeks)', ascending=False)
                .to_string(index=False))
            
            # Print category stats
            if category_stats is not None:
                print("\n" + "="*50)
                print("PERFORMANCE CATEGORY SUMMARY:")
                print("="*50)
                print(category_stats.to_string(index=False))
        
        # Generate watchlist of new releases
        watchlist = generate_watchlist(results_df)
        if not watchlist.empty:
            print("\n" + "="*50)
            print("PROMISING NEW RELEASES (WATCHLIST):")
            print("="*50)
            print(watchlist[['Film', 'Week 1 Gross (£M)', 'Data Status', 'Latest Date']]
                .to_string(index=False))
    
    except Exception as e:
        print(f"\n⚠️ CRITICAL ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
    
    finally:
        end_time = datetime.datetime.now()
        duration = end_time - start_time
        print("\n" + "="*50)
        print(f"Analysis completed at {end_time.strftime('%Y-%m-%d %H:%M')}")
        print(f"Duration: {duration.total_seconds():.1f} seconds")
        print(f"Results saved to: {os.path.abspath(OUTPUT_DIR)}")
        print("="*50)

if __name__ == "__main__":
    main()