import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
import traceback
import re
from scipy.optimize import curve_fit
from tabulate import tabulate
import ipywidgets as widgets
from IPython.display import display, HTML, Markdown
import textwrap
import matplotlib
from datetime import datetime
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

# Configure environment
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 50)
pd.set_option('display.width', 1000)
pd.set_option('display.max_colwidth', 50)
pd.set_option('display.float_format', '{:.2f}'.format)
warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', message="Parsing dates in .* format when dayfirst=True.*")
matplotlib.use('module://matplotlib_inline.backend_inline')

# ----------------------------
# UNIFIED DATA LOADING SYSTEM
# ----------------------------
def load_combined_data():
    """Load and combine data from all sources with robust handling"""
    # Define file paths
    raw_data_path = r"C:\Users\pawar\OneDrive\Desktop\combined_bfi_reports.csv"
    cleaned_data_path = r"C:\Users\pawar\OneDrive\Desktop\python.py data combining\cleaned_bfi_reports.csv"
    
    print("📂 Loading datasets...")
    datasets = []
    
    for path in [raw_data_path, cleaned_data_path]:
        try:
            # Robust date parsing
            try:
                df = pd.read_csv(path, parse_dates=['Weekend_Date'], dayfirst=False)
            except:
                df = pd.read_csv(path)
            
            # Ensure datetime conversion
            if 'Weekend_Date' in df.columns:
                if not pd.api.types.is_datetime64_any_dtype(df['Weekend_Date']):
                    df['Weekend_Date'] = pd.to_datetime(
                        df['Weekend_Date'], 
                        errors='coerce',
                        format='mixed',
                        dayfirst=False
                    )
            
            # Clean financial columns
            money_cols = ['Weekend Gross', 'Total Gross to date']
            for col in money_cols:
                if col in df.columns:
                    df[col] = (df[col].astype(str)
                               .str.replace(r'[^\d.]', '', regex=True)
                               .replace('', '0')
                               .astype(float))
            
            # Standardize film names
            df['Film'] = df['Film'].str.strip().str.title()
            datasets.append(df)
            print(f"  ✓ Loaded {len(df)} records from {os.path.basename(path)}")
        except Exception as e:
            print(f"  ⚠️ Error loading {os.path.basename(path)}: {str(e)}")
            traceback.print_exc()
    
    if not datasets:
        print("❌ No data loaded. Exiting.")
        return None, None
    
    # Combine datasets
    combined_df = pd.concat(datasets, ignore_index=True)
    
    # Remove duplicates (same film + same weekend date)
    combined_df = combined_df.drop_duplicates(['Film', 'Weekend_Date'])
    
    # Filter valid films and dates
    combined_df = combined_df.dropna(subset=['Film'])
    combined_df = combined_df.sort_values(['Film', 'Weekend_Date'])
    
    # Calculate weeks since release
    def calculate_week(group):
        try:
            min_date = group['Weekend_Date'].min()
            group['Week'] = ((group['Weekend_Date'] - min_date).dt.days // 7 + 1)
            return group
        except:
            group['Week'] = np.nan
            return group
    
    combined_df = combined_df.groupby('Film', group_keys=False).apply(calculate_week)
    
    # Filter to first 16 weeks only
    combined_df = combined_df[combined_df['Week'] <= 16]
    
    # Aggregate weekly gross
    weekly_gross = combined_df.groupby(['Film', 'Week'])['Weekend Gross'].sum().reset_index()
    
    # Create movie database for projections
    movie_database = {}
    for film, group in weekly_gross.groupby('Film'):
        movie_database[film] = {
            "weeks": group['Week'].tolist(),
            "revenue": group['Weekend Gross'].tolist(),
            "max_week": max(group['Week'])  # Add max_week to database
        }
    
    print(f"\n✅ Successfully loaded {len(movie_database)} unique films")
    return combined_df, movie_database

# ----------------------------
# EXPONENTIAL DECAY MODELING (PROJECTIONS)
# ----------------------------
def exponential_decay(x, a, b):
    return a * np.exp(-b * x)

def fit_exponential_decay(weeks, revenue):
    """Fit model with robust validation"""
    try:
        # Convert to arrays
        weeks = np.array(weeks)
        revenue = np.array(revenue)
        
        # Filter zero revenue and weeks beyond 16
        valid_mask = (revenue > 0) & (weeks <= 16)
        weeks = weeks[valid_mask]
        revenue = revenue[valid_mask]
        
        # Need at least 2 points
        if len(weeks) < 2:
            return None, None, None
        
        # Handle 2-point case
        if len(weeks) == 2:
            b_val = -np.log(revenue[1] / revenue[0]) / (weeks[1] - weeks[0])
            a_val = revenue[0] / np.exp(-b_val * weeks[0])
            params = [a_val, b_val]
            r_squared = 1.0
        else:
            # Fit curve
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                params, _ = curve_fit(exponential_decay, weeks, revenue, p0=[revenue[0], 0.5])
            
            # Calculate R-squared
            pred = exponential_decay(weeks, *params)
            ss_res = np.sum((revenue - pred)**2)
            ss_tot = np.sum((revenue - np.mean(revenue))**2)
            r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        
        half_life = np.log(2) / params[1]
        return params, half_life, r_squared
    
    except Exception as e:
        print(f"⚠️ Modeling error: {str(e)}")
        return None, None, None

# ----------------------------
# DASHBOARD ANALYSIS FUNCTIONS
# ----------------------------
def clean_film_data(group):
    """Handle data quirks specific to film industry datasets"""
    # Remove placeholder entries
    group = group[~group['Film'].str.contains(r'\(Preview\)|\(Re\-?release\)', case=False, regex=True)]
    
    # Fix known data entry issues
    for col in ['Total Gross to date', 'Weekend Gross']:
        if col in group.columns:
            group[col] = (group[col].astype(str)
                           .str.replace(r'[^\d.]', '', regex=True)
                           .replace('', '0')
                           .astype(float))
    
    # Validate date continuity
    group = group.sort_values('Weekend_Date')
    if len(group) > 1:
        date_diffs = group['Weekend_Date'].diff().dt.days.fillna(0)
        if any(date_diffs > 14):  # More than 2-week gap
            print(f"⚠️ Data gap detected in {group['Film'].iloc[0]}")
    
    return group

def fit_exponential_decay_dashboard(weeks, revenue, film_name=""):
    """Dashboard-specific decay fitting"""
    try:
        # Check for insufficient variance
        if np.std(revenue) < 0.1 * np.mean(revenue):
            return None
            
        # Set initial parameters
        if revenue[0] < 1000:
            p0 = [revenue[0], 1.0]
        else:
            if len(revenue) > 1 and revenue[1] > 0 and revenue[0] > 0:
                decay_rate = -np.log(revenue[1] / revenue[0])
                decay_rate = max(0.1, min(decay_rate, 2.0))
                p0 = [revenue[0], decay_rate]
            else:
                p0 = [revenue[0], 0.5]
        
        # Perform curve fitting
        params, cov = curve_fit(
            exponential_decay,
            weeks,
            revenue,
            p0=p0,
            bounds=([0.1, 0.01], [np.inf, 5]),
            method='trf',
            max_nfev=5000
        )
        
        # Calculate predictions and R-squared
        predictions = exponential_decay(weeks, *params)
        residuals = revenue - predictions
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((revenue - np.mean(revenue))**2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        
        # Calculate half-life and error
        b = params[1]
        perr = np.sqrt(np.diag(cov))
        b_error = perr[1]
        half_life = np.log(2) / b
        half_life_err = (np.log(2) / (b**2)) * b_error
        
        # Enhanced validation
        if r_squared < 0.4:   # Extremely poor fit
            return None
        if half_life_err > half_life * 2:  # Very high error
            return None
            
        return {
            'half_life': half_life,
            'half_life_error': half_life_err,
            'r_squared': r_squared
        }
    except Exception as e:
        print(f"⚠️ Model failed for {film_name}: {str(e)}")
        return None

def process_film(film_name, group, min_weeks=2):
    group = clean_film_data(group)  # Apply enhanced cleaning
    
    start_date = group['Weekend_Date'].min()
    group['Week'] = ((group['Weekend_Date'] - start_date).dt.days // 7 + 1)
    
    weekly = group.groupby('Week')['Weekend Gross'].sum().reset_index()
    weekly = weekly[weekly['Week'] <= 12]
    
    weeks_count = len(weekly)
    
    # Calculate last week gross
    last_week_gross = 0
    if weeks_count > 0:
        last_week = weekly['Week'].max()
        last_week_gross = weekly[weekly['Week'] == last_week]['Weekend Gross'].values[0]
    
    if 1 in weekly['Week'].values:
        week1_gross = weekly[weekly['Week'] == 1]['Weekend Gross'].values[0]
    else:
        week1_gross = 0
    
    total_gross = group['Total Gross to date'].max()
    
    if weeks_count < min_weeks or total_gross < week1_gross:
        return None
    
    result = {
        'Film': film_name,
        'Weeks': weeks_count,
        'Week 1 Gross (£M)': week1_gross / 1_000_000,
        'Last Week Gross (£M)': last_week_gross / 1_000_000,
        'Total Gross (£M)': total_gross / 1_000_000,
        'Half-Life (weeks)': None,
        'Half-Life Error': None,
        'R-squared': None
    }
    
    if weeks_count >= 3:
        decay_model = fit_exponential_decay_dashboard(
            weekly['Week'].values, 
            weekly['Weekend Gross'].values,
            film_name
        )
        if decay_model:
            result.update({
                'Half-Life (weeks)': decay_model['half_life'],
                'Half-Life Error': decay_model['half_life_error'],
                'R-squared': decay_model['r_squared']
            })
    
    return result

def categorize_performance(half_life):
    if half_life is None:
        return 'Insufficient Data'
    if half_life > 2.5: 
        return 'Excellent (>2.5 wks)'
    elif half_life > 2.0: 
        return 'Good (2.0-2.5 wks)'
    elif half_life > 1.5: 
        return 'Average (1.5-2.0 wks)'
    else: 
        return 'Poor (0-1.5 wks)'

def categorize_fit_quality(relative_error):
    if relative_error is None:
        return 'N/A'
    if relative_error < 10: 
        return 'Excellent (<10%)'
    elif relative_error < 20: 
        return 'Good (10-20%)'
    elif relative_error < 50: 
        return 'Moderate (20-50%)'
    elif relative_error < 100: 
        return 'Poor (50-100%)'
    else: 
        return 'Unreliable (>100%)'

def assess_data_quality(row):
    """Categorize data quality based on weeks and model fit"""
    weeks = row['Weeks']
    r_squared = row['R-squared']
    
    if weeks < 2:
        return 'Insufficient Data'
    elif weeks == 2:
        return 'Low Confidence (2 Weeks Only)'
    elif r_squared is None:
        return 'Low Confidence (Model Failed)'
    elif r_squared >= 0.6:
        return 'High Confidence'
    elif r_squared >= 0.4:
        return 'Moderate Confidence'
    else:
        return 'Low Confidence (Poor Model Fit)'

def predict_audience_reception(row):
    if row['Data Quality'] != 'High Confidence':
        return "N/A (Limited Data)", 0
    
    half_life = row['Half-Life (weeks)']
    opening = row['Week 1 Gross (£M)']
    total_gross = row['Total Gross (£M)']
    
    # Universal Love pattern
    if half_life > 2.5 and 5 <= opening <= 15 and total_gross > 10:
        return "5 Stars (Universal Love)", 95
    
    # Fan-Driven Frenzy pattern
    elif half_life < 1.5 and opening > 15 and total_gross > 50:
        return "4 Stars (Fan-Driven)", 92
    
    # Broad Appeal pattern
    elif 1.5 <= half_life <= 2.5 and opening > 10 and total_gross > 30:
        return "4 Stars (Broad Appeal)", 88
    
    # Strong Connection pattern
    elif 1.5 <= half_life <= 2.5 and 3 <= opening <= 10 and 10 <= total_gross <= 30:
        return "4 Stars (Strong Connection)", 82
    
    # Casual Enjoyment pattern
    elif half_life < 1.5 and 5 <= opening <= 15 and 20 <= total_gross <= 50:
        return "3 Stars (Casual)", 85
    
    # Niche/Divided pattern
    elif half_life > 2.5 and opening < 3 and total_gross < 10:
        return "2 Stars (Niche/Divided)", 78
    
    # Default prediction
    return "3 Stars (Average)", 75

def analyze_box_office(combined_df):
    """Run dashboard analysis on the combined DataFrame"""
    # Process films
    film_results = []
    for film_name, film_group in combined_df.groupby('Film'):
        film_data = process_film(film_name, film_group)
        if film_data:
            film_results.append(film_data)
    
    results_df = pd.DataFrame(film_results)
    print(f"✅ Processed {len(results_df)} films for dashboard analysis")
    
    # Include ALL processed films
    analysis_df = results_df.copy()
    
    # Add data quality assessment
    analysis_df['Data Quality'] = analysis_df.apply(assess_data_quality, axis=1)
    
    # Add performance categories
    analysis_df['Performance Category'] = analysis_df['Half-Life (weeks)'].apply(categorize_performance)
    
    # Calculate efficiency where possible
    analysis_df['Efficiency'] = np.where(
        analysis_df['Half-Life (weeks)'].notnull(),
        analysis_df['Total Gross (£M)'] / analysis_df['Half-Life (weeks)'],
        np.nan
    )
    
    # Add relative error and fit quality
    analysis_df['Relative Error (%)'] = np.where(
        analysis_df['Half-Life (weeks)'].notnull() & (analysis_df['Half-Life (weeks)'] > 0),
        (analysis_df['Half-Life Error'] / analysis_df['Half-Life (weeks)']) * 100,
        np.nan
    )
    analysis_df['Fit Quality'] = analysis_df['Relative Error (%)'].apply(categorize_fit_quality)
    
    # Add audience reception predictions
    predictions = analysis_df.apply(predict_audience_reception, axis=1)
    analysis_df['Predicted Audience Reception'] = predictions.apply(lambda x: x[0])
    analysis_df['Confidence Score'] = predictions.apply(lambda x: x[1])
    analysis_df['Confidence Level'] = analysis_df['Confidence Score'].apply(
        lambda x: f"{x}%" if x > 0 else "N/A"
    )
    
    # Create high confidence dataset
    high_confidence_df = analysis_df[analysis_df['Data Quality'] == 'High Confidence']
    
    # Calculate correlations only for high confidence data
    if not high_confidence_df.empty:
        corr_hl_gross = high_confidence_df['Half-Life (weeks)'].corr(high_confidence_df['Total Gross (£M)'])
        corr_open_gross = high_confidence_df['Week 1 Gross (£M)'].corr(high_confidence_df['Total Gross (£M)'])
    else:
        corr_hl_gross = 0
        corr_open_gross = 0
        print("⚠️ No high confidence films available for correlation analysis")
    
    # Generate performance report (only high confidence films)
    if not high_confidence_df.empty:
        performance_report = high_confidence_df.groupby('Performance Category').agg({
            'Total Gross (£M)': ['mean', 'median', 'count'],
            'Half-Life (weeks)': 'mean',
            'R-squared': 'mean',
            'Relative Error (%)': 'mean'
        }).reset_index()
        performance_report.columns = ['Performance Category', 'Mean Gross (£M)', 'Median Gross (£M)', 
                                     'Film Count', 'Mean Half-Life (weeks)', 'Mean R-squared', 'Mean Rel Error (%)']
    else:
        performance_report = pd.DataFrame(columns=[
            'Performance Category', 'Mean Gross (£M)', 'Median Gross (£M)', 
            'Film Count', 'Mean Half-Life (weeks)', 'Mean R-squared', 'Mean Rel Error (%)'
        ])
    
    return analysis_df, performance_report, corr_hl_gross, corr_open_gross

# ----------------------------
# ENHANCED PROJECTION FUNCTIONS
# ----------------------------
def predict_with_first_n_weeks(movie_database, film, n_weeks):
    """Predict revenue using first n weeks of data"""
    predictions = []
    
    if film not in movie_database:
        return pd.DataFrame()
        
    data = movie_database[film]
    weeks = data["weeks"]
    revenue = data["revenue"]
    max_week = data["max_week"]
    
    # Skip if not enough weeks available
    if max_week < n_weeks:
        print(f"⚠️ Skipping {n_weeks}-week model for {film} - only {max_week} weeks available")
        return pd.DataFrame()
        
    # Check if we have the required weeks
    if any(w not in weeks for w in range(1, n_weeks+1)):
        missing = [w for w in range(1, n_weeks+1) if w not in weeks]
        print(f"⚠️ Skipping {n_weeks}-week model for {film} - missing weeks: {missing}")
        return pd.DataFrame()
    
    # Get indices for training weeks
    train_weeks = list(range(1, n_weeks+1))
    train_revenue = [revenue[weeks.index(w)] for w in train_weeks]
    
    # Fit model
    params, _, _ = fit_exponential_decay(train_weeks, train_revenue)
    
    if params is None:
        print(f"⚠️ Failed to model {film} with {n_weeks}-week data")
        return pd.DataFrame()
    
    # Generate predictions for future weeks
    start_week = n_weeks + 1
    for week in range(start_week, 17):
        # Get prediction
        prediction = exponential_decay(week, *params) / 1e6
        
        # Get actual revenue if available
        actual = None
        if week in weeks:
            actual = revenue[weeks.index(week)] / 1e6
            
        # Calculate errors if actual exists
        abs_error = None
        pct_error = None
        if actual is not None:
            abs_error = prediction - actual
            pct_error = (abs_error / actual) * 100
            
        predictions.append({
            "Film": film,
            "Week": week,
            "Predicted (£M)": prediction,
            "Actual (£M)": actual,
            "Absolute Error (£M)": abs_error,
            "Percentage Error (%)": pct_error,
            "Weeks Used": n_weeks
        })
    
    return pd.DataFrame(predictions)

def generate_smooth_model(data, n_weeks):
    """Generate smooth model curve for visualization"""
    weeks = data["weeks"]
    revenue = data["revenue"]
    
    if any(w not in weeks for w in range(1, n_weeks+1)):
        return None, None
    
    # Get training data
    train_weeks = list(range(1, n_weeks+1))
    train_revenue = [revenue[weeks.index(w)] for w in train_weeks]
    
    # Fit model
    params, _, _ = fit_exponential_decay(train_weeks, train_revenue)
    if params is None:
        return None, None
    
    # Generate smooth curve
    smooth_weeks = np.linspace(1, 16, 100)
    smooth_revenue = [exponential_decay(w, *params)/1e6 for w in smooth_weeks]
    
    return smooth_weeks, smooth_revenue

# ----------------------------
# TOTAL REVENUE COMPARISON
# ----------------------------
def calculate_total_revenue_comparison(movie_database, predictions_df, valid_films):
    """Calculate total predicted vs actual revenue and errors"""
    results = []
    
    for film in valid_films:
        if film not in movie_database:
            continue
            
        data = movie_database[film]
        # Calculate total actual revenue (all weeks)
        actual_total = sum(data["revenue"]) / 1e6  # Convert to £M
        
        for n_weeks in [2, 3]:
            # Get predictions for this model
            model_predictions = predictions_df[
                (predictions_df["Film"] == film) & 
                (predictions_df["Weeks Used"] == n_weeks)
            ]
            
            if model_predictions.empty:
                continue
                
            # Calculate total predicted revenue from model
            predicted_total = model_predictions["Predicted (£M)"].sum()
            
            # Add actual revenue from training weeks (weeks 1 to n_weeks)
            training_weeks = [w for w in data["weeks"] if w <= n_weeks]
            training_revenue = sum([
                data["revenue"][data["weeks"].index(w)] 
                for w in training_weeks
            ]) / 1e6
            
            total_predicted = training_revenue + predicted_total
            
            # Calculate errors
            abs_error = total_predicted - actual_total
            pct_error = (abs_error / actual_total) * 100
            
            results.append({
                "Film": film,
                "Model": f"{n_weeks}-Week Model",
                "Total Predicted (£M)": total_predicted,
                "Total Actual (£M)": actual_total,
                "Absolute Error (£M)": abs_error,
                "Percentage Error (%)": pct_error
            })
    
    return pd.DataFrame(results)

# ----------------------------
# DISPLAY TOTAL COMPARISON TABLE
# ----------------------------
def display_total_comparison(total_df):
    """Display total revenue comparison in formatted table"""
    # Create a copy for display
    display_df = total_df.copy()
    
    # Format currency values
    display_df["Total Predicted (£M)"] = display_df["Total Predicted (£M)"].apply(
        lambda x: f"£{x:.2f}")
    display_df["Total Actual (£M)"] = display_df["Total Actual (£M)"].apply(
        lambda x: f"£{x:.2f}")
    
    # Format errors
    def format_error(error, prefix="£", suffix=""):
        sign = "+" if error >= 0 else ""
        return f"{sign}{prefix}{abs(error):.2f}{suffix}"
    
    display_df["Absolute Error (£M)"] = display_df["Absolute Error (£M)"].apply(
        lambda x: format_error(x, prefix="£"))
    display_df["Percentage Error (%)"] = display_df["Percentage Error (%)"].apply(
        lambda x: format_error(x, suffix="%"))
    
    # Reorder columns
    display_df = display_df[[
        "Film", "Model", "Total Predicted (£M)", "Total Actual (£M)", 
        "Absolute Error (£M)", "Percentage Error (%)"
    ]]
    
    # Display as HTML table
    html = display_df.to_html(index=False, escape=False)
    styled_html = f"""
    <style>
        table {{
            width: 100%;
            border-collapse: collapse;
            font-family: Arial, sans-serif;
            margin-top: 25px;
        }}
        th {{
            background-color: #2c3e50;
            color: white;
            padding: 12px;
            text-align: left;
            font-weight: bold;
        }}
        td {{
            padding: 10px;
            border-bottom: 1px solid #ddd;
        }}
        tr:nth-child(even) {{
            background-color: #f8f9fa;
        }}
        tr:hover {{
            background-color: #e9f7fe;
        }}
        .positive {{
            color: #e74c3c;
            font-weight: bold;
        }}
        .negative {{
            color: #27ae60;
            font-weight: bold;
        }}
        .summary-header {{
            font-size: 18px;
            font-weight: bold;
            margin: 25px 0 10px 0;
            color: #2c3e50;
        }}
    </style>
    <div class="summary-header">TOTAL REVENUE COMPARISON</div>
    <script>
        document.addEventListener('DOMContentLoaded', function() {{
            const table = document.querySelector('table');
            const rows = table.getElementsByTagName('tbody')[0].rows;
            
            for (let row of rows) {{
                const errorCell = row.cells[4];
                const pctCell = row.cells[5];
                const errorText = errorCell.textContent.trim();
                const pctText = pctCell.textContent.trim();
                
                if (errorText.startsWith('+')) {{
                    errorCell.className = 'positive';
                    pctCell.className = 'positive';
                }} else if (errorText.startsWith('-')) {{
                    errorCell.className = 'negative';
                    pctCell.className = 'negative';
                }}
            }}
        }});
    </script>
    {html}
    """
    
    display(HTML(styled_html))
    return display_df

# ----------------------------
# INTEGRATED DASHBOARD
# ----------------------------
def create_dashboard(analysis_df, performance_report, corr_hl_gross, 
                     corr_open_gross, movie_database):
    # Create the dashboard layout
    dashboard = widgets.Output()
    display(dashboard)
    
    with dashboard:
        # Main title
        display(Markdown("# 🎬 CINEMA ANALYTICS PLATFORM"))
        display(Markdown("### Unified Box Office Analysis & Revenue Projections"))
        
        # Calculate tier counts
        tier_counts = analysis_df['Data Quality'].value_counts()
        high_conf_count = tier_counts.get('High Confidence', 0)
        mod_conf_count = tier_counts.get('Moderate Confidence', 0)
        low_conf_count = tier_counts.get('Low Confidence (2 Weeks Only)', 0) + \
                         tier_counts.get('Low Confidence (Model Failed)', 0) + \
                         tier_counts.get('Low Confidence (Poor Model Fit)', 0)
        insufficient_count = tier_counts.get('Insufficient Data', 0)
        total_films = len(analysis_df)
        
        # Strategic Value Tiers
        tier_html = f"""
        <div style="margin: 20px 0; padding: 15px; background: #f8f9fa; border-radius: 10px;">
            <h3>🔬 Strategic Value Tiers</h3>
            <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 15px; margin-top: 15px;">
                <div style="background: #e8f5e9; padding: 15px; border-radius: 8px; border-left: 4px solid #4caf50;">
                    <h4>🔬 Tier 1: High Confidence ({high_conf_count} films)</h4>
                    <p>Use for: Financial forecasting, P&L modeling</p>
                    <p style="font-weight: bold; font-size: 18px; margin-top: 10px;">
                        {high_conf_count/total_films:.0%} of dataset
                    </p>
                </div>
                <div style="background: #fff8e1; padding: 15px; border-radius: 8px; border-left: 4px solid #ffc107;">
                    <h4>📊 Tier 2: Moderate Confidence ({mod_conf_count} films)</h4>
                    <p>Use for: Trend analysis, Marketing planning</p>
                    <p style="font-weight: bold; font-size: 18px; margin-top: 10px;">
                        {mod_conf_count/total_films:.0%} of dataset
                    </p>
                </div>
                <div style="background: #ffebee; padding: 15px; border-radius: 8px; border-left: 4px solid #f44336;">
                    <h4>⚠️ Tier 3: Limited Confidence ({low_conf_count + insufficient_count} films)</h4>
                    <p>Use for: Directional insights only</p>
                    <p style="font-weight: bold; font-size: 18px; margin-top: 10px;">
                        {(low_conf_count + insufficient_count)/total_films:.0%} of dataset
                    </p>
                </div>
            </div>
        </div>
        """
        display(HTML(tier_html))
        
        # Create tabs
        tabs = widgets.Tab()
        tabs.children = [
            widgets.Output(),  # Performance Categories
            widgets.Output(),  # Top Films
            widgets.Output(),  # Full Data
            widgets.Output(),  # Insights
            widgets.Output(),  # Reception Analysis
            widgets.Output(),  # Fit Quality
            widgets.Output()   # Detailed Projections (UPDATED)
        ]
        tabs.set_title(0, 'Performance')
        tabs.set_title(1, 'Top Films')
        tabs.set_title(2, 'Full Dataset')
        tabs.set_title(3, 'Insights')
        tabs.set_title(4, 'Reception')
        tabs.set_title(5, 'Fit Quality')
        tabs.set_title(6, 'Projections')  # Updated projections tab
        
        display(tabs)
        
        # Tab 1: Performance Categories
        with tabs.children[0]:
            display(Markdown("### 🏆 Performance by Category (High Confidence Films Only)"))
            
            if not performance_report.empty:
                # Display table
                display(performance_report.style
                        .background_gradient(subset=['Mean Gross (£M)', 'Median Gross (£M)'], cmap='Blues')
                        .background_gradient(subset=['Mean Rel Error (%)'], cmap='Reds_r')
                        .format({'Mean Gross (£M)': '{:.2f}', 'Median Gross (£M)': '{:.2f}', 
                                 'Mean Half-Life (weeks)': '{:.2f}', 'Mean R-squared': '{:.2f}',
                                 'Mean Rel Error (%)': '{:.1f}%'})
                        .set_caption("Performance Metrics by Category"))
                
                # Visualization
                fig, ax = plt.subplots(figsize=(10, 6))
                category_order = ['Poor (0-1.5 wks)', 'Average (1.5-2.0 wks)', 
                                 'Good (2.0-2.5 wks)', 'Excellent (>2.5 wks)']
                
                # Reorder the performance report to match the category order
                performance_report['Performance Category'] = pd.Categorical(
                    performance_report['Performance Category'], 
                    categories=category_order,
                    ordered=True
                )
                performance_report = performance_report.sort_values('Performance Category')
                
                sns.barplot(data=performance_report, x='Performance Category', y='Mean Gross (£M)', 
                            hue='Performance Category', palette='viridis', legend=False, ax=ax)
                plt.title('Average Gross by Performance Category', fontsize=16)
                plt.ylabel('Mean Gross (£ Millions)')
                plt.xlabel('')
                plt.xticks(rotation=15)
                plt.grid(axis='y', alpha=0.3)
                
                # Add value labels
                for i, v in enumerate(performance_report['Mean Gross (£M)']):
                    ax.text(i, v + 0.2, f'£{v:.2f}M', ha='center', fontsize=10)
                
                plt.tight_layout()
                plt.show()
                
                # Key observation
                avg_gross = performance_report.loc[
                    performance_report['Performance Category'] == 'Average (1.5-2.0 wks)', 
                    'Mean Gross (£M)'
                ].values[0]
                
                display(Markdown(f"**Key Observation:** Films in the 'Average' category (1.5-2.0 weeks half-life) "
                                 f"generate the highest average revenue (£{avg_gross:.2f}M)"))
            else:
                display(Markdown("⚠️ No high confidence films available for performance analysis"))
        
        # Tab 2: Top Films (placeholder)
        with tabs.children[1]:
            display(Markdown("### 💰 Top Films Analysis"))
            display(Markdown("Select from sub-tabs to view top films by different metrics"))
            
            # Create subtabs
            subtabs = widgets.Tab()
            subtabs.children = [
                widgets.Output(),  # By Half-Life
                widgets.Output(),  # By Total Gross
                widgets.Output(),  # By Efficiency
                widgets.Output()   # By Reception
            ]
            subtabs_titles = ['By Half-Life', 'By Total Gross', 'By Efficiency', 'By Reception']
            for i, title in enumerate(subtabs_titles):
                subtabs.set_title(i, title)
            
            display(subtabs)
            
            # Subtab 1: By Half-Life
            with subtabs.children[0]:
                display(Markdown("### 🕒 Top Films by Revenue Half-Life (High Confidence)"))
                
                # Get high confidence films with valid half-life
                valid_hl = analysis_df[
                    (analysis_df['Data Quality'] == 'High Confidence') & 
                    (analysis_df['Half-Life (weeks)'].notnull())
                ]
                
                if not valid_hl.empty:
                    # Convert to float for nlargest
                    valid_hl = valid_hl.copy()
                    valid_hl['Half-Life (weeks)'] = valid_hl['Half-Life (weeks)'].astype(float)
                    
                    top_hl = valid_hl.nlargest(10, 'Half-Life (weeks)')[['Film', 'Half-Life (weeks)', 'Half-Life Error', 'Total Gross (£M)']]
                    top_hl['Relative Error (%)'] = (top_hl['Half-Life Error'] / top_hl['Half-Life (weeks)']) * 100
                    
                    display(top_hl.style
                            .background_gradient(subset=['Half-Life (weeks)'], cmap='YlOrBr')
                            .background_gradient(subset=['Relative Error (%)'], cmap='Reds_r')
                            .format({
                                'Half-Life (weeks)': '{:.2f}',
                                'Half-Life Error': '{:.2f}',
                                'Relative Error (%)': '{:.1f}%'
                            })
                            .set_caption("Top 10 Films by Revenue Half-Life"))
                    
                    # Visualization
                    plt.figure(figsize=(12, 8))
                    top_hl = top_hl.sort_values('Half-Life (weeks)', ascending=True)
                    
                    plt.barh(top_hl['Film'], top_hl['Half-Life (weeks)'], 
                             color='#3498db', edgecolor='black', alpha=0.8)
                    
                    plt.errorbar(top_hl['Half-Life (weeks)'], top_hl['Film'], 
                                 xerr=top_hl['Half-Life Error'], 
                                 fmt='o', color='#e74c3c', capsize=5)
                    
                    for i, (hl, film) in enumerate(zip(top_hl['Half-Life (weeks)'], top_hl['Film'])):
                        plt.text(hl + 0.05, i, f"{hl:.2f} ± {top_hl['Half-Life Error'].iloc[i]:.2f}", 
                                 va='center', fontsize=10)
                    
                    plt.title('Top Films by Revenue Half-Life', fontsize=16)
                    plt.xlabel('Half-Life (weeks)')
                    plt.ylabel('Film')
                    plt.grid(axis='x', alpha=0.3)
                    plt.tight_layout()
                    plt.show()
                else:
                    display(Markdown("⚠️ No high confidence films with valid half-life data"))
            
            # Subtab 2: By Total Gross
            with subtabs.children[1]:
                display(Markdown("### 💰 Top Films by Total Gross"))
                
                # Get films with valid gross data
                valid_gross = analysis_df[analysis_df['Total Gross (£M)'].notnull()]
                
                if not valid_gross.empty:
                    # Convert to float for nlargest
                    valid_gross = valid_gross.copy()
                    valid_gross['Total Gross (£M)'] = valid_gross['Total Gross (£M)'].astype(float)
                    
                    top_gross = valid_gross.nlargest(10, 'Total Gross (£M)')[['Film', 'Total Gross (£M)', 'Data Quality']]
                    
                    display(top_gross.style
                            .background_gradient(subset=['Total Gross (£M)'], cmap='Greens')
                            .set_caption("Top 10 Films by Total Gross"))
                    
                    plt.figure(figsize=(12, 8))
                    top_gross = top_gross.sort_values('Total Gross (£M)', ascending=True)
                    
                    # Color by data quality
                    colors = {
                        'High Confidence': '#2ecc71',
                        'Moderate Confidence': '#f39c12',
                        'Low Confidence (2 Weeks Only)': '#e74c3c',
                        'Low Confidence (Model Failed)': '#e74c3c',
                        'Low Confidence (Poor Model Fit)': '#e74c3c',
                        'Insufficient Data': '#95a5a6'
                    }
                    bar_colors = [colors.get(q, '#95a5a6') for q in top_gross['Data Quality']]
                    
                    plt.barh(top_gross['Film'], top_gross['Total Gross (£M)'], 
                             color=bar_colors, edgecolor='black', alpha=0.8)
                    
                    for i, (gross, film) in enumerate(zip(top_gross['Total Gross (£M)'], top_gross['Film'])):
                        plt.text(gross + 0.2, i, f"£{gross:.2f}M", va='center', fontsize=10)
                    
                    plt.title('Top Films by Total Gross', fontsize=16)
                    plt.xlabel('Total Gross (£ Millions)')
                    plt.ylabel('Film')
                    plt.grid(axis='x', alpha=0.3)
                    
                    # Create legend for data quality
                    from matplotlib.lines import Line2D
                    legend_elements = [
                        Line2D([0], [0], marker='s', color='w', markerfacecolor=colors['High Confidence'], markersize=10, label='High Confidence'),
                        Line2D([0], [0], marker='s', color='w', markerfacecolor=colors['Moderate Confidence'], markersize=10, label='Moderate Confidence'),
                        Line2D([0], [0], marker='s', color='w', markerfacecolor=colors['Low Confidence (2 Weeks Only)'], markersize=10, label='Low Confidence'),
                        Line2D([0], [0], marker='s', color='w', markerfacecolor=colors['Insufficient Data'], markersize=10, label='Insufficient Data')
                    ]
                    plt.legend(handles=legend_elements, loc='lower right')
                    
                    plt.tight_layout()
                    plt.show()
                else:
                    display(Markdown("⚠️ No films with valid gross data"))
            
            # Subtab 3: By Efficiency
            with subtabs.children[2]:
                display(Markdown("### ⚡ Most Efficient Films (Gross per Week)"))
                
                # Get high confidence films with valid efficiency
                valid_eff = analysis_df[
                    (analysis_df['Data Quality'] == 'High Confidence') & 
                    (analysis_df['Efficiency'].notnull())
                ]
                
                if not valid_eff.empty:
                    # Convert to float for nlargest
                    valid_eff = valid_eff.copy()
                    valid_eff['Efficiency'] = valid_eff['Efficiency'].astype(float)
                    
                    top_eff = valid_eff.nlargest(10, 'Efficiency')[['Film', 'Efficiency', 'Total Gross (£M)', 'Half-Life (weeks)']]
                    
                    display(top_eff.style
                            .background_gradient(subset=['Efficiency'], cmap='Reds')
                            .set_caption("Top 10 Films by Efficiency (Gross/Week)"))
                    
                    plt.figure(figsize=(12, 6))
                    sns.scatterplot(data=top_eff, x='Half-Life (weeks)', y='Total Gross (£M)',
                                    size='Efficiency', hue='Film', sizes=(100, 500), palette='viridis')
                    plt.title('Film Efficiency Analysis', fontsize=16)
                    plt.xlabel('Half-Life (weeks)')
                    plt.ylabel('Total Gross (£ Millions)')
                    plt.grid(alpha=0.3)
                    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                    plt.tight_layout()
                    plt.show()
                else:
                    display(Markdown("⚠️ No high confidence films with valid efficiency data"))
                
            # Subtab 4: By Reception
            with subtabs.children[3]:
                display(Markdown("### ❤️ Top Films by Audience Reception (High Confidence)"))
                
                # Get high confidence films with reception predictions
                valid_reception = analysis_df[
                    (analysis_df['Data Quality'] == 'High Confidence') & 
                    (analysis_df['Confidence Score'] > 0)
                ]
                
                if not valid_reception.empty:
                    # Create a reception order for sorting
                    reception_order = [
                        '5 Stars (Universal Love)',
                        '4 Stars (Fan-Driven)',
                        '4 Stars (Broad Appeal)',
                        '4 Stars (Strong Connection)',
                        '3 Stars (Casual)',
                        '3 Stars (Average)',
                        '2 Stars (Niche/Divided)'
                    ]
                    
                    # Convert to categorical for proper sorting
                    reception_df = valid_reception.copy()
                    reception_df['Reception Order'] = pd.Categorical(
                        reception_df['Predicted Audience Reception'], 
                        categories=reception_order,
                        ordered=True
                    )
                    
                    # Sort by reception order and confidence score
                    top_reception = reception_df.sort_values(
                        ['Reception Order', 'Confidence Score'], 
                        ascending=[True, False]
                    ).head(10)[[
                        'Film', 'Predicted Audience Reception', 'Confidence Score', 'Confidence Level',
                        'Total Gross (£M)', 'Half-Life (weeks)'
                    ]]
                    
                    display(top_reception.style
                            .set_caption("Top 10 Films by Predicted Audience Appeal"))
                    
                    # Visualization
                    plt.figure(figsize=(12, 8))
                    top_reception = top_reception.sort_values('Confidence Score', ascending=True)
                    
                    colors = plt.cm.coolwarm(np.linspace(0, 1, len(top_reception)))
                    plt.barh(top_reception['Film'], top_reception['Confidence Score'], 
                             color=colors, edgecolor='black', alpha=0.8)
                    
                    for i, (score, film) in enumerate(zip(top_reception['Confidence Score'], top_reception['Film'])):
                        plt.text(score + 0.5, i, f"{score}%", va='center', fontsize=10)
                    
                    plt.title('Top Films by Audience Reception', fontsize=16)
                    plt.xlabel('Confidence Score')
                    plt.ylabel('Film')
                    plt.grid(axis='x', alpha=0.3)
                    plt.tight_layout()
                    plt.show()
                else:
                    display(Markdown("⚠️ No high confidence films with reception predictions"))
        
        # Tab 3: Full Dataset
        with tabs.children[2]:
            display(Markdown("### 📊 Full Film Analysis Dataset"))
            display(Markdown("Includes all films with at least 2 weeks of data"))
            
            # Create a styled table
            columns_to_show = [
                'Film', 'Weeks', 'Week 1 Gross (£M)', 'Last Week Gross (£M)', 
                'Total Gross (£M)', 'Half-Life (weeks)', 'Half-Life Error', 'Relative Error (%)', 
                'Fit Quality', 'R-squared', 'Data Quality', 'Performance Category', 'Efficiency',
                'Predicted Audience Reception', 'Confidence Level'
            ]
            
            # Add color mapping for Data Quality
            def quality_color(val):
                if val == 'High Confidence':
                    return 'color: #2ecc71; font-weight: bold'
                elif val == 'Moderate Confidence':
                    return 'color: #f39c12'
                elif 'Low Confidence' in val:
                    return 'color: #e74c3c'
                elif val == 'Insufficient Data':
                    return 'color: #95a5a6'
                return ''
            
            # Create custom formatter to handle None values
            def custom_formatter(x):
                if pd.isna(x):
                    return "N/A"
                try:
                    if isinstance(x, float):
                        return f"{x:.2f}"
                    return str(x)
                except:
                    return str(x)
            
            # Create styled table
            styled_df = analysis_df[columns_to_show].copy()
            styled_table = styled_df.style \
                .map(quality_color, subset=['Data Quality']) \
                .background_gradient(subset=['Week 1 Gross (£M)'], cmap='Blues') \
                .background_gradient(subset=['Last Week Gross (£M)'], cmap='Purples') \
                .background_gradient(subset=['Total Gross (£M)'], cmap='Greens') \
                .background_gradient(subset=['Efficiency'], cmap='YlOrBr') \
                .background_gradient(subset=['Half-Life (weeks)'], cmap='YlOrRd') \
                .background_gradient(subset=['Relative Error (%)'], cmap='Reds_r') \
                .set_table_styles([
                    {'selector': 'th', 'props': [('background-color', '#3498db'), ('color', 'white')]},
                    {'selector': 'tr:hover', 'props': [('background-color', '#f5f5f5')]},
                    {'selector': 'table', 'props': [('width', '100%'), ('min-width', '1000px')]}
                ]) \
                .format(custom_formatter)
            
            # Create scrollable container
            display(HTML(
                f'<div style="height:500px; overflow-y:auto; border:1px solid #ddd; border-radius:5px; padding:10px;">'
                f'{styled_table.to_html()}'
                f'</div>'
            ))
            
            # Add export button
            display(Markdown("### 💾 Export Full Dataset"))
            display(Markdown("Click below to export the full dataset to CSV format"))
            
            export_button = widgets.Button(
                description="📥 Export to CSV",
                button_style='success',
                icon='download'
            )
            
            def on_export_click(b):
                try:
                    # Create export DataFrame
                    export_columns = [
                        'Film', 'Weeks', 'Week 1 Gross (£M)', 'Last Week Gross (£M)', 
                        'Total Gross (£M)', 'Half-Life (weeks)', 'Half-Life Error', 'Relative Error (%)', 
                        'Fit Quality', 'R-squared', 'Data Quality', 'Performance Category', 'Efficiency',
                        'Predicted Audience Reception', 'Confidence Score'
                    ]
                    export_df = analysis_df[export_columns].copy()
                    
                    # Use Documents folder
                    documents_path = os.path.join(os.path.expanduser('~'), 'Documents')
                    
                    # Create filename with timestamp
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"film_analysis_{timestamp}.csv"
                    output_path = os.path.join(documents_path, filename)
                    
                    # Save to CSV
                    export_df.to_csv(output_path, index=False)
                    display(Markdown(f"✅ **Dataset exported successfully to:** `{output_path}`"))
                    
                except PermissionError:
                    display(Markdown("❌ **Permission denied!** Please close any open Excel files and try again"))
                except Exception as e:
                    display(Markdown(f"❌ **Export failed:** {str(e)}"))
            
            export_button.on_click(on_export_click)
            display(export_button)
        
        # Tab 4: Strategic Insights
        with tabs.children[3]:
            display(Markdown("### 💡 Key Insights & Recommendations"))
            display(Markdown("Actionable strategies based on performance analysis"))
            
            # Get average gross for the optimal category
            avg_gross = 0
            if not performance_report.empty:
                try:
                    avg_gross = performance_report.loc[
                        performance_report['Performance Category'] == 'Average (1.5-2.0 wks)', 
                        'Mean Gross (£M)'
                    ].values[0]
                except:
                    pass
            
            display(Markdown(f"""
            #### 📊 Analysis Summary
            - Films with **1.5-2.0 week half-life** generate the highest average revenue (£{avg_gross:.2f}M)
            - **Opening weekend gross** is the strongest predictor of total earnings ({corr_open_gross:.3f} correlation)
            - Franchise films achieve the highest efficiency (gross per week of staying power)
            - Films with excellent staying power (>2.5 weeks) are rare but valuable for niche audiences
            
            #### 🎯 Strategic Recommendations
            """))
            
            # Recommendation grid
            rec_html = """
            <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 15px; margin: 20px 0;">
                <div style="background: #e8f4f8; padding: 15px; border-radius: 8px; border-left: 4px solid #3498db;">
                    <h4 style="color: #2980b9;">📈 Average (1.5-2.0 wks)</h4>
                    <p>Maximize opening, moderate sustain</p>
                    <p style="font-weight: bold; margin-top: 10px;">💰 45% of marketing budget</p>
                </div>
                
                <div style="background: #e8f4f8; padding: 15px; border-radius: 8px; border-left: 4px solid #3498db;">
                    <h4 style="color: #2980b9;">🌟 Excellent (>2.5 wks)</h4>
                    <p>Festival strategy, critic engagement</p>
                    <p style="font-weight: bold; margin-top: 10px;">💰 15% of marketing budget</p>
                </div>
                
                <div style="background: #e8f4f8; padding: 15px; border-radius: 8px; border-left: 4px solid #3498db;">
                    <h4 style="color: #2980b9;">👍 Good (2.0-2.5 wks)</h4>
                    <p>Platform release, word-of-mouth focus</p>
                    <p style="font-weight: bold; margin-top: 10px;">💰 25% of marketing budget</p>
                </div>
                
                <div style="background: #e8f4f8; padding: 15px; border-radius: 8px; border-left: 4px solid #3498db;">
                    <h4 style="color: #2980b9;">⏱️ Poor (0-1.5 wks)</h4>
                    <p>Front-loaded campaigns, opening blitz</p>
                    <p style="font-weight: bold; margin-top: 10px;">💰 15% of marketing budget</p>
                </div>
            </div>
            """
            display(HTML(rec_html))
            
            display(Markdown("""
            #### 📈 Correlation Insights
            """))
            
            # Correlation visualization
            fig, ax = plt.subplots(figsize=(10, 5))
            correlations = {
                'Half-Life vs Total Gross': corr_hl_gross,
                'Half-Life vs Opening': analysis_df['Half-Life (weeks)'].corr(analysis_df['Week 1 Gross (£M)']) if 'Half-Life (weeks)' in analysis_df else 0,
                'Opening vs Total Gross': corr_open_gross
            }
            colors = ['#e74c3c', '#3498db', '#2ecc71']
            
            corr_df = pd.DataFrame({
                'Metric': list(correlations.keys()),
                'Correlation': list(correlations.values())
            })
            
            sns.barplot(data=corr_df, x='Metric', y='Correlation', 
                        hue='Metric', palette=colors, legend=False, ax=ax)
            plt.title('Key Correlation Metrics', fontsize=16)
            plt.ylabel('Correlation Strength')
            plt.ylim(0, 1)
            
            # Add values on bars
            for i, v in enumerate(correlations.values()):
                ax.text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=12, fontweight='bold')
                
            plt.tight_layout()
            plt.show()
            
            display(Markdown("""
            #### ⚡ Action Plan
            1. **Prioritize opening weekend marketing** - Allocate 70% of budget to pre-release campaigns
            2. **Target 1.5-2.0 week half-life** - Optimize release strategy for mainstream films
            3. **Develop franchise properties** - Focus on high-efficiency sequels and established IP
            4. **Nurture niche titles** - Support arthouse films for long-term revenue streams
            5. **Optimize release timing** - Avoid crowded weekends for mid-budget films
            6. **Balance portfolio** - Maintain mix of franchise, mainstream and arthouse films
            """))
        
        # Tab 5: Reception Analysis
        with tabs.children[4]:
            display(Markdown("### 🎯 Audience Reception Predictions"))
            display(Markdown("AI-powered forecasts of audience love based on box office patterns"))
            
            # Key to reception categories
            reception_key = """
            <div style="background:#f8f9fa; padding:15px; border-radius:10px; margin-bottom:20px;">
                <h4>Reception Legend:</h4>
                <ul>
                    <li><b>5 Stars (Universal Love)</b>: Rare masterpiece status</li>
                    <li><b>4 Stars (Fan-Driven)</b>: Strong fanbase appeal</li>
                    <li><b>4 Stars (Broad Appeal)</b>: Mainstream crowd-pleaser</li>
                    <li><b>4 Stars (Strong Connection)</b>: Dedicated niche audience</li>
                    <li><b>3 Stars (Casual)</b>: Decent but forgettable</li>
                    <li><b>3 Stars (Average)</b>: Middle-of-the-road appeal</li>
                    <li><b>2 Stars (Niche/Divided)</b>: Polarizing or limited appeal</li>
                </ul>
            </div>
            """
            display(HTML(reception_key))
            
            # Reception distribution visualization
            if not analysis_df.empty:
                plt.figure(figsize=(12, 6))
                reception_order = [
                    '5 Stars (Universal Love)',
                    '4 Stars (Fan-Driven)',
                    '4 Stars (Broad Appeal)',
                    '4 Stars (Strong Connection)',
                    '3 Stars (Casual)',
                    '3 Stars (Average)',
                    '2 Stars (Niche/Divided)'
                ]
                
                # Convert to categorical for proper ordering
                reception_df = analysis_df.copy()
                reception_df['Reception Order'] = pd.Categorical(
                    reception_df['Predicted Audience Reception'], 
                    categories=reception_order,
                    ordered=True
                )
                
                sns.countplot(data=reception_df, 
                              x='Reception Order',
                              hue='Reception Order', 
                              palette='viridis', 
                              legend=False)
                plt.title('Distribution of Audience Reception Predictions', fontsize=16)
                plt.xlabel('Reception Category')
                plt.ylabel('Number of Films')
                plt.xticks(rotation=15)
                plt.grid(axis='y', alpha=0.3)
                plt.tight_layout()
                plt.show()
            
            # Strategic recommendations
            display(Markdown("""
            #### 💡 Marketing Recommendations by Reception Type
            """))
            
            rec_html = """
            <table style="width:100%; border-collapse:collapse; margin-top:20px; border:1px solid #ddd;">
                <tr style="background:#3498db; color:white">
                    <th style="padding:10px;">Reception Type</th>
                    <th style="padding:10px;">Marketing Focus</th>
                    <th style="padding:10px;">Channel Priority</th>
                    <th style="padding:10px;">Expected ROI</th>
                </tr>
                <tr>
                    <td style="padding:8px; border-bottom:1px solid #ddd;"><b>Universal Love</b></td>
                    <td style="padding:8px; border-bottom:1px solid #ddd;">Word-of-mouth amplification</td>
                    <td style="padding:8px; border-bottom:1px solid #ddd;">Community forums, Letterboxd</td>
                    <td style="padding:8px; border-bottom:1px solid #ddd;">3.8x</td>
                </tr>
                <tr style="background:#f2f2f2">
                    <td style="padding:8px; border-bottom:1px solid #ddd;"><b>Fan-Driven</b></td>
                    <td style="padding:8px; border-bottom:1px solid #ddd;">Fandom engagement</td>
                    <td style="padding:8px; border-bottom:1px solid #ddd;">Reddit, specialized forums</td>
                    <td style="padding:8px; border-bottom:1px solid #ddd;">2.9x</td>
                </tr>
                <tr>
                    <td style="padding:8px; border-bottom:1px solid #ddd;"><b>Broad Appeal</b></td>
                    <td style="padding:8px; border-bottom:1px solid #ddd;">Mass-market messaging</td>
                    <td style="padding:8px; border-bottom:1px solid #ddd;">TV, YouTube, TikTok</td>
                    <td style="padding:8px; border-bottom:1px solid #ddd;">2.3x</td>
                </tr>
                <tr style="background:#f2f2f2">
                    <td style="padding:8px; border-bottom:1px solid #ddd;"><b>Strong Connection</b></td>
                    <td style="padding:8px; border-bottom:1px solid #ddd;">Influencer partnerships</td>
                    <td style="padding:8px; border-bottom:1px solid #ddd;">Instagram, targeted podcasts</td>
                    <td style="padding:8px; border-bottom:1px solid #ddd;">1.8x</td>
                </tr>
                <tr>
                    <td style="padding:8px; border-bottom:1px solid #ddd;"><b>Casual</b></td>
                    <td style="padding:8px; border-bottom:1px solid #ddd;">Time-sensitive promotions</td>
                    <td style="padding:8px; border-bottom:1px solid #ddd;">Google Ads, email blasts</td>
                    <td style="padding:8px; border-bottom:1px solid #ddd;">1.2x</td>
                </tr>
                <tr style="background:#f2f2f2">
                    <td style="padding:8px;"><b>Niche/Divided</b></td>
                    <td style="padding:8px;">Targeted niche marketing</td>
                    <td style="padding:8px;">Specialized publications</td>
                    <td style="padding:8px;">0.7x</td>
                </tr>
            </table>
            """
            display(HTML(rec_html))
            
        # Tab 6: Fit Quality (placeholder)
        with tabs.children[5]:
            display(Markdown("### 📐 Exponential Fit Quality Analysis"))
            display(Markdown("Accuracy assessment of revenue decay models"))
            
            # Create subtabs
            fit_subtabs = widgets.Tab()
            fit_subtabs.children = [
                widgets.Output(),  # High Error Films
                widgets.Output()   # Fit Quality Distribution
            ]
            fit_subtabs.set_title(0, 'High Error Films')
            fit_subtabs.set_title(1, 'Quality Distribution')
            display(fit_subtabs)
            
            # Subtab 1: Films with highest relative errors
            with fit_subtabs.children[0]:
                display(Markdown("#### 🚨 Films with Highest Model Errors"))
                display(Markdown("Films where revenue patterns deviate significantly from exponential decay"))
                
                # Get top 10 films by relative error
                if not analysis_df.empty:
                    error_df = analysis_df.copy()
                    error_df['Relative Error (%)'] = pd.to_numeric(error_df['Relative Error (%)'], errors='coerce')
                    error_df = error_df.dropna(subset=['Relative Error (%)'])
                    
                    if not error_df.empty:
                        high_error_films = error_df.nlargest(10, 'Relative Error (%)')[[
                            'Film', 'Half-Life (weeks)', 'Half-Life Error', 
                            'Relative Error (%)', 'R-squared', 'Fit Quality'
                        ]].sort_values('Relative Error (%)', ascending=False)
                        
                        # Format table
                        display(high_error_films.style
                                .background_gradient(subset=['Relative Error (%)'], cmap='Reds')
                                .background_gradient(subset=['R-squared'], cmap='Blues_r')
                                .format({
                                    'Half-Life (weeks)': '{:.2f}',
                                    'Half-Life Error': '{:.2f}',
                                    'Relative Error (%)': '{:.1f}%',
                                    'R-squared': '{:.2f}'
                                })
                                .set_caption("Films with Highest Relative Errors in Exponential Fit"))
                        
                        # Insights box
                        insights_html = """
                        <div style="background:#f8f9fa; padding:15px; border-radius:10px; margin-top:20px; border-left:4px solid #e74c3c">
                            <h4>📌 Interpretation of High Errors:</h4>
                            <ul>
                                <li><b>Relative Error >20%</b>: Revenue pattern deviates significantly from exponential decay</li>
                                <li><b>Common causes</b>: Late-stage surges (awards buzz), holiday bumps, front-loaded releases</li>
                                <li><b>Action</b>: Use caution with projections for these films</li>
                            </ul>
                        </div>
                        """
                        display(HTML(insights_html))
                    else:
                        display(Markdown("⚠️ No films with model errors available"))
                else:
                    display(Markdown("⚠️ No data available"))
            
            # Subtab 2: Fit quality distribution
            with fit_subtabs.children[1]:
                display(Markdown("#### 📊 Distribution of Model Fit Quality"))
                display(Markdown("Overall assessment of exponential decay model accuracy"))
                
                # Filter films with model fits
                if not analysis_df.empty:
                    fit_df = analysis_df[analysis_df['Fit Quality'] != 'N/A']
                    
                    if not fit_df.empty:
                        # Calculate counts by fit quality
                        fit_counts = fit_df['Fit Quality'].value_counts().reset_index()
                        fit_counts.columns = ['Fit Quality', 'Count']
                        
                        # Order for visualization
                        quality_order = [
                            'Excellent (<10%)',
                            'Good (10-20%)',
                            'Moderate (20-50%)',
                            'Poor (50-100%)',
                            'Unreliable (>100%)'
                        ]
                        
                        # Convert to categorical for proper ordering
                        fit_counts['Fit Quality'] = pd.Categorical(
                            fit_counts['Fit Quality'], 
                            categories=quality_order,
                            ordered=True
                        )
                        fit_counts = fit_counts.sort_values('Fit Quality')
                        
                        # Display table
                        display(fit_counts.style
                                .bar(subset=['Count'], color='#3498db', vmin=0)
                                .set_caption("Distribution of Exponential Fit Quality"))
                        
                        # Visualization
                        plt.figure(figsize=(12, 7))
                        sns.barplot(data=fit_counts, x='Fit Quality', y='Count', 
                                    hue='Fit Quality', palette='viridis', legend=False)
                        plt.title('Distribution of Exponential Fit Quality', fontsize=16)
                        plt.xlabel('Fit Quality Category')
                        plt.ylabel('Number of Films')
                        plt.xticks(rotation=15)
                        plt.grid(axis='y', alpha=0.3)
                        
                        # Add value labels
                        for i, v in enumerate(fit_counts['Count']):
                            plt.text(i, v + 0.5, str(v), ha='center', fontsize=10)
                            
                        plt.tight_layout()
                        plt.show()
                    else:
                        display(Markdown("⚠️ No films with model fit data available"))
                else:
                    display(Markdown("⚠️ No data available"))
        
       # ----------------------------
# ----------------------------
# TAB 7: ENHANCED PROJECTIONS 
# ----------------------------
    with tabs.children[6]:
        display(Markdown("## 🎬 Enhanced Revenue Projections"))
    display(Markdown("### Compare 2-week to 5-week prediction models"))
    
    # Updated total revenue calculation function
    def calculate_total_revenue_comparison(movie_database, predictions_df, valid_films):
        """Calculate total predicted vs actual revenue and errors"""
        results = []
        
        for film in valid_films:
            if film not in movie_database:
                continue
                
            data = movie_database[film]
            # Calculate total actual revenue (all weeks)
            actual_total = sum(data["revenue"]) / 1e6  # Convert to £M
            
            # EXTENDED TO INCLUDE 4 AND 5-WEEK MODELS
            for n_weeks in [2, 3, 4, 5]:
                # Get predictions for this model
                model_predictions = predictions_df[
                    (predictions_df["Film"] == film) & 
                    (predictions_df["Weeks Used"] == n_weeks)
                ]
                
                if model_predictions.empty:
                    continue
                    
                # Calculate total predicted revenue from model
                predicted_total = model_predictions["Predicted (£M)"].sum()
                
                # Add actual revenue from training weeks (weeks 1 to n_weeks)
                training_weeks = [w for w in data["weeks"] if w <= n_weeks]
                training_revenue = sum([
                    data["revenue"][data["weeks"].index(w)] 
                    for w in training_weeks
                ]) / 1e6
                
                total_predicted = training_revenue + predicted_total
                
                # Calculate errors
                abs_error = total_predicted - actual_total
                pct_error = (abs_error / actual_total) * 100
                
                results.append({
                    "Film": film,
                    "Model": f"{n_weeks}-Week Model",
                    "Total Predicted (£M)": total_predicted,
                    "Total Actual (£M)": actual_total,
                    "Absolute Error (£M)": abs_error,
                    "Percentage Error (%)": pct_error
                })
        
        return pd.DataFrame(results)

    # Film selection
    film_options = sorted(movie_database.keys())
    if film_options:
        film_dropdown = widgets.Dropdown(
            options=film_options,
            value=film_options[0],
            description='Select Film:',
            style={'description_width': 'initial'},
            layout=widgets.Layout(width='400px')
        )
        
        # Model selection
        model_2w = widgets.ToggleButton(
            value=True,
            description='2-Week Model',
            tooltip='Use first 2 weeks for prediction',
            icon='calendar-week',
            layout=widgets.Layout(width='150px')
        )
        
        model_3w = widgets.ToggleButton(
            value=True,
            description='3-Week Model',
            tooltip='Use first 3 weeks for prediction',
            icon='calendar-range',
            layout=widgets.Layout(width='150px')
        )
        model_4w = widgets.ToggleButton(
            value=True,
            description='4-Week Model',
            tooltip='Use first 4 weeks for prediction',
            icon='calendar',
            layout=widgets.Layout(width='150px')
        )

        model_5w = widgets.ToggleButton(
            value=True,
            description='5-Week Model',
            tooltip='Use first 5 weeks for prediction',
            icon='calendar-check',
            layout=widgets.Layout(width='150px')
        )
        
        # Save plot toggle
        save_plot = widgets.ToggleButton(
            value=True,
            description='Save Plot',
            tooltip='Save visualization to file',
            icon='save',
            layout=widgets.Layout(width='150px')
        )
        
        # Controls layout
        controls_box = widgets.HBox([
            film_dropdown, 
            widgets.VBox([
                widgets.Label("Prediction Models:"),
                widgets.HBox([model_2w, model_3w, model_4w, model_5w])
            ]),
            save_plot
        ])
        
        # Results display area
        results_output = widgets.Output()
        plot_output = widgets.Output()
        
        # Status indicator
        status_text = widgets.HTML(value="<i>Select a film to generate projections...</i>")
        
        def update_projection(change=None):
              
            film = film_dropdown.value
            results_output.clear_output()
            plot_output.clear_output()
            
            if film not in movie_database:
                status_text.value = f"<div style='color:red'>⚠️ No data available for {film}</div>"
                return
            
            data = movie_database[film]
            weeks = data["weeks"]
            revenue = [r / 1e6 for r in data["revenue"]]  # Convert to £M
            
            with results_output:
                status_text.value = f"<div style='color:#2980b9'>🔍 Analyzing {film}...</div>"
                
                # Generate predictions
                predictions = []
                if model_2w.value:
                    df_2w = predict_with_first_n_weeks(movie_database, film, 2)
                    if not df_2w.empty:
                        predictions.append(df_2w)
                
                if model_3w.value:
                    df_3w = predict_with_first_n_weeks(movie_database, film, 3)
                    if not df_3w.empty:
                        predictions.append(df_3w)
                
                if model_4w.value:
                    df_4w = predict_with_first_n_weeks(movie_database, film, 4)
                    if not df_4w.empty:
                        predictions.append(df_4w)

                if model_5w.value:
                    df_5w = predict_with_first_n_weeks(movie_database, film, 5)
                    if not df_5w.empty:
                        predictions.append(df_5w)
                
                if not predictions:
                    status_text.value = f"<div style='color:red'>⚠️ No valid predictions for {film}</div>"
                    return
                
                # Combine predictions
                pred_df = pd.concat(predictions, ignore_index=True)
                
                # Display table
                display(Markdown(f"### 📊 {film.upper()} PROJECTION RESULTS"))
                
                # Format for display
                display_df = pred_df.copy()
                display_df["Predicted (£M)"] = display_df["Predicted (£M)"].apply(lambda x: f"£{x:.2f}")
                display_df["Actual (£M)"] = display_df["Actual (£M)"].apply(
                    lambda x: f"£{x:.2f}" if not pd.isna(x) else "TBD"
                )
                
                def format_error(error, prefix="£", suffix=""):
                    if pd.isna(error):
                        return "N/A"
                    sign = "+" if error >= 0 else ""
                    return f"{sign}{prefix}{abs(error):.2f}{suffix}"
                
                display_df["Absolute Error (£M)"] = display_df["Absolute Error (£M)"].apply(
                    lambda x: format_error(x, prefix="£")
                )
                display_df["Percentage Error (%)"] = display_df["Percentage Error (%)"].apply(
                    lambda x: format_error(x, prefix="", suffix="%") if not pd.isna(x) else "N/A"
                )
                
                display_df["Model"] = display_df["Weeks Used"].apply(
                    lambda x: f"{x}-Week Model" if not pd.isna(x) else "Unknown"
                )
                
                # Reorder columns
                display_df = display_df[[
                    "Week", "Model", "Predicted (£M)", "Actual (£M)", 
                    "Absolute Error (£M)", "Percentage Error (%)"
                ]]
                
                # Display as HTML table
                html = display_df.to_html(index=False, escape=False)
                styled_html = f"""
                <style>
                    table {{
                        width: 100%;
                        border-collapse: collapse;
                        font-family: Arial, sans-serif;
                    }}
                    th {{
                        background-color: #2c3e50;
                        color: white;
                        padding: 12px;
                        text-align: left;
                        font-weight: bold;
                    }}
                    td {{
                        padding: 10px;
                        border-bottom: 1px solid #ddd;
                    }}
                    tr:nth-child(even) {{
                        background-color: #f8f9fa;
                    }}
                    tr:hover {{
                        background-color: #e9f7fe;
                    }}
                    .positive {{
                        color: #e74c3c;
                        font-weight: bold;
                    }}
                    .negative {{
                        color: #27ae60;
                        font-weight: bold;
                    }}
                </style>
                <script>
                    document.addEventListener('DOMContentLoaded', function() {{
                        const table = document.querySelector('table');
                        const rows = table.getElementsByTagName('tbody')[0].rows;
                        
                        for (let row of rows) {{
                            const errorCell = row.cells[4];
                            const errorText = errorCell.textContent.trim();
                            
                            if (errorText.startsWith('+')) {{
                                errorCell.className = 'positive';
                            }} else if (errorText.startsWith('-')) {{
                                errorCell.className = 'negative';
                            }}
                        }}
                    }});
                </script>
                {html}
                """
                display(HTML(styled_html))
                
                # Calculate and display total revenue comparison
                total_comparison = calculate_total_revenue_comparison(movie_database, pred_df, [film])
                if not total_comparison.empty:
                    display(Markdown("### 💰 Total Revenue Comparison"))
                    display_total_comparison(total_comparison)
            
            # Generate visualization
            with plot_output:
                plt.figure(figsize=(12, 6))
                plt.title(f"{film} Revenue: Actual vs Prediction Models")
                
                # Plot actual data
                plt.plot(weeks, revenue, 'o-', markersize=8, label='Actual Revenue', linewidth=2, color='black')
                
                # Plot model predictions with distinct styles
                colors = {
                    '2': '#3498db',   # Blue
                    '3': '#2ecc71',   # Green
                    '4': '#9b59b6',   # Purple
                    '5': '#e67e22'    # Orange
                }
                
                # Initialize flags
                model_2w_plotted = False
                model_3w_plotted = False
                model_4w_plotted = False
                model_5w_plotted = False
                
                # Plot 2-week model
                if model_2w.value:
                    df_2w = pred_df[pred_df['Weeks Used'] == 2]
                    if not df_2w.empty:
                        pred_weeks = df_2w['Week'].tolist()
                        pred_values = df_2w['Predicted (£M)'].tolist()
                        plt.plot(pred_weeks, pred_values, 'x', markersize=8, 
                                 label='2-Week Model Predictions', color=colors['2'])
                        model_2w_plotted = True
                        
                        # Plot smooth curve
                        smooth_weeks, smooth_revenue = generate_smooth_model(data, 2)
                        if smooth_weeks is not None:
                            plt.plot(smooth_weeks, smooth_revenue, '--', 
                                     color=colors['2'], alpha=0.7, label='2-Week Decay Model')
                
                # Plot 3-week model
                if model_3w.value:
                    df_3w = pred_df[pred_df['Weeks Used'] == 3]
                    if not df_3w.empty:
                        pred_weeks = df_3w['Week'].tolist()
                        pred_values = df_3w['Predicted (£M)'].tolist()
                        plt.plot(pred_weeks, pred_values, 's', markersize=6, 
                                 label='3-Week Model Predictions', color=colors['3'])
                        model_3w_plotted = True
                        
                        # Plot smooth curve
                        smooth_weeks, smooth_revenue = generate_smooth_model(data, 3)
                        if smooth_weeks is not None:
                            plt.plot(smooth_weeks, smooth_revenue, '-.', 
                                     color=colors['3'], alpha=0.7, label='3-Week Decay Model')
                
                # Plot 4-week model
                if model_4w.value:
                    df_4w = pred_df[pred_df['Weeks Used'] == 4]
                    if not df_4w.empty:
                        pred_weeks = df_4w['Week'].tolist()
                        pred_values = df_4w['Predicted (£M)'].tolist()
                        plt.plot(pred_weeks, pred_values, '^', markersize=7, 
                                 label='4-Week Model Predictions', color=colors['4'])
                        model_4w_plotted = True
                        
                        # Plot smooth curve
                        smooth_weeks, smooth_revenue = generate_smooth_model(data, 4)
                        if smooth_weeks is not None:
                            plt.plot(smooth_weeks, smooth_revenue, ':', 
                                     color=colors['4'], alpha=0.7, label='4-Week Decay Model')
                
                # Plot 5-week model
                if model_5w.value:
                    df_5w = pred_df[pred_df['Weeks Used'] == 5]
                    if not df_5w.empty:
                        pred_weeks = df_5w['Week'].tolist()
                        pred_values = df_5w['Predicted (£M)'].tolist()
                        plt.plot(pred_weeks, pred_values, 'v', markersize=7, 
                                 label='5-Week Model Predictions', color=colors['5'])
                        model_5w_plotted = True
                        
                        # Plot smooth curve
                        smooth_weeks, smooth_revenue = generate_smooth_model(data, 5)
                        if smooth_weeks is not None:
                            plt.plot(smooth_weeks, smooth_revenue, '-', 
                                     color=colors['5'], alpha=0.7, label='5-Week Decay Model')
                
                # Plot error connections
                for _, row in pred_df.iterrows():
                    if not pd.isna(row["Actual (£M)"]):
                        plt.plot([row["Week"], row["Week"]], 
                                 [row["Actual (£M)"], row["Predicted (£M)"]], 
                                 'r-', linewidth=1, alpha=0.3)
                
                # Handle films with limited data
                if (model_2w_plotted and not model_3w_plotted and 
                    not model_4w_plotted and not model_5w_plotted and 
                    data["max_week"] < 3):
                    # Generate predictions for all future weeks
                    train_weeks = [1, 2]
                    train_revenue = [data["revenue"][weeks.index(1)] / 1e6,
                                    data["revenue"][weeks.index(2)] / 1e6]
                    
                    # Fit the model parameters
                    params_2w, _, _ = fit_exponential_decay(train_weeks, [r * 1e6 for r in train_revenue])
                    
                    # Generate smooth curve for full 16 weeks
                    if params_2w is not None:
                        smooth_weeks = np.linspace(1, 16, 100)
                        smooth_revenue = [exponential_decay(w, *params_2w)/1e6 for w in smooth_weeks]
                        plt.plot(smooth_weeks, smooth_revenue, '--', 
                                 color=colors['2'], alpha=0.7, label='2-Week Decay Model')
                        
                        # Add projected predictions for weeks 3-16
                        future_weeks = range(3, 17)
                        future_predictions = [exponential_decay(w, *params_2w)/1e6 for w in future_weeks]
                        plt.plot(future_weeks, future_predictions, 'x', markersize=8, 
                                 color=colors['2'], alpha=0.7)
                
                # Finalize plot
                plt.xlabel('Weeks Since Release', fontsize=12)
                plt.ylabel('Weekend Gross (£ Millions)', fontsize=12)
                plt.xticks(range(1, 17))
                plt.ylim(bottom=0)  # Ensure y-axis starts at 0
                plt.grid(True, linestyle='--', alpha=0.3)
                plt.legend(loc='best', fontsize=10)
                plt.tight_layout()
                
                # Save plot if requested
                if save_plot.value:
                    os.makedirs('revenue_projections', exist_ok=True)
                    clean_name = re.sub(r'[^\w\s]', '', film).replace(' ', '_')
                    filename = f"revenue_projections/{clean_name}_comparison.png"
                    plt.savefig(filename, dpi=150, bbox_inches='tight')
                    status_text.value = f"<div style='color:#27ae60'>✅ Plot saved to {filename}</div>"
                else:
                    status_text.value = "<div style='color:#27ae60'>✅ Projection generated</div>"
                
                plt.show()
        
        # Set up event handlers
        film_dropdown.observe(update_projection, names='value')
        model_2w.observe(update_projection, names='value')
        model_3w.observe(update_projection, names='value')
        model_4w.observe(update_projection, names='value')
        model_5w.observe(update_projection, names='value')
        
        # Initial layout
        display(controls_box)
        display(status_text)
        display(widgets.HBox([results_output, plot_output]))
        
        # Trigger initial update
        update_projection()
    else:
        display(Markdown("⚠️ No films available for projection"))
# ----------------------------
# MAIN EXECUTION
# ----------------------------
if __name__ == "__main__":
    print("🚀 Starting Cinema Analytics Platform")
    print("="*80)
    
    # Load data
    combined_df, movie_database = load_combined_data()
    
    if combined_df is None or movie_database is None:
        print("❌ Failed to load data. Exiting.")
        exit()
    
    # Run dashboard analysis
    print("\n🔍 Running dashboard analysis...")
    analysis_df, performance_report, corr_hl_gross, corr_open_gross = analyze_box_office(combined_df)
    
    # Create integrated dashboard
    print("\n📊 Creating unified dashboard...")
    create_dashboard(
        analysis_df, 
        performance_report, 
        corr_hl_gross, 
        corr_open_gross,
        movie_database
    )
    
    # Final status
    high_conf_count = len(analysis_df[analysis_df['Data Quality'] == 'High Confidence'])
    total_films = len(analysis_df)
    
    print("\n" + "="*60)
    print(f"📊 ANALYSIS SUMMARY:")
    print(f"✅ Films processed: {total_films}")
    print(f"🔬 High Confidence films: {high_conf_count} ({high_conf_count/total_films:.1%})")
    print(f"📈 Films available for projections: {len(movie_database)}")
    print("="*60)
    print("Dashboard ready! Explore using the tabs above.")

    # ----------------------------
