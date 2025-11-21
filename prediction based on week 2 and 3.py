import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import warnings
from scipy.optimize import curve_fit
from IPython.display import display, HTML

# Suppress specific date parsing warnings
warnings.filterwarnings("ignore", 
                        message="Parsing dates in .* format when dayfirst=True.*", 
                        category=UserWarning)

# ----------------------------
# ENHANCED DATA LOADING WITH ROBUST DATE PARSING
# ----------------------------
def load_combined_data():
    """Load and combine data with robust date handling"""
    # Define file paths
    raw_data_path = r"C:\Users\pawar\OneDrive\Desktop\combined_bfi_reports.csv"
    cleaned_data_path = r"C:\Users\pawar\OneDrive\Desktop\python.py data combining\cleaned_bfi_reports.csv"
    
    print("Loading datasets...")
    datasets = []
    
    for path in [raw_data_path, cleaned_data_path]:
        try:
            # Try reading with automatic date parsing
            try:
                df = pd.read_csv(path, parse_dates=['Weekend_Date'], dayfirst=False)
            except:
                # Fallback to manual date parsing
                df = pd.read_csv(path)
                if 'Weekend_Date' in df.columns:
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
    
    if not datasets:
        print("❌ No data loaded. Exiting.")
        return None
    
    # Combine datasets
    combined_df = pd.concat(datasets, ignore_index=True)
    
    # Remove duplicates (same film + same weekend date)
    combined_df = combined_df.drop_duplicates(['Film', 'Weekend_Date'])
    
    # Filter valid films and dates
    combined_df = combined_df.dropna(subset=['Film'])
    combined_df = combined_df.sort_values(['Film', 'Weekend_Date'])
    
    # Convert to datetime if needed
    if not pd.api.types.is_datetime64_any_dtype(combined_df['Weekend_Date']):
        combined_df['Weekend_Date'] = pd.to_datetime(
            combined_df['Weekend_Date'], 
            errors='coerce',
            format='mixed',
            dayfirst=False
        )
    
    # Calculate weeks since release with error handling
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
    
    # Create movie database
    movie_database = {}
    for film, group in weekly_gross.groupby('Film'):
        movie_database[film] = {
            "weeks": group['Week'].tolist(),
            "revenue": group['Weekend Gross'].tolist(),
            "max_week": max(group['Week'])
        }
    
    print(f"\nSuccessfully loaded {len(movie_database)} unique films")
    return movie_database

# ----------------------------
# EXPONENTIAL DECAY MODELING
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
# PREDICT WITH FIRST N WEEKS
# ----------------------------
def predict_with_first_n_weeks(movie_database, films, n_weeks):
    """Predict revenue using first n weeks of data"""
    all_predictions = []
    
    for film in films:
        if film not in movie_database:
            continue
            
        data = movie_database[film]
        weeks = data["weeks"]
        revenue = data["revenue"]
        max_week = data["max_week"]
        
        # Skip if not enough weeks available
        if max_week < n_weeks:
            print(f"⚠️ Skipping {n_weeks}-week model for {film} - only {max_week} weeks available")
            continue
            
        # Check if we have the required weeks
        if any(w not in weeks for w in range(1, n_weeks+1)):
            missing = [w for w in range(1, n_weeks+1) if w not in weeks]
            print(f"⚠️ Skipping {n_weeks}-week model for {film} - missing weeks: {missing}")
            continue
        
        # Get indices for training weeks
        train_weeks = list(range(1, n_weeks+1))
        train_revenue = [revenue[weeks.index(w)] for w in train_weeks]
        
        # Fit model using ACTUAL revenue
        params, _, _ = fit_exponential_decay(train_weeks, train_revenue)
        
        if params is None:
            print(f"⚠️ Failed to model {film} with {n_weeks}-week data")
            continue
        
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
                
            all_predictions.append({
                "Film": film,
                "Week": week,
                "Predicted (£M)": prediction,
                "Actual (£M)": actual,
                "Absolute Error (£M)": abs_error,
                "Percentage Error (%)": pct_error,
                "Weeks Used": n_weeks
            })
    
    return pd.DataFrame(all_predictions)

# ----------------------------
# DISPLAY RESULTS
# ----------------------------
def display_results_table(results_df):
    """Display results in a formatted table"""
    # Create a copy for display
    display_df = results_df.copy()
    
    # Format currency values
    display_df["Predicted (£M)"] = display_df["Predicted (£M)"].apply(lambda x: f"£{x:.2f}")
    display_df["Actual (£M)"] = display_df["Actual (£M)"].apply(
        lambda x: f"£{x:.2f}" if not pd.isna(x) else "N/A"
    )
    
    # Format errors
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
    
    # Map weeks used to model names
    display_df["Model"] = display_df["Weeks Used"].apply(
        lambda x: f"{x}-Week Model" if not pd.isna(x) else "Unknown"
    )
    
    # Reorder columns
    display_df = display_df[[
        "Film", "Week", "Model", "Predicted (£M)", "Actual (£M)", 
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
                const errorCell = row.cells[5];
                const errorText = errorCell.textContent.trim();
                
                if (errorText.startsWith('+')) {{
                    errorCell.className = 'positive';
                }} else if (errorText.startsWith('-')) {{
                    errorCell.className = 'negative';
                }}
            }}
        }};
    </script>
    {html}
    """
    
    display(HTML(styled_html))
    return display_df

# ----------------------------
# VISUALIZATION UTILITIES
# ----------------------------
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
# MAIN EXECUTION
# ----------------------------
if __name__ == "__main__":
    # Configuration
    FILMS_TO_ANALYZE = [
        "F1 The Movie",
        "Deadpool & Wolverine",
        "A Quiet Place: Day One"
    ]
    
    print("🎬 MULTI-WEEK REVENUE PREDICTION ANALYSIS")
    print("="*80)
    print("Comparing 2-week vs 3-week prediction models\n")
    
    # Load and combine data from both sources
    movie_database = load_combined_data()
    
    if not movie_database:
        print("❌ Failed to load data. Exiting.")
        exit()
    
    # Find best matches for film names
    valid_films = []
    for film in FILMS_TO_ANALYZE:
        # Standardize film name
        search_name = film.strip().title()
        
        # Try exact match first
        if search_name in movie_database:
            valid_films.append(search_name)
            continue
            
        # Try case-insensitive contains search
        matches = [f for f in movie_database.keys() if search_name.lower() in f.lower()]
        
        if matches:
            print(f"🔍 Found {len(matches)} matches for '{film}': {matches}")
            # Take the best match (longest common substring)
            best_match = max(matches, key=lambda x: len(set(search_name.lower()) & set(x.lower())))
            valid_films.append(best_match)
            print(f"   Using best match: '{best_match}'")
        else:
            print(f"⚠️ Warning: No match found for '{film}'")
    
    if not valid_films:
        print("❌ No valid films to analyze. Exiting.")
        exit()
        
    print(f"\nGenerating predictions for {len(valid_films)} films:")
    for film in valid_films:
        data = movie_database[film]
        print(f"- {film} ({len(data['weeks'])} weeks: weeks {min(data['weeks'])}-{max(data['weeks'])})")
    
    # Generate predictions using 2-week and 3-week models
    print("\n" + "="*80)
    print("GENERATING PREDICTIONS")
    print("="*80)
    predictions_2w = predict_with_first_n_weeks(movie_database, valid_films, 2)
    predictions_3w = predict_with_first_n_weeks(movie_database, valid_films, 3)
    predictions_df = pd.concat([predictions_2w, predictions_3w], ignore_index=True)
    
    if predictions_df.empty:
        print("❌ No predictions generated. Exiting.")
        exit()
    
    # Display results
    print("\n" + "="*80)
    print("PREDICTION RESULTS")
    print("="*80)
    formatted_df = display_results_table(predictions_df)
    
    # Create visualizations for each film
    print("\n" + "="*80)
    print("VISUALIZATIONS")
    print("="*80)
    
    for film in valid_films:
        if film not in movie_database:
            continue
            
        data = movie_database[film]
        weeks = data["weeks"]
        revenue = [r / 1e6 for r in data["revenue"]]
        max_week = data["max_week"]
        
        # Create plot
        plt.figure(figsize=(12, 6))
        plt.title(f"{film} Revenue: Actual vs Prediction Models")
        
        # Actual data points - using ACTUAL revenue
        plt.plot(weeks, revenue, 'o-', markersize=8, label='Actual Revenue', linewidth=2, color='black')
        
        # Initialize model flags
        model_2w_exists = False
        model_3w_exists = False
        
        # 2-week model predictions
        film_predictions_2w = predictions_df[(predictions_df["Film"] == film) & 
                                            (predictions_df["Weeks Used"] == 2)]
        if not film_predictions_2w.empty:
            model_2w_exists = True
            pred_weeks_2w = film_predictions_2w["Week"].tolist()
            pred_values_2w = film_predictions_2w["Predicted (£M)"].tolist()
            plt.plot(pred_weeks_2w, pred_values_2w, 'x', markersize=8, 
                    label='2-Week Model Predictions', color='blue')
            
            # Generate smooth curve for 2-week model
            smooth_weeks_2w, smooth_revenue_2w = generate_smooth_model(data, 2)
            if smooth_weeks_2w is not None:
                plt.plot(smooth_weeks_2w, smooth_revenue_2w, '--', 
                        color='blue', alpha=0.7, label='2-Week Decay Model')
        
        # 3-week model predictions
        film_predictions_3w = predictions_df[(predictions_df["Film"] == film) & 
                                            (predictions_df["Weeks Used"] == 3)]
        if not film_predictions_3w.empty:
            model_3w_exists = True
            pred_weeks_3w = film_predictions_3w["Week"].tolist()
            pred_values_3w = film_predictions_3w["Predicted (£M)"].tolist()
            plt.plot(pred_weeks_3w, pred_values_3w, 's', markersize=6, 
                    label='3-Week Model Predictions', color='green')
            
            # Generate smooth curve for 3-week model
            smooth_weeks_3w, smooth_revenue_3w = generate_smooth_model(data, 3)
            if smooth_weeks_3w is not None:
                plt.plot(smooth_weeks_3w, smooth_revenue_3w, '-.', 
                        color='green', alpha=0.7, label='3-Week Decay Model')
        
        # Error connections
        for _, row in film_predictions_2w.iterrows():
            if not pd.isna(row["Actual (£M)"]):
                plt.plot([row["Week"], row["Week"]], 
                         [row["Actual (£M)"], row["Predicted (£M)"]], 
                         'r-', linewidth=1, alpha=0.3)
        
        for _, row in film_predictions_3w.iterrows():
            if not pd.isna(row["Actual (£M)"]):
                plt.plot([row["Week"], row["Week"]], 
                         [row["Actual (£M)"], row["Predicted (£M)"]], 
                         'r-', linewidth=1, alpha=0.3)
        
        # Handle films with limited data (only 2 weeks available)
        if model_2w_exists and not model_3w_exists and max_week < 3:
            # Generate predictions for all future weeks
            train_weeks = [1, 2]
            train_revenue = [data["revenue"][weeks.index(1)] / 1e6,
                             data["revenue"][weeks.index(2)] / 1e6]
            
            # Fit the model parameters
            params_2w, _, _ = fit_exponential_decay(train_weeks, train_revenue)
            
            # Generate smooth curve for full 16 weeks if not already done
            if params_2w is not None:
                if smooth_weeks_2w is None:
                    smooth_weeks_2w = np.linspace(1, 16, 100)
                    smooth_revenue_2w = [exponential_decay(w, *params_2w) for w in smooth_weeks_2w]
                    plt.plot(smooth_weeks_2w, smooth_revenue_2w, '--', 
                             color='blue', alpha=0.7, label='2-Week Decay Model')
                
                # Add projected predictions for weeks 3-16
                future_weeks = range(3, 17)
                future_predictions = [exponential_decay(w, *params_2w) for w in future_weeks]
                plt.plot(future_weeks, future_predictions, 'x', markersize=8, 
                         color='blue', alpha=0.7)
        
        # Custom legend handling
        handles, labels = plt.gca().get_legend_handles_labels()
        unique_labels = dict(zip(labels, handles))
        plt.legend(unique_labels.values(), unique_labels.keys(), loc='best')
        
        plt.xlabel('Weeks Since Release', fontsize=12)
        plt.ylabel('Weekend Gross (£ Millions)', fontsize=12)
        plt.xticks(range(1, 17))
        plt.ylim(bottom=0)  # Ensure y-axis starts at 0
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.tight_layout()
        
        # Save plot
        os.makedirs('predictions', exist_ok=True)
        clean_name = film.replace(' ', '_').replace(':', '').replace('&', 'and')
        filename = f"predictions/{clean_name}_comparison.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"📊 Saved visualization for {film} to {filename}")
        plt.show()
    
    print("\nAnalysis complete! ✅")