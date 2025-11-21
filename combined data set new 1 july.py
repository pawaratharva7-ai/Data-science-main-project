import pandas as pd
import glob
import os
from datetime import datetime
import re
import numpy as np
from tqdm import tqdm
import time
import shutil
import subprocess
import sys
import importlib
import json

# Configuration
DOWNLOAD_DIR = r"C:\Users\pawar\Downloads"
OUTPUT_DIR = r"C:\Users\pawar\OneDrive\Desktop\python.py data combining"
PROCESSED_TRACKER_FILE = os.path.join(OUTPUT_DIR, "processed_files.json")
COMBINED_DATA_FILE = os.path.join(OUTPUT_DIR, "combined_bfi_reports.csv")
CLEANED_DATA_FILE = os.path.join(OUTPUT_DIR, "cleaned_bfi_reports.csv")
TEMP_DIR = os.path.join(OUTPUT_DIR, "temp")  # Separate temp directory

# Create directories if needed
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

def install_dependencies():
    """Install required dependencies if missing"""
    dependencies = {
        'xlrd': "xlrd>=2.0.1",
        'openpyxl': "openpyxl",
        'tqdm': "tqdm"
    }
    
    success = True
    for dep, package in dependencies.items():
        try:
            importlib.import_module(dep)
            print(f"{dep} is already installed")
        except ImportError:
            print(f"Installing {dep}...")
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", package])
                print(f"Successfully installed {dep}")
            except Exception as e:
                print(f"Failed to install {dep}: {str(e)}")
                success = False
    return success

def is_file_locked(filepath):
    """Check if a file is locked by another process"""
    if not os.path.exists(filepath):
        return False
        
    try:
        with open(filepath, 'a') as f:
            pass
        return False
    except (PermissionError, OSError):
        return True

def safe_save_csv(df, file_path, max_attempts=10, wait_seconds=3):
    """Save DataFrame to CSV with robust error handling"""
    temp_file = os.path.join(TEMP_DIR, os.path.basename(file_path) + '.tmp')
    attempts = 0
    
    while attempts < max_attempts:
        try:
            df.to_csv(temp_file, index=False)
            
            if not is_file_locked(file_path):
                try:
                    if os.path.exists(file_path):
                        os.remove(file_path)
                    shutil.move(temp_file, file_path)
                    return True
                except PermissionError:
                    pass
            else:
                print(f"File is locked: {file_path}. Waiting {wait_seconds} seconds...")
            
            time.sleep(wait_seconds)
            attempts += 1
        except (PermissionError, OSError) as e:
            attempts += 1
            print(f"Attempt {attempts}/{max_attempts} failed for {file_path}: {str(e)}")
            time.sleep(wait_seconds)
    
    print(f"WARNING: Failed to save {file_path} after {max_attempts} attempts")
    
    alt_path = file_path + ".backup_" + datetime.now().strftime("%Y%m%d%H%M%S")
    try:
        df.to_csv(alt_path, index=False)
        print(f"Saved backup copy to: {alt_path}")
        return True
    except Exception as e:
        print(f"CRITICAL: Failed to save backup: {str(e)}")
        return False

def safe_save_json(data, file_path, max_attempts=10, wait_seconds=3):
    """Save JSON data with robust error handling"""
    temp_file = os.path.join(TEMP_DIR, os.path.basename(file_path) + '.tmp')
    attempts = 0
    
    while attempts < max_attempts:
        try:
            with open(temp_file, 'w') as f:
                json.dump(data, f)
            
            if not is_file_locked(file_path):
                try:
                    if os.path.exists(file_path):
                        os.remove(file_path)
                    shutil.move(temp_file, file_path)
                    return True
                except PermissionError:
                    pass
            else:
                print(f"File is locked: {file_path}. Waiting {wait_seconds} seconds...")
            
            time.sleep(wait_seconds)
            attempts += 1
        except (PermissionError, OSError) as e:
            attempts += 1
            print(f"Attempt {attempts}/{max_attempts} failed for {file_path}: {str(e)}")
            time.sleep(wait_seconds)
    
    print(f"WARNING: Failed to save {file_path} after {max_attempts} attempts")
    
    alt_path = file_path + ".backup_" + datetime.now().strftime("%Y%m%d%H%M%S")
    try:
        with open(alt_path, 'w') as f:
            json.dump(data, f)
        print(f"Saved backup copy to: {alt_path}")
        return True
    except Exception as e:
        print(f"CRITICAL: Failed to save backup: {str(e)}")
        return False

def extract_dates_from_filename(filename):
    """Extract weekend dates from filename with multiple pattern support"""
    base_name = os.path.basename(filename)
    patterns = [
        r'(\d{4})[-_](\d{2})[-_](\d{2})',      # YYYY-MM-DD format
        r'report-(\d{4})-(\d{2})-(\d{2})',      # report-YYYY-MM-DD
        r'report-(\d{2})(\d{2})(\d{4})',        # MMDDYYYY format
        r'(\d{4})(\d{2})(\d{2})',               # YYYYMMDD format
        r'bfi-weekend-box-office-report-(\d{4})-(\d{2})-(\d{2})',  # Full pattern
        r'(\d{8})'                              # 8 consecutive digits
    ]
    
    for pattern in patterns:
        match = re.search(pattern, base_name)
        if match:
            try:
                if pattern == r'report-(\d{2})(\d{2})(\d{4})':
                    month, day, year = match.groups()
                    return datetime(int(year), int(month), int(day))
                elif pattern == r'(\d{8})':
                    date_str = match.group(1)
                    year, month, day = int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8])
                    return datetime(year, month, day)
                else:
                    # Extract first three groups as year, month, day
                    groups = match.groups()
                    if len(groups) >= 3:
                        year, month, day = groups[0:3]
                        return datetime(int(year), int(month), int(day))
            except (ValueError, TypeError):
                continue
    
    # Fallback to file modification date
    try:
        mod_time = os.path.getmtime(filename)
        return datetime.fromtimestamp(mod_time)
    except:
        return datetime.now()

def read_bfi_file(file_path, weekend_date):
    """Process BFI report file with robust error handling"""
    try:
        # Use appropriate engine based on file extension
        if file_path.lower().endswith('.xls'):
            engine = 'xlrd'
        else:
            engine = 'openpyxl'
            
        # Load Excel file with engine specification
        xl = pd.ExcelFile(file_path, engine=engine)
        
        # Identify target sheet
        target_sheet = None
        for sheet_name in xl.sheet_names:
            lower_name = sheet_name.lower()
            if 'weekend' in lower_name and ('box office' in lower_name or 'report' in lower_name):
                target_sheet = sheet_name
                break
        
        # Fallback to first sheet if not found
        if target_sheet is None:
            target_sheet = xl.sheet_names[0] if xl.sheet_names else None
            
        if not target_sheet:
            print(f"No valid sheets found in: {file_path}")
            return None
            
        # Read without headers to locate data
        df_header = pd.read_excel(file_path, sheet_name=target_sheet, header=None, engine=engine, nrows=20)
        
        # Find header row (looking for 'Rank')
        header_idx = None
        for i in range(min(20, len(df_header))):
            row_vals = [str(cell).strip().lower() if pd.notna(cell) else "" for cell in df_header.iloc[i].values]
            if 'rank' in row_vals:
                header_idx = i
                break
                
        if header_idx is None:
            header_idx = 0  # Default to first row
            
        # Read with proper headers
        df = pd.read_excel(file_path, sheet_name=target_sheet, skiprows=header_idx, engine=engine)
        
        # Clean column names
        df.columns = [str(col).strip() for col in df.columns]
        
        # Standardize column names
        col_mapping = {}
        for col in df.columns:
            col_lower = str(col).lower()
            if 'rank' in col_lower:
                col_mapping[col] = 'Rank'
            elif 'film' in col_lower or 'title' in col_lower:
                col_mapping[col] = 'Film'
            elif 'distrib' in col_lower:
                col_mapping[col] = 'Distributor'
            elif 'weekend' in col_lower and 'gross' in col_lower:
                col_mapping[col] = 'Weekend Gross'
            elif 'total' in col_lower and ('gross' in col_lower or 'to date' in col_lower):
                col_mapping[col] = 'Total Gross to date'
            elif 'number' in col_lower and ('cinema' in col_lower or 'site' in col_lower):
                col_mapping[col] = 'Number of cinemas'
            elif 'site' in col_lower and 'average' in col_lower:
                col_mapping[col] = 'Site average'
            elif 'change' in col_lower or 'variance' in col_lower:
                col_mapping[col] = '% change on last week'
            elif 'weeks' in col_lower or 'week' in col_lower:
                col_mapping[col] = 'Weeks on release'
            elif 'country' in col_lower or 'origin' in col_lower:
                col_mapping[col] = 'Country of Origin'
        
        df = df.rename(columns=col_mapping)
        
        # Ensure required columns exist
        if 'Rank' not in df.columns or 'Film' not in df.columns:
            print(f"Missing required columns in: {file_path}")
            return None
            
        # Clean data
        df = df.dropna(subset=['Rank'])
        
        # Handle different rank formats (1, '1.', '1st', etc.)
        df['Rank'] = df['Rank'].astype(str).str.replace(r'[^0-9]', '', regex=True)
        df = df[df['Rank'].str.isdigit()]
        df['Rank'] = df['Rank'].astype(int)
        
        # Add metadata
        df['Weekend_Date'] = weekend_date
        df['Source_File'] = os.path.basename(file_path)
        
        return df
    
    except Exception as e:
        print(f"Error processing {file_path}: {str(e)}")
        return None

def clean_country_field(text):
    """Standardize country names with comprehensive mapping"""
    if pd.isna(text):
        return "Unknown"
    
    # Remove content in parentheses
    text = re.sub(r'\([^)]*\)', '', text)
    
    # Country mapping dictionary
    country_mapping = {
        'UK': 'United Kingdom', 'USA': 'United States', 'US': 'United States',
        'Jpn': 'Japan', 'JP': 'Japan', 'Fra': 'France', 'FR': 'France',
        'Can': 'Canada', 'CA': 'Canada', 'Ind': 'India', 'IN': 'India',
        'Ire': 'Ireland', 'Den': 'Denmark', 'Ger': 'Germany', 'DE': 'Germany',
        'Aus': 'Australia', 'AU': 'Australia', 'Nor': 'Norway', 'Sgn': 'Singapore',
        'Pol': 'Poland', 'Kor': 'South Korea', 'KR': 'South Korea', 'Tur': 'Turkey',
        'Zaf': 'South Africa', 'Col': 'Colombia', 'Bel': 'Belgium', 'Hkg': 'Hong Kong',
        'Chn': 'China', 'CN': 'China', 'Fin': 'Finland', 'Ned': 'Netherlands',
        'Swi': 'Switzerland', 'CH': 'Switzerland', 'Ben': 'Benin', 'Sen': 'Senegal',
        'Pse': 'Palestine', 'Lux': 'Luxembourg', 'Ngr': 'Nigeria', 'Viet': 'Vietnam',
        'Rus': 'Russia', 'RU': 'Russia', 'Esp': 'Spain', 'ES': 'Spain',
        'Cri': 'Costa Rica', 'Zam': 'Zambia', 'Ita': 'Italy', 'IT': 'Italy',
        'Tha': 'Thailand', 'Hun': 'Hungary', 'Cze': 'Czech Republic', 'Nzl': 'New Zealand',
        'Ghn': 'Ghana', 'Bra': 'Brazil', 'BR': 'Brazil', 'Ury': 'Uruguay', 'Cyp': 'Cyprus',
        'Aut': 'Austria', 'Deu': 'Germany', 'Nga': 'Nigeria', 'Egypt': 'Egypt',
        'Che': 'Switzerland', 'Sgn': 'Singapore', 'Cri': 'Costa Rica', 'Pse': 'Palestine',
        'Prt': 'Portugal', 'Gr': 'Greece', 'Swe': 'Sweden', 'Dnk': 'Denmark'
    }
    
    # Handle multi-country cases
    countries = []
    for part in re.split(r'[/&,]', text):
        part = part.strip()
        if not part:
            continue
            
        # Handle special notations
        if part in country_mapping:
            countries.append(country_mapping[part])
        elif part == "UK/USA":
            countries.extend(["United Kingdom", "United States"])
        elif part == "Jpn/USA":
            countries.extend(["Japan", "United States"])
        elif part == "UK/Fra":
            countries.extend(["United Kingdom", "France"])
        elif part == "UK/Ger":
            countries.extend(["United Kingdom", "Germany"])
        elif part == "UK/Aus":
            countries.extend(["United Kingdom", "Australia"])
        else:
            # Try to split by space and check first part
            base_country = part.split()[0]
            countries.append(country_mapping.get(base_country, part))
    
    # Return unique sorted countries
    return ", ".join(sorted(set(countries))) if countries else "Unknown"

def clean_combined_data(df):
    """Apply comprehensive data cleaning to combined dataset"""
    # 1. Convert numeric columns first to ensure proper comparisons
    num_cols = ['Weekend Gross', 'Number of cinemas', 'Site average', 
                'Total Gross to date', '% change on last week']
    for col in num_cols:
        if col in df.columns:
            # Clean and convert
            df[col] = df[col].astype(str).str.replace(r'[^\d.]', '', regex=True)
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # 2. Convert and validate dates
    current_date = datetime.now().date()
    
    # Handle date conversion with error tolerance
    df['Weekend_Date'] = pd.to_datetime(
        df['Weekend_Date'], 
        format='mixed',  # Handles multiple datetime formats
        errors='coerce'  # Convert unparsable dates to NaT
    )
    
    # Remove rows with invalid dates
    invalid_dates = df['Weekend_Date'].isna()
    if invalid_dates.any():
        invalid_count = invalid_dates.sum()
        print(f"Warning: {invalid_count} rows had invalid dates and were removed")
        df = df[~invalid_dates].copy()
    
    # Filter future dates
    df = df[df['Weekend_Date'].dt.date <= current_date]
    
    # 3. Remove record duplicates
    initial_count = len(df)
    # We use these columns to identify duplicates
    duplicate_subset = ['Film', 'Weekend_Date', 'Weekend Gross', 'Distributor']
    # But if there are multiple records for the same film on the same weekend, we want to keep the last one (most recent processing)
    df = df.drop_duplicates(subset=duplicate_subset, keep='last')
    
    # 4. Standardize countries
    if 'Country of Origin' in df.columns:
        df['Country of Origin'] = df['Country of Origin'].apply(clean_country_field)
    
    # 5. Handle missing values
    df['Distributor'] = df['Distributor'].fillna('Independent')
    
    # 6. For percentage changes: set to 0 for new releases (Week 1)
    if '% change on last week' in df.columns and 'Weeks on release' in df.columns:
        df['% change on last week'] = np.where(
            (df['Weeks on release'] == 1) & df['% change on last week'].isna(),
            0,
            df['% change on last week']
        )
    
    # 7. Fix cinema counts and recalculate site average
    if 'Number of cinemas' in df.columns and 'Weekend Gross' in df.columns:
        df['Number of cinemas'] = df['Number of cinemas'].replace(0, 1)
        df['Site average'] = df['Weekend Gross'] / df['Number of cinemas']
    
    # 8. Validate total gross
    if 'Total Gross to date' in df.columns and 'Weekend Gross' in df.columns:
        # Ensure both are numeric (should be done already, but just in case)
        df['Total Gross to date'] = pd.to_numeric(df['Total Gross to date'], errors='coerce')
        df['Weekend Gross'] = pd.to_numeric(df['Weekend Gross'], errors='coerce')
        
        # Only update where total is less than weekend
        mask = df['Total Gross to date'] < df['Weekend Gross']
        df.loc[mask, 'Total Gross to date'] = df.loc[mask, 'Weekend Gross']
    
    return df, initial_count - len(df)

def load_processed_files():
    """Load existing processed file tracker"""
    if os.path.exists(PROCESSED_TRACKER_FILE):
        try:
            with open(PROCESSED_TRACKER_FILE, 'r') as f:
                return json.load(f)
        except:
            print("Warning: Failed to load processed files tracker. Starting fresh.")
            return {}
    return {}

def is_weekly_report(filename):
    """Check if a file is a weekly report (exclude annual/yearbook reports)"""
    name = os.path.basename(filename).lower()
    
    # Skip files with these keywords in their names
    skip_keywords = [
        'yearbook', 
        'annual', 
        'summary', 
        'overview', 
        'year-end',
        'yearend',
        'yearchart',
        'chart'
    ]
    
    for keyword in skip_keywords:
        if keyword in name:
            return False
            
    # Must contain at least one of these to be considered a weekly report
    required_keywords = [
        'weekend',
        'weekly',
        'box office',
        'box-office',
        'bfi report'
    ]
    
    for keyword in required_keywords:
        if keyword in name:
            return True
            
    return False

def main():
    print("Starting BFI data processing...")
    print(f"Download directory: {DOWNLOAD_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    
    # Install required dependencies
    if not install_dependencies():
        print("Aborting due to missing dependencies")
        return
    
    # File patterns to scan - UPDATED to include files with extra numbers in the name
    file_patterns = [
        os.path.join(DOWNLOAD_DIR, "bfi-weekend-box-office-report*.xls"),
        os.path.join(DOWNLOAD_DIR, "bfi-weekend-box-office-report*.xlsx"),
        os.path.join(DOWNLOAD_DIR, "bfi-weekend-box-office-report*.xls*"),
        os.path.join(DOWNLOAD_DIR, "BFI_Weekend_Report_*.xls*"),
        os.path.join(DOWNLOAD_DIR, "Box_Office_Report_*.xls*"),
        os.path.join(DOWNLOAD_DIR, "bfi_weekend_box_office_report_*.xls*"),
        os.path.join(DOWNLOAD_DIR, "bfi*box*office*.xls*")  # Most inclusive pattern
    ]
    
    # Load existing data
    existing_df = pd.DataFrame()
    if os.path.exists(COMBINED_DATA_FILE):
        try:
            existing_df = pd.read_csv(COMBINED_DATA_FILE)
            print(f"Loaded existing data with {len(existing_df)} records")
        except Exception as e:
            print(f"Warning: Failed to load existing data: {str(e)}")
    
    # Load processed files tracker
    processed_files = load_processed_files()
    print(f"Loaded tracking data for {len(processed_files)} previously processed files")
    
    # Find all candidate files
    all_files = set()
    for pattern in file_patterns:
        all_files.update(glob.glob(pattern))
    print(f"Found {len(all_files)} candidate files")
    
    # Filter out non-weekly reports (yearbooks, annual summaries, etc.)
    filtered_files = []
    skipped_files = []
    for f in all_files:
        if is_weekly_report(f):
            filtered_files.append(f)
        else:
            skipped_files.append(f)
            
    print(f"Filtered out {len(skipped_files)} non-weekly reports")
    print(f"Processing {len(filtered_files)} weekly reports")
    
    # Process new files
    new_files = []
    duplicate_files = []
    empty_files = []
    failed_files = []
    new_dfs = []
    tracker_updated = False
    
    print("\nProcessing files:")
    for file_path in tqdm(filtered_files):
        # Get absolute path for consistent tracking
        abs_path = os.path.abspath(file_path)
        
        # Skip empty files
        if os.path.getsize(abs_path) == 0:
            empty_files.append(abs_path)
            continue
            
        try:
            # Get file modification time
            mod_time = os.path.getmtime(abs_path)
        except Exception as e:
            print(f"Error accessing {abs_path}: {str(e)}")
            failed_files.append(abs_path)
            continue
            
        # Check if file has been processed with current mod time
        if abs_path in processed_files and processed_files[abs_path] == mod_time:
            duplicate_files.append(abs_path)
            continue
            
        # Process new file
        weekend_date = extract_dates_from_filename(abs_path)
        df = read_bfi_file(abs_path, weekend_date)
        
        if df is not None:
            new_dfs.append(df)
            new_files.append(abs_path)
            processed_files[abs_path] = mod_time
            tracker_updated = True
            print(f"\nProcessed: {os.path.basename(abs_path)} for date {weekend_date.date()}")
        else:
            failed_files.append(abs_path)
    
    # Combine new data with existing
    combined_df = existing_df
    if new_dfs:
        new_data = pd.concat(new_dfs, ignore_index=True)
        combined_df = pd.concat([existing_df, new_data], ignore_index=True)
        print(f"Added {len(new_data)} new records from {len(new_files)} files")
    
    # Clean combined dataset
    save_success = True
    if not combined_df.empty:
        cleaned_df, dup_records = clean_combined_data(combined_df)
        
        # Save results with safe methods
        print("\nSaving cleaned data...")
        if not safe_save_csv(cleaned_df, CLEANED_DATA_FILE):
            save_success = False
            print(f"CRITICAL: Failed to save cleaned data to {CLEANED_DATA_FILE}")
        else:
            print(f"Successfully saved cleaned data to {CLEANED_DATA_FILE}")
        
        print("\nSaving combined data...")
        if not safe_save_csv(combined_df, COMBINED_DATA_FILE):
            print(f"WARNING: Failed to save combined data to {COMBINED_DATA_FILE}")
        else:
            print(f"Successfully saved combined data to {COMBINED_DATA_FILE}")
        
        if save_success and tracker_updated:
            print("\nSaving processed files tracker...")
            if not safe_save_json(processed_files, PROCESSED_TRACKER_FILE):
                print(f"WARNING: Failed to save tracker to {PROCESSED_TRACKER_FILE}")
            else:
                print(f"Successfully saved tracker to {PROCESSED_TRACKER_FILE}")
        else:
            print("No changes to tracker needed")
        
        # Generate report
        print("\n" + "="*60)
        print("PROCESSING REPORT")
        print("="*60)
        print(f"Files scanned: {len(all_files)}")
        print(f"Non-weekly reports skipped: {len(skipped_files)}")
        print(f"New files processed: {len(new_files)}")
        print(f"Unchanged files skipped: {len(duplicate_files)}")
        print(f"Empty files skipped: {len(empty_files)}")
        print(f"Files failed to process: {len(failed_files)}")
        print(f"Duplicate records removed: {dup_records}")
        print(f"\nFinal record count: {len(cleaned_df)}")
        print(f"Date range: {cleaned_df['Weekend_Date'].min().date()} to {cleaned_df['Weekend_Date'].max().date()}")
        print(f"Unique films: {cleaned_df['Film'].nunique()}")
        print(f"Unique distributors: {cleaned_df['Distributor'].nunique()}")
        print(f"\nOutput saved to:\n- Raw combined: {COMBINED_DATA_FILE}\n- Cleaned data: {CLEANED_DATA_FILE}")
    else:
        print("\nNo new data added. Dataset remains unchanged.")
    
    # Print skipped and failed files if any
    if skipped_files:
        print("\nSkipped non-weekly reports:")
        for f in skipped_files:
            print(f"- {os.path.basename(f)}")
    
    if failed_files:
        print("\nFiles that failed processing:")
        for f in failed_files:
            print(f"- {os.path.basename(f)}")
    
    # Provide final instructions
    print("\nProcessing complete!")
    print("\nTROUBLESHOOTING TIPS:")
    print("1. Close Excel and any other programs that might be using the CSV files")
    print("2. Temporarily pause OneDrive/Dropbox syncing")
    print("3. Check antivirus settings for file locking")
    print("4. Run the script again to process any failed saves")
    print("5. Backup files are saved with '.backup_<timestamp>' extension if saving failed")

if __name__ == "__main__":
    main()