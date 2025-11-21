import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
import matplotlib.dates as mdates
from datetime import datetime

# Load cleaned data
df = pd.read_csv(r"C:\Users\pawar\OneDrive\Desktop\python.py data combining\cleaned_bfi_reports.csv")

# Fix: Handle dates with time components using ISO format
df['Weekend_Date'] = pd.to_datetime(df['Weekend_Date'], format='ISO8601')

# Get actual date range for title
start_date = df['Weekend_Date'].min().strftime('%B %Y')
end_date = df['Weekend_Date'].max().strftime('%B %Y')

# 1. Format currency for better readability
def currency_formatter(x, pos):
    """Format large currency values for better readability"""
    if x >= 1e6:
        return f'£{x/1e6:.1f}M'
    elif x >= 1e3:
        return f'£{x/1e3:.0f}K'
    return f'£{x:.0f}'

currency_format = FuncFormatter(currency_formatter)

# 2. Prepare data
# Top 10 Films
top_films = df.groupby('Film')['Weekend Gross'].max().nlargest(10).sort_values()

# Top Distributors
distributor_gross = df.groupby('Distributor')['Weekend Gross'].sum().nlargest(10).sort_values()

# Top UK Films - with case-insensitive search and fallback
uk_films = df[df['Country of Origin'].str.contains('United Kingdom', case=False, na=False)]
uk_top = uk_films.groupby('Film')['Weekend Gross'].max().nlargest(10).sort_values()

# Handle empty UK films case
if uk_top.empty:
    print("Warning: No UK films found. Using top films as fallback.")
    uk_top = top_films.copy()

# Weekly Trend
weekly_trend = df.groupby('Weekend_Date')['Weekend Gross'].sum()

# 3. Create visualization
plt.figure(figsize=(18, 16))
plt.suptitle(f'UK Box Office Analysis: {start_date} - {end_date}', fontsize=22, fontweight='bold')

# Top Films
plt.subplot(2, 2, 1)
ax1 = top_films.plot(kind='barh', color='#1f77b4')
plt.title('Top 10 Films by Weekend Gross', fontsize=16)
plt.xlabel('Gross Earnings', fontsize=12)
plt.grid(axis='x', linestyle='--', alpha=0.6)
ax1.xaxis.set_major_formatter(currency_format)
# Add value labels
for i, v in enumerate(top_films):
    ax1.text(v + 50000, i, f'£{v/1e6:.1f}M', color='dimgrey', fontsize=10, va='center')

# Distributor Market Share
plt.subplot(2, 2, 2)
ax2 = distributor_gross.plot(kind='barh', color='#2ca02c')
plt.title('Top 10 Distributors by Total Gross', fontsize=16)
plt.xlabel('Total Gross Earnings', fontsize=12)
plt.grid(axis='x', linestyle='--', alpha=0.6)
ax2.xaxis.set_major_formatter(currency_format)
# Add value labels
for i, v in enumerate(distributor_gross):
    ax2.text(v + 50000, i, f'£{v/1e6:.1f}M', color='dimgrey', fontsize=10, va='center')

# UK Films
plt.subplot(2, 2, 3)
ax3 = uk_top.plot(kind='barh', color='#d62728')
plt.title('Top UK Films by Weekend Gross', fontsize=16)
plt.xlabel('Gross Earnings', fontsize=12)
plt.grid(axis='x', linestyle='--', alpha=0.6)
ax3.xaxis.set_major_formatter(currency_format)
# Add value labels
for i, v in enumerate(uk_top):
    ax3.text(v + 50000, i, f'£{v/1e6:.1f}M', color='dimgrey', fontsize=10, va='center')

# Weekly Trend - Enhanced for clarity
plt.subplot(2, 2, 4)
ax4 = plt.gca()

# Plot with larger markers and thicker line
weekly_trend.plot(marker='o', markersize=6, linestyle='-', color='#9467bd', linewidth=3, ax=ax4)
plt.title('Weekly Box Office Trend', fontsize=16)
plt.ylabel('Total Weekly Gross (£)', fontsize=12)
plt.xlabel('Date', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
ax4.yaxis.set_major_formatter(currency_format)

# Calculate date range for formatting
date_range = (df['Weekend_Date'].max() - df['Weekend_Date'].min()).days

# Adaptive date formatting based on range
if date_range > 730:  # More than 2 years
    locator = mdates.MonthLocator(interval=3)
    formatter = mdates.DateFormatter('%b %Y')
elif date_range > 180:  # More than 6 months
    locator = mdates.MonthLocator()
    formatter = mdates.DateFormatter('%b %Y')
else:
    locator = mdates.WeekdayLocator(byweekday=mdates.SA, interval=2)
    formatter = mdates.DateFormatter('%d %b')

ax4.xaxis.set_major_locator(locator)
ax4.xaxis.set_major_formatter(formatter)
plt.xticks(rotation=45, ha='right')

# Add peak markers
peak_weeks = weekly_trend.nlargest(3)
for date, value in peak_weeks.items():
    plt.annotate(f'£{value/1e6:.1f}M', 
                 (date, value),
                 xytext=(-30, 30),
                 textcoords='offset points',
                 arrowprops=dict(arrowstyle="->", color='black', linewidth=1),
                 bbox=dict(boxstyle="round,pad=0.3", fc="yellow", alpha=0.7),
                 fontsize=10)

# Add horizontal grid lines
ax4.yaxis.grid(True, linestyle='--', alpha=0.4)

# Add a trendline for better pattern recognition
z = np.polyfit(mdates.date2num(weekly_trend.index), weekly_trend.values, 1)
p = np.poly1d(z)
ax4.plot(weekly_trend.index, 
         p(mdates.date2num(weekly_trend.index)), 
         "--", color="red", alpha=0.5, 
         label="Overall Trend")
ax4.legend(loc='upper right')

# Final layout adjustments
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.subplots_adjust(hspace=0.35, wspace=0.35)

# Save and show
output_path = r"C:\Users\pawar\OneDrive\Desktop\box_office_analysis_clear.png"
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Analysis saved to: {output_path}")
plt.show()

# Additional: Save data tables
top_films.to_csv(r"C:\Users\pawar\OneDrive\Desktop\top_films.csv")
distributor_gross.to_csv(r"C:\Users\pawar\OneDrive\Desktop\top_distributors.csv")
uk_top.to_csv(r"C:\Users\pawar\OneDrive\Desktop\top_uk_films.csv")
weekly_trend.to_csv(r"C:\Users\pawar\OneDrive\Desktop\weekly_trend.csv")