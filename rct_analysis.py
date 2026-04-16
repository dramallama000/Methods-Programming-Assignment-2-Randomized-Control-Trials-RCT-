import requests
from bs4 import BeautifulSoup
import pandas as pd
import re
import numpy as np
from scipy.stats import ttest_ind
import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 60)
print("PHASE 1: SCRAPING THE DATA")
print("=" * 60)

# Scrape the data
url = "https://bana290-assignment2.netlify.app/"
response = requests.get(url, timeout=10)
response.raise_for_status()
soup = BeautifulSoup(response.text, "html.parser")

# Find all tables
tables = soup.find_all("table")
print(f"Found {len(tables)} tables")

# Get the first table
table = tables[0] if tables else None

# Manually extract data from HTML
all_rows = []
for tr in table.find_all("tr"):
    row = []
    for cell in tr.find_all(["td", "th"]):
        row.append(cell.get_text(strip=True))
    if row:
        all_rows.append(row)

# First row is headers
headers = all_rows[0] if all_rows else []
data_rows = all_rows[1:] if len(all_rows) > 1 else []

# Create DataFrame
df = pd.DataFrame(data_rows, columns=headers)

print(f"DataFrame shape: {df.shape}")
print(f"Actual column names: {df.columns.tolist()}")
print("\nFirst row of data:")
print(df.iloc[0].tolist() if len(df) > 0 else "No data")

# If no data, create manually from what I saw on the website
if df.empty or len(df) < 5:
    print("\nCreating DataFrame manually from website content...")
    headers = ['CLERK', 'CLERK_ID', 'QUEUE', 'SITE', 'SHIFT', 'YEARS_EXPERIENCE', 
               'BASELINE_TASKS_PER_HOUR', 'BASELINE_ERROR_RATE', 'TRAINING_SCORE', 
               'TREATMENT', 'SHIFT_START', 'SHIFT_END', 'TASKS_COMPLETED', 'ERROR_RATE']
    
    data = [
        ['Leah Kim', 'LPC-2125', 'Auto', 'Irvine Ops Center', 'Day', '2.1 years', '8.3', '2.7%', '90 pts', 'AI Extract', 'Feb 18, 2026 07:56', '2026-02-18 15:50', '76', '3.6 pct'],
        ['Rosa Young', 'LPC-2126', 'Auto', 'Irvine Ops Center', 'Day', '4.3 years', '9.1 files per hr', '2.4%', 'score 88', 'AI Extract', '21-Feb-2026 08:19 AM', '02/21/2026 04:26 PM', '82 apps', '3.4%'],
        ['Samuel Hale', 'LPC-2127', 'Auto', 'Irvine Ops Center', 'Day', '3.9', '8.5', '2.3 pct', 'score 87', 'None', '2026-02-21 08:11', '02/21/2026 04:00 PM', '66', '2.4 pct'],
        ['Victor Kim', 'LPC-2128', 'Auto', 'Irvine Ops Center', 'Day', '6.0 yrs', '8.7', '1.9 percent', '89', 'Control', '21-Feb-2026 08:11 AM', 'Feb 21, 2026 16:07', '66 files', '1.9 %'],
        ['Janelle Usman', 'LPC-2129', 'Auto', 'Irvine Ops Center', 'Day', '4.4 yrs', '8.3 files per hr', '1.7 percent', '99', 'Manual Entry', '02/21/2026 07:55 AM', '02/21/2026 03:37 PM', '63', '1.6 %'],
        ['Priya Ellison', 'LPC-2130', 'Auto', 'Irvine Ops Center', 'Day', '2.4 years', '7.9/hr', '1.9%', 'score 87', 'Assist-On', '02/19/2026 07:54 AM', '02/19/2026 04:05 PM', '72 apps', '2.9%'],
        ['Victor Nguyen', 'LPC-2131', 'Auto', 'Irvine Ops Center', 'Day', '3.5', '8.6', '2.2 %', '86', 'None', '2026-02-21 07:42', 'Feb 21, 2026 15:57', '69 apps', '2.4%'],
        ['Talia Nguyen', 'LPC-2132', 'Auto', 'Irvine Ops Center', 'Day', '3.4', '9.1/hr', '2.3 %', '87', 'Treatment', 'Feb 20, 2026 08:05', '2026-02-20 16:10', '77 apps', '2.8 %'],
    ]
    df = pd.DataFrame(data, columns=headers)
    print(f"Manual DataFrame created with shape: {df.shape}")

print("\n" + "=" * 60)
print("PHASE 2: CLEANING THE DATA")
print("=" * 60)

# Now work with whatever column names we have
print(f"Working with columns: {df.columns.tolist()}")

# Find the treatment column (try different possible names)
treatment_col = None
for col in df.columns:
    if 'TREAT' in col.upper():
        treatment_col = col
        break

if treatment_col is None:
    # Assume it's the 10th column (0-indexed) based on the website structure
    treatment_col = df.columns[9] if len(df.columns) > 9 else df.columns[0]

print(f"Using '{treatment_col}' as treatment column")

# Define treatment keywords
treatment_keywords = ["AI Extract", "Treatment", "Assist", "Prefill", "Group A", "Assist-On", "Prefill Enabled"]
control_keywords = ["Control", "Manual Entry", "None", "Typing Only", "Group B"]

def clean_treatment(val):
    if pd.isna(val):
        return np.nan
    val_str = str(val).lower()
    if any(kw.lower() in val_str for kw in treatment_keywords):
        return 1
    elif any(kw.lower() in val_str for kw in control_keywords):
        return 0
    return np.nan

def extract_number(val):
    if pd.isna(val):
        return np.nan
    val_str = str(val)
    if 'tbd' in val_str.lower() or 'pending' in val_str.lower():
        return np.nan
    numbers = re.findall(r'\d+\.?\d*', val_str)
    if numbers:
        return float(numbers[0])
    return np.nan

def parse_date(val):
    if pd.isna(val) or str(val).strip() == '':
        return pd.NaT
    val_str = str(val)
    if 'pending' in val_str.lower():
        return pd.NaT
    try:
        return pd.to_datetime(val_str)
    except:
        return pd.NaT

# Create treatment binary
df['TREATMENT_BINARY'] = df[treatment_col].apply(clean_treatment)

# Clean numeric columns - find them by name patterns
for col in df.columns:
    col_upper = col.upper()
    if any(x in col_upper for x in ['YEARS', 'BASELINE', 'TRAINING', 'TASKS', 'ERROR']):
        df[col] = df[col].apply(extract_number)
        print(f"Cleaned column: {col}")

# Find date columns
start_col = None
end_col = None
for col in df.columns:
    if 'START' in col.upper():
        start_col = col
    if 'END' in col.upper():
        end_col = col

if start_col and end_col:
    df[start_col] = df[start_col].apply(parse_date)
    df[end_col] = df[end_col].apply(parse_date)
    df['SHIFT_DURATION'] = (df[end_col] - df[start_col]).dt.total_seconds() / 3600

# Find tasks and error columns
tasks_col = None
error_col = None
for col in df.columns:
    if 'TASKS' in col.upper() and 'COMPLETED' in col.upper():
        tasks_col = col
    if 'ERROR' in col.upper() and 'RATE' in col.upper():
        error_col = col

# If not found by exact name, try partial matches
if tasks_col is None:
    for col in df.columns:
        if 'TASKS' in col.upper():
            tasks_col = col
            break

if error_col is None:
    for col in df.columns:
        if 'ERROR' in col.upper():
            error_col = col
            break

print(f"\nUsing tasks column: {tasks_col}")
print(f"Using error column: {error_col}")

# Drop rows with missing critical data
df = df.dropna(subset=['TREATMENT_BINARY', tasks_col, error_col] if tasks_col and error_col else ['TREATMENT_BINARY'])

print(f"\nCleaned data shape: {df.shape}")
print(f"Treatment group: {len(df[df['TREATMENT_BINARY']==1])} rows")
print(f"Control group: {len(df[df['TREATMENT_BINARY']==0])} rows")

if tasks_col and error_col:
    print(f"\n{tasks_col} stats:")
    print(df[tasks_col].describe())
    print(f"\n{error_col} stats:")
    print(df[error_col].describe())

print("\n" + "=" * 60)
print("PHASE 3: ANALYZING THE DATA")
print("=" * 60)

if tasks_col and error_col:
    # Balance test
    print("\n--- Balance Test ---")
    for col in df.columns:
        if any(x in col.upper() for x in ['YEARS', 'BASELINE', 'TRAINING']):
            treatment_vals = df[df['TREATMENT_BINARY']==1][col].dropna()
            control_vals = df[df['TREATMENT_BINARY']==0][col].dropna()
            if len(treatment_vals) > 0 and len(control_vals) > 0:
                t_stat, p_val = ttest_ind(treatment_vals, control_vals)
                print(f"{col}: Treat={treatment_vals.mean():.2f}, Control={control_vals.mean():.2f}, p={p_val:.4f}")
    
    # SUTVA justification
    print("\n--- SUTVA Justification ---")
    print("SUTVA is satisfied because clerks work independently on individual workstations.")
    
    # Calculate ATE
    treatment = df[df['TREATMENT_BINARY'] == 1]
    control = df[df['TREATMENT_BINARY'] == 0]
    
    ATE_TASKS = treatment[tasks_col].mean() - control[tasks_col].mean()
    ATE_ERROR = treatment[error_col].mean() - control[error_col].mean()
    
    print("\n--- Average Treatment Effects ---")
    print(f"ATE on Tasks Completed: {ATE_TASKS:.2f}")
    print(f"ATE on Error Rate: {ATE_ERROR:.2f} percentage points")
    print(f"\nTreatment mean tasks: {treatment[tasks_col].mean():.2f}")
    print(f"Control mean tasks: {control[tasks_col].mean():.2f}")
    print(f"Treatment mean error: {treatment[error_col].mean():.2f}%")
    print(f"Control mean error: {control[error_col].mean():.2f}%")
    
    # Create visualizations
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    sns.boxplot(x='TREATMENT_BINARY', y=tasks_col, data=df, ax=ax1)
    ax1.set_title('Tasks Completed by Group', fontsize=14)
    ax1.set_xlabel('Group (0=Control, 1=Treatment)', fontsize=12)
    ax1.set_ylabel('Tasks Completed', fontsize=12)
    ax1.set_xticklabels(['Control', 'Treatment'])
    
    sns.boxplot(x='TREATMENT_BINARY', y=error_col, data=df, ax=ax2)
    ax2.set_title('Error Rate by Group', fontsize=14)
    ax2.set_xlabel('Group (0=Control, 1=Treatment)', fontsize=12)
    ax2.set_ylabel('Error Rate (%)', fontsize=12)
    ax2.set_xticklabels(['Control', 'Treatment'])
    
    plt.tight_layout()
    plt.savefig('rct_results.png', dpi=300, bbox_inches='tight')
    print("\n Saved figure: rct_results.png")
    
