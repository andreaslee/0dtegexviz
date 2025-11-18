import pandas as pd
from scipy.stats import zscore
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.dates as md
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.colors import TwoSlopeNorm 
from pathlib import Path
import glob

DATA_DIR = 'data/skylit'
READ_RAW = True
READ_RAW = False

plt.style.use('dark_background')

def read_raw(file=None):
    # csv file header:
    # "Strike","2025-11-19","2025-12-17","2026-01-21","2026-02-18","2026-03-18","Timestamp","Spot"
    df = pd.read_csv(file)
    df.Strike = pd.to_numeric(df.Strike.str.replace(' ▶', '').tolist())
    for c in df.columns[1:-2]:#clean up expirations columns
        df[c]=df[c].str.replace('★','')
        df[c] = df[c].str.replace('[$,]', '', regex=True)
        # Replace 'K' with '*1e3' and evaluate
        df[c] = df[c].str.replace('K', '*1e3', regex=True).map(pd.eval)
        # Convert to numeric (float)
        df[c] = pd.to_numeric(df[c])
    df['Spot']= df['Spot'].str.replace('[$,]', '', regex=True)
    df['Spot'] = pd.to_numeric(df['Spot'])

    df['Timestamp']= df['Timestamp'].str.replace('Snapshot', '')
    df['Timestamp']= df['Timestamp'].str.replace(' EST', '')
    format_str = "%b %d, %I:%M:%S %p"
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], format=format_str)
    expiration_date=df.columns[1] #ODTE Column
    df['GEX_z'] = df.groupby('Timestamp')[expiration_date].transform(zscore)
    df.to_parquet(f'{file}.parquet', index=False)
    return df

def read_saved(file=None):
    return pd.read_parquet(f'{file}.parquet')

def get_spot(df):
    return df[['Timestamp', 'Spot']].drop_duplicates()

def get_cmap(df):
    d1=0.075
    d2=0.1
    d3=0.1
    
    colors = [
        (0, '#FF2E2E'), 
        (0.5-d1-d2-d3, '#A30000'), 
        (0.5-d1-d2, '#470000'), 
        (0.5-d1, 'black'), 
        (0.5, 'black'), 
        (0.5+d1, 'black'), 
        (0.5+d1+d2, '#474700'), 
        (0.5+d1+d2+d3, '#A3A300'), 
        (1, '#FFFF8A')
    ]
    # Create the colormap
    custom_cmap = LinearSegmentedColormap.from_list("my_custom_cmap", colors)
    vmax = df['GEX_z'].abs().max()
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    return custom_cmap, norm

def plot_profile(df=None, spot=None, file=None):
    greek = 'GEX'
    if 'vex' in file:
        greek = 'VEX'
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))

    color = 'white' # darktheme
    # 1. Plot x=Timestamp, y=Spot
    ax.plot(
        spot['Timestamp'], 
        spot['Spot'], 
        label='Spot Price', 
        color=color, 
        marker='o', 
        linestyle='-', 
        ms=2
    )

    # 2. Plot cells (scatter points with color based on 'GEX_z')
    # Use a scatter plot to represent the 'cells'
    custom_cmap, norm = get_cmap(df)
    scatter = ax.scatter(
        df['Timestamp'], 
        df['Strike'], 
        c=df['GEX_z'],           # Color mapping
        #cmap='seismic',          # Colormap (e.g., coolwarm, RdYlGn)
        cmap = custom_cmap,
        norm=norm,
        s=100,                    # Size of the points (adjust as needed)
        marker='s',               # Use squares (cells)
        #alpha=0.7,                # Transparency
        label=f'{greek}_zscore')

    # Add a color bar to explain the 'GEX_z' value mapping
    cbar = plt.colorbar(scatter, ax=ax, label=f'{greek}_z')

    # Format the x-axis as dates
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(md.DateFormatter('%b-%d %H:%M'))
    plt.xticks(rotation=45, ha='right')

    # Add labels and title
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Price (Spot / Strike)")
    ax.set_title(f"Spot Price vs {greek}_zscore - {Path(file).stem}")
    ax.legend(loc='upper left')

    # Adjust plot limits to ensure all elements are visible
    _t = df['Strike']
    delta = _t[0]-_t[1]
    _s=df.query('GEX_z < -2 or GEX_z > 2').Strike
    
    ymin=_s.min()-delta
    ymax=_s.max()+delta
    if 'vix' in file.lower(): # VIX a little more tricky to plot
        ymin, ymax = 14, 33
        delta = 1
    ax.set_ylim(ymin, ymax)
    
    ax.yaxis.set_major_locator(mticker.MultipleLocator(delta))
    ax.xaxis.set_major_locator(md.MinuteLocator(byminute = [0, 30]))
    ax.xaxis.set_major_formatter(md.DateFormatter('%H:%M'))

    ax.autoscale_view()
    plt.tight_layout()
    #plt.style.use('default')
    plt.style.use('dark_background')
    #plt.legend(loc='upper right')
    
    plt.show()

def run_plot(file=None, raw_read=False):
    if raw_read:
        df = read_raw(file)
    else:
        df = read_saved(file)

    spot = get_spot(df)
    plot_profile(df=df, spot=spot, file=file)

files = glob.glob(f'{DATA_DIR}/*_20251118*5min.csv')
for file in files:
    run_plot(file=file, raw_read=False)
