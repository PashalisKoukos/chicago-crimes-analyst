import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from time import perf_counter
from collections import Counter


# 1. Paths and configuration

DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "Chicago_Crimes_2001_to_Present.csv"
)

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output" / "step1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Read smaller batches to limit memory usage.
CHUNK_SIZE = 100_000

crime_counts = Counter()
year_counts = Counter()

total_crimes = 0
total_arrests = 0
known_arrest_status = 0

loading_time = 0.0
analysis_time = 0.0


# 2. Load and clean data

start = perf_counter()

# Only read the columns needed for our analysis.
chunks = pd.read_csv(
    DATA_PATH,
    usecols=["ID", "Date", "Primary Type", "Year", "Arrest"],
    dtype={
        "ID": "Int64",
        "Year": "Int64",
        "Arrest": "boolean"
    },
    chunksize=CHUNK_SIZE
)

loading_time += perf_counter() - start
chunk_number = 0

while True:
    start = perf_counter()

    try:
        chunk = next(chunks)
    except StopIteration:
        loading_time += perf_counter() - start
        break

    loading_time += perf_counter() - start
    chunk_number += 1

    start = perf_counter()

    # Inspect the first batch to understand the data structure.
    if chunk_number == 1:
        print("First chunk:")
        print(chunk.head())
        print("\nData types:")
        print(chunk.dtypes)
        print("\nMissing values:")
        print(chunk.isna().sum())

    # Convert dates and remove records with invalid essential fields.
    chunk["Date"] = pd.to_datetime(
        chunk["Date"],
        format="%m/%d/%Y %I:%M:%S %p",
        errors="coerce"
    )

    chunk = chunk.dropna(
        subset=["ID", "Date", "Primary Type", "Year"]
    )

    # Remove duplicate IDs within the current batch.
    chunk = chunk.drop_duplicates(subset=["ID"])

    # 3. Calculate analytics

    total_crimes += len(chunk)
    total_arrests += int(chunk["Arrest"].sum())
    known_arrest_status += int(chunk["Arrest"].count())

    crime_counts.update(
        chunk["Primary Type"].value_counts().to_dict()
    )

    year_counts.update(
        chunk["Year"].value_counts().to_dict()
    )

    analysis_time += perf_counter() - start

    print(f"Processed chunk {chunk_number}")

chunks.close()


# 4. Prepare final results

top_crimes = pd.Series(
    dict(crime_counts.most_common(10)),
    dtype="int64"
)

crimes_per_year = pd.Series(
    dict(year_counts),
    dtype="int64"
).sort_index()

# Calculate the rate using records with a known arrest status.
arrest_rate = (
    total_arrests / known_arrest_status * 100
    if known_arrest_status else 0
)

print(f"\nTotal crimes: {total_crimes:,}")
print(f"\nTop 10 crime types:\n{top_crimes}")
print(f"\nCrimes per year:\n{crimes_per_year}")
print(f"\nArrest rate: {arrest_rate:.2f}%")

print(f"\nLoading time: {loading_time:.2f} seconds")
print(f"Cleaning and analytics time: {analysis_time:.2f} seconds")


# 5. Generate and save plots

start = perf_counter()

if not top_crimes.empty:

    # Plot 1: Top 10 crime types
    plt.figure(figsize=(12, 6))

    top_crimes.sort_values().plot(
        kind="barh",
        color="steelblue"
    )

    plt.title("Top 10 Crime Types")
    plt.xlabel("Number of incidents")
    plt.ylabel("Crime type")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "top_crime_types.png",
        dpi=150
    )
    plt.close()


if not crimes_per_year.empty:

    # Plot 2: Recorded crimes per year
    plt.figure(figsize=(12, 6))

    crimes_per_year.plot(
        kind="line",
        marker="o",
        color="darkorange"
    )

    plt.title("Recorded Crimes by Year")
    plt.xlabel("Year")
    plt.ylabel("Number of incidents")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "crimes_per_year.png",
        dpi=150
    )
    plt.close()

plotting_time = perf_counter() - start

print(f"Plotting time: {plotting_time:.2f} seconds")


# 6. Save analytics and timings to a text file

results_file = OUTPUT_DIR / "results.txt"

with open(results_file, "w", encoding="utf-8") as f:

    f.write("CHICAGO CRIME ANALYSIS\n")
    f.write("=" * 40 + "\n\n")

    f.write(f"Total recorded crimes: {total_crimes:,}\n")
    f.write(f"Arrest rate: {arrest_rate:.2f}%\n\n")

    f.write("Top 10 Crime Types\n")
    f.write("-" * 40 + "\n")
    f.write(top_crimes.to_string() + "\n\n")

    f.write("Crimes per Year\n")
    f.write("-" * 40 + "\n")
    f.write(crimes_per_year.to_string() + "\n\n")

    f.write("Execution Times\n")
    f.write("-" * 40 + "\n")
    f.write(f"Loading: {loading_time:.2f} seconds\n")
    f.write(f"Cleaning and analytics: {analysis_time:.2f} seconds\n")
    f.write(f"Plotting: {plotting_time:.2f} seconds\n")

print(f"Results saved in: {results_file}")