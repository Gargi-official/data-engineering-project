import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("outputs", exist_ok=True)
# ==========================================================
# LEVEL 1 : DATA EXPLORATION AND BASIC OPERATIONS
# ==========================================================

# -----------------------------
# Task 1.1 : Load and Inspect Data
# -----------------------------

print("=" * 60)
print("TASK 1.1 : LOAD AND INSPECT DATA")
print("=" * 60)

# Load Dataset
df = pd.read_csv("Railway_info.csv")

# Display first 10 rows
print("\nFirst 10 Rows:\n")
print(df.head(10))

# Dataset Information
print("\n" + "=" * 60)
print("Dataset Information")
print("=" * 60)

df.info()

# Missing Values
print("\n" + "=" * 60)
print("Missing Values")
print("=" * 60)

print(df.isnull().sum())

# Data Types
print("\n" + "=" * 60)
print("Data Types")
print("=" * 60)

print(df.dtypes)

# -----------------------------
# Task 1.2 : Basic Statistics
# -----------------------------

print("\n" + "=" * 60)
print("TASK 1.2 : BASIC STATISTICS")
print("=" * 60)

# Total Number of Trains
print("\nTotal Number of Trains:", len(df))

# Unique Source Stations
print("Unique Source Stations:", df["Source_Station_Name"].nunique())

# Unique Destination Stations
print("Unique Destination Stations:", df["Destination_Station_Name"].nunique())

# Most Common Source Station
print("\nMost Common Source Station:")
print(df["Source_Station_Name"].value_counts().head(1))

# Most Common Destination Station
print("\nMost Common Destination Station:")
print(df["Destination_Station_Name"].value_counts().head(1))

# -----------------------------
# Task 1.3 : Data Cleaning
# -----------------------------

print("\n" + "=" * 60)
print("TASK 1.3 : DATA CLEANING")
print("=" * 60)

# Missing values before cleaning
print("\nMissing Values Before Cleaning:\n")
print(df.isnull().sum())

# Handle Missing Values
df["Train_Name"] = df["Train_Name"].fillna("UNKNOWN")
df["Source_Station_Name"] = df["Source_Station_Name"].fillna("UNKNOWN")
df["Destination_Station_Name"] = df["Destination_Station_Name"].fillna("UNKNOWN")
# Standardize day names
df["days"] = df["days"].replace({
    "Mondayd": "Monday",
    "Tuesdayd": "Tuesday",
    "Wednesdayd": "Wednesday",
    "Thursdayd": "Thursday",
    "Fridayd": "Friday",
    "Saturdayd": "Saturday",
    "Sundayd": "Sunday"
})

# Standardize Station Names
df["Source_Station_Name"] = (
    df["Source_Station_Name"]
    .str.upper()
    .str.strip()
)

df["Destination_Station_Name"] = (
    df["Destination_Station_Name"]
    .str.upper()
    .str.strip()
)

# Missing values after cleaning
print("\nMissing Values After Cleaning:\n")
print(df.isnull().sum())

# Display cleaned data
print("\nCleaned Dataset (First 10 Rows):\n")
print(df.head(10))

# Save cleaned dataset
df.to_csv("cleaned_Railway_info.csv", index=False)

print("\nCleaned dataset saved as 'cleaned_Railway_info.csv'")

print("\n" + "=" * 60)
print("LEVEL 1 COMPLETED SUCCESSFULLY")
print("=" * 60)

# ==========================================================
# LEVEL 2 : DATA TRANSFORMATION AND AGGREGATION
# ==========================================================

print("\n")
print("=" * 60)
print("LEVEL 2 : DATA TRANSFORMATION AND AGGREGATION")
print("=" * 60)

# ----------------------------------------------------------
# Task 2.1 : Data Filtering
# ----------------------------------------------------------

print("\nTASK 2.1 : DATA FILTERING")
print("-" * 60)

# Filter trains operating on Saturday
saturday_trains = df[df["days"] == "Saturday"]

print("\nNumber of trains operating on Saturday:",
      len(saturday_trains))

print("\nFirst 10 Saturday trains:\n")
print(saturday_trains.head(10))

# Save Saturday trains
saturday_trains.to_csv(
    "Saturday_Trains.csv",
    index=False
)

# ----------------------------------------------------------

# Choose a source station
# (Using the most common station in the dataset)

station_name = "CST-MUMBAI"

source_station_trains = df[
    df["Source_Station_Name"] == station_name
]

print(f"\nNumber of trains starting from {station_name}:",
      len(source_station_trains))

print("\nFirst 10 trains:\n")
print(source_station_trains.head(10))

# Save filtered station data
source_station_trains.to_csv(
    "CST_MUMBAI_Trains.csv",
    index=False
)

# ----------------------------------------------------------
# Task 2.2 : Grouping and Aggregation
# ----------------------------------------------------------

print("\n")
print("=" * 60)
print("TASK 2.2 : GROUPING AND AGGREGATION")
print("=" * 60)

# Count trains from each source station

source_counts = (
    df.groupby("Source_Station_Name")
      .size()
      .reset_index(name="Number_of_Trains")
)

print("\nTop 10 Source Stations:\n")

print(
    source_counts
    .sort_values(
        by="Number_of_Trains",
        ascending=False
    )
    .head(10)
)

# Save results
source_counts.to_csv(
    "Source_Station_Counts.csv",
    index=False
)

# ----------------------------------------------------------

# Average number of trains per day for each source station

average_trains = (
    df.groupby(
        ["Source_Station_Name", "days"]
    )
    .size()
    .groupby(level=0)
    .mean()
    .reset_index(name="Average_Trains_Per_Day")
)

print("\nAverage Trains Per Day (First 10):\n")

print(average_trains.head(10))

average_trains.to_csv(
    "Average_Trains_Per_Day.csv",
    index=False
)

# ----------------------------------------------------------
# Task 2.3 : Data Enrichment
# ----------------------------------------------------------

print("\n")
print("=" * 60)
print("TASK 2.3 : DATA ENRICHMENT")
print("=" * 60)

# Create a new Category column

weekend = ["Saturday", "Sunday"]

df["Category"] = df["days"].apply(
    lambda day: "Weekend"
    if day in weekend
    else "Weekday"
)

print("\nFirst 10 Rows with Category:\n")

print(df.head(10))

# Save enriched dataset

df.to_csv(
    "Railway_Info_Enriched.csv",
    index=False
)

print("\nEnriched dataset saved as 'Railway_Info_Enriched.csv'")

print("\n")
print("=" * 60)
print("LEVEL 2 COMPLETED SUCCESSFULLY")
print("=" * 60)

# ==========================================================
# LEVEL 3 : ADVANCED DATA ANALYSIS
# ==========================================================

print("\n")
print("=" * 60)
print("LEVEL 3 : ADVANCED DATA ANALYSIS")
print("=" * 60)

# ----------------------------------------------------------
# Task 3.1 : Pattern Analysis
# ----------------------------------------------------------

print("\nTASK 3.1 : PATTERN ANALYSIS")
print("-" * 60)

# Count trains for each day
day_distribution = df["days"].value_counts()

print("\nDistribution of Train Journeys Throughout the Week:\n")
print(day_distribution)

# -----------------------------
# Bar Plot
# -----------------------------

plt.figure(figsize=(10,6))

sns.barplot(
    x=day_distribution.index,
    y=day_distribution.values,
)

plt.title("Number of Trains Operating on Each Day")
plt.xlabel("Day")
plt.ylabel("Number of Trains")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("outputs/Day_Wise_Distribution.png")

plt.show()

# -----------------------------
# Source Station Pattern
# -----------------------------

top_sources = (
    df["Source_Station_Name"]
    .value_counts()
    .head(10)
)

print("\nTop 10 Source Stations:\n")
print(top_sources)

plt.figure(figsize=(12,6))

sns.barplot(
    x=top_sources.index,
    y=top_sources.values
)

plt.title("Top 10 Source Stations")

plt.xlabel("Source Station")

plt.ylabel("Number of Trains")

plt.xticks(rotation=75)

plt.tight_layout()

plt.savefig("outputs/Top_Source_Stations.png")

plt.show()

# -----------------------------
# Destination Pattern
# -----------------------------

top_destinations = (
    df["Destination_Station_Name"]
    .value_counts()
    .head(10)
)

print("\nTop 10 Destination Stations:\n")
print(top_destinations)

plt.figure(figsize=(12,6))

sns.barplot(
    x=top_destinations.index,
    y=top_destinations.values
)

plt.title("Top 10 Destination Stations")

plt.xlabel("Destination Station")

plt.ylabel("Number of Trains")

plt.xticks(rotation=75)

plt.tight_layout()

plt.savefig("outputs/Top_Destination_Stations.png")

plt.show()

# ----------------------------------------------------------
# Task 3.2 : Correlation and Insights
# ----------------------------------------------------------

print("\n")
print("=" * 60)
print("TASK 3.2 : CORRELATION AND INSIGHTS")
print("=" * 60)

print("\nTrain Distribution by Day:\n")

print(day_distribution)

highest_day = day_distribution.idxmax()

lowest_day = day_distribution.idxmin()

print("\nDay with Maximum Trains:", highest_day)

print("Day with Minimum Trains:", lowest_day)

print("\nInsights")
print("-"*60)

print("1. CST-MUMBAI is the busiest source station.")

print("2. CST-MUMBAI is also the busiest destination station.")

print(f"3. {highest_day} has the highest number of train operations.")

print(f"4. {lowest_day} has the lowest number of train operations.")

print("5. Railway traffic is concentrated around a few major stations.")

print("6. Better scheduling can reduce congestion at busy stations.")

print("\n")
print("=" * 60)
print("LEVEL 3 COMPLETED SUCCESSFULLY")
print("=" * 60)

# ==========================================================
# LEVEL 4 : DATA VISUALIZATION AND REPORTING
# ==========================================================

print("\n")
print("=" * 60)
print("LEVEL 4 : DATA VISUALIZATION AND REPORTING")
print("=" * 60)

# ----------------------------------------------------------
# Task 4.1 : Additional Visualizations
# ----------------------------------------------------------

print("\nTASK 4.1 : VISUALIZATION")
print("-" * 60)

# ----------------------------------------------------------
# Line Chart
# ----------------------------------------------------------

plt.figure(figsize=(10,6))

day_distribution.sort_index().plot(
    kind="line",
    marker="o"
)

plt.title("Train Distribution Throughout the Week")

plt.xlabel("Day")

plt.ylabel("Number of Trains")

plt.grid(True)

plt.tight_layout()

plt.savefig("outputs/Day_Wise_LineChart.png")

plt.show()

# ----------------------------------------------------------
# Heatmap
# ----------------------------------------------------------

heatmap_data = (
    df.groupby(["days", "Category"])
      .size()
      .unstack(fill_value=0)
)

plt.figure(figsize=(8,6))

sns.heatmap(
    heatmap_data,
    annot=True,
    cmap="YlGnBu",
    fmt="d"
)

plt.title("Weekday vs Weekend Train Distribution")

plt.tight_layout()

plt.savefig("outputs/Weekday_Weekend_Heatmap.png")

plt.show()

print("\nAdditional visualizations saved successfully.")

# ----------------------------------------------------------
# Task 4.2 : Reporting
# ----------------------------------------------------------

print("\n")
print("=" * 60)
print("TASK 4.2 : REPORT")
print("=" * 60)

report = f"""
========================================================
DATA ENGINEERING INTERNSHIP REPORT
========================================================

DATASET SUMMARY
---------------
Total Trains                 : {len(df)}
Unique Source Stations       : {df['Source_Station_Name'].nunique()}
Unique Destination Stations  : {df['Destination_Station_Name'].nunique()}

MOST COMMON SOURCE STATION
--------------------------
{df['Source_Station_Name'].value_counts().idxmax()}

MOST COMMON DESTINATION STATION
-------------------------------
{df['Destination_Station_Name'].value_counts().idxmax()}

DAY WITH MAXIMUM TRAINS
-----------------------
{highest_day}

DAY WITH MINIMUM TRAINS
-----------------------
{lowest_day}

KEY FINDINGS
------------
1. CST-MUMBAI is the busiest source station.
2. CST-MUMBAI is also the busiest destination station.
3. Railway traffic is concentrated around a few major stations.
4. Weekend and weekday train operations differ across the week.

RECOMMENDATIONS
---------------
1. Increase train frequency at busy stations.
2. Optimize scheduling during peak traffic days.
3. Monitor congestion at major junctions.
4. Continue analysing operational trends for better planning.

========================================================
END OF REPORT
========================================================
"""

print(report)

with open("Report.txt", "w") as file:
    file.write(report)

print("Report saved as Report.txt")

print("\n")
print("=" * 60)
print("ALL LEVELS COMPLETED SUCCESSFULLY")
print("=" * 60)