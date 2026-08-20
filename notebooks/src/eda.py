"""
Exploratory data analysis functions for the F1 dataset.

Each function takes the relevant DataFrame(s) (as returned by
`data_loader.load_data()`) and produces a plot and/or prints summary
statistics. Call these from `main.py` or an interactive notebook.
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def circuit_overview(circuits: pd.DataFrame) -> None:
    """Prints circuit/country counts and plots circuits per country."""
    print(circuits["name"].nunique(), "unique circuits")
    print(circuits["country"].nunique(), "countries have hosted F1 races")

    plt.figure(figsize=(12, 6))
    circuits["country"].value_counts().plot(kind="bar")
    plt.title("Number of Circuits by Country")
    plt.xlabel("Country")
    plt.ylabel("Number of Circuits")
    plt.show()


def fastest_circuits(lap_times: pd.DataFrame, races: pd.DataFrame,
                      circuits: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Finds and plots the circuits with the fastest average lap times."""
    circuit_lap_times = lap_times.merge(races[["raceId", "circuitId"]], on="raceId")
    circuit_lap_times = circuit_lap_times.groupby("circuitId")["milliseconds"].mean().reset_index()
    circuit_lap_times = circuit_lap_times.merge(circuits[["circuitId", "name"]], on="circuitId")

    fastest = circuit_lap_times.sort_values("milliseconds").head(20)
    print(fastest)

    plt.figure(figsize=(12, 6))
    sns.boxplot(x="name", y="milliseconds",
                data=circuit_lap_times.sort_values("milliseconds").head(top_n))
    plt.title("Lap Time Distribution for Fastest Circuits")
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Lap Time (milliseconds)")
    plt.show()
    return fastest


def races_per_year(races: pd.DataFrame) -> None:
    """Plots the number of F1 races held each year."""
    counts = races.groupby("year").size()
    plt.figure(figsize=(12, 6))
    plt.plot(counts.index, counts.values)
    plt.title("Number of F1 Races per Year")
    plt.xlabel("Year")
    plt.ylabel("Number of Races")
    plt.show()


def top_drivers_by_wins(results: pd.DataFrame, drivers: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Finds and plots the drivers with the most race wins."""
    wins = results[results["position"] == "1"].groupby("driverId").size().reset_index(name="wins")
    wins = wins.merge(drivers[["driverId", "forename", "surname"]], on="driverId")
    top = wins.sort_values(by="wins", ascending=False).head(top_n)
    print(top)

    plt.figure(figsize=(12, 6))
    sns.barplot(x="surname", y="wins", data=top, palette="coolwarm")
    plt.title(f"Top {top_n} Drivers by Total Wins")
    plt.xlabel("Driver Surname")
    plt.ylabel("Total Wins")
    plt.xticks(rotation=45)
    plt.show()
    return top


def driver_points_trend(results: pd.DataFrame, races: pd.DataFrame,
                         drivers: pd.DataFrame, surname: str) -> None:
    """Plots a single driver's total points per year, looked up by surname."""
    results_with_year = results.merge(races[["raceId", "year"]], on="raceId")
    yearly = results_with_year.groupby(["year", "driverId"])["points"].sum().reset_index()
    yearly = yearly.merge(drivers[["driverId", "forename", "surname"]], on="driverId")
    driver_data = yearly[yearly["surname"] == surname]

    plt.figure(figsize=(12, 6))
    plt.plot(driver_data["year"], driver_data["points"], marker="o", label=surname)
    plt.title(f"Driver Performance Trend: {surname}")
    plt.xlabel("Year")
    plt.ylabel("Total Points")
    plt.legend()
    plt.grid(True)
    plt.show()


def top_constructors_by_wins(results: pd.DataFrame, constructors: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Finds and plots the constructors with the most race wins."""
    wins = results[results["position"] == "1"].groupby("constructorId").size().reset_index(name="wins")
    wins = wins.merge(constructors[["constructorId", "name"]], on="constructorId")
    top = wins.sort_values("wins", ascending=False).head(top_n)

    plt.figure(figsize=(12, 6))
    plt.bar(top["name"], top["wins"])
    plt.title(f"Top {top_n} Constructors by Number of Wins")
    plt.xlabel("Constructor")
    plt.ylabel("Number of Wins")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()
    return top


def constructor_performance_trends(results: pd.DataFrame, races: pd.DataFrame,
                                    constructors: pd.DataFrame, top_n: int = 5) -> None:
    """Plots average points-per-race trends for the top constructors over time."""
    perf = results.merge(races[["raceId", "year"]], on="raceId")
    perf = perf.groupby(["constructorId", "year"])["points"].mean().reset_index()
    perf = perf.merge(constructors[["constructorId", "name"]], on="constructorId")

    top = perf.groupby("name")["points"].mean().nlargest(top_n).index
    plt.figure(figsize=(12, 6))
    for constructor in top:
        data = perf[perf["name"] == constructor]
        plt.plot(data["year"], data["points"], label=constructor)
    plt.title("Constructor Performance Trends")
    plt.xlabel("Year")
    plt.ylabel("Average Points per Race")
    plt.legend()
    plt.show()


def lap_time_distribution(lap_times: pd.DataFrame) -> None:
    """Plots the distribution of average lap times across all races."""
    avg = lap_times.groupby("raceId")["milliseconds"].mean()
    plt.figure(figsize=(12, 6))
    plt.hist(avg, bins=50)
    plt.title("Distribution of Average Lap Times")
    plt.xlabel("Average Lap Time (milliseconds)")
    plt.ylabel("Frequency")
    plt.show()


def altitude_vs_points(circuits: pd.DataFrame, results: pd.DataFrame, races: pd.DataFrame) -> pd.Series:
    """Bins circuits by altitude and plots average points scored at each altitude category."""
    circuits = circuits.copy()
    circuits["altitude_category"] = pd.cut(
        circuits["alt"], bins=[-float("inf"), 500, 1000, float("inf")],
        labels=["Low", "Medium", "High"]
    )
    merged = results.merge(races, on="raceId").merge(
        circuits[["circuitId", "altitude_category"]], on="circuitId"
    )
    avg_points = merged.groupby("altitude_category")["points"].mean().sort_values(ascending=False)
    print(avg_points)

    plt.figure(figsize=(10, 6))
    avg_points.plot(kind="bar")
    plt.title("Average Points Scored by Circuit Altitude")
    plt.xlabel("Altitude Category")
    plt.ylabel("Average Points")
    plt.show()
    return avg_points


def qualifying_vs_race_position(results: pd.DataFrame, qualifying: pd.DataFrame) -> None:
    """Scatter plot comparing qualifying position to final race position."""
    merged = results.merge(
        qualifying[["raceId", "driverId", "position"]],
        on=["raceId", "driverId"],
        suffixes=("_race", "_qual"),
    )
    plt.figure(figsize=(12, 6))
    sns.scatterplot(data=merged, x="position_qual", y="position_race", alpha=0.5)
    plt.title("Qualifying Position vs Race Finish Position")
    plt.xlabel("Qualifying Position")
    plt.ylabel("Race Finish Position")
    plt.axline((1, 1), slope=1, color="red")
    plt.grid()
    plt.show()


def reliability_over_time(results: pd.DataFrame, races: pd.DataFrame) -> None:
    """Plots the percentage of cars finishing races over time (a proxy for reliability)."""
    merged = results.merge(races[["raceId", "year"]], on="raceId")
    merged["Finished"] = (merged["statusId"] == 1).astype(int)
    finishing_rate = merged.groupby("year")["Finished"].mean()

    plt.figure(figsize=(12, 6))
    finishing_rate.plot(kind="bar")
    plt.title("Percentage of Cars Finishing Races Over Time")
    plt.xlabel("Year")
    plt.ylabel("Percentage Finished")
    plt.ylim(0, 1)
    plt.grid(axis="y")
    plt.tight_layout()
    plt.show()


def age_vs_performance(drivers: pd.DataFrame, results: pd.DataFrame, races: pd.DataFrame) -> pd.DataFrame:
    """Analyzes how driver age relates to points scored and finishing position."""
    drivers = drivers.copy()
    results = results.merge(races[["raceId", "year"]], on="raceId", how="left")
    drivers["dob"] = pd.to_datetime(drivers["dob"])
    merged = results.merge(drivers, on="driverId")
    merged["raceDate"] = pd.to_datetime(merged["year"].astype(str), format="%Y", errors="coerce")
    merged["age"] = merged["raceDate"].dt.year - merged["dob"].dt.year
    analysis = merged[["driverId", "year", "forename", "surname", "age", "points", "positionOrder"]]
    analysis = analysis.dropna(subset=["age", "points", "positionOrder"])

    plt.figure(figsize=(10, 6))
    sns.scatterplot(x="age", y="points", data=analysis, hue="forename", legend=False)
    plt.title("Driver Age vs. Points Scored")
    plt.xlabel("Age")
    plt.ylabel("Points")
    plt.show()

    plt.figure(figsize=(10, 6))
    sns.scatterplot(x="age", y="positionOrder", data=analysis, hue="forename", legend=False)
    plt.title("Driver Age vs. Race Position")
    plt.xlabel("Age")
    plt.ylabel("Position Order (Lower is Better)")
    plt.gca().invert_yaxis()
    plt.show()

    plt.figure(figsize=(12, 6))
    age_bins = pd.cut(analysis["age"], bins=range(20, 50, 5))
    sns.boxplot(x=age_bins, y="points", data=analysis)
    plt.title("Distribution of Points by Age Group")
    plt.xlabel("Age Group")
    plt.ylabel("Points")
    plt.show()

    return analysis


def nationality_trends(results: pd.DataFrame, drivers: pd.DataFrame, races: pd.DataFrame) -> None:
    """Plots how driver nationalities have shifted over the decades."""
    df = results.merge(drivers, on="driverId").merge(races, on="raceId")
    trends = df.groupby(["year", "nationality"]).size().unstack(fill_value=0)

    plt.figure(figsize=(14, 8))
    trends.plot(kind="area", stacked=True)
    plt.title("Driver Nationalities Over Time")
    plt.xlabel("Year")
    plt.ylabel("Number of Drivers")
    plt.legend(title="Nationality", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.grid()
    plt.show()
