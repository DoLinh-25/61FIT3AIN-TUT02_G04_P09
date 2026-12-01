import pandas as pd

input_file = "../../qlearning_episode_returns.csv"
output_file = "../data/qlearning_returns_reduced.csv"


group_columns = [
    "Map",
    "Test",
    "Changed value",
    "Alpha",
    "Gamma",
    "Epsilon decay",
    "Reward preset"
]

chunks = []

for chunk in pd.read_csv(input_file, chunksize=100000):

    chunk["Episode group"] = (
        (chunk["Episode"] - 1) // 50
    ) * 50 + 1

    grouped = chunk.groupby(
        group_columns + ["Episode group"]
    )["Return"].agg(["sum", "count"]).reset_index()

    chunks.append(grouped)

data = pd.concat(chunks, ignore_index=True)

data = data.groupby(
    group_columns + ["Episode group"]
)[["sum", "count"]].sum().reset_index()

data["Average Return"] = data["sum"] / data["count"]

result = data[
    group_columns + ["Episode group", "Average Return"]
]

result.to_csv(output_file, index=False)

print("Data reduction completed!")
print("Original rows: approximately 9,900,000")
print("Reduced rows:", len(result))
print("Output file:", output_file)
