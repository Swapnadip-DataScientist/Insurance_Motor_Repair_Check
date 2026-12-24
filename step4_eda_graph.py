import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt 
import pandas as pd 
from config import PAID_FILE

GRAPH_FILE = "data/eda_graphs.png"
BLUE = "#2a78d6"
GREY = "#6b6a64"

def clean_graph(graph, title):
    graph.set_title(title, loc="left", fontsize=12, fontweight="bold")
    graph.spines[["top", "right"]].set_visible(False)

def draw_histogram(graph, values, bins, title, x_label):
    graph.hist(values, bins=bins, color= BLUE, edgecolor="white")
    graph.set_xlabel(x_label)
    graph.set_ylabel("Number of repairs")
    clean_graph(graph, title)

def draw_average_cost(graph, claims_paid_df, column, title):
    """Average real cost for each value of a column."""
    average_claims_paid = claims_paid_df.groupby(column)["claims_paid_amt"].mean().sort_values()
    bars = graph.barh(average_claims_paid.index, average_claims_paid.values, color=BLUE, height=0.6)
    graph.bar_label(bars, fmt="%.0f", padding=4)
    graph.set_xlabel("Average cost in BHD")
    clean_graph(graph, title)

claims_paid_df = pd.read_parquet(PAID_FILE)
surveyed_df = claims_paid_df[claims_paid_df["surveyed"] == "Y"]
difference_percent = (surveyed_df["quoted_cost"] / surveyed_df["claims_paid_amt"] - 1) * 100

figure, graphs = plt.subplots(2, 2, figsize=(13, 9))

draw_histogram(graphs[0, 0], claims_paid_df["claims_paid_amt"], range(0, 1900, 50),
               "1. Most repairs are cheap, a few are very expensive", "Claims Paid Amount in BHD")

draw_average_cost(graphs[0, 1], claims_paid_df, "damage_level", "2. Damage level changes the cost most")

draw_average_cost(graphs[1, 0], claims_paid_df, "make", "3. Repairs of luxury cars Claims Paid about twice as much")

draw_histogram(graphs[1, 1], difference_percent, range(-60, 105, 5),
               "4. Some quotations are far above the paid cost", "Quotation above or below paid cost, in % (surveyed only)")

graphs[1, 1].axvline(20, color=GREY, linestyle="--")
graphs[1, 1].text(23, graphs[1, 1].get_ylim()[1] * 0.85, "more than 20%\ntoo high", color=GREY)

figure.tight_layout(pad=2)
figure.savefig(GRAPH_FILE, dpi=130)
print("Saved", GRAPH_FILE)