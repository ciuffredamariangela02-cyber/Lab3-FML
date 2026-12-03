# Barplot to see the class distribution
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils.path import DATA_PATH, FIGURE_PATH

nsp_series = pd.read_csv(DATA_PATH / 'NSP.csv')['NSP']
class_series = pd.read_csv(DATA_PATH / 'CLASS.csv')['CLASS']

nsp_counts = nsp_series.value_counts().sort_index()
class_counts = class_series.value_counts().sort_index()

fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=False)

# Left plot: NSP (3 classes)
sns.barplot(x=nsp_counts.index, y=nsp_counts.values, ax=axes[0], palette="Set2", hue=nsp_counts.index, legend=False)
axes[0].set_xticks(range(len(nsp_counts)))
axes[0].set_xticklabels(["Normal (1)", "Suspect (2)", "Pathological (3)"])
axes[0].set_title("Distribution of NSP Classes")
axes[0].set_xlabel("NSP Class")
axes[0].set_ylabel("Numerosity")

# Add sample counts above each bar for left plot
for i, count in enumerate(nsp_counts.values):
    axes[0].text(i, count + 15, f"n={count}", 
                 ha='center', va='bottom', fontweight='bold', color='black')

# Right plot: CLASS (10 morphologic codes)
sns.barplot(x=class_counts.index.astype(int), y=class_counts.values, ax=axes[1], palette="Set2", hue=class_counts.index, legend=False)
axes[1].set_title("Distribution of Morphological CLASS Codes")
axes[1].set_xlabel("CLASS Code")
axes[1].set_ylabel("Numerosity")

# Add sample counts above each bar for right plot
for i, count in enumerate(class_counts.values):
    axes[1].text(i, count + 10, f"n={count}", 
                 ha='center', va='bottom', fontweight='bold', fontsize=9, color='black')

plt.tight_layout()
plt.savefig(FIGURE_PATH / 'distribution.png')