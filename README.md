# Lab 3 – From a notebook to a project

Code for Lab 3 of Foundations of Machine Learning (Politecnico di Bari).
We take the notebook of the previous labs and split it into a small project:
k-NN and decision trees to classify fetal CTGs as normal, suspect or pathological.
The same analysis, all in one notebook, is in `lab3.ipynb`.

Data: Cardiotocography dataset, UCI Machine Learning Repository (id 193).

## How to run
Run everything at once:

    python main.py

or one step at a time, from the Lab3 folder:

    python pipeline/00_load_data.py
    python pipeline/01_train_test_split.py
    python pipeline/02_plot_distribution.py
    python pipeline/03_knn_pipeline.py
    python pipeline/04_tree_pipeline.py
    python pipeline/05_pipeline_comparison.py

## Files

**pipeline/**
- `00_load_data.py` – downloads the data from UCI into `data_raw/`
- `01_train_test_split.py` – splits the data into training and test set
- `02_plot_distribution.py` – plots how many CTGs are in each class
- `03_knn_pipeline.py` – k-NN from scratch: effect of scaling, decision regions, choice of k
- `04_tree_pipeline.py` – best split from scratch, decision tree, metrics, threshold and ROC
- `05_pipeline_comparison.py` – compares preprocessing and models with cross-validation

**src/**
- `knn_functions.py` – k-NN and accuracy
- `tree_function.py` – Gini, entropy, best split
- `scaling.py` – standardisation (z-score)
- `plot_knn.py`, `plot_tree.py` – plots

**utils/**
- `path.py` – paths of the project folders
- `load_raw_data.py` – loads the train/test split

**Other folders:** `data_raw/` (data), `figures/` (plots), `results/` (tables of results).