# Graph Neural Network Lab: Fraud-Ring Detection

An interactive Streamlit teaching application demonstrating a **Graph Convolutional Network (GCN)** for node classification in a synthetic transaction network. It compares the GCN with a feature-only multilayer perceptron (MLP).

## Application idea

- **Nodes:** bank/customer accounts.
- **Edges:** transaction relationships between accounts.
- **Node features:** standardized behavioural indicators such as transaction-amount anomaly, transaction frequency, night-time activity, account-age anomaly, location inconsistency, and device sharing.
- **Target:** normal account (`0`) or potentially fraudulent account (`1`).

The dataset is generated synthetically each time an experiment is run. It is not real customer or financial data.

## Main features

1. Adjustable graph size, fraud prevalence, network homophily, training epochs, hidden-layer width, learning rate, test proportion, and random seed.
2. Synthetic transaction-network generator with noisy node attributes and controllable same-class connection tendency.
3. Two-layer GCN implemented in NumPy, including normalized adjacency, ReLU, softmax, cross-entropy loss, and manual backpropagation.
4. MLP baseline trained on the same node attributes without graph aggregation.
5. Held-out test metrics: accuracy, precision, recall, and F1-score.
6. Confusion matrices and training-loss comparison.
7. Interactive account explorer showing predicted fraud probability, node attributes, and neighboring accounts.
8. Network visualization with ground-truth node classes.
9. Explanatory tab with the core GCN equations and limitations.

## Installation

Python 3.9 or later is recommended.

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install packages and launch:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Streamlit will display a local URL, usually `http://localhost:8501`.

## How to use

1. Set the experiment parameters in the sidebar.
2. Select **Generate graph and train models**.
3. Explore the graph in **Network view**.
4. Compare the GCN and MLP in **Model performance**.
5. Select an account in **Node explorer** to inspect its prediction and neighbours.
6. Read **How it works** for the mathematical outline.

Changing a sidebar parameter does not automatically retrain the models; click the run button to start a new experiment.

## Model outline

Let `A` be the undirected adjacency matrix and `X` the node-feature matrix. Self-loops are added and the adjacency is symmetrically normalized:

\[
\hat A = \tilde D^{-1/2}(A+I)\tilde D^{-1/2}.
\]

The two-layer GCN is:

\[
H^{(1)} = \operatorname{ReLU}(\hat A X W^{(0)}),
\qquad
\hat Y = \operatorname{softmax}(\hat A H^{(1)} W^{(1)}).
\]

Only training-node labels contribute to the cross-entropy loss. The MLP baseline uses the same features and a comparable two-layer architecture but omits graph aggregation.

## Important limitations

- Synthetic data and synthetic labels are used; results are illustrative only.
- The example is a small, full-batch, transductive GCN, not a production-scale implementation.
- The graph is treated as undirected and unweighted.
- The model does not include temporal transaction modelling, edge attributes, class-weighted loss, calibration, or a production decision threshold.
- A random node split is used for teaching. Real fraud systems should use time-aware and entity-aware validation to avoid leakage.
- A high score on this generated dataset does not imply real-world effectiveness. Never use this demo to make actual account, credit, or law-enforcement decisions.

## Repository files

```text
.
├── app.py
├── requirements.txt
└── README.md
```

A separate project guide (`GNN_Fraud_Detection_Full_Guide.docx`) can be included in the repository as documentation.

## Suggested learning exercises

1. Reduce homophily and observe whether the GCN advantage changes.
2. Increase the fraud proportion and examine precision and recall.
3. Compare multiple random seeds to assess result variability.
4. Remove one feature at a time and observe the effect.
5. Discuss why a random node split may be optimistic for temporal fraud detection.
6. Extend the graph to include device or merchant nodes in a heterogeneous network.
