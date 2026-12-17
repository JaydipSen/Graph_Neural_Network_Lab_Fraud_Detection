import streamlit as st
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Graph Neural Network Lab", page_icon="🕸️", layout="wide")

# ----------------------------- Graph generation -----------------------------
def make_synthetic_graph(n_nodes=180, fraud_rate=0.18, homophily=0.82, seed=7):
    """Create a synthetic transaction graph with node attributes and binary labels."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n_nodes) < fraud_rate).astype(int)

    # Node attributes: intentionally noisy, overlapping signals.
    # Fraudulent accounts tend to have unusual activity patterns, but no single
    # attribute perfectly reveals the label.
    x = np.zeros((n_nodes, 6), dtype=float)
    x[:, 0] = rng.normal(0.0, 1.0, n_nodes) + y * 0.85       # transaction amount z-score
    x[:, 1] = rng.normal(0.0, 1.0, n_nodes) + y * 0.65       # transaction frequency
    x[:, 2] = rng.normal(0.0, 1.0, n_nodes) + y * 0.75       # night-time activity
    x[:, 3] = rng.normal(0.0, 1.0, n_nodes) + y * 0.55       # account age anomaly
    x[:, 4] = rng.normal(0.0, 1.0, n_nodes) - y * 0.35       # geographic consistency
    x[:, 5] = rng.normal(0.0, 1.0, n_nodes) + y * 0.50       # device-sharing score
    x = StandardScaler().fit_transform(x)

    # Choose a target edge count and control the probability of connecting
    # same-label vs different-label nodes.
    p_same = 0.035 + 0.10 * homophily
    p_diff = 0.035 + 0.10 * (1.0 - homophily)
    edges = set()
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            p = p_same if y[i] == y[j] else p_diff
            if rng.random() < p:
                edges.add((i, j))

    # Ensure no isolated nodes, so every node has at least one neighbor.
    degree = np.zeros(n_nodes, dtype=int)
    for i, j in edges:
        degree[i] += 1
        degree[j] += 1
    for i in np.where(degree == 0)[0]:
        candidates = np.arange(n_nodes)
        candidates = candidates[candidates != i]
        same = candidates[y[candidates] == y[i]]
        pool = same if len(same) else candidates
        j = int(rng.choice(pool))
        edges.add((min(i, j), max(i, j)))

    edge_index = np.array(sorted(edges), dtype=int)
    return x, y, edge_index

def normalized_adjacency(n, edge_index):
    """A_hat = D^-1/2 (A + I) D^-1/2."""
    a = np.zeros((n, n), dtype=float)
    if len(edge_index):
        a[edge_index[:, 0], edge_index[:, 1]] = 1.0
        a[edge_index[:, 1], edge_index[:, 0]] = 1.0
    a += np.eye(n)
    d = np.sum(a, axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(d, 1e-12)))
    return d_inv_sqrt @ a @ d_inv_sqrt, a

def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)

def train_gcn(x, a_hat, y, train_idx, epochs=160, hidden=16, lr=0.03, seed=11):
    """Train a two-layer full-batch GCN using NumPy and manual backpropagation."""
    rng = np.random.default_rng(seed)
    n_features = x.shape[1]
    w1 = rng.normal(0, np.sqrt(2 / n_features), (n_features, hidden))
    w2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, 2))
    y_onehot = np.eye(2)[y]
    losses = []

    for _ in range(epochs):
        # Forward: neighborhood aggregation followed by learnable transforms.
        s1 = a_hat @ x
        z1 = s1 @ w1
        h1 = np.maximum(z1, 0)
        s2 = a_hat @ h1
        logits = s2 @ w2
        probs = softmax(logits)

        # Only labelled training nodes contribute to the supervised loss.
        p_train = np.clip(probs[train_idx], 1e-9, 1.0)
        loss = -np.mean(np.sum(y_onehot[train_idx] * np.log(p_train), axis=1))
        losses.append(float(loss))

        dlogits = probs.copy()
        dlogits[train_idx] -= y_onehot[train_idx]
        dlogits /= len(train_idx)
        dlogits[~np.isin(np.arange(len(y)), train_idx)] = 0.0

        grad_w2 = s2.T @ dlogits
        ds2 = dlogits @ w2.T
        dh1 = a_hat.T @ ds2
        dz1 = dh1 * (z1 > 0)
        grad_w1 = s1.T @ (a_hat.T @ dz1)

        # Mild weight decay stabilizes the small educational example.
        w2 -= lr * (grad_w2 + 1e-4 * w2)
        w1 -= lr * (grad_w1 + 1e-4 * w1)

    # Final forward pass
    h1 = np.maximum(a_hat @ x @ w1, 0)
    logits = a_hat @ h1 @ w2
    probs = softmax(logits)
    return probs, losses

def train_mlp(x, y, train_idx, epochs=160, hidden=16, lr=0.03, seed=11):
    """Feature-only baseline: same two-layer architecture, without graph aggregation."""
    rng = np.random.default_rng(seed)
    w1 = rng.normal(0, np.sqrt(2 / x.shape[1]), (x.shape[1], hidden))
    w2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, 2))
    y_onehot = np.eye(2)[y]
    losses = []
    for _ in range(epochs):
        z1 = x @ w1
        h1 = np.maximum(z1, 0)
        probs = softmax(h1 @ w2)
        loss = -np.mean(np.sum(y_onehot[train_idx] * np.log(np.clip(probs[train_idx], 1e-9, 1)), axis=1))
        losses.append(float(loss))
        dz2 = probs.copy()
        dz2[train_idx] -= y_onehot[train_idx]
        dz2 /= len(train_idx)
        dz2[~np.isin(np.arange(len(y)), train_idx)] = 0.0
        gw2 = h1.T @ dz2
        dh1 = dz2 @ w2.T
        dz1 = dh1 * (z1 > 0)
        gw1 = x.T @ dz1
        w2 -= lr * (gw2 + 1e-4 * w2)
        w1 -= lr * (gw1 + 1e-4 * w1)
    probs = softmax(np.maximum(x @ w1, 0) @ w2)
    return probs, losses

def metric_row(name, y_true, y_pred):
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-score": f1_score(y_true, y_pred, zero_division=0),
    }

# --------------------------------- Interface ---------------------------------
st.title("🕸️ Graph Neural Network Lab: Detecting Fraud Rings")
st.markdown(
    "An interactive, educational **Graph Convolutional Network (GCN)** that classifies "
    "accounts in a synthetic transaction network as *normal* or *potentially fraudulent*. "
    "It also compares the GCN with a feature-only neural-network baseline."
)
st.info("All records are synthetic. This is a teaching demonstration, not a real fraud-screening system.")

with st.sidebar:
    st.header("Experiment settings")
    n_nodes = st.slider("Number of accounts (nodes)", 80, 300, 180, 20)
    fraud_rate = st.slider("Fraudulent-account proportion", 0.05, 0.40, 0.18, 0.01)
    homophily = st.slider("Network homophily", 0.50, 0.98, 0.82, 0.01,
                          help="Higher values make accounts more likely to connect to accounts of the same class.")
    epochs = st.slider("Training epochs", 40, 400, 160, 20)
    hidden = st.select_slider("Hidden-layer size", options=[4, 8, 16, 24, 32, 48], value=16)
    lr = st.select_slider("Learning rate", options=[0.005, 0.01, 0.02, 0.03, 0.05, 0.08], value=0.03)
    test_fraction = st.slider("Test-set proportion", 0.15, 0.40, 0.25, 0.05)
    seed = st.number_input("Random seed", min_value=0, max_value=99999, value=7, step=1)
    run = st.button("Generate graph and train models", type="primary", use_container_width=True)

if "results" not in st.session_state:
    st.session_state.results = None

if run or st.session_state.results is None:
    with st.spinner("Generating the transaction graph and training both models..."):
        x, y, edge_index = make_synthetic_graph(n_nodes, fraud_rate, homophily, int(seed))
        a_hat, adjacency = normalized_adjacency(n_nodes, edge_index)
        indices = np.arange(n_nodes)
        train_idx, test_idx = train_test_split(
            indices, test_size=test_fraction, random_state=int(seed), stratify=y
        )
        gcn_probs, gcn_losses = train_gcn(x, a_hat, y, train_idx, epochs, hidden, lr, int(seed) + 1)
        mlp_probs, mlp_losses = train_mlp(x, y, train_idx, epochs, hidden, lr, int(seed) + 1)
        st.session_state.results = {
            "x": x, "y": y, "edges": edge_index, "adjacency": adjacency,
            "train_idx": train_idx, "test_idx": test_idx,
            "gcn_probs": gcn_probs, "gcn_losses": gcn_losses,
            "mlp_probs": mlp_probs, "mlp_losses": mlp_losses,
            "settings": {"nodes": n_nodes, "fraud_rate": fraud_rate, "homophily": homophily}
        }

r = st.session_state.results
x, y = r["x"], r["y"]
test_idx = r["test_idx"]
gcn_pred = np.argmax(r["gcn_probs"], axis=1)
mlp_pred = np.argmax(r["mlp_probs"], axis=1)
gcn_row = metric_row("GCN (uses graph)", y[test_idx], gcn_pred[test_idx])
mlp_row = metric_row("MLP (features only)", y[test_idx], mlp_pred[test_idx])

n_edges = len(r["edges"])
fraud_count = int(y.sum())
avg_degree = 2 * n_edges / len(y)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Accounts", f"{len(y):,}")
c2.metric("Connections", f"{n_edges:,}")
c3.metric("Potentially fraudulent", f"{fraud_count:,}", f"{fraud_count / len(y):.1%} of nodes")
c4.metric("Average degree", f"{avg_degree:.1f}")

tab1, tab2, tab3, tab4 = st.tabs(["Network view", "Model performance", "Node explorer", "How it works"])

with tab1:
    st.subheader("Transaction network")
    st.caption("Each circle is an account. Edges represent transaction relationships. Node colour shows the synthetic ground-truth class.")
    max_draw = min(120, len(y))
    draw_idx = np.arange(max_draw)
    graph = nx.Graph()
    graph.add_nodes_from(draw_idx.tolist())
    for i, j in r["edges"]:
        if i < max_draw and j < max_draw:
            graph.add_edge(int(i), int(j))
    pos = nx.spring_layout(graph, seed=4, k=0.55)
    fig, ax = plt.subplots(figsize=(10, 6))
    node_colors = ["#d95f02" if y[i] == 1 else "#1b9e77" for i in graph.nodes()]
    nx.draw_networkx_edges(graph, pos, ax=ax, alpha=0.22, width=0.7)
    nx.draw_networkx_nodes(graph, pos, ax=ax, node_color=node_colors, node_size=75, linewidths=0.3, edgecolors="white")
    ax.set_axis_off()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.markdown("**Legend:** 🟢 Normal account · 🟠 Fraudulent account (synthetic label)")
    st.caption(f"For readability, the network plot displays the first {max_draw} accounts; model training uses all {len(y)} accounts.")

with tab2:
    st.subheader("Held-out test performance")
    st.write("Both models use the same node attributes, training nodes, hidden size, and training epochs. The GCN additionally aggregates information from neighboring nodes.")
    perf = pd.DataFrame([gcn_row, mlp_row]).set_index("Model")
    st.dataframe(perf.style.format("{:.3f}"), use_container_width=True)
    m1, m2 = st.columns(2)
    with m1:
        st.markdown("**GCN confusion matrix**")
        cm = confusion_matrix(y[test_idx], gcn_pred[test_idx], labels=[0, 1])
        st.dataframe(pd.DataFrame(cm, index=["Actual normal", "Actual fraud"], columns=["Predicted normal", "Predicted fraud"]))
    with m2:
        st.markdown("**MLP confusion matrix**")
        cm = confusion_matrix(y[test_idx], mlp_pred[test_idx], labels=[0, 1])
        st.dataframe(pd.DataFrame(cm, index=["Actual normal", "Actual fraud"], columns=["Predicted normal", "Predicted fraud"]))
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(r["gcn_losses"], label="GCN training loss")
    ax.plot(r["mlp_losses"], label="MLP training loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Training loss")
    ax.legend()
    ax.grid(alpha=0.2)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption("Precision measures how many flagged accounts are truly fraudulent; recall measures how many fraudulent accounts are detected. F1 balances the two.")

with tab3:
    st.subheader("Inspect an account")
    node_id = st.selectbox("Choose account ID", options=list(range(len(y))))
    neighbors = np.where(r["adjacency"][node_id] > 0)[0]
    neighbors = neighbors[neighbors != node_id]
    p_fraud = float(r["gcn_probs"][node_id, 1])
    actual = "Fraudulent" if y[node_id] else "Normal"
    predicted = "Potential fraud" if gcn_pred[node_id] else "Normal"
    a1, a2, a3 = st.columns(3)
    a1.metric("GCN fraud probability", f"{p_fraud:.1%}")
    a2.metric("Predicted class", predicted)
    a3.metric("Synthetic true class", actual)
    st.write(f"**Connected accounts:** {len(neighbors)}")
    if len(neighbors):
        st.write("Neighbor account IDs:", ", ".join(map(str, neighbors[:40])) + (" ..." if len(neighbors) > 40 else ""))
        neighbor_fraud_share = float(np.mean(y[neighbors]))
        st.write(f"Share of neighboring accounts labelled fraudulent in the synthetic data: **{neighbor_fraud_share:.1%}**")
    feature_names = ["Amount anomaly", "Frequency", "Night activity", "Account-age anomaly", "Location inconsistency", "Device sharing"]
    st.dataframe(pd.DataFrame({"Attribute": feature_names, "Standardized value": x[node_id]}), use_container_width=True)
    st.caption("The ground-truth class is shown for teaching and evaluation. A real deployment would not have this label at prediction time.")

with tab4:
    st.subheader("The GCN in four steps")
    st.markdown("""
1. **Represent the data as a graph.** Accounts are nodes; transaction relationships are edges; account behaviour is stored as node features.
2. **Add self-loops and normalize adjacency.** Each node can use its own features as well as information from its neighbours.
3. **Aggregate and transform.** The two-layer GCN repeatedly combines neighbouring representations, applies trainable weights, and uses a ReLU activation.
4. **Classify.** A softmax output estimates the probability of each class. Cross-entropy loss updates the weights using labelled training nodes only.
    """)
    st.latex(r"\hat A = \tilde D^{-1/2}(A+I)\tilde D^{-1/2}")
    st.latex(r"H^{(1)} = \mathrm{ReLU}(\hat A X W^{(0)})")
    st.latex(r"\hat Y = \mathrm{softmax}(\hat A H^{(1)} W^{(1)})")
    st.markdown("""
**Why use a graph?** Fraudulent accounts may share counterparties, devices, or transaction patterns. A feature-only model sees each account independently; a GCN can incorporate the local network context.

**Important caveat:** this is a small, synthetic, transductive node-classification demonstration. Its metrics do not establish real-world fraud-detection performance. Real systems need time-aware splits, leakage checks, calibrated thresholds, privacy controls, human review, and evaluation on representative production data.
    """)

st.divider()
st.caption("Graph Neural Network Lab · Synthetic educational example · NumPy implementation of a two-layer GCN")
