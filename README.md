# Embedding-Based Anomaly Detection for Poisoned Client Filtering in Federated Learning

A research implementation of a **server-side defense for Federated Learning (FL)** that detects suspicious client model updates before they are aggregated into the global model.

The framework is built with **Flower** and **PyTorch** and investigates whether compact representations of client updates can be used to identify poisoned participants efficiently. Client updates are transformed into low-dimensional embeddings, compared using vector-similarity infrastructure, assigned anomaly scores, and filtered before **Federated Averaging (FedAvg)**.

> **Research status:** Active research prototype. The current experimental pipeline focuses on CIFAR-10 and is being extended toward non-IID evaluation and additional datasets.

---

## Research Motivation

Federated Learning allows multiple clients to collaboratively train a shared model without sending their raw training data to a central server. However, the server must still trust the model updates submitted by participating clients.

A malicious or compromised client can exploit this trust by submitting a poisoned update that degrades the global model or pushes training toward unintended behavior.

This project studies a defense that inserts an **anomaly-detection stage between client training and FedAvg aggregation**. Instead of immediately averaging every received update, the server first analyzes how each client differs from the rest of the federation.

---

## Core Idea

For each federated-learning round:

1. The server distributes the current global model to participating clients.
2. Each client trains locally on its own data.
3. Clients return their updated model parameters and training information.
4. Each client update is converted into a compact embedding vector.
5. The embeddings are stored and compared using a vector-search backend.
6. A client-level anomaly score is calculated from embedding distances.
7. Suspicious updates can be excluded before aggregation.
8. The remaining client updates are aggregated with FedAvg to produce the next global model.



## Methodology

### Federated Learning

The implementation uses **Flower** to simulate the federated-learning workflow and **PyTorch** for model training. Standard **FedAvg** serves as the aggregation baseline.

Under ordinary FedAvg, all selected client updates are aggregated according to their contribution. In this project, an additional monitoring layer is placed before aggregation so that abnormal updates can be identified before they affect the global model.

### Compact Client Embeddings

Instead of comparing full neural-network parameter tensors directly, each client update is represented by a compact embedding.

The current representation is a **12-dimensional, L2-normalized vector** designed to summarize structural and behavioral characteristics of the submitted update, including global update statistics, selected layer-level information, and local training information.

This compression makes client-to-client comparison considerably more manageable than operating directly over the complete model parameter space.

### Anomaly Scoring

Client embeddings are compared using **Euclidean distance**.

For client i, the anomaly score is based on its mean distance from the other participating clients in the same round:

The highest-scoring or otherwise suspicious client can then be removed before FedAvg aggregation.

### Vector Database Backends

The research compares three vector-search backends:

| Backend | Role in the project |
| **Qdrant** | Stores and queries client embeddings using vector similarity search. |
| **FAISS** | Provides efficient local similarity search over client vectors. |
| **ChromaDB** | Provides an additional vector-store implementation for comparison and cross-validation. |

Using multiple backends also supports current work on a **cross-database disagreement score**, where anomaly evidence from the different vector databases can be combined instead of relying on a single backend.


## Threat Model

The current implementation primarily studies **poisoned or anomalous client updates** in which a malicious participant causes its local model update to differ substantially from benign participants.

The defense assumes that suspicious behavior produces a measurable deviation in the compact embedding space. The server does **not** require access to clients' raw local data.

Current limitations include scenarios where:

- multiple malicious clients collude,
- an adaptive attacker intentionally mimics benign update statistics,
- client data are strongly non-IID, or
- a backdoor/model-replacement attack remains close to the benign embedding distribution.

These cases are part of the continuing research direction rather than claims of the current implementation.

## Current Experimental Setup

The current research pipeline uses:

- **Dataset:** CIFAR-10
- **Federated-learning framework:** Flower
- **Deep-learning framework:** PyTorch
- **Aggregation:** FedAvg
- **Defense location:** Server side, before aggregation
- **Embedding dimensionality:** 12
- **Embedding normalization:** L2 normalization
- **Anomaly metric:** Mean pairwise Euclidean distance
- **Vector backends:** Qdrant, FAISS, and ChromaDB
- **Primary evaluation goal:** Detect poisoned client updates while preserving global-model performance

Experiments vary the number of clients, number of communication rounds, and poisoning configuration to study how these factors affect attack detection and global-model recovery.

---

## Installation

### 1. Clone the repository

```bash
git clone 
cd 
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```powershell
.venv\Scripts\activate
```

### 3. Install the project

The project dependencies are defined in `pyproject.toml`.

```bash
pip install -e .
```

---

## Running the Federated Simulation

From the repository root, run:

```bash
flwr run 
```

Flower will start the configured simulation using the parameters defined by the project configuration and strategy implementation.

Depending on the selected experiment, the run may include client training, poisoned-client simulation, embedding generation, vector-database similarity analysis, anomaly scoring, filtering, FedAvg aggregation, and metric logging.

---


## Current Research Extensions

Development is continuing beyond the original CIFAR-10 experiments. Current and planned extensions include:

### 1. Non-IID Federated Data

The original experiments primarily provide a controlled baseline. The next stage evaluates the defense when clients have heterogeneous local data distributions, where benign clients may naturally appear different from one another.

### 2. MNIST and FEMNIST

Additional experiments are being developed with:

- **MNIST** for a simpler controlled extension of the pipeline, and
- **FEMNIST** for more realistic federated and non-IID client distributions.

### 3. Cross-Database Disagreement Score

Instead of treating the Qdrant, FAISS, and ChromaDB outputs independently, their anomaly evidence can be combined into a shared representation or ensemble score.

The goal is to study whether agreement across multiple vector-search systems produces a more reliable malicious-client decision.

### 4. Hard vs. Soft Decisions

Two defense strategies are being investigated:

- **Hard decision:** completely remove a client whose anomaly evidence exceeds a threshold.
- **Soft decision:** convert anomaly/disagreement evidence into a weight so suspicious clients contribute less to FedAvg rather than being immediately removed.

### 5. Stronger Adversaries

Future evaluation will consider more difficult threat models, including colluding clients, adaptive attackers, backdoor attacks, and model-replacement attacks.

---


## Publication

This work is associated with:

**H. Dhillon and B. Chandra Singh, “Embedding-Based Anomaly Detection for Poisoned Client Filtering in Federated Learning,” IEEE International Conference on Intelligence and Security Informatics (ISI 2026).**

The repository should be treated as an evolving research implementation; experimental code may continue to change as the work is extended beyond the conference version.

---

## Technologies

![Python](https://img.shields.io/badge/Python-3.x-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![Flower](https://img.shields.io/badge/Flower-Federated%20Learning-purple)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20Database-red)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-green)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Database-yellow)

**Primary tools:** Python, Flower, PyTorch, NumPy, Qdrant, FAISS, and ChromaDB.

---

## Reproducibility Notes

Federated-learning results depend on several experimental choices, including random initialization, client sampling, local data partitions, number of communication rounds, poisoning configuration, and anomaly-filtering parameters.

For meaningful comparisons, keep these settings consistent across baseline and defended runs and record the random seed and experiment configuration used for each result.

---

## Citation

If you use this repository or build on the associated research, please cite the conference paper:

```bibtex
@inproceedings{dhillon2026embedding,
  title     = {Embedding-Based Anomaly Detection for Poisoned Client Filtering in Federated Learning},
  author    = {Dhillon, Harsharan and Singh, Bikash Chandra},
  booktitle = {2026 IEEE International Conference on Intelligence and Security Informatics (ISI)},
  year      = {2026}
}
```

---

## Disclaimer

This repository is intended for **research and experimental use**. It is not a production-ready federated-learning security system, and the current defense should not be interpreted as protection against every poisoning or Byzantine attack strategy.