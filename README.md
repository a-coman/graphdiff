# graphdiff
**Paper**: "LLM-based Generation of Realistic and Diverse Domain Model Instances". [ArXiv Preprint](https://arxiv.org/pdf/2604.10350)

**Repository**: Main repository with examples [instagen](https://github.com/a-coman/instagen)

This repository provides tools for converting instances in USE (UML-based Specification Environment) [.SOIL] to graph representations and compute graph kernels for similarity analysis. It convert edge lists representation of graphs to adjacency matrices, create a graph representation from instances in the USE environment (.SOIL), and compute graph similarities using GraKeL.

## Background

**GraKel** uses to main structures to represent a graph: adjacency matrix and the list of edges. In our case for graphs that contain node labels, we are using an **adjacency matrix** and a **dictionary keyed by node indices** to their labels as its the easiest way to extract a graph representation from the USE instance.

**Example from** ***[1]***:

![alt text](https://ysig.github.io/GraKeL/0.1a8/_images/example_graph_labeled.svg)

```
adj = [[0, 1, 1], [1, 0, 0], [1, 0, 0]]
node_labels = {0: 'a', 1: 'b', 2: 'a'}
G = Graph(adj, node_labels=node_labels)
```

## Usage

### Process a complete dataset

`main.py` recursively finds experiment directories containing `gen1`, `gen2`,
and similar generation folders. It writes two reports inside every experiment
directory, one per graph kernel:

- `grakel_sp.md`: shortest-path kernel (`ShortestPath`).
- `grakel_wl.md`: Weisfeiler-Lehman subtree kernel (`WeisfeilerLehman` with `VertexHistogram`).

Each report computes two graph variants, since GraKeL kernels only use node labels:

- `nodes`: objects are nodes labeled by their class, links are unlabeled edges.
  Parallel links between the same two objects collapse into one edge.
- `associations`: every link is subdivided into an extra node labeled by its
  association (e.g., `Person - Ownership - Account`), so the kernel also sees
  association names and parallel links. Since this doubles the hops between
  objects, WL runs twice as many iterations for this variant (`--wl-iterations`
  sets the node-variant value, default 2).

Kernels are cosine-normalized, `k(x, y) = K(x, y) / sqrt(K(x, x) K(y, y))`, and
the normalized dissimilarity is `sqrt(1 - k(x, y))` in [0, 1]. Because of the
normalization, the score compares the proportions of patterns and is largely
insensitive to instance size, which complements the size-sensitive GED. A graph
with a zero feature vector (e.g., a single object has no shortest paths) gets
dissimilarity 0 to another such graph and 1 to any other graph. Each report
starts with the mean and standard deviation over all unordered pairs, followed
by the dissimilarity and kernel matrices of both variants. At the end, the
script prints a summary table over all experiments.

```bash
uv run main.py --dataset /Users/andrei/Repos/llm-viewer/public/data/dataset/GPT_5_2
```

Preview the experiment directories without processing or writing files:

```bash
uv run main.py --dry-run /Users/andrei/Repos/llm-viewer/public/data/dataset/GPT_5_2
```

Compute a single kernel or change the WL iterations:

```bash
uv run main.py --kernel wl --wl-iterations 1 /Users/andrei/Repos/llm-viewer/public/data/dataset/GPT_5_2
```

#### ``EdgeToAdjacency.py`` 
Converts edge lists tuples to adjacency matrices ***[2]***.

#### ``SoilToGraph.py`` 
Converts instances in USE (UML-based Specification Environment) [.SOIL] to graph representations. Edges are `(source, target, association)` triples, parsed like in the GED tool. `nodeLabeledGraph` and `associationLabeledGraph` build the two kernel variants described above.

#### ``SoilToConnected.py`` 
Helper function to parse an instance in the .SOIL format with disconnected intances (graphs) and return separate files for each conneted instance (graph), i.e., g1.soil, g2.soil, g3.soil, ...

### Example
Given an instance as the following:

```
!new Person('person2')
!person2.age := 45
!person2.firstName := 'Raj'
!person2.lastName := 'Kumar'

!new Account('account2')
!account2.iban := 'IN0212450000001234567890'
!account2.balance := 1000000000

!insert (person2, account2) into Ownership
```
Based on RegEx, we can extract:
- The entityType i.e. Person, Account, etc. from the ``!new`` keyword [which will be used for **node labels**] 
- The entityName i.e. person2, account2, etc. from the ``!new`` keyword [which with the entityIndice (incremental) we can obtain the **edge tuple list** from the ``!insert`` keyword]

In the above example:
```
entiy_map -> {person2:['Person', 0], account2:['Account', 1]}
edges -> [(0, 1, 'Ownership')]
adj_matrix -> [[0, 1], [1, 0]]
node_labels -> {0: 'Person', 1: 'Account'}
```

#### ``GraphDiff.py`` 
Parses a .SOIL file to String, gets its graph representation using SoilToGraph, and computes graph similarities with the shortest-path kernel of GraKeL.

## Installation
The project uses [uv](https://docs.astral.sh/uv/) and Python 3.13. No manual setup is needed, since `uv run` creates the environment from `pyproject.toml` and `uv.lock` on first use (see the commands in Usage).

## Attributions

***[1]*** **GraKeL Library**:
https://ysig.github.io/GraKeL/0.1a8/documentation/introduction.html
https://github.com/ysig/GraKeL

***[2]*** **Converting edge list to adjacency matrix**:
https://youcademy.org/conversion-between-edge-list-adjacency-matrix/#:~:text=To%20convert%20from%20an%20edge,the%20edge%2C%20if%20applicable

## License
**graphdiff** is copyright © 2025-2026 Andrei Coman and is licensed under the **GNU General Public License v3.0 or later** (see `LICENSE` in this repo). graphdiff uses libraries from third parties (such as GraKeL, NumPy, and SciPy), each under its own license. See `pyproject.toml` for the full list of dependencies.
