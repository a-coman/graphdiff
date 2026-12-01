#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compute GraKeL kernels for every experiment contained in a dataset directory."""

from __future__ import print_function

import argparse
import os
import re
import sys

import SoilToGraph


GEN_DIRECTORY = re.compile(r"^gen([1-9][0-9]*)$")


def generation_directories(path):
    """Return (generation_number, directory_name) pairs in numeric order."""
    generations = []
    for item in os.listdir(path):
        item_path = os.path.join(path, item)
        match = GEN_DIRECTORY.match(item)
        if match and os.path.isdir(item_path):
            generations.append((int(match.group(1)), item))
    return sorted(generations)


def find_experiments(dataset_path):
    """Find directories that directly contain one or more gen<number> folders."""
    experiments = []
    for root, directories, _ in os.walk(dataset_path):
        if any(GEN_DIRECTORY.match(directory) for directory in directories):
            experiments.append(root)
            # Generation directories contain inputs, not nested experiments.
            directories[:] = [
                directory
                for directory in directories
                if not GEN_DIRECTORY.match(directory)
            ]
    return sorted(experiments)


def is_cot_experiment(path):
    return "CoT" in os.path.normpath(path).split(os.sep)


def should_process(filename, cot_experiment):
    if not filename.endswith(".soil"):
        return False
    if cot_experiment and (
        filename.startswith("output") or filename.startswith("temp")
    ):
        return False
    return True


def read_file(path):
    with open(path, "r") as source:
        return source.read()


def save_file(content, path):
    with open(path, "w") as destination:
        destination.write(content)


def array_to_markdown_table(matrix, names):
    display_names = [name.replace(".soil", "") for name in names]
    header = "|       | " + " | ".join(display_names) + " |"
    separator = "|-------|" + "|".join(["---"] * len(display_names)) + "|"
    rows = []

    for row_index, row in enumerate(matrix):
        cells = ["**{0}**".format(display_names[row_index])]
        for column_index, value in enumerate(row):
            if column_index >= row_index:
                cells.append("{0:.6f}".format(value))
            else:
                cells.append("")
        rows.append("| " + " | ".join(cells) + " |")

    return "\n".join([header, separator] + rows)


KERNELS = ("sp", "wl")
KERNEL_NAMES = {
    "sp": "Shortest-path kernel (GraKeL ShortestPath, normalized)",
    "wl": "Weisfeiler-Lehman subtree kernel (GraKeL WeisfeilerLehman + VertexHistogram, normalized)",
}
VARIANTS = (
    ("nodes", "Node labels only (objects labeled by class, links as unlabeled edges)"),
    ("associations", "Association labels (every link subdivided into a node labeled by its association)"),
)
# Subdividing links doubles the hops between objects, so the association
# variant runs twice as many WL iterations to cover the same object neighborhood.
WL_ITERATION_FACTOR = {"nodes": 1, "associations": 2}


def wl_iterations_for(variant, wl_iterations):
    return wl_iterations * WL_ITERATION_FACTOR[variant]


def variant_description(kernel_name, variant, description, wl_iterations):
    if kernel_name != "wl":
        return description
    return "{0}. WL iterations: {1}.".format(
        description, wl_iterations_for(variant, wl_iterations)
    )


def build_kernel(kernel_name, wl_iterations):
    from grakel.kernels import ShortestPath, VertexHistogram, WeisfeilerLehman

    if kernel_name == "sp":
        return ShortestPath(normalize=False)
    return WeisfeilerLehman(
        n_iter=wl_iterations, base_graph_kernel=VertexHistogram, normalize=False
    )


def normalize_kernel(raw):
    """Cosine-normalize a kernel matrix, k(x, y) = K(x, y) / sqrt(K(x, x) K(y, y)).

    A graph without features (e.g., no shortest paths for a single object) has
    K(x, x) = 0. As for GED, where D(empty, empty) = 0, two such graphs get
    similarity 1 and a featureless graph gets similarity 0 to any other graph.
    Returns the normalized matrix and the number of featureless graphs.
    """
    import numpy as np

    diagonal = np.diag(raw).astype(float)
    empty = diagonal <= 0
    scale = np.sqrt(np.where(empty, 1.0, diagonal))
    kernel = raw / np.outer(scale, scale)
    kernel[empty, :] = 0.0
    kernel[:, empty] = 0.0
    kernel[np.ix_(empty, empty)] = 1.0
    return kernel, int(empty.sum())


def upper_triangle_summary(matrix):
    """Mean and standard deviation over unordered pairs (i < j)."""
    import numpy as np

    values = matrix[np.triu_indices(matrix.shape[0], k=1)]
    if values.size == 0:
        return float("nan"), float("nan"), 0
    return float(np.mean(values)), float(np.std(values)), int(values.size)


def load_graphs(experiment_path):
    """Parse every eligible .soil file of an experiment."""
    instances = []
    cot_experiment = is_cot_experiment(experiment_path)

    for generation_number, generation_name in generation_directories(experiment_path):
        generation_path = os.path.join(experiment_path, generation_name)
        for filename in sorted(os.listdir(generation_path)):
            if not should_process(filename, cot_experiment):
                continue

            input_path = os.path.join(generation_path, filename)
            if not os.path.isfile(input_path):
                continue

            _, labels, edges = SoilToGraph.soilToGraph(read_file(input_path))
            instances.append((os.path.join(generation_name, filename), labels, edges))

    if not instances:
        raise ValueError("no eligible .soil files found")
    return instances


def compute_dissimilarities(instances, kernel_name, wl_iterations):
    """Return {variant: (kernel, dissimilarity)} for one kernel."""
    import numpy as np
    from grakel import Graph

    builders = {
        "nodes": SoilToGraph.nodeLabeledGraph,
        "associations": SoilToGraph.associationLabeledGraph,
    }
    results = {}
    for variant, _ in VARIANTS:
        graphs = []
        for _, labels, edges in instances:
            adjacency, graph_labels = builders[variant](labels, edges)
            graphs.append(Graph(initialization_object=adjacency, node_labels=graph_labels))
        raw = build_kernel(
            kernel_name, wl_iterations_for(variant, wl_iterations)
        ).fit_transform(graphs)
        kernel, featureless = normalize_kernel(np.asarray(raw, dtype=float))
        dissimilarity = np.sqrt(np.clip(1.0 - kernel, 0.0, 1.0))
        np.fill_diagonal(dissimilarity, 0.0)
        results[variant] = (kernel, dissimilarity, featureless)
    return results


def kernel_report(instances, results, kernel_name, wl_iterations):
    graph_names = [name for name, _, _ in instances]
    result = [
        "# {0}\n\n".format(KERNEL_NAMES[kernel_name]),
        "Normalized dissimilarity is `sqrt(1 - k(x, y))` with the normalized kernel "
        "`k(x, y) = K(x, y) / sqrt(K(x, x) K(y, y))`. It lies in [0, 1]: 0 denotes "
        "graphs with the same proportions of patterns, higher values denote greater "
        "structural diversity. Because of the normalization, the score is largely "
        "insensitive to instance size.\n\n",
        "# Summary\n\n",
        "| Variant | Graphs | Featureless graphs | Pairs | Mean | Std |\n",
        "|---|---|---|---|---|---|\n",
    ]
    for variant, _ in VARIANTS:
        mean, std, pairs = upper_triangle_summary(results[variant][1])
        result.append(
            "| {0} | {1} | {2} | {3} | {4:.4f} | {5:.4f} |\n".format(
                variant, len(instances), results[variant][2], pairs, mean, std
            )
        )
    result.append(
        "\nFeatureless graphs have a zero kernel feature vector, e.g., a single "
        "object has no shortest paths. Two of them get dissimilarity 0 and a "
        "featureless graph gets dissimilarity 1 to any other graph.\n\n"
    )

    for variant, description in VARIANTS:
        kernel, dissimilarity, _ = results[variant]
        result.extend(
            [
                "# Variant: {0}\n\n{1}\n\n".format(
                    variant,
                    variant_description(kernel_name, variant, description, wl_iterations),
                ),
                "## Normalized dissimilarity 2D table\n\n",
                array_to_markdown_table(dissimilarity, graph_names),
                "\n\n## Kernel 2D table\n\n",
                array_to_markdown_table(kernel, graph_names),
                "\n\n",
            ]
        )

    result.append("# Adj, edge, label\n```\n")
    for name, labels, edges in instances:
        result.append("Labels-{0}: {1}\n\n".format(name, labels))
        result.append("Edges-{0}: {1}\n\n".format(name, edges))
    result.append("```\n")
    return "".join(result)


def process_experiment(experiment_path, output_prefix, kernels, wl_iterations):
    """Write <prefix>_<kernel>.md per kernel and return the summaries."""
    instances = load_graphs(experiment_path)
    summaries = {}
    output_paths = []
    for kernel_name in kernels:
        results = compute_dissimilarities(instances, kernel_name, wl_iterations)
        output_path = os.path.join(
            experiment_path, "{0}_{1}.md".format(output_prefix, kernel_name)
        )
        save_file(kernel_report(instances, results, kernel_name, wl_iterations), output_path)
        output_paths.append(output_path)
        for variant, _ in VARIANTS:
            summaries[(kernel_name, variant)] = upper_triangle_summary(results[variant][1])
    return output_paths, len(instances), summaries


def summary_table(rows, kernels):
    """Markdown table with one row per experiment and one column per kernel/variant."""
    columns = [(kernel, variant) for kernel in kernels for variant, _ in VARIANTS]
    header = "| Experiment | " + " | ".join(
        "{0} {1}".format(kernel.upper(), variant) for kernel, variant in columns
    ) + " |"
    separator = "|---|" + "|".join(["---"] * len(columns)) + "|"
    lines = [header, separator]
    for name, summaries in rows:
        cells = [
            "{0:.2f} ± {1:.2f}".format(summaries[column][0], summaries[column][1])
            for column in columns
        ]
        lines.append("| {0} | {1} |".format(name, " | ".join(cells)))
    return "\n".join(lines)


def parse_arguments(argv):
    parser = argparse.ArgumentParser(
        description=(
            "Recursively run graph-kernel comparisons for every experiment "
            "directory containing gen<number> folders."
        )
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        help="Dataset or individual experiment directory",
    )
    parser.add_argument(
        "--dataset",
        dest="dataset_option",
        help="Dataset or individual experiment directory",
    )
    parser.add_argument(
        "--output-prefix",
        default="grakel",
        help="Output files are <prefix>_sp.md and <prefix>_wl.md (default: grakel)",
    )
    parser.add_argument(
        "--kernel",
        choices=("sp", "wl", "all"),
        default="all",
        help="Graph kernel to compute (default: all)",
    )
    parser.add_argument(
        "--wl-iterations",
        type=int,
        default=2,
        help="Weisfeiler-Lehman iterations for the node-label variant; the "
        "association variant uses twice as many (default: 2)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List discovered experiments without processing or writing files",
    )
    return parser.parse_args(argv)


def main(argv=None):
    arguments = parse_arguments(argv)
    if arguments.dataset and arguments.dataset_option:
        print("Pass the dataset either positionally or with --dataset, not both.", file=sys.stderr)
        return 2
    dataset = arguments.dataset_option or arguments.dataset
    if not dataset:
        print("A dataset directory is required. Pass PATH or --dataset PATH.", file=sys.stderr)
        return 2

    dataset_path = os.path.abspath(os.path.expanduser(dataset))

    if not os.path.isdir(dataset_path):
        print("Dataset directory does not exist: {0}".format(dataset_path), file=sys.stderr)
        return 2

    experiments = find_experiments(dataset_path)
    if not experiments:
        print("No experiment directories containing gen<number> folders were found.", file=sys.stderr)
        return 1

    print("Found {0} experiment(s) under {1}".format(len(experiments), dataset_path))
    if arguments.dry_run:
        for experiment_path in experiments:
            print(experiment_path)
        return 0

    kernels = KERNELS if arguments.kernel == "all" else (arguments.kernel,)
    failures = []
    rows = []
    for index, experiment_path in enumerate(experiments, start=1):
        print("[{0}/{1}] {2}".format(index, len(experiments), experiment_path))
        try:
            output_paths, graph_count, summaries = process_experiment(
                experiment_path, arguments.output_prefix, kernels, arguments.wl_iterations
            )
            for output_path in output_paths:
                print("  Wrote {0} graphs to {1}".format(graph_count, output_path))
            rows.append((os.path.relpath(experiment_path, dataset_path), summaries))
        except Exception as error:
            failures.append((experiment_path, error))
            print("  FAILED: {0}".format(error), file=sys.stderr)

    if rows:
        print("\nMean ± std normalized dissimilarity over instance pairs:\n")
        print(summary_table(rows, kernels))

    if failures:
        print("\n{0} experiment(s) failed:".format(len(failures)), file=sys.stderr)
        for experiment_path, error in failures:
            print("- {0}: {1}".format(experiment_path, error), file=sys.stderr)
        return 1

    print("\nCompleted all {0} experiment(s).".format(len(experiments)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
