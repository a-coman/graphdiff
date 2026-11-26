"""
Parse an instance in the .SOIL format and return its graph representation.

    adjacency_matrix, node_labels, edges = SoilToGraph.soilToGraph(text)

Objects are nodes labeled by their class and links are edges labeled by their
association, i.e., edges are (source_id, target_id, association) triples.
The parsing follows the one of the GED tool (ged/soil_to_graph.py), so both
tools build the same graphs.

Two graph variants are provided for graph kernels, which only use node labels:

- nodeLabeledGraph: objects as nodes, links as unlabeled edges.
- associationLabeledGraph: every link is subdivided into an extra node labeled
  by its association, e.g., Person - Ownership - Account, so that the kernel
  also sees association names and parallel links between the same objects.
"""

import re

import EdgeToAdjacency

REGEX_LABELS = re.compile(r"^\s*!\s*new\s+(\w+)\s*\(\s*'([^']+)'\s*\)")
REGEX_EDGES = re.compile(r"^\s*!\s*insert\s*\(([^)]+)\)\s+into\s+(\w+)")


class Pair(object):
    """Entity pair with incremental ID and type, e.g. 0 - Bank"""
    def __init__(self, id, type):
        self.id = id
        self.type = type


def soilToGraph(text):
    """Parse a .SOIL instance and return (adjacency_matrix, node_labels, edges).

    The adjacency matrix counts parallel links, edges are
    (source_id, target_id, association) triples.
    """

    entity_map = {}         # Maps entity names to their IDs and types
    node_labels = {}        # Stores node labels as {id: entity_type}
    unresolved_edges = []   # (source_name, target_name, association)
    entity_indice = 0       # Incremental id for entities

    for line in text.splitlines():
        matcher_labels = REGEX_LABELS.match(line)
        if matcher_labels:
            entity_type = matcher_labels.group(1)
            entity_name = matcher_labels.group(2)
            # Repeated creation statements refer to the same named SOIL object.
            if entity_name in entity_map:
                if entity_map[entity_name].type != entity_type:
                    raise ValueError(
                        "Object {0!r} is declared with conflicting types: {1!r} and {2!r}".format(
                            entity_name, entity_map[entity_name].type, entity_type))
                continue
            entity_map[entity_name] = Pair(entity_indice, entity_type)
            node_labels[entity_indice] = entity_type
            entity_indice += 1
            continue

        matcher_edges = REGEX_EDGES.match(line)
        if matcher_edges:
            split_edges = matcher_edges.group(1).split(",", 1)
            if len(split_edges) != 2:
                continue
            unresolved_edges.append(
                (split_edges[0].strip(), split_edges[1].strip(), matcher_edges.group(2)))

    # Resolve after parsing so relationships may precede their declarations.
    edges = []
    for source, target, association in unresolved_edges:
        missing = [name for name in (source, target) if name not in entity_map]
        if missing:
            raise ValueError("Relationship {0!r} references undeclared object(s): {1}".format(
                association, ", ".join(missing)))
        edges.append((entity_map[source].id, entity_map[target].id, association))

    adgency_matrix = EdgeToAdjacency.convert_to_adjacency_matrix(edges, len(node_labels))
    return adgency_matrix, node_labels, edges


def _binary(adjacency):
    """Collapse link counts to 0/1, since kernels read weights as edge lengths."""
    return [[1 if value else 0 for value in row] for row in adjacency]


def nodeLabeledGraph(node_labels, edges):
    """Objects as nodes labeled by class, links as unlabeled edges.

    Parallel links between the same two objects collapse into one edge.
    """
    adjacency = EdgeToAdjacency.convert_to_adjacency_matrix(edges, len(node_labels))
    return _binary(adjacency), dict(node_labels)


def associationLabeledGraph(node_labels, edges):
    """Subdivide every link into a node labeled by its association.

    A link (a, b, Assoc) becomes a - Assoc - b, so the kernel sees association
    names and parallel links between the same objects stay apart.
    """
    labels = dict(node_labels)
    subdivided = []
    next_id = len(node_labels)
    for source, target, association in edges:
        labels[next_id] = association
        subdivided.append((source, next_id))
        subdivided.append((next_id, target))
        next_id += 1
    adjacency = EdgeToAdjacency.convert_to_adjacency_matrix(subdivided, next_id)
    return _binary(adjacency), labels


# Main for testing purposes
if __name__ == "__main__":
    text = """
    !new Bank('bank2')
    !bank2.country := 'India'
    !bank2.name := 'Bharat Bank'
    !bank2.bic := 'INBBINBB'

    !new Person('person2')
    !person2.age := 45
    !person2.firstName := 'Raj'
    !person2.lastName := 'Kumar'

    !new Account('account2')
    !account2.iban := 'IN0212450000001234567890'
    !account2.balance := 1000000000

    !new Account('account3')
    !account3.iban := 'IN0212450000009876543210'
    !account3.balance := 500000000

    !new Person('person3')
    !person3.age := 32
    !person3.firstName := 'Priya'
    !person3.lastName := 'Kapoor'

    !insert (person2, account2) into Ownership
    !insert (person2, account3) into Ownership
    !insert (person2, account2) into Use
    !insert (person3, account2) into Use
    !insert (person3, account3) into Use
    !insert (bank2, account2) into AccountOfBanks
    !insert (bank2, account3) into AccountOfBanks
    """
    adjacency, labels, edges = soilToGraph(text)
    print(adjacency)
    print(labels)
    print(edges)
    print(nodeLabeledGraph(labels, edges))
    print(associationLabeledGraph(labels, edges))
