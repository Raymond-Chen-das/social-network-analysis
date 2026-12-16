"""Cross-check the temporal windows and the scope of the graph comparisons."""
import csv
from pathlib import Path
from datetime import date
import networkx as nx
import numpy as np

tables = Path(__file__).resolve().parents[1] / 'outputs' / 'tables'


def rows(name):
    with (tables / name).open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def main():
    graph = next(r for r in rows('louvain_stats.csv') if r['graph'] == 'global')
    assert int(graph['n_taxonomy_overlap']) == sum(
        int(r['n_labelled']) for r in rows('louvain_global.csv'))
    print('NMI scope', graph['n_taxonomy_overlap'], '/', graph['n_nodes'])
    groups = [int(r['n_communities']) for r in rows('bridge_users_cross_community_full.csv')]
    print('in >=2, in 5', sum(n >= 2 for n in groups), groups.count(5))
    series = [r for r in rows('dna_timeline.csv') if r['community'] == 'ai_ml']
    assert len(series) == 37
    complete = []
    for r in series:
        start = date.fromisoformat(r['window_start'])
        end = date.fromisoformat(r['window_end'])
        if (end.year-start.year)*12 + end.month-start.month == 6 and start.day == end.day:
            complete.append(r)
    assert complete == series[:35]
    print('full windows', len(complete), 'start/last full/final truncated:')
    for r in [series[0], complete[-1], series[-1]]:
        print(r['window_start'], r['window_end'], r['modularity_Q'], r['n_louvain_communities'])
    # Recheck the original heuristic on the stored rounded values.
    diffs = np.diff([float(r['modularity_Q']) for r in series])
    flags = []
    for i in range(6, len(diffs)):
        prev = diffs[i-6:i]
        z = abs(diffs[i]-prev.mean())/(prev.std()+1e-9)
        if z > 2:
            if not flags or i-flags[-1][-1][0] > 2:
                flags.append([])
            flags[-1].append((i, z))
    print('candidate indices', [max(group, key=lambda a:a[1])[0]+1 for group in flags])
    # Small control: the same swap call preserves degrees, but need not
    # preserve weights assigned to the original edges.
    g = nx.cycle_graph(20)
    nx.set_edge_attributes(g, 3, 'weight')
    null = g.copy()
    nx.double_edge_swap(null, nswap=40, max_tries=400, seed=42)
    assert dict(g.degree()) == dict(null.degree())
    print('observed and rewired weight totals', g.size(weight='weight'), null.size(weight='weight'))


if __name__ == '__main__':
    main()
