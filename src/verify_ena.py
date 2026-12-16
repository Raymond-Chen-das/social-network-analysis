"""Cosine between upper triangles, with and without changing tag participation."""
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1] / 'outputs' / 'tables'
def cosine(a, b):
    ix = np.triu_indices(len(a), k=1)
    u, v = a[ix].astype(float), b[ix].astype(float)
    assert np.linalg.norm(u) * np.linalg.norm(v) > 0
    return u @ v / (np.linalg.norm(u)*np.linalg.norm(v))

if __name__ == '__main__':
    for group, n, expected in [('llm', 20, .20942), ('ai_ml', 97, .90597)]:
        a, b = [np.load(root / f'ena_{group}_{period}.npy', allow_pickle=False)
                for period in ('pre', 'post')]
        for m in (a,b):
            assert m.shape == (n,n) and np.allclose(m,m.T) and not m.diagonal().any()
        keep = (a.sum(axis=1)>0) & (b.sum(axis=1)>0)
        full = cosine(a,b)
        assert np.isclose(full, expected, atol=.00001)
        print(group, n, full, 'both active', int(keep.sum()), cosine(a[keep][:,keep],b[keep][:,keep]))
