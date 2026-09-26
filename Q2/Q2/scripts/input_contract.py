"""Shared Attachment 2 token, label and hash validation for Q2."""
import hashlib
import numpy as np


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def validated_text_bert(raw, name):
    a = np.asarray(raw)
    if a.ndim != 3 or a.shape[1:] != (3, 50) or not np.isfinite(a).all():
        raise ValueError(f'{name}: bad text_bert')
    if not np.equal(a, np.rint(a)).all():
        raise ValueError(f'{name}: fractional text_bert')
    ids, mask, types = (a[:, i, :].astype(np.int64, copy=False) for i in range(3))
    if np.any((ids < 0) | (ids >= 30522)) or not np.isin(mask, (0, 1)).all() or not np.isin(types, (0, 1)).all():
        raise ValueError(f'{name}: invalid token IDs or masks')
    lengths = mask.sum(1)
    if np.any(lengths < 3) or not np.array_equal(mask.astype(bool), np.arange(50)[None, :] < lengths[:, None]):
        raise ValueError(f'{name}: non-prefix attention mask')
    if not np.all(ids[:, 0] == 101):
        raise ValueError(f'{name}: missing CLS token')
    content = (np.arange(50)[None, :] > 0) & (np.arange(50)[None, :] < lengths[:, None] - 1)
    return ids, mask, types, content


def labels(batch, name):
    cls = np.asarray(batch['classification_labels'])
    reg = np.asarray(batch['regression_labels'])
    if cls.ndim != 1 or reg.shape != cls.shape or not np.isin(cls, (0, 1, 2)).all() or not np.isfinite(reg).all() or np.any(np.abs(reg) > 3):
        raise ValueError(f'{name}: invalid labels')
    ids = list(map(str, batch['id']))
    if len(ids) != len(cls) or len(set(ids)) != len(ids):
        raise ValueError(f'{name}: duplicate or missing IDs')
    return ids, cls.astype(np.int64), reg.astype(np.float32)
