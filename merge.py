"""Concatenate the shard result files of one job into the file the figure, table
and text scripts read.  Shards are disjoint by construction; the 'params' record
is kept once and asserted to be identical across shards."""
import json, glob, sys, os


def merge(pattern, out, key=None):
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit('no shards matching %r' % pattern)
    first = json.load(open(files[0]))
    if isinstance(first, dict):                 # keyed diagnostics, not run records
        out_d = {}
        for f in files:
            out_d.update(json.load(open(f)))
        json.dump(out_d, open(out, 'w'))
        print('%-22s <- %2d shards, %4d keys' % (out, len(files), len(out_d)))
        return
    res, params = [], None
    for f in files:
        for r in json.load(open(f)):
            if r.get('tag') == 'params' or r.get('method') == 'params':
                if params is None:
                    params = r
                elif r != params:
                    raise SystemExit('shard %s disagrees on the run constants' % f)
                continue
            res.append(r)
    if key is not None:
        res = list({tuple(r.get(k) for k in key): r for r in res}.values())
    json.dump(([params] if params else []) + res, open(out, 'w'))
    print('%-22s <- %2d shards, %4d records' % (out, len(files), len(res)))


if __name__ == '__main__':
    merge(sys.argv[1], sys.argv[2],
          key=(sys.argv[3].split(',') if len(sys.argv) > 3 else None))
