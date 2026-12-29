"""Compare repeated individual queries with and without bounded embedding caching."""
import argparse
import json
import time
import numpy as np
from main import SearchEngine

p = argparse.ArgumentParser()
p.add_argument('--index', required=True)
p.add_argument('--queries', required=True)
p.add_argument('--out', default='benchmark_results.json')
a = p.parse_args()
queries = json.loads(open(a.queries).read())
results = {}
reference = None
for name, cache_size in [('no_cache', 0), ('lru_cache_256', 256)]:
    start = time.perf_counter()
    engine = SearchEngine(a.index, cache_size=cache_size)
    cold_answer = engine.query(queries[0])
    cold = time.perf_counter() - start
    # One complete warm-up pass. The final cache contains text embeddings only.
    warmup = [engine.query(q) for q in queries]
    samples = []
    for _ in range(3):
        for q in queries:
            start = time.perf_counter()
            result = engine.query(q)
            samples.append((time.perf_counter() - start) * 1000)
    output = [engine.query(q) for q in queries]
    if reference is None: reference = output
    else: assert output == reference, 'Cache changed outputs'
    results[name] = {'cold_first_query_s': cold, 'warm_median_ms': float(np.median(samples)),
                     'warm_p95_ms': float(np.percentile(samples, 95)), 'samples': len(samples),
                     'cache_size': cache_size}
    del engine
open(a.out, 'w').write(json.dumps(results, indent=2)+'\n')
print(json.dumps(results, indent=2))
