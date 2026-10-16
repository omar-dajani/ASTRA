# Code Explanation Agent - Evaluation Report

## Configuration
```json
{
  "cmd": "evaluate",
  "no_mbpp": false,
  "no_seed": false,
  "mbpp_cache": "/root/.cache/codexplain/mbpp.jsonl",
  "representation": "ast",
  "shingle_k": 4,
  "num_perm": 128,
  "threshold": 0.3,
  "bands": null,
  "rows": null,
  "backend": "offline",
  "model": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
  "max_new_tokens": 512,
  "temperature": 0.0,
  "device_map": null,
  "experiments": "retrieval,explain,scaling,ablation",
  "systems": "direct,random,full_scan,lsh",
  "n": 100,
  "k": 3,
  "min_similarity": 0.0,
  "level": "beginner",
  "mode": "chain",
  "repeats": 1,
  "judge": false,
  "judge_backend": null,
  "judge_model": null,
  "sizes": "500,1000,2000,5000,10000,20000",
  "seed": 0,
  "out": "results",
  "corpus_size": 489,
  "query_count": 500
}
```

## Retrieval quality & efficiency

| retriever | queries | recall@k | recall@k_above_t | mean_true_jaccard | top1_jaccard_ratio | concept_precision | avg_returned | empty_rate | avg_candidates | candidate_fraction | latency_p50_ms | latency_p95_ms | peak_mem_kb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full_scan | 500 | 1.000 | 1.000 | 0.308 | 1.000 | 0.854 | 3.000 | 0.000 | 489.000 | 1.000 | 4.310 | 5.815 | 44.832 |
| lsh | 500 | 0.435 | 0.852 | 0.341 | 0.733 | 0.909 | 1.998 | 0.204 | 5.104 | 0.010 | 0.877 | 1.890 | 85.798 |
| lsh_exact_rerank | 500 | 0.458 | 0.880 | 0.342 | 0.742 | 0.907 | 1.998 | 0.204 | 5.104 | 0.010 | 0.707 | 1.770 | 85.794 |
| random | 500 | 0.007 | 0.006 | 0.033 | 0.114 | 0.614 | 3.000 | 0.000 | 3.000 | 0.006 | 0.035 | 0.044 | 4.444 |

**Index:** items=489, bands=37, rows=3, buckets=15510, mean_bucket_size=1.17, max_bucket_size=18, effective_threshold=0.3, index_size_kb=994, build_seconds=0.122, corpus_size=489

## End-to-end explanation

| system | runs | avg_examples | avg_prompt_tokens | avg_context_tokens | avg_completion_tokens | avg_candidates | retrieval_ms | latency_p50_ms | latency_p95_ms | error_rate | empty_rate | format_adherence | concept_coverage | identifier_grounding | context_leakage | flesch | consistency | peak_rss_mb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| direct | 100 | 0.000 | 275.830 | 0.000 | 71.240 | 0.000 | 0.000 | 2.158 | 2.813 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 63.410 | - | 92.145 |
| random | 100 | 3.000 | 642.320 | 281.490 | 71.240 | 3.000 | 0.017 | 2.229 | 2.875 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 63.410 | - | 92.145 |
| full_scan | 100 | 3.000 | 616.210 | 255.380 | 71.240 | 489.000 | 2.199 | 4.440 | 6.283 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 63.410 | - | 92.152 |
| lsh | 100 | 1.890 | 504.210 | 163.780 | 71.240 | 5.500 | 0.367 | 2.606 | 3.711 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 63.410 | - | 92.152 |

## Scaling with corpus size

| corpus_size | retriever | latency_mean_ms | latency_p95_ms | avg_candidates | build_s | index_kb |
|---|---|---|---|---|---|---|
| 500 | full_scan | 2.625 | 4.932 | 500.000 | 0.042 | 1013.789 |
| 500 | lsh | 0.243 | 0.478 | 4.270 | 0.042 | 1013.789 |
| 1000 | full_scan | 3.958 | 5.262 | 1000.000 | 0.092 | 1931.672 |
| 1000 | lsh | 0.262 | 0.485 | 7.030 | 0.092 | 1931.672 |
| 2000 | full_scan | 8.393 | 10.559 | 2000.000 | 0.173 | 3750.633 |
| 2000 | lsh | 0.296 | 0.562 | 12.900 | 0.173 | 3750.633 |
| 5000 | full_scan | 21.138 | 29.063 | 5000.000 | 0.463 | 9094.781 |
| 5000 | lsh | 0.400 | 0.853 | 29.130 | 0.463 | 9094.781 |
| 10000 | full_scan | 47.610 | 68.293 | 10000.000 | 1.188 | 17744.766 |
| 10000 | lsh | 0.602 | 1.477 | 57.040 | 1.188 | 17744.766 |
| 20000 | full_scan | 92.861 | 120.844 | 20000.000 | 2.612 | 34706.695 |
| 20000 | lsh | 0.905 | 2.905 | 112.200 | 2.612 | 34706.695 |

## LSH ablation (threshold x representation x shingle size)

| representation | shingle_k | threshold | bands | rows | recall@k | recall@k_above_t | concept_precision | empty_rate | avg_returned | candidate_fraction | latency_p50_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ast | 3 | 0.200 | 28 | 2 | 0.734 | 0.753 | 0.856 | 0.000 | 3.000 | 0.359 | 4.008 |
| ast | 3 | 0.300 | 37 | 3 | 0.703 | 0.830 | 0.858 | 0.008 | 2.948 | 0.252 | 2.458 |
| ast | 3 | 0.400 | 32 | 4 | 0.544 | 0.853 | 0.859 | 0.086 | 2.524 | 0.025 | 1.078 |
| ast | 3 | 0.500 | 25 | 5 | 0.345 | 0.850 | 0.894 | 0.312 | 1.582 | 0.007 | 0.852 |
| ast | 4 | 0.200 | 28 | 2 | 0.657 | 0.812 | 0.858 | 0.018 | 2.876 | 0.053 | 1.272 |
| ast | 4 | 0.300 | 37 | 3 | 0.435 | 0.852 | 0.909 | 0.204 | 1.998 | 0.010 | 0.935 |
| ast | 4 | 0.400 | 32 | 4 | 0.272 | 0.857 | 0.888 | 0.460 | 1.058 | 0.004 | 0.816 |
| ast | 4 | 0.500 | 25 | 5 | 0.163 | 0.898 | 0.929 | 0.682 | 0.560 | 0.002 | 0.760 |
| ast | 5 | 0.200 | 28 | 2 | 0.564 | 0.875 | 0.850 | 0.114 | 2.428 | 0.064 | 1.268 |
| ast | 5 | 0.300 | 37 | 3 | 0.342 | 0.918 | 0.891 | 0.398 | 1.342 | 0.006 | 0.848 |
| ast | 5 | 0.400 | 32 | 4 | 0.195 | 0.906 | 0.916 | 0.624 | 0.684 | 0.002 | 0.793 |
| ast | 5 | 0.500 | 25 | 5 | 0.123 | 0.933 | 0.947 | 0.764 | 0.392 | 0.001 | 0.745 |
| token | 3 | 0.200 | 28 | 2 | 0.750 | 0.759 | 0.832 | 0.000 | 3.000 | 0.406 | 4.289 |
| token | 3 | 0.300 | 37 | 3 | 0.689 | 0.785 | 0.833 | 0.006 | 2.976 | 0.221 | 2.188 |
| token | 3 | 0.400 | 32 | 4 | 0.553 | 0.820 | 0.828 | 0.086 | 2.610 | 0.040 | 0.998 |
| token | 3 | 0.500 | 25 | 5 | 0.357 | 0.783 | 0.825 | 0.284 | 1.698 | 0.009 | 0.680 |
| token | 4 | 0.200 | 28 | 2 | 0.664 | 0.718 | 0.809 | 0.004 | 2.968 | 0.158 | 1.665 |
| token | 4 | 0.300 | 37 | 3 | 0.569 | 0.809 | 0.804 | 0.070 | 2.628 | 0.069 | 1.177 |
| token | 4 | 0.400 | 32 | 4 | 0.360 | 0.872 | 0.792 | 0.280 | 1.748 | 0.012 | 0.752 |
| token | 4 | 0.500 | 25 | 5 | 0.237 | 0.847 | 0.843 | 0.520 | 1.022 | 0.004 | 0.639 |
| token | 5 | 0.200 | 28 | 2 | 0.586 | 0.714 | 0.799 | 0.050 | 2.740 | 0.070 | 1.077 |
| token | 5 | 0.300 | 37 | 3 | 0.433 | 0.828 | 0.819 | 0.190 | 2.058 | 0.027 | 0.870 |
| token | 5 | 0.400 | 32 | 4 | 0.253 | 0.831 | 0.810 | 0.482 | 1.090 | 0.006 | 0.698 |
| token | 5 | 0.500 | 25 | 5 | 0.141 | 0.882 | 0.899 | 0.716 | 0.488 | 0.001 | 0.624 |
