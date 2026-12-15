# Load Testing Report

## Test Configuration
- Testing tool: Locust 2.48.0
- Endpoint: POST /predict
- Runtime: ONNX Runtime (CPU)
- Test duration: 30 seconds per configuration
- Concurrent users: 1, 10, 50, 100

## Results

| Users | Requests | Avg (ms) | P95 (ms) | P99 (ms) | RPS | Errors |
|---|---|---|---|---|---|---|
| 1 | 6261 | 4.60 | 6 | 9 | 214.39 | 0% |
| 10 | 7112 | 40.83 | 52 | 93 | 243.67 | 0% |
| 50 | 6994 | 208.50 | 260 | 370 | 238.71 | 0% |
| 100 | 7003 | 416.91 | 470 | 500 | 238.57 | 0% |

## Analysis

The API successfully processed 27,370 requests without
any failures across all four load tests.

Maximum measured throughput was 243.67 requests per
second with 10 concurrent users.

Throughput remained approximately 240 requests per
second at higher concurrency levels, while latency
increased significantly. This suggests saturation
of the current server configuration.

The API remained reliable under the tested workload,
but additional optimization may be required to reduce
latency under heavy traffic.

## Recommendations

- Evaluate multiple Uvicorn workers.
- Optimize ONNX Runtime thread configuration.
- Investigate request batching.
- Monitor P95 and P99 response times.
- Conduct longer load tests before production deployment.

## Performance Graphs

![Latency](load_test_latency.png)

![Throughput](load_test_throughput.png)

![Error Rate](load_test_error_rate.png)

## Conclusion

All four benchmark configurations completed with a
0% request failure rate. The API demonstrated reliable
operation during the short-duration load tests.
