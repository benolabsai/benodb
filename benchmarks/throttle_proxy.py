#!/usr/bin/env python3
"""HTTP-aware S3 throttle / fault proxy for stall testing (WS-4).

Sits in front of an object-store endpoint (RustFS, MinIO, S3) and injects:

  --delay-ms N       per-GET latency (sleep before forwarding a GET)
  --fail-every-get K every K-th GET answers HTTP 503 Service Unavailable

The client (aws-sdk / object_store) retries the 503s; with the fix below the
proxy is transparent to ranged GETs and HEAD responses (HEAD keeps the
upstream Content-Length — overwriting it with 0 makes the cluster artifact
look empty and vector search silently falls back to a Parquet scan).

    python benchmarks/throttle_proxy.py --listen 9199 --upstream 9100 \
        --delay-ms 100            # or --fail-every-get 7
    AWS_ENDPOINT_URL=http://localhost:9199 python <query script>

Measured on s3://edgardb-prod/bench/ws4-remote (tq8 cluster, probes 8, k 10):
0 ms -> 318 ms, 100 ms/GET -> 1725 ms, 503-every-7 -> ~500 ms, same rows and
same reader_stats counters (cluster_range_gets=4, bytes=227,447, codes=1,485).
"""

import argparse
import http.client
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOP = {
    "connection",
    "keep-alive",
    "transfer-encoding",
    "proxy-connection",
    "te",
    "trailer",
    "upgrade",
    "content-length",
}


def make_handler(upstream: int, delay_ms: int, fail_every_get: int):
    state = {"gets": 0}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # keep the console quiet
            pass

        def _forward(self):
            if self.command == "GET":
                state["gets"] += 1
                if fail_every_get > 0 and state["gets"] % fail_every_get == 0:
                    self.send_response(503)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if delay_ms:
                    time.sleep(delay_ms / 1000.0)

            length = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(length) if length else None
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}

            conn = http.client.HTTPConnection("127.0.0.1", upstream)
            conn.request(self.command, self.path, body=body, headers=headers)
            response = conn.getresponse()
            data = response.read()
            upstream_length = None
            self.send_response(response.status)
            for key, value in response.getheaders():
                if key.lower() == "content-length":
                    upstream_length = value
                if key.lower() not in HOP:
                    self.send_header(key, value)
            # HEAD carries no body but its Content-Length is the resource size;
            # preserve the upstream value or ranged readers think it is empty.
            if self.command == "HEAD" and upstream_length is not None:
                self.send_header("Content-Length", upstream_length)
            else:
                self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if data:
                self.wfile.write(data)
            conn.close()

        do_GET = do_PUT = do_POST = do_HEAD = do_DELETE = _forward

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--listen", type=int, default=9199)
    ap.add_argument("--upstream", type=int, default=9100)
    ap.add_argument("--delay-ms", type=int, default=0, help="sleep before forwarding each GET")
    ap.add_argument("--fail-every-get", type=int, default=0, help="answer HTTP 503 on every K-th GET")
    args = ap.parse_args()
    ThreadingHTTPServer(
        ("127.0.0.1", args.listen),
        make_handler(args.upstream, args.delay_ms, args.fail_every_get),
    ).serve_forever()


if __name__ == "__main__":
    main()
