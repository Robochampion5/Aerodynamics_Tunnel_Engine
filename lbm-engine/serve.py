#!/usr/bin/env python3
"""
serve.py — Local dev server with Cross-Origin Isolation headers.

SharedArrayBuffer requires:
  Cross-Origin-Opener-Policy: same-origin
  Cross-Origin-Embedder-Policy: require-corp

Usage:
  python3 serve.py [port]
  (default port: 8080)
"""

import http.server
import sys
import os

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'public')

MIME_OVERRIDES = {
    '.wasm': 'application/wasm',
    '.js':   'application/javascript',
    '.html': 'text/html',
    '.css':  'text/css',
    '.json': 'application/json',
}


class COOPCOEPHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def end_headers(self):
        self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
        self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
        self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
        super().end_headers()

    def guess_type(self, path):
        _, ext = os.path.splitext(path)
        return MIME_OVERRIDES.get(ext, super().guess_type(path))


if __name__ == '__main__':
    print(f'──────────────────────────────────────────')
    print(f'  LBM Wind Tunnel Dev Server')
    print(f'  http://localhost:{PORT}')
    print(f'  COOP/COEP headers: enabled')
    print(f'  Serving: {DIRECTORY}')
    print(f'──────────────────────────────────────────')

    with http.server.HTTPServer(('', PORT), COOPCOEPHandler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print('\n  Server stopped.')
