"""OpenSight — Global OSINT Browser REST API & Zero-Dependency Server.

Serves both FastAPI (for uvicorn / cloud hosting) and a built-in Python HTTPServer
with stateless per-request AI provider headers, 10-minute TTL caching, reverse
geocoding, and static frontend hosting.
"""

from __future__ import annotations

import json
import logging
import sys
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

from src.api.service import OpenSightService
from src.config import settings
from src.nlp_extractor.llm_client import resolve_llm_config_from_headers

logger = logging.getLogger(__name__)

# Singleton service (TTL-cached OSINT data; 100% stateless regarding visitor AI keys)
service = OpenSightService()

FRONTEND_DIR = settings.project_root / "frontend"

ALLOWED_HEADERS = (
    "Content-Type, Authorization, X-LLM-Provider, X-LLM-Model, X-LLM-Api-Key, X-LLM-Base-Url"
)

# ---------------------------------------------------------------------------
# FastAPI Application Definition (for uvicorn / Docker / Render / Railway)
# ---------------------------------------------------------------------------
try:
    from fastapi import Body, FastAPI, HTTPException, Query, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(
        title="OpenSight — Global OSINT Browser API",
        description="Worldwide Open-Source Intelligence Browser with multi-source clustering, XAI, and pluggable AI Analyst",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def api_health():
        return {"status": "ok", "app": settings.app_name, "version": "1.0.0"}

    @app.get("/api/intel")
    def api_get_intel(
        q: str = Query("", description="Search query (topic, country, actor, or infrastructure)"),
        online: bool = Query(True, description="Live web feeds (GDELT/RSS) vs Offline Demo"),
        region: Optional[str] = Query("GLOBAL", description="Global region filter"),
        domain: Optional[str] = Query("ALL", description="Intelligence domain filter"),
        hours: int = Query(72, description="Lookback timeframe in hours"),
        min_severity: float = Query(0.0, description="Minimum severity index"),
        refresh: bool = Query(False, description="Bypass server TTL cache"),
        strict: bool = Query(True, description="Filter out sports, entertainment, and lifestyle noise"),
    ):
        return service.get_intel(
            query=q,
            is_online=online,
            region=region,
            domain=domain,
            hours_back=hours,
            min_severity=min_severity,
            force_refresh=refresh,
            strict_osint=strict,
        )

    @app.get("/api/threats")
    def api_get_threats(
        online: bool = Query(False),
        min_threat: float = Query(0.0),
        sector: Optional[str] = Query(None),
    ):
        return service.get_threats(is_online=online, min_threat=min_threat, sector=sector)

    @app.get("/api/intel/{cluster_id}")
    @app.get("/api/threats/{cluster_id}")
    def api_get_detail(cluster_id: str):
        detail = service.get_threat_detail(cluster_id)
        if not detail:
            raise HTTPException(status_code=404, detail="Intelligence cluster not found")
        return detail

    @app.post("/api/intel/{cluster_id}/synthesize")
    def api_synthesize_cluster(cluster_id: str, request: Request):
        llm_cfg = resolve_llm_config_from_headers(dict(request.headers))
        result = service.synthesize_cluster_with_ai(cluster_id, llm_cfg)
        if result is None:
            raise HTTPException(status_code=404, detail="Intelligence cluster not found")
        return result

    @app.post("/api/intel/{cluster_id}/ask")
    def api_ask_cluster(cluster_id: str, request: Request, payload: Dict[str, Any] = Body(...)):
        llm_cfg = resolve_llm_config_from_headers(dict(request.headers))
        question = str(payload.get("question", "")).strip()
        result = service.ask_cluster_analyst(cluster_id, question, llm_cfg)
        if result is None:
            raise HTTPException(status_code=404, detail="Intelligence cluster not found")
        return result

    @app.get("/api/intel/{cluster_id}/xai")
    @app.get("/api/threats/{cluster_id}/xai")
    def api_get_xai(cluster_id: str):
        xai = service.get_threat_xai(cluster_id)
        if not xai:
            raise HTTPException(status_code=404, detail="XAI explanation not found")
        return xai

    @app.get("/api/geocode/reverse")
    def api_reverse_geocode(lat: float = Query(...), lon: float = Query(...)):
        return service.reverse_geocode(lat, lon)

    @app.get("/api/settings/ai")
    def api_get_ai_settings():
        return service.get_ai_settings_info()

    @app.post("/api/settings/ai/test")
    def api_test_ai_settings(request: Request):
        llm_cfg = resolve_llm_config_from_headers(dict(request.headers))
        return service.llm_client.test_connection(llm_cfg)

    @app.get("/api/layers/global")
    @app.get("/api/infrastructure/layers")
    def api_get_layers():
        return service.get_infrastructure_layers()

    @app.get("/api/analytics")
    def api_get_analytics():
        return service.get_analytics()

    @app.post("/api/brief/export")
    @app.post("/api/intsum/export")
    def api_export_brief(
        top_n: int = Query(5),
        payload: Optional[Dict[str, Any]] = Body(default=None),
    ):
        cluster_ids = payload.get("cluster_ids") if isinstance(payload, dict) else None
        return service.export_intsum(top_n=top_n, cluster_ids=cluster_ids)

    if FRONTEND_DIR.exists():
        app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

except ImportError:
    app = None


# ---------------------------------------------------------------------------
# Zero-Dependency Built-in HTTP Server (runs immediately on bare Python)
# ---------------------------------------------------------------------------
class OpenSightRequestHandler(SimpleHTTPRequestHandler):
    """Custom HTTP handler serving REST API endpoints and static frontend assets."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FRONTEND_DIR), **kwargs)

    def do_OPTIONS(self):
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.end_headers()

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}

    def _get_llm_config(self):
        return resolve_llm_config_from_headers(dict(self.headers.items()))

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path == "/health":
            self._send_json({"status": "ok", "app": settings.app_name, "version": "1.0.0"})

        elif path == "/api/intel":
            q = query.get("q", [""])[0]
            is_online = query.get("online", ["true"])[0].lower() in ("true", "1")
            region = query.get("region", ["GLOBAL"])[0]
            domain = query.get("domain", ["ALL"])[0]
            hours = int(query.get("hours", ["72"])[0])
            min_sev = float(query.get("min_severity", ["0"])[0])
            refresh = query.get("refresh", ["false"])[0].lower() in ("true", "1")
            strict = query.get("strict", ["true"])[0].lower() in ("true", "1")
            data = service.get_intel(
                query=q,
                is_online=is_online,
                region=region,
                domain=domain,
                hours_back=hours,
                min_severity=min_sev,
                force_refresh=refresh,
                strict_osint=strict,
            )
            self._send_json(data)

        elif path == "/api/threats":
            is_online = query.get("online", ["false"])[0].lower() in ("true", "1")
            min_threat = float(query.get("min_threat", ["0.0"])[0])
            sector = query.get("sector", [None])[0]
            data = service.get_threats(is_online=is_online, min_threat=min_threat, sector=sector)
            self._send_json(data)

        elif (path.startswith("/api/intel/") or path.startswith("/api/threats/")) and path.endswith("/xai"):
            cluster_id = path.strip("/").split("/")[2]
            data = service.get_threat_xai(cluster_id)
            if data:
                self._send_json(data)
            else:
                self._send_error_json(404, f"XAI explanation for {cluster_id} not found")

        elif path.startswith("/api/intel/") or path.startswith("/api/threats/"):
            cluster_id = path.strip("/").split("/")[2]
            data = service.get_threat_detail(cluster_id)
            if data:
                self._send_json(data)
            else:
                self._send_error_json(404, f"Cluster {cluster_id} not found")

        elif path == "/api/geocode/reverse":
            try:
                lat = float(query.get("lat", ["0"])[0])
                lon = float(query.get("lon", ["0"])[0])
                self._send_json(service.reverse_geocode(lat, lon))
            except ValueError:
                self._send_error_json(400, "Invalid lat/lon coordinates")

        elif path == "/api/settings/ai":
            self._send_json(service.get_ai_settings_info())

        elif path in ("/api/layers/global", "/api/infrastructure/layers"):
            self._send_json(service.get_infrastructure_layers())

        elif path == "/api/analytics":
            self._send_json(service.get_analytics())

        elif path in ("/api/brief/export", "/api/intsum/export"):
            top_n = int(query.get("top_n", ["5"])[0])
            self._send_json(service.export_intsum(top_n=top_n))

        else:
            super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path.startswith("/api/intel/") and path.endswith("/synthesize"):
            cluster_id = path.strip("/").split("/")[2]
            res = service.synthesize_cluster_with_ai(cluster_id, self._get_llm_config())
            if res is None:
                self._send_error_json(404, f"Cluster {cluster_id} not found")
            else:
                self._send_json(res)

        elif path.startswith("/api/intel/") and path.endswith("/ask"):
            cluster_id = path.strip("/").split("/")[2]
            body = self._read_json_body()
            question = str(body.get("question", "")).strip()
            res = service.ask_cluster_analyst(cluster_id, question, self._get_llm_config())
            if res is None:
                self._send_error_json(404, f"Cluster {cluster_id} not found")
            else:
                self._send_json(res)

        elif path == "/api/settings/ai/test":
            res = service.llm_client.test_connection(self._get_llm_config())
            self._send_json(res)

        elif path in ("/api/brief/export", "/api/intsum/export"):
            top_n = int(query.get("top_n", ["5"])[0])
            body = self._read_json_body()
            cluster_ids = body.get("cluster_ids") if isinstance(body, dict) else None
            self._send_json(service.export_intsum(top_n=top_n, cluster_ids=cluster_ids))

        else:
            self._send_error_json(404, "Endpoint not found")

    def _send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", ALLOWED_HEADERS)

    def _send_json(self, data: Any, status: int = 200):
        body = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: int, message: str):
        self._send_json({"error": message, "status": status}, status=status)

    def log_message(self, format, *args):
        sys.stderr.write(f"[OPENSIGHT API] {args[0]} - {args[1]}\n")


def start_server(host: str = "0.0.0.0", port: int = 8000):
    """Start the OpenSight Global OSINT Browser API and frontend server."""
    server_address = (host, port)
    ThreadingHTTPServer.allow_reuse_address = True
    httpd = ThreadingHTTPServer(server_address, OpenSightRequestHandler)

    print("=" * 80)
    print(" OpenSight — Global Open-Source Intelligence (OSINT) Browser")
    print("=" * 80)
    print(f"\n[+] Server operational at: http://localhost:{port}/")
    print(f"    * Global OSINT Browser UI:   http://localhost:{port}/")
    print(f"    * Intelligence Search API:   http://localhost:{port}/api/intel")
    print(f"    * Global Infrastructure GIS: http://localhost:{port}/api/layers/global")
    print(f"    * AI Provider Metadata:      http://localhost:{port}/api/settings/ai\n")
    print("=" * 80)
    print(" Ready for global intelligence browsing. Press Ctrl+C to stop.")
    print("=" * 80)

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[!] Shutting down OpenSight server...")
        httpd.server_close()


if __name__ == "__main__":
    start_server(host=settings.api_host, port=settings.api_port)
