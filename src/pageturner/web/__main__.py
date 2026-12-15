"""CLI entry point (`python -m pageturner.web`) for the local web UI server."""

from __future__ import annotations

import argparse
import ipaddress
import socket
from pathlib import Path

from pageturner.web.app import create_app


def get_local_lan_ips() -> list[str]:
    """Return non-loopback local IPv4 addresses without making any outbound connections."""
    ips: list[str] = []
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip_str = str(info[4][0])
            addr = ipaddress.ip_address(ip_str)
            if not addr.is_loopback and not addr.is_link_local and ip_str not in ips:
                ips.append(ip_str)
    except OSError:
        pass
    return ips


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pageturner.web",
        description="Run the local Page Turner web UI for desktop and iPad Safari over Wi-Fi.",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host interface to bind (default: 0.0.0.0 for LAN / iPad access).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="TCP port to listen on (default: 8000).",
    )
    parser.add_argument(
        "--work-dir",
        default=str(Path("out") / "web_sessions"),
        help="Working directory for uploaded PDFs, caches, and generated outputs.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    app = create_app(work_dir=Path(args.work_dir))

    print(f"Page Turner web UI listening on http://{args.host}:{args.port}")
    print(f"Local URL: http://127.0.0.1:{args.port}")
    for ip in get_local_lan_ips():
        print(f"iPad LAN URL: http://{ip}:{args.port}")

    app.run(host=args.host, port=args.port, threaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
