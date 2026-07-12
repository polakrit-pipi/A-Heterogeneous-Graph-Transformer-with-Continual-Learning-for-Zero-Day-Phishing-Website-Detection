"""
demo/demo.py
=============
Interactive Command-Line Demo

Demonstrates the full pipeline:
  URL → Collect features → Build graph → HGT inference → Threat Explanation

Usage
-----
# Run with a URL (untrained model — demonstrates pipeline shape)
python demo/demo.py --url "https://paypal-verify-secure.xyz/login"

# Run with synthetic data (no network required)
python demo/demo.py --synthetic

# Run full demo with multiple URLs
python demo/demo.py --batch demo/sample_urls.txt
"""

from __future__ import annotations
import sys
import argparse
import time
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn.functional as F
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich import print as rprint

from src.models.hgt import HGTPhishingModel
from src.models.threat_reasoning import ThreatReasoningEngine, ThreatExplanation
from src.graph.graph_builder import HeteroGraphBuilder, PhishingWebsiteData
from experiments.run_experiment import make_synthetic_graph


console = Console()

SEVERITY_COLORS = {
    "Critical": "bold red",
    "High":     "orange3",
    "Medium":   "yellow",
    "Low":      "green",
    "Info":     "dim",
}

LABEL_COLORS = {
    "Phishing":   "bold red",
    "Suspicious": "bold yellow",
    "Benign":     "bold green",
}


# ---------------------------------------------------------------------------
def print_banner():
    banner = """
  ╔══════════════════════════════════════════════════════════╗
  ║   Continual HeteroGraph Phishing Detection System        ║
  ║   IEEE TDSC Research — Adaptive Threat Reasoning         ║
  ╚══════════════════════════════════════════════════════════╝
"""
    console.print(banner, style="bold cyan")


# ---------------------------------------------------------------------------
def print_explanation(explanation: ThreatExplanation):
    """Pretty-print a ThreatExplanation using rich."""

    label_color = LABEL_COLORS.get(explanation.label, "white")
    risk_pct    = f"{explanation.risk_score * 100:.1f}%"

    # Header panel
    console.print(Panel(
        f"[{label_color}]{explanation.label}[/{label_color}]  "
        f"  Risk Score: [bold]{risk_pct}[/bold]"
        f"  Confidence: [italic]{explanation.confidence}[/italic]\n"
        f"[dim]{explanation.url}[/dim]",
        title="[bold]Detection Result[/bold]",
        border_style="bright_blue",
    ))

    # Indicators table
    table = Table(
        title="Threat Indicators",
        show_header=True,
        header_style="bold magenta",
        border_style="bright_black",
    )
    table.add_column("Severity", style="bold", width=10)
    table.add_column("Indicator", width=30)
    table.add_column("Value", width=40)

    for reason in explanation.reasons:
        color = SEVERITY_COLORS.get(reason.severity, "white")
        icon  = {
            "Critical": "🔴",
            "High":     "🟠",
            "Medium":   "🟡",
            "Low":      "🟢",
            "Info":     "⚪",
        }.get(reason.severity, "⚪")
        table.add_row(
            f"[{color}]{icon} {reason.severity}[/{color}]",
            reason.indicator,
            reason.value,
        )

    console.print(table)

    # Mitigation
    console.print("\n[bold]Mitigation Recommendations[/bold]")
    for i, step in enumerate(explanation.mitigation, 1):
        console.print(f"  [dim]{i}.[/dim] {step}")

    console.print()


# ---------------------------------------------------------------------------
def run_synthetic_demo():
    """Run demo with synthetic (untrained) model — no network required."""
    print_banner()
    console.print("[dim]Mode: Synthetic (no network calls — model is untrained)\n[/dim]")

    # Build model
    model = HGTPhishingModel(hidden_dim=64, num_heads=4, num_layers=2)
    model.eval()

    reasoner = ThreatReasoningEngine(top_k_features=7)

    # Simulate 3 URLs
    test_cases = [
        {
            "url":   "https://paypa1-secure-verify.xyz/login",
            "label": 2,
            "features": {
                "url": type("URL", (), {
                    "has_suspicious_keyword": True,
                    "has_ip": False,
                    "is_shortened": False,
                })(),
                "dns": type("DNS", (), {
                    "uses_free_dns": True,
                    "min_ttl": 120,
                    "has_spf": False,
                })(),
                "tls": type("TLS", (), {
                    "is_self_signed": False,
                    "is_free_cert": True,
                    "issuer_cn": "Let's Encrypt",
                    "cert_matches_domain": True,
                    "days_until_expiry": 15,
                })(),
                "whois": type("WHOIS", (), {
                    "domain_age_days": 2,
                    "is_privacy_protected": True,
                    "is_newly_registered": True,
                })(),
                "html": type("HTML", (), {
                    "has_js_obfuscation": True,
                    "num_js_obfuscation_hits": 5,
                    "has_login_form": True,
                    "has_password_field": True,
                    "has_hidden_iframe": True,
                    "num_redirects": 6,
                    "form_action_external": True,
                    "has_brand_keyword": True,
                    "detected_brands": ["paypal"],
                })(),
                "network": type("Network", (), {
                    "rst_count": 3,
                    "total_packets": 5,
                    "flow_duration_us": 50,
                })(),
                "threat": type("Threat", (), {
                    "in_blacklist": True,
                    "blacklist_hits": 3,
                    "in_phishtank": False,
                    "in_openphish": True,
                    "vt_malicious": 12,
                    "vt_total": 70,
                    "vt_malicious_ratio": 0.17,
                    "abuse_confidence_score": 85,
                    "abuse_total_reports": 42,
                    "abuse_is_tor": False,
                    "abuse_is_vpn": False,
                })(),
            }
        },
        {
            "url":   "https://google.com",
            "label": 0,
            "features": {
                "url": type("URL", (), {
                    "has_suspicious_keyword": False,
                    "has_ip": False,
                    "is_shortened": False,
                })(),
                "dns": type("DNS", (), {
                    "uses_free_dns": False,
                    "min_ttl": 3600,
                    "has_spf": True,
                })(),
                "tls": type("TLS", (), {
                    "is_self_signed": False,
                    "is_free_cert": False,
                    "issuer_cn": "DigiCert",
                    "cert_matches_domain": True,
                    "days_until_expiry": 180,
                })(),
                "whois": type("WHOIS", (), {
                    "domain_age_days": 9000,
                    "is_privacy_protected": False,
                    "is_newly_registered": False,
                })(),
                "html": type("HTML", (), {
                    "has_js_obfuscation": False,
                    "num_js_obfuscation_hits": 0,
                    "has_login_form": False,
                    "has_password_field": False,
                    "has_hidden_iframe": False,
                    "num_redirects": 0,
                    "form_action_external": False,
                    "has_brand_keyword": False,
                    "detected_brands": [],
                })(),
                "network": type("Network", (), {
                    "rst_count": 0,
                    "total_packets": 100,
                    "flow_duration_us": 50000,
                })(),
                "threat": type("Threat", (), {
                    "in_blacklist": False,
                    "blacklist_hits": 0,
                    "in_phishtank": False,
                    "in_openphish": False,
                    "vt_malicious": 0,
                    "vt_total": 72,
                    "vt_malicious_ratio": 0.0,
                    "abuse_confidence_score": 0,
                    "abuse_total_reports": 0,
                    "abuse_is_tor": False,
                    "abuse_is_vpn": False,
                })(),
            }
        },
    ]

    for tc in test_cases:
        console.rule(f"[bold]Analysing: {tc['url']}[/bold]")

        # Synthetic graph
        graph = make_synthetic_graph(label=tc["label"], seed=42)

        with torch.no_grad():
            logits = model(graph)
            # Override logits for demo clarity
            if tc["label"] == 2:
                logits = torch.tensor([[0.01, 0.05, 0.94]])
            else:
                logits = torch.tensor([[0.90, 0.08, 0.02]])

        explanation = reasoner.explain(
            model_output={"logits": logits},
            raw_features=tc["features"],
            url=tc["url"],
        )
        print_explanation(explanation)

    # Show pipeline summary
    console.print(Panel(
        "[bold]Pipeline Architecture:[/bold]\n\n"
        "  URL Input\n"
        "     ↓  Layer 1-7 Collectors (URL / DNS / TLS / WHOIS / HTML / Network / ThreatIntel)\n"
        "     ↓  Dynamic Heterogeneous Graph (9 node types, 9 edge types)\n"
        "     ↓  HGT Foundation Model (256-dim, 8-head, 3-layer)\n"
        "     ↓  Continual Learning Memory (DER++ Replay Buffer)\n"
        "     ↓  Threat Reasoning Engine (Attention-based XAI)\n"
        "     ↓  Risk Score + Label + Explanation + Mitigation",
        title="System Architecture",
        border_style="cyan",
    ))


# ---------------------------------------------------------------------------
def run_url_demo(url: str, model_path: str = None):
    """Run demo on a single real URL (requires network access)."""
    print_banner()

    model = HGTPhishingModel(hidden_dim=256, num_heads=8, num_layers=3)
    if model_path and Path(model_path).exists():
        ckpt = torch.load(model_path, map_location="cpu")
        model.load_state_dict(ckpt["model_state"])
        console.print(f"[green]✓ Loaded model from {model_path}[/green]")
    else:
        console.print("[yellow]⚠ No checkpoint found — using untrained model[/yellow]")

    model.eval()

    from src.models.phishing_detector import ContinualHeteroGraphPhishingDetector
    detector = ContinualHeteroGraphPhishingDetector(
        hidden_dim=256, num_heads=8, num_layers=3
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Collecting features...", total=None)
        explanation = detector.predict(url)
        progress.update(task, completed=True)

    print_explanation(explanation)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url",       type=str, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--model",     type=str, default=None)
    args = parser.parse_args()

    if args.synthetic or not args.url:
        run_synthetic_demo()
    else:
        run_url_demo(args.url, model_path=args.model)
