"""
src/data/collectors/network_collector.py
==========================================
Layer 6: Network Flow Collector

Extracts 22 CICFlowMeter-style flow features:
  - Flow Duration
  - Packet counts (fwd / bwd)
  - Byte counts (fwd / bwd)
  - Packet length statistics (min / max / mean / std)
  - Flow bytes/s, packets/s
  - Inter-arrival times
  - TCP flags (SYN, ACK, PSH, FIN, RST, URG)
  - Protocol
  - Active / Idle time stats

Can operate in two modes:
  1. Parse a PCAP file (scapy)
  2. Accept a pre-computed feature dict (from CICFlowMeter CSV)
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class NetworkFlowFeatures:
    src_ip: str   = ""
    dst_ip: str   = ""
    src_port: int = 0
    dst_port: int = 0
    protocol: int = 6      # 6=TCP, 17=UDP, 1=ICMP

    # Flow-level
    flow_duration_us: float = 0.0    # microseconds
    fwd_packet_count:  int = 0
    bwd_packet_count:  int = 0
    fwd_byte_count:    int = 0
    bwd_byte_count:    int = 0
    total_packets:     int = 0
    total_bytes:       int = 0

    # Packet length stats
    pkt_len_min:  float = 0.0
    pkt_len_max:  float = 0.0
    pkt_len_mean: float = 0.0
    pkt_len_std:  float = 0.0

    # Rates
    flow_bytes_per_sec:   float = 0.0
    flow_packets_per_sec: float = 0.0

    # IAT (inter-arrival time) stats (microseconds)
    fwd_iat_mean: float = 0.0
    bwd_iat_mean: float = 0.0
    flow_iat_std: float = 0.0

    # TCP flags
    syn_count: int = 0
    ack_count: int = 0
    psh_count: int = 0
    fin_count: int = 0
    rst_count: int = 0
    urg_count: int = 0

    error: Optional[str] = None


class NetworkCollector:
    """
    Collects network flow features.

    Usage (from CSV dict)
    ----------------------
    collector = NetworkCollector()
    features  = collector.from_dict(row_dict)

    Usage (from PCAP)
    -----------------
    features = collector.from_pcap("capture.pcap", flow_key=("1.2.3.4", 443, "5.6.7.8", 54321, 6))
    """

    # ------------------------------------------------------------------
    def from_dict(self, d: dict) -> NetworkFlowFeatures:
        """
        Parse a CICFlowMeter-style CSV row dict.
        Keys are case-insensitive; missing keys default to 0.
        """
        def g(key, default=0.0):
            for k in d:
                if k.strip().lower().replace(" ", "_") == key.lower():
                    try:
                        return float(d[k])
                    except (ValueError, TypeError):
                        return default
            return default

        feat = NetworkFlowFeatures()
        feat.flow_duration_us    = g("flow_duration")
        feat.fwd_packet_count    = int(g("total_fwd_packets"))
        feat.bwd_packet_count    = int(g("total_backward_packets"))
        feat.fwd_byte_count      = int(g("total_length_of_fwd_packets"))
        feat.bwd_byte_count      = int(g("total_length_of_bwd_packets"))
        feat.total_packets       = feat.fwd_packet_count + feat.bwd_packet_count
        feat.total_bytes         = feat.fwd_byte_count + feat.bwd_byte_count

        feat.pkt_len_min         = g("min_packet_length")
        feat.pkt_len_max         = g("max_packet_length")
        feat.pkt_len_mean        = g("packet_length_mean")
        feat.pkt_len_std         = g("packet_length_std")

        feat.flow_bytes_per_sec  = g("flow_bytes/s")
        feat.flow_packets_per_sec = g("flow_packets/s")

        feat.fwd_iat_mean        = g("fwd_iat_mean")
        feat.bwd_iat_mean        = g("bwd_iat_mean")
        feat.flow_iat_std        = g("flow_iat_std")

        feat.syn_count           = int(g("syn_flag_count"))
        feat.ack_count           = int(g("ack_flag_count"))
        feat.psh_count           = int(g("psh_flag_count"))
        feat.fin_count           = int(g("fin_flag_count"))
        feat.rst_count           = int(g("rst_flag_count"))
        feat.urg_count           = int(g("urg_flag_count"))

        feat.protocol            = int(g("protocol", 6))
        feat.dst_port            = int(g("destination_port"))
        return feat

    # ------------------------------------------------------------------
    def from_pcap(self, pcap_path: str, flow_key: tuple) -> NetworkFlowFeatures:
        """
        Extract flow from a PCAP file using scapy.
        flow_key = (src_ip, src_port, dst_ip, dst_port, proto)
        """
        try:
            from scapy.all import rdpcap, IP, TCP, UDP
        except ImportError:
            feat = NetworkFlowFeatures()
            feat.error = "scapy not installed"
            return feat

        src_ip, src_port, dst_ip, dst_port, proto = flow_key
        packets = rdpcap(pcap_path)

        fwd_pkts, bwd_pkts = [], []
        for pkt in packets:
            if IP not in pkt:
                continue
            if pkt[IP].src == src_ip and pkt[IP].dst == dst_ip:
                fwd_pkts.append(pkt)
            elif pkt[IP].src == dst_ip and pkt[IP].dst == src_ip:
                bwd_pkts.append(pkt)

        feat = NetworkFlowFeatures(
            src_ip=src_ip, dst_ip=dst_ip,
            src_port=src_port, dst_port=dst_port,
            protocol=proto,
        )

        all_pkts = fwd_pkts + bwd_pkts
        if not all_pkts:
            feat.error = "No matching packets"
            return feat

        lengths  = [len(p) for p in all_pkts]
        times    = [float(p.time) for p in all_pkts]

        feat.fwd_packet_count = len(fwd_pkts)
        feat.bwd_packet_count = len(bwd_pkts)
        feat.fwd_byte_count   = sum(len(p) for p in fwd_pkts)
        feat.bwd_byte_count   = sum(len(p) for p in bwd_pkts)
        feat.total_packets    = len(all_pkts)
        feat.total_bytes      = sum(lengths)

        feat.pkt_len_min  = min(lengths)
        feat.pkt_len_max  = max(lengths)
        feat.pkt_len_mean = sum(lengths) / len(lengths)
        variance = sum((x - feat.pkt_len_mean) ** 2 for x in lengths) / len(lengths)
        feat.pkt_len_std  = math.sqrt(variance)

        duration = (max(times) - min(times)) * 1e6   # → microseconds
        feat.flow_duration_us = duration
        safe_dur = max(duration / 1e6, 1e-9)
        feat.flow_bytes_per_sec   = feat.total_bytes   / safe_dur
        feat.flow_packets_per_sec = feat.total_packets / safe_dur

        # TCP flags
        for pkt in all_pkts:
            if TCP in pkt:
                flags = pkt[TCP].flags
                if flags & 0x02: feat.syn_count += 1
                if flags & 0x10: feat.ack_count += 1
                if flags & 0x08: feat.psh_count += 1
                if flags & 0x01: feat.fin_count += 1
                if flags & 0x04: feat.rst_count += 1
                if flags & 0x20: feat.urg_count += 1

        return feat

    # ------------------------------------------------------------------
    def to_feature_vector(self, feat: NetworkFlowFeatures) -> list[float]:
        """
        Convert NetworkFlowFeatures → 22-dim numeric vector.
        """
        def safe_log(x):
            return math.log1p(max(x, 0))

        total = max(feat.total_packets, 1)
        return [
            min(feat.flow_duration_us / 1e8, 1.0),
            safe_log(feat.fwd_packet_count) / 10,
            safe_log(feat.bwd_packet_count) / 10,
            safe_log(feat.fwd_byte_count) / 20,
            safe_log(feat.bwd_byte_count) / 20,
            safe_log(feat.pkt_len_min) / 10,
            safe_log(feat.pkt_len_max) / 12,
            feat.pkt_len_mean / 1500,
            feat.pkt_len_std  / 1500,
            min(safe_log(feat.flow_bytes_per_sec) / 20, 1.0),
            min(safe_log(feat.flow_packets_per_sec) / 10, 1.0),
            safe_log(feat.fwd_iat_mean) / 15,
            safe_log(feat.bwd_iat_mean) / 15,
            feat.flow_iat_std / 1e6,
            feat.syn_count / max(total, 1),
            feat.ack_count / max(total, 1),
            feat.psh_count / max(total, 1),
            feat.fin_count / max(total, 1),
            feat.rst_count / max(total, 1),
            feat.urg_count / max(total, 1),
            float(feat.protocol == 6),    # TCP
            float(feat.dst_port in (80, 443, 8080, 8443)),
        ]
