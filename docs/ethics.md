# Privacy and Ethics Policy

## Overview

This document describes the privacy safeguards, data handling procedures, and ethical considerations for the *Continual Heterogeneous Graph Foundation Model for Zero-Day Phishing Website Detection* research.

---

## 1. Data Sources and Privacy Implications

| Data Layer | Data Collected | PII Risk | Mitigation |
|---|---|---|---|
| URL | URL string, path, query params | Low (unless contains user tokens) | Token scrubbing |
| DNS | A/AAAA/MX/NS records, TTL | None | None required |
| TLS | Certificate fields (CN, SAN, issuer) | Low (CN may include email) | Email fields excluded |
| WHOIS | Registrant, org, email, address | **High** | Hash/anonymize before storage |
| HTML | DOM structure, form fields | Medium (may include email fields) | Fields not stored; feature vectors only |
| Network | IP, port, TCP flags, flow stats | Medium (IP = quasi-identifier) | IP hashed; payload not stored |
| Threat Intel | VirusTotal / AbuseIPDB scores | None | API responses only |

---

## 2. Data Minimization

We follow the **data minimization principle**:
- Only **feature vectors** are stored (not raw content)
- Raw HTML is processed in-memory and immediately discarded
- Network packet payloads are **never captured or stored**
- Only flow-level statistics (timing, size, flags) are retained

---

## 3. WHOIS Anonymization

WHOIS data contains personal information about domain registrants. We apply:

### 3.1 Anonymization Pipeline
```
Raw WHOIS → Extract → Anonymize → Feature Vector → Store

Anonymized fields:
  registrant_name  → SHA-256 hash (not stored, only used for deduplication)
  registrant_email → Excluded entirely
  registrant_org   → Excluded (not used as feature)
  registrant_addr  → Excluded

Retained fields (non-PII):
  domain_age_days         ← computed from creation/expiry dates
  is_privacy_protected    ← boolean flag
  is_newly_registered     ← boolean flag (< 30 days)
  registrar_name          ← top-10 registrars encoded as categorical
  country_code            ← 2-letter ISO code (non-identifiable aggregate)
```

### 3.2 Implementation
See `src/data/collectors/whois_collector.py` → `collect_anonymized()` method.

---

## 4. Network Traffic Collection

### 4.1 Collection Environment
- **All network captures were performed in an isolated sandbox environment**
- No production user traffic was captured
- Only outbound connections from our analysis VMs were recorded
- Captures were performed by researchers visiting known phishing URLs

### 4.2 CFAA Compliance (US)
- Accessing URLs that are already flagged in PhishTank/OpenPhish
- We do not send any credentials or personal data to phishing sites
- We do not launch attacks; we only receive public responses

### 4.3 GDPR / CCPA Compliance (EU/California)
- No EU/California user data was collected
- Sandbox environment uses isolated research IP addresses
- Research institution's network usage policies were followed

---

## 5. Institutional Review Board (IRB)

This research:
- Does **not** involve human subjects
- Does **not** collect personal user data from real users
- Uses only **publicly available** phishing feeds and benign domain lists
- **IRB review**: Exempt (Category 4 — Research involving publicly available data)

If deploying in a real organization, an IRB review **is recommended** for:
- Any collection of employee browsing data
- Integration with email security gateways that process user emails

---

## 6. API Usage Ethics

### VirusTotal
- API usage complies with [VirusTotal's Terms of Service](https://www.virustotal.com/gui/terms-of-service)
- Queries are rate-limited to free-tier allowance (4 req/min)
- We do not resell or redistribute VirusTotal data

### AbuseIPDB
- API usage complies with [AbuseIPDB's Terms](https://www.abuseipdb.com/terms)
- We only report IPs we have verified as involved in phishing (when using the reporting endpoint)

### PhishTank
- Data downloaded under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)
- Attribution maintained in all paper and code references

### OpenPhish
- Feed accessed under [OpenPhish's Terms](https://openphish.com/terms.html)
- Used only for research, not commercial purposes

---

## 7. Model and Code Release Policy

### Code Release
- Full source code will be released under **MIT License** upon paper acceptance
- Pre-trained model weights will be released for reproducibility

### Dual-Use Consideration
The system is designed for **defensive** purposes. To mitigate dual-use risk:
- The system **detects** phishing, not **generates** it
- No feature that could assist in crafting phishing URLs is exposed in the API
- The adversarial robustness evaluation (`adversarial.py`) only uses **black-box mutation** attacks — no gradient-based methods that could generate novel attacks

---

## 8. Data Retention Policy

| Data Type | Retention Period | Storage |
|---|---|---|
| Feature vectors (cached graphs) | Duration of research project | Local disk only |
| Raw WHOIS responses | **Not stored** | Processed in-memory |
| Raw HTML content | **Not stored** | Processed in-memory |
| Network PCAP files | 6 months (research period) | Encrypted local storage |
| Model checkpoints | 5 years (reproducibility) | Institutional repository |

---

## 9. Contact

For privacy or ethical concerns related to this research, contact the corresponding author (see paper).

*Last updated: 2024*
