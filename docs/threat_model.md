# Threat Model

## Overview

This document formalizes the threat model for the *Continual Heterogeneous Graph Foundation Model for Zero-Day Phishing Website Detection with Adaptive Threat Reasoning* system.

---

## 1. System Assets

The system protects:
- **End users** from credential theft, financial fraud, and malware delivery via phishing websites
- **Enterprise networks** from lateral movement initiated by phishing-compromised endpoints
- **Organizational reputation** by preventing users from accessing malicious sites

---

## 2. Threat Actors

| Actor | Capability | Goal |
|---|---|---|
| **Script kiddie** | Uses phishing kits; low skill | Quick credential theft |
| **Organized crime group** | Custom phishing pages; domain rotation | Large-scale financial fraud |
| **Nation-state APT** | Spear phishing; evasion expertise | Targeted access, espionage |
| **Phishing-as-a-Service (PhaaS)** | Infrastructure provider | Profit from phishing campaigns |

---

## 3. Attacker Capabilities

### 3.1 Domain of Attacker Knowledge

We consider **three threat levels** (ordered by capability):

#### Level 1 — Black-Box Attacker
- Has **no knowledge** of detection system internals
- Can only observe binary detection output (blocked/allowed)
- Cannot modify model or training data
- **Most realistic real-world scenario**

#### Level 2 — Gray-Box Attacker
- Knows the **general approach** (e.g., "uses URL + DNS + TLS features")
- Can craft adversarial URLs based on known feature extractors
- Cannot access model weights or training data

#### Level 3 — White-Box Attacker *(adversarial robustness analysis only)*
- Has **full knowledge** of model architecture, weights, and feature extractors
- Used only for theoretical worst-case analysis and robustness evaluation
- **Not a realistic deployment scenario** but important for IEEE TDSC analysis

---

## 4. Attack Vectors

### 4.1 URL-Level Attacks

| Attack | Description | Targeted Feature |
|---|---|---|
| Domain squatting | `paypa1.com` vs `paypal.com` | URL suspicious keyword |
| Subdomain flooding | `paypal.com.evil.xyz` | Subdomain count |
| URL shortener abuse | `bit.ly/xyz` → phishing | URL shortener detection |
| Path obfuscation | `/login/../account/verify` | URL structure |
| Punycode IDN | `xn--pypal-4ve.com` (pаypal) | Domain character set |
| IP-based URL | `http://185.234.1.2/login` | IP-in-URL flag |

### 4.2 Infrastructure-Level Attacks

| Attack | Description | Targeted Feature |
|---|---|---|
| Domain rotation | New domain every 24h | Domain age |
| Fast-flux DNS | IPs change every TTL | DNS TTL / A record count |
| Bulletproof hosting | Hosting on abuse-resistant ISPs | IP reputation |
| TLS certificate cloning | Obtain free cert for phishing domain | TLS issuer |
| WHOIS privacy | Hide registrant identity | WHOIS privacy flag |

### 4.3 Content-Level Attacks (HTML/JS)

| Attack | Description | Targeted Feature |
|---|---|---|
| DOM cloaking | Show benign content to crawlers, malicious to humans | HTML structure |
| JS obfuscation evasion | Randomized obfuscation patterns | JS obfuscation detection |
| Redirect chain manipulation | Add extra legitimate hops | Redirect count |
| Legitimate CDN abuse | Host malicious JS on trusted CDN | External resource ratio |
| Cloaked login form | Form hidden in CSS, shown by JS | Form detection |

### 4.4 Concept Drift / Model Poisoning

| Attack | Description |
|---|---|
| Gradual concept drift | Slowly evolving phishing style to evade static classifiers |
| Catastrophic interference | Overwhelming new-task data to corrupt continual learning memory |
| Data poisoning | Injecting mislabeled samples into training feeds |
| Adversarial examples | Gradient-based perturbations in white-box setting |

---

## 5. System Assumptions

### 5.1 Trusted Components
- Feature extractors (URL parser, DNS resolver, TLS handshake) are **trusted**
- Training data from PhishTank/OpenPhish is assumed **verified** (community-checked)
- Model inference environment is **secure** (not accessible to attacker)

### 5.2 Untrusted / Adversarial Components
- All incoming URLs are considered **potentially adversarial**
- Third-party threat intelligence feeds may have **false positives/negatives**
- Network capture may contain **adversarially crafted packets**

---

## 6. Defense Properties

Our system provides the following security properties:

| Property | Mechanism | Evidence |
|---|---|---|
| **Evasion Resistance (URL)** | Multi-modal fusion — URL-level attack cannot evade DNS+TLS+HTML checks | Ablation study (Table 3) |
| **Fast-flux Detection** | Low TTL + many A-records flagged as anomalous | DNS features + Graph |
| **Concept Drift Adaptation** | Continual Learning (DER++) adapts within one update cycle | Forgetting Rate < 5% |
| **Zero-day Coverage** | GraphMAE pre-training provides generalization to unseen patterns | Zero-day F1 (Table 4) |
| **Adversarial Robustness** | Gradient masking + multi-modal consensus makes single-vector attacks insufficient | Adversarial eval (Table 5) |

---

## 7. Out-of-Scope Threats

The following are explicitly **out of scope** for this work:
- **Denial-of-Service** attacks on the detection infrastructure
- **Physical access** to the inference server
- **Side-channel attacks** on model weights
- **Model stealing / model inversion** attacks
- Detection of **non-web phishing** (email attachment, SMS smishing)

---

## 8. Adversarial Robustness Evaluation

We evaluate system robustness under **black-box URL mutation attacks**:

```
Original URL: https://paypal.com
─────────────────────────────────────────────────────────
Mutation 1:  https://paypa1.com            (digit substitution)
Mutation 2:  https://paypal-secure.com     (brand + keyword)
Mutation 3:  https://paypal.com.verify.xyz (subdomain)
Mutation 4:  https://paypal.com/login/../  (path confusion)
Mutation 5:  https://xn--pypal-4ve.com     (IDN homograph)
─────────────────────────────────────────────────────────
```

See `src/evaluation/adversarial.py` for implementation.

---

## 9. Privacy Threat Model

When operating in a real enterprise:
- **WHOIS data**: may contain PII → anonymized before storage
- **Network traffic**: may contain user payload data → IP/port only, payload not stored
- **HTML content**: may contain session tokens → hashed, not stored

See `docs/ethics.md` for full privacy policy.

---

*Last updated: 2024. For questions, contact the corresponding author.*
