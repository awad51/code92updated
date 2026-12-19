### Table 2. Overall Malware Detection Accuracy Across Contextual Datasets (%)

| Method | EMBER | Drebin | Obfuscated Benign | Polymorphic Malware |
|---|---|---|---|---|
| HW Algorithm Codesign [3] | 97.3 | 97.7 | 88.3 | 96.5 |
| One-Class Robust Detection [8] | 97.1 | 96.6 | 97.2 | 93.5 |
| Novel DL Architecture [25] | 96.2 | 97.1 | 93.9 | 95.9 |
| Autoencoder-Based Detection [30] | 97.7 | 97.0 | 95.4 | 96.7 |
| Opcode Runtime DL [35] | 86.9 | 82.1 | 91.5 | 57.3 |
| Proposed Model | 96.2 | 97.0 | 97.8 | 94.8 |

### Table 3. Adversarial Accuracy Under Explanation-Aware Attacks (%)

| Method | FGSM-Exp | PGD-Exp | Adaptive XAI Attack |
|---|---|---|---|
| HW Algorithm Codesign [3] | 96.7 | 95.0 | 89.0 |
| One-Class Robust Detection [8] | 87.3 | 91.0 | 86.7 |
| Novel DL Architecture [25] | 88.0 | 92.3 | 85.7 |
| Autoencoder-Based Detection [30] | 95.0 | 92.7 | 86.7 |
| Opcode Runtime DL [35] | 69.0 | 63.3 | 60.3 |
| Proposed Model | 98.0 | 92.3 | 87.7 |

### Table 4. Explanation Stability Index (Attribution Overlap %)

| Method | Clean vs Obfuscated | Clean vs Adversarial |
|---|---|---|
| HW Algorithm Codesign [3] | 51.3 | 62.5 |
| One-Class Robust Detection [8] | 50.7 | 66.1 |
| Novel DL Architecture [25] | 52.8 | 64.6 |
| Autoencoder-Based Detection [30] | 58.1 | 65.2 |
| Opcode Runtime DL [35] | 54.3 | 80.9 |
| Proposed Model | 68.4 | 64.7 |

### Table 5. False Positive Rate on Benign Obfuscated Software (%)

| Method | False Positive Rate |
|---|---|
| HW Algorithm Codesign [3] | 11.7 |
| One-Class Robust Detection [8] | 2.8 |
| Novel DL Architecture [25] | 6.1 |
| Autoencoder-Based Detection [30] | 4.6 |
| Opcode Runtime DL [35] | 8.5 |
| Proposed Model | 2.2 |

### Table 6. Causal Attribution Alignment Score

| Method | Alignment Score | Ground-truth causal precision@k |
|---|---|---|
| HW Algorithm Codesign [3] | 0.9 | 0.62 |
| One-Class Robust Detection [8] | 0.87 | 0.48 |
| Novel DL Architecture [25] | 0.85 | 0.53 |
| Autoencoder-Based Detection [30] | 0.94 | 0.56 |
| Opcode Runtime DL [35] | 0.77 | 0.73 |
| Proposed Model | 0.99 | 0.65 |

### Table 7. Expected Calibration Error (ECE)

| Method | ECE |
|---|---|
| HW Algorithm Codesign [3] | 0.037 |
| One-Class Robust Detection [8] | 0.056 |
| Novel DL Architecture [25] | 0.052 |
| Autoencoder-Based Detection [30] | 0.044 |
| Opcode Runtime DL [35] | 0.221 |
| Proposed Model | 0.041 |

### Table 8. Robustness-Explainability Trade-Off Score

| Method | Composite Score |
|---|---|
| HW Algorithm Codesign [3] | 0.87 |
| One-Class Robust Detection [8] | 0.86 |
| Novel DL Architecture [25] | 0.86 |
| Autoencoder-Based Detection [30] | 0.87 |
| Opcode Runtime DL [35] | 0.77 |
| Proposed Model | 0.87 |

### Table 9. Detection Performance Across Malware Families (F1-Score)

| Method | Trojan | Ransomware | Spyware | Loader |
|---|---|---|---|---|
| HW Algorithm Codesign [3] | 0.97 | 0.99 | 0.97 | 1.0 |
| One-Class Robust Detection [8] | 0.96 | 0.99 | 0.96 | 0.97 |
| Novel DL Architecture [25] | 0.94 | 0.99 | 0.97 | 0.99 |
| Autoencoder-Based Detection [30] | 0.95 | 0.99 | 0.97 | 0.98 |
| Opcode Runtime DL [35] | 0.88 | 0.8 | 0.87 | 0.85 |
| Proposed Model | 0.94 | 0.99 | 0.96 | 1.0 |

### Table 10. Deployment Reliability Score Under Adaptive Attacks

| Method | Reliability Score |
|---|---|
| HW Algorithm Codesign [3] | 0.89 |
| One-Class Robust Detection [8] | 0.88 |
| Novel DL Architecture [25] | 0.87 |
| Autoencoder-Based Detection [30] | 0.88 |
| Opcode Runtime DL [35] | 0.64 |
| Proposed Model | 0.89 |

