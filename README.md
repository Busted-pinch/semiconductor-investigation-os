# AI-Powered Multi-Agent Root Cause Analysis and Decision Support for Wafer Defects

> Project Work Stage I · Dept. of Computer Engineering, PVG's COET, Pune (SPPU)
> **Team:** Triveni Waghole, Prathamesh Mete, Kranti Sanmukh, Harsh Kulkarni
> **Guide:** Prof. S.S. Kokil
> Semiconductor manufacturing · Explainable AI · Multi-agent systems

**Status:** the problem, scope, literature review and architecture design are done. The **Vision Agent is complete and evaluated** (98.4% accuracy, 0.94 macro F1). The IoT simulator, Process Agent, causal graph, Fix Agent, Coordinator and Decision Impact Estimator are next.

---

## 1. The Problem

Wafer defects are expensive, and finding out *why* they happen is slow.

| Figure | Value |
|---|---|
| Global semiconductor industry revenue | $600B+ |
| Wafer yield lost to defects, industry-wide | 15–30% |
| Typical manual defect-to-cause tracing time | 4–24 hours |
| Estimated fab downtime cost | ~$100K per hour (Arts et al., 2023) |

Fabs can **detect** and **classify** a defective wafer. They cannot:

1. **Explain the cause.** There is no causal explanation of the underlying process root cause.
2. **Fix it safely.** There is no feasibility-checked fix, meaning a change that is physically valid for the equipment.
3. **Say how urgent it is.** There is no urgency or cost-of-delay signal.

Engineers trace causes by hand through sensor logs and process history. While they do, the line keeps producing bad wafers.

**Detection and diagnosis are disconnected today. This project connects them.**

### Where existing systems stop

| System | Approach | Limitation |
|---|---|---|
| KLA / Onto Innovation / Siemens Canopus AI | Inline optical/e-beam inspection with CNN defect classification | Classifies defects; no causal explanation |
| SixSense | Edge-deployed automatic defect classification | Faster classification only |
| PDF Solutions + Lavorro | Agentic/generative AI layered on process alerts | Conversational access to alerts, not ranked-cause reasoning |
| DR YIELD | Rule-based "Smart Alerts" | Static thresholds; no causal reasoning |
| ProSolvr | AI-assisted manual RCA (Six Sigma / CAPA) | Human-driven; AI only structures the investigation |

None of these autonomously produces a **ranked, physically-constrained root cause with a quantified urgency and cost-of-delay output**. The closest prior research, *SemiFA*, has a four-agent report pipeline but no counterfactual reasoning and no expert-feedback loop. That is the gap we fill.

---

## 2. Goal and Scope

**Goal:** take a wafer defect image plus process sensor data and return a ranked, explainable root cause, a feasibility-checked fix, and an urgency and cost-of-delay estimate.

**Scope:** plasma etching only. The project uses public data only (WM-811K images, SECOM as a calibration reference), so no fab access is needed.

---

## 3. Our Approach

We build a **multi-agent decision support system**. A human expert verifies every result, so the system assists engineers and does not replace them.

### How the system runs

```
Wafer map ──► Vision Agent ──► defect class + confidence + Grad-CAM++ heatmap ─┐
                                                                               │
IoT simulator (SECOM-calibrated) ──► Process Agent ──► ranked anomalous sensors ─┤
                                                                               ▼
                         Causal graph (NetworkX): defect type ⇄ process causes ──► Coordinator
                                                                               │
                                    Fix Agent: counterfactual parameter change │
                                    + process-limit feasibility check ◄────────┤
                                                                               ▼
                              Decision Impact Estimator: urgency + cost of delay
                                                                               ▼
                                              RCA report (ranked causes, evidence, fix, cost)
```

| Component | Job | Technique |
|---|---|---|
| **Vision Agent** | Classify the defect, show where it is | ResNet-18 (ImageNet-pretrained, fine-tuned), Grad-CAM++ |
| **Process Agent** (Process Correlation) | Find which sensors are abnormal and how much each contributes | PCA-style anomaly detection (per FDC literature), SHAP ranking |
| **Causal graph** | Link defect types to candidate process causes | NetworkX graph seeded from literature failure-mode mapping |
| **Fix Agent** (Counterfactual) | Propose minimal parameter changes (gas flow, RF power) that stay within chamber limits | DiCE-style diverse counterfactuals plus feasibility constraints |
| **Coordinator** | Merge all agent outputs into one evidence-backed conclusion; keep working if one agent fails | LLM-based aggregation (API key from any major provider) |
| **Decision Impact Estimator** | Urgency and cost of delay per cause | Downtime cost model (about $100K/hour) |

Two entry points start an investigation: an **automatic trigger** from the manufacturing system, or a **human RCA query** from an engineer.

### Design principles

- **Explainable:** every output is traceable to its evidence (heatmap, SHAP ranking, counterfactual, knowledge-base entry).
- **Causally careful:** following Pearl's ladder (association, intervention, counterfactual), a correlated sensor is never reported as *the* root cause. Output is worded as a supported hypothesis.
- **Physically valid:** recommended changes never go below a chamber's physical minimum.
- **Validated, not assumed:** saliency maps are sanity-checked (Adebayo et al.), and counterfactuals are scored on validity, proximity and sparsity.
- **Resilient:** the Coordinator keeps working if one agent fails.

### System architecture

![System architecture](images/system-architecture.png)

Inputs (wafer image, sensor/process data, an optional expert query, or a trigger from the manufacturing system) flow through the agents in order. Each agent hands its evidence to the next, and the Coordinator assembles the structured RCA report. The report goes to the human expert. The expert's verified result or feedback updates the Knowledge Base, which the agents retrieve from on later investigations.

### Use cases

![Use case diagram](images/use-case-diagram.png)

The manufacturing system or a human expert triggers an analysis. The system analyzes the wafer defect and the process parameters, identifies the probable root cause, and generates counterfactual recommendations and an explainable analysis. These are combined into a structured RCA report that the expert verifies and gives feedback on, which improves future predictions.

### Activity flow

![Activity diagram](images/activity-diagram.png)

1. **Trigger:** a detected defect or a human query starts the RCA.
2. **Vision Agent:** classifies the defect with the CNN and localizes it with Grad-CAM++.
3. **Process Agent:** detects process anomalies, correlates them with the defect and predicts a root cause with a confidence score.
4. **Fix Agent:** retrieves knowledge, generates counterfactual recommendations and verifies them against process constraints.
5. **Coordinator:** aggregates evidence, resolves conflicts and builds the evidence chain and report.
6. **Human expert:** confirms the root cause or gives feedback, which updates the Knowledge Base before the result is stored.

### Class design

![Feature-wise class diagram](images/class-diagram.png)

The classes are grouped by feature: (1) wafer defect classification, (2) process monitoring and root cause prediction, (3) counterfactual generation and verification, and (4) multi-agent coordination and RCA reporting.

---

## 4. Vision Agent (completed)

The first agent is built and evaluated.

- **Input:** one wafer map (a grid with 0 = outside wafer, 1 = good die, 2 = failing die).
- **Labels (9):** Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch, none.
- **Output:** class, softmax confidence, and a Grad-CAM++ heatmap from the last conv block (`layer4`).
- **Downstream use:** the class selects the causal-graph branch, the confidence weights the vision evidence, and the heatmap goes into the report as visual proof. The "none" class stops the investigation.

![Grad-CAM++ heatmaps per defect class](images/vision-gradcam-heatmaps.png)

*For each class, the wafer map is on the left and the Grad-CAM++ heatmap on the right. The heatmaps land on the defect itself: the central blob, the ring, the edge arc, the scratch line.*

### Results (test split, 25,942 maps)

| Metric | Value |
|---|---|
| Accuracy | 98.4 ± 0.2% |
| Macro F1 | 0.94 ± 0.01 |
| Defect-only macro F1 (8 classes) | 0.93 |
| Weakest classes (F1) | Loc 0.89, Scratch 0.90 |
| Calibration (ECE) | 0.021 raw, 0.007 after temperature scaling |
| Grad-CAM++ Average Drop / Increase in Confidence | 13% / 34% |
| Grad-CAM++ pointing game | 0.91 |
| Weight-randomization sanity check (Spearman, all layers) | 0.03 |
| Latency, Vision Agent total | 10 ms GPU, 60 ms CPU |

The near-zero Spearman correlation after weight randomization shows the heatmaps depend on the trained weights, so they can be used as evidence. Because "none" is about 85% of the data, **macro F1 is the headline metric** and accuracy alone would hide weak classes.

---

## 5. Data and Preprocessing

| Dataset | Role |
|---|---|
| **WM-811K** | Real wafer maps (811,457 maps, about 3.1% labeled). Training and testing data. |
| **SECOM** | Real UCI process dataset (591 sensor features, 1,567 samples, about 14:1 class imbalance, about 58% missing values). Used only as a reference to calibrate the simulator. |

WM-811K has no matching process telemetry, and SECOM's features are anonymized, so neither can link a defect image to the process conditions that caused it. The **calibrated simulator closes that gap**.

### Wafer images (WM-811K)

1. **Load** `LSWMD.pkl` (811,457 wafer maps).
2. **Keep labeled maps only:** 172,950 maps (25,519 with a defect pattern, 147,431 "none").
3. **Clean labels:** map the 8 defect names plus "none" to class ids 0 to 8.
4. **Resize** to 64x64 with nearest-neighbour resizing, which keeps die values 0 / 1 / 2 intact.
5. **Normalize** to 0, 0.5, 1 (outside / good / failing), and copy the single channel into 3 channels for the ResNet.
6. **Split** 70 / 15 / 15 (train / val / test), stratified by class so rare classes (Near-full: 149 maps) appear in every split.
7. **Balance classes** with class weights in the loss (or focal loss). The test split is never oversampled.
8. **Augment (train only):** random rotation and flips. Cropping and scaling are avoided because they destroy position cues like "Edge" vs "Center".

### Process sensor data (SECOM-calibrated simulator)

1. Measure SECOM's noise level, missing-data pattern and anomaly rate.
2. Configure the Python simulator to match, then inject faults (gas flow drift, RF power drop and so on) tied to each defect class.
3. Scale sensors to a common range before anomaly detection.

---

## 6. Requirements

**Functional**
- Classify wafer defect images into known defect types
- Generate a heatmap showing where the defect is
- Simulate process sensor data calibrated to SECOM
- Link defects to likely process causes via a causal graph
- Rank root causes with a confidence score
- Estimate urgency and cost-of-delay for each cause

**Non-functional:** fast (seconds per investigation), reliable (works if one agent fails), explainable, scalable, usable by engineers without an ML background, and portable (public data only).

**Environment:** training on AWS compute or an NVIDIA RTX-class GPU. Inference needs only the saved weights, Python 3.x, Docker, NetworkX and an LLM API key (or a fully offline mode without the LLM).

---

## 7. Where Things Stand

| Item | Status |
|---|---|
| Problem, scope, literature review, architecture design | Done |
| Vision Agent: ResNet-18 classifier, calibrated confidence, Grad-CAM++ heatmaps, evaluation | Done |
| IoT simulator, Process Agent, causal graph, Fix Agent, Coordinator, Impact Estimator | Next (Phase I) |
| Knowledge graph, case base, Bayesian fusion, dashboard | Phase II |
| Adaptive learning, predictive maintenance, SCADA | Phase III |

### Next steps

**Vision Agent handover**
1. Freeze the model weights and preprocessing config as one versioned bundle.
2. Expose it as a function or REST endpoint returning `{class, confidence, low_confidence_flag, heatmap_path}`.
3. Treat confidence below 0.70 as "low confidence" and pass the flag to the Coordinator. About 3% of the test set falls here, with 66% accuracy.
4. Map each of the 9 classes to its causal-graph branch.

**Build the other agents (Phase I)**
1. **IoT simulator:** calibrate to SECOM, inject faults per defect class.
2. **Process Agent:** anomaly detection, then SHAP to rank sensors.
3. **Causal graph:** nodes are defect types, process parameters and causes, with edges from the failure-mode mapping.
4. **Fix Agent:** DiCE-style counterfactuals with chamber limits, scored on validity, proximity and sparsity.
5. **Decision Impact Estimator:** urgency and cost of delay from the downtime figure.
6. **Coordinator:** merge outputs into the RCA report and test the "one agent fails" path.
7. **End-to-end evaluation:** root-cause precision (top-1 / top-3) on injected-fault scenarios, plus time per investigation.

**Integration**
- Each agent returns a small JSON (class, confidence, evidence, heatmap path) so the Coordinator can swap models without code changes.
- Package as a Docker image with a setup repo for offline and LLM-API modes, and serve the Vision Agent through FastAPI.
- Log latency, confidence and failures per agent, and keep weights and preprocessing config together so results reproduce.

### Roadmap

| Phase | Scope |
|---|---|
| **Phase I** (committed) | Vision Agent, IoT simulator, Process Agent, causal graph, Fix Agent, Coordinator, RCA report, Decision Impact Estimator, evaluation |
| **Phase II** (stretch) | Expanded knowledge graph, historical case base, Bayesian evidence fusion, web dashboard |
| **Phase III** (future) | Adaptive learning from engineer feedback, predictive maintenance, SCADA / MES integration |

### Future Vision Agent improvements

Models to compare against ResNet-18: ResNet-34/50, EfficientNet-B0, a small Vision Transformer or Swin-T, the geometry-invariant CNN (Jeong et al.), a convolutional autoencoder or contrastive pre-training on the roughly 640K unlabeled maps, and a CNN ensemble. Other ideas are alternative explainers (Grad-CAM, Score-CAM, Integrated Gradients), multi-label output for mixed-defect wafers, and open-set detection of unknown defects.

---

## 8. Feasibility and Risks

- **Technical:** feasible. It uses proven methods (ResNet-18 transfer learning, Grad-CAM++, SHAP, DiCE) and public datasets.
- **Operational:** feasible. It automates the inspect, correlate and consult-knowledge steps into one structured report, with a human expert as the final check.
- **Time:** feasible, with a phased build that follows the agent data flow so each phase is testable alone.

| Risk | Mitigation |
|---|---|
| Rare classes (Near-full, about 22 test maps; Donut, 83) give noisy metrics | Report per-class F1 and support; use multiple seeds |
| Accuracy hides weak classes because "none" is about 85% of data | Headline metric is macro F1 |
| Simulated sensor data may not reflect real fabs | Calibrate to SECOM; state the limitation clearly |
| A correlated sensor reported as the true cause | Word output as a "supported hypothesis" |
| Misclassification sends the causal graph to the wrong causes | Low-confidence flag to the Coordinator |

---

## 9. Literature Foundation

The design draws on eight research pillars. Selected key papers:

- **Defect patterns:** Wu et al., WM-811K; Jeong et al., geometric-invariant CNN
- **Vision and explainability:** He et al., ResNet; Chattopadhyay et al., Grad-CAM++; Adebayo et al., saliency sanity checks
- **Counterfactuals and attribution:** Mothilal et al., DiCE; Lundberg and Lee, SHAP; Karimi et al., algorithmic recourse
- **Multi-agent RCA:** SemiFA; RCAgent
- **Process data and fault detection:** Chien and Hsu, FDC; McCann and Johnston, SECOM
- **Causal reasoning and fusion:** Yao et al., causal inference survey; Petrich et al., multi-modal sensor fusion
- **Simulation and economics:** Noetzold et al., IoT simulation; Arts et al., downtime cost

### References

1. Wu, Jang, Chen. "Wafer Map Failure Pattern Recognition and Similarity Ranking." IEEE TSM, 2015.
2. "Wafer Map Failure Pattern Classification Using Geometric Transformation-Invariant CNN." Scientific Reports, 2023.
3. He, Zhang, Ren, Sun. "Deep Residual Learning for Image Recognition." CVPR, 2016.
4. Selvaraju et al. "Grad-CAM: Visual Explanations from Deep Networks." ICCV 2017 / IJCV 2019.
5. Mothilal, Sharma, Tan. "Diverse Counterfactual Explanations." ACM FAccT, 2020.
6. Wachter, Mittelstadt, Russell. "Counterfactual Explanations Without Opening the Black Box." Harvard JOLT, 2017.
7. SemiFA: Agentic Multi-Modal Framework for Semiconductor Failure Analysis. arXiv, 2025.
8. RCAgent: Cloud Root Cause Analysis by Autonomous Agents. CIKM, 2024.
9. Chien and Hsu. "Semiconductor Fault Detection and Classification." Flexible Services and Manuf. Journal, 2012.
10. "Application of 1D ResNet for Multivariate Fault Detection." Sensors (MDPI), 2023.
11. "Multi-Modal Sensor Fusion for Additive Manufacturing Process Monitoring." ScienceDirect, 2021.
12. Yao, Chu, Li, Liu et al. "A Survey on Causal Inference." ACM TKDD, 2021.
13. Adebayo et al. "Sanity Checks for Saliency Maps." NeurIPS, 2018.
14. "Flow-of-Action: SOP Enhanced Multi-Agent System for RCA." WWW Industry Track, 2025.
15. SHiELD: End-to-End IoT Sensor Data Simulation Framework. Scientific Reports, 2026.
16. Arts et al. "Optimal Design of Lines Replaceable Units." arXiv, 2023 (citing Parent, 2000).
